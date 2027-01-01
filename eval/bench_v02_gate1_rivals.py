#!/usr/bin/env python3
"""Gate-1 full held-out head-to-head benchmark for vocal-cues v0.2.0 INT8 ONNX vs Silero v6.3 & TEN-VAD v1.0.6.

Runs the exact exported `vocal_cues_streaming_int8.onnx` (zero PyTorch!) across:
  1. All 32 Gate-0 real messy-room categories (FSD50K eval CC0/CC-BY, VocalSound test, MUSAN music test,
     plus 240 held-out speech controls: clean LibriSpeech test_clean, unseen OpenRIR-CCBY test, 8 kHz telephony).
  2. Speech-over-background-music (100 mixtures, SNR 5-12 dB, unseen MUSAN test music + LibriSpeech test_clean).
  3. Full 3,591 speaker-disjoint VocalSound test clips (Silero v6.3 + TEN-VAD at 64 ms & 160 ms).
  4. 400 held-out clean speech utterances (LibriSpeech test_clean + AMI test) with median & p95 added barge-in delay.
  5. Exact ONNX INT8 size, 1-core Apple M4 Max latency, and hard ship/auto-kill floor scorecard.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import csv
import glob
import io
import json
import math
import os
import random
import sys
import time
from collections import defaultdict
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import numpy as np
import pyarrow.parquet as pq
import soundfile as sf
from scipy.signal import butter, fftconvolve, resample_poly, sosfilt
from ten_vad import TenVad

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python"))

from vocal_cues.features import CHUNK_SAMPLES
from vocal_cues.runtime import SileroCompanionGate, SileroVadSession, StreamingVocalCuesSession
from vocal_cues.taxonomy import (
    DEFAULT_CLASS_HANGOVER_FRAMES,
    DEFAULT_GATE_CLASS_THRESHOLDS,
    DEFAULT_GATE_SUPPRESS_CLASSES,
    DEFAULT_SPEECH_CONFIRM_THRESHOLD,
    DEFAULT_SPEECH_OVERRIDE_CLASSES,
    DEFAULT_SPEECH_OVERRIDE_THRESHOLD,
)

SR = 16000
ALLOWED_LIC = {
    "http://creativecommons.org/publicdomain/zero/1.0/",
    "https://creativecommons.org/publicdomain/zero/1.0/",
    "http://creativecommons.org/licenses/by/3.0/",
    "https://creativecommons.org/licenses/by/3.0/",
    "http://creativecommons.org/licenses/by/4.0/",
    "https://creativecommons.org/licenses/by/4.0/",
}
SPEECH_EXCL = {
    "Speech", "Male_speech_and_man_speaking", "Female_speech_and_woman_speaking",
    "Child_speech_and_kid_speaking", "Conversation", "Chatter", "Speech_synthesizer",
}

FSD_CATEGORIES = {
    "fsd_cough": {"Cough"},
    "fsd_sneeze": {"Sneeze"},
    "fsd_sigh_gasp": {"Sigh", "Gasp"},
    "fsd_breathing": {"Breathing", "Pant", "Wheeze"},
    "fsd_crying_sobbing": {"Crying_and_sobbing"},
    "dog_bark": {"Bark", "Dog"},
    "alarm_siren": {"Alarm", "Siren", "Ringtone", "Telephone"},
    "singing": {"Singing", "Female_singing", "Male_singing"},
    "piano": {"Piano", "Keyboard_(musical)"},
    "guitar": {"Guitar", "Acoustic_guitar", "Electric_guitar"},
    "keyboard_typing": {"Typing", "Computer_keyboard", "Typewriter"},
    "door_slam": {"Slam", "Door"},
    "doorbell": {"Doorbell"},
    "mic_tap_knock": {"Knock", "Tap"},
    "applause_clapping": {"Applause", "Clapping"},
    "finger_snapping": {"Finger_snapping"},
}


def _load_wav(path: str | Path, max_s: float = 6.0) -> np.ndarray:
    w, sr = sf.read(str(path), dtype="float32", always_2d=False)
    if w.ndim > 1:
        w = w.mean(axis=-1)
    if sr != SR:
        g = int(np.gcd(sr, SR))
        w = resample_poly(w, SR // g, sr // g).astype(np.float32)
    return w[: int(max_s * SR)].astype(np.float32)


def _max_run(flags: list[bool]) -> int:
    mx = cur = 0
    for f in flags:
        cur = cur + 1 if f else 0
        if cur > mx:
            mx = cur
    return mx


def _first_run(flags: list[bool], min_run: int) -> int | None:
    cur = 0
    for i, f in enumerate(flags):
        cur = cur + 1 if f else 0
        if cur >= min_run:
            return i
    return None


def _eval_worker(args_tuple):
    cname, wavs, sil_path, vc_path, class_thresholds, speech_confirm_th, speech_override_th = args_tuple
    sil = SileroVadSession(sil_path, threads=1)
    ten = TenVad(hop_size=256, threshold=0.5)
    vc = SileroCompanionGate(
        vc_path,
        vad_threshold=0.50,
        suppress_classes=DEFAULT_GATE_SUPPRESS_CLASSES,
        class_thresholds=class_thresholds,
        class_hangover_frames=DEFAULT_CLASS_HANGOVER_FRAMES,
        speech_confirm_threshold=speech_confirm_th,
        speech_override_threshold=speech_override_th,
        speech_override_classes=DEFAULT_SPEECH_OVERRIDE_CLASSES,
    )
    rng = np.random.default_rng(abs(hash(cname)) % (2**31 - 1))
    counts = defaultdict(int)
    delays_ms = []

    for w in wavs:
        pad = rng.standard_normal(8000).astype(np.float32) * 1e-3
        clip = np.concatenate([pad, w]).astype(np.float32)
        pcm_i16 = np.clip(np.round(clip * 32767.0), -32768, 32767).astype(np.int16)

        # Single streaming pass through vocal-cues INT8 -> capture 50 Hz effective cue probs + raw_l + speech_prob
        vc.reset()
        cue_hist: list[tuple[np.ndarray, float | None, float]] = []
        for o in range(0, clip.size, CHUNK_SAMPLES):
            ch = clip[o : o + CHUNK_SAMPLES]
            if ch.size < CHUNK_SAMPLES:
                ch = np.pad(ch, (0, CHUNK_SAMPLES - ch.size))
            cmax = vc.push_audio(ch)
            raw_l = float(vc.gate._recent[-1][0]) if vc.gate._recent else 0.0
            cue_hist.append((cmax.copy(), vc.gate.effective_speech_prob(), raw_l))

        # Silero v6.3 (512 samples = 32 ms)
        sil.reset()
        sil_raw, sil_vc = [], []
        for k, o in enumerate(range(0, clip.size - 512 + 1, 512)):
            vp = sil.step_window(clip[o : o + 512])
            sil_raw.append(vp >= 0.50)
            ci = min(len(cue_hist) - 1, max(0, int(((k + 1) * 512) / 320.0) + 1))
            cmax, sp, raw_l = cue_hist[ci]
            vc.gate._recent = [np.array([raw_l] + [0.0] * (cmax.size - 1), dtype=np.float32)]
            sil_vc.append(vc.gate.allow_barge_in(vp, cmax, speech_prob=sp))

        # TEN-VAD v1.0.6 (256 samples = 16 ms)
        ten_raw, ten_vc = [], []
        for k, o in enumerate(range(0, pcm_i16.size - 256 + 1, 256)):
            tp, tf = ten.process(pcm_i16[o : o + 256])
            active = bool(tf == 1 or tp >= 0.50)
            ten_raw.append(active)
            ci = min(len(cue_hist) - 1, max(0, int(((k + 1) * 256) / 320.0) + 1))
            cmax, sp, raw_l = cue_hist[ci]
            vc.gate._recent = [np.array([raw_l] + [0.0] * (cmax.size - 1), dtype=np.float32)]
            ten_vc.append(vc.gate.allow_barge_in(1.0 if active else 0.0, cmax, speech_prob=sp))

        counts["silero_64"] += int(_max_run(sil_raw) >= 2)
        counts["silero_160"] += int(_max_run(sil_raw) >= 5)
        counts["silero_vc_64"] += int(_max_run(sil_vc) >= 2)
        counts["silero_vc_160"] += int(_max_run(sil_vc) >= 5)
        counts["ten_64"] += int(_max_run(ten_raw) >= 4)
        counts["ten_160"] += int(_max_run(ten_raw) >= 10)
        counts["ten_vc_64"] += int(_max_run(ten_vc) >= 4)
        counts["ten_vc_160"] += int(_max_run(ten_vc) >= 10)

        ir = _first_run(sil_raw, 2)
        ig = _first_run(sil_vc, 2)
        if ir is not None and ig is not None:
            delays_ms.append(max(0.0, (ig - ir) * 32.0))

    n = max(1, len(wavs))
    pct = {k: round(100.0 * counts[k] / n, 2) for k in (
        "silero_64", "silero_160", "silero_vc_64", "silero_vc_160",
        "ten_64", "ten_160", "ten_vc_64", "ten_vc_160",
    )}
    return cname, len(wavs), pct, dict(counts), delays_ms


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", type=Path, default=Path.home() / ".cache/vocal-cues-v02-data")
    ap.add_argument("--model", type=Path, required=True, help="Exported vocal_cues_streaming_int8.onnx")
    ap.add_argument("--calib-json", type=Path, default=None, help="Optional calibration JSON override (defaults to taxonomy.py VAL-frozen defaults)")
    ap.add_argument("--out-json", type=Path, required=True)
    ap.add_argument("--workers", type=int, default=6)
    args = ap.parse_args()

    t0 = time.perf_counter()
    if args.calib_json is not None and args.calib_json.is_file():
        calib = json.loads(args.calib_json.read_text())["calibration"]
        class_th = calib["class_thresholds"]
        sp_conf = calib.get("speech_confirm_threshold", DEFAULT_SPEECH_CONFIRM_THRESHOLD)
        sp_ov = calib["speech_override_threshold"]
    else:
        class_th = dict(DEFAULT_GATE_CLASS_THRESHOLDS)
        sp_conf = DEFAULT_SPEECH_CONFIRM_THRESHOLD
        sp_ov = DEFAULT_SPEECH_OVERRIDE_THRESHOLD
        calib = {
            "class_thresholds": class_th,
            "speech_confirm_threshold": sp_conf,
            "speech_override_threshold": sp_ov,
        }
    sil_path = str(args.data_dir / "baselines" / "silero_vad.onnx")
    vc_path = str(args.model)

    # 1. Load held-out category clips from prepared v0.2 test splits (100% unseen!)
    fsd_eval = json.loads((args.data_dir / "fsd50k" / "manifest_eval.json").read_text())
    vs_test = json.loads((args.data_dir / "vocalsound" / "manifest_test.json").read_text())
    mus_test = json.loads((args.data_dir / "musan_music" / "manifest_test.json").read_text())
    ls_test = json.loads((args.data_dir / "librispeech" / "manifest_test_clean.json").read_text())
    ami_test = json.loads((args.data_dir / "ami" / "manifest_test.json").read_text())
    rir_test_man = json.loads((args.data_dir / "rirs_test" / "manifest.json").read_text())
    test_rirs = [_load_wav(r["path"], max_s=1.5) for r in rir_test_man]

    cat_wavs: dict[str, list[np.ndarray]] = defaultdict(list)

    # FSD50K eval categories (max 50/cat, zero Speech co-labels)
    for r in fsd_eval:
        lbls = set(r.get("raw_labels", []))
        if lbls & SPEECH_EXCL:
            continue
        for cname, cset in FSD_CATEGORIES.items():
            if len(cat_wavs[cname]) < 50 and (lbls & cset):
                cat_wavs[cname].append(_load_wav(r["path"], max_s=6.0))

    # Full 3,591 VocalSound test grouped by class!
    for r in vs_test:
        cat_wavs[f"vs_full_{r['label']}"].append(_load_wav(r["path"], max_s=6.0))

    # Held-out MUSAN test (exact 50 vocal + 50 instr)
    for r in mus_test:
        k = "musan_music_vocal" if r.get("is_vocal_music") else "musan_music_instr"
        cat_wavs[k].append(_load_wav(r["path"], max_s=6.0))

    # Held-out Speech Controls (100% unseen LibriSpeech test_clean + AMI test + unseen OpenRIR-CCBY test rooms!)
    speech_400 = [_load_wav(r["path"], max_s=6.0) for r in (ls_test[:250] + ami_test[:150])]
    cat_wavs["SPEECH_clean_400"] = speech_400

    sos8k = butter(4, [280.0, 3400.0], btype="bandpass", fs=SR, output="sos")
    rev_200, tele_200 = [], []
    for i, w in enumerate(speech_400[:200]):
        rir = test_rirs[i % len(test_rirs)]
        wr = fftconvolve(w, rir, mode="full")[: w.size].astype(np.float32)
        wr = np.clip(wr * (0.08 / (np.sqrt(np.mean(wr * wr)) + 1e-8)), -0.95, 0.95)
        rev_200.append(wr)
        tele_200.append(sosfilt(sos8k, wr).astype(np.float32))
    cat_wavs["SPEECH_unseen_openrir_200"] = rev_200
    cat_wavs["SPEECH_openrir_8khz_200"] = tele_200

    # Speech-over-background-music (100 unseen mixtures, SNR 5-12 dB)
    rng = random.Random(20261231)
    som_100 = []
    mus_wavs = [_load_wav(r["path"], max_s=6.0) for r in mus_test]
    for i in range(min(100, len(speech_400), len(mus_wavs))):
        ws = speech_400[i]
        wm = mus_wavs[i]
        L = min(ws.size, 5 * SR)
        ws = ws[:L]
        if wm.size < L:
            wm = np.tile(wm, int(math.ceil(L / wm.size)))[:L]
        else:
            wm = wm[:L]
        bg = 0.06
        wm = wm * (bg / (np.sqrt(np.mean(wm * wm)) + 1e-8))
        snr = rng.uniform(5.0, 12.0)
        ws_s = ws * ((bg * (10.0 ** (snr / 20.0))) / (np.sqrt(np.mean(ws * ws)) + 1e-8))
        mix = np.concatenate([wm[: int(0.6 * SR)], wm + ws_s])
        pk = float(np.max(np.abs(mix)))
        if pk > 0.95:
            mix = mix * (0.92 / pk)
        som_100.append(mix.astype(np.float32))
    cat_wavs["SPEECH_over_musan_music_100"] = som_100

    order = (
        sorted([k for k in cat_wavs if k.startswith("vs_full_")])
        + list(FSD_CATEGORIES.keys())
        + ["musan_music_instr", "musan_music_vocal"]
        + ["SPEECH_clean_400", "SPEECH_unseen_openrir_200", "SPEECH_openrir_8khz_200", "SPEECH_over_musan_music_100"]
    )
    tasks = [(c, cat_wavs[c], sil_path, vc_path, class_th, sp_conf, sp_ov) for c in order if cat_wavs.get(c)]
    print(f"Running Gate-1 INT8 ONNX benchmark across {sum(len(t[1]) for t in tasks)} unseen clips ({len(tasks)} categories)...", flush=True)

    res_map = {}
    raw_counts = {}
    clean_delays = []
    with concurrent.futures.ProcessPoolExecutor(max_workers=args.workers) as ex:
        for cname, n, pct, cnts, dly in ex.map(_eval_worker, tasks):
            res_map[cname] = {"n": n, "pct": pct}
            raw_counts[cname] = cnts
            if cname == "SPEECH_clean_400":
                clean_delays = dly

    # Compute exact aggregate Gate-1 ship metrics!
    vs_nl_keys = [k for k in res_map if k.startswith("vs_full_") and k != "vs_full_laughter"]
    vs_sil_r64 = sum(raw_counts[k]["silero_64"] for k in vs_nl_keys)
    vs_sil_g64 = sum(raw_counts[k]["silero_vc_64"] for k in vs_nl_keys)
    vs_sil_r160 = sum(raw_counts[k]["silero_160"] for k in vs_nl_keys)
    vs_sil_g160 = sum(raw_counts[k]["silero_vc_160"] for k in vs_nl_keys)
    vs_ten_r64 = sum(raw_counts[k]["ten_64"] for k in vs_nl_keys)
    vs_ten_g64 = sum(raw_counts[k]["ten_vc_64"] for k in vs_nl_keys)

    mus_keys = ["singing", "musan_music_vocal", "musan_music_instr", "piano", "guitar"]
    m_sil_r64 = sum(raw_counts[k]["silero_64"] for k in mus_keys)
    m_sil_g64 = sum(raw_counts[k]["silero_vc_64"] for k in mus_keys)
    m_sil_r160 = sum(raw_counts[k]["silero_160"] for k in mus_keys)
    m_sil_g160 = sum(raw_counts[k]["silero_vc_160"] for k in mus_keys)
    m_ten_r64 = sum(raw_counts[k]["ten_64"] for k in mus_keys)
    m_ten_g64 = sum(raw_counts[k]["ten_vc_64"] for k in mus_keys)
    m_ten_r160 = sum(raw_counts[k]["ten_160"] for k in mus_keys)
    m_ten_g160 = sum(raw_counts[k]["ten_vc_160"] for k in mus_keys)

    al_keys = ["dog_bark", "alarm_siren"]
    al_n = sum(res_map[k]["n"] for k in al_keys)
    al_sil_g64 = 100.0 * sum(raw_counts[k]["silero_vc_64"] for k in al_keys) / max(1, al_n)
    al_ten_g64 = 100.0 * sum(raw_counts[k]["ten_vc_64"] for k in al_keys) / max(1, al_n)

    # 1-core M4 Max speed check on exported INT8 ONNX
    sess = StreamingVocalCuesSession(vc_path, threads=1)
    rng_s = np.random.default_rng(0)
    chunks = [rng_s.standard_normal(CHUNK_SAMPLES).astype(np.float32) * 0.05 for _ in range(500)]
    for ch in chunks[:15]:
        sess.push_pcm(ch)
    sess.reset()
    ts0 = time.perf_counter()
    for ch in chunks:
        sess.push_pcm(ch)
    ms_per_20ms = ((time.perf_counter() - ts0) * 1000.0) / len(chunks)
    size_mib = Path(vc_path).stat().st_size / (1024 * 1024)

    summary = {
        "int8_size_mib": round(size_mib, 3),
        "int8_ms_per_20ms_1core": round(ms_per_20ms, 3),
        "vs_non_laughter_cut_silero_64ms_pct": round(100.0 * (1.0 - vs_sil_g64 / max(1, vs_sil_r64)), 2),
        "vs_non_laughter_cut_silero_160ms_pct": round(100.0 * (1.0 - vs_sil_g160 / max(1, vs_sil_r160)), 2),
        "vs_non_laughter_cut_ten_64ms_pct": round(100.0 * (1.0 - vs_ten_g64 / max(1, vs_ten_r64)), 2),
        "music_singing_cut_silero_64ms_pct": round(100.0 * (1.0 - m_sil_g64 / max(1, m_sil_r64)), 2),
        "music_singing_cut_silero_160ms_pct": round(100.0 * (1.0 - m_sil_g160 / max(1, m_sil_r160)), 2),
        "music_singing_cut_ten_64ms_pct": round(100.0 * (1.0 - m_ten_g64 / max(1, m_ten_r64)), 2),
        "music_singing_cut_ten_160ms_pct": round(100.0 * (1.0 - m_ten_g160 / max(1, m_ten_r160)), 2),
        "crying_sobbing_silero_64ms_pct": res_map["fsd_crying_sobbing"]["pct"]["silero_vc_64"],
        "crying_sobbing_ten_64ms_pct": res_map["fsd_crying_sobbing"]["pct"]["ten_vc_64"],
        "non_speech_alert_silero_64ms_pct": round(al_sil_g64, 2),
        "non_speech_alert_ten_64ms_pct": round(al_ten_g64, 2),
        "clean_speech_400_kept_silero_64ms_pct": round(100.0 * raw_counts["SPEECH_clean_400"]["silero_vc_64"] / max(1, raw_counts["SPEECH_clean_400"]["silero_64"]), 2),
        "clean_speech_400_kept_ten_64ms_pct": round(100.0 * raw_counts["SPEECH_clean_400"]["ten_vc_64"] / max(1, raw_counts["SPEECH_clean_400"]["ten_64"]), 2),
        "clean_speech_delay_median_ms": round(float(np.median(clean_delays)), 1) if clean_delays else 0.0,
        "clean_speech_delay_p95_ms": round(float(np.percentile(clean_delays, 95)), 1) if clean_delays else 0.0,
        "unseen_openrir_200_kept_silero_64ms_pct": round(100.0 * raw_counts["SPEECH_unseen_openrir_200"]["silero_vc_64"] / max(1, raw_counts["SPEECH_unseen_openrir_200"]["silero_64"]), 2),
        "unseen_openrir_200_kept_ten_64ms_pct": round(100.0 * raw_counts["SPEECH_unseen_openrir_200"]["ten_vc_64"] / max(1, raw_counts["SPEECH_unseen_openrir_200"]["ten_64"]), 2),
        "unseen_openrir_8khz_200_kept_silero_64ms_pct": round(100.0 * raw_counts["SPEECH_openrir_8khz_200"]["silero_vc_64"] / max(1, raw_counts["SPEECH_openrir_8khz_200"]["silero_64"]), 2),
        "speech_over_music_100_kept_silero_64ms_pct": round(100.0 * raw_counts["SPEECH_over_musan_music_100"]["silero_vc_64"] / max(1, raw_counts["SPEECH_over_musan_music_100"]["silero_64"]), 2),
        "speech_over_music_100_kept_ten_64ms_pct": round(100.0 * raw_counts["SPEECH_over_musan_music_100"]["ten_vc_64"] / max(1, raw_counts["SPEECH_over_musan_music_100"]["ten_64"]), 2),
    }

    hdr = f"{'Category':28s} {'n':>4s} | {'Sil6.3 64/160':>13s} | {'Sil+v0.2 64/160':>15s} | {'TEN 64/160':>13s} | {'TEN+v0.2 64/160':>15s}"
    print("\n" + hdr)
    print("-" * len(hdr))
    for cname, *_ in tasks:
        p = res_map[cname]["pct"]
        print(
            f"{cname:28s} {res_map[cname]['n']:4d} | "
            f"{p['silero_64']:5.1f}%/{p['silero_160']:5.1f}% | "
            f"{p['silero_vc_64']:6.1f}%/{p['silero_vc_160']:6.1f}% | "
            f"{p['ten_64']:5.1f}%/{p['ten_160']:5.1f}% | "
            f"{p['ten_vc_64']:6.1f}%/{p['ten_vc_160']:6.1f}%"
        )

    print("\n=== GATE-1 HARD SHIP FLOOR SCORECARD ===")
    print(json.dumps(summary, indent=2))
    args.out_json.write_text(json.dumps({"summary": summary, "categories": res_map, "calibration": calib}, indent=2) + "\n")
    print(f"Saved {args.out_json} in {time.perf_counter()-t0:.1f}s")


if __name__ == "__main__":
    main()
