#!/usr/bin/env python3
"""Full 5,331-clip held-out Gate-1 accuracy & frame-level parity verification for native C99 kernel.

Runs both vocal_cues_v02_fp16.vcbin and vocal_cues_v02_q8.vcbin across the exact 5,331-clip
v0.2.0 held-out suite against Silero v6.3 & TEN-VAD v1.0.6, and measures frame-by-frame
probability diff against locked vocal_cues_streaming_fp32.onnx across every single clip.
"""

from __future__ import annotations

import argparse
import concurrent.futures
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
import soundfile as sf
from scipy.signal import butter, fftconvolve, resample_poly, sosfilt
from ten_vad import TenVad

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python"))

from vocal_cues.decode import BargeInGate
from vocal_cues.features import CHUNK_SAMPLES
from vocal_cues.native_runtime import NativeStreamingVocalCues
from vocal_cues.runtime import SileroVadSession, StreamingVocalCuesSession
from vocal_cues.taxonomy import (
    DEFAULT_CLASS_HANGOVER_FRAMES,
    DEFAULT_GATE_CLASS_THRESHOLDS,
    DEFAULT_GATE_SUPPRESS_CLASSES,
    DEFAULT_SPEECH_CONFIRM_THRESHOLD,
    DEFAULT_SPEECH_OVERRIDE_CLASSES,
    DEFAULT_SPEECH_OVERRIDE_THRESHOLD,
)

SR = 16000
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


def _make_gate() -> BargeInGate:
    return BargeInGate(
        vad_threshold=0.50,
        suppress_classes=DEFAULT_GATE_SUPPRESS_CLASSES,
        class_thresholds=dict(DEFAULT_GATE_CLASS_THRESHOLDS),
        class_hangover_frames=dict(DEFAULT_CLASS_HANGOVER_FRAMES),
        speech_confirm_threshold=DEFAULT_SPEECH_CONFIRM_THRESHOLD,
        speech_override_threshold=DEFAULT_SPEECH_OVERRIDE_THRESHOLD,
        speech_override_classes=DEFAULT_SPEECH_OVERRIDE_CLASSES,
    )


def _eval_worker(args_tuple):
    cname, wavs, sil_path, q8_path, fp16_path, ref_fp32_onnx, check_parity = args_tuple
    sil = SileroVadSession(sil_path, threads=1)
    ten = TenVad(hop_size=256, threshold=0.5)
    ns_q8 = NativeStreamingVocalCues(q8_path, idle_reset_frames=25)
    ns_fp16 = NativeStreamingVocalCues(fp16_path, idle_reset_frames=25)
    gate_q8 = _make_gate()
    gate_fp16 = _make_gate()

    ort_ref = None
    ns_q8_raw = None
    ns_fp16_raw = None
    if check_parity and ref_fp32_onnx:
        ort_ref = StreamingVocalCuesSession(ref_fp32_onnx, threads=1, idle_reset_frames=0, share_session=True)
        ns_q8_raw = NativeStreamingVocalCues(q8_path, idle_reset_frames=0)
        ns_fp16_raw = NativeStreamingVocalCues(fp16_path, idle_reset_frames=0)

    rng = np.random.default_rng(abs(hash(cname)) % (2**31 - 1))
    counts_q8 = defaultdict(int)
    counts_fp16 = defaultdict(int)
    delays_q8, delays_fp16 = [], []

    fp16_max_cue = 0.0
    fp16_max_sp = 0.0
    q8_max_cue = 0.0
    q8_max_sp = 0.0
    fp16_cue_sum = 0.0
    q8_cue_sum = 0.0
    n_frames_total = 0

    for w in wavs:
        pad = rng.standard_normal(8000).astype(np.float32) * 1e-3
        clip = np.concatenate([pad, w]).astype(np.float32)
        pcm_i16 = np.clip(np.round(clip * 32767.0), -32768, 32767).astype(np.int16)

        ns_q8.reset(); gate_q8.reset()
        ns_fp16.reset(); gate_fp16.reset()
        if ort_ref is not None:
            ort_ref.reset()
            ns_q8_raw.reset()
            ns_fp16_raw.reset()

        hist_q8, hist_fp16 = [], []
        for o in range(0, clip.size, CHUNK_SAMPLES):
            ch = clip[o : o + CHUNK_SAMPLES]
            if ch.size < CHUNK_SAMPLES:
                ch = np.pad(ch, (0, CHUNK_SAMPLES - ch.size))
            ch = np.ascontiguousarray(ch, dtype=np.float32)
            ch_rms = float(np.sqrt(np.mean(ch * ch)))

            cq, spq = ns_q8.step_chunk(ch)
            eff_q = gate_q8.push_frame(cq, speech_prob=spq, pcm_rms=ch_rms)
            sup_q, _ = gate_q8.suppressing_cue(eff_q)
            hist_q8.append(sup_q is None)

            cf, spf = ns_fp16.step_chunk(ch)
            eff_f = gate_fp16.push_frame(cf, speech_prob=spf, pcm_rms=ch_rms)
            sup_f, _ = gate_fp16.suppressing_cue(eff_f)
            hist_fp16.append(sup_f is None)

            if ort_ref is not None:
                cqr, spqr = ns_q8_raw.step_chunk(ch)
                cfr, spfr = ns_fp16_raw.step_chunk(ch)
                preds = ort_ref.push_pcm(ch)
                if preds:
                    pr = preds[0]
                    ref_c = pr.raw_probs
                    ref_s = float(pr.speech_prob)
                    df_c = float(np.max(np.abs(cfr - ref_c)))
                    df_s = abs(spfr - ref_s)
                    dq_c = float(np.max(np.abs(cqr - ref_c)))
                    dq_s = abs(spqr - ref_s)
                    if df_c > fp16_max_cue: fp16_max_cue = df_c
                    if df_s > fp16_max_sp: fp16_max_sp = df_s
                    if dq_c > q8_max_cue: q8_max_cue = dq_c
                    if dq_s > q8_max_sp: q8_max_sp = dq_s
                    fp16_cue_sum += float(np.mean(np.abs(cfr - ref_c)))
                    q8_cue_sum += float(np.mean(np.abs(cqr - ref_c)))
                    n_frames_total += 1

        # Silero v6.3 (32 ms)
        sil.reset()
        sil_raw, sil_q8, sil_fp16 = [], [], []
        for k, o in enumerate(range(0, clip.size - 512 + 1, 512)):
            vp = sil.step_window(clip[o : o + 512])
            v_on = vp >= 0.50
            sil_raw.append(v_on)
            ci = min(len(hist_q8) - 1, max(0, int(((k + 1) * 512) / 320.0) + 1))
            sil_q8.append(v_on and hist_q8[ci])
            sil_fp16.append(v_on and hist_fp16[ci])

        # TEN-VAD v1.0.6 (16 ms)
        ten_raw, ten_q8, ten_fp16 = [], [], []
        for k, o in enumerate(range(0, pcm_i16.size - 256 + 1, 256)):
            tp, tf = ten.process(pcm_i16[o : o + 256])
            active = bool(tf == 1 or tp >= 0.50)
            ten_raw.append(active)
            ci = min(len(hist_q8) - 1, max(0, int(((k + 1) * 256) / 320.0) + 1))
            ten_q8.append(active and hist_q8[ci])
            ten_fp16.append(active and hist_fp16[ci])

        for cnt, s_g, t_g, dlys in [
            (counts_q8, sil_q8, ten_q8, delays_q8),
            (counts_fp16, sil_fp16, ten_fp16, delays_fp16),
        ]:
            cnt["silero_64"] += int(_max_run(sil_raw) >= 2)
            cnt["silero_160"] += int(_max_run(sil_raw) >= 5)
            cnt["silero_vc_64"] += int(_max_run(s_g) >= 2)
            cnt["silero_vc_160"] += int(_max_run(s_g) >= 5)
            cnt["ten_64"] += int(_max_run(ten_raw) >= 4)
            cnt["ten_160"] += int(_max_run(ten_raw) >= 10)
            cnt["ten_vc_64"] += int(_max_run(t_g) >= 4)
            cnt["ten_vc_160"] += int(_max_run(t_g) >= 10)
            ir = _first_run(sil_raw, 2)
            ig = _first_run(s_g, 2)
            if ir is not None and ig is not None:
                dlys.append(max(0.0, (ig - ir) * 32.0))

    parity = {
        "n_frames": n_frames_total,
        "fp16_max_cue": fp16_max_cue,
        "fp16_max_sp": fp16_max_sp,
        "fp16_mean_cue": fp16_cue_sum / max(1, n_frames_total),
        "q8_max_cue": q8_max_cue,
        "q8_max_sp": q8_max_sp,
        "q8_mean_cue": q8_cue_sum / max(1, n_frames_total),
    }
    return cname, len(wavs), dict(counts_q8), dict(counts_fp16), delays_q8, delays_fp16, parity


def _summarize(res_counts: dict[str, dict[str, int]], cat_n: dict[str, int], clean_delays: list[float]) -> dict[str, float]:
    vs_nl = [k for k in res_counts if k.startswith("vs_full_") and k != "vs_full_laughter"]
    mus = ["singing", "musan_music_vocal", "musan_music_instr", "piano", "guitar"]
    al = ["dog_bark", "alarm_siren"]
    al_n = sum(cat_n[k] for k in al)
    return {
        "vs_non_laughter_cut_silero_64ms_pct": round(100.0 * (1.0 - sum(res_counts[k]["silero_vc_64"] for k in vs_nl) / max(1, sum(res_counts[k]["silero_64"] for k in vs_nl))), 2),
        "vs_non_laughter_cut_silero_160ms_pct": round(100.0 * (1.0 - sum(res_counts[k]["silero_vc_160"] for k in vs_nl) / max(1, sum(res_counts[k]["silero_160"] for k in vs_nl))), 2),
        "vs_non_laughter_cut_ten_64ms_pct": round(100.0 * (1.0 - sum(res_counts[k]["ten_vc_64"] for k in vs_nl) / max(1, sum(res_counts[k]["ten_64"] for k in vs_nl))), 2),
        "music_singing_cut_silero_64ms_pct": round(100.0 * (1.0 - sum(res_counts[k]["silero_vc_64"] for k in mus) / max(1, sum(res_counts[k]["silero_64"] for k in mus))), 2),
        "music_singing_cut_ten_64ms_pct": round(100.0 * (1.0 - sum(res_counts[k]["ten_vc_64"] for k in mus) / max(1, sum(res_counts[k]["ten_64"] for k in mus))), 2),
        "crying_sobbing_silero_64ms_pct": round(100.0 * res_counts["fsd_crying_sobbing"]["silero_vc_64"] / max(1, cat_n["fsd_crying_sobbing"]), 2),
        "non_speech_alert_silero_64ms_pct": round(100.0 * sum(res_counts[k]["silero_vc_64"] for k in al) / max(1, al_n), 2),
        "clean_speech_400_kept_silero_64ms_pct": round(100.0 * res_counts["SPEECH_clean_400"]["silero_vc_64"] / max(1, res_counts["SPEECH_clean_400"]["silero_64"]), 2),
        "clean_speech_400_kept_ten_64ms_pct": round(100.0 * res_counts["SPEECH_clean_400"]["ten_vc_64"] / max(1, res_counts["SPEECH_clean_400"]["ten_64"]), 2),
        "clean_speech_delay_median_ms": round(float(np.median(clean_delays)), 1) if clean_delays else 0.0,
        "clean_speech_delay_p95_ms": round(float(np.percentile(clean_delays, 95)), 1) if clean_delays else 0.0,
        "unseen_openrir_200_kept_silero_64ms_pct": round(100.0 * res_counts["SPEECH_unseen_openrir_200"]["silero_vc_64"] / max(1, res_counts["SPEECH_unseen_openrir_200"]["silero_64"]), 2),
        "unseen_openrir_8khz_200_kept_silero_64ms_pct": round(100.0 * res_counts["SPEECH_openrir_8khz_200"]["silero_vc_64"] / max(1, res_counts["SPEECH_openrir_8khz_200"]["silero_64"]), 2),
        "speech_over_music_100_kept_silero_64ms_pct": round(100.0 * res_counts["SPEECH_over_musan_music_100"]["silero_vc_64"] / max(1, res_counts["SPEECH_over_musan_music_100"]["silero_64"]), 2),
        "speech_over_music_100_kept_ten_64ms_pct": round(100.0 * res_counts["SPEECH_over_musan_music_100"]["ten_vc_64"] / max(1, res_counts["SPEECH_over_musan_music_100"]["ten_64"]), 2),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", type=Path, default=Path.home() / ".cache/vocal-cues-v02-data")
    ap.add_argument("--q8", type=Path, required=True)
    ap.add_argument("--fp16", type=Path, required=True)
    ap.add_argument("--ref-fp32-onnx", type=Path, default=Path.home() / ".cache/vocal-cues-v02-run2/onnx_v02/vocal_cues_streaming_fp32.onnx")
    ap.add_argument("--check-parity", action="store_true")
    ap.add_argument("--out-json", type=Path, required=True)
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()

    t0 = time.perf_counter()
    sil_path = str(args.data_dir / "baselines" / "silero_vad.onnx")

    fsd_eval = json.loads((args.data_dir / "fsd50k" / "manifest_eval.json").read_text())
    vs_test = json.loads((args.data_dir / "vocalsound" / "manifest_test.json").read_text())
    mus_test = json.loads((args.data_dir / "musan_music" / "manifest_test.json").read_text())
    ls_test = json.loads((args.data_dir / "librispeech" / "manifest_test_clean.json").read_text())
    ami_test = json.loads((args.data_dir / "ami" / "manifest_test.json").read_text())
    rir_test_man = json.loads((args.data_dir / "rirs_test" / "manifest.json").read_text())
    test_rirs = [_load_wav(r["path"], max_s=1.5) for r in rir_test_man]

    cat_wavs: dict[str, list[np.ndarray]] = defaultdict(list)
    for r in fsd_eval:
        lbls = set(r.get("raw_labels", []))
        if lbls & SPEECH_EXCL:
            continue
        for cname, cset in FSD_CATEGORIES.items():
            if len(cat_wavs[cname]) < 50 and (lbls & cset):
                cat_wavs[cname].append(_load_wav(r["path"], max_s=6.0))
    for r in vs_test:
        cat_wavs[f"vs_full_{r['label']}"].append(_load_wav(r["path"], max_s=6.0))
    for r in mus_test:
        k = "musan_music_vocal" if r.get("is_vocal_music") else "musan_music_instr"
        cat_wavs[k].append(_load_wav(r["path"], max_s=6.0))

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

    rng = random.Random(20261231)
    som_100 = []
    mus_wavs = [_load_wav(r["path"], max_s=6.0) for r in mus_test]
    for i in range(min(100, len(speech_400), len(mus_wavs))):
        ws, wm = speech_400[i], mus_wavs[i]
        L = min(ws.size, 5 * SR)
        ws = ws[:L]
        wm = np.tile(wm, int(math.ceil(L / wm.size)))[:L] if wm.size < L else wm[:L]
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
    ref_str = str(args.ref_fp32_onnx) if args.check_parity else ""
    tasks = [(c, cat_wavs[c], sil_path, str(args.q8), str(args.fp16), ref_str, args.check_parity) for c in order if cat_wavs.get(c)]
    total_clips = sum(len(t[1]) for t in tasks)
    print(f"Running full Gate-1 native C99 eval across {total_clips} unseen clips ({len(tasks)} categories, parity={args.check_parity})...", flush=True)

    counts_q8, counts_fp16, cat_n = {}, {}, {}
    delays_q8, delays_fp16 = [], []
    p_agg = {"n_frames": 0, "fp16_max_cue": 0.0, "fp16_max_sp": 0.0, "q8_max_cue": 0.0, "q8_max_sp": 0.0, "fp16_wsum": 0.0, "q8_wsum": 0.0}

    with concurrent.futures.ProcessPoolExecutor(max_workers=args.workers) as ex:
        for cname, n, cq, cf, dq, df, par in ex.map(_eval_worker, tasks):
            cat_n[cname] = n
            counts_q8[cname] = cq
            counts_fp16[cname] = cf
            if cname == "SPEECH_clean_400":
                delays_q8, delays_fp16 = dq, df
            nf = par["n_frames"]
            p_agg["n_frames"] += nf
            p_agg["fp16_max_cue"] = max(p_agg["fp16_max_cue"], par["fp16_max_cue"])
            p_agg["fp16_max_sp"] = max(p_agg["fp16_max_sp"], par["fp16_max_sp"])
            p_agg["q8_max_cue"] = max(p_agg["q8_max_cue"], par["q8_max_cue"])
            p_agg["q8_max_sp"] = max(p_agg["q8_max_sp"], par["q8_max_sp"])
            p_agg["fp16_wsum"] += par["fp16_mean_cue"] * nf
            p_agg["q8_wsum"] += par["q8_mean_cue"] * nf

    parity_out = {
        "n_clips": total_clips,
        "n_frames": p_agg["n_frames"],
        "fp16_vs_fp32_onnx_max_cue": round(p_agg["fp16_max_cue"], 6),
        "fp16_vs_fp32_onnx_max_sp": round(p_agg["fp16_max_sp"], 6),
        "fp16_vs_fp32_onnx_mae_cue": round(p_agg["fp16_wsum"] / max(1, p_agg["n_frames"]), 6),
        "q8_vs_fp32_onnx_max_cue": round(p_agg["q8_max_cue"], 6),
        "q8_vs_fp32_onnx_max_sp": round(p_agg["q8_max_sp"], 6),
        "q8_vs_fp32_onnx_mae_cue": round(p_agg["q8_wsum"] / max(1, p_agg["n_frames"]), 6),
    }

    out = {
        "n_clips": total_clips,
        "elapsed_s": round(time.perf_counter() - t0, 1),
        "q8_summary": _summarize(counts_q8, cat_n, delays_q8),
        "fp16_summary": _summarize(counts_fp16, cat_n, delays_fp16),
        "parity_vs_fp32_onnx": parity_out,
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
