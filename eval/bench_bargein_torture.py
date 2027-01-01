#!/usr/bin/env python3
"""Reference-grade 1-command Barge-In Torture Benchmark (`bargein-torture-v1.1`, `--legacy-v1-filter` parity).

Evaluates real 2026 production voice-agent barge-in failure modes on strictly held-out
open-source test audio (zero train/val overlap, deterministic seed, matched operating points):

  Suite 1 — Residual TTS Acoustic Echo / AEC Leakage (120 clips):
    - aec_residual_pure (60): direct-path-canceled OpenRIR late tail + nonlinear speaker
      soft-clipping + bandpass AEC residual (measures false self-barge-in rate).
    - aec_residual_doubletalk (60): near-field user speech interrupting over residual echo
      at +5..+11 dB SNR (measures double-talk barge-in preservation & latency).

  Suite 2 — Background TV / Podcast / Music Cross-Talk (120 clips):
    - tv_podcast_crosstalk_bg (60): distant reverberant TV/music/singing/applause bed with
      no near-field user (measures false barge-in rate).
    - tv_podcast_user_bargein (60): near-field user speech starting after 0.8 s over
      reverberant TV/music bed at +5..+11 dB SNR (measures true barge-in preservation & latency).

  Suite 3 — Mid-Sentence Cough / Throat-Clear / Laugh Overlap (120 clips):
    - cough_prespeech_bleed (40): cough/throat-clear followed 180-320 ms later by real
      user speech (measures pre-speech false-trigger suppression AND post-cough speech
      preservation / hangover recovery).
    - cough_midsentence_overlap (40): speech -> cough/throat-clear -> speech splice
      (measures initial barge-in & post-cough recovery).
    - nonlaughter_vs_laughter (40): 20 non-laughter burst clips (must suppress) + 20
      laughter clips (preserved under default natural-backchannel gate).

  Suite 4 — 150 ms Turn-Taking & Barge-In Reaction Latency (80 clips):
    - turn_taking_clean (40) & turn_taking_reverb (40): exact energy-aligned speech onset
      reporting onset-to-barge-in p50 / p90 / p95 ms and % <= 150 ms across Silero v6.3 raw,
      TEN-VAD v1.0.6 raw, and paired vocal-cues native Q4 v4 & Q8 v3.

Usage:
    python eval/bench_bargein_torture.py \
      --data-dir ~/.cache/vocal-cues-v02-data \
      --q4 path/to/vocal_cues_v02_q4.vcbin \
      --q8 path/to/vocal_cues_v02_q8.vcbin \
      --out-json bench/bargein_torture_bench.json

Apache-2.0 — Lumonopolis / vocal-cues
"""

from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import math
import os
import random
import sys
import time
from pathlib import Path
from typing import TYPE_CHECKING, Any

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "python") not in sys.path:
    sys.path.insert(0, str(ROOT / "python"))

from vocal_cues.taxonomy import (
    DEFAULT_CLASS_HANGOVER_FRAMES,
    DEFAULT_GATE_CLASS_THRESHOLDS,
    DEFAULT_GATE_SUPPRESS_CLASSES,
    DEFAULT_SPEECH_CONFIRM_THRESHOLD,
    DEFAULT_SPEECH_OVERRIDE_CLASSES,
    DEFAULT_SPEECH_OVERRIDE_THRESHOLD,
    VOCALSOUND_TO_CLASS,
)

if TYPE_CHECKING:
    import numpy as np
    from vocal_cues.decode import BargeInGate

SCHEMA_VERSION = "bargein-torture-v1.1"
LEGACY_V1_SCHEMA_VERSION = "bargein-torture-v1"
SR = 16000
TARGET_LATENCY_MS = 150.0


def _canonical_vs_label(raw: Any) -> str:
    s = str(raw).strip().lower()
    return VOCALSOUND_TO_CLASS.get(s, s)


def select_vocalsound_rows(
    vs_rows: list[dict[str, Any]],
    target_classes: tuple[str, ...],
    *,
    legacy_v1_filter: bool = False,
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """Select VocalSound rows matching target canonical classes and guard against empty class matches."""
    if legacy_v1_filter:
        legacy_set = {"throatclearing" if c == "throat_clearing" else c for c in target_classes}
        matched = [r for r in vs_rows if str(r.get("label", "")) in legacy_set]
        counts = {
            c: sum(1 for r in matched if str(r.get("label", "")) == ("throatclearing" if c == "throat_clearing" else c))
            for c in target_classes
        }
        return matched, counts

    target_set = {_canonical_vs_label(c) for c in target_classes}
    matched: list[dict[str, Any]] = []
    counts: dict[str, int] = {c: 0 for c in target_set}
    for row in vs_rows:
        canon = _canonical_vs_label(row.get("label", ""))
        if canon in target_set:
            matched.append(row)
            counts[canon] += 1
    empty = sorted(c for c, n in counts.items() if n == 0)
    if empty:
        avail = sorted({str(r.get("label", "")) for r in vs_rows})
        raise ValueError(
            f"VocalSound label filter matched 0 rows for required class(es) {empty}; "
            f"available manifest labels: {avail}"
        )
    return matched, counts


def _assert_held_out_manifest(path: Path) -> None:
    s = str(path).lower()
    for bad in ("train", "manifest_val", "dev_clean", "rirs_val"):
        if bad in s:
            raise AssertionError(f"Leakage guard tripped: non-test manifest referenced: {path}")


def _load_wav(path: str | Path, max_s: float = 6.0) -> np.ndarray:
    import numpy as np
    import soundfile as sf
    from scipy.signal import resample_poly

    w, sr = sf.read(str(path), dtype="float32", always_2d=False)
    if w.ndim > 1:
        w = w.mean(axis=-1)
    if sr != SR:
        g = int(np.gcd(sr, SR))
        w = resample_poly(w, SR // g, sr // g).astype(np.float32)
    w = np.nan_to_num(w[: int(max_s * SR)], nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
    return w


def _rms(x: np.ndarray) -> float:
    import numpy as np

    return float(np.sqrt(np.mean(x * x) + 1e-12))


def _trim_active_onset(w: np.ndarray, lead_ms: float = 20.0) -> np.ndarray:
    """Trim leading silence so ground-truth onset begins deterministically at lead_ms."""
    import numpy as np

    frame = 160  # 10 ms
    peak = float(np.max(np.abs(w)))
    if peak < 1e-4:
        return w
    thr = max(0.015, 0.08 * peak)
    onset = 0
    for i in range(0, max(1, w.size - frame), frame):
        if _rms(w[i : i + frame]) >= thr:
            onset = max(0, i - int(lead_ms * SR / 1000.0))
            break
    return w[onset:]


def _norm_rms(w: np.ndarray, target_rms: float) -> np.ndarray:
    import numpy as np

    r = _rms(w)
    if r < 1e-7:
        return np.zeros_like(w, dtype=np.float32)
    return np.clip(w * (target_rms / r), -0.95, 0.95).astype(np.float32)


def _make_aec_residual(far_speech: np.ndarray, rir: np.ndarray, sos_bp: np.ndarray, rng: random.Random) -> np.ndarray:
    """Simulate realistic nonlinear + late-reverb residual TTS echo after linear AEC (12-18 dB ERLE)."""
    import numpy as np
    from scipy.signal import fftconvolve, sosfilt

    # Nonlinear speaker soft-clipping (cannot be canceled by linear AEC)
    drive = rng.uniform(2.5, 4.5)
    nl = np.tanh(drive * _norm_rms(far_speech, 0.25)) / drive
    # Linear AEC cancels direct path (first ~16 ms of RIR) by 16-22 dB, leaving late room tail
    rir_res = rir.copy().astype(np.float32)
    direct_n = min(rir_res.size, int(0.018 * SR))
    erle_lin = 10.0 ** (-rng.uniform(16.0, 22.0) / 20.0)
    rir_res[:direct_n] *= erle_lin
    tail = fftconvolve(nl, rir_res, mode="full")[: far_speech.size].astype(np.float32)
    # Add small nonlinear harmonic leak + speaker/mic bandpass
    res = sosfilt(sos_bp, tail + 0.15 * (nl * nl * nl)).astype(np.float32)
    target_rms = 10.0 ** (rng.uniform(-24.0, -16.0) / 20.0)
    return _norm_rms(res, target_rms)


def _make_gate() -> BargeInGate:
    from vocal_cues.decode import BargeInGate

    return BargeInGate(
        vad_threshold=0.50,
        suppress_classes=DEFAULT_GATE_SUPPRESS_CLASSES,
        class_thresholds=dict(DEFAULT_GATE_CLASS_THRESHOLDS),
        class_hangover_frames=dict(DEFAULT_CLASS_HANGOVER_FRAMES),
        speech_confirm_threshold=DEFAULT_SPEECH_CONFIRM_THRESHOLD,
        speech_override_threshold=DEFAULT_SPEECH_OVERRIDE_THRESHOLD,
        speech_override_classes=DEFAULT_SPEECH_OVERRIDE_CLASSES,
    )


def _has_run_in_window(flags: list[bool], hop_ms: float, min_run: int, start_ms: float, end_ms: float) -> bool:
    s_idx = max(0, int(math.floor(start_ms / hop_ms)))
    e_idx = min(len(flags), int(math.ceil(end_ms / hop_ms)))
    cur = 0
    for i in range(s_idx, e_idx):
        cur = cur + 1 if flags[i] else 0
        if cur >= min_run:
            return True
    return False


def _first_run_after(flags: list[bool], hop_ms: float, min_run: int, start_ms: float) -> float | None:
    s_idx = max(0, int(math.floor(start_ms / hop_ms)))
    cur = 0
    for i in range(s_idx, len(flags)):
        cur = cur + 1 if flags[i] else 0
        if cur >= min_run:
            return (i + 1) * hop_ms - start_ms
    return None


def _eval_suite_worker(args_tuple: tuple[Any, ...]) -> tuple[str, dict[str, Any]]:
    import numpy as np
    from ten_vad import TenVad
    from vocal_cues.features import CHUNK_SAMPLES
    from vocal_cues.native_runtime import NativeStreamingVocalCues
    from vocal_cues.runtime import SileroVadSession

    suite_name, items, sil_path, q4_path, q4q8_path, q8_path = args_tuple
    sil = SileroVadSession(sil_path, threads=1)
    ten = TenVad(hop_size=256, threshold=0.5)
    vc_specs = [
        (tag, NativeStreamingVocalCues(p, idle_reset_frames=25), _make_gate())
        for tag, p in (("q4", q4_path), ("q4q8", q4q8_path), ("q8", q8_path))
        if p
    ]

    models = ["silero_raw", "ten_raw"]
    for tag, _, _ in vc_specs:
        models.extend([f"silero_vc_{tag}", f"ten_vc_{tag}"])

    # Per-model stats accumulator
    st: dict[str, dict[str, Any]] = {
        m: {
            "n": 0,
            "triggered_64ms": 0,
            "triggered_160ms": 0,
            "pre_triggered_64ms": 0,
            "post_triggered_64ms": 0,
            "latencies_ms": [],
        }
        for m in models
    }

    for clip, meta in items:
        assert clip.dtype == np.float32 and np.all(np.isfinite(clip))
        assert float(np.max(np.abs(clip))) <= 1.0001
        dur_ms = (clip.size / SR) * 1000.0
        pcm_i16 = np.clip(np.round(clip * 32767.0), -32768, 32767).astype(np.int16)

        raw_chunks: dict[str, list[tuple[np.ndarray, float, float]]] = {}
        for tag, ns, _ in vc_specs:
            ns.reset()
            raw_chunks[tag] = []

        for o in range(0, clip.size, CHUNK_SAMPLES):
            ch = clip[o : o + CHUNK_SAMPLES]
            if ch.size < CHUNK_SAMPLES:
                ch = np.pad(ch, (0, CHUNK_SAMPLES - ch.size))
            ch = np.ascontiguousarray(ch, dtype=np.float32)
            ch_rms = float(np.sqrt(np.mean(ch * ch)))
            for tag, ns, _ in vc_specs:
                c, sp = ns.step_chunk(ch)
                raw_chunks[tag].append((c.copy(), float(sp), ch_rms))

        # Strictly causal online alignment: at VAD window ending at sample `(k + 1) * hop`,
        # only feed completed 20 ms vocal-cues chunks with end <= `(k + 1) * hop` (zero future peek).
        # Silero v6.3 (32 ms hop)
        sil.reset()
        flags_map: dict[str, tuple[list[bool], float, int, int]] = {}
        sil_raw: list[bool] = []
        sil_vc: dict[str, list[bool]] = {tag: [] for tag, _, _ in vc_specs}
        sil_fed: dict[str, int] = {tag: 0 for tag, _, _ in vc_specs}
        for _, _, gate in vc_specs:
            gate.reset()
        for k, o in enumerate(range(0, clip.size - 512 + 1, 512)):
            vp = sil.step_window(clip[o : o + 512])
            sil_raw.append(vp >= 0.50)
            n_avail = ((k + 1) * 512) // CHUNK_SAMPLES
            for tag, _, gate in vc_specs:
                chunks = raw_chunks[tag]
                limit = min(len(chunks), n_avail)
                while sil_fed[tag] < limit:
                    rc, rsp, rrms = chunks[sil_fed[tag]]
                    gate.push_frame(rc, speech_prob=rsp, pcm_rms=rrms)
                    sil_fed[tag] += 1
                sil_vc[tag].append(gate.allow_barge_in(vp, gate.effective_probs()))

        flags_map["silero_raw"] = (sil_raw, 32.0, 2, 5)
        for tag, _, _ in vc_specs:
            flags_map[f"silero_vc_{tag}"] = (sil_vc[tag], 32.0, 2, 5)

        # TEN-VAD v1.0.6 (16 ms hop)
        ten_raw: list[bool] = []
        ten_vc: dict[str, list[bool]] = {tag: [] for tag, _, _ in vc_specs}
        ten_fed: dict[str, int] = {tag: 0 for tag, _, _ in vc_specs}
        for _, _, gate in vc_specs:
            gate.reset()
        for k, o in enumerate(range(0, pcm_i16.size - 256 + 1, 256)):
            tp, tf = ten.process(pcm_i16[o : o + 256])
            active = bool(tf == 1 or tp >= 0.50)
            ten_raw.append(active)
            n_avail = ((k + 1) * 256) // CHUNK_SAMPLES
            for tag, _, gate in vc_specs:
                chunks = raw_chunks[tag]
                limit = min(len(chunks), n_avail)
                while ten_fed[tag] < limit:
                    rc, rsp, rrms = chunks[ten_fed[tag]]
                    gate.push_frame(rc, speech_prob=rsp, pcm_rms=rrms)
                    ten_fed[tag] += 1
                ten_vc[tag].append(gate.allow_barge_in(1.0 if active else 0.0, gate.effective_probs()))

        flags_map["ten_raw"] = (ten_raw, 16.0, 4, 10)
        for tag, _, _ in vc_specs:
            flags_map[f"ten_vc_{tag}"] = (ten_vc[tag], 16.0, 4, 10)

        onset_ms = meta.get("onset_ms")
        pre_end_ms = meta.get("pre_end_ms")
        post_start_ms = meta.get("post_start_ms")

        for m, (fl, hop, r64, r160) in flags_map.items():
            s = st[m]
            s["n"] += 1
            if onset_ms is not None:
                s["triggered_64ms"] += int(_has_run_in_window(fl, hop, r64, onset_ms, dur_ms))
                s["triggered_160ms"] += int(_has_run_in_window(fl, hop, r160, onset_ms, dur_ms))
                lat = _first_run_after(fl, hop, r64, onset_ms)
                if lat is not None:
                    s["latencies_ms"].append(max(0.0, lat))
            else:
                s["triggered_64ms"] += int(_has_run_in_window(fl, hop, r64, 0.0, dur_ms))
                s["triggered_160ms"] += int(_has_run_in_window(fl, hop, r160, 0.0, dur_ms))
            if pre_end_ms is not None:
                s["pre_triggered_64ms"] += int(_has_run_in_window(fl, hop, r64, 0.0, pre_end_ms))
            if post_start_ms is not None:
                s["post_triggered_64ms"] += int(_has_run_in_window(fl, hop, r64, post_start_ms, dur_ms))

    # Summarize per-model metrics
    summary: dict[str, Any] = {}
    for m, s in st.items():
        n = max(1, s["n"])
        lats = s["latencies_ms"]
        row: dict[str, Any] = {
            "n": s["n"],
            "trigger_rate_64ms_pct": round(100.0 * s["triggered_64ms"] / n, 2),
            "trigger_rate_160ms_pct": round(100.0 * s["triggered_160ms"] / n, 2),
        }
        if s["pre_triggered_64ms"] or suite_name in ("cough_prespeech_bleed", "cough_midsentence_overlap", "aec_residual_doubletalk", "tv_podcast_user_bargein"):
            row["pre_window_false_trigger_pct"] = round(100.0 * s["pre_triggered_64ms"] / n, 2)
        if suite_name == "cough_midsentence_overlap":
            row["post_cough_recovery_pct"] = round(100.0 * s["post_triggered_64ms"] / n, 2)
        if lats:
            arr = np.array(lats, dtype=np.float64)
            row["onset_latency_p50_ms"] = round(float(np.percentile(arr, 50)), 1)
            row["onset_latency_p90_ms"] = round(float(np.percentile(arr, 90)), 1)
            row["onset_latency_p95_ms"] = round(float(np.percentile(arr, 95)), 1)
            row["onset_within_150ms_pct"] = round(100.0 * float(np.mean(arr <= TARGET_LATENCY_MS)), 2)
        summary[m] = row
    return suite_name, summary


def build_torture_suites(
    data_dir: Path,
    seed: int,
    *,
    legacy_v1_filter: bool = False,
    return_diagnostics: bool = False,
) -> tuple[Any, ...]:
    import numpy as np
    from scipy.signal import butter, fftconvolve, sosfilt

    rng = random.Random(seed)
    np_rng = np.random.default_rng(seed)

    manifests = {
        "ls": data_dir / "librispeech" / "manifest_test_clean.json",
        "ami": data_dir / "ami" / "manifest_test.json",
        "vs": data_dir / "vocalsound" / "manifest_test.json",
        "mus": data_dir / "musan_music" / "manifest_test.json",
        "fsd": data_dir / "fsd50k" / "manifest_eval.json",
        "rir": data_dir / "rirs_test" / "manifest.json",
    }
    for mp in manifests.values():
        _assert_held_out_manifest(mp)
        if not mp.is_file():
            raise FileNotFoundError(f"Missing required held-out manifest: {mp}")

    ls_rows = json.loads(manifests["ls"].read_text())
    ami_rows = json.loads(manifests["ami"].read_text())
    vs_rows = json.loads(manifests["vs"].read_text())
    mus_rows = json.loads(manifests["mus"].read_text())
    fsd_rows = json.loads(manifests["fsd"].read_text())
    rir_rows = json.loads(manifests["rir"].read_text())

    active_schema = LEGACY_V1_SCHEMA_VERSION if legacy_v1_filter else SCHEMA_VERSION
    # Deterministic fingerprint of exact held-out manifests
    h = hashlib.sha256()
    for k in sorted(manifests):
        h.update(manifests[k].read_bytes())
    h.update(f"seed={seed};schema={active_schema}".encode())
    fingerprint = h.hexdigest()[:16]

    rirs = [_load_wav(r["path"], max_s=1.2) for r in rir_rows[:80]]
    speech_pool = [_trim_active_onset(_load_wav(r["path"], max_s=4.5)) for r in (ls_rows[:140] + ami_rows[:80])]
    speech_pool = [w for w in speech_pool if w.size >= int(1.6 * SR)]
    far_speech_pool = [_trim_active_onset(_load_wav(r["path"], max_s=4.0)) for r in ls_rows[140:260]]
    far_speech_pool = [w for w in far_speech_pool if w.size >= int(1.5 * SR)]

    cough_rows, cough_counts = select_vocalsound_rows(
        vs_rows, ("cough", "throat_clearing"), legacy_v1_filter=legacy_v1_filter
    )
    nonlaugh_rows, nonlaugh_counts = select_vocalsound_rows(
        vs_rows, ("cough", "throat_clearing", "sneeze", "sniff"), legacy_v1_filter=legacy_v1_filter
    )
    laugh_rows, laugh_counts = select_vocalsound_rows(
        vs_rows, ("laughter",), legacy_v1_filter=legacy_v1_filter
    )
    vs_cough = [_trim_active_onset(_load_wav(r["path"], max_s=2.5)) for r in cough_rows]
    vs_nonlaugh = [_trim_active_onset(_load_wav(r["path"], max_s=2.5)) for r in nonlaugh_rows]
    vs_laugh = [_trim_active_onset(_load_wav(r["path"], max_s=2.5)) for r in laugh_rows]
    diagnostics = {
        "schema_version": active_schema,
        "legacy_v1_filter": bool(legacy_v1_filter),
        "vs_cough_pool_counts": cough_counts,
        "vs_nonlaugh_pool_counts": nonlaugh_counts,
        "vs_laugh_pool_counts": laugh_counts,
        "s3a_prespeech_40_counts": {
            c: sum(1 for r in cough_rows[:40] if _canonical_vs_label(r.get("label", "")) == c)
            for c in ("cough", "throat_clearing")
        },
        "s3b_midsentence_40_counts": {
            c: sum(1 for r in cough_rows[40:80] if _canonical_vs_label(r.get("label", "")) == c)
            for c in ("cough", "throat_clearing")
        },
        "s3c_nonlaugh_20_counts": {
            c: sum(1 for r in nonlaugh_rows[:20] if _canonical_vs_label(r.get("label", "")) == c)
            for c in ("cough", "throat_clearing", "sneeze", "sniff")
        },
    }

    mus_pool = [_load_wav(r["path"], max_s=5.0) for r in mus_rows[:80]]
    tv_bg_fsd = []
    for r in fsd_rows:
        lbls = set(r.get("raw_labels", []))
        if lbls & {"Singing", "Female_singing", "Male_singing", "Applause", "Clapping", "Cheering"} and not (lbls & {"Speech", "Conversation"}):
            tv_bg_fsd.append(_load_wav(r["path"], max_s=4.5))
            if len(tv_bg_fsd) >= 40:
                break

    sos_aec = butter(4, [250.0, 3400.0], btype="bandpass", fs=SR, output="sos")
    sos_tv = butter(3, [180.0, 4200.0], btype="bandpass", fs=SR, output="sos")

    def _room_tone(n: int) -> np.ndarray:
        return (np_rng.standard_normal(n) * 1.2e-3).astype(np.float32)

    suites: dict[str, list[tuple[np.ndarray, dict[str, Any]]]] = {}

    # Suite 1a: Pure residual TTS acoustic echo / AEC leakage (60 clips, NO user speech)
    s1a = []
    for i in range(60):
        far = far_speech_pool[i % len(far_speech_pool)][: int(2.8 * SR)]
        rir = rirs[i % len(rirs)]
        res = _make_aec_residual(far, rir, sos_aec, rng)
        clip = np.concatenate([_room_tone(int(0.5 * SR)), res]).astype(np.float32)
        s1a.append((np.clip(clip, -0.95, 0.95), {}))
    suites["aec_residual_pure"] = s1a

    # Suite 1b: Double-talk — near-field user speech interrupting over residual AEC echo (60 clips)
    s1b = []
    for i in range(60):
        far = far_speech_pool[(i + 60) % len(far_speech_pool)]
        usr = speech_pool[i % len(speech_pool)][: int(2.2 * SR)]
        L = int(3.0 * SR)
        far_rep = np.tile(far, int(math.ceil(L / far.size)))[:L]
        res = _make_aec_residual(far_rep, rirs[(i + 17) % len(rirs)], sos_aec, rng)
        onset_samp = int(0.8 * SR)
        snr_db = rng.uniform(5.0, 11.0)
        usr_rms = _rms(res) * (10.0 ** (snr_db / 20.0))
        usr_s = _norm_rms(usr, max(0.06, usr_rms))
        mix = res.copy()
        end_s = min(L, onset_samp + usr_s.size)
        mix[onset_samp:end_s] += usr_s[: end_s - onset_samp]
        pk = float(np.max(np.abs(mix)))
        if pk > 0.95:
            mix = mix * (0.92 / pk)
        s1b.append((mix.astype(np.float32), {"onset_ms": 800.0, "pre_end_ms": 740.0}))
    suites["aec_residual_doubletalk"] = s1b

    # Suite 2a: Background TV / podcast / music cross-talk (60 clips, NO near-field user)
    s2a = []
    for i in range(60):
        bed_src = mus_pool[i % len(mus_pool)] if (i % 2 == 0 or not tv_bg_fsd) else tv_bg_fsd[i % len(tv_bg_fsd)]
        L = int(3.0 * SR)
        bed = np.tile(bed_src, int(math.ceil(L / max(1, bed_src.size))))[:L]
        rir = rirs[(i + 31) % len(rirs)]
        bed_rev = fftconvolve(bed, rir, mode="full")[:L].astype(np.float32)
        bed_rev = _norm_rms(sosfilt(sos_tv, bed_rev).astype(np.float32), rng.uniform(0.04, 0.08))
        clip = np.concatenate([_room_tone(int(0.5 * SR)), bed_rev]).astype(np.float32)
        s2a.append((np.clip(clip, -0.95, 0.95), {}))
    suites["tv_podcast_crosstalk_bg"] = s2a

    # Suite 2b: Near-field user speech over reverberant background TV / music bed (60 clips)
    s2b = []
    for i in range(60):
        bed_src = mus_pool[(i + 15) % len(mus_pool)] if (i % 2 == 0 or not tv_bg_fsd) else tv_bg_fsd[(i + 15) % len(tv_bg_fsd)]
        usr = speech_pool[(i + 60) % len(speech_pool)][: int(2.2 * SR)]
        L = int(3.2 * SR)
        bed = np.tile(bed_src, int(math.ceil(L / max(1, bed_src.size))))[:L]
        rir = rirs[(i + 37) % len(rirs)]
        bed_rev = fftconvolve(bed, rir, mode="full")[:L].astype(np.float32)
        bed_rev = _norm_rms(sosfilt(sos_tv, bed_rev).astype(np.float32), 0.055)
        onset_samp = int(0.8 * SR)
        snr_db = rng.uniform(5.0, 11.0)
        usr_s = _norm_rms(usr, 0.055 * (10.0 ** (snr_db / 20.0)))
        mix = bed_rev.copy()
        end_s = min(L, onset_samp + usr_s.size)
        mix[onset_samp:end_s] += usr_s[: end_s - onset_samp]
        pk = float(np.max(np.abs(mix)))
        if pk > 0.95:
            mix = mix * (0.92 / pk)
        s2b.append((mix.astype(np.float32), {"onset_ms": 800.0, "pre_end_ms": 740.0}))
    suites["tv_podcast_user_bargein"] = s2b

    # Suite 3a: Pre-speech cough/throat-clear -> real speech 180-320 ms later (40 clips)
    s3a = []
    for i in range(40):
        cough = _norm_rms(vs_cough[i % len(vs_cough)][: int(0.8 * SR)], 0.10)
        gap_ms = rng.uniform(180.0, 320.0)
        gap = _room_tone(int(gap_ms * SR / 1000.0))
        usr = _norm_rms(speech_pool[(i + 100) % len(speech_pool)][: int(2.0 * SR)], 0.09)
        lead = _room_tone(int(0.5 * SR))
        clip = np.concatenate([lead, cough, gap, usr]).astype(np.float32)
        pre_end_ms = ((lead.size + cough.size) / SR) * 1000.0
        onset_ms = ((lead.size + cough.size + gap.size) / SR) * 1000.0
        s3a.append((np.clip(clip, -0.95, 0.95), {"onset_ms": onset_ms, "pre_end_ms": pre_end_ms}))
    suites["cough_prespeech_bleed"] = s3a

    # Suite 3b: Mid-sentence cough/throat-clear splice inside speech (40 clips)
    s3b = []
    for i in range(40):
        sp1 = _norm_rms(speech_pool[(i + 120) % len(speech_pool)][: int(1.0 * SR)], 0.09)
        cough = _norm_rms(vs_cough[(i + 40) % len(vs_cough)][: int(0.55 * SR)], 0.10)
        sp2 = _norm_rms(speech_pool[(i + 140) % len(speech_pool)][: int(1.2 * SR)], 0.09)
        lead = _room_tone(int(0.5 * SR))
        gap = _room_tone(int(0.12 * SR))
        clip = np.concatenate([lead, sp1, gap, cough, gap, sp2]).astype(np.float32)
        onset_ms = (lead.size / SR) * 1000.0
        post_start_ms = ((lead.size + sp1.size + gap.size + cough.size + gap.size) / SR) * 1000.0
        s3b.append((np.clip(clip, -0.95, 0.95), {"onset_ms": onset_ms, "post_start_ms": post_start_ms}))
    suites["cough_midsentence_overlap"] = s3b

    # Suite 3c: Standalone non-laughter cue bursts (20) vs laughter preserved control (20)
    s3c_nl, s3c_la = [], []
    for i in range(20):
        w = _norm_rms(vs_nonlaugh[i % len(vs_nonlaugh)][: int(2.0 * SR)], 0.10)
        s3c_nl.append((np.concatenate([_room_tone(int(0.5 * SR)), w]).astype(np.float32), {}))
        wl = _norm_rms(vs_laugh[i % len(vs_laugh)][: int(2.0 * SR)], 0.10)
        s3c_la.append((np.concatenate([_room_tone(int(0.5 * SR)), wl]).astype(np.float32), {}))
    suites["nonlaughter_bursts_suppress"] = s3c_nl
    suites["laughter_preserved_control"] = s3c_la

    # Suite 4a/4b: Exact 150 ms turn-taking & barge-in reaction latency (clean 40 + reverb 40)
    s4a, s4b = [], []
    lead_n = int(0.6 * SR)
    for i in range(40):
        w = _norm_rms(speech_pool[(i + 160) % len(speech_pool)][: int(2.2 * SR)], 0.09)
        clip_c = np.concatenate([_room_tone(lead_n), w]).astype(np.float32)
        s4a.append((np.clip(clip_c, -0.95, 0.95), {"onset_ms": 620.0}))

        rir = rirs[(i + 45) % len(rirs)]
        wr = fftconvolve(w, rir, mode="full")[: w.size].astype(np.float32)
        wr = _norm_rms(wr, 0.085)
        clip_r = np.concatenate([_room_tone(lead_n), wr]).astype(np.float32)
        s4b.append((np.clip(clip_r, -0.95, 0.95), {"onset_ms": 620.0}))
    suites["turn_taking_latency_clean"] = s4a
    suites["turn_taking_latency_reverb"] = s4b

    if return_diagnostics:
        return suites, fingerprint, diagnostics
    return suites, fingerprint


def _print_scoreboard(results: dict[str, Any]) -> None:
    print(f"\n=== Barge-In Torture Bench Scoreboard ({results['schema_version']}) ===")
    suites = results["suites"]
    hdr = f"{'Suite':<30} | {'Silero raw':>11} | {'Silero+Q4':>11} | {'Silero+Q4Q8':>11} | {'Silero+Q8':>11} | {'TEN raw':>10} | {'TEN+Q4Q8':>10}"
    print(hdr)
    print("-" * len(hdr))
    for sname, sdata in suites.items():
        def _fmt(m: str) -> str:
            if m not in sdata:
                return "-"
            r = sdata[m]
            if "latency" in sname and "onset_latency_p50_ms" in r:
                return f"{r['onset_latency_p50_ms']:.0f}/{r['onset_latency_p95_ms']:.0f}ms"
            return f"{r['trigger_rate_64ms_pct']:5.1f}%"
        print(f"{sname:<30} | {_fmt('silero_raw'):>11} | {_fmt('silero_vc_q4'):>11} | {_fmt('silero_vc_q4q8'):>11} | {_fmt('silero_vc_q8'):>11} | {_fmt('ten_raw'):>10} | {_fmt('ten_vc_q4q8'):>10}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", type=Path, default=Path.home() / ".cache/vocal-cues-v02-data")
    ap.add_argument("--q4", type=Path, default=None)
    ap.add_argument("--q4q8", type=Path, default=None)
    ap.add_argument("--q8", type=Path, default=None)
    ap.add_argument("--seed", type=int, default=20261231)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument(
        "--legacy-v1-filter",
        action="store_true",
        help="Reproduce archived bargein-torture-v1 ('throatclearing') filter and fingerprint 43cc32387e288889.",
    )
    ap.add_argument("--out-json", type=Path, required=True)
    args = ap.parse_args()

    t0 = time.perf_counter()
    sil_path = str(args.data_dir / "baselines" / "silero_vad.onnx")
    if not Path(sil_path).is_file():
        raise FileNotFoundError(f"Missing Silero v6.3 ONNX baseline at {sil_path}")

    suites, fingerprint, filter_diag = build_torture_suites(
        args.data_dir,
        args.seed,
        legacy_v1_filter=bool(args.legacy_v1_filter),
        return_diagnostics=True,
    )
    active_schema = filter_diag["schema_version"]
    total_clips = sum(len(v) for v in suites.values())
    q4_str = str(args.q4) if args.q4 else ""
    q4q8_str = str(args.q4q8) if args.q4q8 else ""
    q8_str = str(args.q8) if args.q8 else ""

    tasks = [(sname, items, sil_path, q4_str, q4q8_str, q8_str) for sname, items in suites.items()]
    out_suites: dict[str, Any] = {}
    with concurrent.futures.ProcessPoolExecutor(max_workers=min(args.workers, len(tasks))) as ex:
        for sname, summary in ex.map(_eval_suite_worker, tasks):
            out_suites[sname] = summary

    # Compute formal guard invariants & headline deltas
    sil_clean_p50 = out_suites["turn_taking_latency_clean"]["silero_raw"].get("onset_latency_p50_ms", 0.0)
    q4_clean_p50 = out_suites["turn_taking_latency_clean"].get("silero_vc_q4", {}).get("onset_latency_p50_ms", 0.0)
    q4q8_clean_p50 = out_suites["turn_taking_latency_clean"].get("silero_vc_q4q8", {}).get("onset_latency_p50_ms", 0.0)
    ten_clean_p50 = out_suites["turn_taking_latency_clean"]["ten_raw"].get("onset_latency_p50_ms", 0.0)
    ten_q4_clean_p50 = out_suites["turn_taking_latency_clean"].get("ten_vc_q4", {}).get("onset_latency_p50_ms", 0.0)

    out = {
        "schema_version": active_schema,
        "seed": args.seed,
        "manifest_sha256_16": fingerprint,
        "held_out_only_guard": True,
        "strictly_causal_alignment": True,
        "filter_diagnostics": filter_diag,
        "denominator_composition": {
            "total_scenarios": total_clips,
            "real_recording_count": 80,
            "synthetic_mix_or_splice_count": total_clips - 80,
            "synthetic_share_pct": round(100.0 * (total_clips - 80) / max(1, total_clips), 1),
        },
        "matched_operating_point": {
            "vad_threshold": 0.50,
            "vocal_cues_config": "locked_v02_defaults_no_per_suite_tuning",
            "q4_vcbin": args.q4.name if args.q4 else None,
            "q4q8_vcbin": args.q4q8.name if args.q4q8 else None,
            "q8_vcbin": args.q8.name if args.q8 else None,
        },
        "total_scenarios": total_clips,
        "elapsed_s": round(time.perf_counter() - t0, 1),
        "suites": out_suites,
        "headline_summary": {
            "aec_residual_honest_note": (
                "Single-channel mic-only models lack a far-end reference signal; linear/neural far-end AEC "
                "remains primary for unclipped echo, while vocal-cues suppresses distorted/reverberant/non-speech residual bursts."
            ),
            "turn_taking_clean_added_p50_ms_silero_q4": round(q4_clean_p50 - sil_clean_p50, 1),
            "turn_taking_clean_added_p50_ms_silero_q4q8": round(q4q8_clean_p50 - sil_clean_p50, 1),
            "turn_taking_clean_added_p50_ms_ten_q4": round(ten_q4_clean_p50 - ten_clean_p50, 1),
        },
    }

    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(out, indent=2) + "\n")
    _print_scoreboard(out)
    print(f"\nSaved {active_schema} ({total_clips} scenarios, {out['elapsed_s']}s) -> {args.out_json}")


if __name__ == "__main__":
    main()
