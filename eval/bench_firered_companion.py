#!/usr/bin/env python3
"""Held-out benchmark of FireRedVAD (Stream-VAD, Apache-2.0) standalone vs paired with vocal-cues.

Measures strictly held-out (`test` / `eval` only, zero train/val leakage) performance across:
  1. Full `bargein-torture-v1` (440 scenarios, identical seed/fingerprint to `bargein_torture_bench.json`)
  2. Held-out key non-speech & clean-speech slices: `cough`, `singing`, `crying`,
     `other_vocal_cues` (sneeze/throat_clearing/sniff/sigh), and `clean_speech` (LibriSpeech + AMI)
  3. Isolated 1-core CPU latency & isolated-subprocess RSS footprint (1 and 100 concurrent streams)

Both operating points are reported side-by-side:
  - Matched causal hop: `threshold=0.50`, `smooth_window_size=1`, `60 ms` (6x10 ms) & `160 ms` (16x10 ms)
  - FireRedVAD upstream default: `threshold=0.50`, `smooth_window_size=5`, `80 ms` (8x10 ms)

Apache-2.0 — Lumonopolis / vocal-cues
"""

from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "python") not in sys.path:
    sys.path.insert(0, str(ROOT / "python"))
if str(ROOT / "eval") not in sys.path:
    sys.path.insert(0, str(ROOT / "eval"))

from bench_bargein_torture import (
    SR,
    TARGET_LATENCY_MS,
    _assert_held_out_manifest,
    _load_wav,
    _make_gate,
    build_torture_suites,
)
from vocal_cues.features import CHUNK_SAMPLES
from vocal_cues.integrations.firered import (
    FRAME_LENGTH_SAMPLES,
    FRAME_SHIFT_SAMPLES,
    FireRedVadSession,
)
from vocal_cues.native_runtime import NativeStreamingVocalCues

SCHEMA_VERSION = "firered-companion-bench-v1"
HOP_MS = 10.0


def _smooth_causal(probs: list[float], win: int) -> list[float]:
    if win <= 1:
        return list(probs)
    out: list[float] = []
    acc = 0.0
    for i, p in enumerate(probs):
        acc += p
        if i >= win:
            acc -= probs[i - win]
        out.append(acc / min(i + 1, win))
    return out


def _eval_clips_worker(args_tuple: tuple[Any, ...]) -> tuple[str, dict[str, Any]]:
    suite_name, items, fr_path, q4_path, q4q8_path, q8_path = args_tuple
    fr = FireRedVadSession(
        fr_path, threads=1, share_session=False, smooth_window_size=1
    )
    vc_specs = [
        (tag, NativeStreamingVocalCues(p, idle_reset_frames=25), _make_gate())
        for tag, p in (("q4", q4_path), ("q4q8", q4q8_path), ("q8", q8_path))
        if p
    ]

    models = ["firered_raw", "firered_smooth5_raw"]
    for tag, _, _ in vc_specs:
        models.extend([f"firered_vc_{tag}", f"firered_smooth5_vc_{tag}"])

    st: dict[str, dict[str, Any]] = {
        m: {
            "n": 0,
            "triggered_60ms": 0,
            "triggered_80ms": 0,
            "triggered_160ms": 0,
            "pre_triggered_60ms": 0,
            "post_triggered_60ms": 0,
            "latencies_ms": [],
        }
        for m in models
    }

    for clip, meta in items:
        assert clip.dtype == np.float32 and np.all(np.isfinite(clip))
        dur_ms = (clip.size / SR) * 1000.0

        # Run vocal-cues causally per 20 ms chunk (320 samples)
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

        # Run FireRedVAD streaming at exact 10 ms hop
        fr.reset()
        fr_probs = fr.push_pcm(clip)
        fr_probs_s5 = _smooth_causal(fr_probs, 5)

        # Strictly causal alignment: FireRed frame k spans [k*160, k*160 + 400);
        # only feed completed 20 ms vocal-cues chunks with end <= k*160 + 400.
        flags_map: dict[str, list[bool]] = {
            "firered_raw": [p >= 0.50 for p in fr_probs],
            "firered_smooth5_raw": [p >= 0.50 for p in fr_probs_s5],
        }
        for tag, _, gate in vc_specs:
            gate.reset()
            fed = 0
            chunks = raw_chunks[tag]
            fl_raw: list[bool] = []
            fl_s5: list[bool] = []
            for k, (vp_r, vp_s) in enumerate(zip(fr_probs, fr_probs_s5)):
                end_samp = k * FRAME_SHIFT_SAMPLES + FRAME_LENGTH_SAMPLES
                limit = min(len(chunks), end_samp // CHUNK_SAMPLES)
                while fed < limit:
                    rc, rsp, rrms = chunks[fed]
                    gate.push_frame(rc, speech_prob=rsp, pcm_rms=rrms)
                    fed += 1
                eff = gate.effective_probs()
                fl_raw.append(gate.allow_barge_in(vp_r, eff))
                fl_s5.append(gate.allow_barge_in(vp_s, eff))
            flags_map[f"firered_vc_{tag}"] = fl_raw
            flags_map[f"firered_smooth5_vc_{tag}"] = fl_s5

        # Frame i ends strictly at t_end(i) = 25.0 + 10.0 * i ms.
        onset_ms = meta.get("onset_ms")
        pre_end_ms = meta.get("pre_end_ms")
        post_start_ms = meta.get("post_start_ms")

        def _win_has(
            fl: list[bool], min_run: int, start_ms: float, end_ms: float
        ) -> bool:
            cur = 0
            for i, active in enumerate(fl):
                t_end = 25.0 + i * HOP_MS
                if t_end < start_ms:
                    continue
                if t_end > end_ms:
                    break
                cur = cur + 1 if active else 0
                if cur >= min_run:
                    return True
            return False

        def _first_lat(fl: list[bool], min_run: int, start_ms: float) -> float | None:
            cur = 0
            for i, active in enumerate(fl):
                t_end = 25.0 + i * HOP_MS
                if t_end < start_ms:
                    continue
                cur = cur + 1 if active else 0
                if cur >= min_run:
                    return max(0.0, t_end - start_ms)
            return None

        for m, fl in flags_map.items():
            s = st[m]
            s["n"] += 1
            is_s5 = "smooth5" in m
            primary_run = 8 if is_s5 else 6
            if onset_ms is not None:
                s["triggered_60ms"] += int(_win_has(fl, 6, onset_ms, dur_ms))
                s["triggered_80ms"] += int(_win_has(fl, 8, onset_ms, dur_ms))
                s["triggered_160ms"] += int(_win_has(fl, 16, onset_ms, dur_ms))
                lat = _first_lat(fl, primary_run, onset_ms)
                if lat is not None:
                    s["latencies_ms"].append(lat)
            else:
                s["triggered_60ms"] += int(_win_has(fl, 6, 0.0, dur_ms))
                s["triggered_80ms"] += int(_win_has(fl, 8, 0.0, dur_ms))
                s["triggered_160ms"] += int(_win_has(fl, 16, 0.0, dur_ms))
            if pre_end_ms is not None:
                s["pre_triggered_60ms"] += int(
                    _win_has(fl, primary_run, 0.0, pre_end_ms)
                )
            if post_start_ms is not None:
                s["post_triggered_60ms"] += int(
                    _win_has(fl, primary_run, post_start_ms, dur_ms)
                )

    summary: dict[str, Any] = {}
    for m, s in st.items():
        n = max(1, s["n"])
        lats = s["latencies_ms"]
        row: dict[str, Any] = {
            "n": s["n"],
            "trigger_rate_60ms_pct": round(100.0 * s["triggered_60ms"] / n, 2),
            "trigger_rate_80ms_pct": round(100.0 * s["triggered_80ms"] / n, 2),
            "trigger_rate_160ms_pct": round(100.0 * s["triggered_160ms"] / n, 2),
        }
        if s["pre_triggered_60ms"] or suite_name in (
            "cough_prespeech_bleed",
            "cough_midsentence_overlap",
            "aec_residual_doubletalk",
            "tv_podcast_user_bargein",
        ):
            row["pre_window_false_trigger_pct"] = round(
                100.0 * s["pre_triggered_60ms"] / n, 2
            )
        if suite_name == "cough_midsentence_overlap":
            row["post_cough_recovery_pct"] = round(
                100.0 * s["post_triggered_60ms"] / n, 2
            )
        if lats:
            arr = np.array(lats, dtype=np.float64)
            row["onset_latency_p50_ms"] = round(float(np.percentile(arr, 50)), 1)
            row["onset_latency_p90_ms"] = round(float(np.percentile(arr, 90)), 1)
            row["onset_latency_p95_ms"] = round(float(np.percentile(arr, 95)), 1)
            row["onset_within_150ms_pct"] = round(
                100.0 * float(np.mean(arr <= TARGET_LATENCY_MS)), 2
            )
        summary[m] = row
    return suite_name, summary


def build_key_slices(
    data_dir: Path,
) -> tuple[dict[str, list[tuple[np.ndarray, dict[str, Any]]]], str]:
    """Load strictly held-out (`test` / `eval`) key non-speech and clean-speech slices."""
    manifests = {
        "vs": data_dir / "vocalsound" / "manifest_test.json",
        "fsd": data_dir / "fsd50k" / "manifest_eval.json",
        "mus": data_dir / "musan_music" / "manifest_test.json",
        "ls": data_dir / "librispeech" / "manifest_test_clean.json",
        "ami": data_dir / "ami" / "manifest_test.json",
    }
    for mp in manifests.values():
        _assert_held_out_manifest(mp)
        if not mp.is_file():
            raise FileNotFoundError(f"Missing held-out manifest: {mp}")

    h = hashlib.sha256()
    for k in sorted(manifests):
        h.update(manifests[k].read_bytes())
    h.update(f"schema={SCHEMA_VERSION}".encode())
    fp = h.hexdigest()[:16]

    vs_rows = json.loads(manifests["vs"].read_text())
    fsd_rows = json.loads(manifests["fsd"].read_text())
    mus_rows = json.loads(manifests["mus"].read_text())
    ls_rows = json.loads(manifests["ls"].read_text())
    ami_rows = json.loads(manifests["ami"].read_text())

    def _pad_clip(w: np.ndarray) -> np.ndarray:
        lead = np.zeros(int(0.4 * SR), dtype=np.float32)
        return np.clip(np.concatenate([lead, w]), -0.95, 0.95).astype(np.float32)

    slices: dict[str, list[tuple[np.ndarray, dict[str, Any]]]] = {}

    # 1. Cough (VocalSound test cough up to 150 + FSD50K eval Cough without Speech up to 100)
    cough_clips = [
        _pad_clip(_load_wav(r["path"], max_s=4.0))
        for r in vs_rows
        if r["label"] == "cough"
    ][:150]
    for r in fsd_rows:
        lbls = set(r.get("raw_labels", []))
        if "Cough" in lbls and not (
            lbls & {"Speech", "Conversation", "Narration_and_monologue"}
        ):
            cough_clips.append(_pad_clip(_load_wav(r["path"], max_s=4.0)))
            if len(cough_clips) >= 220:
                break
    slices["slice_cough"] = [(w, {}) for w in cough_clips]

    # 2. Singing (FSD50K eval Singing without Speech up to 100 + MUSAN test music up to 60)
    sing_clips = []
    for r in fsd_rows:
        lbls = set(r.get("raw_labels", []))
        if (lbls & {"Singing", "Female_singing", "Male_singing", "Choir"}) and not (
            lbls & {"Speech", "Conversation", "Narration_and_monologue"}
        ):
            sing_clips.append(_pad_clip(_load_wav(r["path"], max_s=5.0)))
            if len(sing_clips) >= 100:
                break
    for r in mus_rows[:60]:
        sing_clips.append(_pad_clip(_load_wav(r["path"], max_s=5.0)))
    slices["slice_singing_music"] = [(w, {}) for w in sing_clips]

    # 3. Crying / sobbing (FSD50K eval Crying_and_sobbing without Speech)
    cry_clips = []
    for r in fsd_rows:
        lbls = set(r.get("raw_labels", []))
        if "Crying_and_sobbing" in lbls and not (
            lbls & {"Speech", "Conversation", "Narration_and_monologue"}
        ):
            cry_clips.append(_pad_clip(_load_wav(r["path"], max_s=5.0)))
    slices["slice_crying"] = [(w, {}) for w in cry_clips]

    # 4. Other non-speech vocal cues (VocalSound test sneeze/throat_clearing/sniff/sigh, 50 each = 200)
    other_clips = []
    for lbls_match in (
        ("sneeze",),
        ("throat_clearing", "throatclearing"),
        ("sniff",),
        ("sigh",),
    ):
        rows = [r for r in vs_rows if r["label"] in lbls_match][:50]
        if not rows:
            raise AssertionError(
                f"Zero held-out VocalSound test rows matched {lbls_match}"
            )
        other_clips.extend(_pad_clip(_load_wav(r["path"], max_s=4.0)) for r in rows)
    slices["slice_other_vocal_cues"] = [(w, {}) for w in other_clips]

    # 5. Clean speech (LibriSpeech test_clean 150 + AMI test 100)
    sp_clips = [_pad_clip(_load_wav(r["path"], max_s=5.0)) for r in ls_rows[:150]]
    sp_clips.extend(_pad_clip(_load_wav(r["path"], max_s=5.0)) for r in ami_rows[:100])
    slices["slice_clean_speech"] = [(w, {}) for w in sp_clips]

    return slices, fp


def _measure_isolated_rss_and_speed(
    fr_path: Path, q4_path: Path | None, q8_path: Path | None
) -> dict[str, Any]:
    """Run isolated subprocesses for clean RSS (1 & 100 streams) and 1-core CPU timing."""
    helper = r"""
import gc, json, os, resource, sys, time
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
sys.path.insert(0, sys.argv[1])
mode = sys.argv[2]
fr_path = sys.argv[3]
vc_path = sys.argv[4]
n_streams = int(sys.argv[5])

import psutil
proc = psutil.Process()

def rss_mib():
    gc.collect()
    return round(proc.memory_info().rss / (1024.0 * 1024.0), 3)

if mode == "baseline":
    print(json.dumps({"rss_mib": rss_mib()}))
    sys.exit(0)

if mode == "vc_only":
    from vocal_cues.native_runtime import VocalCuesGate
    pcm = bytes(640)
    gates = [VocalCuesGate(vc_path) for _ in range(n_streams)]
    for g in gates:
        g.step(pcm, 1.0)
    t0 = time.perf_counter()
    for _ in range(500):
        gates[0].step(pcm, 1.0)
    ms_per_20ms = (time.perf_counter() - t0) * 1000.0 / 500.0
    print(json.dumps({
        "rss_mib": rss_mib(),
        "stream_bytes": gates[0].stream_bytes,
        "ms_per_20ms": round(ms_per_20ms, 4),
        "rtf": round(ms_per_20ms / 20.0, 5),
    }))
    sys.exit(0)

import numpy as np
from vocal_cues.integrations.firered import FireRedVadSession
wav_2s = (np.sin(2.0 * np.pi * 220.0 * np.arange(32000, dtype=np.float32) / 16000.0) * 0.1).astype(np.float32)
fr_sessions = [FireRedVadSession(fr_path, threads=1, share_session=True) for _ in range(n_streams)]
for s in fr_sessions:
    s.push_pcm(wav_2s[:1600])

vc_gates = []
if mode == "firered_plus_vc":
    from vocal_cues.native_runtime import VocalCuesGate
    vc_gates = [VocalCuesGate(vc_path) for _ in range(n_streams)]
    pcm = bytes(640)
    for g in vc_gates:
        g.step(pcm, 1.0)

# Measure 1-core steady-state latency over 200 x 20 ms chunks (4.0 s audio)
fr0 = fr_sessions[0]
fr0.reset()
fr0.push_pcm(wav_2s[:640])
chunk_f32 = wav_2s[640:960]
chunk_i16 = (np.clip(np.round(chunk_f32 * 32767.0), -32768, 32767).astype("<i2")).tobytes()
t0 = time.perf_counter()
n_iters = 200
for _ in range(n_iters):
    fr0.push_pcm(chunk_f32)
fr_ms_per_20ms = (time.perf_counter() - t0) * 1000.0 / n_iters

vc_ms_per_20ms = 0.0
if vc_gates:
    g0 = vc_gates[0]
    t1 = time.perf_counter()
    for _ in range(n_iters):
        g0.step(chunk_i16, 1.0)
    vc_ms_per_20ms = (time.perf_counter() - t1) * 1000.0 / n_iters

print(json.dumps({
    "rss_mib": rss_mib(),
    "firered_ms_per_20ms": round(fr_ms_per_20ms, 4),
    "firered_ms_per_10ms": round(fr_ms_per_20ms / 2.0, 4),
    "vocal_cues_ms_per_20ms": round(vc_ms_per_20ms, 4),
    "combined_ms_per_20ms": round(fr_ms_per_20ms + vc_ms_per_20ms, 4),
    "combined_rtf": round((fr_ms_per_20ms + vc_ms_per_20ms) / 20.0, 5),
}))
"""
    results: dict[str, Any] = {}
    cases = [
        ("baseline_python", "baseline", "", 1),
        ("firered_1_stream", "firered_only", "", 1),
        ("firered_100_streams_shared_ort", "firered_only", "", 100),
    ]
    if q4_path is not None:
        cases.extend(
            [
                ("vc_q4_only_100_streams_zero_ort", "vc_only", str(q4_path), 100),
                ("firered_plus_vc_q4_1_stream", "firered_plus_vc", str(q4_path), 1),
                (
                    "firered_plus_vc_q4_100_streams",
                    "firered_plus_vc",
                    str(q4_path),
                    100,
                ),
            ]
        )
    if q8_path is not None:
        cases.extend(
            [
                ("vc_q8_only_100_streams_zero_ort", "vc_only", str(q8_path), 100),
                ("firered_plus_vc_q8_1_stream", "firered_plus_vc", str(q8_path), 1),
                (
                    "firered_plus_vc_q8_100_streams",
                    "firered_plus_vc",
                    str(q8_path),
                    100,
                ),
            ]
        )
    for name, mode, vc_p, n_s in cases:
        raw = subprocess.check_output(
            [
                sys.executable,
                "-c",
                helper,
                str(ROOT / "python"),
                mode,
                str(fr_path),
                vc_p,
                str(n_s),
            ],
            text=True,
        )
        results[name] = json.loads(raw.strip())

    # Compute exact incremental deltas
    fr1 = results["firered_1_stream"]["rss_mib"]
    fr100 = results["firered_100_streams_shared_ort"]["rss_mib"]
    deltas: dict[str, Any] = {
        "firered_100_vs_1_stream_rss_delta_mib": round(fr100 - fr1, 3),
    }
    if q4_path is not None:
        deltas["vc_q4_added_rss_1_stream_mib"] = round(
            results["firered_plus_vc_q4_1_stream"]["rss_mib"] - fr1, 3
        )
        deltas["vc_q4_added_rss_100_streams_mib"] = round(
            results["firered_plus_vc_q4_100_streams"]["rss_mib"] - fr100, 3
        )
    if q8_path is not None:
        deltas["vc_q8_added_rss_1_stream_mib"] = round(
            results["firered_plus_vc_q8_1_stream"]["rss_mib"] - fr1, 3
        )
        deltas["vc_q8_added_rss_100_streams_mib"] = round(
            results["firered_plus_vc_q8_100_streams"]["rss_mib"] - fr100, 3
        )
    results["deltas"] = deltas
    return results


def _print_scoreboard(out: dict[str, Any]) -> None:
    print("\n=== FireRedVAD (Stream-VAD) Standalone vs vocal-cues Companion ===")
    hdr = f"{'Suite / Slice':<30} | {'FR raw 60ms':>11} | {'FR+Q4 60ms':>10} | {'FR+Q8 60ms':>10} | {'FR s5 80ms':>10} | {'FR s5+Q8':>10}"
    print(hdr)
    print("-" * len(hdr))
    for section in ("bargein_torture_v1", "held_out_slices"):
        for sname, sdata in out[section].items():

            def _fmt(
                m: str, key: str, _sdata: dict[str, Any] = sdata, _sname: str = sname
            ) -> str:
                if m not in _sdata:
                    return "-"
                r = _sdata[m]
                if "latency" in _sname and "onset_latency_p50_ms" in r:
                    return f"{r['onset_latency_p50_ms']:.0f}/{r['onset_latency_p95_ms']:.0f}ms"
                return f"{r[key]:5.1f}%"

            print(
                f"{sname:<30} | "
                f"{_fmt('firered_raw', 'trigger_rate_60ms_pct'):>11} | "
                f"{_fmt('firered_vc_q4', 'trigger_rate_60ms_pct'):>10} | "
                f"{_fmt('firered_vc_q8', 'trigger_rate_60ms_pct'):>10} | "
                f"{_fmt('firered_smooth5_raw', 'trigger_rate_80ms_pct'):>10} | "
                f"{_fmt('firered_smooth5_vc_q8', 'trigger_rate_80ms_pct'):>10}"
            )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--data-dir", type=Path, default=Path.home() / ".cache/vocal-cues-v02-data"
    )
    ap.add_argument("--firered", type=Path, required=True)
    ap.add_argument("--q4", type=Path, default=None)
    ap.add_argument("--q4q8", type=Path, default=None)
    ap.add_argument("--q8", type=Path, default=None)
    ap.add_argument("--seed", type=int, default=20261231)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument(
        "--legacy-v1-filter",
        action="store_true",
        help="Use archived bargein-torture-v1 ('throatclearing') filter for exact 43cc32387e288889 parity.",
    )
    ap.add_argument("--out-json", type=Path, required=True)
    args = ap.parse_args()

    t0 = time.perf_counter()
    torture_suites, torture_fp, torture_diag = build_torture_suites(
        args.data_dir,
        args.seed,
        legacy_v1_filter=bool(args.legacy_v1_filter),
        return_diagnostics=True,
    )
    key_slices, slices_fp = build_key_slices(args.data_dir)

    fr_str = str(args.firered.resolve())
    q4_str = str(args.q4.resolve()) if args.q4 else ""
    q4q8_str = str(args.q4q8.resolve()) if args.q4q8 else ""
    q8_str = str(args.q8.resolve()) if args.q8 else ""

    all_tasks = [
        (sname, items, fr_str, q4_str, q4q8_str, q8_str)
        for sname, items in list(torture_suites.items()) + list(key_slices.items())
    ]
    raw_res: dict[str, dict[str, Any]] = {}
    with concurrent.futures.ProcessPoolExecutor(
        max_workers=min(args.workers, len(all_tasks))
    ) as ex:
        for sname, summary in ex.map(_eval_clips_worker, all_tasks):
            raw_res[sname] = summary

    torture_out = {k: raw_res[k] for k in torture_suites}
    slices_out = {k: raw_res[k] for k in key_slices}
    perf_out = _measure_isolated_rss_and_speed(args.firered.resolve(), args.q4, args.q8)

    # Compute headline latency deltas on turn-taking clean & reverb
    tt_c = torture_out["turn_taking_latency_clean"]
    tt_r = torture_out["turn_taking_latency_reverb"]
    headline: dict[str, Any] = {
        "turn_taking_clean_p50_delta_ms_q4": round(
            tt_c.get("firered_vc_q4", {}).get("onset_latency_p50_ms", 0.0)
            - tt_c["firered_raw"].get("onset_latency_p50_ms", 0.0),
            1,
        ),
        "turn_taking_clean_p50_delta_ms_q8": round(
            tt_c.get("firered_vc_q8", {}).get("onset_latency_p50_ms", 0.0)
            - tt_c["firered_raw"].get("onset_latency_p50_ms", 0.0),
            1,
        ),
        "turn_taking_reverb_p50_delta_ms_q4": round(
            tt_r.get("firered_vc_q4", {}).get("onset_latency_p50_ms", 0.0)
            - tt_r["firered_raw"].get("onset_latency_p50_ms", 0.0),
            1,
        ),
        "turn_taking_reverb_p50_delta_ms_q8": round(
            tt_r.get("firered_vc_q8", {}).get("onset_latency_p50_ms", 0.0)
            - tt_r["firered_raw"].get("onset_latency_p50_ms", 0.0),
            1,
        ),
    }
    for sl_name in (
        "slice_cough",
        "slice_singing_music",
        "slice_crying",
        "slice_other_vocal_cues",
        "slice_clean_speech",
    ):
        r_raw = slices_out[sl_name]["firered_raw"]["trigger_rate_60ms_pct"]
        r_q8 = (
            slices_out[sl_name]
            .get("firered_vc_q8", {})
            .get("trigger_rate_60ms_pct", r_raw)
        )
        r_q4 = (
            slices_out[sl_name]
            .get("firered_vc_q4", {})
            .get("trigger_rate_60ms_pct", r_raw)
        )
        headline[f"{sl_name}_60ms_raw_to_q8_pct"] = [
            r_raw,
            r_q8,
            round(r_q8 - r_raw, 2),
        ]
        headline[f"{sl_name}_60ms_raw_to_q4_pct"] = [
            r_raw,
            r_q4,
            round(r_q4 - r_raw, 2),
        ]

    out = {
        "schema_version": SCHEMA_VERSION,
        "seed": args.seed,
        "torture_schema_version": torture_diag["schema_version"],
        "legacy_v1_filter": bool(args.legacy_v1_filter),
        "torture_manifest_sha256_16": torture_fp,
        "slices_manifest_sha256_16": slices_fp,
        "held_out_only_guard": True,
        "strictly_causal_alignment": True,
        "torture_upstream_note": (
            "Pass --legacy-v1-filter to reproduce archived bargein-torture-v1 fingerprint 43cc32387e288889 "
            "(which omitted throat_clearing via 'throatclearing'); default bargein-torture-v1.1 includes "
            "all 599 held-out throat_clearing clips, and slice_other_vocal_cues also evaluates 50 explicitly."
        ),
        "firered_model": args.firered.name,
        "firered_license": "Apache-2.0 (FireRedTeam/FireRedVAD Stream-VAD)",
        "matched_operating_points": {
            "causal_60ms": "threshold=0.50, smooth_window_size=1, min_run=6 (60 ms) / 16 (160 ms)",
            "firered_upstream_default": "threshold=0.50, smooth_window_size=5, min_run=8 (80 ms)",
            "vocal_cues_config": "locked_v02_cfe7566_defaults_no_per_suite_tuning",
            "q4_vcbin": args.q4.name if args.q4 else None,
            "q4q8_vcbin": args.q4q8.name if args.q4q8 else None,
            "q8_vcbin": args.q8.name if args.q8 else None,
        },
        "total_torture_scenarios": sum(len(v) for v in torture_suites.values()),
        "total_slice_clips": sum(len(v) for v in key_slices.values()),
        "elapsed_s": round(time.perf_counter() - t0, 1),
        "bargein_torture_v1": torture_out,
        "held_out_slices": slices_out,
        "cpu_and_memory_footprint": perf_out,
        "headline_summary": headline,
    }

    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(out, indent=2) + "\n")
    _print_scoreboard(out)
    print(f"\nCPU & RSS footprint: {json.dumps(perf_out['deltas'])}")
    print(
        f"Saved {SCHEMA_VERSION} ({out['total_torture_scenarios']} torture + {out['total_slice_clips']} slice clips, {out['elapsed_s']}s) -> {args.out_json}"
    )


if __name__ == "__main__":
    main()
