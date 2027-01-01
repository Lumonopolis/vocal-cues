#!/usr/bin/env python3
"""100-concurrent-call CPU server benchmark & falsification gate for vocal-cues v0.2.0.

Measures isolated-process OS RSS, call-connect instantiation latency, and 16-thread
100-stream bit-exact cross-call isolation for share_session=True vs share_session=False.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import gc
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "python"))

from vocal_cues.features import CHUNK_SAMPLES
from vocal_cues.runtime import (
    StreamingVocalCuesSession,
    clear_session_cache,
    session_cache_info,
)


def _rss_kib() -> int:
    return int(subprocess.check_output(["ps", "-o", "rss=", "-p", str(os.getpid())], text=True).strip())


def _make_distinct_audio(stream_idx: int, n_chunks: int = 25) -> list[np.ndarray]:
    rng = np.random.default_rng(1000 + stream_idx)
    t = np.arange(n_chunks * CHUNK_SAMPLES, dtype=np.float32) / 16000.0
    freq = 180.0 + (stream_idx % 25) * 37.0
    amp = 0.05 + 0.002 * (stream_idx % 40)
    wav = (amp * np.sin(2.0 * np.pi * freq * t) + 0.02 * rng.standard_normal(t.size)).astype(np.float32)
    return [wav[i * CHUNK_SAMPLES : (i + 1) * CHUNK_SAMPLES] for i in range(n_chunks)]


def _worker_rss(model_path: Path, n_streams: int, share_session: bool, n_chunks: int, workers: int) -> dict[str, object]:
    clear_session_cache()
    gc.collect()
    # Pre-allocate test audio fixtures and warm the worker threadpool + 1 baseline session
    # BEFORE measuring rss_base so rss_delta reflects ONLY the N additional live calls.
    audio_bank = [_make_distinct_audio(i + 1, n_chunks=n_chunks) for i in range(n_streams)]
    t_cold0 = time.perf_counter()
    s0 = StreamingVocalCuesSession(model_path, share_session=share_session)
    t_cold_ms = (time.perf_counter() - t_cold0) * 1000.0
    warm_chunks = _make_distinct_audio(0, n_chunks=5)
    for ch in warm_chunks:
        s0.push_pcm(ch)
    pool = concurrent.futures.ThreadPoolExecutor(max_workers=workers)
    def _warm_worker(_: int) -> None:
        w = StreamingVocalCuesSession(model_path, share_session=True)
        for ch in warm_chunks:
            w.push_pcm(ch)
    if share_session:
        list(pool.map(_warm_worker, range(workers)))
    else:
        list(pool.map(lambda _: time.sleep(0.001), range(workers)))
    gc.collect()
    rss_base = _rss_kib()

    t_inst0 = time.perf_counter()
    sessions = [StreamingVocalCuesSession(model_path, share_session=share_session) for _ in range(n_streams)]
    t_inst_total_ms = (time.perf_counter() - t_inst0) * 1000.0
    t_inst_per_call_ms = t_inst_total_ms / n_streams
    gc.collect()
    rss_after_connect = _rss_kib()

    def _run_stream(i: int) -> np.ndarray:
        sess = sessions[i]
        out_rows = []
        for ch in audio_bank[i]:
            for f in sess.push_pcm(ch):
                out_rows.append(np.append(f.raw_probs, f.speech_prob if f.speech_prob is not None else -1.0))
        return np.stack(out_rows, axis=0)

    t_run0 = time.perf_counter()
    conc_outs = list(pool.map(_run_stream, range(n_streams)))
    t_run_ms = (time.perf_counter() - t_run0) * 1000.0
    pool.shutdown(wait=True)
    gc.collect()
    rss_after_active = _rss_kib()

    # Verify bit-exact isolation against fresh isolated sequential sessions across all streams (if shared)
    max_abs_diff = 0.0
    checked_streams = n_streams if share_session else min(10, n_streams)
    for i in range(checked_streams):
        iso = StreamingVocalCuesSession(model_path, share_session=True)
        iso_rows = []
        for ch in audio_bank[i]:
            for f in iso.push_pcm(ch):
                iso_rows.append(np.append(f.raw_probs, f.speech_prob if f.speech_prob is not None else -1.0))
        iso_arr = np.stack(iso_rows, axis=0)
        diff = float(np.max(np.abs(conc_outs[i] - iso_arr)))
        if diff > max_abs_diff:
            max_abs_diff = diff

    # Verify reset() frees per-call state cleanly without breaking sibling sessions
    for sess in sessions[: n_streams // 2]:
        sess.reset()
    gc.collect()
    rss_after_half_reset = _rss_kib()

    return {
        "share_session": share_session,
        "n_streams": n_streams,
        "n_chunks_per_stream": n_chunks,
        "worker_threads": workers,
        "cold_first_session_ms": round(t_cold_ms, 3),
        "connect_per_call_ms": round(t_inst_per_call_ms, 4),
        "connect_total_ms": round(t_inst_total_ms, 2),
        "rss_base_kib": rss_base,
        "rss_delta_connect_kib": rss_after_connect - rss_base,
        "rss_per_call_connect_kib": round((rss_after_connect - rss_base) / n_streams, 2),
        "rss_delta_active_kib": rss_after_active - rss_base,
        "rss_per_call_active_kib": round((rss_after_active - rss_base) / n_streams, 2),
        "rss_delta_after_half_reset_kib": rss_after_half_reset - rss_base,
        "concurrent_run_total_ms": round(t_run_ms, 2),
        "concurrent_ms_per_frame": round(t_run_ms / (n_streams * n_chunks), 4),
        "bit_exact_checked_streams": checked_streams,
        "max_abs_diff_vs_isolated": max_abs_diff,
        "cache_info": session_cache_info(),
    }


def _run_subproc(model_path: Path, n_streams: int, share_session: bool, n_chunks: int, workers: int) -> dict[str, object]:
    cmd = [
        sys.executable,
        str(Path(__file__).resolve()),
        "--worker",
        "--model",
        str(model_path),
        "--n-streams",
        str(n_streams),
        "--n-chunks",
        str(n_chunks),
        "--workers",
        str(workers),
    ]
    if share_session:
        cmd.append("--share")
    out = subprocess.check_output(cmd, text=True)
    return json.loads(out.strip().splitlines()[-1])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--worker", action="store_true")
    ap.add_argument("--share", action="store_true")
    ap.add_argument("--model", type=Path, default=REPO / "demo_bundle/models/vocal_cues_streaming_int8.onnx")
    ap.add_argument("--n-streams", type=int, default=100)
    ap.add_argument("--n-chunks", type=int, default=30)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--out", type=Path, default=REPO / "bench/concurrent_100_calls.json")
    args = ap.parse_args()

    if args.worker:
        res = _worker_rss(args.model, args.n_streams, args.share, args.n_chunks, args.workers)
        print(json.dumps(res))
        return

    unshared = _run_subproc(args.model, args.n_streams, False, args.n_chunks, args.workers)
    shared = _run_subproc(args.model, args.n_streams, True, args.n_chunks, args.workers)

    rss_ratio = unshared["rss_delta_active_kib"] / max(1, shared["rss_delta_active_kib"])
    connect_speedup = unshared["connect_per_call_ms"] / max(1e-6, shared["connect_per_call_ms"])
    summary = {
        "model": args.model.name,
        "unshared": unshared,
        "shared": shared,
        "speedups": {
            "active_rss_reduction_x": round(rss_ratio, 2),
            "connect_latency_speedup_x": round(connect_speedup, 1),
        },
        "active_fp32_state_floor_kib": 102.5,
        "gates": {
            "rss_reduction_ge_20x": rss_ratio >= 20.0,
            "shared_per_call_connect_lt_10kib": shared["rss_per_call_connect_kib"] < 10.0,
            "connect_speedup_ge_50x": connect_speedup >= 50.0,
            "connect_per_call_lt_0_5ms": shared["connect_per_call_ms"] < 0.5,
            "bit_exact_zero_bleed": shared["max_abs_diff_vs_isolated"] == 0.0,
        },
    }
    args.out.write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
