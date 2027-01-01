#!/usr/bin/env python3
"""100-concurrent-call isolated-process OS RSS & 16-thread bit-exactness benchmark for native C99 kernel.

Imports ZERO onnxruntime and ZERO PyTorch. Measures both Q8 (.vcbin) and FP16 (.vcbin)
in clean subprocesses, plus a pure-C 100-stream RSS check.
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
from vocal_cues.native_runtime import (
    NativeStreamingVocalCues,
    clear_native_weights_cache,
)


def _rss_kib() -> int:
    return int(subprocess.check_output(["ps", "-o", "rss=", "-p", str(os.getpid())], text=True).strip())


def _make_distinct_audio(stream_idx: int, n_chunks: int = 30) -> list[np.ndarray]:
    rng = np.random.default_rng(1000 + stream_idx)
    t = np.arange(n_chunks * CHUNK_SAMPLES, dtype=np.float32) / 16000.0
    freq = 180.0 + (stream_idx % 25) * 37.0
    amp = 0.05 + 0.002 * (stream_idx % 40)
    wav = (amp * np.sin(2.0 * np.pi * freq * t) + 0.02 * rng.standard_normal(t.size)).astype(np.float32)
    return [np.ascontiguousarray(wav[i * CHUNK_SAMPLES : (i + 1) * CHUNK_SAMPLES], dtype=np.float32) for i in range(n_chunks)]


def _worker(vcbin_path: Path, n_streams: int, n_chunks: int, workers: int) -> dict[str, object]:
    assert "onnxruntime" not in sys.modules, "onnxruntime must NOT be imported!"
    clear_native_weights_cache()
    gc.collect()
    audio_bank = [_make_distinct_audio(i + 1, n_chunks=n_chunks) for i in range(n_streams)]
    t_cold0 = time.perf_counter()
    s0 = NativeStreamingVocalCues(vcbin_path, share_weights=True)
    t_cold_ms = (time.perf_counter() - t_cold0) * 1000.0
    warm_chunks = _make_distinct_audio(0, n_chunks=5)
    for ch in warm_chunks:
        s0.step_chunk(ch)
    pool = concurrent.futures.ThreadPoolExecutor(max_workers=workers)

    def _warm(_: int) -> None:
        w = NativeStreamingVocalCues(vcbin_path, share_weights=True)
        for ch in warm_chunks:
            w.step_chunk(ch)

    list(pool.map(_warm, range(workers)))
    gc.collect()
    rss_base = _rss_kib()

    t_inst0 = time.perf_counter()
    streams = [NativeStreamingVocalCues(vcbin_path, share_weights=True) for _ in range(n_streams)]
    t_inst_total_ms = (time.perf_counter() - t_inst0) * 1000.0
    gc.collect()
    rss_after_connect = _rss_kib()

    def _run_stream(i: int) -> np.ndarray:
        st = streams[i]
        rows = []
        for ch in audio_bank[i]:
            c, sp = st.step_chunk(ch)
            rows.append(np.append(c, sp))
        return np.stack(rows, axis=0)

    t_run0 = time.perf_counter()
    conc_outs = list(pool.map(_run_stream, range(n_streams)))
    t_run_ms = (time.perf_counter() - t_run0) * 1000.0
    pool.shutdown(wait=True)
    gc.collect()
    rss_after_active = _rss_kib()

    # Verify 100% bit-exact cross-call isolation across ALL n_streams
    max_abs_diff = 0.0
    for i in range(n_streams):
        iso = NativeStreamingVocalCues(vcbin_path, share_weights=True)
        rows = []
        for ch in audio_bank[i]:
            c, sp = iso.step_chunk(ch)
            rows.append(np.append(c, sp))
        diff = float(np.max(np.abs(conc_outs[i] - np.stack(rows, axis=0))))
        if diff > max_abs_diff:
            max_abs_diff = diff

    return {
        "vcbin": vcbin_path.name,
        "vcbin_mib": round(vcbin_path.stat().st_size / 1024 / 1024, 3),
        "stream_struct_kib": round(s0.weights.stream_bytes / 1024, 2),
        "ort_imported": "onnxruntime" in sys.modules,
        "n_streams": n_streams,
        "n_chunks_per_stream": n_chunks,
        "worker_threads": workers,
        "cold_first_session_ms": round(t_cold_ms, 3),
        "connect_per_call_ms": round(t_inst_total_ms / n_streams, 4),
        "connect_total_ms": round(t_inst_total_ms, 2),
        "rss_base_kib": rss_base,
        "rss_delta_connect_kib": rss_after_connect - rss_base,
        "rss_delta_active_kib": rss_after_active - rss_base,
        "rss_delta_active_mib": round((rss_after_active - rss_base) / 1024.0, 2),
        "rss_per_call_active_kib": round((rss_after_active - rss_base) / n_streams, 2),
        "concurrent_run_total_ms": round(t_run_ms, 2),
        "concurrent_ms_per_frame": round(t_run_ms / (n_streams * n_chunks), 4),
        "bit_exact_checked_streams": n_streams,
        "max_abs_diff_vs_isolated": max_abs_diff,
    }


def _run_subproc(vcbin: Path, n_streams: int, n_chunks: int, workers: int) -> dict[str, object]:
    out = subprocess.check_output(
        [
            sys.executable,
            str(Path(__file__).resolve()),
            "--worker",
            "--vcbin",
            str(vcbin),
            "--n-streams",
            str(n_streams),
            "--n-chunks",
            str(n_chunks),
            "--workers",
            str(workers),
        ],
        text=True,
    )
    return json.loads(out.strip().splitlines()[-1])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--worker", action="store_true")
    ap.add_argument("--vcbin", type=Path, default=None)
    ap.add_argument("--q8", type=Path, required=False)
    ap.add_argument("--fp16", type=Path, required=False)
    ap.add_argument("--n-streams", type=int, default=100)
    ap.add_argument("--n-chunks", type=int, default=30)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()

    if args.worker:
        assert args.vcbin is not None
        print(json.dumps(_worker(args.vcbin, args.n_streams, args.n_chunks, args.workers)))
        return

    res = {
        "q8": _run_subproc(args.q8, args.n_streams, args.n_chunks, args.workers),
        "fp16": _run_subproc(args.fp16, args.n_streams, args.n_chunks, args.workers),
    }
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(res, indent=2) + "\n")
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
