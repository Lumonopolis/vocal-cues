#!/usr/bin/env python3
"""1,000-concurrent-call zero-ORT Python tail-latency (p50/p99/p99.9) & OS RSS proof.

Runs strictly without onnxruntime or numpy imported:
  - Maps ONE shared read-only .vcbin weights buffer across all 1,000 calls.
  - Opens 1,000 live VocalCuesGate instances and drives 50 frames (1.0 s) per call
    (50,000 live frames total) concurrently across GIL-released worker threads.
  - Records exact OS physical footprint (macOS Mach task_vm_info phys_footprint + ps RSS,
    or Linux /proc/self/status VmRSS) at baseline, after opening 1,000 streams, and after
    every stream is active.
  - Reports per-frame latency p50 / p95 / p99 / p99.9 / max and verifies 0.0 max abs diff
    cross-call isolation against single-threaded reference runs.

Apache-2.0 — Lumonopolis / vocal-cues
"""

from __future__ import annotations

import argparse
from array import array
from concurrent.futures import ThreadPoolExecutor
import ctypes
import gc
import json
import os
from pathlib import Path
import platform
import resource
import subprocess
import sys
import time
import wave

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "python") not in sys.path:
    sys.path.insert(0, str(ROOT / "python"))

from vocal_cues.native_runtime import VocalCuesGate, has_native_extension


def _os_rss_bytes() -> dict[str, int]:
    """Return both OS physical footprint and ps RSS in bytes."""
    out: dict[str, int] = {}
    pid = os.getpid()
    if platform.system() == "Darwin":
        # Exact Apple phys_footprint via mach task_info(TASK_VM_INFO = 22)
        try:
            libc = ctypes.CDLL("/usr/lib/libSystem.B.dylib")
            libc.mach_task_self.restype = ctypes.c_uint32
            # task_vm_info_data_t: phys_footprint is uint64 at byte offset 144 on arm64/x86_64
            buf = (ctypes.c_uint32 * 96)()
            count = ctypes.c_uint32(96)
            rc = libc.task_info(libc.mach_task_self(), 22, ctypes.byref(buf), ctypes.byref(count))
            if rc == 0:
                raw = bytes(buf)
                # Verify layout: virtual_size(0), region_count(8), page_size(12), resident_size(16),
                # resident_size_peak(24), device(32), device_peak(40), internal(48), internal_peak(56),
                # external(64), external_peak(72), reusable(80), reusable_peak(88), purgeable_volatile_pmap(96),
                # purgeable_volatile_resident(104), purgeable_volatile_virtual(112), compressed(120),
                # compressed_peak(128), compressed_lifetime(136), phys_footprint(144)
                import struct

                resident_size = struct.unpack_from("<Q", raw, 16)[0]
                phys_footprint = struct.unpack_from("<Q", raw, 144)[0]
                out["mach_resident_bytes"] = int(resident_size)
                out["phys_footprint_bytes"] = int(phys_footprint)
        except Exception:
            pass
        try:
            ps_kb = int(
                subprocess.check_output(["ps", "-o", "rss=", "-p", str(pid)], text=True).strip()
            )
            out["ps_rss_bytes"] = ps_kb * 1024
        except Exception:
            pass
        out["ru_maxrss_bytes"] = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    else:
        try:
            for line in Path("/proc/self/status").read_text().splitlines():
                if line.startswith("VmRSS:"):
                    out["phys_footprint_bytes"] = int(line.split()[1]) * 1024
                    out["ps_rss_bytes"] = out["phys_footprint_bytes"]
                    break
        except Exception:
            pass
        out["ru_maxrss_bytes"] = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) * 1024
    return out


def _load_pcm16_chunks(wav_path: Path, n_chunks: int) -> list[bytes]:
    with wave.open(str(wav_path), "rb") as wf:
        assert wf.getframerate() == 16000 and wf.getnchannels() == 1 and wf.getsampwidth() == 2
        raw = wf.readframes(wf.getnframes())
    chunk_bytes = 320 * 2
    avail = len(raw) // chunk_bytes
    assert avail >= 20, f"WAV too short: {avail} chunks"
    return [raw[(i % avail) * chunk_bytes : ((i % avail) + 1) * chunk_bytes] for i in range(n_chunks)]


def _pct(sorted_vals: list[float], p: float) -> float:
    idx = min(len(sorted_vals) - 1, int((p / 100.0) * len(sorted_vals)))
    return sorted_vals[idx]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--vcbin", type=Path, required=True)
    ap.add_argument("--wav", type=Path, default=ROOT / "playground/audio/01_gauntlet_cc0.wav")
    ap.add_argument("--n-streams", type=int, default=1000)
    ap.add_argument("--chunks-per-stream", type=int, default=50)
    ap.add_argument("--threads", type=int, default=16)
    ap.add_argument("--verify-samples", type=int, default=25)
    ap.add_argument("--out-json", type=Path, default=None)
    args = ap.parse_args()

    # Hard zero-ORT / zero-NumPy proof
    assert "onnxruntime" not in sys.modules, "onnxruntime must NOT be imported"
    assert "numpy" not in sys.modules, "numpy must NOT be imported"
    assert has_native_extension(), "vocal_cues._native C-API extension must be loaded"

    chunks = _load_pcm16_chunks(args.wav, args.chunks_per_stream + 64)

    # Warm shared weights mmap + measure baseline RSS
    t_cold0 = time.perf_counter()
    probe = VocalCuesGate(args.vcbin, share_weights=True, allow_hub=False)
    probe.step(chunks[0], vad_prob=0.9)
    cold_first_ms = (time.perf_counter() - t_cold0) * 1000.0
    stream_bytes = probe.stream_bytes
    weights_bytes = args.vcbin.stat().st_size
    del probe
    gc.collect()

    rss_base = _os_rss_bytes()

    # Open N live concurrent streams sharing the single mmap
    t_open0 = time.perf_counter()
    gates = [VocalCuesGate(args.vcbin, share_weights=True, allow_hub=False) for _ in range(args.n_streams)]
    open_total_ms = (time.perf_counter() - t_open0) * 1000.0
    gc.collect()
    rss_connect = _os_rss_bytes()

    # Drive ALL N live streams concurrently across worker threads; collect every frame latency
    n_s = args.n_streams
    n_c = args.chunks_per_stream
    # Store per-stream final (allow, speech_prob, cue_probs) for zero-contamination verification
    final_out: list[tuple[bool, float, tuple[float, ...]] | None] = [None] * n_s
    # Assign deterministic phase offsets per stream so streams are distinct
    offsets = [(i * 7) % 64 for i in range(n_s)]

    def _run_slice(indices: list[int]) -> array:
        lat_ms = array("f")
        perf = time.perf_counter_ns
        for idx in indices:
            g = gates[idx]
            off = offsets[idx]
            last_res = None
            for k in range(n_c):
                t0 = perf()
                last_res = g.step(chunks[off + k], vad_prob=0.9)
                lat_ms.append((perf() - t0) * 1e-6)
            assert last_res is not None
            final_out[idx] = (
                bool(last_res.allow_barge_in),
                float(last_res.speech_prob),
                tuple(float(v) for v in last_res.cue_probs),
            )
        return lat_ms

    buckets: list[list[int]] = [[] for _ in range(args.threads)]
    for i in range(n_s):
        buckets[i % args.threads].append(i)

    t_run0 = time.perf_counter()
    all_lat_arr = array("f")
    with ThreadPoolExecutor(max_workers=args.threads) as ex:
        for part in ex.map(_run_slice, buckets):
            all_lat_arr.extend(part)
    run_total_ms = (time.perf_counter() - t_run0) * 1000.0

    # Measure active RSS while ALL 1,000 live gates are still referenced and warm!
    gc.collect()
    rss_active = _os_rss_bytes()
    all_lat_ms = sorted(all_lat_arr)

    # Verify zero cross-call contamination against fresh single-threaded runs
    step_v = max(1, n_s // args.verify_samples)
    checked = 0
    max_abs_diff = 0.0
    gate_mismatches = 0
    ref_gate = VocalCuesGate(args.vcbin, share_weights=True, allow_hub=False)
    for idx in range(0, n_s, step_v):
        ref_gate.reset()
        off = offsets[idx]
        ref_res = None
        for k in range(n_c):
            ref_res = ref_gate.step(chunks[off + k], vad_prob=0.9)
        assert ref_res is not None and final_out[idx] is not None
        got_allow, got_sp, got_cues = final_out[idx]
        if got_allow != bool(ref_res.allow_barge_in):
            gate_mismatches += 1
        max_abs_diff = max(max_abs_diff, abs(got_sp - float(ref_res.speech_prob)))
        for a, b in zip(got_cues, ref_res.cue_probs):
            max_abs_diff = max(max_abs_diff, abs(a - float(b)))
        checked += 1

    # Confirm zero-ORT / zero-NumPy still holds at exit
    assert "onnxruntime" not in sys.modules
    assert "numpy" not in sys.modules

    total_frames = n_s * n_c

    def _delta_mib(key: str, snap: dict[str, int]) -> float | None:
        if key in snap and key in rss_base:
            return round((snap[key] - rss_base[key]) / (1024.0 * 1024.0), 3)
        return None

    phys_key = "phys_footprint_bytes" if "phys_footprint_bytes" in rss_active else "ps_rss_bytes"
    active_delta_mib = _delta_mib(phys_key, rss_active)
    ps_delta_mib = _delta_mib("ps_rss_bytes", rss_active)
    total_active_phys_mib = round(rss_active.get(phys_key, 0) / (1024.0 * 1024.0), 3)
    total_active_ps_mib = round(rss_active.get("ps_rss_bytes", 0) / (1024.0 * 1024.0), 3)

    out = {
        "host": {
            "platform": platform.platform(),
            "machine": platform.machine(),
            "python": platform.python_version(),
        },
        "zero_ort_verified": ("onnxruntime" not in sys.modules),
        "zero_numpy_verified": ("numpy" not in sys.modules),
        "c_api_extension_loaded": True,
        "vcbin": args.vcbin.name,
        "weights_bytes": weights_bytes,
        "weights_kib": round(weights_bytes / 1024.0, 2),
        "stream_struct_bytes": stream_bytes,
        "stream_struct_kib": round(stream_bytes / 1024.0, 2),
        "n_streams": n_s,
        "chunks_per_stream": n_c,
        "total_frames": total_frames,
        "worker_threads": args.threads,
        "cold_first_ms": round(cold_first_ms, 3),
        "open_1000_total_ms": round(open_total_ms, 2),
        "open_per_call_ms": round(open_total_ms / n_s, 4),
        "concurrent_wall_total_ms": round(run_total_ms, 2),
        "aggregate_ms_per_frame": round(run_total_ms / total_frames, 4),
        "aggregate_rt_x": round((total_frames * 20.0) / run_total_ms, 1),
        "frame_latency_ms": {
            "min": round(all_lat_ms[0], 4),
            "p50": round(_pct(all_lat_ms, 50.0), 4),
            "p95": round(_pct(all_lat_ms, 95.0), 4),
            "p99": round(_pct(all_lat_ms, 99.0), 4),
            "p99_9": round(_pct(all_lat_ms, 99.9), 4),
            "max": round(all_lat_ms[-1], 4),
            "mean": round(sum(all_lat_ms) / len(all_lat_ms), 4),
        },
        "memory_rss": {
            "primary_metric": phys_key,
            "baseline_phys_mib": round(rss_base.get(phys_key, 0) / (1024.0 * 1024.0), 3),
            "after_open_1000_delta_phys_mib": _delta_mib(phys_key, rss_connect),
            "after_active_1000_delta_phys_mib": active_delta_mib,
            "after_active_1000_per_call_kib": round(((active_delta_mib or 0.0) * 1024.0) / n_s, 2),
            "after_active_1000_delta_ps_rss_mib": ps_delta_mib,
            "total_process_active_phys_mib": total_active_phys_mib,
            "total_process_active_ps_rss_mib": total_active_ps_mib,
            "under_20_mib_delta_pass": bool(active_delta_mib is not None and active_delta_mib < 20.0),
        },
        "isolation_check": {
            "checked_streams": checked,
            "gate_mismatches": gate_mismatches,
            "max_abs_diff": max_abs_diff,
            "bit_exact_pass": (gate_mismatches == 0 and max_abs_diff == 0.0),
        },
    }

    text = json.dumps(out, indent=2)
    if args.out_json is not None:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(text + "\n")
    print(text)

    # Keep gates alive until measurement finishes
    assert len(gates) == n_s


if __name__ == "__main__":
    main()
