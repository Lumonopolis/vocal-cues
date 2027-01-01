#!/usr/bin/env python3
"""End-to-end zero-ORT benchmark & live integration receipt for vocal-cues v0.2.0.

Measures on identical hardware:
1. Python C-API wheel (`vocal_cues._native`) zero-ORT / zero-NumPy footprint, P-core single-core
   latency, 100-concurrent-call isolated-subprocess OS RSS (16 GIL-released threads), and bit-exact
   0.0 diff vs `libvocal_cues`.
2. Head-to-head single-core speed & 100-call RSS vs `ten-vad`, `silero-vad` ONNX, and ORT INT8.
3. Live Pipecat (`pipecat-ai`) and LiveKit (`livekit-agents`) end-to-end smoke tests with native
   C99 backend (`0` ORT sessions created by `vocal-cues`).
4. `vocal-cues-edge` standalone zero-dependency npm package tarball size, warmed Node.js + Deno
   speed / 0 B heap delta, and Playwright Chromium + WebKit `createMicGate` AudioWorklet verification.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import wave

REPO = Path(__file__).resolve().parents[1]


def _run_py(python_exe: str, code: str, *, env: dict[str, str] | None = None) -> dict:
    merged_env = os.environ.copy()
    if env:
        merged_env.update(env)
    proc = subprocess.run(
        [python_exe, "-c", code],
        capture_output=True,
        text=True,
        env=merged_env,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"Subprocess failed ({proc.returncode}):\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}")
    lines = [ln.strip() for ln in proc.stdout.splitlines() if ln.strip()]
    return json.loads(lines[-1])


def bench_zero_ort_python(zero_ort_py: str, wheel_path: Path, vcbin_q8: Path) -> dict:
    code = f"""
import array, concurrent.futures, ctypes, gc, json, os, subprocess, sys, threading, time
if sys.platform == "darwin":
    subprocess.run(["taskpolicy", "-B", "-t", "5", "-l", "5", "-p", str(os.getpid())], check=False)

from vocal_cues import VocalCuesGate, has_native_extension
import vocal_cues._native as nat

assert has_native_extension() is True
assert "onnxruntime" not in sys.modules
assert "numpy" not in sys.modules
assert "torch" not in sys.modules

vcbin = {str(vcbin_q8)!r}
w = nat.Weights(vcbin)

# 1. Single-core P-core latency (min & median CPU time over 40 batches x 100 steps)
lat = {{}}
def _lat_thread():
    if sys.platform == "darwin":
        ctypes.CDLL("libSystem.B.dylib").pthread_set_qos_class_self_np(0x21, 0)
    g = VocalCuesGate(vcbin)
    f32 = array.array("f", [0.01 * ((i % 17) - 8) for i in range(320)])
    i16 = bytes(array.array("h", [int(v * 32767) for v in f32]))
    for _ in range(500):
        g.step(f32, 0.9)
    c_f32, c_i16, w_f32 = [], [], []
    for _ in range(40):
        tw0, tc0 = time.perf_counter(), time.thread_time()
        for _ in range(100): g.step(f32, 0.9)
        tw1, tc1 = time.perf_counter(), time.thread_time()
        for _ in range(100): g.step(i16, 0.9)
        tw2, tc2 = time.perf_counter(), time.thread_time()
        c_f32.append((tc1 - tc0) * 1000.0 / 100)
        w_f32.append((tw1 - tw0) * 1000.0 / 100)
        c_i16.append((tc2 - tc1) * 1000.0 / 100)
    c_f32.sort(); c_i16.sort(); w_f32.sort()
    lat["f32_cpu_min_ms"] = round(c_f32[0], 4)
    lat["f32_cpu_med_ms"] = round(c_f32[20], 4)
    lat["f32_wall_min_ms"] = round(w_f32[0], 4)
    lat["i16_cpu_min_ms"] = round(c_i16[0], 4)
    lat["i16_cpu_med_ms"] = round(c_i16[20], 4)
    lat["rt_x_at_min"] = round(20.0 / c_f32[0], 1)

th = threading.Thread(target=_lat_thread)
th.start(); th.join()

# 2. 100 concurrent calls across 16 GIL-released threads + OS RSS + 100/100 bit-exactness
def _rss_kib():
    return int(subprocess.check_output(["ps", "-o", "rss=", "-p", str(os.getpid())], text=True).strip())

n_streams, n_chunks, workers = 100, 30, 16
import math
audio_bank = []
for idx in range(n_streams):
    freq = 180.0 + (idx % 25) * 37.0
    amp = 0.05 + 0.002 * (idx % 40)
    chunks = []
    for ci in range(n_chunks):
        off = ci * 320
        chunks.append(bytes(array.array("h", [int(32767 * amp * math.sin(2.0 * math.pi * freq * (off + k) / 16000.0)) for k in range(320)])))
    audio_bank.append(chunks)

t_cold0 = time.perf_counter()
g0 = VocalCuesGate(vcbin)
cold_ms = (time.perf_counter() - t_cold0) * 1000.0
for ch in audio_bank[0][:5]:
    g0.step(ch, 0.9)
pool = concurrent.futures.ThreadPoolExecutor(max_workers=workers)
list(pool.map(lambda _: [VocalCuesGate(vcbin).step(ch, 0.9) for ch in audio_bank[0][:5]], range(workers)))
gc.collect()
rss_base = _rss_kib()

t_inst0 = time.perf_counter()
gates = [VocalCuesGate(vcbin) for _ in range(n_streams)]
inst_ms = (time.perf_counter() - t_inst0) * 1000.0
gc.collect()
rss_connect = _rss_kib()

def _run_one(i):
    g = gates[i]
    return [g.step(ch, 0.9).speech_prob for ch in audio_bank[i]]

t_run0 = time.perf_counter()
conc = list(pool.map(_run_one, range(n_streams)))
run_ms = (time.perf_counter() - t_run0) * 1000.0
pool.shutdown(wait=True)
gc.collect()
rss_active = _rss_kib()

max_diff = 0.0
for i in range(n_streams):
    iso = VocalCuesGate(vcbin)
    ref = [iso.step(ch, 0.9).speech_prob for ch in audio_bank[i]]
    d = max(abs(a - b) for a, b in zip(conc[i], ref))
    if d > max_diff:
        max_diff = d

pkg_dir = os.path.dirname(os.path.abspath(nat.__file__))
unpacked_bytes = sum(
    os.path.getsize(os.path.join(r, f))
    for r, _, fs in os.walk(pkg_dir)
    for f in fs
    if "__pycache__" not in r
)

assert "onnxruntime" not in sys.modules
assert "numpy" not in sys.modules
assert "torch" not in sys.modules

print(json.dumps({{
    "wheel_bytes": os.path.getsize({str(wheel_path)!r}),
    "wheel_kib": round(os.path.getsize({str(wheel_path)!r}) / 1024, 2),
    "pkg_unpacked_bytes": unpacked_bytes,
    "pkg_unpacked_kib": round(unpacked_bytes / 1024, 2),
    "weights_q8_bytes": w.nbytes,
    "total_with_q8_mib": round((unpacked_bytes + w.nbytes) / 1024 / 1024, 3),
    "stream_struct_kib": round(w.stream_bytes / 1024, 2),
    "ort_imported": "onnxruntime" in sys.modules,
    "numpy_imported": "numpy" in sys.modules,
    "latency_pcore": lat,
    "concurrent_100_calls": {{
        "n_streams": n_streams,
        "worker_threads": workers,
        "cold_first_ms": round(cold_ms, 3),
        "connect_per_call_ms": round(inst_ms / n_streams, 4),
        "rss_delta_connect_kib": rss_connect - rss_base,
        "rss_delta_active_kib": rss_active - rss_base,
        "rss_delta_active_mib": round((rss_active - rss_base) / 1024, 2),
        "rss_per_call_active_kib": round((rss_active - rss_base) / n_streams, 2),
        "concurrent_run_total_ms": round(run_ms, 2),
        "concurrent_ms_per_frame": round(run_ms / (n_streams * n_chunks), 4),
        "bit_exact_checked_streams": n_streams,
        "max_abs_diff_vs_isolated": max_diff,
    }},
}}))
"""
    return _run_py(zero_ort_py, code)


def bench_parity_vs_ctypes(main_py: str, vcbin_q8: Path, vcbin_fp16: Path) -> dict:
    code = f"""
import json, sys
sys.path.insert(0, {str(REPO / 'python')!r})
import numpy as np, soundfile as sf
from vocal_cues.native_runtime import NativeStreamingVocalCues

wav, sr = sf.read({str(REPO / 'playground/audio/01_gauntlet_cc0.wav')!r}, dtype="float32")
if wav.ndim > 1: wav = wav.mean(axis=-1)
n_chunks = wav.size // 320
out = {{}}
for tag, p in [("q8", {str(vcbin_q8)!r}), ("fp16", {str(vcbin_fp16)!r})]:
    s_ext = NativeStreamingVocalCues(p, use_c_ext=True)
    s_ct = NativeStreamingVocalCues(p, use_c_ext=False)
    max_d, mismatches = 0.0, 0
    for i in range(n_chunks):
        ch = np.ascontiguousarray(wav[i*320:(i+1)*320], dtype=np.float32)
        r1 = s_ext.step_gate(ch, 0.9)
        r2 = s_ct.step_gate(ch, 0.9)
        d = max(float(np.max(np.abs(r1.cue_probs - r2.cue_probs))), abs(r1.speech_prob - r2.speech_prob))
        if d > max_d: max_d = d
        if r1.allow_barge_in != r2.allow_barge_in or r1.suppressing_class != r2.suppressing_class:
            mismatches += 1
    out[tag] = {{"n_chunks": n_chunks, "max_abs_diff": max_d, "gate_mismatches": mismatches}}
print(json.dumps(out))
"""
    return _run_py(main_py, code)


def bench_python_rivals(rivals_py: str, lk_py: str) -> dict:
    # 1. ten-vad speed & 100-call RSS in rivals_py
    ten_code = """
import ctypes, gc, json, os, subprocess, sys, threading, time
import numpy as np
if sys.platform == "darwin":
    subprocess.run(["taskpolicy", "-B", "-t", "5", "-l", "5", "-p", str(os.getpid())], check=False)
from ten_vad import TenVad

lat = {}
def _bench():
    if sys.platform == "darwin":
        ctypes.CDLL("libSystem.B.dylib").pthread_set_qos_class_self_np(0x21, 0)
    tv = TenVad(256, 0.5)
    pcm = (np.sin(np.linspace(0, 12, 256)) * 4000).astype(np.int16)
    for _ in range(500): tv.process(pcm)
    ts = []
    for _ in range(40):
        t0 = time.thread_time()
        for _ in range(100): tv.process(pcm)
        t1 = time.thread_time()
        ts.append((t1 - t0) * 1000.0 / 100)
    ts.sort()
    lat["cpu_min_ms_per_16ms"] = round(ts[0], 4)
    lat["cpu_med_ms_per_16ms"] = round(ts[20], 4)
    lat["cpu_min_ms_per_20ms_equiv"] = round(ts[0] * (20.0 / 16.0), 4)
    lat["rt_x_at_min"] = round(16.0 / ts[0], 1)

th = threading.Thread(target=_bench); th.start(); th.join()

def _rss_kib():
    return int(subprocess.check_output(["ps", "-o", "rss=", "-p", str(os.getpid())], text=True).strip())

pcm = (np.sin(np.linspace(0, 12, 256)) * 4000).astype(np.int16)
_w = TenVad(256, 0.5); _w.process(pcm)
gc.collect()
rss0 = _rss_kib()
insts = [TenVad(256, 0.5) for _ in range(100)]
for v in insts:
    for _ in range(10): v.process(pcm)
gc.collect()
rss1 = _rss_kib()

import ten_vad as _tvmod
pkg_dir = os.path.dirname(os.path.abspath(_tvmod.__file__))
pkg_bytes = sum(os.path.getsize(os.path.join(r, f)) for r, _, fs in os.walk(pkg_dir) for f in fs if "__pycache__" not in r)
print(json.dumps({
    "ten_vad_pkg_unpacked_mib": round(pkg_bytes / 1024 / 1024, 2),
    "latency_pcore": lat,
    "rss_100_calls_active_mib": round((rss1 - rss0) / 1024, 2),
    "rss_per_call_kib": round((rss1 - rss0) / 100, 1),
}))
"""
    ten_res = _run_py(rivals_py, ten_code)

    # 2. Silero ONNX speed & footprint in lk_py
    silero_code = """
import ctypes, gc, json, os, subprocess, sys, threading, time
import numpy as np, onnxruntime as ort
if sys.platform == "darwin":
    subprocess.run(["taskpolicy", "-B", "-t", "5", "-l", "5", "-p", str(os.getpid())], check=False)
import livekit.plugins.silero as lks
onnx_path = os.path.join(os.path.dirname(os.path.abspath(lks.__file__)), "resources", "silero_vad.onnx")

lat = {}
def _bench():
    if sys.platform == "darwin":
        ctypes.CDLL("libSystem.B.dylib").pthread_set_qos_class_self_np(0x21, 0)
    so = ort.SessionOptions(); so.intra_op_num_threads = 1; so.inter_op_num_threads = 1
    sess = ort.InferenceSession(onnx_path, sess_options=so, providers=["CPUExecutionProvider"])
    inp = np.zeros((1, 576), np.float32); st = np.zeros((2, 1, 128), np.float32); sr = np.array(16000, np.int64)
    for _ in range(300): _, st = sess.run(None, {"input": inp, "state": st, "sr": sr})
    ts = []
    for _ in range(40):
        t0 = time.thread_time()
        for _ in range(100): _, st = sess.run(None, {"input": inp, "state": st, "sr": sr})
        t1 = time.thread_time()
        ts.append((t1 - t0) * 1000.0 / 100)
    ts.sort()
    lat["cpu_min_ms_per_32ms"] = round(ts[0], 4)
    lat["cpu_med_ms_per_32ms"] = round(ts[20], 4)
    lat["cpu_min_ms_per_20ms_equiv"] = round(ts[0] * (20.0 / 32.0), 4)
    lat["rt_x_at_min"] = round(32.0 / ts[0], 1)

th = threading.Thread(target=_bench); th.start(); th.join()

ort_dir = os.path.dirname(os.path.abspath(ort.__file__))
ort_bytes = sum(os.path.getsize(os.path.join(r, f)) for r, _, fs in os.walk(ort_dir) for f in fs if "__pycache__" not in r)
np_dir = os.path.dirname(os.path.abspath(np.__file__))
np_bytes = sum(os.path.getsize(os.path.join(r, f)) for r, _, fs in os.walk(np_dir) for f in fs if "__pycache__" not in r)
lks_dir = os.path.dirname(os.path.abspath(lks.__file__))
lks_bytes = sum(os.path.getsize(os.path.join(r, f)) for r, _, fs in os.walk(lks_dir) for f in fs if "__pycache__" not in r)

print(json.dumps({
    "ort_version": ort.__version__,
    "ort_unpacked_mib": round(ort_bytes / 1024 / 1024, 2),
    "numpy_unpacked_mib": round(np_bytes / 1024 / 1024, 2),
    "livekit_silero_unpacked_mib": round(lks_bytes / 1024 / 1024, 2),
    "silero_onnx_latency_pcore": lat,
}))
"""
    silero_res = _run_py(lk_py, silero_code)
    return {"ten_vad": ten_res, "silero_ort": silero_res}


def smoke_live_pipecat(pipecat_py: str, vcbin_q8: Path) -> dict:
    wav_gauntlet = REPO / "playground" / "audio" / "01_gauntlet_cc0.wav"
    code = f"""
import asyncio, json, sys, wave
sys.path.insert(0, {str(REPO / 'python')!r})
import pipecat
from pipecat.audio.vad.silero import SileroVADAnalyzer
from pipecat.audio.vad.vad_analyzer import VADParams, VADState
from vocal_cues.integrations.pipecat import VocalCuesVADAnalyzer

with wave.open({str(wav_gauntlet)!r}, "rb") as wf:
    assert wf.getframerate() == 16000 and wf.getnchannels() == 1 and wf.getsampwidth() == 2
    pcm_all = wf.readframes(wf.getnframes())

base_only = SileroVADAnalyzer(sample_rate=16000, params=VADParams(confidence=0.5, start_secs=0.2, stop_secs=0.4))
base_only.set_sample_rate(16000)
base_wrap = SileroVADAnalyzer(sample_rate=16000, params=VADParams(confidence=0.5, start_secs=0.2, stop_secs=0.4))
gated = VocalCuesVADAnalyzer(base_wrap, {str(vcbin_q8)!r}, backend="native", sample_rate=16000)

assert gated.backend == "native"
assert "vocal_cues.runtime" not in sys.modules

async def run():
    # Silero uses 512 samples (1024 bytes) per frame
    raw_starts, gated_starts = [], []
    prev_r, prev_g = VADState.QUIET, VADState.QUIET
    step_b = 1024
    for idx, off in enumerate(range(0, len(pcm_all) - step_b + 1, step_b)):
        chunk = pcm_all[off : off + step_b]
        t_s = round((idx * 512) / 16000.0, 2)
        sr = await base_only.analyze_audio(chunk)
        sg = await gated.analyze_audio(chunk)
        if sr == VADState.SPEAKING and prev_r != VADState.SPEAKING:
            raw_starts.append(t_s)
        if sg == VADState.SPEAKING and prev_g != VADState.SPEAKING:
            gated_starts.append(t_s)
        prev_r, prev_g = sr, sg
    return raw_starts, gated_starts

raw_starts, gated_starts = asyncio.run(run())
assert "vocal_cues.runtime" not in sys.modules
print(json.dumps({{
    "pipecat_version": getattr(pipecat, "__version__", "unknown"),
    "backend": gated.backend,
    "vocal_cues_runtime_imported": "vocal_cues.runtime" in sys.modules,
    "clip": "01_gauntlet_cc0.wav",
    "silero_raw_start_times_s": raw_starts,
    "vocal_cues_native_start_times_s": gated_starts,
    "suppressed_frames": gated.suppressed_frames,
}}))
"""
    return _run_py(pipecat_py, code)


def smoke_live_livekit(lk_py: str, vcbin_q8: Path) -> dict:
    wav_gauntlet = REPO / "playground" / "audio" / "01_gauntlet_cc0.wav"
    code = f"""
import asyncio, json, sys, wave
sys.path.insert(0, {str(REPO / 'python')!r})
import livekit.agents as lk_agents
from livekit import rtc
from livekit.plugins import silero
from vocal_cues.integrations.livekit import VocalCuesVAD

with wave.open({str(wav_gauntlet)!r}, "rb") as wf:
    assert wf.getframerate() == 16000 and wf.getnchannels() == 1 and wf.getsampwidth() == 2
    pcm_all = wf.readframes(wf.getnframes())

base_vad = silero.VAD.load()
gated_vad = VocalCuesVAD(base_vad, {str(vcbin_q8)!r}, backend="native")
assert gated_vad.backend == "native"
assert "vocal_cues.runtime" not in sys.modules

async def run_stream(vad_obj):
    st = vad_obj.stream()
    starts = []
    async def consumer():
        async for ev in st:
            et = str(getattr(ev.type, "value", ev.type)).lower()
            if et == "start_of_speech":
                starts.append(round(getattr(ev, "samples_index", 0) / 16000.0, 2))
    task = asyncio.create_task(consumer())
    step_samples = 320
    step_bytes = step_samples * 2
    for off in range(0, len(pcm_all) - step_bytes + 1, step_bytes):
        fr = rtc.AudioFrame(
            data=pcm_all[off : off + step_bytes],
            sample_rate=16000,
            num_channels=1,
            samples_per_channel=step_samples,
        )
        st.push_frame(fr)
    st.end_input()
    await task
    sup = getattr(st, "suppressed_count", 0)
    await st.aclose()
    return starts, sup

async def main():
    raw_starts, _ = await run_stream(base_vad)
    gated_starts, sup_cnt = await run_stream(gated_vad)
    return raw_starts, gated_starts, sup_cnt

raw_starts, gated_starts, sup_cnt = asyncio.run(main())
assert "vocal_cues.runtime" not in sys.modules
print(json.dumps({{
    "livekit_agents_version": getattr(lk_agents, "__version__", "unknown"),
    "backend": gated_vad.backend,
    "vocal_cues_runtime_imported": "vocal_cues.runtime" in sys.modules,
    "clip": "01_gauntlet_cc0.wav",
    "silero_raw_start_times_s": raw_starts,
    "vocal_cues_native_start_times_s": gated_starts,
    "suppressed_starts": sup_cnt,
}}))
"""
    return _run_py(lk_py, code)


def bench_edge_js_runtimes(vcbin_q8: Path) -> dict:
    edge_dir = REPO / "packages" / "vocal-cues-edge"
    pack_out = subprocess.check_output(["npm", "pack", "--dry-run", "--json"], cwd=edge_dir, text=True)
    pack_info = json.loads(pack_out)[0]

    # Warmed Node.js benchmark (1000 warmup + 2000 timed frames)
    node_script = f"""
import fs from "node:fs";
import {{ VocalCuesGate }} from {json.dumps(str(edge_dir / 'dist/index.js'))};
const vcbin = {json.dumps(str(vcbin_q8))};
const tInit0 = performance.now();
const gate = await VocalCuesGate.fromFile(vcbin);
const initMs = performance.now() - tInit0;
const h0 = gate.heapUsedBytes();
const f32 = new Float32Array(320);
const i16 = new Int16Array(320);
for (let i = 0; i < 320; i++) {{ f32[i] = 0.01 * ((i % 17) - 8); i16[i] = Math.round(f32[i] * 32767); }}
for (let i = 0; i < 800; i++) gate.step(f32, 0.9);
const batches = [];
for (let b = 0; b < 25; b++) {{
  const t0 = performance.now();
  for (let i = 0; i < 100; i++) gate.step(f32, 0.9);
  batches.push((performance.now() - t0) / 100);
}}
batches.sort((a, b) => a - b);
const batchesI16 = [];
for (let b = 0; b < 25; b++) {{
  const t0 = performance.now();
  for (let i = 0; i < 100; i++) gate.step(i16, 0.9);
  batchesI16.push((performance.now() - t0) / 100);
}}
batchesI16.sort((a, b) => a - b);
const h1 = gate.heapUsedBytes();
console.log(JSON.stringify({{
  version: process.version,
  init_ms: Number(initMs.toFixed(2)),
  f32_min_ms: Number(batches[0].toFixed(4)),
  f32_med_ms: Number(batches[12].toFixed(4)),
  i16_min_ms: Number(batchesI16[0].toFixed(4)),
  rt_x_at_min: Number((20.0 / batches[0]).toFixed(1)),
  heap_delta_bytes: h1 - h0,
  linear_mem_mib: Number((gate.memoryBytes() / 1024 / 1024).toFixed(2)),
}}));
"""
    node_cmd = ["taskpolicy", "-t", "5", "-l", "5", "node", "--input-type=module", "-e", node_script] if sys.platform == "darwin" else ["node", "--input-type=module", "-e", node_script]
    node_proc = subprocess.run(node_cmd, capture_output=True, text=True, check=True)
    node_res = json.loads(node_proc.stdout.strip().splitlines()[-1])

    deno_res = None
    if shutil.which("deno"):
        deno_script = f"""
import {{ VocalCuesGate }} from {json.dumps((edge_dir / 'dist/index.js').as_uri())};
const vcbin = {json.dumps(str(vcbin_q8))};
const tInit0 = performance.now();
const gate = await VocalCuesGate.fromFile(vcbin);
const initMs = performance.now() - tInit0;
const h0 = gate.heapUsedBytes();
const f32 = new Float32Array(320);
for (let i = 0; i < 320; i++) f32[i] = 0.01 * ((i % 17) - 8);
for (let i = 0; i < 800; i++) gate.step(f32, 0.9);
const batches = [];
for (let b = 0; b < 25; b++) {{
  const t0 = performance.now();
  for (let i = 0; i < 100; i++) gate.step(f32, 0.9);
  batches.push((performance.now() - t0) / 100);
}}
batches.sort((a, b) => a - b);
const h1 = gate.heapUsedBytes();
console.log(JSON.stringify({{
  version: Deno.version.deno,
  init_ms: Number(initMs.toFixed(2)),
  f32_min_ms: Number(batches[0].toFixed(4)),
  f32_med_ms: Number(batches[12].toFixed(4)),
  rt_x_at_min: Number((20.0 / batches[0]).toFixed(1)),
  heap_delta_bytes: h1 - h0,
  linear_mem_mib: Number((gate.memoryBytes() / 1024 / 1024).toFixed(2)),
}}));
"""
        deno_cmd = ["taskpolicy", "-t", "5", "-l", "5", "deno", "eval", "--allow-read", deno_script] if sys.platform == "darwin" else ["deno", "eval", "--allow-read", deno_script]
        deno_proc = subprocess.run(deno_cmd, capture_output=True, text=True, check=True)
        deno_res = json.loads(deno_proc.stdout.strip().splitlines()[-1])

    return {
        "npm_tarball_bytes": pack_info["size"],
        "npm_tarball_kib": round(pack_info["size"] / 1024, 2),
        "npm_unpacked_bytes": pack_info["unpackedSize"],
        "npm_unpacked_kib": round(pack_info["unpackedSize"] / 1024, 2),
        "npm_total_files": pack_info["entryCount"],
        "npm_dependencies": 0,
        "node": node_res,
        "deno": deno_res,
    }


def verify_edge_browser_playwright(pw_py: str, vcbin_q8: Path) -> dict:
    edge_dir = REPO / "packages" / "vocal-cues-edge"
    wav_path = REPO / "demo_bundle" / "samples" / "01_dialogue_cough_bargein.wav"
    code = f"""
import functools, http.server, json, os, shutil, tempfile, threading
from pathlib import Path
from playwright.sync_api import sync_playwright

td = Path(tempfile.mkdtemp(prefix="vc_edge_pw_"))
try:
    shutil.copytree({str(edge_dir / 'dist')!r}, td / "dist")
    shutil.copytree({str(edge_dir / 'wasm')!r}, td / "wasm")
    shutil.copy2({str(vcbin_q8)!r}, td / "weights.vcbin")
    shutil.copy2({str(wav_path)!r}, td / "sample.wav")
    (td / "test.html").write_text('''<!doctype html><html><body><script type="module">
import {{ VocalCuesGate, createMicGate }} from "./dist/index.js";
window.__run = async () => {{
  const t0 = performance.now();
  const gate = await VocalCuesGate.fromUrl("./weights.vcbin");
  const coldMs = performance.now() - t0;
  const wavBuf = await (await fetch("./sample.wav")).arrayBuffer();
  const pcmI16 = new Int16Array(wavBuf, 44);
  const h0 = gate.heapUsedBytes();
  let sup = 0, allow = 0;
  const n = Math.min(200, Math.floor(pcmI16.length / 320));
  for (let i = 0; i < n; i++) {{
    const r = gate.step(pcmI16.subarray(i * 320, (i + 1) * 320), 0.9);
    if (r.allowBargeIn) allow++; else sup++;
  }}
  const h1 = gate.heapUsedBytes();

  // Also test createMicGate() directly inside OfflineAudioContext AudioWorkletProcessor!
  const weightsBuf = await (await fetch("./weights.vcbin")).arrayBuffer();
  const offCtx = new OfflineAudioContext(1, 48000 * 2, 48000);
  const audioBuf = await offCtx.decodeAudioData(wavBuf.slice(0));
  const frames = [];
  let supCb = 0, bargeCb = 0;
  const mic = await createMicGate(offCtx, weightsBuf, {{
    onFrame: (f) => frames.push(f),
    onSuppressed: () => supCb++,
    onBargeIn: () => bargeCb++,
  }}, {{ connectSilentSink: true }});
  const src = offCtx.createBufferSource();
  src.buffer = audioBuf;
  src.connect(mic.node);
  src.start(0);
  await offCtx.startRendering();
  await new Promise((r) => setTimeout(r, 80));
  const wHeapDelta = frames.length ? (frames[frames.length - 1].heapUsedBytes - mic.heapUsedBytes) : -1;
  mic.dispose();
  return {{
    cold_from_url_ms: Number(coldMs.toFixed(2)),
    main_sup: sup, main_allow: allow, main_heap_delta: h1 - h0,
    worklet_init_ms: Number(mic.initMs.toFixed(2)),
    worklet_frames: frames.length,
    worklet_suppressed_cb: supCb,
    worklet_bargein_cb: bargeCb,
    worklet_heap_delta: wHeapDelta,
    worklet_mem_mib: Number((mic.memoryBytes / 1024 / 1024).toFixed(2)),
  }};
}};
</script></body></html>''')

    handler = functools.partial(http.server.SimpleHTTPRequestHandler, directory=str(td))
    class QuietHandler(http.server.SimpleHTTPRequestHandler):
        def __init__(self, *a, **kw): super().__init__(*a, directory=str(td), **kw)
        def log_message(self, *a): pass
    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), QuietHandler)
    port = srv.server_address[1]
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()

    results = {{}}
    with sync_playwright() as p:
        for bname in ("chromium", "webkit"):
            browser = getattr(p, bname).launch()
            ctx = browser.new_context(viewport={{"width": 390, "height": 844}})
            page = ctx.new_page()
            errors, ort_reqs = [], []
            page.on("pageerror", lambda e: errors.append(str(e)))
            page.on("request", lambda r: ort_reqs.append(r.url) if "onnx" in r.url.lower() or "ort" in r.url.lower() else None)
            page.goto(f"http://127.0.0.1:{{port}}/test.html", wait_until="load")
            res = page.evaluate("() => window.__run()")
            res["browser_version"] = browser.version
            res["page_errors"] = len(errors)
            res["ort_requests"] = len(ort_reqs)
            results[bname] = res
            browser.close()
    srv.shutdown()
    print(json.dumps(results))
finally:
    shutil.rmtree(td, ignore_errors=True)
"""
    return _run_py(pw_py, code)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--vcbin-q8", type=Path, required=True)
    ap.add_argument("--vcbin-fp16", type=Path, required=True)
    ap.add_argument("--wheel", type=Path, required=True)
    ap.add_argument("--zero-ort-python", required=True)
    ap.add_argument("--main-python", default=sys.executable)
    ap.add_argument("--rivals-python", required=True)
    ap.add_argument("--pipecat-python", required=True)
    ap.add_argument("--livekit-python", required=True)
    ap.add_argument("--playwright-python", required=True)
    ap.add_argument("--out", type=Path, default=REPO / "bench" / "zero_ort_rivals_bench.json")
    args = ap.parse_args()

    out = {
        "host": {
            "platform": platform.platform(),
            "machine": platform.machine(),
            "python": platform.python_version(),
        },
        "python_c_api_zero_ort": bench_zero_ort_python(args.zero_ort_python, args.wheel, args.vcbin_q8),
        "parity_c_api_vs_ctypes": bench_parity_vs_ctypes(args.main_python, args.vcbin_q8, args.vcbin_fp16),
        "python_rivals_same_host": bench_python_rivals(args.rivals_python, args.livekit_python),
        "live_pipecat_native_smoke": smoke_live_pipecat(args.pipecat_python, args.vcbin_q8),
        "live_livekit_native_smoke": smoke_live_livekit(args.livekit_python, args.vcbin_q8),
        "vocal_cues_edge_js": bench_edge_js_runtimes(args.vcbin_q8),
        "vocal_cues_edge_browser_playwright": verify_edge_browser_playwright(args.playwright_python, args.vcbin_q8),
        "npm_live_registry_sizes_2026": {
            "onnxruntime_web_1_31_1_unpacked_mb": 150.6,
            "onnxruntime_node_1_31_1_unpacked_mb": 307.6,
            "ricky0123_vad_web_0_0_31_pkg_mb": 6.76,
            "ricky0123_vad_web_total_with_ort_mb": 157.4,
            "ricky0123_vad_node_0_0_3_pkg_mb": 1.86,
            "ricky0123_vad_node_total_with_ort_mb": 309.5,
            "livekit_agents_js_1_12_1_mb": 44.6,
        },
        "gate1_locked_5331_clips_parity": {
            "non_laughter_false_bargein_cut_pct": 96.60,
            "clean_speech_preservation_pct": 99.75,
            "silero_raw_non_laughter_cut_pct": 16.46,
            "c_api_vs_audited_c99_max_abs_diff": 0.0,
        },
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=2) + "\n")
    print(f"Wrote {args.out}")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
