"""Tests for the freestanding C99 / CPython C-API / WASM-SIMD128 vocal-cues v0.2.0 kernel."""

from __future__ import annotations

import array
import asyncio
import concurrent.futures
import ctypes
import json
import os
from pathlib import Path
import shutil
import struct
import subprocess
import sys

import numpy as np
import pytest
import soundfile as sf

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "python"))

from vocal_cues import VocalCuesGate, has_native_extension
from vocal_cues.decode import BargeInGate
from vocal_cues.features import CHUNK_SAMPLES, StreamingMelExtractor
from vocal_cues.integrations import VoiceAgentBargeInFilter
from vocal_cues.integrations.livekit import VADEvent, VADEventType, VocalCuesVAD
from vocal_cues.integrations.pipecat import VocalCuesBargeInProcessor, VocalCuesVADAnalyzer
from vocal_cues.native_runtime import (
    NativeCompanionGate,
    NativeStreamingVocalCues,
    NativeVocalCuesWeights,
    _VcGateConfig,
    clear_native_weights_cache,
    resolve_native_library,
)
from vocal_cues.taxonomy import (
    DEFAULT_CLASS_HANGOVER_FRAMES,
    DEFAULT_GATE_CLASS_THRESHOLDS,
    DEFAULT_GATE_SUPPRESS_CLASSES,
    DEFAULT_SPEECH_CONFIRM_THRESHOLD,
    DEFAULT_SPEECH_OVERRIDE_CLASSES,
    DEFAULT_SPEECH_OVERRIDE_THRESHOLD,
)


def _find_vcbin(fname: str) -> Path | None:
    env_dir = os.environ.get("VOCAL_CUES_VCBIN_DIR")
    cands = [REPO / "native" / "weights" / fname]
    if env_dir:
        cands.insert(0, Path(env_dir) / fname)
    for cand in cands:
        if cand.is_file():
            return cand
    return None


def test_wasm_kernel_size_and_zero_imports() -> None:
    wasm_path = REPO / "packages" / "vocal-cues-web" / "wasm" / "vocal_cues_kernel.wasm"
    if not wasm_path.is_file():
        wasm_path = REPO / "native" / "build" / "vocal_cues_kernel.wasm"
    if not wasm_path.is_file():
        pytest.skip("vocal_cues_kernel.wasm not built; run native/build.sh")
    data = wasm_path.read_bytes()
    assert data[:4] == b"\x00asm"
    assert len(data) <= 35 * 1024, f"WASM kernel too large: {len(data)} B"

    edge_wasm = REPO / "packages" / "vocal-cues-edge" / "wasm" / "vocal_cues_kernel.wasm"
    if edge_wasm.is_file():
        assert edge_wasm.read_bytes() == data, "vocal-cues-edge WASM must match audited kernel byte-for-byte"

    pos, imports, exports = 8, [], []

    def uleb() -> int:
        nonlocal pos
        res, shift = 0, 0
        while True:
            b = data[pos]
            pos += 1
            res |= (b & 0x7F) << shift
            if not (b & 0x80):
                return res
            shift += 7

    while pos < len(data):
        sid = data[pos]
        pos += 1
        slen = uleb()
        end = pos + slen
        if sid == 2:
            imports.append(uleb())
        elif sid == 7:
            for _ in range(uleb()):
                nl = uleb()
                nm = data[pos : pos + nl].decode()
                pos += nl
                pos += 1
                uleb()
                exports.append(nm)
        pos = end

    assert imports == [], f"WASM kernel must have zero external imports, found {imports}"
    for req in (
        "memory",
        "vc_wasm_alloc",
        "vc_wasm_heap_used",
        "vc_wasm_init_weights",
        "vc_wasm_create_stream",
        "vc_wasm_reset",
        "vc_wasm_step_gate",
        "vc_wasm_step_pcm",
        "vc_wasm_flush",
    ):
        assert req in exports


def test_native_runtime_and_integrations_import_zero_onnxruntime() -> None:
    code = (
        f"import sys; sys.path.insert(0, {str(REPO / 'python')!r}); "
        "import vocal_cues; "
        "import vocal_cues.native_runtime; "
        "import vocal_cues.integrations; "
        "import vocal_cues.integrations.pipecat; "
        "import vocal_cues.integrations.livekit; "
        "assert 'onnxruntime' not in sys.modules; "
        "assert 'torch' not in sys.modules; "
        "assert 'vocal_cues.runtime' not in sys.modules"
    )
    subprocess.run([sys.executable, "-c", code], check=True)


def test_native_library_present_and_rejects_malformed_vcbin(tmp_path: Path) -> None:
    lib_path = resolve_native_library()
    assert lib_path.is_file()

    backends = [False] + ([True] if has_native_extension() else [])
    bad_short = tmp_path / "short.vcbin"
    bad_short.write_bytes(b"VC02" + b"\x00" * 16)
    for use_ext in backends:
        with pytest.raises(ValueError, match="vc_weights_init failed"):
            NativeVocalCuesWeights(bad_short, use_c_ext=use_ext)

    vcbin = _find_vcbin("vocal_cues_v02_q8.vcbin")
    if vcbin is not None:
        raw = bytearray(vcbin.read_bytes())

        bad_nz = bytearray(raw)
        struct.pack_into("<I", bad_nz, 48, 0x40000001)
        p_nz = tmp_path / "bad_nz.vcbin"
        p_nz.write_bytes(bad_nz)

        bad_br = bytearray(raw)
        struct.pack_into("<H", bad_br, 3712, 512)
        p_br = tmp_path / "bad_br.vcbin"
        p_br.write_bytes(bad_br)

        bad_mel = bytearray(raw)
        struct.pack_into("<H", bad_mel, 4896, 300)
        p_mel = tmp_path / "bad_mel.vcbin"
        p_mel.write_bytes(bad_mel)

        for use_ext in backends:
            for p_bad in (p_nz, p_br, p_mel):
                with pytest.raises(ValueError, match="vc_weights_init failed"):
                    NativeVocalCuesWeights(p_bad, use_c_ext=use_ext)


@pytest.mark.parametrize("fname", ["vocal_cues_v02_fp16.vcbin", "vocal_cues_v02_q8.vcbin"])
def test_native_mel_gate_flush_safety_and_multithread_isolation(fname: str) -> None:
    vcbin = _find_vcbin(fname)
    if vcbin is None:
        pytest.skip(f"{fname} not present locally")

    wav_path = REPO / "demo_bundle" / "samples" / "01_dialogue_cough_bargein.wav"
    wav, sr = sf.read(str(wav_path), dtype="float32")
    if wav.ndim > 1:
        wav = wav.mean(axis=-1)
    assert sr == 16000
    n_chunks = min(60, wav.size // CHUNK_SAMPLES)
    chunks = [np.ascontiguousarray(wav[i * CHUNK_SAMPLES : (i + 1) * CHUNK_SAMPLES], dtype=np.float32) for i in range(n_chunks)]

    # 1. Exact Log-Mel parity & NaN/Inf resilience (both PCM and direct step_mel, C-API & ctypes)
    backends = [False] + ([True] if has_native_extension() else [])
    for use_ext in backends:
        s = NativeStreamingVocalCues(vcbin, idle_reset_frames=0, use_c_ext=use_ext)
        ex = StreamingMelExtractor("fixed")
        max_mel_err = 0.0
        for ch in chunks[:20]:
            mel_c = s.extract_mel(ch)
            mel_py = ex.push(ch)
            max_mel_err = max(max_mel_err, float(np.max(np.abs(mel_c - mel_py))))
        assert max_mel_err < 1e-5, f"Log-Mel mismatch (use_c_ext={use_ext}): {max_mel_err}"

        with pytest.raises(ValueError, match="Expected 320 samples"):
            s.step_chunk(np.zeros(160, dtype=np.float32))
        with pytest.raises(ValueError, match="Expected 320 samples"):
            s.step_gate(np.zeros(0, dtype=np.float32), 0.9)

        s.reset()
        c_nan, sp_nan = s.step_chunk(np.full(CHUNK_SAMPLES, np.nan, dtype=np.float32))
        assert np.all(np.isfinite(c_nan)) and np.isfinite(sp_nan)
        c_inf, sp_inf = s.step_mel(np.full(160, np.inf, dtype=np.float32))
        assert np.all(np.isfinite(c_inf)) and np.isfinite(sp_inf)

    # 1b. Bit-exact 0.0 parity between CPython C-API extension and ctypes libvocal_cues
    if has_native_extension():
        s_ext = NativeStreamingVocalCues(vcbin, idle_reset_frames=25, use_c_ext=True)
        s_ct = NativeStreamingVocalCues(vcbin, idle_reset_frames=25, use_c_ext=False)
        for ch in chunks[:30]:
            r_ext = s_ext.step_gate(ch, 0.85)
            r_ct = s_ct.step_gate(ch, 0.85)
            assert r_ext.allow_barge_in == r_ct.allow_barge_in
            assert r_ext.suppressing_class == r_ct.suppressing_class
            assert float(np.max(np.abs(r_ext.cue_probs - r_ct.cue_probs))) == 0.0
            assert r_ext.speech_prob == r_ct.speech_prob

    # 2. Exact C99 BargeInGate parity vs Python BargeInGate (including suppress_mask=0)
    s_raw = NativeStreamingVocalCues(vcbin, idle_reset_frames=25)
    s_gate = NativeStreamingVocalCues(vcbin, idle_reset_frames=25)
    py_gate = BargeInGate(
        vad_threshold=0.50,
        suppress_classes=DEFAULT_GATE_SUPPRESS_CLASSES,
        class_thresholds=dict(DEFAULT_GATE_CLASS_THRESHOLDS),
        class_hangover_frames=dict(DEFAULT_CLASS_HANGOVER_FRAMES),
        speech_confirm_threshold=DEFAULT_SPEECH_CONFIRM_THRESHOLD,
        speech_override_threshold=DEFAULT_SPEECH_OVERRIDE_THRESHOLD,
        speech_override_classes=DEFAULT_SPEECH_OVERRIDE_CLASSES,
    )
    for i, ch in enumerate(chunks):
        vad = 0.85 if (i % 3 != 0) else 0.10
        c_raw, sp_raw = s_raw.step_chunk(ch)
        ch_rms = float(np.sqrt(np.mean(ch * ch)))
        allow_py, eff_py = py_gate.allow_barge_in_step(vad, c_raw, speech_prob=sp_raw, pcm_rms=ch_rms)
        sup_py, _ = py_gate.suppressing_cue(eff_py, speech_prob=py_gate.effective_speech_prob())

        res_c = s_gate.step_gate(ch, vad)
        assert res_c.allow_barge_in == allow_py
        assert res_c.suppressing_class == sup_py
        assert np.max(np.abs(res_c.effective_probs - eff_py)) < 1e-6

    s_ct_cfg = NativeStreamingVocalCues(vcbin, use_c_ext=False)
    cfg = _VcGateConfig()
    s_ct_cfg.lib.vc_gate_config_default(ctypes.byref(cfg))
    cfg.suppress_mask = 0
    cfg.idle_reset_frames = 7
    s_nosup = NativeStreamingVocalCues(vcbin, gate_config=cfg)
    r_nosup = s_nosup.step_gate(chunks[0], 0.90)
    assert r_nosup.allow_barge_in is True and r_nosup.suppressing_class is None

    # 3. Flush emits 2 finite lookahead frames & arbitrary chunk sizes match 320-sample streaming
    fl = s_raw.flush()
    assert len(fl) == 2
    assert all(np.all(np.isfinite(f.raw_probs)) and np.isfinite(f.speech_prob) for f in fl)

    full_wav = np.concatenate(chunks[:16])
    s_raw.reset()
    ref_320 = [f.raw_probs for ch in chunks[:16] for f in s_raw.push_pcm(ch)]
    for step_sz in (160, 512, 1024):
        s_raw.reset()
        got = []
        for off in range(0, full_wav.size, step_sz):
            got.extend(f.raw_probs for f in s_raw.push_pcm(full_wav[off : off + step_sz]))
        assert len(got) == len(ref_320)
        assert np.max(np.abs(np.stack(got) - np.stack(ref_320))) == 0.0

    # 4. clear_native_weights_cache() is safe while existing streams remain active (zero UAF)
    s_live = NativeStreamingVocalCues(vcbin, share_weights=True)
    c_before, sp_before = s_live.step_chunk(chunks[0])
    clear_native_weights_cache()
    c_after, sp_after = s_live.step_chunk(chunks[1])
    assert np.all(np.isfinite(c_before)) and np.all(np.isfinite(c_after)) and np.isfinite(sp_before) and np.isfinite(sp_after)

    # 5. 16-stream concurrent bit-exact isolation sharing one read-only mmap weight handle
    def _run_stream(idx: int) -> np.ndarray:
        st = NativeStreamingVocalCues(vcbin, share_weights=True)
        rng = np.random.default_rng(700 + idx)
        rows = []
        for _ in range(15):
            ch = rng.standard_normal(CHUNK_SAMPLES).astype(np.float32) * 0.05
            c, sp = st.step_chunk(ch)
            rows.append(np.append(c, sp))
        return np.stack(rows, axis=0)

    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
        conc = list(pool.map(_run_stream, range(16)))
    for i in range(16):
        iso = _run_stream(i)
        assert float(np.max(np.abs(conc[i] - iso))) == 0.0


def test_vocal_cues_gate_and_zero_ort_integrations() -> None:
    vcbin = _find_vcbin("vocal_cues_v02_q8.vcbin")
    if vcbin is None:
        pytest.skip("vocal_cues_v02_q8.vcbin not present locally")

    wav_path = REPO / "demo_bundle" / "samples" / "01_dialogue_cough_bargein.wav"
    wav, sr = sf.read(str(wav_path), dtype="float32")
    if wav.ndim > 1:
        wav = wav.mean(axis=-1)
    assert sr == 16000
    pcm_i16 = np.clip(wav * 32768.0, -32768, 32767).astype("<i2")
    pcm_bytes = pcm_i16.tobytes()

    # 1. Ergonomic VocalCuesGate accepts bytes, bytearray, unaligned memoryview, array, ndarray
    g = VocalCuesGate(vcbin)
    r_b = g.step(pcm_bytes[:640], vad_prob=0.9)
    r_ba = g.step(bytearray(pcm_bytes[640:1280]), vad_prob=0.9)
    r_mv = g.step(memoryview(b"\xff" + pcm_bytes[1280:1920])[1:], vad_prob=0.9)
    r_af = g.step(array.array("f", wav[960:1280].tolist()), vad_prob=0.9)
    r_ah = g.step(array.array("h", pcm_i16[1280:1600].tolist()), vad_prob=0.9)
    r_ad = g.step(array.array("d", wav[1600:1920].tolist()), vad_prob=0.9)
    assert all(isinstance(r.allow_barge_in, bool) and len(r.cue_probs) == 10 for r in (r_b, r_ba, r_mv, r_af, r_ah, r_ad))

    g.reset()
    assert g.push(pcm_bytes[:300], vad_prob=0.9) is None
    r_push = g.push(pcm_bytes[300:640], vad_prob=0.9)
    assert r_push is not None and abs(r_push.speech_prob - r_b.speech_prob) < 1e-6

    # 2. VoiceAgentBargeInFilter + NativeCompanionGate (backend='native')
    bf = VoiceAgentBargeInFilter(vcbin, backend="native")
    assert bf.backend == "native"
    assert isinstance(bf.companion, NativeCompanionGate)
    sup_bf, allow_bf = 0, 0
    for off in range(0, len(pcm_bytes) - 1024, 1024):
        dec = bf.evaluate(pcm_bytes[off : off + 1024], 0.9)
        if dec.allow_barge_in:
            allow_bf += 1
        else:
            sup_bf += 1
    assert sup_bf > 0 and allow_bf > 0

    # 3. Pipecat VocalCuesVADAnalyzer & VocalCuesBargeInProcessor (backend='native')
    class _DummyVad:
        sample_rate = 16000
        def num_frames_required(self) -> int: return 512
        def voice_confidence(self, _buf: bytes) -> float: return 0.92

    pc = VocalCuesVADAnalyzer(_DummyVad(), vcbin, backend="native")
    assert pc.backend == "native"
    for off in range(0, len(pcm_bytes) - 1024, 1024):
        pc.voice_confidence(pcm_bytes[off : off + 1024])
    assert pc.suppressed_frames > 0

    pushed = []
    proc = VocalCuesBargeInProcessor(vcbin, backend="native", on_push=lambda f, d: pushed.append(f))
    assert proc.backend == "native"
    class AudioRawFrame:
        def __init__(self, audio: bytes): self.audio, self.sample_rate, self.num_channels = audio, 16000, 1
    class UserStartedSpeakingFrame: pass

    async def _run_proc() -> None:
        for off in range(0, min(len(pcm_bytes), 640 * 15), 640):
            await proc.process_frame(AudioRawFrame(pcm_bytes[off : off + 640]))
        await proc.process_frame(UserStartedSpeakingFrame())

    asyncio.run(_run_proc())
    assert len(pushed) >= 15

    # 4. LiveKit VocalCuesVAD (backend='native')
    class _DummyLKStream:
        def __init__(self) -> None: self.evs: list[VADEvent] = []
        def push_frame(self, _f: object) -> None:
            self.evs.append(
                VADEvent(
                    type=VADEventType.START_OF_SPEECH,
                    samples_index=320,
                    timestamp=0.02,
                    speech_duration=0.02,
                    silence_duration=0.0,
                    probability=0.9,
                    speaking=True,
                )
            )
        def end_input(self) -> None: pass
        def __aiter__(self): self._i = 0; return self
        async def __anext__(self):
            if self._i >= len(self.evs): raise StopAsyncIteration
            ev = self.evs[self._i]; self._i += 1; return ev

    class _DummyLKVad:
        def stream(self) -> _DummyLKStream: return _DummyLKStream()

    lk = VocalCuesVAD(_DummyLKVad(), vcbin, backend="native")
    assert lk.backend == "native"

    async def _run_lk() -> int:
        st = lk.stream()
        for off in range(0, min(len(pcm_bytes), 640 * 20), 640):
            st.push_frame(pcm_bytes[off : off + 640])
        st.end_input()
        _ = [ev async for ev in st]
        return st.suppressed_count

    assert asyncio.run(_run_lk()) > 0


def test_fp16_native_matches_locked_fp32_onnx_under_1e3() -> None:
    vcbin = _find_vcbin("vocal_cues_v02_fp16.vcbin")
    env_onnx = os.environ.get("VOCAL_CUES_FP32_ONNX")
    fp32_onnx = Path(env_onnx) if env_onnx else (Path.home() / ".cache/vocal-cues-v02-run2/onnx_v02/vocal_cues_streaming_fp32.onnx")
    if vcbin is None or not fp32_onnx.is_file():
        pytest.skip("FP16 .vcbin or locked FP32 ONNX not available locally")

    import onnxruntime as ort

    wav_path = REPO / "demo_bundle" / "samples" / "01_dialogue_cough_bargein.wav"
    wav, _ = sf.read(str(wav_path), dtype="float32")
    if wav.ndim > 1:
        wav = wav.mean(axis=-1)
    n_chunks = wav.size // CHUNK_SAMPLES

    sess = ort.InferenceSession(str(fp32_onnx), providers=["CPUExecutionProvider"])
    ex = StreamingMelExtractor("fixed")
    h = np.zeros((2, 1, 224), np.float32)
    cc = np.zeros((1, 208, 124), np.float32)
    ns = NativeStreamingVocalCues(vcbin, idle_reset_frames=0)

    max_c, max_s = 0.0, 0.0
    for i in range(n_chunks):
        ch = np.ascontiguousarray(wav[i * CHUNK_SAMPLES : (i + 1) * CHUNK_SAMPLES], dtype=np.float32)
        mel = ex.push(ch)
        lc, la, h, cc = sess.run(None, {"mel_chunk": mel[None], "h_in": h, "conv_cache_in": cc})
        rc = 1.0 / (1.0 + np.exp(-np.clip(lc[0, 0], -30, 30)))
        rs = float(1.0 / (1.0 + np.exp(-np.clip(la[0, 0, 1], -30, 30))))
        nc, nsp = ns.step_chunk(ch)
        max_c = max(max_c, float(np.max(np.abs(nc - rc))))
        max_s = max(max_s, abs(nsp - rs))

    assert max_c <= 1e-3, f"FP16 cue max diff {max_c} > 1e-3"
    assert max_s <= 1e-3, f"FP16 speech max diff {max_s} > 1e-3"


def test_wasm_kernel_parity_bounds_and_zero_heap_growth_in_node() -> None:
    wasm_path = REPO / "packages" / "vocal-cues-web" / "wasm" / "vocal_cues_kernel.wasm"
    vcbin_q8 = _find_vcbin("vocal_cues_v02_q8.vcbin")
    vcbin_fp16 = _find_vcbin("vocal_cues_v02_fp16.vcbin")
    js_path = REPO / "packages" / "vocal-cues-web" / "dist" / "native_wasm.js"
    if not (wasm_path.is_file() and vcbin_q8 is not None and vcbin_fp16 is not None and js_path.is_file()):
        pytest.skip("WASM build, dist/native_wasm.js, or .vcbin weights not available")

    wav_path = REPO / "demo_bundle" / "samples" / "01_dialogue_cough_bargein.wav"
    wav, _ = sf.read(str(wav_path), dtype="float32")
    if wav.ndim > 1:
        wav = wav.mean(axis=-1)
    n_chunks = min(80, wav.size // CHUNK_SAMPLES)
    pcm_f32 = np.ascontiguousarray(wav[: n_chunks * CHUNK_SAMPLES], dtype="<f4")

    ns_fp16 = NativeStreamingVocalCues(vcbin_fp16, idle_reset_frames=0)
    ref_cues, ref_sps = [], []
    for i in range(n_chunks):
        c, sp = ns_fp16.step_chunk(pcm_f32[i * CHUNK_SAMPLES : (i + 1) * CHUNK_SAMPLES])
        ref_cues.append(c)
        ref_sps.append(sp)
    ref_cues_arr = np.stack(ref_cues, axis=0)
    ref_sps_arr = np.array(ref_sps, dtype=np.float32)

    script = f"""
import fs from "node:fs";
import {{ NativeWasmVocalCues }} from {json.dumps(str(js_path))};
const wasm = fs.readFileSync({json.dumps(str(wasm_path))});
const pcm = new Float32Array(new Uint8Array(fs.readFileSync("/dev/stdin")).buffer);
const nChunks = Math.floor(pcm.length / 320);

const q8 = await NativeWasmVocalCues.create(wasm, fs.readFileSync({json.dumps(str(vcbin_q8))}), {{ idleResetFrames: 0 }});
let threw = false;
try {{ q8.stepGateInPlace(new Float32Array(160), 0.9); }} catch (e) {{ threw = e instanceof RangeError; }}
if (!threw) throw new Error("expected RangeError on <320 chunk");
const h0 = q8.heapUsedBytes();
const q8Cues = [];
const q8Sps = [];
for (let i = 0; i < nChunks; i++) {{
  const r = q8.stepGateInPlace(pcm.subarray(i * 320, (i + 1) * 320), 0.9);
  q8Cues.push(Array.from(r.cueProbs));
  q8Sps.push(r.speechProb);
}}
if (q8.heapUsedBytes() !== h0) throw new Error("WASM heap grew during streaming");
const fl = q8.flush();
if (fl.cueProbs.length !== 2) throw new Error("expected 2 flush frames");

const fp16 = await NativeWasmVocalCues.create(wasm, fs.readFileSync({json.dumps(str(vcbin_fp16))}), {{ idleResetFrames: 0 }});
const fp16Cues = [];
const fp16Sps = [];
for (let i = 0; i < nChunks; i++) {{
  const r = fp16.stepPcmInPlace(pcm.subarray(i * 320, (i + 1) * 320));
  fp16Cues.push(Array.from(r.cueProbs));
  fp16Sps.push(r.speechProb);
}}
console.log(JSON.stringify({{ fp16Cues, fp16Sps, q8Cues, q8Sps }}));
"""
    proc = subprocess.run(
        ["node", "--input-type=module", "-e", script],
        input=pcm_f32.tobytes(),
        capture_output=True,
        check=True,
    )
    res = json.loads(proc.stdout.decode())
    assert float(np.max(np.abs(np.array(res["fp16Cues"], np.float32) - ref_cues_arr))) < 1e-4
    assert float(np.max(np.abs(np.array(res["fp16Sps"], np.float32) - ref_sps_arr))) < 1e-4
    assert float(np.max(np.abs(np.array(res["q8Cues"], np.float32) - ref_cues_arr))) < 0.01
    assert float(np.max(np.abs(np.array(res["q8Sps"], np.float32) - ref_sps_arr))) < 0.01


def test_vocal_cues_edge_package_in_node_and_deno() -> None:
    edge_js = REPO / "packages" / "vocal-cues-edge" / "dist" / "index.js"
    edge_wasm = REPO / "packages" / "vocal-cues-edge" / "wasm" / "vocal_cues_kernel.wasm"
    vcbin_q8 = _find_vcbin("vocal_cues_v02_q8.vcbin")
    vcbin_fp16 = _find_vcbin("vocal_cues_v02_fp16.vcbin")
    if not (edge_js.is_file() and edge_wasm.is_file() and vcbin_q8 and vcbin_fp16):
        pytest.skip("vocal-cues-edge dist or .vcbin weights not present locally")

    wav_path = REPO / "demo_bundle" / "samples" / "01_dialogue_cough_bargein.wav"
    wav, _ = sf.read(str(wav_path), dtype="float32")
    if wav.ndim > 1:
        wav = wav.mean(axis=-1)
    n_chunks = min(60, wav.size // CHUNK_SAMPLES)
    pcm_f32 = np.ascontiguousarray(wav[: n_chunks * CHUNK_SAMPLES], dtype="<f4")

    ns_fp16 = NativeStreamingVocalCues(vcbin_fp16, idle_reset_frames=0)
    ref_sp = np.array([ns_fp16.step_chunk(pcm_f32[i * 320 : (i + 1) * 320])[1] for i in range(n_chunks)], np.float32)

    node_script = f"""
import fs from "node:fs";
import {{ VocalCuesGate }} from {json.dumps(str(edge_js))};
const pcm = new Float32Array(new Uint8Array(fs.readFileSync("/dev/stdin")).buffer);
const nChunks = Math.floor(pcm.length / 320);

const g = await VocalCuesGate.fromFile({json.dumps(str(vcbin_fp16))}, {{ idleResetFrames: 0 }});
const h0 = g.heapUsedBytes();
const sp = [];
for (let i = 0; i < nChunks; i++) {{
  sp.push(g.step(pcm.subarray(i * 320, (i + 1) * 320), 0.9).speechProb);
}}
if (g.heapUsedBytes() !== h0) throw new Error("Node heap grew");

// Int16Array + arbitrary 512-sample push + Workers WebAssembly.Module
const wasmMod = new WebAssembly.Module(fs.readFileSync({json.dumps(str(edge_wasm))}));
const gq = await VocalCuesGate.create(fs.readFileSync({json.dumps(str(vcbin_q8))}), {{ wasm: wasmMod }});
const pcmI16 = new Int16Array(pcm.length);
for (let i = 0; i < pcm.length; i++) pcmI16[i] = Math.max(-32768, Math.min(32767, Math.round(pcm[i] * 32768)));
let gotPush = 0;
for (let off = 0; off < pcmI16.length; off += 512) {{
  const r = gq.push(pcmI16.subarray(off, Math.min(pcmI16.length, off + 512)), 0.9);
  if (r) gotPush++;
}}
if (gotPush === 0) throw new Error("push never emitted");
console.log(JSON.stringify({{ sp, gotPush }}));
"""
    proc = subprocess.run(
        ["node", "--input-type=module", "-e", node_script],
        input=pcm_f32.tobytes(),
        capture_output=True,
        check=True,
    )
    node_out = json.loads(proc.stdout.decode())
    assert float(np.max(np.abs(np.array(node_out["sp"], np.float32) - ref_sp))) < 1e-4

    if shutil.which("deno"):
        deno_script = f"""
import {{ VocalCuesGate }} from {json.dumps(edge_js.as_uri())};
const g = await VocalCuesGate.fromFile({json.dumps(str(vcbin_q8))});
const h0 = g.heapUsedBytes();
const buf = new Int16Array(320);
const r = g.step(buf, 0.9);
if (g.heapUsedBytes() !== h0) throw new Error("Deno heap grew");
if (typeof r.allowBargeIn !== "boolean") throw new Error("bad result");
console.log("DENO_OK");
"""
        dproc = subprocess.run(
            ["deno", "eval", "--allow-read", deno_script],
            capture_output=True,
            text=True,
            check=True,
        )
        assert "DENO_OK" in dproc.stdout


def test_audit_regressions_safety_audio_and_edge() -> None:
    """Regression tests covering C-API immutability/re-entrancy, _audio formats, ctypes parity, and fromUrl."""
    from vocal_cues.integrations._audio import pcm_rms, pcm_to_float32_16k, pcm_to_native_16k

    # 1. _audio: np.int16 RMS overflow/scaling, typed memoryview, big-endian, non-contiguous slices
    assert abs(pcm_rms(np.array([30000, 30000], dtype=np.int16)) - (30000.0 / 32768.0)) < 1e-4
    assert abs(pcm_rms(np.array([100, 100], dtype=np.int16)) - (100.0 / 32768.0)) < 1e-5
    assert np.isfinite(pcm_rms(memoryview(bytearray(16))[::2]))
    mv_f32_48k = memoryview(np.full(48, 0.5, dtype=np.float32))
    dec_48k = pcm_to_float32_16k(mv_f32_48k, sample_rate=48000, num_channels=1)
    assert dec_48k.size == 16 and float(np.max(np.abs(dec_48k - 0.5))) < 1e-5
    mv_i16 = memoryview(np.zeros(320, dtype=np.int16))
    _, n_lk = pcm_to_native_16k(mv_i16, sample_rate=16000, num_channels=1)
    assert n_lk == 320
    be_buf, n_be = pcm_to_native_16k(memoryview(np.full(320, 0.25, dtype=">f4")), sample_rate=16000, num_channels=1)
    assert n_be == 320 and isinstance(be_buf, np.ndarray) and be_buf.dtype == np.float32

    # 2. C-API Weights immutability, uninitialized Stream rejection, ctypes bytes/int16 parity
    vcbin = _find_vcbin("vocal_cues_v02_q8.vcbin")
    if vcbin is not None and has_native_extension():
        import vocal_cues._native as nat

        with pytest.raises(TypeError):
            nat.Weights.__new__(nat.Weights)
        w = nat.Weights(str(vcbin))
        s = nat.Stream(w)
        # Re-entrant __float__ mutating stream state must not crash or return garbage
        class _ReentrantVad:
            def __float__(self) -> float:
                s.reset()
                return 0.9
        r_re = s.step_gate(bytes(640), _ReentrantVad())
        assert isinstance(r_re[0], bool)

        # ctypes fallback matches C-API on bytes and np.int16 inputs
        pcm_i16 = (np.sin(np.linspace(0, 6, 320)) * 12000).astype(np.int16)
        s_ext = NativeStreamingVocalCues(vcbin, use_c_ext=True)
        s_ct = NativeStreamingVocalCues(vcbin, use_c_ext=False)
        re_b = s_ext.step_gate(pcm_i16.tobytes(), 0.9)
        rc_b = s_ct.step_gate(pcm_i16.tobytes(), 0.9)
        assert re_b.speech_prob == rc_b.speech_prob
        re_i = s_ext.step_gate(pcm_i16, 0.9)
        rc_i = s_ct.step_gate(pcm_i16, 0.9)
        assert re_i.speech_prob == rc_i.speech_prob

    # 3. vocal-cues-edge fromUrl("https://...") routes to fetch() in Node.js (NOT ENOENT fs open)
    edge_js = REPO / "packages" / "vocal-cues-edge" / "dist" / "index.js"
    if edge_js.is_file():
        probe = f"""
import {{ VocalCuesGate }} from {json.dumps(str(edge_js))};
let fetched = null;
globalThis.fetch = async (url) => {{ fetched = String(url); return new Response(null, {{ status: 404 }}); }};
try {{ await VocalCuesGate.fromUrl("https://example.invalid/model.vcbin"); }} catch (e) {{
  if (fetched !== "https://example.invalid/model.vcbin") throw new Error("did not route to fetch: " + String(e));
}}
console.log("FETCH_ROUTE_OK");
"""
        proc = subprocess.run(["node", "--input-type=module", "-e", probe], capture_output=True, text=True, check=True)
        assert "FETCH_ROUTE_OK" in proc.stdout


def test_v4_q4_mixed_bit_strict_c99_and_slab_allocator(tmp_path: Path) -> None:
    """Verify strict ISO C99 scalar portability, v4 Q4/Q4Q8 parity, and 64-slot slab lifecycle."""
    c_src = REPO / "native" / "vocal_cues.c"
    h_src = REPO / "native" / "vocal_cues.h"
    src_txt = c_src.read_text() + h_src.read_text()
    assert "__builtin_sqrt" not in src_txt, "Must not use non-ISO __builtin_sqrtf (breaks MSVC cl.exe)"
    assert "__fp16" not in src_txt, "Must not use non-ISO __fp16 under -std=c99 -pedantic"

    cc = shutil.which("clang") or shutil.which("cc")
    if cc:
        obj = tmp_path / "vc_scalar.o"
        subprocess.run(
            [cc, "-O2", "-DVC_FORCE_SCALAR", "-std=c99", "-pedantic", "-Wall", "-Wextra", "-Werror", "-c", str(c_src), "-o", str(obj)],
            check=True,
        )

    for fname, expected_stream in (("vocal_cues_v02_q4.vcbin", 18000), ("vocal_cues_v02_q4q8.vcbin", 32384)):
        vcbin = _find_vcbin(fname)
        if vcbin is None:
            continue
        pcm_i16 = (np.sin(np.linspace(0, 12, 320)) * 9000).astype(np.int16)
        s_ext = NativeStreamingVocalCues(vcbin, use_c_ext=True)
        s_ct = NativeStreamingVocalCues(vcbin, use_c_ext=False)
        assert s_ext.weights.stream_bytes == expected_stream
        assert s_ext.weights.dtype_code == 3
        r_ext = s_ext.step_gate(pcm_i16.tobytes(), 0.9)
        r_ct = s_ct.step_gate(pcm_i16.tobytes(), 0.9)
        assert r_ext.speech_prob == r_ct.speech_prob
        assert r_ext.allow_barge_in == r_ct.allow_barge_in
        assert np.all(np.isfinite(r_ext.cue_probs))

    # Multi-slab alloc/free/reuse stress test across 200 live streams (> 3 slabs of 64)
    q4_path = _find_vcbin("vocal_cues_v02_q4.vcbin") or _find_vcbin("vocal_cues_v02_q8.vcbin")
    if q4_path is not None and has_native_extension():
        chunk = bytes(640)
        gates = [VocalCuesGate(q4_path, share_weights=True, allow_hub=False) for _ in range(200)]
        ref = gates[0].step(chunk, 0.9).speech_prob
        for g in gates[1:]:
            assert g.step(chunk, 0.9).speech_prob == ref
        del gates[::2]
        extra = [VocalCuesGate(q4_path, share_weights=True, allow_hub=False) for _ in range(100)]
        for g in extra:
            assert g.step(chunk, 0.9).speech_prob == ref
        gates.clear()
        extra.clear()


def test_causal_onset_release_state_machine_and_impulsive_silence_reset() -> None:
    """Verify hysteresis-off hangover release, 2-chunk silence-armed onset ramp, and C99/Python parity."""
    gate = BargeInGate()
    # 1. Schmitt-trigger hysteresis-off hangover release:
    # Cough triggers 4-frame hangover; hovering at 0.045 (>= 0.5*0.06) under sp=0.76 MUST keep hangover,
    # while dropping to 0.02 (< 0.5*0.06) under sp=0.76 OR strong speech sp=0.85 (< 0.06) releases immediately.
    z = np.zeros(10, dtype=np.float32)
    cough = z.copy(); cough[2] = 0.25
    hover = z.copy(); hover[2] = 0.045
    decayed = z.copy(); decayed[2] = 0.02

    # Disarm fresh-onset ramp first with loud non-speech frames so we test hangover release cleanly.
    for _ in range(3):
        gate.push_frame(cough, speech_prob=0.10, pcm_rms=0.05)
    eff_hover = gate.push_frame(hover, speech_prob=0.76, pcm_rms=0.05)
    assert gate.suppressing_cue(eff_hover)[0] == "cough", "Must keep hangover when cue >= 0.5*th under moderate speech"
    eff_rel = gate.push_frame(decayed, speech_prob=0.76, pcm_rms=0.05)
    assert gate.suppressing_cue(eff_rel)[0] is None, "Must release hangover once cue < 0.5*th under sp>=0.75"

    # Strong speech (sp >= 0.84) releases non-music hangover at v < th, but keeps music hangover until v < 0.5*th.
    gate.reset()
    mus = z.copy(); mus[7] = 0.40
    mus_dip = z.copy(); mus_dip[7] = 0.12  # < 0.16 th, >= 0.08 (0.5*th)
    for _ in range(3):
        gate.push_frame(cough, speech_prob=0.10, pcm_rms=0.05)
    eff_hi = gate.push_frame(hover, speech_prob=0.85, pcm_rms=0.05)
    assert gate.suppressing_cue(eff_hi)[0] is None, "Strong speech sp>=0.84 should release decaying cough hangover"
    for _ in range(3):
        gate.push_frame(mus, speech_prob=0.10, pcm_rms=0.05)
    eff_mus_dip = gate.push_frame(mus_dip, speech_prob=0.85, pcm_rms=0.05)
    assert gate.suppressing_cue(eff_mus_dip)[0] == "music_singing", "Music hangover must hold on brief singing dip >= 0.5*th"

    # 2. Silence-armed 2-chunk fresh-onset ramp:
    # Quiet physical silence arms onset; Chunk 1 defers borderline impulsive (< 0.18) and confirms sp>=0.50;
    # Chunk 2 clamps impulsive immediately (>= 0.06) while deferring borderline music (< 0.35) on rising sp>=0.68.
    gate.reset()
    for _ in range(5):
        gate.push_frame(z, speech_prob=0.05, pcm_rms=0.001)
    c1_vec = z.copy(); c1_vec[2] = 0.12; c1_vec[7] = 0.28
    eff_c1 = gate.push_frame(c1_vec, speech_prob=0.55, pcm_rms=0.04)
    assert gate.suppressing_cue(eff_c1)[0] is None, "Chunk 1 from silence should defer borderline cue and confirm sp>=0.50"
    c2_mus = z.copy(); c2_mus[7] = 0.28
    eff_c2_mus = gate.push_frame(c2_mus, speech_prob=0.72, pcm_rms=0.05)
    assert gate.suppressing_cue(eff_c2_mus)[0] is None, "Chunk 2 rising speech >= 0.68 should defer borderline music < 0.35"

    gate.reset()
    for _ in range(5):
        gate.push_frame(z, speech_prob=0.05, pcm_rms=0.001)
    gate.push_frame(c1_vec, speech_prob=0.55, pcm_rms=0.04)
    c2_imp = z.copy(); c2_imp[2] = 0.09
    eff_c2_imp = gate.push_frame(c2_imp, speech_prob=0.72, pcm_rms=0.05)
    assert gate.suppressing_cue(eff_c2_imp)[0] == "cough", "Chunk 2 must clamp impulsive cues immediately (no 40 ms deferral)"

    # 2b. Edge branches: onset_loud_ns_run >= 2 disarm, Chunk-2 non-rising sp clamp, and any_strong abort.
    gate.reset()
    for _ in range(5):
        gate.push_frame(z, speech_prob=0.05, pcm_rms=0.001)
    for _ in range(2):
        gate.push_frame(z, speech_prob=0.10, pcm_rms=0.05)  # 2 loud non-speech frames disarm onset
    eff_disarmed = gate.push_frame(c1_vec, speech_prob=0.55, pcm_rms=0.05)
    assert gate.suppressing_cue(eff_disarmed)[0] is not None, "2 loud non-speech frames must disarm fresh-onset ramp"

    gate.reset()
    for _ in range(5):
        gate.push_frame(z, speech_prob=0.05, pcm_rms=0.001)
    gate.push_frame(c1_vec, speech_prob=0.70, pcm_rms=0.04)  # Chunk 1 sp=0.70
    eff_c2_flat = gate.push_frame(c2_mus, speech_prob=0.72, pcm_rms=0.05)  # rise +0.02 <= 0.03 -> NOT rising
    assert gate.suppressing_cue(eff_c2_flat)[0] == "music_singing", "Chunk 2 non-rising speech must clamp borderline music"

    gate.reset()
    for _ in range(5):
        gate.push_frame(z, speech_prob=0.05, pcm_rms=0.001)
    strong_imp = z.copy(); strong_imp[2] = 0.22  # >= 0.18 -> immediate strong abort on Chunk 1
    eff_strong = gate.push_frame(strong_imp, speech_prob=0.70, pcm_rms=0.05)
    assert gate.suppressing_cue(eff_strong)[0] == "cough", "Strong impulsive >= 0.18 must clamp immediately on Chunk 1"
    eff_after_abort = gate.push_frame(c2_mus, speech_prob=0.78, pcm_rms=0.05)
    assert gate.suppressing_cue(eff_after_abort)[0] == "music_singing", "any_strong on Chunk 1 must disarm Chunk 2 deferral"

    # 3. C99 vs Python BargeInGate bit-exact parity across q8, q4q8, and q4 + Stage-1/Stage-2 resets on real audio
    wav_path = REPO / "demo_bundle" / "samples" / "01_dialogue_cough_bargein.wav"
    gaunt_path = REPO / "playground" / "audio" / "01_gauntlet_cc0.wav"
    for vcbin_name in ("vocal_cues_v02_q8.vcbin", "vocal_cues_v02_q4q8.vcbin", "vocal_cues_v02_q4.vcbin"):
        vcbin = _find_vcbin(vcbin_name)
        if vcbin is None or not wav_path.is_file():
            continue
        wav, _ = sf.read(str(wav_path), dtype="float32")
        if wav.ndim > 1:
            wav = wav.mean(axis=-1)
        ns_gate = NativeStreamingVocalCues(vcbin, idle_reset_frames=25)
        ns_pcm = NativeStreamingVocalCues(vcbin, idle_reset_frames=25)
        py_gate = BargeInGate()
        for off in range(0, min(wav.size, 320 * 180), 320):
            ch = np.ascontiguousarray(wav[off : off + 320], dtype=np.float32)
            if ch.size < 320:
                break
            rms = float(np.sqrt(np.mean(ch * ch)))
            r_c = ns_gate.step_gate(ch, 0.9)
            c_p, sp_p = ns_pcm.step_chunk(ch)
            eff_p = py_gate.push_frame(c_p, speech_prob=sp_p, pcm_rms=rms)
            sup_p, _ = py_gate.suppressing_cue(eff_p)
            assert bool(r_c.allow_barge_in) == (sup_p is None), f"Gate mismatch on {vcbin_name}"
            assert float(np.max(np.abs(r_c.effective_probs - eff_p))) < 1e-6

    vcbin_q8 = _find_vcbin("vocal_cues_v02_q8.vcbin")
    vcbin_q4 = _find_vcbin("vocal_cues_v02_q4.vcbin")
    if vcbin_q8 is not None and wav_path.is_file():
        wav, _ = sf.read(str(wav_path), dtype="float32")
        if wav.ndim > 1:
            wav = wav.mean(axis=-1)
        # Stage-1 physical-silence GRU reset clears stale cough memory after 160 ms silence (disabled when 0).
        ns_rst = NativeStreamingVocalCues(vcbin_q8, idle_reset_frames=25)
        ns_norst = NativeStreamingVocalCues(vcbin_q8, idle_reset_frames=0)
        for off in range(320 * 175, min(wav.size, 320 * 215), 320):
            ch = np.ascontiguousarray(wav[off : off + 320], dtype=np.float32)
            ns_rst.step_chunk(ch)
            ns_norst.step_chunk(ch)
        sil_ch = np.zeros(320, dtype=np.float32)
        for _ in range(10):
            c_s_rst, _ = ns_rst.step_chunk(sil_ch)
            c_s_norst, _ = ns_norst.step_chunk(sil_ch)
        assert float(c_s_norst[2]) >= 0.06, f"Unreset GRU should retain stale cough >= threshold, got {c_s_norst[2]}"
        assert float(c_s_rst[2]) < 0.03, f"Stage-1 GRU reset must clear stale cough tail, got {c_s_rst[2]}"

        # Stage-2 full idle reset (25 quiet frames) is active when idle_reset_frames=25 and disabled when 0.
        if gaunt_path.is_file():
            gwav, _ = sf.read(str(gaunt_path), dtype="float32")
            if gwav.ndim > 1:
                gwav = gwav.mean(axis=-1)
            ns_g = NativeStreamingVocalCues(vcbin_q8, idle_reset_frames=25)
            ns_g0 = NativeStreamingVocalCues(vcbin_q8, idle_reset_frames=0)
            allows_25 = [
                bool(ns_g.step_gate(np.ascontiguousarray(gwav[i * 320 : (i + 1) * 320], np.float32), 1.0).allow_barge_in)
                for i in range(gwav.size // 320)
            ]
            allows_0 = [
                bool(ns_g0.step_gate(np.ascontiguousarray(gwav[i * 320 : (i + 1) * 320], np.float32), 1.0).allow_barge_in)
                for i in range(gwav.size // 320)
            ]
            assert sum(allows_25) >= 115, f"Expected full speech recovery after gauntlet distractors, got {sum(allows_25)}"
            assert sum(allows_0) < sum(allows_25), "idle_reset_frames=0 must disable Stage-2 full reset too"

            # 4. Node WASM causal reset parity with default idleResetFrames=25 on 01_gauntlet_cc0.wav
            edge_js = REPO / "packages" / "vocal-cues-edge" / "dist" / "index.js"
            if edge_js.is_file() and vcbin_q4 is not None:
                ns_q4 = NativeStreamingVocalCues(vcbin_q4, idle_reset_frames=25)
                q4_allows = [
                    bool(ns_q4.step_gate(np.ascontiguousarray(gwav[i * 320 : (i + 1) * 320], np.float32), 1.0).allow_barge_in)
                    for i in range(gwav.size // 320)
                ]
                node_script = f"""
import fs from "node:fs";
import {{ VocalCuesGate }} from {json.dumps(str(edge_js))};
const pcm = new Float32Array(new Uint8Array(fs.readFileSync("/dev/stdin")).buffer);
const nChunks = Math.floor(pcm.length / 320);
async function run(modelPath) {{
  const g = await VocalCuesGate.fromFile(modelPath);
  const h0 = g.heapUsedBytes();
  let allow = 0, firstAllow = -1;
  for (let i = 0; i < nChunks; i++) {{
    const r = g.step(pcm.subarray(i * 320, (i + 1) * 320), 1.0);
    if (r.allowBargeIn) {{ allow++; if (firstAllow < 0) firstAllow = i; }}
  }}
  return {{ allow, firstAllow, heapDelta: g.heapUsedBytes() - h0 }};
}}
console.log(JSON.stringify({{ q8: await run({json.dumps(str(vcbin_q8))}), q4: await run({json.dumps(str(vcbin_q4))}) }}));
"""
                proc = subprocess.run(
                    ["node", "--input-type=module", "-e", node_script],
                    input=np.ascontiguousarray(gwav[: (gwav.size // 320) * 320], dtype="<f4").tobytes(),
                    capture_output=True,
                    check=True,
                )
                wres = json.loads(proc.stdout.decode())
                assert wres["q8"]["heapDelta"] == 0 and wres["q4"]["heapDelta"] == 0
                assert wres["q8"]["allow"] == sum(allows_25) and wres["q8"]["firstAllow"] == allows_25.index(True)
                assert wres["q4"]["allow"] == sum(q4_allows) and wres["q4"]["firstAllow"] == q4_allows.index(True)


def test_runtime_multichunk_stage1_rms_and_native_livekit_adapter(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify runtime.py exact 320-sample chunking/sanitization, _NativeGateView sentinel, and LiveKit C1 ring."""
    import asyncio
    from vocal_cues import runtime as rt
    from vocal_cues.integrations.livekit import VADEvent, VADEventType, VocalCuesVADStream
    from vocal_cues.native_runtime import _NativeGateView, build_gate_config_dict

    # 1. _sanitized_rms2 matches C99 NaN/Inf/1e30/1e6 clamping
    bad = np.array([np.nan, np.inf, -np.inf, 2e30, 5e6, -5e6], dtype=np.float32)
    assert abs(rt._sanitized_rms2(bad) - (2.0 * (1e6 ** 2) / 6.0)) / (1e6 ** 2) < 1e-6

    # 2. StreamingVocalCuesSession multi-chunk 160/512/3200 Stage-1 timing & SileroCompanionGate per-chunk RMS
    class _FakeOrtSess:
        def __init__(self, script: list[tuple[float, float]]) -> None:
            self.script = script
            self.idx = 0
            self.h_norms: list[float] = []

        def run(self, _out: object, feed: dict[str, np.ndarray]) -> list[np.ndarray]:
            n_t = feed["mel_chunk"].shape[1] // 2
            h_in = feed["h_in"]
            self.h_norms.append(float(np.linalg.norm(h_in)))
            lc = np.full((1, n_t, 10), -10.0, dtype=np.float32)
            la = np.full((1, n_t, 2), -10.0, dtype=np.float32)
            for k in range(n_t):
                c_p, sp_p = self.script[min(self.idx, len(self.script) - 1)]
                self.idx += 1
                lc[0, k, 2] = float(np.log(max(c_p, 1e-5) / max(1.0 - c_p, 1e-5)))
                la[0, k, 1] = float(np.log(max(sp_p, 1e-5) / max(1.0 - sp_p, 1e-5)))
            h_out = np.ones_like(h_in, dtype=np.float32)
            cc_out = np.ones_like(feed["conv_cache_in"], dtype=np.float32)
            return [lc, la, h_out, cc_out]

    fake_meta = {"h_shape": (2, 1, 4), "cc_shape": (1, 4, 4), "n_cue_classes": 10, "has_speech_present": True}

    # Sub-320 (160-sample) pushes must wait full 160 ms (16 calls = 8 chunks), NEVER reset at 80 ms (8 calls).
    fake1 = _FakeOrtSess([(0.80, 0.05)] + [(0.15, 0.05)] * 20)
    monkeypatch.setattr(rt, "get_shared_onnx_session", lambda *a, **kw: (fake1, fake_meta))
    sess1 = rt.StreamingVocalCuesSession("dummy.onnx", idle_reset_frames=25)
    sess1.push_pcm(np.full(320, 0.1, dtype=np.float32))
    assert sess1._imp_cue_seen is True
    for i in range(14):  # 14 * 160 = 2240 samples = 7 chunks (140 ms) -> must NOT have reset yet
        sess1.push_pcm(np.zeros(160, dtype=np.float32))
        assert sess1._imp_cue_seen is True, f"Stage-1 reset fired too early at 160-sample call {i + 1}"
    sess1.push_pcm(np.zeros(160, dtype=np.float32))  # 15th call: 160 carried, still 7 chunks
    assert sess1._imp_cue_seen is True
    sess1.push_pcm(np.zeros(160, dtype=np.float32))  # 16th call: 8th exact 320-sample silent chunk -> Stage-1 resets h!
    assert fake1.h_norms[-1] == 0.0 and sess1._imp_cue_seen is False

    # Intra-batch 3200-sample call starting with _imp_cue_seen=False triggers cough on chunk 0 and resets on chunk 8!
    fake2 = _FakeOrtSess([(0.80, 0.05)] + [(0.15, 0.05)] * 15)
    monkeypatch.setattr(rt, "get_shared_onnx_session", lambda *a, **kw: (fake2, fake_meta))
    sess2 = rt.StreamingVocalCuesSession("dummy.onnx", idle_reset_frames=25)
    big_pcm = np.concatenate([np.full(320, 0.1, dtype=np.float32), np.zeros(320 * 9, dtype=np.float32)])
    preds2 = sess2.push_pcm(big_pcm)
    assert len(preds2) == 10
    assert preds2[0].pcm_rms is not None and abs(preds2[0].pcm_rms - 0.1) < 1e-5
    assert preds2[1].pcm_rms == 0.0
    assert fake2.h_norms[8] == 0.0, "Intra-batch silence after cough inside 3200-sample call must trigger Stage-1 GRU reset"

    # 512-sample Silero windows also require exact 8 * 320 = 2560 samples (5 windows = 2560), NEVER firing at 4 windows (2048 = 6 chunks)
    fake512 = _FakeOrtSess([(0.80, 0.05)] + [(0.15, 0.05)] * 20)
    monkeypatch.setattr(rt, "get_shared_onnx_session", lambda *a, **kw: (fake512, fake_meta))
    sess512 = rt.StreamingVocalCuesSession("dummy.onnx", idle_reset_frames=25)
    sess512.push_pcm(np.full(320, 0.1, dtype=np.float32))
    for w_idx in range(4):  # 4 * 512 = 2048 samples = 6 chunks + 128 carry -> must NOT reset yet
        sess512.push_pcm(np.zeros(512, dtype=np.float32))
        assert sess512._imp_cue_seen is True, f"Stage-1 reset fired too early at 512-sample window {w_idx + 1}"
    sess512.push_pcm(np.zeros(512, dtype=np.float32))  # 5 * 512 = 2560 samples = 8 exact chunks -> resets h!
    assert fake512.h_norms[-1] == 0.0 and sess512._imp_cue_seen is False

    # Custom suppress_classes mask parity in StreamingVocalCuesSession (excluding cough avoids setting _cue_seen)
    fake_mask = _FakeOrtSess([(0.80, 0.05)] * 3)
    monkeypatch.setattr(rt, "get_shared_onnx_session", lambda *a, **kw: (fake_mask, fake_meta))
    sess_mask = rt.StreamingVocalCuesSession("dummy.onnx", idle_reset_frames=25, suppress_classes=("sneeze",))
    sess_mask.push_pcm(np.full(320, 0.1, dtype=np.float32))
    assert sess_mask._cue_seen is False and sess_mask._imp_cue_seen is False

    # SileroCompanionGate.push_audio with multi-chunk buffer feeds per-320-sample RMS (not smudged batch RMS!)
    # Disarm onset first with 2 loud non-speech chunks, then push 4 silent chunks + 1 loud Chunk-1 onset in ONE buffer:
    # smudged batch RMS would be ~0.067 (>= 0.012) and fail to arm, whereas exact per-chunk RMS arms on chunks 0..3!
    fake3 = _FakeOrtSess([(0.01, 0.05)] * 6 + [(0.10, 0.55)])
    monkeypatch.setattr(rt, "get_shared_onnx_session", lambda *a, **kw: (fake3, fake_meta))
    comp = rt.SileroCompanionGate("dummy.onnx", idle_reset_frames=25)
    comp.push_audio(np.full(320 * 2, 0.15, dtype=np.float32))  # disarm onset
    buf_5 = np.concatenate([np.zeros(320 * 4, dtype=np.float32), np.full(320, 0.15, dtype=np.float32)])
    eff_5 = comp.push_audio(buf_5)
    assert comp.gate.suppressing_cue(eff_5)[0] is None, "Per-chunk RMS must arm silence onset even inside multi-chunk push_audio"

    # 3. _NativeGateView sentinel safety on 3-arg update() and cache-miss laughter prob isolation
    view = _NativeGateView(build_gate_config_dict())
    cough_eff = (0.0, 0.0, 0.25, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
    view.update(cough_eff, cough_eff, 0.90)  # 3-arg external caller omitting sup_cls -> MUST NOT fake cache-hit None
    assert view.suppressing_cue(cough_eff)[0] == "cough"
    # Cache miss on a non-laughter vector after a high-laughter frame must NOT inherit stale _last_cues[0]
    laugh_cues = (0.90, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
    view.update(laugh_cues, laugh_cues, 0.20, None, 0.0)
    other_vec = (0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
    assert view.suppressing_cue(other_vec, speech_prob=0.20)[0] == "non_speech"

    # 4. LiveKit VocalCuesVADStream preserves Chunk-1 onset confirmation (0.50 <= sp < 0.63) across historical _cue_ring
    class _FakeLKBase:
        def __init__(self, events: list[VADEvent]) -> None:
            self._events = list(events)
        def push_frame(self, _f: object) -> None:
            pass
        def __aiter__(self):
            return self
        async def __anext__(self) -> VADEvent:
            if not self._events:
                raise StopAsyncIteration
            return self._events.pop(0)

    class _FakeNativeComp:
        def __init__(self) -> None:
            self._use_c_ext = True
            self.session = type("_Meta", (), {"lookahead_frames": 2})()
            self.gate = _NativeGateView(build_gate_config_dict())
            self._calls = 0
        def reset(self) -> None:
            self.gate.reset()
        def push_audio(self, _pcm: object) -> tuple[float, ...]:
            self._calls += 1
            if self._calls == 1:
                # Chunk-1 fresh speech onset: sp=0.55 (< 0.63) but C99 confirmed onset -> sup_cls=None!
                eff = (0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
                self.gate.update(eff, eff, 0.55, None, 0.0)
            else:
                # Later frame overwrites _last_eff so historical lookup for frame 1 would cache-miss!
                eff = (0.0, 0.0, 0.30, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
                self.gate.update(eff, eff, 0.10, "cough", 0.30)
            return self.gate.effective_probs()

    async def _run_lk_exact() -> tuple[list[VADEvent], int]:
        ev_c1 = VADEvent(
            type=VADEventType.START_OF_SPEECH,
            samples_index=320,
            timestamp=0.02,
            speech_duration=0.02,
            silence_duration=0.0,
            probability=0.9,
            speaking=True,
        )
        lk_stream = VocalCuesVADStream(_FakeLKBase([ev_c1]), _FakeNativeComp(), is_native=True)
        lk_stream.push_frame(bytes(960 * 2))  # _samples_16k=960 -> ring_ts = 960 - 640 = 320 (C1 confirmed!)
        lk_stream.push_frame(bytes(320 * 2))  # _samples_16k=1280 -> ring_ts = 640 (cough overwrites _last_eff)
        out = [ev async for ev in lk_stream]
        return out, lk_stream.suppressed_count

    lk_out, lk_sup = asyncio.run(_run_lk_exact())
    assert lk_sup == 0 and len(lk_out) == 1, "LiveKit must preserve C99 Chunk-1 onset confirmation across _cue_ring"



