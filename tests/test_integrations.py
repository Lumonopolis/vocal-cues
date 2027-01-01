"""End-to-end CPU integration, Python<->TS parity, and CLI analyzer tests for vocal-cues."""

from __future__ import annotations

import asyncio
import json
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import soundfile as sf

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python"))

from vocal_cues.decode import BargeInGate
from vocal_cues.integrations import (
    VocalCuesBargeInProcessor,
    VocalCuesVAD,
    VocalCuesVADAnalyzer,
    VoiceAgentBargeInFilter,
    pcm_to_float32_16k,
)
from vocal_cues.integrations.livekit import VADCapabilities, VADEvent, VADEventType
from vocal_cues.integrations.pipecat import FrameDirection, VADParams, VADState
from vocal_cues.runtime import SileroVadSession
from vocal_cues.taxonomy import CLASSES, DEFAULT_CLASS_HANGOVER_FRAMES

STREAMING_INT8 = ROOT / "demo_bundle" / "models" / "vocal_cues_streaming_int8.onnx"
SILERO_ONNX = ROOT / "demo_bundle" / "models" / "silero_vad.onnx"
SAMPLES_DIR = ROOT / "demo_bundle" / "samples"


@dataclass
class _MockAudioFrame:
    data: bytes
    sample_rate: int = 16000
    num_channels: int = 1


@dataclass
class InputAudioRawFrame:
    audio: bytes
    sample_rate: int = 16000
    num_channels: int = 1


@dataclass
class VADUserStartedSpeakingFrame:
    timestamp_s: float = 0.0


@dataclass
class VADUserStoppedSpeakingFrame:
    timestamp_s: float = 0.0


def _make_vad_event(
    event_type: VADEventType,
    *,
    samples_index: int = 0,
    timestamp: float = 0.0,
    speech_duration: float = 0.0,
    silence_duration: float = 0.0,
    probability: float = 0.0,
    speaking: bool = False,
) -> VADEvent:
    return VADEvent(
        type=event_type,
        samples_index=samples_index,
        timestamp=timestamp,
        speech_duration=speech_duration,
        silence_duration=silence_duration,
        probability=probability,
        speaking=speaking,
    )


class _SileroLiveKitStream:
    """Realistic LiveKit silero.VADStream backed by real Silero-VAD v5 ONNX."""

    def __init__(self, silero: SileroVadSession, min_speech_frames: int = 2, min_silence_frames: int = 12) -> None:
        self._silero = silero
        self._silero.reset()
        self._min_speech = min_speech_frames
        self._min_silence = min_silence_frames
        self._q: asyncio.Queue[VADEvent | None] = asyncio.Queue()
        self._samples = 0
        self._speaking = False
        self._speech_n = 0
        self._sil_n = 0

    def push_frame(self, frame: _MockAudioFrame) -> None:
        pcm = pcm_to_float32_16k(frame.data, sample_rate=frame.sample_rate, num_channels=frame.num_channels)
        for p in self._silero.push_pcm(pcm):
            self._samples += SileroVadSession.WINDOW_SAMPLES
            t_s = self._samples / 16000.0
            active = p >= 0.5
            if active:
                self._speech_n += 1
                self._sil_n = 0
                if not self._speaking and self._speech_n >= self._min_speech:
                    self._speaking = True
                    self._q.put_nowait(
                        _make_vad_event(VADEventType.START_OF_SPEECH, samples_index=self._samples, timestamp=t_s, speaking=True)
                    )
            else:
                self._speech_n = 0
                if self._speaking:
                    self._sil_n += 1
                    if self._sil_n >= self._min_silence:
                        self._speaking = False
                        self._sil_n = 0
                        self._q.put_nowait(
                            _make_vad_event(VADEventType.END_OF_SPEECH, samples_index=self._samples, timestamp=t_s, speaking=False)
                        )
            self._q.put_nowait(
                _make_vad_event(
                    VADEventType.INFERENCE_DONE,
                    samples_index=self._samples,
                    timestamp=t_s,
                    probability=p,
                    speaking=self._speaking,
                )
            )

    def end_input(self) -> None:
        if self._speaking:
            self._speaking = False
            self._q.put_nowait(
                _make_vad_event(VADEventType.END_OF_SPEECH, samples_index=self._samples, timestamp=self._samples / 16000.0, speaking=False)
            )
        self._q.put_nowait(None)

    def __aiter__(self):
        return self

    async def __anext__(self) -> VADEvent:
        item = await self._q.get()
        if item is None:
            raise StopAsyncIteration
        return item


class _SileroLiveKitVAD:
    capabilities = VADCapabilities(update_interval=0.032)
    model = "silero-v5"

    def __init__(self, silero_path: Path) -> None:
        self._silero_path = silero_path

    def stream(self) -> _SileroLiveKitStream:
        return _SileroLiveKitStream(SileroVadSession(self._silero_path, threads=1))


class _SileroPipecatBase:
    sample_rate = 16000
    params = VADParams(confidence=0.5, start_secs=0.064, stop_secs=0.384)

    def __init__(self, silero_path: Path) -> None:
        self._silero = SileroVadSession(silero_path, threads=1)

    def num_frames_required(self) -> int:
        return 512

    def voice_confidence(self, buffer: bytes) -> float:
        pcm = pcm_to_float32_16k(buffer, sample_rate=self.sample_rate, num_channels=1)
        return self._silero.step_window(pcm)


def _to_48k_stereo_int16(wav_16k: np.ndarray) -> np.ndarray:
    up = np.repeat(wav_16k.astype(np.float32), 3)
    i16 = np.clip(np.round(up * 32767.0), -32768, 32767).astype("<i2")
    return np.stack([i16, i16], axis=1).reshape(-1)


def _run_livekit_clip(clip_path: Path, *, use_48k_stereo: bool = False) -> tuple[list[VADEvent], list[VADEvent], list[str]]:
    wav, sr = sf.read(str(clip_path), dtype="float32")
    assert sr == 16000
    base_vad = _SileroLiveKitVAD(SILERO_ONNX)
    suppressed: list[str] = []
    gated_vad = VocalCuesVAD(
        base_vad,
        STREAMING_INT8,
        on_cue_suppressed=lambda cue, _p, _ev: suppressed.append(cue),
    )

    async def _run(vad_obj):
        st = vad_obj.stream()
        if use_48k_stereo:
            pcm48 = _to_48k_stereo_int16(wav)
            step = 960 * 2  # 20 ms stereo @ 48 kHz
            for i in range(0, pcm48.size, step):
                st.push_frame(_MockAudioFrame(pcm48[i : i + step].tobytes(), sample_rate=48000, num_channels=2))
        else:
            pcm16 = np.clip(np.round(wav * 32767.0), -32768, 32767).astype("<i2")
            for i in range(0, pcm16.size, 320):
                st.push_frame(_MockAudioFrame(pcm16[i : i + 320].tobytes(), sample_rate=16000, num_channels=1))
        st.end_input()
        return [ev async for ev in st]

    raw_evs = asyncio.run(_run(base_vad))
    gated_evs = asyncio.run(_run(gated_vad))
    return raw_evs, gated_evs, suppressed


def test_livekit_adapter_real_demo_clips_and_48k_stereo() -> None:
    """Verify real LiveKit VocalCuesVAD suppresses cough/throat-clear/sneeze while preserving all speech turns."""
    # Clip 01 (48 kHz stereo WebRTC input!): Speech 0.35-2.63s, Cough 3.08-4.64s, Speech 5.09-7.39s
    raw01, gated01, sup01 = _run_livekit_clip(SAMPLES_DIR / "01_dialogue_cough_bargein.wav", use_48k_stereo=True)
    raw_starts = [e.timestamp for e in raw01 if e.type == VADEventType.START_OF_SPEECH]
    gated_starts = [e.timestamp for e in gated01 if e.type == VADEventType.START_OF_SPEECH]
    gated_ends = [e.timestamp for e in gated01 if e.type == VADEventType.END_OF_SPEECH]
    assert len(raw_starts) >= 3, f"Expected raw Silero to falsely trigger on cough: {raw_starts}"
    assert len(gated_starts) == 2, f"Expected exactly 2 speech turns after gating: {gated_starts}"
    assert len(gated_ends) == 2
    # Both real speech turns ([0.35, 2.63] and [5.09, 7.39]) pass; mid-pause cough ([3.08, 4.64]) is 100% blocked!
    assert 0.35 <= gated_starts[0] <= 1.25 and 5.09 <= gated_starts[1] <= 6.20, f"Unexpected turn starts: {gated_starts}"
    assert not any(3.00 <= t <= 4.75 for t in gated_starts)
    assert "cough" in sup01

    # Clip 03: Speech 0.35-2.35s, Throat clear 2.75-4.55s, Sneeze 5.00-5.62s, Speech 6.02-8.02s
    raw03, gated03, sup03 = _run_livekit_clip(SAMPLES_DIR / "03_dialogue_throat_sneeze.wav")
    raw_starts_03 = [e.timestamp for e in raw03 if e.type == VADEventType.START_OF_SPEECH]
    gated_starts_03 = [e.timestamp for e in gated03 if e.type == VADEventType.START_OF_SPEECH]
    assert len(raw_starts_03) >= 3
    assert not any(2.70 <= t <= 5.75 for t in gated_starts_03), f"Cue leaked through gate: {gated_starts_03}"
    assert any(0.35 <= t <= 1.25 for t in gated_starts_03) and any(6.00 <= t <= 7.00 for t in gated_starts_03)
    assert len(sup03) >= 1

    # Clip 05: Clean Speech Control (2 turns: both clean speech turns must pass cleanly!)
    _, gated05, _ = _run_livekit_clip(SAMPLES_DIR / "05_clean_speech_control.wav")
    gated_starts_05 = [e.timestamp for e in gated05 if e.type == VADEventType.START_OF_SPEECH]
    gated_ends_05 = [e.timestamp for e in gated05 if e.type == VADEventType.END_OF_SPEECH]
    assert len(gated_starts_05) == 2 and len(gated_ends_05) == 2
    assert 0.35 <= gated_starts_05[0] <= 1.80 and 3.40 <= gated_starts_05[1] <= 4.60


def test_livekit_cough_to_speech_recovery() -> None:
    """Verify deferred START_OF_SPEECH fires if user coughs and immediately keeps speaking without pausing."""

    class _MockStream:
        def __init__(self, events):
            self._evs = list(events)

        def push_frame(self, frame):
            pass

        def __aiter__(self):
            return self

        async def __anext__(self):
            if not self._evs:
                raise StopAsyncIteration
            return self._evs.pop(0)

    from vocal_cues.integrations.livekit import VocalCuesVADStream
    from vocal_cues.runtime import SileroCompanionGate

    comp = SileroCompanionGate(STREAMING_INT8)
    # Seed cough spike at frame 0, then clear buffer on subsequent clean frames
    p_cough = np.zeros(len(CLASSES), dtype=np.float32)
    p_cough[2] = 0.85
    comp.gate.push_frame(p_cough)

    evs = [
        _make_vad_event(VADEventType.START_OF_SPEECH, timestamp=0.10, speaking=True),
        _make_vad_event(VADEventType.INFERENCE_DONE, timestamp=0.13, probability=0.9, speaking=True),
        _make_vad_event(VADEventType.INFERENCE_DONE, timestamp=0.30, probability=0.9, speaking=True),
        _make_vad_event(VADEventType.INFERENCE_DONE, timestamp=0.33, probability=0.9, speaking=True),
        _make_vad_event(VADEventType.INFERENCE_DONE, timestamp=0.36, probability=0.9, speaking=True),
        _make_vad_event(VADEventType.END_OF_SPEECH, timestamp=0.80, speaking=False),
    ]
    stream = VocalCuesVADStream(_MockStream(evs), comp, recovery_frames=3)

    async def _collect():
        out = []
        idx = 0
        async for ev in stream:
            out.append(ev)
            idx += 1
            if idx == 1:
                # After first muted INFERENCE_DONE, flush hangover with clean speech frames
                for _ in range(10):
                    comp.gate.push_frame(np.zeros(len(CLASSES), dtype=np.float32))
        return out

    res = asyncio.run(_collect())
    types = [e.type for e in res]
    assert stream.suppressed_count == 1
    assert VADEventType.START_OF_SPEECH in types and VADEventType.END_OF_SPEECH in types


def test_pipecat_vad_analyzer_and_barge_in_processor_real_clips() -> None:
    """Verify both Pipecat adapters (VADAnalyzer & FrameProcessor) on real demo_bundle clips."""
    # 1. VocalCuesVADAnalyzer on Clip 01 (cough) & Clip 05 (clean control)
    for fname, expect_suppressed, cue_window in [
        ("01_dialogue_cough_bargein.wav", True, (3.00, 4.75)),
        ("03_dialogue_throat_sneeze.wav", True, (2.70, 5.75)),
        ("05_clean_speech_control.wav", False, None),
    ]:
        wav, _ = sf.read(str(SAMPLES_DIR / fname), dtype="float32")
        pcm16 = np.clip(np.round(wav * 32767.0), -32768, 32767).astype("<i2")
        sup: list[str] = []
        analyzer = VocalCuesVADAnalyzer(
            _SileroPipecatBase(SILERO_ONNX),
            STREAMING_INT8,
            on_cue_suppressed=lambda cue, _cp, _vp: sup.append(cue),
        )

        async def _drive_analyzer():
            starts: list[float] = []
            in_speech = False
            for i in range(0, pcm16.size - 512 + 1, 512):
                st = await analyzer.analyze_audio(pcm16[i : i + 512].tobytes())
                if st == VADState.SPEAKING and not in_speech:
                    starts.append((i + 512) / 16000.0)
                    in_speech = True
                elif st == VADState.QUIET and in_speech:
                    in_speech = False
            return starts

        starts = asyncio.run(_drive_analyzer())
        assert len(starts) == 2, f"{fname}: expected 2 speech turns, got {starts}"
        if cue_window is not None:
            assert not any(cue_window[0] <= t <= cue_window[1] for t in starts), f"{fname} leaked: {starts}"
        if expect_suppressed:
            assert len(sup) > 0, f"{fname}: expected cue frames suppressed"

    # 2. VocalCuesBargeInProcessor driving InputAudioRawFrame (48 kHz) + VADUserStarted/StoppedSpeakingFrame
    wav01, _ = sf.read(str(SAMPLES_DIR / "01_dialogue_cough_bargein.wav"), dtype="float32")
    raw_evs, _, _ = _run_livekit_clip(SAMPLES_DIR / "01_dialogue_cough_bargein.wav")
    emitted: list[object] = []
    proc = VocalCuesBargeInProcessor(STREAMING_INT8, on_push=lambda f, _d: emitted.append(f))

    async def _drive_proc():
        # Feed 48 kHz mono chunks + inject raw Silero START/STOP frames at their exact sample timestamps
        ev_by_sample: dict[int, list[VADEvent]] = {}
        for ev in raw_evs:
            if ev.type in (VADEventType.START_OF_SPEECH, VADEventType.END_OF_SPEECH):
                ev_by_sample.setdefault(ev.samples_index, []).append(ev)
        up48 = np.clip(np.round(np.repeat(wav01, 3) * 32767.0), -32768, 32767).astype("<i2")
        cur_16k = 0
        for i in range(0, wav01.size, 512):
            seg48 = up48[i * 3 : (i + 512) * 3]
            await proc.process_frame(InputAudioRawFrame(audio=seg48.tobytes(), sample_rate=48000, num_channels=1), FrameDirection.DOWNSTREAM)
            cur_16k += 512
            for ev in ev_by_sample.get(cur_16k, []):
                if ev.type == VADEventType.START_OF_SPEECH:
                    await proc.process_frame(VADUserStartedSpeakingFrame(ev.timestamp), FrameDirection.DOWNSTREAM)
                else:
                    await proc.process_frame(VADUserStoppedSpeakingFrame(ev.timestamp), FrameDirection.DOWNSTREAM)

    asyncio.run(_drive_proc())
    fwd_starts = [f.timestamp_s for f in emitted if isinstance(f, VADUserStartedSpeakingFrame)]
    fwd_stops = [f.timestamp_s for f in emitted if isinstance(f, VADUserStoppedSpeakingFrame)]
    assert proc.suppressed_turns >= 1
    assert len(fwd_starts) == 2 and len(fwd_stops) == 2
    assert not any(3.00 <= t <= 4.75 for t in fwd_starts)

    # 3. Legacy VoiceAgentBargeInFilter backward compatibility check on real clean speech (Clip 05)
    wav05, _ = sf.read(str(SAMPLES_DIR / "05_clean_speech_control.wav"), dtype="float32")
    pcm05 = np.clip(np.round(wav05 * 32767.0), -32768, 32767).astype("<i2")
    filt = VoiceAgentBargeInFilter(STREAMING_INT8, class_hangover_frames=DEFAULT_CLASS_HANGOVER_FRAMES)
    allowed_speech = 0
    for i in range(0, min(pcm05.size, 32000), 320):
        dec = filt.evaluate(pcm05[i : i + 320], silero_vad_prob=0.90)
        if dec.allow_barge_in:
            allowed_speech += 1
    assert allowed_speech >= 50


def test_python_ts_barge_in_gate_hangover_and_worklet_parity() -> None:
    """Verify exact Python <-> TypeScript parity for class-aware BargeInGate + AudioWorklet ring buffer."""
    dist_js = ROOT / "packages" / "vocal-cues-web" / "dist" / "index.js"
    assert dist_js.is_file(), "Build packages/vocal-cues-web (npm run build) before running tests"

    # Build a 32-frame sequence exercising cough (4f), breathing (2f), causal hangover release (sp>=0.75),
    # speech_confirm, dominant laughter, speech_override, and silence-armed onset hysteresis
    seq = np.zeros((32, len(CLASSES)), dtype=np.float32)
    seq[1, 2] = 0.05   # cough impulse (threshold 0.04 -> active for 4 frames: idx 1..4, clears at idx 5!)
    seq[7, 2] = 0.05   # cough impulse followed immediately by strong speech (sp=0.78 >= 0.75 -> releases at idx 8!)
    seq[12, 6] = 0.25  # breathing spike (threshold 0.18 -> active for 2 frames: idx 12..13, clears at idx 14!)
    seq[18, 1] = 0.12  # soft sigh (threshold 0.20 -> must NOT block breathy speech!)
    seq[20, 7] = 0.85  # pure music_singing (speech_prob=0.10 -> suppressed!)
    seq[22, 7] = 0.85  # music_singing WITH human speaking over it (speech_prob=0.88 -> ALLOWED!)
    seq[24, 0] = 0.82  # dominant allowed laughter at low speech_prob -> ALLOWED!
    seq[30, 2] = 0.10  # weak impulsive cue on C1 fresh speech onset after 4 quiet frames -> deferred!
    vads = [0.90] * 32
    vads[0] = 0.20  # low VAD -> blocked by VAD, not cue
    sp_seq = [0.68] * 32  # above speech_confirm (0.55) and below hangover_release (0.75)
    sp_seq[8] = 0.78      # strong clean speech releases prior cough hangover immediately
    sp_seq[15] = 0.10
    sp_seq[16] = 0.10     # low speech_prob with zero cues -> blocked by speech_confirm as "non_speech"!
    sp_seq[17] = 0.68
    sp_seq[18] = 0.68
    sp_seq[19] = 0.10
    sp_seq[20] = 0.10
    sp_seq[21] = 0.88
    sp_seq[22] = 0.88
    sp_seq[23] = 0.10
    sp_seq[24] = 0.10
    sp_seq[25] = 0.10
    rms_seq: list[float | None] = [None] * 26 + [0.002, 0.002, 0.002, 0.002, 0.08, 0.08]

    class_th = {"cough": 0.04, "breathing": 0.18, "sigh": 0.20, "music_singing": 0.12}
    py_gate = BargeInGate(
        vad_threshold=0.50,
        cue_suppress_threshold=0.06,
        class_thresholds=class_th,
        class_hangover_frames=DEFAULT_CLASS_HANGOVER_FRAMES,
        speech_confirm_threshold=0.55,
        speech_override_threshold=0.80,
    )
    py_out = []
    for t in range(32):
        allow, eff = py_gate.allow_barge_in_step(vads[t], seq[t], speech_prob=sp_seq[t], pcm_rms=rms_seq[t])
        cue, prob = py_gate.suppressing_cue(eff)
        py_out.append({"allow": allow, "cue": cue, "prob": round(prob, 6), "eff": [round(float(v), 6) for v in eff]})

    # Sanity-check exact impulse (4f) vs breath (2f) hangover, causal hangover release, speech_confirm,
    # dominant laughter, speech-over-music override, and silence-armed onset hysteresis
    assert all(not py_out[t]["allow"] and py_out[t]["cue"] == "cough" for t in range(1, 5))
    assert py_out[5]["allow"] is True
    assert py_out[7]["allow"] is False and py_out[7]["cue"] == "cough"
    assert py_out[8]["allow"] is True and py_out[8]["cue"] is None  # causal hangover release at sp=0.78 >= 0.75!
    assert all(not py_out[t]["allow"] and py_out[t]["cue"] == "breathing" for t in range(12, 14))
    assert py_out[14]["allow"] is True
    assert py_out[16]["allow"] is False and py_out[16]["cue"] == "non_speech"
    assert py_out[18]["allow"] is True  # soft sigh below 0.20 does NOT clip breathy speech!
    assert py_out[20]["allow"] is False and py_out[20]["cue"] == "music_singing"
    assert py_out[22]["allow"] is True and py_out[22]["cue"] is None  # speech_override lets speech-over-music barge in!
    assert py_out[24]["allow"] is True and py_out[24]["cue"] is None  # dominant allowed laughter passes!
    assert py_out[25]["allow"] is False  # laughter hangover alone does NOT hijack next frame!
    assert py_out[30]["allow"] is True and py_out[30]["cue"] is None  # C1 onset hysteresis defers weak impulsive cue!

    node_script = f"""
import {{ BargeInGate, DEFAULT_CLASS_HANGOVER_FRAMES, PcmResamplerRingBuffer, VOCAL_CUES_WORKLET_SOURCE }} from {str(dist_js)!r};
const seq = {json.dumps(seq.tolist())};
const vads = {json.dumps(vads)};
const spSeq = {json.dumps(sp_seq)};
const rmsSeq = {json.dumps(rms_seq)};
const gate = new BargeInGate({{
  vadThreshold: 0.50,
  cueSuppressThreshold: 0.06,
  classThresholds: {json.dumps(class_th)},
  classHangoverFrames: DEFAULT_CLASS_HANGOVER_FRAMES,
  speechConfirmThreshold: 0.55,
  speechOverrideThreshold: 0.80,
}});
const tsOut = [];
for (let t = 0; t < seq.length; t++) {{
  const {{ allowBargeIn, effectiveProbs }} = gate.allowBargeInStep(vads[t], new Float32Array(seq[t]), spSeq[t], rmsSeq[t]);
  const sup = gate.suppressingCue(effectiveProbs);
  tsOut.push({{
    allow: allowBargeIn,
    cue: sup.label,
    prob: Math.round(sup.prob * 1e6) / 1e6,
    eff: Array.from(effectiveProbs, (v) => Math.round(v * 1e6) / 1e6),
  }});
}}
// Test PcmResamplerRingBuffer with 48 kHz stereo 128-sample WebAudio quanta (30 quanta = 80 ms -> 4 x 320 frames)
const rb48 = new PcmResamplerRingBuffer(48000, 16000, 320);
let frames48 = [];
for (let q = 0; q < 30; q++) {{
  const chL = new Float32Array(128).fill(0.25);
  const chR = new Float32Array(128).fill(0.75);
  frames48.push(...rb48.push([chL, chR]));
}}
// Test 44.1 kHz mono 128-sample quanta (40 quanta = ~116 ms -> 5 x 320 frames)
const rb44 = new PcmResamplerRingBuffer(44100, 16000, 320);
let frames44 = [];
for (let q = 0; q < 40; q++) {{
  frames44.push(...rb44.push(new Float32Array(128).fill(0.5)));
}}
// Verify AudioWorklet source executes cleanly in an isolated scope with zero module globals
let workletCtor = null;
class _FakeProc {{ constructor() {{ this.port = {{ postMessage: (f) => workletPosted.push(f) }}; }} }}
const workletPosted = [];
const runWorklet = new Function("AudioWorkletProcessor", "registerProcessor", "sampleRate", VOCAL_CUES_WORKLET_SOURCE);
runWorklet(_FakeProc, (_name, ctor) => {{ workletCtor = ctor; }}, 48000);
const procInst = new workletCtor({{}});
for (let q = 0; q < 30; q++) procInst.process([[new Float32Array(128).fill(0.25), new Float32Array(128).fill(0.75)]]);
console.log(JSON.stringify({{
  tsOut,
  n48: frames48.length,
  len48: frames48[0]?.length ?? 0,
  val48: frames48[0]?.[0] ?? 0,
  n44: frames44.length,
  val44: frames44[0]?.[10] ?? 0,
  wlPosted: workletPosted.length,
  wlLen: workletPosted[0]?.length ?? 0,
  wlVal: workletPosted[0]?.[0] ?? 0,
}}));
"""
    raw = subprocess.check_output(["node", "--input-type=module", "-e", node_script], text=True)
    res = json.loads(raw)
    assert res["tsOut"] == py_out, f"Python<->TS BargeInGate mismatch!\nPY={py_out}\nTS={res['tsOut']}"
    assert res["n48"] == 4 and res["len48"] == 320 and abs(res["val48"] - 0.5) < 1e-6
    assert res["n44"] >= 5 and abs(res["val44"] - 0.5) < 1e-5
    assert res["wlPosted"] == 4 and res["wlLen"] == 320 and abs(res["wlVal"] - 0.5) < 1e-6


def test_cli_analyze_json_and_text() -> None:
    """Verify `vocal-cues analyze <wav> --json` runs end-to-end on real audio with Silero barge-in summary."""
    clip = SAMPLES_DIR / "01_dialogue_cough_bargein.wav"
    out_json = subprocess.check_output(
        [sys.executable, "-m", "vocal_cues.cli", "analyze", str(clip), "--model", str(STREAMING_INT8), "--json", "--class-hangover"],
        cwd=str(ROOT),
        env={**dict(__import__("os").environ), "PYTHONPATH": str(ROOT / "python")},
        text=True,
    )
    data = json.loads(out_json)
    assert data["duration_s"] > 7.0
    assert any(e["label"] == "cough" for e in data["events"])
    bi = data["barge_in"]
    assert bi["class_hangover"] is True
    assert bi["barge_in_allowed_frames"] > 50
    assert bi["suppressed_frames"] > 10
    assert any(s["cue"] == "cough" for s in bi["suppressed_segments"])

    out_txt = subprocess.check_output(
        [sys.executable, "-m", "vocal_cues.cli", "analyze", str(clip), "--model", str(STREAMING_INT8)],
        cwd=str(ROOT),
        env={**dict(__import__("os").environ), "PYTHONPATH": str(ROOT / "python")},
        text=True,
    )
    assert "cough" in out_txt and "Barge-in gate" in out_txt


def _has_module(name: str) -> bool:
    import importlib.util

    parts = name.split(".")
    for i in range(1, len(parts) + 1):
        if importlib.util.find_spec(".".join(parts[:i])) is None:
            return False
    return True


def test_pipecat_cleanup_and_livekit_min_silence_forwarding() -> None:
    """Verify VocalCuesVADAnalyzer.cleanup() forwarding and VocalCuesVAD.min_silence_duration forwarding."""
    cleaned: list[str] = []

    class _BasePc(_SileroPipecatBase):
        async def cleanup(self) -> None:
            cleaned.append("base_cleaned")

    an = VocalCuesVADAnalyzer(_BasePc(SILERO_ONNX), STREAMING_INT8)
    asyncio.run(an.cleanup())
    assert cleaned == ["base_cleaned"]

    class _BaseLk(_SileroLiveKitVAD):
        min_silence_duration = 0.42

    lk_v = VocalCuesVAD.load(_BaseLk(SILERO_ONNX), STREAMING_INT8)
    assert abs(lk_v.min_silence_duration - 0.42) < 1e-6


def test_real_livekit_and_pipecat_frameworks_end_to_end() -> None:
    """When real livekit-agents/livekit-plugins-silero or pipecat-ai are installed, exercise their real runtime."""
    wav01, sr = sf.read(str(SAMPLES_DIR / "01_dialogue_cough_bargein.wav"), dtype="float32")
    assert sr == 16000
    pcm16 = np.clip(np.round(wav01 * 32767.0), -32768, 32767).astype("<i2")

    if _has_module("livekit.plugins.silero"):
        from livekit import rtc
        from livekit.plugins import silero as lk_silero

        base_vad = lk_silero.VAD.load(min_speech_duration=0.05, min_silence_duration=0.30)
        suppressed_lk: list[str] = []
        gated_vad = VocalCuesVAD(
            base_vad,
            STREAMING_INT8,
            on_cue_suppressed=lambda cue, _p, _ev: suppressed_lk.append(cue),
        )

        async def _run_lk(vad_obj):
            st = vad_obj.stream()
            try:
                for i in range(0, pcm16.size - 320 + 1, 320):
                    chunk = pcm16[i : i + 320]
                    st.push_frame(
                        rtc.AudioFrame(
                            data=chunk.tobytes(),
                            sample_rate=16000,
                            num_channels=1,
                            samples_per_channel=320,
                        )
                    )
                st.end_input()
                return [ev async for ev in st]
            finally:
                await st.aclose()

        raw_evs = asyncio.run(_run_lk(base_vad))
        gated_evs = asyncio.run(_run_lk(gated_vad))
        raw_starts = [e.samples_index / 16000.0 for e in raw_evs if e.type == VADEventType.START_OF_SPEECH]
        gated_starts = [e.samples_index / 16000.0 for e in gated_evs if e.type == VADEventType.START_OF_SPEECH]
        assert len(raw_starts) >= 3, f"Real LiveKit Silero should fire on cough: {raw_starts}"
        assert len(gated_starts) == 2, f"Expected 2 speech turns after gating: {gated_starts}"
        assert not any(3.00 <= t <= 4.75 for t in gated_starts), f"Cough leaked: {gated_starts}"
        assert "cough" in suppressed_lk

    if _has_module("pipecat.audio.vad.silero"):
        from pipecat.audio.vad.silero import SileroVADAnalyzer
        from pipecat.frames.frames import (
            EndFrame,
            InputAudioRawFrame as PcInputAudioRawFrame,
            StartFrame,
            VADUserStartedSpeakingFrame as PcVadStart,
            VADUserStoppedSpeakingFrame as PcVadStop,
        )
        from pipecat.pipeline.pipeline import Pipeline
        from pipecat.pipeline.runner import PipelineRunner
        from pipecat.pipeline.task import PipelineParams, PipelineTask
        from pipecat.processors.frame_processor import FrameDirection as PcDir, FrameProcessor

        sup_pc: list[str] = []
        base_pc = SileroVADAnalyzer(params=VADParams(confidence=0.5, start_secs=0.064, stop_secs=0.384, min_volume=0.0))
        gated_pc = VocalCuesVADAnalyzer(
            base_pc,
            STREAMING_INT8,
            on_cue_suppressed=lambda cue, _cp, _vp: sup_pc.append(cue),
        )
        gated_pc.set_sample_rate(16000)

        async def _run_pc_analyzer():
            starts: list[float] = []
            in_speech = False
            for i in range(0, pcm16.size - 512 + 1, 512):
                st = await gated_pc.analyze_audio(pcm16[i : i + 512].tobytes())
                if st == VADState.SPEAKING and not in_speech:
                    starts.append((i + 512) / 16000.0)
                    in_speech = True
                elif st == VADState.QUIET and in_speech:
                    in_speech = False
            return starts

        pc_starts = asyncio.run(_run_pc_analyzer())
        assert len(pc_starts) == 2, f"Real Pipecat SileroVADAnalyzer expected 2 turns, got {pc_starts}"
        assert not any(3.00 <= t <= 4.75 for t in pc_starts), f"Cough leaked: {pc_starts}"
        assert "cough" in sup_pc

        # Also exercise VocalCuesBargeInProcessor inside a real Pipecat Pipeline + PipelineTask
        collected: list[object] = []

        class _Sink(FrameProcessor):
            async def process_frame(self, frame, direction):
                await super().process_frame(frame, direction)
                collected.append(frame)
                await self.push_frame(frame, direction)

        proc = VocalCuesBargeInProcessor(STREAMING_INT8)
        pipeline = Pipeline([proc, _Sink()])

        async def _run_pc_pipeline():
            task = PipelineTask(pipeline, params=PipelineParams(audio_in_sample_rate=16000))
            runner = PipelineRunner(handle_sigint=False)

            async def _feed():
                await asyncio.sleep(0.02)
                for i in range(0, pcm16.size - 512 + 1, 512):
                    t_s = i / 16000.0
                    await task.queue_frame(
                        PcInputAudioRawFrame(audio=pcm16[i : i + 512].tobytes(), sample_rate=16000, num_channels=1)
                    )
                    if abs(t_s - 0.512) < 0.017 or abs(t_s - 3.328) < 0.017 or abs(t_s - 5.248) < 0.017:
                        await task.queue_frame(PcVadStart())
                    if abs(t_s - 2.560) < 0.017 or abs(t_s - 4.480) < 0.017 or abs(t_s - 7.168) < 0.017:
                        await task.queue_frame(PcVadStop())
                await task.queue_frame(EndFrame())

            await asyncio.gather(runner.run(task), _feed())

        asyncio.run(_run_pc_pipeline())
        kept_starts = [f for f in collected if isinstance(f, PcVadStart)]
        kept_stops = [f for f in collected if isinstance(f, PcVadStop)]
        assert proc.suppressed_turns >= 1, f"Expected cough turn suppressed, got {proc.suppressed_turns}"
        assert len(kept_starts) == 2, f"Expected 2 speech starts forwarded (cough dropped, speech kept), got {len(kept_starts)}"
        assert len(kept_stops) == 2, f"Expected 2 speech stops forwarded, got {len(kept_stops)}"


def test_shared_session_pool_100_concurrent_streams_and_invalidation(tmp_path: Path) -> None:
    """Verify thread-safe ONNX session pool, mtime invalidation, adapter cleanup, and 100-stream bit-exact isolation."""
    import concurrent.futures
    import os
    import shutil
    from vocal_cues.features import CHUNK_SAMPLES
    from vocal_cues.runtime import StreamingVocalCuesSession, clear_session_cache, session_cache_info

    clear_session_cache()
    # 1. Thundering-herd cold start: 16 concurrent threads incur exactly 1 ONNX graph load
    with concurrent.futures.ThreadPoolExecutor(max_workers=16) as ex:
        herd = list(ex.map(lambda _: StreamingVocalCuesSession(STREAMING_INT8), range(16)))
    assert all(s.sess is herd[0].sess for s in herd)
    info = session_cache_info()
    assert info["size"] == 1 and info["misses"] == 1 and info["hits"] == 15

    # Opt-out share_session=False allocates a dedicated session
    unshared = StreamingVocalCuesSession(STREAMING_INT8, share_session=False)
    assert unshared.sess is not herd[0].sess

    # 2. Disk mtime invalidation loads a fresh session automatically
    tmp_model = tmp_path / "copied_int8.onnx"
    shutil.copy2(STREAMING_INT8, tmp_model)
    s_a = StreamingVocalCuesSession(tmp_model)
    st = tmp_model.stat()
    os.utime(tmp_model, ns=(st.st_atime_ns, st.st_mtime_ns + 5_000_000))
    s_b = StreamingVocalCuesSession(tmp_model)
    assert s_b.sess is not s_a.sess

    # 3. 100 concurrent distinct streams across 16 OS threads: bit-exact (max abs diff == 0.0) vs isolated runs
    n_streams, n_chunks = 100, 20
    audio_bank = []
    for i in range(n_streams):
        rng = np.random.default_rng(7000 + i)
        t = np.arange(n_chunks * CHUNK_SAMPLES, dtype=np.float32) / 16000.0
        wav = ((0.06 + 0.001 * i) * np.sin(2.0 * np.pi * (200.0 + (i % 20) * 41.0) * t) + 0.02 * rng.standard_normal(t.size)).astype(np.float32)
        audio_bank.append([wav[k * CHUNK_SAMPLES : (k + 1) * CHUNK_SAMPLES] for k in range(n_chunks)])

    sessions = [StreamingVocalCuesSession(STREAMING_INT8) for _ in range(n_streams)]
    assert all(s.sess is herd[0].sess for s in sessions)

    def _run_one(idx: int) -> np.ndarray:
        rows = []
        for ch in audio_bank[idx]:
            for f in sessions[idx].push_pcm(ch):
                rows.append(np.append(f.raw_probs, f.speech_prob if f.speech_prob is not None else -1.0))
        return np.stack(rows, axis=0)

    with concurrent.futures.ThreadPoolExecutor(max_workers=16) as ex:
        conc = list(ex.map(_run_one, range(n_streams)))

    max_diff = 0.0
    for idx in range(n_streams):
        iso = StreamingVocalCuesSession(STREAMING_INT8)
        iso_rows = []
        for ch in audio_bank[idx]:
            for f in iso.push_pcm(ch):
                iso_rows.append(np.append(f.raw_probs, f.speech_prob if f.speech_prob is not None else -1.0))
        max_diff = max(max_diff, float(np.max(np.abs(conc[idx] - np.stack(iso_rows, axis=0)))))
    assert max_diff == 0.0, f"Cross-call state bleed detected: max_diff={max_diff}"

    # 4. Pipecat & LiveKit adapters share the pooled session and clean up per-call state safely
    base_pc1 = _SileroPipecatBase(SILERO_ONNX)
    base_pc2 = _SileroPipecatBase(SILERO_ONNX)
    pc1 = VocalCuesVADAnalyzer(base_pc1, STREAMING_INT8, sample_rate=16000)
    pc2 = VocalCuesVADAnalyzer(base_pc2, STREAMING_INT8, sample_rate=16000)
    assert pc1.companion.session.sess is pc2.companion.session.sess is herd[0].sess
    pcm_chunk = (np.clip(audio_bank[0][0] * 32767.0, -32768, 32767).astype("<i2")).tobytes()
    pc1.voice_confidence(pcm_chunk)
    asyncio.run(pc1.cleanup())
    assert float(np.linalg.norm(pc1.companion.session._h)) == 0.0
    # Sibling call keeps running cleanly on the same shared ONNX session after pc1.cleanup()
    conf2 = pc2.voice_confidence(pcm_chunk)
    assert 0.0 <= conf2 <= 1.0

    lk_vad = VocalCuesVAD(_SileroLiveKitVAD(SILERO_ONNX), STREAMING_INT8)
    lk_s1 = lk_vad.stream()
    lk_s2 = lk_vad.stream()
    assert lk_s1.companion.session.sess is lk_s2.companion.session.sess is herd[0].sess
    asyncio.run(lk_s1.aclose())
    assert float(np.linalg.norm(lk_s1.companion.session._h)) == 0.0
    asyncio.run(lk_s2.aclose())
