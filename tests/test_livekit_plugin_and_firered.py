"""End-to-end tests for livekit-plugins-vocal-cues and FireRedVAD companion integration."""

from __future__ import annotations

import asyncio
import importlib.util
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import soundfile as sf

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "python") not in sys.path:
    sys.path.insert(0, str(ROOT / "python"))

GAUNTLET_WAV = ROOT / "playground" / "audio" / "01_gauntlet_cc0.wav"
SINGING_OVERRIDE_WAV = (
    ROOT / "film" / "v02_real_host_captures" / "02_singing_then_speech_override.wav"
)
COUGH_BARGEIN_WAV = ROOT / "demo_bundle" / "samples" / "01_dialogue_cough_bargein.wav"
LAUGHTER_SIGH_WAV = ROOT / "demo_bundle" / "samples" / "02_dialogue_laughter_sigh.wav"


def _has_module(name: str) -> bool:
    parts = name.split(".")
    for i in range(1, len(parts) + 1):
        if importlib.util.find_spec(".".join(parts[:i])) is None:
            return False
    return True


def _resolve_vcbin() -> Path:
    from vocal_cues.native_runtime import resolve_default_vcbin

    try:
        return resolve_default_vcbin(None, allow_hub=False)
    except FileNotFoundError:
        pytest.skip(
            "Set VOCAL_CUES_VCBIN to a local .vcbin weights file to run native plugin tests."
        )


def _resolve_firered() -> Path:
    from vocal_cues.integrations.firered import resolve_default_firered_model

    try:
        return resolve_default_firered_model(None)
    except FileNotFoundError:
        pytest.skip(
            "Set FIRERED_VAD_ONNX to a local fire_red_vad.onnx file to run FireRedVAD tests."
        )


def _load_i16(path: Path) -> tuple[np.ndarray, np.ndarray]:
    wav, sr = sf.read(str(path), dtype="float32")
    assert sr == 16000
    if wav.ndim > 1:
        wav = wav.mean(axis=-1)
    pcm16 = np.clip(np.round(wav * 32767.0), -32768, 32767).astype("<i2")
    return wav.astype(np.float32), pcm16


def _to_48k_stereo_i16(wav_16k: np.ndarray) -> np.ndarray:
    up = np.repeat(wav_16k.astype(np.float32), 3)
    i16 = np.clip(np.round(up * 32767.0), -32768, 32767).astype("<i2")
    return np.stack([i16, i16], axis=1).reshape(-1)


@pytest.mark.skipif(
    not _has_module("livekit.plugins.vocal_cues"),
    reason="livekit-plugins-vocal-cues not installed",
)
def test_livekit_plugin_registration_and_types() -> None:
    from livekit.agents import Plugin, inference
    from livekit.agents import vad as lk_vad
    from livekit.plugins import vocal_cues

    vcbin = _resolve_vcbin()
    pkgs = {p.package for p in Plugin.registered_plugins}
    assert "livekit.plugins.vocal_cues" in pkgs

    det = vocal_cues.InterruptionDetector(model_path=vcbin)
    assert isinstance(det, inference.InterruptionDetector)
    assert det.provider == "vocal-cues"
    assert det.backend == "native"
    assert det.model == vcbin.stem

    with pytest.raises(ValueError, match="min_confirm_frames"):
        vocal_cues.InterruptionDetector(model_path=vcbin, min_confirm_frames=0)

    if _has_module("livekit.plugins.silero"):
        from livekit.plugins import silero

        gated = vocal_cues.VAD(base_vad=silero.VAD.load(), streaming_onnx_path=vcbin)
        assert isinstance(gated, lk_vad.VAD)
        assert gated.provider == "vocal-cues"


@pytest.mark.skipif(
    not (
        _has_module("livekit.plugins.vocal_cues")
        and _has_module("livekit.plugins.silero")
    ),
    reason="livekit-plugins-vocal-cues and livekit-plugins-silero required",
)
def test_livekit_audio_recognition_real_runtime_gauntlet_and_override() -> None:
    """Drive real livekit-agents 1.9.7 AudioRecognition + Silero + vocal_cues.InterruptionDetector."""
    from livekit import rtc
    from livekit.agents import AgentSession, inference, llm
    from livekit.agents.voice.audio_recognition import AudioRecognition
    from livekit.agents.voice.endpointing import BaseEndpointing
    from livekit.plugins import silero, vocal_cues

    vcbin = _resolve_vcbin()

    class _Hooks:
        def __init__(self) -> None:
            self.interruption_by_audio_activity_enabled = False
            self.overlaps: list[inference.OverlappingSpeechEvent] = []
            self.errors: list[inference.InterruptionDetectionError] = []
            self.backchannels = 0
            self.starts: list[float] = []
            self.ends: list[float] = []
            self._ar: AudioRecognition | None = None

        def on_overlap_speech(self, ev: inference.OverlappingSpeechEvent) -> None:
            self.overlaps.append(ev)
            if self._ar is not None:
                self._ar._on_overlap_speech_event(ev)

        def on_interruption_error(
            self, error: inference.InterruptionDetectionError
        ) -> None:
            self.errors.append(error)

        def on_backchannel_confirmed(self) -> None:
            self.backchannels += 1

        def on_start_of_speech(self, ev: Any, speech_start_time: float) -> None:
            self.starts.append(speech_start_time)
            if self._ar is not None:
                dur = float(getattr(ev, "speech_duration", 0.0) or 0.0)
                self._ar._on_start_of_speech(
                    started_at=speech_start_time, speech_duration=dur
                )

        def on_vad_inference_done(self, ev: Any) -> None:
            pass

        def on_end_of_speech(self, ev: Any, *, speech_end_time: float) -> None:
            self.ends.append(speech_end_time)
            if self._ar is not None:
                self._ar._on_end_of_speech(ended_at=speech_end_time)

        def on_interim_transcript(self, ev: Any, *, speaking: bool | None) -> None:
            pass

        def on_final_transcript(self, ev: Any, *, speaking: bool | None = None) -> None:
            pass

        def on_transcription_timeout(
            self, *, speech_duration: float, turn_start: float
        ) -> None:
            pass

        def on_end_of_turn(self, info: Any) -> bool:
            return True

        def on_eot_prediction(self, ev: Any) -> None:
            pass

        def on_agent_backchannel_opportunity(self, ev: Any) -> None:
            pass

        def on_preemptive_generation(self, info: Any) -> None:
            pass

        def on_preflight_stale(self, info: Any) -> None:
            pass

        def on_user_turn_exceeded(self, ev: Any) -> None:
            pass

        def retrieve_chat_ctx(self) -> llm.ChatContext:
            return llm.ChatContext.empty()

    async def _run_clip(
        wav_path: Path, *, use_48k_stereo: bool = False
    ) -> tuple[list[Any], list[Any], list[Any]]:
        wav, pcm16 = _load_i16(wav_path)
        suppressed_cues: list[tuple[str, float]] = []
        metrics: list[Any] = []
        det = vocal_cues.InterruptionDetector(
            model_path=vcbin,
            on_cue_suppressed=lambda c, p: suppressed_cues.append((c, p)),
        )
        det.on("metrics_collected", lambda m: metrics.append(m))
        base_vad = silero.VAD.load(min_speech_duration=0.05, min_silence_duration=0.30)
        session = AgentSession(
            vad=base_vad,
            turn_handling={"interruption": {"mode": det, "backchannel_boundary": None}},
        )
        assert session.options.interruption["mode"] is det

        hooks = _Hooks()
        ar = AudioRecognition(
            session=session,
            hooks=hooks,
            endpointing=BaseEndpointing(min_delay=0.2, max_delay=2.0),
            stt=None,
            vad=base_vad,
            interruption_detection=det,
            turn_detection="vad",
        )
        hooks._ar = ar
        ar._start()
        try:
            ar._on_start_of_agent_speech(started_at=time.time())
            if use_48k_stereo:
                pcm48 = _to_48k_stereo_i16(wav)
                step = 480 * 2  # 10 ms stereo @ 48 kHz
                for i in range(0, pcm48.size - step + 1, step):
                    ar._push_audio(
                        rtc.AudioFrame(pcm48[i : i + step].tobytes(), 48000, 2, 480)
                    )
                    if (i // step) % 2 == 1:
                        await asyncio.sleep(0.002)
            else:
                for i in range(0, pcm16.size - 320 + 1, 320):
                    ar._push_audio(
                        rtc.AudioFrame(pcm16[i : i + 320].tobytes(), 16000, 1, 320)
                    )
                    await asyncio.sleep(0.002)
            # Push 500 ms trailing silence so Silero closes the final speech span cleanly
            sil_chunk = bytes(640)
            for _ in range(25):
                ar._push_audio(rtc.AudioFrame(sil_chunk, 16000, 1, 320))
                await asyncio.sleep(0.002)
            await asyncio.sleep(0.08)
            ar._on_end_of_agent_speech(ended_at=time.time())
            await asyncio.sleep(0.04)
        finally:
            await ar._aclose()
        assert hooks.errors == []
        return hooks.overlaps, suppressed_cues, metrics

    # 1. 01_gauntlet_cc0.wav at 16 kHz mono: Cough/Sneeze/Singing/Dog suppressed, Speech confirmed
    ov1, cues1, met1 = asyncio.run(_run_clip(GAUNTLET_WAV))
    assert len(ov1) >= 6, f"Expected >= 6 Silero overlaps on gauntlet, got {len(ov1)}"
    inter1 = [e for e in ov1 if e.is_interruption]
    supp1 = [e for e in ov1 if not e.is_interruption and not e.agent_ended]
    assert len(supp1) >= 4, (
        f"Expected non-speech cues suppressed, got {[(e.is_interruption, e.probability) for e in ov1]}"
    )
    assert len(inter1) >= 1, f"Expected genuine speech at 12.7s confirmed: {ov1}"
    assert len(cues1) == len(supp1)
    assert len(met1) == len(ov1)

    # 2. 01_gauntlet_cc0.wav at 48 kHz stereo 10 ms WebRTC frames: same behavior!
    ov1_48, cues1_48, _ = asyncio.run(_run_clip(GAUNTLET_WAV, use_48k_stereo=True))
    assert sum(1 for e in ov1_48 if not e.is_interruption and not e.agent_ended) >= 4
    assert sum(1 for e in ov1_48 if e.is_interruption) >= 1
    assert len(cues1_48) >= 4

    # 3. 02_singing_then_speech_override.wav: singing suppressed, speech-over-singing confirmed!
    ov2, cues2, _ = asyncio.run(_run_clip(SINGING_OVERRIDE_WAV))
    assert any(not e.is_interruption and not e.agent_ended for e in ov2), (
        f"Pure singing should be suppressed: {ov2}"
    )
    assert any(e.is_interruption for e in ov2), (
        f"Speech over singing should confirm interruption: {ov2}"
    )
    assert any(c == "music_singing" for c, _ in cues2)


@pytest.mark.skipif(
    not _has_module("livekit.plugins.vocal_cues"),
    reason="livekit-plugins-vocal-cues not installed",
)
def test_livekit_interruption_recovery_laughter_error_and_concurrency() -> None:
    """Verify cough->speech mid-overlap recovery, suppress_laughter option, error path, and 100 concurrent streams."""
    from livekit import rtc
    from livekit.agents import inference
    from livekit.plugins import vocal_cues

    vcbin = _resolve_vcbin()
    wav_cb, _ = _load_i16(COUGH_BARGEIN_WAV)
    # Splice cough [3.40s..4.40s] directly into speech [5.10s..7.00s] inside ONE continuous overlap!
    cough_seg = wav_cb[int(3.40 * 16000) : int(4.40 * 16000)]
    speech_seg = wav_cb[int(5.10 * 16000) : int(7.00 * 16000)]
    splice = np.concatenate([np.zeros(8000, dtype=np.float32), cough_seg, speech_seg])
    splice_i16 = np.clip(np.round(splice * 32767.0), -32768, 32767).astype("<i2")

    async def _test_recovery() -> list[inference.OverlappingSpeechEvent]:
        det = vocal_cues.InterruptionDetector(model_path=vcbin)
        st = det.stream()
        st.push_frame(inference.AgentSpeechStartedEvent())
        overlap_started = False
        for i in range(0, splice_i16.size - 320 + 1, 320):
            t_s = (i + 320) / 16000.0
            st.push_frame(
                rtc.AudioFrame(splice_i16[i : i + 320].tobytes(), 16000, 1, 320)
            )
            if not overlap_started and t_s >= 0.56:
                overlap_started = True
                st.push_frame(
                    inference.OverlapSpeechStartedEvent(
                        speech_duration=0.06, started_at=t_s
                    )
                )
        st.push_frame(
            inference.OverlapSpeechEndedEvent(
                ended_at=splice_i16.size / 16000.0, agent_ended=False
            )
        )
        st.push_frame(inference.AgentSpeechEndedEvent())
        st.end_input()
        evs = [ev async for ev in st]
        await st.aclose()
        return evs

    rec_evs = asyncio.run(_test_recovery())
    assert len(rec_evs) == 1 and rec_evs[0].is_interruption is True
    # Must NOT confirm during cough (first ~1.2 s after overlap start -> >= 40 chunks)
    assert rec_evs[0].num_requests >= 40, (
        f"Confirmed prematurely during cough: reqs={rec_evs[0].num_requests}"
    )

    # Failure path: push_frame after end_input raises RuntimeError; stream error emits InterruptionDetectionError
    async def _test_error_paths() -> None:
        det = vocal_cues.InterruptionDetector(model_path=vcbin)
        errors: list[inference.InterruptionDetectionError] = []
        det.on("error", lambda e: errors.append(e))
        st = det.stream()
        st.end_input()
        with pytest.raises(RuntimeError, match="input ended"):
            st.push_frame(inference.AgentSpeechStartedEvent())
        await st.aclose()

        st2 = det.stream()
        st2._chunker.push = lambda _f: (_ for _ in ()).throw(
            ValueError("synthetic audio failure")
        )  # type: ignore[method-assign]
        st2.push_frame(inference.AgentSpeechStartedEvent())
        st2.push_frame(rtc.AudioFrame(bytes(640), 16000, 1, 320))
        await asyncio.sleep(0.03)
        st2.end_input()
        _ = [ev async for ev in st2]
        await st2.aclose()
        assert len(errors) == 1 and errors[0].recoverable is False

    asyncio.run(_test_error_paths())

    # 100 concurrent streams share one mmap weights handle cleanly
    async def _test_100_streams() -> None:
        det = vocal_cues.InterruptionDetector(model_path=vcbin)
        streams = [det.stream() for _ in range(100)]
        w0 = streams[0]._companion.weights
        assert all(s._companion.weights is w0 for s in streams)
        for s in streams:
            s.push_frame(inference.AgentSpeechStartedEvent())
            s.push_frame(rtc.AudioFrame(bytes(640), 16000, 1, 320))
            s.end_input()
        for s in streams:
            _ = [ev async for ev in s]
            await s.aclose()

    asyncio.run(_test_100_streams())

    # Back-to-back speech overlap -> cough overlap must NOT inherit stale _clean_streak!
    async def _test_back_to_back_speech_then_cough() -> list[tuple[bool, int]]:
        det = vocal_cues.InterruptionDetector(model_path=vcbin, min_confirm_frames=2)
        st = det.stream()
        st.push_frame(inference.AgentSpeechStartedEvent())
        sp_i16 = np.clip(np.round(speech_seg * 32768.0), -32768, 32767).astype("<i2")
        cg_i16 = np.clip(np.round(cough_seg * 32768.0), -32768, 32767).astype("<i2")
        # Overlap 1: pure speech -> must confirm True
        st.push_frame(
            inference.OverlapSpeechStartedEvent(speech_duration=0.06, started_at=1.0)
        )
        for i in range(0, sp_i16.size - 320 + 1, 320):
            st.push_frame(rtc.AudioFrame(sp_i16[i : i + 320].tobytes(), 16000, 1, 320))
        # Realistic inter-turn silence before VAD closes Overlap 1 (flushes 40 ms conv lookahead)
        for _ in range(15):
            st.push_frame(rtc.AudioFrame(bytes(640), 16000, 1, 320))
        st.push_frame(
            inference.OverlapSpeechEndedEvent(ended_at=2.0, agent_ended=False)
        )
        # Overlap 2: 60 ms cough onset precedes OverlapSpeechStartedEvent (as in live Silero/FireRed VAD)
        for i in range(0, 960, 320):
            st.push_frame(rtc.AudioFrame(cg_i16[i : i + 320].tobytes(), 16000, 1, 320))
        st.push_frame(
            inference.OverlapSpeechStartedEvent(speech_duration=0.06, started_at=2.06)
        )
        for i in range(960, cg_i16.size - 320 + 1, 320):
            st.push_frame(rtc.AudioFrame(cg_i16[i : i + 320].tobytes(), 16000, 1, 320))
        st.push_frame(
            inference.OverlapSpeechEndedEvent(ended_at=3.25, agent_ended=False)
        )
        st.push_frame(inference.AgentSpeechEndedEvent())
        st.end_input()
        evs = [ev async for ev in st]
        await st.aclose()
        return [(e.is_interruption, e.num_requests) for e in evs]

    b2b = asyncio.run(_test_back_to_back_speech_then_cough())
    assert len(b2b) == 2
    assert b2b[0][0] is True and b2b[1][0] is False, (
        f"Stale _clean_streak leaked into cough: {b2b}"
    )

    # Immediate zero-audio OverlapSpeechStartedEvent right after speech must NOT emit stale True!
    async def _test_no_instant_stale_verdict() -> list[tuple[bool, int]]:
        det = vocal_cues.InterruptionDetector(model_path=vcbin, min_confirm_frames=2)
        st = det.stream()
        st.push_frame(inference.AgentSpeechStartedEvent())
        sp_i16 = np.clip(np.round(speech_seg * 32768.0), -32768, 32767).astype("<i2")
        st.push_frame(
            inference.OverlapSpeechStartedEvent(speech_duration=0.06, started_at=1.0)
        )
        for i in range(0, sp_i16.size - 320 + 1, 320):
            st.push_frame(rtc.AudioFrame(sp_i16[i : i + 320].tobytes(), 16000, 1, 320))
        st.push_frame(
            inference.OverlapSpeechEndedEvent(ended_at=2.0, agent_ended=False)
        )
        st.push_frame(
            inference.OverlapSpeechStartedEvent(speech_duration=0.06, started_at=2.01)
        )
        st.push_frame(
            inference.OverlapSpeechEndedEvent(ended_at=2.02, agent_ended=False)
        )
        st.push_frame(inference.AgentSpeechEndedEvent())
        st.end_input()
        evs = [ev async for ev in st]
        await st.aclose()
        return [(e.is_interruption, e.num_requests) for e in evs]

    stale = asyncio.run(_test_no_instant_stale_verdict())
    assert len(stale) == 2 and stale[0][0] is True and stale[1][0] is False

    # Digital silence under speech_confirm_threshold=None must NOT falsely interrupt (RMS guard)
    async def _test_silence_rms_guard() -> list[bool]:
        det = vocal_cues.InterruptionDetector(
            model_path=vcbin, speech_confirm_threshold=None, min_confirm_frames=2
        )
        st = det.stream()
        st.push_frame(inference.AgentSpeechStartedEvent())
        st.push_frame(
            inference.OverlapSpeechStartedEvent(speech_duration=0.06, started_at=0.1)
        )
        for _ in range(10):
            st.push_frame(rtc.AudioFrame(bytes(640), 16000, 1, 320))
        st.push_frame(
            inference.OverlapSpeechEndedEvent(ended_at=0.3, agent_ended=False)
        )
        st.push_frame(inference.AgentSpeechEndedEvent())
        st.end_input()
        evs = [ev async for ev in st]
        await st.aclose()
        return [e.is_interruption for e in evs]

    assert asyncio.run(_test_silence_rms_guard()) == [False]

    # Verify suppress_laughter=True suppresses real laughter segment during agent speech
    wav_ls, _ = _load_i16(LAUGHTER_SIGH_WAV)
    # 02_dialogue_laughter_sigh.wav laughter segment around 2.8s..4.4s
    laugh_i16 = np.clip(
        np.round(wav_ls[int(2.8 * 16000) : int(4.4 * 16000)] * 32768.0), -32768, 32767
    ).astype("<i2")

    async def _run_laugh(suppress_laughter: bool) -> list[bool]:
        det = vocal_cues.InterruptionDetector(
            model_path=vcbin, suppress_laughter=suppress_laughter
        )
        st = det.stream()
        st.push_frame(inference.AgentSpeechStartedEvent())
        st.push_frame(
            inference.OverlapSpeechStartedEvent(speech_duration=0.06, started_at=0.1)
        )
        for i in range(0, laugh_i16.size - 320 + 1, 320):
            st.push_frame(
                rtc.AudioFrame(laugh_i16[i : i + 320].tobytes(), 16000, 1, 320)
            )
        st.push_frame(
            inference.OverlapSpeechEndedEvent(ended_at=1.7, agent_ended=False)
        )
        st.push_frame(inference.AgentSpeechEndedEvent())
        st.end_input()
        evs = [ev async for ev in st]
        await st.aclose()
        return [e.is_interruption for e in evs]

    assert asyncio.run(_run_laugh(True)) == [False]
    det_default = vocal_cues.InterruptionDetector(
        model_path=vcbin, suppress_laughter=False
    )
    det_sup_l = vocal_cues.InterruptionDetector(
        model_path=vcbin, suppress_laughter=True
    )
    assert "laughter" not in det_default._opts.gate_kwargs["suppress_classes"]
    assert "laughter" in det_sup_l._opts.gate_kwargs["suppress_classes"]


@pytest.mark.skipif(
    not (_has_module("onnxruntime") and _has_module("kaldi_native_fbank")),
    reason="onnxruntime and kaldi-native-fbank required for FireRedVAD tests",
)
def test_firered_session_parity_causality_and_livekit_bridge() -> None:
    """Verify O(1)-RAM FireRedVadSession streaming parity, causal invariance, and LiveKit FireRedVAD gating."""
    from vocal_cues.integrations.firered import (
        FireRedVadSession,
        VocalCuesFireRedVAD,
        parse_kaldi_cmvn,
    )

    fr_path = _resolve_firered()
    vcbin = _resolve_vcbin()
    wav, pcm16 = _load_i16(GAUNTLET_WAV)

    # 1. Incremental 10 ms streaming vs full-clip detect_probs bit-exact parity (verifies pop+copy O(1) RAM)
    s_full = FireRedVadSession(fr_path, threads=1, share_session=True)
    p_full = s_full.detect_probs(wav)

    s_inc = FireRedVadSession(fr_path, threads=1, share_session=True)
    assert s_inc.sess is s_full.sess
    p_inc_list: list[float] = []
    for i in range(0, wav.size, 160):
        p_inc_list.extend(s_inc.push_pcm(wav[i : i + 160]))
    p_inc = np.array(p_inc_list, dtype=np.float32)
    assert p_inc.shape == p_full.shape
    assert float(np.max(np.abs(p_inc - p_full))) == 0.0

    # 2. If sibling upstream ONNX + cmvn.ark exist alongside fire_red_vad.onnx, assert bit-exact parity
    alt_onnx = fr_path.parent / "fireredvad_stream_vad_with_cache.onnx"
    alt_cmvn = fr_path.parent / "cmvn.ark"
    if alt_onnx.is_file() and alt_cmvn.is_file():
        neg_m, inv_s = parse_kaldi_cmvn(alt_cmvn)
        assert neg_m.shape == (80,) and inv_s.shape == (80,)
        s_alt = FireRedVadSession(
            alt_onnx, cmvn_path=alt_cmvn, threads=1, share_session=False
        )
        p_alt = s_alt.detect_probs(wav)
        assert float(np.max(np.abs(p_alt - p_full))) == 0.0

    # 3. Strictly causal chunk-size invariance across 100 / 160 / 208 / 320 / 1600 sample pushes
    frames_by_step: dict[int, list[Any]] = {}
    for step in (100, 160, 208, 320, 1600):
        comp = VocalCuesFireRedVAD(fr_path, vocal_cues_model_path=vcbin)
        got = []
        for i in range(0, wav.size, step):
            got.extend(comp.push_pcm(wav[i : i + step]))
        frames_by_step[step] = got

    frames_10 = frames_by_step[160]
    for step in (100, 208, 320, 1600):
        cand = frames_by_step[step]
        assert len(cand) == len(frames_10), f"Frame count mismatch for step={step}"
        assert [f.allow_barge_in for f in cand] == [
            f.allow_barge_in for f in frames_10
        ], f"allow_barge_in diverged for step={step}"
        assert [f.raw_active for f in cand] == [f.raw_active for f in frames_10], (
            f"raw_active diverged for step={step}"
        )
        assert [f.speech_prob for f in cand] == [f.speech_prob for f in frames_10], (
            f"speech_prob diverged for step={step}"
        )

    # On 01_gauntlet_cc0.wav: FireRedVAD raw fires heavily on Cough/Sneeze/Singing/Dog (<12.5s),
    # while VocalCuesFireRedVAD suppresses all false noise triggers and keeps real speech (>=12.7s).
    raw_noise_hits = sum(1 for f in frames_10 if f.time_s < 12.4 and f.raw_active)
    gated_noise_hits = sum(1 for f in frames_10 if f.time_s < 12.4 and f.allow_barge_in)
    gated_speech_hits = sum(
        1 for f in frames_10 if f.time_s >= 12.7 and f.allow_barge_in
    )
    assert raw_noise_hits >= 500
    assert gated_noise_hits == 0, (
        f"Expected 0 non-speech allowed frames, got {gated_noise_hits}"
    )
    assert gated_speech_hits >= 200

    # 4. Failure paths: nonexistent model & invalid Kaldi binary CMVN matrix type
    with pytest.raises(FileNotFoundError):
        FireRedVadSession("/nonexistent/fire_red_vad.onnx")

    import tempfile

    with tempfile.NamedTemporaryFile(suffix=".ark") as tf:
        tf.write(b"\x00BXX \x04\x02\x00\x00\x00\x04\x02\x00\x00\x00" + b"\x00" * 32)
        tf.flush()
        with pytest.raises(ValueError, match="Unsupported Kaldi binary matrix type"):
            parse_kaldi_cmvn(tf.name)

    # 5. LiveKit FireRedVAD + vocal_cues.VAD composition, eager cmvn validation, exact 0.10s hops, flush, prefix=0
    if _has_module("livekit.plugins.vocal_cues"):
        from livekit import rtc
        from livekit.agents import vad as lk_vad
        from livekit.plugins import vocal_cues

        with pytest.raises(FileNotFoundError, match="CMVN"):
            vocal_cues.FireRedVAD.load(fr_path, cmvn_path="/nonexistent/cmvn.ark")

        async def _run_lk_fr() -> tuple[list[float], list[float], list[Any], list[Any]]:
            fr_lk = vocal_cues.FireRedVAD.load(
                fr_path, min_speech_duration=0.06, min_silence_duration=0.30
            )
            gated_lk = vocal_cues.VAD(base_vad=fr_lk, streaming_onnx_path=vcbin)
            out_starts: list[list[float]] = []
            for v_obj in (fr_lk, gated_lk):
                st = v_obj.stream()
                for i in range(0, pcm16.size - 320 + 1, 320):
                    st.push_frame(
                        rtc.AudioFrame(pcm16[i : i + 320].tobytes(), 16000, 1, 320)
                    )
                st.end_input()
                evs = [ev async for ev in st]
                await st.aclose()
                out_starts.append(
                    [
                        e.samples_index / 16000.0
                        for e in evs
                        if e.type == lk_vad.VADEventType.START_OF_SPEECH
                    ]
                )

            # Verify exact 0.10s min_speech_duration (no IEEE-754 0.11s drift), prefix=0 full trigger span, and flush()
            fr_100 = vocal_cues.FireRedVAD.load(
                fr_path,
                min_speech_duration=0.10,
                min_silence_duration=0.30,
                prefix_padding_duration=0.0,
            )
            st_100 = fr_100.stream()
            sp_slice = pcm16[int(12.5 * 16000) : int(14.5 * 16000)]
            for i in range(0, sp_slice.size - 320 + 1, 320):
                st_100.push_frame(
                    rtc.AudioFrame(sp_slice[i : i + 320].tobytes(), 16000, 1, 320)
                )
            st_100.flush()
            st_100.end_input()
            evs_100 = [ev async for ev in st_100]
            await st_100.aclose()
            starts_100 = [
                e for e in evs_100 if e.type == lk_vad.VADEventType.START_OF_SPEECH
            ]
            ends_100 = [
                e for e in evs_100 if e.type == lk_vad.VADEventType.END_OF_SPEECH
            ]
            return out_starts[0], out_starts[1], starts_100, ends_100

        raw_s, gated_s, starts_100, ends_100 = asyncio.run(_run_lk_fr())
        assert len(raw_s) >= 6, (
            f"Expected raw FireRedVAD to false-trigger on gauntlet cues: {raw_s}"
        )
        assert len(gated_s) == 1 and 12.7 <= gated_s[0] <= 13.8, (
            f"Expected only speech segment after gating: {gated_s}"
        )
        assert len(starts_100) >= 1 and len(ends_100) == len(starts_100)
        assert abs(starts_100[0].speech_duration - 0.10) < 1e-9, (
            f"IEEE-754 drift on min_speech_duration=0.10: got {starts_100[0].speech_duration}"
        )
        assert (
            starts_100[0].frames and starts_100[0].frames[0].samples_per_channel >= 1600
        )
