"""Drop-in Pipecat VADAnalyzer and FrameProcessor adapters suppressing false barge-in on vocal cues."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

from vocal_cues.integrations._audio import pcm_rms, pcm_to_float32_16k, pcm_to_native_16k
from vocal_cues.integrations._backend import BackendMode, create_companion_gate, resolve_companion_backend
from vocal_cues.integrations._shims_pipecat import (
    FrameDirection, HAS_PC_VAD, PC_PROC_BASE, PC_VAD_BASE, VADParams, VADState,
)
from vocal_cues.taxonomy import (
    DEFAULT_CLASS_HANGOVER_FRAMES,
    DEFAULT_GATE_SUPPRESS_CLASSES,
    DEFAULT_GATE_THRESHOLD,
    DEFAULT_SPEECH_CONFIRM_THRESHOLD,
    DEFAULT_SPEECH_OVERRIDE_CLASSES,
    DEFAULT_SPEECH_OVERRIDE_THRESHOLD,
    DEFAULT_VAD_THRESHOLD,
)

__all__ = ["FrameDirection", "VADParams", "VADState", "VocalCuesBargeInProcessor", "VocalCuesVADAnalyzer"]


class VocalCuesVADAnalyzer(PC_VAD_BASE):  # type: ignore[misc]
    """Drop-in Pipecat VADAnalyzer decorator wrapping SileroVADAnalyzer with vocal-cues gating."""

    def __init__(
        self, base_vad: Any, streaming_onnx_path: str | Path | None = None, *,
        backend: BackendMode = "auto",
        sample_rate: int | None = None, params: Any = None,
        vad_threshold: float = DEFAULT_VAD_THRESHOLD, cue_suppress_threshold: float | None = None,
        suppress_classes: tuple[str, ...] = DEFAULT_GATE_SUPPRESS_CLASSES, history_frames: int = 6,
        class_thresholds: dict[str, float] | None = None,
        class_hangover_frames: dict[str, int] | None = DEFAULT_CLASS_HANGOVER_FRAMES,
        speech_confirm_threshold: float | None = DEFAULT_SPEECH_CONFIRM_THRESHOLD,
        speech_override_threshold: float | None = DEFAULT_SPEECH_OVERRIDE_THRESHOLD,
        speech_override_classes: tuple[str, ...] = DEFAULT_SPEECH_OVERRIDE_CLASSES,
        on_cue_suppressed: Callable[[str, float, float], None] | None = None,
        share_session: bool = True,
    ) -> None:
        base_sr = getattr(base_vad, "sample_rate", 0) or getattr(base_vad, "_init_sample_rate", None)
        init_sr = sample_rate if sample_rate is not None else (base_sr if base_sr else None)
        eff_params = params if params is not None else getattr(base_vad, "params", VADParams())
        super().__init__(sample_rate=init_sr, params=eff_params)
        self.base_vad = base_vad
        kind, resolved_path = resolve_companion_backend(streaming_onnx_path, backend=backend)
        self.backend: str = kind
        self._is_native: bool = kind == "native"
        self.companion = create_companion_gate(
            kind,
            resolved_path,
            vad_threshold=vad_threshold, cue_suppress_threshold=cue_suppress_threshold,
            suppress_classes=suppress_classes, history_frames=history_frames,
            class_thresholds=class_thresholds, class_hangover_frames=class_hangover_frames,
            speech_confirm_threshold=speech_confirm_threshold,
            speech_override_threshold=speech_override_threshold,
            speech_override_classes=speech_override_classes,
            share_session=share_session,
        )
        self._on_suppressed = on_cue_suppressed
        self._lookahead_s = int(getattr(self.companion.session, "lookahead_frames", 2)) * 0.02
        self._vad_delay = bytearray()
        self.suppressed_frames, self.last_suppressed_cue = 0, None
        if init_sr:
            self.set_sample_rate(int(init_sr))
        elif not HAS_PC_VAD:
            self.set_sample_rate(16000)

    def num_frames_required(self) -> int:
        return int(self.base_vad.num_frames_required()) if hasattr(self.base_vad, "num_frames_required") else 512

    def set_sample_rate(self, sample_rate: int) -> None:
        eff_sr = int(self._init_sample_rate or sample_rate)
        if hasattr(self.base_vad, "set_sample_rate"):
            self.base_vad.set_sample_rate(eff_sr)
        super().set_sample_rate(eff_sr)
        self._vad_delay = bytearray(int(round(self.sample_rate * self._lookahead_s)) * 2)

    async def analyze_audio(self, buffer: bytes) -> Any:
        if HAS_PC_VAD and not hasattr(self, "_vad_frames_num_bytes"):
            self.set_sample_rate(int(self._init_sample_rate or 16000))
        return await super().analyze_audio(buffer)

    def set_params(self, params: Any) -> None:
        if hasattr(self.base_vad, "set_params"):
            self.base_vad.set_params(params)
        super().set_params(params)

    async def cleanup(self) -> None:
        self.companion.reset()
        self._vad_delay.clear()
        if hasattr(self.base_vad, "cleanup"):
            res = self.base_vad.cleanup()
            if hasattr(res, "__await__"):
                await res
        if hasattr(super(), "cleanup"):
            res = super().cleanup()
            if hasattr(res, "__await__"):
                await res

    def voice_confidence(self, buffer: bytes) -> float:
        if not self._vad_delay and self._lookahead_s > 0:
            self._vad_delay = bytearray(int(round(self.sample_rate * self._lookahead_s)) * 2)
        self._vad_delay.extend(buffer)
        delayed = bytes(self._vad_delay[: len(buffer)])
        del self._vad_delay[: len(buffer)]
        raw_prob = self.base_vad.voice_confidence(delayed)
        vad_prob = float(raw_prob.item() if hasattr(raw_prob, "item") else raw_prob)
        if self._is_native:
            pcm_16k, _ = pcm_to_native_16k(buffer, sample_rate=self.sample_rate, num_channels=1)
        else:
            pcm_16k = pcm_to_float32_16k(buffer, sample_rate=self.sample_rate, num_channels=1)
        allow, cue_max = self.companion.step(pcm_16k, vad_prob)
        cue, cue_prob = self.companion.gate.suppressing_cue(
            cue_max, speech_prob=self.companion.gate.effective_speech_prob()
        )
        if vad_prob >= self.companion.gate.vad_threshold and not allow:
            self.suppressed_frames += 1
            self.last_suppressed_cue = cue
            if self._on_suppressed is not None and cue is not None:
                self._on_suppressed(cue, cue_prob, vad_prob)
            return 0.0
        self.last_suppressed_cue = None
        return vad_prob


class VocalCuesBargeInProcessor(PC_PROC_BASE):  # type: ignore[misc]
    """Drop-in Pipecat FrameProcessor dropping UserStartedSpeakingFrame during non-speech vocal cues."""

    _START = frozenset({"UserStartedSpeakingFrame", "VADUserStartedSpeakingFrame"})
    _STOP = frozenset({"UserStoppedSpeakingFrame", "VADUserStoppedSpeakingFrame"})
    _AUDIO = frozenset({"InputAudioRawFrame", "AudioRawFrame"})

    def __init__(
        self, streaming_onnx_path: str | Path | None = None, *,
        backend: BackendMode = "auto",
        cue_suppress_threshold: float | None = None,
        suppress_classes: tuple[str, ...] = DEFAULT_GATE_SUPPRESS_CLASSES, history_frames: int = 6,
        class_thresholds: dict[str, float] | None = None,
        class_hangover_frames: dict[str, int] | None = DEFAULT_CLASS_HANGOVER_FRAMES,
        speech_confirm_threshold: float | None = DEFAULT_SPEECH_CONFIRM_THRESHOLD,
        speech_override_threshold: float | None = DEFAULT_SPEECH_OVERRIDE_THRESHOLD,
        speech_override_classes: tuple[str, ...] = DEFAULT_SPEECH_OVERRIDE_CLASSES,
        recovery_chunks: int = 4, on_cue_suppressed: Callable[[str, float, Any], None] | None = None,
        share_session: bool = True, **kwargs: Any,
    ) -> None:
        on_push = kwargs.pop("on_push", None)
        super().__init__(**({"on_push": on_push} if not HAS_PC_VAD and on_push is not None else {}), **kwargs)
        self._on_push_hook = on_push
        kind, resolved_path = resolve_companion_backend(streaming_onnx_path, backend=backend)
        self.backend: str = kind
        self._is_native: bool = kind == "native"
        self.companion = create_companion_gate(
            kind,
            resolved_path,
            cue_suppress_threshold=cue_suppress_threshold,
            suppress_classes=suppress_classes, history_frames=history_frames,
            class_thresholds=class_thresholds, class_hangover_frames=class_hangover_frames,
            speech_confirm_threshold=speech_confirm_threshold,
            speech_override_threshold=speech_override_threshold,
            speech_override_classes=speech_override_classes,
            share_session=share_session,
        )
        self._recovery_chunks = max(1, int(recovery_chunks))
        self._on_suppressed = on_cue_suppressed
        self._suppressing, self._clean_chunks, self.suppressed_turns = False, 0, 0
        self._held_start: tuple[Any, Any] | None = None

    async def push_frame(self, frame: Any, direction: Any = FrameDirection.DOWNSTREAM) -> None:
        if self._on_push_hook is not None and HAS_PC_VAD:
            res = self._on_push_hook(frame, direction)
            if hasattr(res, "__await__"):
                await res
            return
        await super().push_frame(frame, direction)

    async def process_frame(self, frame: Any, direction: Any = FrameDirection.DOWNSTREAM) -> None:
        await super().process_frame(frame, direction)
        name = type(frame).__name__
        if name in self._AUDIO or (hasattr(frame, "audio") and hasattr(frame, "sample_rate")):
            sr = int(getattr(frame, "sample_rate", 16000))
            ch = int(getattr(frame, "num_channels", 1))
            if self._is_native:
                pcm, n_samples = pcm_to_native_16k(frame.audio, sample_rate=sr, num_channels=ch)
            else:
                pcm = pcm_to_float32_16k(frame.audio, sample_rate=sr, num_channels=ch)
                n_samples = int(pcm.size)
            eff = self.companion.push_audio(pcm) if n_samples > 0 else self.companion.gate.effective_probs()
            sp = self.companion.gate.effective_speech_prob()
            if self._suppressing and self._held_start is not None:
                rms = pcm_rms(pcm) if n_samples > 0 else 0.0
                if rms >= 0.008 and self.companion.gate.suppressing_cue(eff, speech_prob=sp)[0] is None:
                    self._clean_chunks += 1
                    if self._clean_chunks >= self._recovery_chunks:
                        held_frame, held_dir = self._held_start
                        self._suppressing, self._clean_chunks, self._held_start = False, 0, None
                        await self.push_frame(held_frame, held_dir)
                else:
                    self._clean_chunks = 0
            await self.push_frame(frame, direction)
            return
        if name in self._START:
            cue, prob = self.companion.gate.suppressing_cue(
                self.companion.gate.effective_probs(),
                speech_prob=self.companion.gate.effective_speech_prob(),
            )
            if cue is not None:
                self._suppressing, self._clean_chunks, self._held_start = True, 0, (frame, direction)
                self.suppressed_turns += 1
                if self._on_suppressed is not None:
                    self._on_suppressed(cue, prob, frame)
                return
            self._suppressing, self._held_start = False, None
            await self.push_frame(frame, direction)
            return
        if name in self._STOP and self._suppressing:
            self._suppressing, self._clean_chunks, self._held_start = False, 0, None
            return
        await self.push_frame(frame, direction)
