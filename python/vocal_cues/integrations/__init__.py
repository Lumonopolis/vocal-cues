"""Drop-in Silero-VAD companion integrations for LiveKit Agents, Pipecat, and custom voice bots."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from vocal_cues.integrations._audio import pcm_to_float32_16k, pcm_to_native_16k
from vocal_cues.integrations._backend import (
    BackendMode,
    create_companion_gate,
    resolve_companion_backend,
)
from vocal_cues.taxonomy import (
    CLASSES,
    DEFAULT_GATE_SUPPRESS_CLASSES,
    DEFAULT_SPEECH_CONFIRM_THRESHOLD,
    DEFAULT_SPEECH_OVERRIDE_CLASSES,
    DEFAULT_SPEECH_OVERRIDE_THRESHOLD,
    DEFAULT_VAD_THRESHOLD,
)


@dataclass(frozen=True)
class BargeInDecision:
    allow_barge_in: bool
    vad_prob: float
    dominant_cue: str | None
    dominant_cue_prob: float
    cue_probs: dict[str, float]
    speech_prob: float | None = None


class VoiceAgentBargeInFilter:
    """Framework-agnostic real-time barge-in filter for Pipecat, LiveKit, and WebRTC bots."""

    def __init__(
        self,
        streaming_onnx_path: str | Path | None = None,
        vad_threshold: float = DEFAULT_VAD_THRESHOLD,
        cue_suppress_threshold: float | None = None,
        suppress_classes: tuple[str, ...] = DEFAULT_GATE_SUPPRESS_CLASSES,
        history_frames: int = 6,
        class_thresholds: dict[str, float] | None = None,
        class_hangover_frames: dict[str, int] | None = None,
        speech_confirm_threshold: float | None = DEFAULT_SPEECH_CONFIRM_THRESHOLD,
        speech_override_threshold: float | None = DEFAULT_SPEECH_OVERRIDE_THRESHOLD,
        speech_override_classes: tuple[str, ...] = DEFAULT_SPEECH_OVERRIDE_CLASSES,
        share_session: bool = True,
        *,
        backend: BackendMode = "auto",
    ) -> None:
        kind, resolved_path = resolve_companion_backend(streaming_onnx_path, backend=backend)
        self.backend: str = kind
        self._is_native: bool = kind == "native"
        self.companion = create_companion_gate(
            kind,
            resolved_path,
            vad_threshold=vad_threshold,
            cue_suppress_threshold=cue_suppress_threshold,
            suppress_classes=suppress_classes,
            history_frames=history_frames,
            class_thresholds=class_thresholds,
            class_hangover_frames=class_hangover_frames,
            speech_confirm_threshold=speech_confirm_threshold,
            speech_override_threshold=speech_override_threshold,
            speech_override_classes=speech_override_classes,
            share_session=share_session,
        )

    def reset(self) -> None:
        self.companion.reset()

    def evaluate(
        self,
        pcm_16k: bytes | bytearray | memoryview | Any,
        silero_vad_prob: float,
        *,
        sample_rate: int = 16000,
        num_channels: int = 1,
    ) -> BargeInDecision:
        if self._is_native:
            x, _ = pcm_to_native_16k(pcm_16k, sample_rate=sample_rate, num_channels=num_channels)
        else:
            x = pcm_to_float32_16k(pcm_16k, sample_rate=sample_rate, num_channels=num_channels)
        allow, cue_max = self.companion.step(x, silero_vad_prob)
        sp = self.companion.gate.effective_speech_prob()
        dom, dom_prob = self.companion.gate.suppressing_cue(cue_max, speech_prob=sp)
        n_c = min(len(CLASSES), self.companion.session.n_cue_classes, len(cue_max))
        if dom is None and n_c > 0:
            dom_prob = float(max(float(cue_max[i]) for i in range(n_c)))
        return BargeInDecision(
            allow_barge_in=allow,
            vad_prob=float(silero_vad_prob),
            dominant_cue=dom,
            dominant_cue_prob=dom_prob,
            cue_probs={CLASSES[i]: float(cue_max[i]) for i in range(n_c)},
            speech_prob=sp,
        )


def __getattr__(name: str):
    if name in {"FireRedGateFrame", "FireRedVadSession", "VocalCuesFireRedVAD"}:
        from vocal_cues.integrations import firered as _fr

        return getattr(_fr, name)
    if name in {"VocalCuesVAD", "VocalCuesVADStream"}:
        from vocal_cues.integrations import livekit as _lk

        return getattr(_lk, name)
    if name in {"VocalCuesBargeInProcessor", "VocalCuesVADAnalyzer"}:
        from vocal_cues.integrations import pipecat as _pc

        return getattr(_pc, name)
    if name in {"SherpaSpeechSegment", "VocalCuesSherpaVAD"}:
        from vocal_cues.integrations import sherpa_onnx as _so

        return getattr(_so, name)
    if name in {"VocalCuesWhisperFilter", "WhisperFilterResult", "filter_speech_timestamps"}:
        from vocal_cues.integrations import faster_whisper as _fw

        return getattr(_fw, name)
    if name in {"SegmentDecision", "VocalCuesSegmentFilter"}:
        from vocal_cues.integrations import _asr_filter as _af

        return getattr(_af, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "BargeInDecision",
    "FireRedGateFrame",
    "FireRedVadSession",
    "SegmentDecision",
    "SherpaSpeechSegment",
    "VocalCuesBargeInProcessor",
    "VocalCuesFireRedVAD",
    "VocalCuesSegmentFilter",
    "VocalCuesSherpaVAD",
    "VocalCuesVAD",
    "VocalCuesVADAnalyzer",
    "VocalCuesVADStream",
    "VocalCuesWhisperFilter",
    "VoiceAgentBargeInFilter",
    "WhisperFilterResult",
    "filter_speech_timestamps",
    "pcm_to_float32_16k",
    "pcm_to_native_16k",
]
