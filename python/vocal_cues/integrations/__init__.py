"""Drop-in Silero-VAD companion integrations for LiveKit Agents, Pipecat, and custom voice bots."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from vocal_cues.integrations._audio import pcm_to_float32_16k
from vocal_cues.runtime import SileroCompanionGate, resolve_default_model
from vocal_cues.taxonomy import (
    CLASSES,
    DEFAULT_GATE_SUPPRESS_CLASSES,
    DEFAULT_GATE_THRESHOLD,
    DEFAULT_VAD_THRESHOLD,
)


@dataclass(frozen=True)
class BargeInDecision:
    allow_barge_in: bool
    vad_prob: float
    dominant_cue: str | None
    dominant_cue_prob: float
    cue_probs: dict[str, float]


class VoiceAgentBargeInFilter:
    """Framework-agnostic real-time barge-in filter for Pipecat, LiveKit, and WebRTC bots.

    Feed PCM chunks (int16/float32/bytes, any rate/channels) alongside Silero-VAD's speech
    probability. When Silero-VAD fires during a cough, sigh, sneeze, throat clear, sniff, or
    breath intake, ``evaluate`` returns ``allow_barge_in=False``.
    """

    def __init__(
        self,
        streaming_onnx_path: str | Path | None = None,
        vad_threshold: float = DEFAULT_VAD_THRESHOLD,
        cue_suppress_threshold: float = DEFAULT_GATE_THRESHOLD,
        suppress_classes: tuple[str, ...] = DEFAULT_GATE_SUPPRESS_CLASSES,
        history_frames: int = 6,
        class_thresholds: dict[str, float] | None = None,
        class_hangover_frames: dict[str, int] | None = None,
    ) -> None:
        self.companion = SileroCompanionGate(
            streaming_onnx_path=resolve_default_model(streaming_onnx_path),
            vad_threshold=vad_threshold,
            cue_suppress_threshold=cue_suppress_threshold,
            suppress_classes=suppress_classes,
            history_frames=history_frames,
            class_thresholds=class_thresholds,
            class_hangover_frames=class_hangover_frames,
        )

    def reset(self) -> None:
        self.companion.reset()

    def evaluate(
        self,
        pcm_16k: bytes | bytearray | memoryview | np.ndarray,
        silero_vad_prob: float,
        *,
        sample_rate: int = 16000,
        num_channels: int = 1,
    ) -> BargeInDecision:
        x = pcm_to_float32_16k(pcm_16k, sample_rate=sample_rate, num_channels=num_channels)
        allow, cue_max = self.companion.step(x, silero_vad_prob)
        dom, dom_prob = self.companion.gate.suppressing_cue(cue_max)
        if dom is None and cue_max.size > 0:
            top_idx = int(np.argmax(cue_max))
            dom_prob = float(cue_max[top_idx])
        return BargeInDecision(
            allow_barge_in=allow,
            vad_prob=float(silero_vad_prob),
            dominant_cue=dom,
            dominant_cue_prob=dom_prob,
            cue_probs={CLASSES[i]: float(cue_max[i]) for i in range(len(CLASSES))},
        )


def __getattr__(name: str):
    if name in {"VocalCuesVAD", "VocalCuesVADStream"}:
        from vocal_cues.integrations import livekit as _lk

        return getattr(_lk, name)
    if name in {"VocalCuesBargeInProcessor", "VocalCuesVADAnalyzer"}:
        from vocal_cues.integrations import pipecat as _pc

        return getattr(_pc, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "BargeInDecision",
    "VocalCuesBargeInProcessor",
    "VocalCuesVAD",
    "VocalCuesVADAnalyzer",
    "VocalCuesVADStream",
    "VoiceAgentBargeInFilter",
    "pcm_to_float32_16k",
]
