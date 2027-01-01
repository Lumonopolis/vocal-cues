"""Drop-in sherpa-onnx VoiceActivityDetector wrapper filtering non-speech segments before ASR."""

from __future__ import annotations

from collections import deque
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from vocal_cues.integrations._asr_filter import SegmentDecision, VocalCuesSegmentFilter
from vocal_cues.integrations._audio import SAMPLE_RATE
from vocal_cues.integrations._backend import BackendMode
from vocal_cues.taxonomy import (
    DEFAULT_ASR_CUE_THRESHOLD,
    DEFAULT_ASR_MIN_SPEECH_FRAMES,
    DEFAULT_ASR_MIN_SPEECH_RATIO,
    DEFAULT_ASR_SPEECH_OVERRIDE_THRESHOLD,
    DEFAULT_ASR_SPEECH_THRESHOLD,
    DEFAULT_ASR_STRONG_SPEECH_FRAMES,
    DEFAULT_ASR_SUPPRESS_CLASSES,
)

__all__ = ["SegmentDecision", "SherpaSpeechSegment", "VocalCuesSherpaVAD"]


@dataclass
class SherpaSpeechSegment:
    """Safe Python copy of `sherpa_onnx.SpeechSegment` (avoids dangling pybind11 references after `pop()`)."""

    start: int
    samples: list[float]


def _materialize_segment(seg: Any) -> SherpaSpeechSegment:
    raw = seg.samples
    samples = raw.tolist() if hasattr(raw, "tolist") else list(raw)
    return SherpaSpeechSegment(start=int(seg.start), samples=samples)


class VocalCuesSherpaVAD:
    """Drop-in decorator for `sherpa_onnx.VoiceActivityDetector` (Silero VAD or TEN-VAD).

    Preserves the exact `sherpa-onnx` streaming detector contract (`accept_waveform`, `empty`,
    `front` property, `pop`, `flush`, `reset`, `is_speech_detected`, `current_segment`, `config`)
    while filtering non-speech vocalizations, music/singing, crying, and alerts before ASR decode.
    Zero hard dependency on `sherpa-onnx` or `onnxruntime`.
    """

    def __init__(
        self,
        base_vad: Any,
        model_path: str | Path | None = None,
        *,
        backend: BackendMode = "auto",
        sample_rate: int | None = None,
        suppress_classes: tuple[str, ...] = DEFAULT_ASR_SUPPRESS_CLASSES,
        cue_threshold: float = DEFAULT_ASR_CUE_THRESHOLD,
        class_thresholds: dict[str, float] | None = None,
        speech_threshold: float | None = DEFAULT_ASR_SPEECH_THRESHOLD,
        speech_override_threshold: float = DEFAULT_ASR_SPEECH_OVERRIDE_THRESHOLD,
        min_speech_frames: int = DEFAULT_ASR_MIN_SPEECH_FRAMES,
        min_speech_ratio: float = DEFAULT_ASR_MIN_SPEECH_RATIO,
        strong_speech_frames: int = DEFAULT_ASR_STRONG_SPEECH_FRAMES,
        on_segment_suppressed: Callable[[SegmentDecision, SherpaSpeechSegment], None] | None = None,
        share_session: bool = True,
    ) -> None:
        self.base_vad = base_vad
        cfg = getattr(base_vad, "config", None)
        cfg_sr = getattr(cfg, "sample_rate", None) if cfg is not None else None
        self.sample_rate: int = int(sample_rate if sample_rate is not None else (cfg_sr or SAMPLE_RATE))
        self.segment_filter = VocalCuesSegmentFilter(
            model_path,
            backend=backend,
            suppress_classes=suppress_classes,
            cue_threshold=cue_threshold,
            class_thresholds=class_thresholds,
            speech_threshold=speech_threshold,
            speech_override_threshold=speech_override_threshold,
            min_speech_frames=min_speech_frames,
            min_speech_ratio=min_speech_ratio,
            strong_speech_frames=strong_speech_frames,
            share_session=share_session,
        )
        self.backend: str = self.segment_filter.backend
        self._on_suppressed = on_segment_suppressed
        self._accepted: deque[tuple[SherpaSpeechSegment, SegmentDecision]] = deque()
        self.kept_segments: int = 0
        self.suppressed_segments: int = 0
        self.kept_audio_s: float = 0.0
        self.suppressed_audio_s: float = 0.0
        self.total_filter_ms: float = 0.0
        self.last_suppressed_cue: str | None = None

    @classmethod
    def from_config(
        cls,
        config: Any,
        *,
        buffer_size_in_seconds: float = 60.0,
        model_path: str | Path | None = None,
        **kwargs: Any,
    ) -> VocalCuesSherpaVAD:
        """Lazily import `sherpa_onnx`, build `VoiceActivityDetector(config, ...)`, and wrap it."""
        try:
            import sherpa_onnx
        except ImportError as exc:
            raise ImportError(
                "sherpa-onnx is required for VocalCuesSherpaVAD.from_config(). "
                "Install with: pip install sherpa-onnx"
            ) from exc
        base_vad = sherpa_onnx.VoiceActivityDetector(config, buffer_size_in_seconds=float(buffer_size_in_seconds))
        return cls(base_vad, model_path=model_path, **kwargs)

    @property
    def config(self) -> Any:
        return getattr(self.base_vad, "config", None)

    @property
    def total_segments(self) -> int:
        return self.kept_segments + self.suppressed_segments

    def evaluate_segment(
        self,
        samples: Any,
        *,
        sample_rate: int | None = None,
    ) -> SegmentDecision:
        """Score a standalone audio segment without modifying VAD queue state."""
        sr = self.sample_rate if sample_rate is None else int(sample_rate)
        return self.segment_filter.evaluate_segment(samples, sample_rate=sr)

    def _drain_base(self) -> None:
        while not self.base_vad.empty():
            raw_front = self.base_vad.front
            seg = _materialize_segment(raw_front() if callable(raw_front) else raw_front)
            self.base_vad.pop()
            decision = self.segment_filter.evaluate_segment(seg.samples, sample_rate=self.sample_rate)
            self.total_filter_ms += decision.inference_ms
            if decision.keep:
                self.kept_segments += 1
                self.kept_audio_s += decision.duration_s
                self._accepted.append((seg, decision))
            else:
                self.suppressed_segments += 1
                self.suppressed_audio_s += decision.duration_s
                self.last_suppressed_cue = decision.dominant_cue
                if self._on_suppressed is not None:
                    self._on_suppressed(decision, seg)

    def accept_waveform(self, samples: Any) -> None:
        self.base_vad.accept_waveform(samples)
        self._drain_base()

    def empty(self) -> bool:
        self._drain_base()
        return not self._accepted

    @property
    def front(self) -> SherpaSpeechSegment:
        self._drain_base()
        if not self._accepted:
            raise IndexError("VocalCuesSherpaVAD queue is empty; check `not vad.empty()` before accessing `front`.")
        return self._accepted[0][0]

    @property
    def front_decision(self) -> SegmentDecision:
        self._drain_base()
        if not self._accepted:
            raise IndexError("VocalCuesSherpaVAD queue is empty; check `not vad.empty()` before accessing `front_decision`.")
        return self._accepted[0][1]

    def pop(self) -> None:
        self._drain_base()
        if not self._accepted:
            raise IndexError("VocalCuesSherpaVAD queue is empty; cannot pop().")
        self._accepted.popleft()

    def flush(self) -> None:
        self.base_vad.flush()
        self._drain_base()

    def reset(self) -> None:
        self.base_vad.reset()
        self._accepted.clear()
        self.segment_filter.reset()
        self.last_suppressed_cue = None

    def reset_stats(self) -> None:
        """Reset cumulative telemetry counters."""
        self.kept_segments = 0
        self.suppressed_segments = 0
        self.kept_audio_s = 0.0
        self.suppressed_audio_s = 0.0
        self.total_filter_ms = 0.0
        self.last_suppressed_cue = None

    def is_speech_detected(self) -> bool:
        return bool(self.base_vad.is_speech_detected())

    @property
    def current_segment(self) -> Any:
        return self.base_vad.current_segment
