"""Drop-in LiveKit Agents VAD / VADStream adapter suppressing false barge-in on vocal cues."""

from __future__ import annotations

import copy
from collections import deque
from collections.abc import AsyncIterator, Callable
from pathlib import Path
from typing import Any

import numpy as np

from vocal_cues.integrations._audio import pcm_to_float32_16k
from vocal_cues.integrations._shims_livekit import LK_VAD_BASE, VADCapabilities, VADEvent, VADEventType
from vocal_cues.runtime import SileroCompanionGate, resolve_default_model
from vocal_cues.taxonomy import (
    DEFAULT_CLASS_HANGOVER_FRAMES, DEFAULT_GATE_SUPPRESS_CLASSES,
    DEFAULT_GATE_THRESHOLD, DEFAULT_VAD_THRESHOLD,
)

__all__ = ["VADCapabilities", "VADEvent", "VADEventType", "VocalCuesVAD", "VocalCuesVADStream"]


class VocalCuesVADStream:
    """Async LiveKit VADStream wrapper gating START_OF_SPEECH on non-speech vocal cues."""

    def __init__(
        self, base_stream: Any, companion: SileroCompanionGate, *,
        recovery_frames: int = 3, on_cue_suppressed: Callable[[str, float, Any], None] | None = None,
    ) -> None:
        self._base, self.companion = base_stream, companion
        self._recovery_frames, self._on_suppressed = max(1, int(recovery_frames)), on_cue_suppressed
        self._samples_16k = 0
        self._lookahead_16k = int(getattr(companion.session, "lookahead_frames", 2)) * 320
        self._vad_delay: deque[Any] = deque()
        self._cue_ring: deque[tuple[int, np.ndarray]] = deque(maxlen=3000)
        self._suppressing, self._clean_streak, self.suppressed_count = False, 0, 0
        self._pending: deque[Any] = deque()
        self._aiter: AsyncIterator[Any] | None = None

    def push_frame(self, frame: Any) -> None:
        pcm = pcm_to_float32_16k(
            getattr(frame, "data", frame),
            sample_rate=int(getattr(frame, "sample_rate", 16000)),
            num_channels=int(getattr(frame, "num_channels", 1)),
        )
        if pcm.size > 0:
            self._samples_16k += pcm.size
            eff = self.companion.push_audio(pcm)
            self._cue_ring.append((max(0, self._samples_16k - self._lookahead_16k), eff))
        self._vad_delay.append(frame)
        if self._samples_16k >= self._lookahead_16k:
            self._base.push_frame(self._vad_delay.popleft())

    def _drain_delay(self) -> None:
        while self._vad_delay:
            self._base.push_frame(self._vad_delay.popleft())

    def flush(self) -> None:
        self._drain_delay()
        self._suppressing, self._clean_streak = False, 0
        self.companion.reset()
        self._cue_ring.clear()
        if hasattr(self._base, "flush"): self._base.flush()

    def end_input(self) -> None:
        self._drain_delay()
        if hasattr(self._base, "end_input"): self._base.end_input()

    async def aclose(self) -> None:
        if hasattr(self._base, "aclose"): await self._base.aclose()

    def update_options(self, **kwargs: Any) -> None:
        if hasattr(self._base, "update_options"):
            self._base.update_options(**kwargs)

    async def __aenter__(self) -> VocalCuesVADStream:
        return self

    async def __aexit__(self, *_exc: Any) -> None:
        await self.aclose()

    def _aligned_cue_probs(self, ev: Any) -> np.ndarray:
        eff = self.companion.gate.effective_probs()
        s_idx = int(getattr(ev, "samples_index", 0) or 0)
        if s_idx <= 0 or not self._cue_ring:
            return eff
        while len(self._cue_ring) > 16 and self._cue_ring[0][0] < s_idx - 32000:
            self._cue_ring.popleft()
        return min(self._cue_ring, key=lambda item: abs(item[0] - s_idx))[1]

    def __aiter__(self) -> AsyncIterator[Any]:
        return self

    async def __anext__(self) -> Any:
        if self._pending:
            return self._pending.popleft()
        if self._aiter is None:
            self._aiter = self._base.__aiter__()
        while True:
            ev = await self._aiter.__anext__()
            et = str(getattr(getattr(ev, "type", ""), "value", getattr(ev, "type", ""))).lower()
            if et == "start_of_speech":
                cue, prob = self.companion.gate.suppressing_cue(self._aligned_cue_probs(ev))
                if cue is not None:
                    self._suppressing, self._clean_streak = True, 0
                    self.suppressed_count += 1
                    if self._on_suppressed is not None:
                        self._on_suppressed(cue, prob, ev)
                    continue
                self._suppressing = False
                return ev
            if et == "end_of_speech":
                if self._suppressing:
                    self._suppressing, self._clean_streak = False, 0
                    continue
                return ev
            if et == "inference_done" and self._suppressing:
                cue, _ = self.companion.gate.suppressing_cue(self._aligned_cue_probs(ev))
                active = float(getattr(ev, "probability", 0.0)) >= self.companion.gate.vad_threshold
                if cue is None and active and bool(getattr(ev, "speaking", False)):
                    self._clean_streak += 1
                    if self._clean_streak >= self._recovery_frames:
                        self._suppressing, self._clean_streak = False, 0
                        start_ev = copy.copy(ev)
                        start_ev.type = getattr(type(ev.type), "START_OF_SPEECH", VADEventType.START_OF_SPEECH)
                        self._pending.append(ev)
                        return start_ev
                else:
                    self._clean_streak = 0
                muted = copy.copy(ev)
                muted.speaking, muted.probability = False, 0.0
                return muted
            return ev


class VocalCuesVAD(LK_VAD_BASE):  # type: ignore[misc]
    """Drop-in LiveKit Agents VAD decorator wrapping silero.VAD with vocal-cues barge-in gating."""

    def __init__(
        self, base_vad: Any, streaming_onnx_path: str | Path | None = None, *,
        vad_threshold: float = DEFAULT_VAD_THRESHOLD, cue_suppress_threshold: float | None = None,
        suppress_classes: tuple[str, ...] = DEFAULT_GATE_SUPPRESS_CLASSES, history_frames: int = 6,
        class_thresholds: dict[str, float] | None = None,
        class_hangover_frames: dict[str, int] | None = DEFAULT_CLASS_HANGOVER_FRAMES,
        recovery_frames: int = 3, on_cue_suppressed: Callable[[str, float, Any], None] | None = None,
    ) -> None:
        caps = getattr(base_vad, "capabilities", None)
        if caps is None:
            caps = VADCapabilities(update_interval=0.032)
        super().__init__(capabilities=caps)
        self.base_vad = base_vad
        self.streaming_onnx_path = resolve_default_model(streaming_onnx_path)
        self._gate_kwargs = dict(
            vad_threshold=vad_threshold, cue_suppress_threshold=cue_suppress_threshold,
            suppress_classes=suppress_classes, history_frames=history_frames,
            class_thresholds=class_thresholds, class_hangover_frames=class_hangover_frames,
        )
        self._recovery_frames, self._on_suppressed = recovery_frames, on_cue_suppressed
        if hasattr(base_vad, "on") and hasattr(self, "emit"):
            base_vad.on("metrics_collected", lambda m: self.emit("metrics_collected", m))

    @property
    def model(self) -> str: return f"vocal-cues+{getattr(self.base_vad, 'model', 'vad')}"
    @property
    def provider(self) -> str: return "vocal-cues"
    def update_options(self, **kwargs: Any) -> None:
        if hasattr(self.base_vad, "update_options"): self.base_vad.update_options(**kwargs)

    def stream(self) -> VocalCuesVADStream:
        return VocalCuesVADStream(
            self.base_vad.stream(), SileroCompanionGate(self.streaming_onnx_path, **self._gate_kwargs),
            recovery_frames=self._recovery_frames, on_cue_suppressed=self._on_suppressed,
        )
