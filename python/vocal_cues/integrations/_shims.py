"""Lazy optional-dependency base classes for LiveKit Agents and Pipecat (zero runtime bloat)."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from enum import Enum
from typing import Any

try:
    from livekit.agents import vad as _lk_vad  # type: ignore[import-not-found]

    LK_VAD_BASE: type = _lk_vad.VAD
    VADEventType: Any = _lk_vad.VADEventType
    VADEvent: Any = _lk_vad.VADEvent
    VADCapabilities: Any = _lk_vad.VADCapabilities
except Exception:
    class VADEventType(str, Enum):  # type: ignore[no-redef]
        START_OF_SPEECH = "start_of_speech"
        INFERENCE_DONE = "inference_done"
        END_OF_SPEECH = "end_of_speech"

    @dataclass
    class VADEvent:  # type: ignore[no-redef]
        type: VADEventType
        samples_index: int = 0
        timestamp: float = 0.0
        speech_duration: float = 0.0
        silence_duration: float = 0.0
        frames: list[Any] = field(default_factory=list)
        probability: float = 0.0
        inference_duration: float = 0.0
        speaking: bool = False

    @dataclass
    class VADCapabilities:  # type: ignore[no-redef]
        update_interval: float = 0.032

    class LK_VAD_BASE:  # type: ignore[no-redef]
        def __init__(self, *, capabilities: VADCapabilities) -> None:
            self._capabilities = capabilities

        @property
        def capabilities(self) -> VADCapabilities:
            return self._capabilities

try:
    from pipecat.audio.vad.vad_analyzer import (  # type: ignore[import-not-found]
        VADAnalyzer as PC_VAD_BASE, VADParams, VADState,
    )
    HAS_PC_VAD = True
except Exception:
    HAS_PC_VAD = False

    class VADState(Enum):  # type: ignore[no-redef]
        QUIET, STARTING, SPEAKING, STOPPING = 1, 2, 3, 4

    @dataclass
    class VADParams:  # type: ignore[no-redef]
        confidence: float = 0.5
        start_secs: float = 0.064
        stop_secs: float = 0.40
        min_volume: float = 0.0

    class PC_VAD_BASE:  # type: ignore[no-redef]
        def __init__(self, *, sample_rate: int | None = None, params: VADParams | None = None) -> None:
            self._init_sample_rate, self._sample_rate = sample_rate, sample_rate or 16000
            self._params = params or VADParams()
            self._vad_state, self._start_n, self._stop_n = VADState.QUIET, 0, 0
            self._start_req, self._stop_req = 2, 12

        @property
        def sample_rate(self) -> int:
            return self._sample_rate

        @property
        def params(self) -> VADParams:
            return self._params

        def num_frames_required(self) -> int:
            return 512

        def set_sample_rate(self, sample_rate: int) -> None:
            self._sample_rate = self._init_sample_rate or sample_rate
            self.set_params(self._params)

        def set_params(self, params: VADParams) -> None:
            self._params = params
            step_s = self.num_frames_required() / float(max(1, self._sample_rate))
            self._start_req = max(1, round(params.start_secs / step_s))
            self._stop_req = max(1, round(params.stop_secs / step_s))
            self._vad_state, self._start_n, self._stop_n = VADState.QUIET, 0, 0

        def voice_confidence(self, buffer: bytes) -> float:
            raise NotImplementedError

        async def analyze_audio(self, buffer: bytes) -> VADState:
            if self.voice_confidence(buffer) >= self._params.confidence:
                if self._vad_state == VADState.QUIET:
                    self._vad_state, self._start_n = VADState.STARTING, 1
                elif self._vad_state == VADState.STARTING:
                    self._start_n += 1
                elif self._vad_state == VADState.STOPPING:
                    self._vad_state, self._stop_n = VADState.SPEAKING, 0
            else:
                if self._vad_state == VADState.STARTING:
                    self._vad_state, self._start_n = VADState.QUIET, 0
                elif self._vad_state == VADState.SPEAKING:
                    self._vad_state, self._stop_n = VADState.STOPPING, 1
                elif self._vad_state == VADState.STOPPING:
                    self._stop_n += 1
            if self._vad_state == VADState.STARTING and self._start_n >= self._start_req:
                self._vad_state, self._start_n = VADState.SPEAKING, 0
            if self._vad_state == VADState.STOPPING and self._stop_n >= self._stop_req:
                self._vad_state, self._stop_n = VADState.QUIET, 0
            return self._vad_state

try:
    from pipecat.processors.frame_processor import (  # type: ignore[import-not-found]
        FrameDirection, FrameProcessor as PC_PROC_BASE,
    )
except Exception:
    class FrameDirection(Enum):  # type: ignore[no-redef]
        DOWNSTREAM, UPSTREAM = 1, 2

    class PC_PROC_BASE:  # type: ignore[no-redef]
        def __init__(self, **kwargs: Any) -> None:
            self._on_push: Callable[[Any, Any], Any] | None = kwargs.pop("on_push", None)

        async def process_frame(self, frame: Any, direction: Any) -> None:
            pass

        async def push_frame(self, frame: Any, direction: Any = FrameDirection.DOWNSTREAM) -> None:
            if self._on_push is not None:
                res = self._on_push(frame, direction)
                if hasattr(res, "__await__"):
                    await res
