"""Lazy optional-dependency base classes for LiveKit Agents (zero runtime bloat)."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any

try:
    from livekit.agents import vad as _lk_vad  # type: ignore[import-not-found]

    HAS_LK_VAD = True
    LK_VAD_BASE: type = _lk_vad.VAD
    VADEventType: Any = _lk_vad.VADEventType
    VADEvent: Any = _lk_vad.VADEvent
    VADCapabilities: Any = _lk_vad.VADCapabilities
except Exception:
    HAS_LK_VAD = False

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
