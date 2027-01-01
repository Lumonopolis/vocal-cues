"""vocal-cues: Zero-ORT causal 20 ms streaming barge-in gate for vocal cues, music/singing, crying, and alerts."""

from __future__ import annotations

from vocal_cues.taxonomy import (
    AUX_CLASSES,
    CLASSES,
    CLASS_TO_IDX,
    DEFAULT_CLASS_HANGOVER_FRAMES,
)


def __getattr__(name: str):
    if name in {
        "NativeCompanionGate",
        "NativeFramePrediction",
        "NativeGateResult",
        "NativeStreamingVocalCues",
        "NativeVocalCuesWeights",
        "VocalCuesGate",
        "has_native_extension",
        "resolve_default_vcbin",
    }:
        from vocal_cues import native_runtime as _nr

        return getattr(_nr, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "AUX_CLASSES",
    "CLASSES",
    "CLASS_TO_IDX",
    "DEFAULT_CLASS_HANGOVER_FRAMES",
    "NativeCompanionGate",
    "NativeFramePrediction",
    "NativeGateResult",
    "NativeStreamingVocalCues",
    "NativeVocalCuesWeights",
    "VocalCuesGate",
    "has_native_extension",
    "resolve_default_vcbin",
]
__version__ = "0.2.1"
