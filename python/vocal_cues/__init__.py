"""vocal-cues: Causal 20 ms streaming non-speech vocalization and breath detector."""

from vocal_cues.taxonomy import (
    AUX_CLASSES,
    CLASSES,
    CLASS_TO_IDX,
    DEFAULT_CLASS_HANGOVER_FRAMES,
)

__all__ = ["CLASSES", "AUX_CLASSES", "CLASS_TO_IDX", "DEFAULT_CLASS_HANGOVER_FRAMES"]
__version__ = "0.1.1"
