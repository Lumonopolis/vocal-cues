"""Canonical 7-class vocal-cue taxonomy, dataset label maps, and strict license whitelist."""

from __future__ import annotations

CLASSES: tuple[str, ...] = (
    "laughter",
    "sigh",
    "cough",
    "throat_clearing",
    "sneeze",
    "sniff",
    "breathing",
)
CLASS_TO_IDX: dict[str, int] = {name: idx for idx, name in enumerate(CLASSES)}
N_CLASSES: int = len(CLASSES)

AUX_CLASSES: tuple[str, ...] = (
    "gasp",
    "crying_sobbing",
)
AUX_TO_IDX: dict[str, int] = {name: idx for idx, name in enumerate(AUX_CLASSES)}
N_AUX: int = len(AUX_CLASSES)

# VocalSound official 6-class label mapping
VOCALSOUND_TO_CLASS: dict[str, str] = {
    "laughter": "laughter",
    "sigh": "sigh",
    "cough": "cough",
    "throatclearing": "throat_clearing",
    "throat_clearing": "throat_clearing",
    "throat clearing": "throat_clearing",
    "sneeze": "sneeze",
    "sniff": "sniff",
}

# FSD50K AudioSet label -> canonical primary / auxiliary classes
FSD50K_TO_CLASS: dict[str, str] = {
    "Laughter": "laughter",
    "Giggle": "laughter",
    "Chuckle_and_chortle": "laughter",
    "Snicker": "laughter",
    "Belly_laugh": "laughter",
    "Baby_laughter": "laughter",
    "Sigh": "sigh",
    "Cough": "cough",
    "Throat_clearing": "throat_clearing",
    "Sneeze": "sneeze",
    "Sniff": "sniff",
    "Breathing": "breathing",
    "Pant": "breathing",
    "Wheeze": "breathing",
}

FSD50K_TO_AUX: dict[str, str] = {
    "Gasp": "gasp",
    "Crying_and_sobbing": "crying_sobbing",
}

# Commercial-safe FSD50K license whitelist (strictly drops CC-BY-NC-3.0 and Sampling+ 1.0)
FSD50K_ALLOWED_LICENSES: frozenset[str] = frozenset({
    "http://creativecommons.org/publicdomain/zero/1.0/",
    "https://creativecommons.org/publicdomain/zero/1.0/",
    "http://creativecommons.org/licenses/by/3.0/",
    "https://creativecommons.org/licenses/by/3.0/",
    "http://creativecommons.org/licenses/by/4.0/",
    "https://creativecommons.org/licenses/by/4.0/",
})

# Single source of truth for shipped BargeInGate default (Iter-4 VAL-calibrated per-class + class-aware hangover, laughter allowed)
DEFAULT_VAD_THRESHOLD: float = 0.50
DEFAULT_GATE_THRESHOLD: float = 0.06
DEFAULT_GATE_SUPPRESS_CLASSES: tuple[str, ...] = (
    "cough",
    "sigh",
    "throat_clearing",
    "sneeze",
    "sniff",
    "breathing",
)
DEFAULT_GATE_CLASS_THRESHOLDS: dict[str, float] = {
    "cough": 0.03,
    "sigh": 0.06,
    "throat_clearing": 0.06,
    "sneeze": 0.06,
    "sniff": 0.03,
    "breathing": 0.03,
}

# Class-aware barge-in hangover (frames @ 50 Hz / 20 ms): 120 ms on impulses, 40 ms on soft breaths/sighs
DEFAULT_CLASS_HANGOVER_FRAMES: dict[str, int] = {
    "laughter": 6,
    "sigh": 2,
    "cough": 6,
    "throat_clearing": 6,
    "sneeze": 6,
    "sniff": 6,
    "breathing": 2,
}

# Default per-class event post-processing defaults (VAL-calibrated before test eval)
DEFAULT_THRESHOLDS: dict[str, float] = {
    "laughter": 0.4,
    "sigh": 0.35,
    "cough": 0.3,
    "throat_clearing": 0.35,
    "sneeze": 0.45,
    "sniff": 0.58,
    "breathing": 0.35,
}
