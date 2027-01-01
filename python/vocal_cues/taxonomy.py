"""Canonical 10-class vocal-cue & barge-in distractor taxonomy, dataset label maps, and strict license whitelist."""

from __future__ import annotations

CLASSES: tuple[str, ...] = (
    "laughter",
    "sigh",
    "cough",
    "throat_clearing",
    "sneeze",
    "sniff",
    "breathing",
    "music_singing",
    "crying_sobbing",
    "non_speech_alert",
)
CLASS_TO_IDX: dict[str, int] = {name: idx for idx, name in enumerate(CLASSES)}
N_CLASSES: int = len(CLASSES)

AUX_CLASSES: tuple[str, ...] = (
    "gasp",
    "speech_present",
)
AUX_TO_IDX: dict[str, int] = {name: idx for idx, name in enumerate(AUX_CLASSES)}
N_AUX: int = len(AUX_CLASSES)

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
    "Music": "music_singing",
    "Singing": "music_singing",
    "Female_singing": "music_singing",
    "Male_singing": "music_singing",
    "Musical_instrument": "music_singing",
    "Piano": "music_singing",
    "Keyboard_(musical)": "music_singing",
    "Organ": "music_singing",
    "Guitar": "music_singing",
    "Acoustic_guitar": "music_singing",
    "Electric_guitar": "music_singing",
    "Bass_guitar": "music_singing",
    "Plucked_string_instrument": "music_singing",
    "Bowed_string_instrument": "music_singing",
    "Brass_instrument": "music_singing",
    "Trumpet": "music_singing",
    "Wind_instrument_and_woodwind_instrument": "music_singing",
    "Accordion": "music_singing",
    "Harp": "music_singing",
    "Strum": "music_singing",
    "Crying_and_sobbing": "crying_sobbing",
    "Bark": "non_speech_alert",
    "Dog": "non_speech_alert",
    "Growling": "non_speech_alert",
    "Alarm": "non_speech_alert",
    "Siren": "non_speech_alert",
    "Ringtone": "non_speech_alert",
    "Telephone": "non_speech_alert",
}

FSD50K_TO_AUX: dict[str, str] = {
    "Gasp": "gasp",
}

FSD50K_ALLOWED_LICENSES: frozenset[str] = frozenset({
    "http://creativecommons.org/publicdomain/zero/1.0/",
    "https://creativecommons.org/publicdomain/zero/1.0/",
    "http://creativecommons.org/licenses/by/3.0/",
    "https://creativecommons.org/licenses/by/3.0/",
    "http://creativecommons.org/licenses/by/4.0/",
    "https://creativecommons.org/licenses/by/4.0/",
})

DEFAULT_VAD_THRESHOLD: float = 0.50
DEFAULT_GATE_THRESHOLD: float = 0.08
DEFAULT_GATE_SUPPRESS_CLASSES: tuple[str, ...] = (
    "cough",
    "sigh",
    "throat_clearing",
    "sneeze",
    "sniff",
    "breathing",
    "music_singing",
    "crying_sobbing",
    "non_speech_alert",
)
DEFAULT_SPEECH_CONFIRM_THRESHOLD: float = 0.63
DEFAULT_SPEECH_OVERRIDE_CLASSES: tuple[str, ...] = ("music_singing", "non_speech_alert")
DEFAULT_SPEECH_OVERRIDE_THRESHOLD: float = 0.86

# Causal onset-release state machine defaults (calibrated strictly on val/dev splits):
DEFAULT_SILENCE_RESET_FRAMES: int = 8           # 160 ms physical silence clears stale post-cue GRU state
DEFAULT_SILENCE_RESET_RMS: float = 0.005        # -46 dBFS physical silence floor
DEFAULT_HANGOVER_RELEASE_SPEECH_THRESHOLD: float = 0.75
DEFAULT_HANGOVER_RELEASE_OFF_RATIO: float = 0.50
DEFAULT_HANGOVER_RELEASE_HIGH_SPEECH_THRESHOLD: float = 0.84
DEFAULT_ONSET_QUIET_FRAMES: int = 4             # 80 ms physical silence required to arm fresh-onset ramp
DEFAULT_ONSET_QUIET_RMS: float = 0.012          # -38 dBFS arming floor (never arms during continuous TV/music)
DEFAULT_ONSET_DISARM_RMS: float = 0.025         # -32 dBFS non-speech disarm threshold
DEFAULT_ONSET_C1_SPEECH_THRESHOLD: float = 0.50 # Chunk 1 (20 ms inside 40 ms lookahead) onset confirmation
DEFAULT_ONSET_C2_SPEECH_THRESHOLD: float = 0.68 # Chunk 2 (40 ms) speech ramp requirement to defer borderline music
DEFAULT_ONSET_C2_SPEECH_RISE: float = 0.03      # Chunk 2 minimum sp rise over Chunk 1
DEFAULT_ONSET_C1_STRONG_IMPULSIVE: float = 0.18 # Strong impulsive cues clamp immediately even on Chunk 1
DEFAULT_ONSET_STRONG_MUSIC: float = 0.35        # Strong music/singing clamps immediately even on onset

DEFAULT_GATE_CLASS_THRESHOLDS: dict[str, float] = {
    "cough": 0.06,
    "sigh": 0.14,
    "throat_clearing": 0.06,
    "sneeze": 0.06,
    "sniff": 0.08,
    "breathing": 0.16,
    "music_singing": 0.16,
    "crying_sobbing": 0.08,
    "non_speech_alert": 0.18,
}

DEFAULT_CLASS_HANGOVER_FRAMES: dict[str, int] = {
    "laughter": 6,
    "sigh": 2,
    "cough": 4,
    "throat_clearing": 4,
    "sneeze": 4,
    "sniff": 4,
    "breathing": 2,
    "music_singing": 2,
    "crying_sobbing": 4,
    "non_speech_alert": 4,
}

DEFAULT_THRESHOLDS: dict[str, float] = {
    "laughter": 0.4,
    "sigh": 0.35,
    "cough": 0.3,
    "throat_clearing": 0.35,
    "sneeze": 0.45,
    "sniff": 0.58,
    "breathing": 0.35,
    "music_singing": 0.45,
    "crying_sobbing": 0.4,
    "non_speech_alert": 0.4,
}

# Segment-level ASR guard defaults (calibrated strictly on val/dev splits).
# Unlike conversational barge-in (which allows laughter by default), standalone ASR
# guards suppress all 10 non-speech classes including laughter unless overridden.
DEFAULT_ASR_SUPPRESS_CLASSES: tuple[str, ...] = CLASSES
DEFAULT_ASR_SPEECH_THRESHOLD: float = 0.55
DEFAULT_ASR_CUE_THRESHOLD: float = 0.25
DEFAULT_ASR_SPEECH_OVERRIDE_THRESHOLD: float = 0.82
DEFAULT_ASR_MIN_SPEECH_FRAMES: int = 3
DEFAULT_ASR_MIN_SPEECH_RATIO: float = 0.10
DEFAULT_ASR_STRONG_SPEECH_FRAMES: int = 10
