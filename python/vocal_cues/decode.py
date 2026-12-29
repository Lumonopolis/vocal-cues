"""Streaming hysteresis event decoder and Silero-VAD companion barge-in gate."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from vocal_cues.taxonomy import (
    CLASSES,
    DEFAULT_CLASS_HANGOVER_FRAMES,
    DEFAULT_GATE_CLASS_THRESHOLDS,
    DEFAULT_GATE_SUPPRESS_CLASSES,
    DEFAULT_GATE_THRESHOLD,
    DEFAULT_THRESHOLDS,
    DEFAULT_VAD_THRESHOLD,
)

FRAME_HOP_S: float = 0.020  # 50 Hz output rate


@dataclass(frozen=True)
class VocalCueEvent:
    label: str
    start_s: float
    end_s: float
    confidence: float

    def to_dict(self) -> dict[str, object]:
        return {
            "label": self.label,
            "start_s": round(self.start_s, 3),
            "end_s": round(self.end_s, 3),
            "confidence": round(self.confidence, 4),
        }


def decode_events(
    probs: np.ndarray,
    thresholds: dict[str, float] | None = None,
    off_ratio: float = 0.50,
    min_dur_s: float = 0.10,
    merge_gap_s: float = 0.28,
    hop_s: float = FRAME_HOP_S,
    exclusive: bool = True,
) -> list[VocalCueEvent]:
    """Decode [T_50hz, 7] frame probabilities into clean {label, start_s, end_s, confidence} events.

    When ``exclusive=True`` (default, matching single-speaker vocal-tract physics), each frame is
    assigned to its dominant class before hysteresis decoding, eliminating simultaneous double-firing.
    """
    p = np.asarray(probs, dtype=np.float32)
    if p.ndim != 2 or p.shape[0] == 0:
        return []
    if exclusive and p.shape[1] > 1:
        top = np.argmax(p, axis=1)
        pw = np.zeros_like(p)
        pw[np.arange(p.shape[0]), top] = p[np.arange(p.shape[0]), top]
        p = pw
    th_map = thresholds or DEFAULT_THRESHOLDS
    min_frames = max(1, int(round(min_dur_s / hop_s)))
    gap_frames = max(0, int(round(merge_gap_s / hop_s)))
    events: list[VocalCueEvent] = []

    for c_idx, cls_name in enumerate(CLASSES):
        if c_idx >= p.shape[1]:
            break
        col = p[:, c_idx]
        on_th = float(th_map.get(cls_name, 0.50))
        off_th = on_th * off_ratio

        # Hysteresis decoding
        active = False
        runs: list[list[int]] = []
        start = 0
        for t, val in enumerate(col):
            if not active and val >= on_th:
                active = True
                start = t
            elif active and val < off_th:
                active = False
                runs.append([start, t])
        if active:
            runs.append([start, col.shape[0]])

        # Merge short gaps
        merged: list[list[int]] = []
        for r in runs:
            if merged and (r[0] - merged[-1][1]) <= gap_frames:
                merged[-1][1] = r[1]
            else:
                merged.append(r)

        for a, b in merged:
            if (b - a) < min_frames:
                continue
            conf = float(np.max(col[a:b]))
            events.append(VocalCueEvent(cls_name, a * hop_s, b * hop_s, conf))

    events.sort(key=lambda e: (e.start_s, -e.confidence))
    return events


class BargeInGate:
    """Drop-in companion gate for Silero-VAD: suppresses false barge-in on non-speech vocal cues.

    Supports both stateless ``allow_barge_in(vad_prob, cue_probs)`` and stateful class-aware
    rolling-max hangover via ``allow_barge_in_step(vad_prob, cue_probs)`` (wider hangover on
    sharp impulses like cough/sneeze, shorter on soft breaths like sigh/breathing).
    """

    def __init__(
        self,
        vad_threshold: float = DEFAULT_VAD_THRESHOLD,
        cue_suppress_threshold: float | None = None,
        suppress_classes: tuple[str, ...] = DEFAULT_GATE_SUPPRESS_CLASSES,
        class_thresholds: dict[str, float] | None = None,
        history_frames: int = 6,
        class_hangover_frames: dict[str, int] | None = None,
    ) -> None:
        self.vad_threshold = float(vad_threshold)
        custom_scalar = cue_suppress_threshold is not None
        eff_scalar = DEFAULT_GATE_THRESHOLD if cue_suppress_threshold is None else float(cue_suppress_threshold)
        self.cue_suppress_threshold = eff_scalar
        self.suppress_indices = [CLASSES.index(c) for c in suppress_classes if c in CLASSES]
        use_default_pc = (class_thresholds is None) and (not custom_scalar)
        th_src = DEFAULT_GATE_CLASS_THRESHOLDS if use_default_pc else (class_thresholds or {})
        self.class_thresholds: dict[int, float] = {
            idx: float(th_src.get(CLASSES[idx], eff_scalar))
            for idx in self.suppress_indices
        }
        hang_src = (
            DEFAULT_CLASS_HANGOVER_FRAMES
            if (class_hangover_frames is None and not custom_scalar)
            else (class_hangover_frames or {})
        )
        self.class_hangover: list[int] = [
            max(1, int(hang_src.get(c, history_frames)))
            for c in CLASSES
        ]
        self.history_frames = max(max(self.class_hangover), max(1, int(history_frames)))
        self._recent: list[np.ndarray] = []

    def reset(self) -> None:
        self._recent.clear()

    def push_frame(self, cue_probs: np.ndarray) -> np.ndarray:
        """Append one 50 Hz frame probability vector [7] and return class-aware hangover max [7]."""
        p = np.asarray(cue_probs, dtype=np.float32).reshape(-1)
        if p.size > 0:
            self._recent.append(p[: len(CLASSES)].copy())
            if len(self._recent) > self.history_frames:
                self._recent = self._recent[-self.history_frames :]
        return self.effective_probs()

    def effective_probs(self) -> np.ndarray:
        """Current class-aware hangover max across recent frames (zeros if empty)."""
        if not self._recent:
            return np.zeros(len(CLASSES), dtype=np.float32)
        stacked = np.stack(self._recent, axis=0)
        n_c = stacked.shape[1]
        return np.array(
            [float(np.max(stacked[-self.class_hangover[c] :, c])) for c in range(n_c)],
            dtype=np.float32,
        )

    def suppressing_cue(self, cue_probs: np.ndarray) -> tuple[str | None, float]:
        """Return (label, prob) of the strongest suppressible cue exceeding its threshold, or (None, 0.0)."""
        p = np.asarray(cue_probs, dtype=np.float32).reshape(-1)
        best_cls: str | None = None
        best_prob = 0.0
        best_margin = -1.0
        for idx in self.suppress_indices:
            if idx < p.size:
                val = float(p[idx])
                th = self.class_thresholds[idx]
                if val >= th and (val - th) > best_margin:
                    best_margin = val - th
                    best_cls = CLASSES[idx]
                    best_prob = val
        return best_cls, best_prob

    def allow_barge_in(self, vad_prob: float, cue_probs: np.ndarray) -> bool:
        """Return True only when VAD fires AND no suppressible non-speech vocal cue exceeds its threshold."""
        if vad_prob < self.vad_threshold:
            return False
        if cue_probs.size == 0 or not self.suppress_indices:
            return True
        cue, _ = self.suppressing_cue(cue_probs)
        return cue is None

    def allow_barge_in_step(self, vad_prob: float, cue_probs: np.ndarray) -> tuple[bool, np.ndarray]:
        """Push one frame into the class-aware hangover buffer and return (allow_barge_in, effective_probs)."""
        eff = self.push_frame(cue_probs)
        return self.allow_barge_in(vad_prob, eff), eff
