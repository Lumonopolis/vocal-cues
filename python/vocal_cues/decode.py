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
    DEFAULT_HANGOVER_RELEASE_HIGH_SPEECH_THRESHOLD,
    DEFAULT_HANGOVER_RELEASE_OFF_RATIO,
    DEFAULT_HANGOVER_RELEASE_SPEECH_THRESHOLD,
    DEFAULT_ONSET_C1_SPEECH_THRESHOLD,
    DEFAULT_ONSET_C1_STRONG_IMPULSIVE,
    DEFAULT_ONSET_C2_SPEECH_RISE,
    DEFAULT_ONSET_C2_SPEECH_THRESHOLD,
    DEFAULT_ONSET_DISARM_RMS,
    DEFAULT_ONSET_QUIET_FRAMES,
    DEFAULT_ONSET_QUIET_RMS,
    DEFAULT_ONSET_STRONG_MUSIC,
    DEFAULT_SPEECH_CONFIRM_THRESHOLD,
    DEFAULT_SPEECH_OVERRIDE_CLASSES,
    DEFAULT_SPEECH_OVERRIDE_THRESHOLD,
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
    """Drop-in companion gate for Silero/TEN-VAD: suppresses false barge-in on vocal cues and room distractors."""

    def __init__(
        self,
        vad_threshold: float = DEFAULT_VAD_THRESHOLD,
        cue_suppress_threshold: float | None = None,
        suppress_classes: tuple[str, ...] = DEFAULT_GATE_SUPPRESS_CLASSES,
        class_thresholds: dict[str, float] | None = None,
        history_frames: int = 6,
        class_hangover_frames: dict[str, int] | None = None,
        speech_confirm_threshold: float | None = DEFAULT_SPEECH_CONFIRM_THRESHOLD,
        speech_override_threshold: float | None = DEFAULT_SPEECH_OVERRIDE_THRESHOLD,
        speech_override_classes: tuple[str, ...] = DEFAULT_SPEECH_OVERRIDE_CLASSES,
        speech_history_frames: int = 1,
        hangover_release_speech_threshold: float | None = DEFAULT_HANGOVER_RELEASE_SPEECH_THRESHOLD,
        hangover_release_off_ratio: float = DEFAULT_HANGOVER_RELEASE_OFF_RATIO,
        hangover_release_high_speech_threshold: float | None = DEFAULT_HANGOVER_RELEASE_HIGH_SPEECH_THRESHOLD,
        onset_hysteresis: bool = True,
    ) -> None:
        self.vad_threshold = float(vad_threshold)
        custom_scalar = cue_suppress_threshold is not None
        eff_scalar = DEFAULT_GATE_THRESHOLD if cue_suppress_threshold is None else float(cue_suppress_threshold)
        self.cue_suppress_threshold = eff_scalar
        self.suppress_indices = [CLASSES.index(c) for c in suppress_classes if c in CLASSES]
        self._suppress_set: frozenset[int] = frozenset(self.suppress_indices)
        self._music_idx: int = CLASSES.index("music_singing")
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
        self.speech_confirm_threshold = (
            None if speech_confirm_threshold is None else float(speech_confirm_threshold)
        )
        self.speech_override_threshold = (
            None if speech_override_threshold is None else float(speech_override_threshold)
        )
        self.speech_override_indices: frozenset[int] = frozenset(
            CLASSES.index(c) for c in speech_override_classes if c in CLASSES
        )
        self.speech_history_frames = max(1, int(speech_history_frames))
        self.hangover_release_speech_threshold = (
            None if hangover_release_speech_threshold is None else float(hangover_release_speech_threshold)
        )
        self.hangover_release_off_ratio = float(hangover_release_off_ratio)
        self.hangover_release_high_speech_threshold = (
            None
            if hangover_release_high_speech_threshold is None
            else float(hangover_release_high_speech_threshold)
        )
        self.onset_hysteresis = bool(onset_hysteresis)
        self._recent: list[np.ndarray] = []
        self._recent_raw: list[np.ndarray] = []
        self._recent_speech: list[float] = []
        self._onset_quiet_run: int = 0
        self._onset_loud_ns_run: int = 0
        self._onset_armed: bool = True
        self._onset_rem: int = 0
        self._prev_sp: float = 0.0

    def reset(self) -> None:
        self._recent.clear()
        self._recent_raw.clear()
        self._recent_speech.clear()
        self._onset_quiet_run = 0
        self._onset_loud_ns_run = 0
        self._onset_armed = True
        self._onset_rem = 0
        self._prev_sp = 0.0

    def push_frame(
        self,
        cue_probs: np.ndarray,
        speech_prob: float | None = None,
        *,
        pcm_rms: float | None = None,
    ) -> np.ndarray:
        """Append one 50 Hz frame probability vector [C], optional speech_present prob, and optional chunk RMS."""
        p = np.asarray(cue_probs, dtype=np.float32).reshape(-1)
        sp_val = float(speech_prob) if speech_prob is not None else None
        if sp_val is not None:
            self._recent_speech.append(sp_val)
            if len(self._recent_speech) > self.speech_history_frames:
                self._recent_speech = self._recent_speech[-self.speech_history_frames :]

        if p.size > 0:
            raw_vec = np.zeros(len(CLASSES), dtype=np.float32)
            n = min(len(CLASSES), p.size)
            raw_vec[:n] = p[:n]

            # Stage 1/2 physical-silence-armed 40 ms (2-chunk) fresh speech-onset hysteresis
            if self.onset_hysteresis and pcm_rms is not None and sp_val is not None:
                rms_f = float(pcm_rms)
                any_strong = any(
                    float(raw_vec[c])
                    >= (DEFAULT_ONSET_STRONG_MUSIC if c == self._music_idx else DEFAULT_ONSET_C1_STRONG_IMPULSIVE)
                    for c in self.suppress_indices
                )
                if rms_f < DEFAULT_ONSET_QUIET_RMS:
                    self._onset_quiet_run += 1
                    self._onset_loud_ns_run = 0
                    self._onset_rem = 0
                    if self._onset_quiet_run >= DEFAULT_ONSET_QUIET_FRAMES and not any_strong:
                        self._onset_armed = True
                else:
                    self._onset_quiet_run = 0
                    if self._onset_armed:
                        if any_strong:
                            self._onset_armed = False
                            self._onset_rem = 0
                        elif sp_val >= DEFAULT_ONSET_C1_SPEECH_THRESHOLD:
                            self._onset_rem = 2
                            self._onset_armed = False
                            self._onset_loud_ns_run = 0
                        elif rms_f >= DEFAULT_ONSET_DISARM_RMS:
                            self._onset_loud_ns_run += 1
                            if self._onset_loud_ns_run >= 2:
                                self._onset_armed = False
                    elif self._onset_rem > 0:
                        self._onset_rem -= 1
            else:
                self._onset_rem = 0

            is_c1 = self._onset_rem == 2
            is_c2 = self._onset_rem == 1
            sp_rising = (sp_val is not None) and (sp_val > self._prev_sp + DEFAULT_ONSET_C2_SPEECH_RISE)
            sp_rel = (
                sp_val is not None
                and self.hangover_release_speech_threshold is not None
                and sp_val >= self.hangover_release_speech_threshold
            )
            sp_hi_rel = (
                sp_val is not None
                and self.hangover_release_high_speech_threshold is not None
                and sp_val >= self.hangover_release_high_speech_threshold
            )

            stored = raw_vec.copy()
            for c in self.suppress_indices:
                v = float(raw_vec[c])
                th = self.class_thresholds[c]
                if v >= th:
                    defer = False
                    if is_c1 and sp_val is not None:
                        strong = (
                            DEFAULT_ONSET_STRONG_MUSIC
                            if c == self._music_idx
                            else DEFAULT_ONSET_C1_STRONG_IMPULSIVE
                        )
                        if sp_val >= DEFAULT_ONSET_C1_SPEECH_THRESHOLD and v < strong:
                            defer = True
                    elif is_c2 and sp_val is not None and c == self._music_idx:
                        if (
                            sp_val >= DEFAULT_ONSET_C2_SPEECH_THRESHOLD
                            and sp_rising
                            and v < DEFAULT_ONSET_STRONG_MUSIC
                        ):
                            defer = True
                    if defer:
                        stored[c] = 0.0
                elif (sp_rel and v < th * self.hangover_release_off_ratio) or (
                    sp_hi_rel and c != self._music_idx
                ):
                    for prev in self._recent:
                        prev[c] = 0.0

            self._recent_raw.append(raw_vec)
            if len(self._recent_raw) > self.history_frames:
                self._recent_raw = self._recent_raw[-self.history_frames :]
            self._recent.append(stored)
            if len(self._recent) > self.history_frames:
                self._recent = self._recent[-self.history_frames :]

        if sp_val is not None:
            self._prev_sp = sp_val
        return self.effective_probs()

    def effective_speech_prob(self) -> float | None:
        if not self._recent_speech:
            return None
        return float(sum(self._recent_speech) / len(self._recent_speech))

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

    def _is_dominant_allowed_laughter(self, cue_probs: np.ndarray) -> bool:
        if 0 in self._suppress_set or cue_probs.size == 0:
            return False
        raw_l = float(self._recent_raw[-1][0]) if self._recent_raw else float(cue_probs[0])
        if raw_l < 0.55:
            return False
        other_max = float(np.max(cue_probs[1:])) if cue_probs.size > 1 else 0.0
        return raw_l > other_max * 2.5

    def suppressing_cue(
        self, cue_probs: np.ndarray, speech_prob: float | None = None
    ) -> tuple[str | None, float]:
        """Return (label, prob) of the suppressing cue or non-speech confirmation block, or (None, 0.0)."""
        p = np.asarray(cue_probs, dtype=np.float32).reshape(-1)
        sp = self.effective_speech_prob() if speech_prob is None else float(speech_prob)
        speech_override = (
            sp is not None
            and self.speech_override_threshold is not None
            and sp >= self.speech_override_threshold
        )
        best_cls: str | None = None
        best_prob = 0.0
        best_margin = -1.0
        for idx in self.suppress_indices:
            if speech_override and idx in self.speech_override_indices:
                continue
            if idx < p.size:
                val = float(p[idx])
                th = self.class_thresholds[idx]
                if val >= th and (val - th) > best_margin:
                    best_margin = val - th
                    best_cls = CLASSES[idx]
                    best_prob = val
        if best_cls is not None:
            return best_cls, best_prob

        if (
            sp is not None
            and self.speech_confirm_threshold is not None
            and sp < self.speech_confirm_threshold
            and not self._is_dominant_allowed_laughter(p)
        ):
            # Chunk 1 of fresh speech onset from physical silence confirms once sp >= 0.50 (all cues already < th)
            if self._onset_rem == 2 and sp >= DEFAULT_ONSET_C1_SPEECH_THRESHOLD:
                return None, 0.0
            top_cls = "non_speech"
            top_prob = max(0.0, 1.0 - sp)
            best_c_val = 0.02
            for idx in self.suppress_indices:
                if idx < p.size and float(p[idx]) >= best_c_val:
                    best_c_val = float(p[idx])
                    top_cls = CLASSES[idx]
                    top_prob = best_c_val
            return top_cls, top_prob
        return None, 0.0

    def allow_barge_in(
        self, vad_prob: float, cue_probs: np.ndarray, speech_prob: float | None = None
    ) -> bool:
        """Return True only when VAD fires AND no suppressible non-speech cue exceeds its threshold."""
        if vad_prob < self.vad_threshold:
            return False
        if cue_probs.size == 0 or not self.suppress_indices:
            return True
        cue, _ = self.suppressing_cue(cue_probs, speech_prob=speech_prob)
        return cue is None

    def allow_barge_in_step(
        self,
        vad_prob: float,
        cue_probs: np.ndarray,
        speech_prob: float | None = None,
        *,
        pcm_rms: float | None = None,
    ) -> tuple[bool, np.ndarray]:
        """Push one frame into the causal onset-release buffer and return (allow_barge_in, effective_probs)."""
        eff = self.push_frame(cue_probs, speech_prob=speech_prob, pcm_rms=pcm_rms)
        return self.allow_barge_in(vad_prob, eff, speech_prob=self.effective_speech_prob()), eff
