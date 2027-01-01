"""Shared zero-ORT segment-level non-speech ASR guard backed by native C99 (.vcbin) with ONNX fallback."""

from __future__ import annotations

import array
import math
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from vocal_cues.integrations._audio import (
    SAMPLE_RATE,
    pcm_rms,
    pcm_to_float32_16k,
    pcm_to_native_16k,
)
from vocal_cues.integrations._backend import BackendMode, resolve_companion_backend
from vocal_cues.taxonomy import (
    CLASSES,
    DEFAULT_ASR_CUE_THRESHOLD,
    DEFAULT_ASR_MIN_SPEECH_FRAMES,
    DEFAULT_ASR_MIN_SPEECH_RATIO,
    DEFAULT_ASR_SPEECH_OVERRIDE_THRESHOLD,
    DEFAULT_ASR_SPEECH_THRESHOLD,
    DEFAULT_ASR_STRONG_SPEECH_FRAMES,
    DEFAULT_ASR_SUPPRESS_CLASSES,
    N_CLASSES,
)

__all__ = ["SegmentDecision", "VocalCuesSegmentFilter"]

_CHUNK_SAMPLES = 320
_CUE_ONLY_ACTIVE_RMS = 0.008  # -42 dBFS active frame floor for cue-only (speech_threshold=None) mode


@dataclass(frozen=True)
class SegmentDecision:
    """Decision and per-class evidence for one candidate VAD speech segment."""

    keep: bool
    reason: str
    dominant_cue: str | None
    dominant_cue_prob: float
    max_speech_prob: float
    speech_frame_ratio: float
    speech_frames: int
    total_frames: int
    cue_probs: dict[str, float]
    duration_s: float
    inference_ms: float


def _pad_short_pcm_16k(pcm: Any, n_samples: int, *, is_native: bool) -> Any:
    if n_samples >= _CHUNK_SAMPLES:
        if is_native and isinstance(pcm, (bytes, bytearray)) and (len(pcm) % 2) != 0:
            return bytes(pcm[: (len(pcm) // 2) * 2])
        if is_native and isinstance(pcm, memoryview):
            fmt = (pcm.format or "B").lstrip("<=>!@")
            if fmt in ("B", "b", "c") and (pcm.nbytes % 2) != 0:
                raw = pcm.tobytes()
                return raw[: (len(raw) // 2) * 2]
        if is_native and isinstance(pcm, list):
            return array.array("f", (float(v) for v in pcm))
        return pcm
    pad_n = _CHUNK_SAMPLES - n_samples
    if not is_native or hasattr(pcm, "dtype"):
        import numpy as np

        arr = np.asarray(pcm)
        return np.pad(arr, (0, pad_n))
    if isinstance(pcm, (bytes, bytearray)):
        even_len = (len(pcm) // 2) * 2
        return bytes(pcm[:even_len]) + b"\x00" * (pad_n * 2)
    if isinstance(pcm, memoryview):
        fmt = (pcm.format or "B").lstrip("<=>!@")
        if fmt in ("B", "b", "c"):
            raw = pcm.tobytes()
            even_len = (len(raw) // 2) * 2
            return raw[:even_len] + b"\x00" * (pad_n * 2)
        out = array.array(fmt, pcm)
        out.extend([0] * pad_n)
        return out
    if isinstance(pcm, array.array):
        out = array.array(pcm.typecode, pcm)
        out.extend([0] * pad_n)
        return out
    out_f = array.array("f", (float(v) for v in pcm))
    out_f.extend([0.0] * pad_n)
    return out_f


def _frame_active_flags(feed: Any, n_frames: int) -> list[bool]:
    """Compute per-20ms-frame active-energy mask (RMS >= -42 dBFS) without requiring NumPy."""
    flags: list[bool] = []
    if isinstance(feed, (bytes, bytearray)):
        step_b = _CHUNK_SAMPLES * 2
        for i in range(n_frames):
            chunk = feed[i * step_b : (i + 1) * step_b]
            flags.append(pcm_rms(chunk) >= _CUE_ONLY_ACTIVE_RMS if chunk else False)
        return flags
    if isinstance(feed, memoryview):
        fmt = (feed.format or "B").lstrip("<=>!@")
        step = _CHUNK_SAMPLES * 2 if fmt in ("B", "b", "c") else _CHUNK_SAMPLES
        for i in range(n_frames):
            chunk = feed[i * step : (i + 1) * step]
            flags.append(pcm_rms(chunk) >= _CUE_ONLY_ACTIVE_RMS if len(chunk) else False)
        return flags
    for i in range(n_frames):
        chunk = feed[i * _CHUNK_SAMPLES : (i + 1) * _CHUNK_SAMPLES]
        flags.append(pcm_rms(chunk) >= _CUE_ONLY_ACTIVE_RMS if len(chunk) else False)
    return flags


class VocalCuesSegmentFilter:
    """Segment-level non-speech ASR guard powered by zero-ORT native C99 `.vcbin` (or ONNX fallback)."""

    def __init__(
        self,
        model_path: str | Path | None = None,
        *,
        backend: BackendMode = "auto",
        suppress_classes: tuple[str, ...] = DEFAULT_ASR_SUPPRESS_CLASSES,
        cue_threshold: float = DEFAULT_ASR_CUE_THRESHOLD,
        class_thresholds: dict[str, float] | None = None,
        speech_threshold: float | None = DEFAULT_ASR_SPEECH_THRESHOLD,
        speech_override_threshold: float = DEFAULT_ASR_SPEECH_OVERRIDE_THRESHOLD,
        min_speech_frames: int = DEFAULT_ASR_MIN_SPEECH_FRAMES,
        min_speech_ratio: float = DEFAULT_ASR_MIN_SPEECH_RATIO,
        strong_speech_frames: int = DEFAULT_ASR_STRONG_SPEECH_FRAMES,
        share_session: bool = True,
    ) -> None:
        if not (math.isfinite(float(cue_threshold)) and 0.0 <= float(cue_threshold) <= 1.0):
            raise ValueError(f"cue_threshold must be finite and in [0, 1], got {cue_threshold!r}")
        if speech_threshold is not None and not (
            math.isfinite(float(speech_threshold)) and 0.0 <= float(speech_threshold) <= 1.0
        ):
            raise ValueError(f"speech_threshold must be finite and in [0, 1] or None, got {speech_threshold!r}")
        if not (math.isfinite(float(speech_override_threshold)) and 0.0 <= float(speech_override_threshold) <= 1.0):
            raise ValueError(
                f"speech_override_threshold must be finite and in [0, 1], got {speech_override_threshold!r}"
            )
        if int(min_speech_frames) < 1:
            raise ValueError(f"min_speech_frames must be >= 1, got {min_speech_frames!r}")
        if not (math.isfinite(float(min_speech_ratio)) and 0.0 <= float(min_speech_ratio) <= 1.0):
            raise ValueError(f"min_speech_ratio must be finite and in [0, 1], got {min_speech_ratio!r}")
        if int(strong_speech_frames) < 1:
            raise ValueError(f"strong_speech_frames must be >= 1, got {strong_speech_frames!r}")

        suppress_classes = tuple(suppress_classes)
        unknown_sup = [c for c in suppress_classes if c not in CLASSES]
        if unknown_sup:
            raise ValueError(f"Unknown suppress_classes {unknown_sup!r}; valid classes: {CLASSES}")
        if class_thresholds is not None:
            for k, v in class_thresholds.items():
                if k not in CLASSES:
                    raise ValueError(f"Unknown class_thresholds key {k!r}; valid classes: {CLASSES}")
                fv = float(v)
                if not (math.isfinite(fv) and 0.0 <= fv <= 1.0):
                    raise ValueError(f"class_thresholds[{k!r}] must be finite and in [0, 1], got {v!r}")

        kind, resolved_path = resolve_companion_backend(model_path, backend=backend)
        self.backend: str = kind
        self.model_path: Path = resolved_path
        self._is_native: bool = kind == "native"

        if self._is_native:
            from vocal_cues.native_runtime import NativeStreamingVocalCues

            self.session: Any = NativeStreamingVocalCues(
                resolved_path,
                idle_reset_frames=0,
                share_weights=share_session,
            )
        else:
            from vocal_cues.runtime import StreamingVocalCuesSession

            self.session = StreamingVocalCuesSession(
                resolved_path,
                threads=1,
                idle_reset_frames=0,
                share_session=share_session,
                suppress_classes=suppress_classes,
            )

        self._n_classes: int = min(N_CLASSES, int(getattr(self.session, "n_cue_classes", N_CLASSES)))
        self._has_speech_present: bool = bool(getattr(self.session, "has_speech_present", True))
        self.suppress_classes: tuple[str, ...] = tuple(c for c in suppress_classes if c in CLASSES[: self._n_classes])
        self._sup_indices: tuple[int, ...] = tuple(CLASSES.index(c) for c in self.suppress_classes)
        self.cue_threshold: float = float(cue_threshold)
        self.class_thresholds: dict[str, float] = {
            CLASSES[i]: (
                float(class_thresholds[CLASSES[i]])
                if (class_thresholds is not None and CLASSES[i] in class_thresholds)
                else self.cue_threshold
            )
            for i in range(self._n_classes)
        }
        self._sup_thr_vec: tuple[float, ...] = tuple(self.class_thresholds[CLASSES[i]] for i in self._sup_indices)
        self.speech_threshold: float | None = (
            float(speech_threshold) if (speech_threshold is not None and self._has_speech_present) else None
        )
        self.speech_override_threshold: float = float(speech_override_threshold)
        self.min_speech_frames: int = int(min_speech_frames)
        self.min_speech_ratio: float = float(min_speech_ratio)
        self.strong_speech_frames: int = int(strong_speech_frames)
        self._lookahead: int = max(0, int(getattr(self.session, "lookahead_frames", 2)))
        self._lock = threading.Lock()

    def reset(self) -> None:
        """Thread-safely reset underlying streaming session state."""
        with self._lock:
            self.session.reset()

    def evaluate_segment(
        self,
        pcm: Any,
        *,
        sample_rate: int = SAMPLE_RATE,
        num_channels: int = 1,
    ) -> SegmentDecision:
        """Score one candidate VAD speech segment and decide whether ASR should decode it."""
        t0 = time.perf_counter()
        if self._is_native:
            buf, n_samples = pcm_to_native_16k(pcm, sample_rate=sample_rate, num_channels=num_channels)
        else:
            buf = pcm_to_float32_16k(pcm, sample_rate=sample_rate, num_channels=num_channels)
            n_samples = int(buf.size)

        duration_s = float(n_samples) / float(SAMPLE_RATE)
        if n_samples == 0:
            return SegmentDecision(
                keep=False,
                reason="empty",
                dominant_cue=None,
                dominant_cue_prob=0.0,
                max_speech_prob=0.0,
                speech_frame_ratio=0.0,
                speech_frames=0,
                total_frames=0,
                cue_probs={CLASSES[i]: 0.0 for i in range(self._n_classes)},
                duration_s=0.0,
                inference_ms=(time.perf_counter() - t0) * 1000.0,
            )

        feed = _pad_short_pcm_16k(buf, n_samples, is_native=self._is_native)
        with self._lock:
            self.session.reset()
            preds = self.session.push_pcm(feed)
            if self._lookahead > 0:
                preds.extend(self.session.flush())
                if len(preds) > self._lookahead:
                    preds = preds[self._lookahead :]

        n_frames = len(preds)
        if n_frames == 0:
            return SegmentDecision(
                keep=False,
                reason="empty",
                dominant_cue=None,
                dominant_cue_prob=0.0,
                max_speech_prob=0.0,
                speech_frame_ratio=0.0,
                speech_frames=0,
                total_frames=0,
                cue_probs={CLASSES[i]: 0.0 for i in range(self._n_classes)},
                duration_s=duration_s,
                inference_ms=(time.perf_counter() - t0) * 1000.0,
            )

        max_cues = [0.0] * self._n_classes
        max_sp = 0.0
        speech_frames = 0
        sup_hits = 0
        active_frames = 0
        best_sup_idx = -1
        best_sup_prob = -1.0

        sp_thr = self.speech_threshold
        ov_thr = self.speech_override_threshold
        sup_pairs = tuple(zip(self._sup_indices, self._sup_thr_vec, strict=True))
        active_mask = _frame_active_flags(feed, n_frames) if sp_thr is None else None

        for fi, pred in enumerate(preds):
            raw = pred.raw_probs
            sp_val = pred.speech_prob
            sp = float(sp_val) if sp_val is not None else 1.0
            max_sp = max(max_sp, sp)

            for i in range(self._n_classes):
                v = float(raw[i])
                max_cues[i] = max(max_cues[i], v)

            frame_suppressed = False
            for idx_c, thr_c in sup_pairs:
                vc = float(raw[idx_c])
                if vc >= thr_c:
                    frame_suppressed = True
                    if vc > best_sup_prob:
                        best_sup_prob = vc
                        best_sup_idx = idx_c

            if sp_thr is not None:
                if sp >= sp_thr and (not frame_suppressed or sp >= ov_thr):
                    speech_frames += 1
                elif frame_suppressed:
                    sup_hits += 1
            else:
                assert active_mask is not None
                is_active = active_mask[fi] or frame_suppressed
                if is_active:
                    active_frames += 1
                    if frame_suppressed:
                        sup_hits += 1
                    else:
                        speech_frames += 1

        if sp_thr is not None:
            speech_ratio = float(speech_frames) / float(n_frames)
            req_frames = min(self.min_speech_frames, max(1, n_frames // 2))
            keep = (speech_frames >= req_frames and speech_ratio >= self.min_speech_ratio) or (
                speech_frames >= self.strong_speech_frames
            )
        else:
            # Cue-only mode (speech_threshold=None or legacy 7-class ONNX without speech_present):
            # Evaluate strictly on active-energy frames so VAD silence padding cannot mask cues.
            if active_frames == 0:
                speech_ratio = 0.0
                keep = False
            else:
                speech_ratio = float(speech_frames) / float(active_frames)
                sup_ratio = float(sup_hits) / float(active_frames)
                req_cue = min(self.min_speech_frames, max(1, active_frames // 2))
                cue_dominated = sup_hits >= req_cue and sup_ratio >= 0.25 and speech_frames < max(
                    self.strong_speech_frames * 2, sup_hits * 2
                )
                keep = not cue_dominated

        if best_sup_idx >= 0:
            dom_cue: str | None = CLASSES[best_sup_idx]
            dom_prob = best_sup_prob
        else:
            dom_cue = None
            dom_prob = max(max_cues) if max_cues else 0.0

        if keep:
            reason = "speech"
        elif best_sup_idx >= 0 and sup_hits > 0:
            reason = f"suppressed_cue:{CLASSES[best_sup_idx]}"
        else:
            reason = "no_speech_confirmed"

        return SegmentDecision(
            keep=keep,
            reason=reason,
            dominant_cue=dom_cue,
            dominant_cue_prob=dom_prob,
            max_speech_prob=max_sp if self._has_speech_present else 0.0,
            speech_frame_ratio=speech_ratio,
            speech_frames=speech_frames,
            total_frames=n_frames,
            cue_probs={CLASSES[i]: max_cues[i] for i in range(self._n_classes)},
            duration_s=duration_s,
            inference_ms=(time.perf_counter() - t0) * 1000.0,
        )
