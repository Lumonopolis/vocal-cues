"""Drop-in faster-whisper and whisper.cpp non-speech guard dropping hallucination-prone segments before decode."""

from __future__ import annotations

import contextlib
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, is_dataclass, replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Literal

from vocal_cues.integrations._asr_filter import SegmentDecision, VocalCuesSegmentFilter
from vocal_cues.integrations._audio import SAMPLE_RATE, pcm_to_float32_16k
from vocal_cues.integrations._backend import BackendMode
from vocal_cues.taxonomy import (
    DEFAULT_ASR_CUE_THRESHOLD,
    DEFAULT_ASR_MIN_SPEECH_FRAMES,
    DEFAULT_ASR_MIN_SPEECH_RATIO,
    DEFAULT_ASR_SPEECH_OVERRIDE_THRESHOLD,
    DEFAULT_ASR_SPEECH_THRESHOLD,
    DEFAULT_ASR_STRONG_SPEECH_FRAMES,
    DEFAULT_ASR_SUPPRESS_CLASSES,
)

__all__ = [
    "SegmentDecision",
    "VocalCuesWhisperFilter",
    "WhisperFilterResult",
    "filter_speech_timestamps",
]

TimestampUnits = Literal["auto", "samples", "seconds"]


@dataclass(frozen=True)
class WhisperFilterResult:
    """Detailed output from `VocalCuesWhisperFilter.filter_speech_timestamps(..., return_details=True)`."""

    kept_timestamps: list[dict[str, Any]]
    dropped_timestamps: list[dict[str, Any]]
    decisions: list[SegmentDecision]
    kept_audio_s: float
    dropped_audio_s: float
    total_filter_ms: float


def _is_non_integer_number(val: Any) -> bool:
    """Return True for Python float and NumPy/foreign floating scalars without importing NumPy."""
    if isinstance(val, float):
        return True
    if isinstance(val, (bool, int)):
        return False
    return not hasattr(val, "__index__")


def _resolve_units(timestamps: Sequence[Mapping[str, Any]], units: TimestampUnits) -> Literal["samples", "seconds"]:
    if units in ("samples", "seconds"):
        return units
    if units != "auto":
        raise ValueError(f"Unsupported units {units!r}; expected 'auto', 'samples', or 'seconds'.")
    for ts in timestamps:
        if _is_non_integer_number(ts["start"]) or _is_non_integer_number(ts["end"]):
            return "seconds"
    return "samples"


def _to_sample_span(
    ts: Mapping[str, Any],
    units: Literal["samples", "seconds"],
    sample_rate: int,
    n_total: int,
) -> tuple[int, int]:
    if units == "seconds":
        s = round(float(ts["start"]) * sample_rate)
        e = round(float(ts["end"]) * sample_rate)
    else:
        s = int(ts["start"])
        e = int(ts["end"])
    s = max(0, min(s, n_total))
    e = max(s, min(e, n_total))
    return s, e


def _clamp_timestamp_entry(ts: Mapping[str, Any], units: Literal["samples", "seconds"], sample_rate: int, n_total: int) -> dict[str, Any]:
    entry = dict(ts)
    if units == "seconds":
        max_s = float(n_total) / float(sample_rate) if sample_rate > 0 else 0.0
        s = max(0.0, min(float(entry["start"]), max_s))
        e = max(s, min(float(entry["end"]), max_s))
        entry["start"] = s
        entry["end"] = e
    else:
        s = max(0, min(int(entry["start"]), n_total))
        e = max(s, min(int(entry["end"]), n_total))
        entry["start"] = s
        entry["end"] = e
    return entry


def _is_byte_pcm(buf: Any) -> bool:
    if isinstance(buf, (bytes, bytearray)):
        return True
    if isinstance(buf, memoryview):
        fmt = (buf.format or "B").lstrip("<=>!@")
        return fmt in ("B", "b", "c")
    return False


def _slice_byte_pcm(buf: Any, s_idx: int, e_idx: int) -> Any:
    if isinstance(buf, memoryview):
        bview = buf.cast("B") if buf.c_contiguous else memoryview(buf.tobytes())
        return bview[s_idx * 2 : e_idx * 2]
    return buf[s_idx * 2 : e_idx * 2]


def _parse_clip_timestamps(
    clip_timestamps: str | Sequence[int | float] | Sequence[Mapping[str, Any]],
    duration_s: float,
) -> list[dict[str, float]]:
    """Parse Whisper `clip_timestamps` (comma-separated str, list[float], or list[dict]) into seconds dicts."""
    if isinstance(clip_timestamps, str):
        raw_str = clip_timestamps.strip()
        if not raw_str:
            return []
        vals = [float(tok.strip()) for tok in raw_str.split(",") if tok.strip()]
        if not vals:
            return []
        if len(vals) % 2 == 1:
            vals.append(duration_s)
        out: list[dict[str, float]] = []
        for i in range(0, len(vals), 2):
            s = max(0.0, vals[i])
            e = max(s, vals[i + 1])
            out.append({"start": s, "end": e})
        return out

    seq = list(clip_timestamps)
    if not seq:
        return []
    if isinstance(seq[0], Mapping):
        out_m: list[dict[str, float]] = []
        for item in seq:
            s = max(0.0, float(item["start"]))
            e = max(s, float(item["end"]))
            out_m.append({**dict(item), "start": s, "end": e})
        return out_m
    vals = [float(v) for v in seq]
    if len(vals) % 2 == 1:
        vals.append(duration_s)
    out_f: list[dict[str, float]] = []
    for i in range(0, len(vals), 2):
        s = max(0.0, vals[i])
        e = max(s, vals[i + 1])
        out_f.append({"start": s, "end": e})
    return out_f


def _split_long_sec_clips(clips: Sequence[Mapping[str, Any]], max_dur_s: float) -> list[dict[str, float]]:
    """Split any clip longer than `max_dur_s` (e.g. 30 s) so BatchedInferencePipeline never truncates."""
    out: list[dict[str, float]] = []
    cap = float(max_dur_s)
    for c in clips:
        s = max(0.0, float(c["start"]))
        e = max(s, float(c["end"]))
        if e <= s:
            continue
        if cap <= 0.0 or (e - s) <= cap:
            rs, re_ = round(s, 4), round(e, 4)
            if re_ > rs:
                out.append({"start": rs, "end": re_})
            continue
        cur = s
        while cur < e - 1e-4:
            nxt = min(e, cur + cap)
            rs, re_ = round(cur, 4), round(nxt, 4)
            if re_ > rs:
                out.append({"start": rs, "end": re_})
            cur = nxt
    return out


def _resample_f32_linear(wav: Any, src_sr: int, dst_sr: int) -> Any:
    import numpy as np

    if src_sr == dst_sr or wav.size == 0:
        return wav
    out_len = max(1, round(wav.size * (float(dst_sr) / float(src_sr))))
    if wav.size == 1:
        return np.full(out_len, float(wav[0]), dtype=np.float32)
    pos = np.linspace(0.0, wav.size - 1, out_len, dtype=np.float32)
    return np.interp(pos, np.arange(wav.size, dtype=np.float32), wav).astype(np.float32)


def _decode_audio_to_f32_mono(audio: Any, *, sample_rate: int, resample_to_16k: bool) -> tuple[Any, int]:
    """Decode path/bytes/int16/float/stereo into 1D float32 mono; optionally resample to 16 kHz."""
    sr = int(sample_rate)
    if sr <= 0:
        raise ValueError(f"sample_rate must be > 0, got {sample_rate!r}")
    if isinstance(audio, (str, Path)):
        target_sr = SAMPLE_RATE if resample_to_16k else sr
        try:
            from faster_whisper.audio import decode_audio

            return decode_audio(str(audio), sampling_rate=target_sr), target_sr
        except ImportError:
            import soundfile as sf

            wav, file_sr = sf.read(str(audio), dtype="float32", always_2d=False)
            if resample_to_16k or target_sr == SAMPLE_RATE:
                return pcm_to_float32_16k(wav, sample_rate=int(file_sr)), SAMPLE_RATE
            mono = _to_f32_mono_at_sr(wav, int(file_sr))
            if int(file_sr) != target_sr:
                mono = _resample_f32_linear(mono, int(file_sr), target_sr)
            return mono, target_sr

    if resample_to_16k:
        return pcm_to_float32_16k(audio, sample_rate=sr), SAMPLE_RATE
    return _to_f32_mono_at_sr(audio, sr), sr


def _to_f32_mono_at_sr(audio: Any, sample_rate: int) -> Any:
    """Convert raw int16 PCM bytes or int16/float arrays (mono/stereo) to 1D float32 without resampling."""
    import numpy as np

    if isinstance(audio, (bytes, bytearray)):
        n_even = (len(audio) // 2) * 2
        x = np.frombuffer(audio[:n_even], dtype="<i2").astype(np.float32) * (1.0 / 32768.0)
    elif isinstance(audio, memoryview):
        fmt = (audio.format or "B").lstrip("<=>!@")
        if fmt in ("B", "b", "c"):
            b = audio.tobytes()
            n_even = (len(b) // 2) * 2
            x = np.frombuffer(b[:n_even], dtype="<i2").astype(np.float32) * (1.0 / 32768.0)
        elif fmt == "h":
            x = np.asarray(audio, dtype=np.float32) * (1.0 / 32768.0)
        else:
            x = np.asarray(audio, dtype=np.float32)
    else:
        arr = np.asarray(audio)
        if arr.dtype == np.int16:
            x = arr.astype(np.float32) * (1.0 / 32768.0)
        else:
            x = arr.astype(np.float32, copy=False)

    if x.size == 0:
        return np.zeros(0, dtype=np.float32)
    if x.ndim > 1:
        x = x.mean(axis=-1, dtype=np.float32)
    else:
        x = x.reshape(-1)
    _ = sample_rate
    return x


def _is_batched_pipeline(model: Any) -> bool:
    cls_name = type(model).__name__
    return cls_name == "BatchedInferencePipeline" or (hasattr(model, "model") and hasattr(model, "forward"))


def _batched_vad_options(vad_parameters: Any, chunk_length: int) -> Any:
    if vad_parameters is None:
        return {"max_speech_duration_s": float(chunk_length), "min_silence_duration_ms": 160}
    if isinstance(vad_parameters, dict):
        d = dict(vad_parameters)
        prev = d.get("max_speech_duration_s")
        d["max_speech_duration_s"] = (
            min(float(prev), float(chunk_length)) if prev is not None else float(chunk_length)
        )
        return d
    if is_dataclass(vad_parameters):
        prev = getattr(vad_parameters, "max_speech_duration_s", float("inf"))
        return replace(vad_parameters, max_speech_duration_s=min(float(prev), float(chunk_length)))
    return vad_parameters


class VocalCuesWhisperFilter:
    """Drop-in non-speech guard for `faster-whisper` (`WhisperModel` & `BatchedInferencePipeline`) and `whisper.cpp`.

    Filters out coughs, laughter, throat clears, music/singing, crying, dog barks, and alarms
    before Whisper decodes them, preserving exact speech timestamps and zero hard dependency on
    `faster-whisper` or `onnxruntime`.
    """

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
        on_segment_suppressed: Callable[[SegmentDecision, dict[str, Any]], None] | None = None,
        share_session: bool = True,
    ) -> None:
        self.segment_filter = VocalCuesSegmentFilter(
            model_path,
            backend=backend,
            suppress_classes=suppress_classes,
            cue_threshold=cue_threshold,
            class_thresholds=class_thresholds,
            speech_threshold=speech_threshold,
            speech_override_threshold=speech_override_threshold,
            min_speech_frames=min_speech_frames,
            min_speech_ratio=min_speech_ratio,
            strong_speech_frames=strong_speech_frames,
            share_session=share_session,
        )
        self.backend: str = self.segment_filter.backend
        self._on_suppressed = on_segment_suppressed
        self.kept_segments: int = 0
        self.suppressed_segments: int = 0
        self.kept_audio_s: float = 0.0
        self.suppressed_audio_s: float = 0.0
        self.total_filter_ms: float = 0.0
        self.last_suppressed_cue: str | None = None

    @property
    def total_segments(self) -> int:
        return self.kept_segments + self.suppressed_segments

    def reset_stats(self) -> None:
        """Reset cumulative telemetry counters."""
        self.kept_segments = 0
        self.suppressed_segments = 0
        self.kept_audio_s = 0.0
        self.suppressed_audio_s = 0.0
        self.total_filter_ms = 0.0
        self.last_suppressed_cue = None

    def evaluate_segment(
        self,
        pcm: Any,
        *,
        sample_rate: int = SAMPLE_RATE,
        num_channels: int = 1,
    ) -> SegmentDecision:
        """Score one raw PCM segment (compatible with whisper.cpp or custom VAD slices)."""
        return self.segment_filter.evaluate_segment(pcm, sample_rate=sample_rate, num_channels=num_channels)

    def filter_pcm_segments(
        self,
        segments: Iterable[Any],
        *,
        sample_rate: int = SAMPLE_RATE,
        num_channels: int = 1,
        return_decisions: bool = False,
    ) -> list[Any] | tuple[list[Any], list[SegmentDecision]]:
        """Filter raw PCM segment arrays (for whisper.cpp / custom VAD chunkers)."""
        kept: list[Any] = []
        decisions: list[SegmentDecision] = []
        for idx, seg in enumerate(segments):
            dec = self.segment_filter.evaluate_segment(seg, sample_rate=sample_rate, num_channels=num_channels)
            decisions.append(dec)
            self.total_filter_ms += dec.inference_ms
            if dec.keep:
                self.kept_segments += 1
                self.kept_audio_s += dec.duration_s
                kept.append(seg)
            else:
                self.suppressed_segments += 1
                self.suppressed_audio_s += dec.duration_s
                self.last_suppressed_cue = dec.dominant_cue
                if self._on_suppressed is not None:
                    self._on_suppressed(dec, {"index": idx})
        if return_decisions:
            return kept, decisions
        return kept

    def filter_speech_timestamps(
        self,
        audio: Any,
        speech_timestamps: Sequence[Mapping[str, Any]] | None = None,
        *,
        sample_rate: int = SAMPLE_RATE,
        units: TimestampUnits = "auto",
        vad_options: Any = None,
        return_details: bool = False,
    ) -> list[dict[str, Any]] | WhisperFilterResult:
        """Filter `faster-whisper` speech timestamp dicts (`{'start', 'end'}` in samples or seconds)."""
        sr = int(sample_rate)
        if speech_timestamps is None:
            wav, eff_sr = _decode_audio_to_f32_mono(audio, sample_rate=sr, resample_to_16k=True)
            try:
                from faster_whisper.vad import VadOptions, get_speech_timestamps
            except ImportError as exc:
                raise ImportError(
                    "speech_timestamps=None requires faster-whisper to run Silero VAD. "
                    "Pass speech_timestamps explicitly or install faster-whisper."
                ) from exc
            opts = VadOptions(**vad_options) if isinstance(vad_options, dict) else vad_options
            speech_timestamps = get_speech_timestamps(wav, vad_options=opts, sampling_rate=eff_sr)
            eff_units: Literal["samples", "seconds"] = "samples"
        else:
            if isinstance(audio, (str, Path)):
                wav, eff_sr = _decode_audio_to_f32_mono(audio, sample_rate=sr, resample_to_16k=False)
            else:
                wav = audio
                eff_sr = sr
            eff_units = _resolve_units(speech_timestamps, units)

        byte_pcm = _is_byte_pcm(wav)
        if byte_pcm:
            n_total = (wav.nbytes if isinstance(wav, memoryview) else len(wav)) // 2
        else:
            n_total = len(wav)
        kept: list[dict[str, Any]] = []
        dropped: list[dict[str, Any]] = []
        decisions: list[SegmentDecision] = []
        kept_s = 0.0
        dropped_s = 0.0
        filter_ms = 0.0

        for ts in speech_timestamps:
            entry = _clamp_timestamp_entry(ts, eff_units, eff_sr, n_total)
            s_idx, e_idx = _to_sample_span(entry, eff_units, eff_sr, n_total)
            seg_pcm = _slice_byte_pcm(wav, s_idx, e_idx) if byte_pcm else wav[s_idx:e_idx]
            dec = self.segment_filter.evaluate_segment(seg_pcm, sample_rate=eff_sr)
            decisions.append(dec)
            filter_ms += dec.inference_ms
            self.total_filter_ms += dec.inference_ms
            if dec.keep:
                kept.append(entry)
                kept_s += dec.duration_s
                self.kept_segments += 1
                self.kept_audio_s += dec.duration_s
            else:
                dropped.append(entry)
                dropped_s += dec.duration_s
                self.suppressed_segments += 1
                self.suppressed_audio_s += dec.duration_s
                self.last_suppressed_cue = dec.dominant_cue
                if self._on_suppressed is not None:
                    self._on_suppressed(dec, entry)

        if return_details:
            return WhisperFilterResult(
                kept_timestamps=kept,
                dropped_timestamps=dropped,
                decisions=decisions,
                kept_audio_s=kept_s,
                dropped_audio_s=dropped_s,
                total_filter_ms=filter_ms,
            )
        return kept

    @staticmethod
    def to_clip_timestamps(
        kept_timestamps: Sequence[Mapping[str, Any]],
        *,
        input_units: TimestampUnits = "auto",
        sample_rate: int = SAMPLE_RATE,
        output_format: Literal["batched", "str"] = "batched",
    ) -> list[dict[str, float]] | str:
        """Convert filtered timestamp dicts into `BatchedInferencePipeline` (`batched`) or `WhisperModel` (`str`) format."""
        eff_units = _resolve_units(kept_timestamps, input_units)
        sr = float(sample_rate)
        if sr <= 0.0:
            raise ValueError(f"sample_rate must be > 0, got {sample_rate!r}")
        sec_dicts: list[dict[str, float]] = []
        for ts in kept_timestamps:
            if eff_units == "samples":
                s = max(0.0, float(ts["start"]) / sr)
                e = max(s, float(ts["end"]) / sr)
                sec_dicts.append({"start": round(s, 4), "end": round(e, 4)})
            else:
                s = max(0.0, float(ts["start"]))
                e = max(s, float(ts["end"]))
                sec_dicts.append({"start": s, "end": e})
        if output_format == "batched":
            return sec_dicts
        if output_format == "str":
            if not sec_dicts:
                return ""
            parts: list[str] = []
            for d in sec_dicts:
                parts.append(f"{d['start']:.4f}")
                parts.append(f"{d['end']:.4f}")
            return ",".join(parts)
        raise ValueError(f"Unsupported output_format {output_format!r}; expected 'batched' or 'str'.")

    @staticmethod
    def collect_audio(
        audio: Any,
        kept_timestamps: Sequence[Mapping[str, Any]],
        *,
        sample_rate: int = SAMPLE_RATE,
        units: TimestampUnits = "auto",
        resample_to_16k: bool = False,
    ) -> Any:
        """Concatenate kept audio spans into one 1D float32 array (scales int16/bytes & downmixes stereo)."""
        import numpy as np

        sr = int(sample_rate)
        wav, eff_sr = _decode_audio_to_f32_mono(audio, sample_rate=sr, resample_to_16k=False)
        if not kept_timestamps:
            return np.zeros(0, dtype=np.float32)
        eff_units = _resolve_units(kept_timestamps, units)
        n_total = int(wav.size)
        parts = []
        for ts in kept_timestamps:
            s_idx, e_idx = _to_sample_span(ts, eff_units, eff_sr, n_total)
            if e_idx > s_idx:
                parts.append(wav[s_idx:e_idx])
        concat = np.concatenate(parts, axis=0) if parts else np.zeros(0, dtype=np.float32)
        if resample_to_16k and eff_sr != SAMPLE_RATE and concat.size > 0:
            return pcm_to_float32_16k(concat, sample_rate=eff_sr)
        return concat

    def transcribe(
        self,
        model: Any,
        audio: Any,
        *,
        vad_filter: bool = True,
        vad_parameters: Any = None,
        clip_timestamps: str | Sequence[int | float] | Sequence[Mapping[str, Any]] | None = None,
        speech_timestamps: Sequence[Mapping[str, Any]] | None = None,
        units: TimestampUnits = "auto",
        sample_rate: int = SAMPLE_RATE,
        **transcribe_kwargs: Any,
    ) -> tuple[Iterable[Any], Any]:
        """Drop-in guarded wrapper around `WhisperModel.transcribe` or `BatchedInferencePipeline.transcribe`.

        Normalizes audio to 1D 16 kHz float32, respects `BatchedInferencePipeline`'s 30 s `chunk_length`
        limit, supports `str`/`list[float]`/`list[dict]` `clip_timestamps`, restores original `info.duration`,
        and short-circuits completely (0 ms Whisper decode) when vocal-cues drops every candidate segment.
        """
        in_sr = int(sample_rate)
        wav_16k, _ = _decode_audio_to_f32_mono(audio, sample_rate=in_sr, resample_to_16k=True)
        n_16k = len(wav_16k)
        duration_s = float(n_16k) / float(SAMPLE_RATE) if n_16k else 0.0
        is_batched = _is_batched_pipeline(model)
        chunk_length = int(
            transcribe_kwargs.get("chunk_length")
            or getattr(getattr(getattr(model, "model", None), "feature_extractor", None), "chunk_length", 30)
            or 30
        )

        if speech_timestamps is not None:
            raw_units = _resolve_units(speech_timestamps, units)
            if raw_units == "samples" and in_sr != SAMPLE_RATE:
                scale = float(SAMPLE_RATE) / float(in_sr)
                ts_16k = [
                    {**dict(ts), "start": round(int(ts["start"]) * scale), "end": round(int(ts["end"]) * scale)}
                    for ts in speech_timestamps
                ]
            else:
                ts_16k = [dict(ts) for ts in speech_timestamps]
            res = self.filter_speech_timestamps(
                wav_16k, ts_16k, sample_rate=SAMPLE_RATE, units=raw_units, return_details=True
            )
            assert isinstance(res, WhisperFilterResult)
            kept = res.kept_timestamps
            kept_units = raw_units
        elif clip_timestamps is not None:
            parsed_clips = _parse_clip_timestamps(clip_timestamps, duration_s)
            res = self.filter_speech_timestamps(
                wav_16k, parsed_clips, sample_rate=SAMPLE_RATE, units="seconds", return_details=True
            )
            assert isinstance(res, WhisperFilterResult)
            kept = res.kept_timestamps
            kept_units = "seconds"
        elif vad_filter:
            eff_vad_params = _batched_vad_options(vad_parameters, chunk_length) if is_batched else vad_parameters
            res = self.filter_speech_timestamps(
                wav_16k, None, sample_rate=SAMPLE_RATE, vad_options=eff_vad_params, return_details=True
            )
            assert isinstance(res, WhisperFilterResult)
            kept = res.kept_timestamps
            kept_units = "samples"
        else:
            whole = [{"start": 0, "end": n_16k}] if n_16k else []
            res = self.filter_speech_timestamps(
                wav_16k, whole, sample_rate=SAMPLE_RATE, units="samples", return_details=True
            )
            assert isinstance(res, WhisperFilterResult)
            kept = res.kept_timestamps
            kept_units = "samples"

        if not kept:
            info = SimpleNamespace(
                language=transcribe_kwargs.get("language") or "en",
                language_probability=1.0,
                duration=duration_s,
                duration_after_vad=0.0,
                transcription_options=None,
                vad_options=vad_parameters,
                all_language_probs=None,
            )
            return [], info

        if is_batched:
            sec_clips_raw = self.to_clip_timestamps(
                kept, input_units=kept_units, sample_rate=SAMPLE_RATE, output_format="batched"
            )
            assert isinstance(sec_clips_raw, list)
            sec_clips = _split_long_sec_clips(sec_clips_raw, float(chunk_length))
            if not sec_clips:
                info = SimpleNamespace(
                    language=transcribe_kwargs.get("language") or "en",
                    language_probability=1.0,
                    duration=duration_s,
                    duration_after_vad=0.0,
                    transcription_options=None,
                    vad_options=vad_parameters,
                    all_language_probs=None,
                )
                return [], info
            return model.transcribe(wav_16k, vad_filter=False, clip_timestamps=sec_clips, **transcribe_kwargs)

        # Standard WhisperModel: collect kept 16 kHz chunks + restore exact original timestamps & info.duration
        sample_chunks = [
            {
                "start": _to_sample_span(ts, kept_units, SAMPLE_RATE, n_16k)[0],
                "end": _to_sample_span(ts, kept_units, SAMPLE_RATE, n_16k)[1],
            }
            for ts in kept
        ]
        concat_wav = self.collect_audio(wav_16k, sample_chunks, sample_rate=SAMPLE_RATE, units="samples")
        segments, info = model.transcribe(concat_wav, vad_filter=False, **transcribe_kwargs)
        duration_after_vad = float(len(concat_wav)) / float(SAMPLE_RATE)
        if hasattr(info, "_replace") and hasattr(info, "duration"):
            upd: dict[str, Any] = {"duration": duration_s}
            if hasattr(info, "duration_after_vad"):
                upd["duration_after_vad"] = duration_after_vad
            info = info._replace(**upd)
        elif is_dataclass(info) and hasattr(info, "duration"):
            upd = {"duration": duration_s}
            if hasattr(info, "duration_after_vad"):
                upd["duration_after_vad"] = duration_after_vad
            info = replace(info, **upd)
        elif hasattr(info, "duration"):
            with contextlib.suppress(AttributeError, TypeError):
                info.duration = duration_s
                if hasattr(info, "duration_after_vad"):
                    info.duration_after_vad = duration_after_vad
        try:
            from faster_whisper.transcribe import restore_speech_timestamps

            restored = restore_speech_timestamps(segments, sample_chunks, SAMPLE_RATE)
        except ImportError:
            restored = segments
        return restored, info


def filter_speech_timestamps(
    audio: Any,
    speech_timestamps: Sequence[Mapping[str, Any]] | None = None,
    *,
    filter: VocalCuesWhisperFilter | None = None,
    model_path: str | Path | None = None,
    backend: BackendMode = "auto",
    sample_rate: int = SAMPLE_RATE,
    units: TimestampUnits = "auto",
    vad_options: Any = None,
    return_details: bool = False,
    **filter_kwargs: Any,
) -> list[dict[str, Any]] | WhisperFilterResult:
    """One-line helper dropping non-speech/music/alert segments before Whisper decodes them."""
    if filter is not None:
        if model_path is not None or backend != "auto" or filter_kwargs:
            raise ValueError(
                "Pass either an existing `filter` instance OR `model_path`/`backend`/threshold kwargs, not both."
            )
        flt = filter
    else:
        flt = VocalCuesWhisperFilter(model_path=model_path, backend=backend, **filter_kwargs)
    return flt.filter_speech_timestamps(
        audio,
        speech_timestamps,
        sample_rate=sample_rate,
        units=units,
        vad_options=vad_options,
        return_details=return_details,
    )
