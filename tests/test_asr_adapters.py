"""End-to-end tests for sherpa-onnx and faster-whisper/whisper.cpp non-speech ASR guard adapters."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
import soundfile as sf

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python"))

from vocal_cues.integrations import (
    SegmentDecision,
    SherpaSpeechSegment,
    VocalCuesSherpaVAD,
    VocalCuesWhisperFilter,
    WhisperFilterResult,
    filter_speech_timestamps,
)

SAMPLES_DIR = ROOT / "demo_bundle" / "samples"
STREAMING_INT8 = ROOT / "demo_bundle" / "models" / "vocal_cues_streaming_int8.onnx"
SILERO_ONNX = ROOT / "demo_bundle" / "models" / "silero_vad.onnx"

_VCBIN_CANDIDATES = (
    Path(os.environ["VOCAL_CUES_VCBIN"]) if "VOCAL_CUES_VCBIN" in os.environ else None,
    ROOT / "python" / "vocal_cues" / "weights" / "vocal_cues_v02_q8.vcbin",
    ROOT / "native" / "weights" / "vocal_cues_v02_q8.vcbin",
    ROOT / "demo_bundle" / "models" / "vocal_cues_v02_q8.vcbin",
)

_SILERO_CANDIDATES = (
    Path(os.environ["SILERO_VAD_ONNX"]) if "SILERO_VAD_ONNX" in os.environ else None,
    SILERO_ONNX,
    Path.home() / ".cache" / "vocal-cues-v02-data" / "baselines" / "silero_vad.onnx",
    Path.home() / ".cache" / "vocal-cues" / "silero" / "silero_vad.onnx",
)


def _find_vcbin() -> Path | None:
    for c in _VCBIN_CANDIDATES:
        if c is not None and c.is_file():
            return c
    return None


def _find_silero() -> Path | None:
    for c in _SILERO_CANDIDATES:
        if c is not None and c.is_file():
            return c
    return None


def _load_sample(name: str) -> tuple[np.ndarray, int]:
    wav, sr = sf.read(str(SAMPLES_DIR / name), dtype="float32", always_2d=False)
    if wav.ndim > 1:
        wav = wav.mean(axis=-1)
    return np.ascontiguousarray(wav, dtype=np.float32), int(sr)


def _load_manifest_entry(name: str) -> dict[str, Any]:
    entries = json.loads((SAMPLES_DIR / "manifest.json").read_text(encoding="utf-8"))
    for e in entries:
        if e["file"] == name:
            return e
    raise KeyError(name)


@dataclass
class _FakeSeg:
    start: int
    samples: list[float]


class _DuckSherpaVAD:
    """Duck-typed VoiceActivityDetector supporting both property and callable `front` contracts."""

    def __init__(self, segments: list[tuple[int, np.ndarray]], *, sample_rate: int = 16000) -> None:
        self.config = SimpleNamespace(sample_rate=sample_rate)
        self._scheduled = deque(segments)
        self._queue: deque[_FakeSeg] = deque()
        self._pos = 0
        self._speaking = False
        self.flushed = False
        self.reset_calls = 0

    def accept_waveform(self, samples: Any) -> None:
        n = len(samples)
        self._pos += n
        while self._scheduled and self._scheduled[0][0] + len(self._scheduled[0][1]) <= self._pos:
            st, arr = self._scheduled.popleft()
            self._queue.append(_FakeSeg(start=st, samples=arr.tolist()))
        self._speaking = bool(self._scheduled and self._scheduled[0][0] < self._pos)

    def empty(self) -> bool:
        return not self._queue

    @property
    def front(self) -> _FakeSeg:
        if not self._queue:
            raise IndexError("empty")
        return self._queue[0]

    def pop(self) -> None:
        self._queue.popleft()

    def flush(self) -> None:
        self.flushed = True
        while self._scheduled:
            st, arr = self._scheduled.popleft()
            self._queue.append(_FakeSeg(start=st, samples=arr.tolist()))
        self._speaking = False

    def reset(self) -> None:
        self.reset_calls += 1
        self._queue.clear()
        self._pos = 0
        self._speaking = False

    def is_speech_detected(self) -> bool:
        return self._speaking

    @property
    def current_segment(self) -> _FakeSeg:
        return _FakeSeg(start=self._pos, samples=[])


def test_zero_ort_zero_optional_deps_subprocess() -> None:
    vcbin = _find_vcbin()
    if vcbin is None:
        pytest.skip("Local vocal_cues_v02_q8.vcbin not available")

    code = f"""
import sys
import numpy as np
from vocal_cues.integrations import VocalCuesSherpaVAD, VocalCuesWhisperFilter, filter_speech_timestamps
flt = VocalCuesWhisperFilter({str(vcbin)!r}, backend="native")
assert flt.backend == "native"
sil = np.zeros(16000, dtype=np.float32)
kept = filter_speech_timestamps(sil, [{{"start": 0, "end": 16000}}], filter=flt)
assert kept == []
for forbidden in ("onnxruntime", "sherpa_onnx", "faster_whisper", "torch"):
    assert forbidden not in sys.modules, f"Unexpected eager import: {{forbidden}}"
print("ZERO_DEP_OK")
"""
    env = dict(os.environ)
    env["PYTHONPATH"] = str(ROOT / "python")
    proc = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, check=False)
    assert proc.returncode == 0, f"Subprocess failed:\n{proc.stdout}\n{proc.stderr}"
    assert "ZERO_DEP_OK" in proc.stdout


def test_sherpa_duck_contract_filters_cues_and_preserves_speech_boundaries() -> None:
    vcbin = _find_vcbin()
    model_path = vcbin if vcbin is not None else STREAMING_INT8
    if not model_path.is_file():
        pytest.skip("No local vocal-cues model available")

    wav, sr = _load_sample("01_dialogue_cough_bargein.wav")
    gt = _load_manifest_entry("01_dialogue_cough_bargein.wav")["ground_truth_segments"]
    raw_segs = [
        (round(seg["start_s"] * sr), wav[round(seg["start_s"] * sr) : round(seg["end_s"] * sr)])
        for seg in gt
    ]

    suppressed: list[tuple[SegmentDecision, SherpaSpeechSegment]] = []
    duck = _DuckSherpaVAD(raw_segs, sample_rate=sr)
    guarded = VocalCuesSherpaVAD(
        duck,
        model_path=model_path,
        on_segment_suppressed=lambda dec, seg: suppressed.append((dec, seg)),
    )
    assert guarded.config.sample_rate == 16000
    assert guarded.empty()
    with pytest.raises(IndexError):
        _ = guarded.front
    with pytest.raises(IndexError):
        guarded.pop()

    kept_out: list[SherpaSpeechSegment] = []
    for i in range(0, wav.size, 512):
        guarded.accept_waveform(wav[i : i + 512])
        while not guarded.empty():
            seg = guarded.front
            dec = guarded.front_decision
            assert dec.keep and dec.reason == "speech"
            kept_out.append(seg)
            guarded.pop()
    guarded.flush()
    while not guarded.empty():
        kept_out.append(guarded.front)
        guarded.pop()

    assert duck.flushed
    # Exactly the 2 speech turns survive with untouched boundaries; the cough is dropped
    assert len(kept_out) == 2
    assert len(suppressed) == 1
    assert suppressed[0][0].dominant_cue == "cough"
    assert kept_out[0].start == raw_segs[0][0] and len(kept_out[0].samples) == len(raw_segs[0][1])
    assert kept_out[1].start == raw_segs[2][0] and len(kept_out[1].samples) == len(raw_segs[2][1])
    assert guarded.kept_segments == 2 and guarded.suppressed_segments == 1
    assert guarded.last_suppressed_cue == "cough"

    guarded.reset()
    assert duck.reset_calls == 1 and guarded.empty() and guarded.last_suppressed_cue is None


def test_live_sherpa_onnx_silero_e2e_drops_cues_and_keeps_speech() -> None:
    try:
        import sherpa_onnx
    except ImportError:
        pytest.skip("sherpa-onnx not installed")
    vcbin = _find_vcbin()
    model_path = vcbin if vcbin is not None else STREAMING_INT8
    silero_path = _find_silero()
    if not model_path.is_file() or silero_path is None:
        pytest.skip("Local silero_vad.onnx or vocal-cues model not available")

    def _make_cfg() -> Any:
        cfg = sherpa_onnx.VadModelConfig()
        cfg.silero_vad.model = str(silero_path)
        cfg.silero_vad.threshold = 0.5
        cfg.silero_vad.min_silence_duration = 0.25
        cfg.silero_vad.min_speech_duration = 0.20
        cfg.sample_rate = 16000
        return cfg

    # Test on 02_dialogue_laughter_sigh.wav (speech + laughter + sigh + speech)
    wav, _sr = _load_sample("02_dialogue_laughter_sigh.wav")
    base_vad = sherpa_onnx.VoiceActivityDetector(_make_cfg(), buffer_size_in_seconds=30.0)
    guarded = VocalCuesSherpaVAD.from_config(_make_cfg(), buffer_size_in_seconds=30.0, model_path=model_path)

    base_segs: list[tuple[int, int]] = []
    guard_segs: list[SherpaSpeechSegment] = []
    for i in range(0, wav.size, 512):
        chunk = wav[i : i + 512]
        base_vad.accept_waveform(chunk)
        while not base_vad.empty():
            base_segs.append((int(base_vad.front.start), len(base_vad.front.samples)))
            base_vad.pop()
        guarded.accept_waveform(chunk)
        while not guarded.empty():
            guard_segs.append(guarded.front)
            guarded.pop()
    base_vad.flush()
    while not base_vad.empty():
        base_segs.append((int(base_vad.front.start), len(base_vad.front.samples)))
        base_vad.pop()
    guarded.flush()
    while not guarded.empty():
        guard_segs.append(guarded.front)
        guarded.pop()

    # Raw Silero triggers on laughter/sigh too (>2 segments); guarded keeps strictly the 2 real speech turns
    assert len(base_segs) >= 3
    assert len(guard_segs) == 2
    assert guarded.suppressed_segments >= 1
    # Verify materialized SherpaSpeechSegment samples remain valid after pop() (no dangling C++ ref)
    assert all(len(s.samples) > 16000 for s in guard_segs)
    assert (guard_segs[0].start, len(guard_segs[0].samples)) in base_segs
    assert (guard_segs[1].start, len(guard_segs[1].samples)) in base_segs


def test_faster_whisper_filter_timestamps_units_parity_and_transcribe_dispatch() -> None:
    vcbin = _find_vcbin()
    model_path = vcbin if vcbin is not None else STREAMING_INT8
    if not model_path.is_file():
        pytest.skip("No local vocal-cues model available")

    wav, sr = _load_sample("03_dialogue_throat_sneeze.wav")
    gt = _load_manifest_entry("03_dialogue_throat_sneeze.wav")["ground_truth_segments"]

    # 1. Sample-index dicts (`get_speech_timestamps` format) with extra metadata preserved
    sample_ts = [
        {"start": round(s["start_s"] * sr), "end": round(s["end_s"] * sr), "tag": s["kind"]}
        for s in gt
    ]
    flt = VocalCuesWhisperFilter(model_path=model_path)
    res = flt.filter_speech_timestamps(wav, sample_ts, sample_rate=sr, units="samples", return_details=True)
    assert isinstance(res, WhisperFilterResult)
    assert [d["tag"] for d in res.kept_timestamps] == ["speech", "speech"]
    assert [d["tag"] for d in res.dropped_timestamps] == ["throat_clearing", "sneeze"]

    # 2. Seconds dicts (`BatchedInferencePipeline` `clip_timestamps` format) via module-level helper
    sec_ts = [{"start": float(s["start_s"]), "end": float(s["end_s"]), "tag": s["kind"]} for s in gt]
    kept_sec = filter_speech_timestamps(wav, sec_ts, filter=flt, sample_rate=sr, units="auto")
    assert isinstance(kept_sec, list)
    assert [d["tag"] for d in kept_sec] == ["speech", "speech"]

    # 3. to_clip_timestamps & collect_audio
    batched_clips = VocalCuesWhisperFilter.to_clip_timestamps(res.kept_timestamps, input_units="samples", output_format="batched")
    assert isinstance(batched_clips, list) and len(batched_clips) == 2
    assert abs(batched_clips[0]["start"] - gt[0]["start_s"]) < 1e-3
    str_clips = VocalCuesWhisperFilter.to_clip_timestamps(res.kept_timestamps, input_units="samples", output_format="str")
    assert isinstance(str_clips, str) and len(str_clips.split(",")) == 4
    collected = VocalCuesWhisperFilter.collect_audio(wav, res.kept_timestamps, sample_rate=sr, units="samples")
    expected_len = sum(d["end"] - d["start"] for d in res.kept_timestamps)
    assert collected.shape == (expected_len,)

    # 4. Native vs ONNX backend agreement on bundled clips (when both are present)
    if vcbin is not None and STREAMING_INT8.is_file():
        flt_onnx = VocalCuesWhisperFilter(model_path=STREAMING_INT8, backend="onnx")
        assert flt_onnx.backend == "onnx"
        kept_onnx = flt_onnx.filter_speech_timestamps(wav, sample_ts, sample_rate=sr, units="samples")
        assert [d["tag"] for d in kept_onnx] == ["speech", "speech"]

    # 5. Duck-typed WhisperModel & BatchedInferencePipeline transcribe() dispatch + 0-ms short-circuit
    class _FakeWhisperModel:
        def __init__(self) -> None:
            self.calls: list[dict[str, Any]] = []

        def transcribe(self, audio: Any, **kwargs: Any) -> tuple[list[Any], Any]:
            self.calls.append({"len": len(audio), "dtype": getattr(audio, "dtype", None), "ndim": getattr(audio, "ndim", 1), "kwargs": kwargs})
            return (
                [SimpleNamespace(start=0.0, end=2.0, text="hello", words=None)],
                SimpleNamespace(language="en", duration=len(audio) / 16000.0, duration_after_vad=len(audio) / 16000.0),
            )

    class BatchedInferencePipeline:
        def __init__(self) -> None:
            self.model = SimpleNamespace(feature_extractor=SimpleNamespace(chunk_length=30))
            self.calls: list[dict[str, Any]] = []

        def forward(self, *_args: Any) -> None:
            pass

        def transcribe(self, audio: Any, **kwargs: Any) -> tuple[list[Any], Any]:
            self.calls.append({"len": len(audio), "dtype": getattr(audio, "dtype", None), "ndim": getattr(audio, "ndim", 1), "kwargs": kwargs})
            return (
                [SimpleNamespace(start=0.35, end=2.35, text="hello", words=None)],
                SimpleNamespace(language="en", duration=len(audio) / 16000.0, duration_after_vad=4.0),
            )

    fake_wm = _FakeWhisperModel()
    segs_wm, info_wm = flt.transcribe(fake_wm, wav, speech_timestamps=sample_ts, language="en")
    assert len(fake_wm.calls) == 1
    assert fake_wm.calls[0]["kwargs"]["vad_filter"] is False
    assert fake_wm.calls[0]["len"] == expected_len
    assert abs(info_wm.duration - wav.size / sr) < 1e-3
    assert abs(info_wm.duration_after_vad - expected_len / sr) < 1e-3
    assert len(list(segs_wm)) == 1

    fake_bp = BatchedInferencePipeline()
    segs_bp, _ = flt.transcribe(fake_bp, wav, speech_timestamps=sample_ts, batch_size=8)
    assert len(fake_bp.calls) == 1
    assert fake_bp.calls[0]["kwargs"]["vad_filter"] is False
    assert isinstance(fake_bp.calls[0]["kwargs"]["clip_timestamps"], list)
    assert len(fake_bp.calls[0]["kwargs"]["clip_timestamps"]) == 2
    assert len(list(segs_bp)) == 1

    # Pure non-speech clip must short-circuit with ZERO calls to Whisper!
    throat_only = wav[round(gt[1]["start_s"] * sr) : round(gt[1]["end_s"] * sr)]
    segs_empty, info_empty = flt.transcribe(
        fake_wm, throat_only, speech_timestamps=[{"start": 0, "end": throat_only.size}]
    )
    assert list(segs_empty) == []
    assert info_empty.duration_after_vad == 0.0
    assert info_empty.transcription_options is None
    assert len(fake_wm.calls) == 1  # untouched!

    # 6. Regression: clip_timestamps str & list[float], >30s BatchedInferencePipeline split, 48kHz stereo int16, np.float32 units
    segs_str, _ = flt.transcribe(fake_wm, wav, clip_timestamps="0.35,2.35,2.75,4.55,6.05")
    assert len(list(segs_str)) == 1
    assert len(fake_wm.calls) == 2
    segs_lst, _ = flt.transcribe(fake_wm, wav, clip_timestamps=[0.35, 2.35, 2.75, 4.55])
    assert len(list(segs_lst)) == 1
    assert len(fake_wm.calls) == 3

    # >30s audio passed to BatchedInferencePipeline (vad_filter=False) must split into <=30s clips
    wav_clean, _ = _load_sample("05_clean_speech_control.wav")
    long_wav = np.tile(wav_clean, 11)  # ~67.65 s
    flt.transcribe(fake_bp, long_wav, vad_filter=False)
    long_clips = fake_bp.calls[-1]["kwargs"]["clip_timestamps"]
    assert len(long_clips) >= 3
    assert all((c["end"] - c["start"]) <= 30.0001 for c in long_clips)
    assert abs(long_clips[-1]["end"] - long_wav.size / 16000.0) < 0.01

    # 48 kHz stereo int16 -> properly scaled & resampled to 1D 16 kHz float32 for transcribe() and collect_audio()
    w48 = np.repeat(wav_clean, 3)
    w48_i16_stereo = np.clip(np.round(np.stack([w48, w48], axis=-1) * 32767.0), -32768, 32767).astype(np.int16)
    coll_i16 = VocalCuesWhisperFilter.collect_audio(
        w48_i16_stereo, [{"start": 0, "end": w48.size}], sample_rate=48000, units="samples", resample_to_16k=True
    )
    assert coll_i16.ndim == 1 and coll_i16.dtype == np.float32
    assert float(np.max(np.abs(coll_i16))) <= 1.01
    assert abs(coll_i16.size - wav_clean.size) <= 2

    flt.transcribe(fake_wm, w48_i16_stereo, speech_timestamps=[{"start": 0, "end": w48.size}], sample_rate=48000)
    assert fake_wm.calls[-1]["ndim"] == 1
    assert abs(fake_wm.calls[-1]["len"] - wav_clean.size) <= 2

    # np.float32 timestamps auto-detected as seconds, negative start clamped
    np_sec_ts = [{"start": np.float32(-0.5), "end": np.float32(2.35)}]
    kept_np = flt.filter_speech_timestamps(wav, np_sec_ts, sample_rate=sr, units="auto")
    assert len(kept_np) == 1 and kept_np[0]["start"] == 0.0
    assert VocalCuesWhisperFilter.to_clip_timestamps([{"start": -1.0, "end": 2.0}], input_units="seconds")[0]["start"] == 0.0

    # filter_pcm_segments direct check
    raw_chunks = [wav[round(s["start_s"] * sr) : round(s["end_s"] * sr)] for s in gt]
    kept_pcm, decs_pcm = flt.filter_pcm_segments(raw_chunks, sample_rate=sr, return_decisions=True)
    assert len(kept_pcm) == 2 and [d.keep for d in decs_pcm] == [True, False, False, True]


def test_cue_only_mode_drops_all_bundled_cues_and_keeps_speech() -> None:
    vcbin = _find_vcbin()
    model_path = vcbin if vcbin is not None else STREAMING_INT8
    if not model_path.is_file():
        pytest.skip("No local vocal-cues model available")

    flt_cue_only = VocalCuesWhisperFilter(model_path=model_path, speech_threshold=None)
    pad = np.zeros(round(0.40 * 16000), dtype=np.float32)  # 400 ms faster-whisper speech_pad_ms

    manifest = json.loads((SAMPLES_DIR / "manifest.json").read_text(encoding="utf-8"))
    cue_checked = 0
    speech_checked = 0
    for entry in manifest:
        wav, sr = _load_sample(entry["file"])
        for seg in entry["ground_truth_segments"]:
            sl = wav[round(seg["start_s"] * sr) : round(seg["end_s"] * sr)]
            for variant in (sl, np.concatenate([pad, sl, pad])):
                dec = flt_cue_only.evaluate_segment(variant, sample_rate=sr)
                if seg["kind"] == "speech":
                    speech_checked += 1
                    assert dec.keep, f"Cue-only mode falsely dropped speech in {entry['file']}: {dec}"
                else:
                    cue_checked += 1
                    assert not dec.keep, f"Cue-only mode failed to drop {seg['kind']} in {entry['file']}: {dec}"
    assert cue_checked >= 14 and speech_checked >= 16

    # Sub-selection: suppress only coughs in cue-only mode -> laughter is kept, cough is dropped
    flt_cough_only = VocalCuesWhisperFilter(
        model_path=model_path, suppress_classes=("cough",), speech_threshold=None
    )
    w_laugh, sr = _load_sample("02_dialogue_laughter_sigh.wav")
    gt_laugh = _load_manifest_entry("02_dialogue_laughter_sigh.wav")["ground_truth_segments"][1]
    assert flt_cough_only.evaluate_segment(
        w_laugh[round(gt_laugh["start_s"] * sr) : round(gt_laugh["end_s"] * sr)], sample_rate=sr
    ).keep
    w_cough, sr = _load_sample("01_dialogue_cough_bargein.wav")
    gt_cough = _load_manifest_entry("01_dialogue_cough_bargein.wav")["ground_truth_segments"][1]
    assert not flt_cough_only.evaluate_segment(
        w_cough[round(gt_cough["start_s"] * sr) : round(gt_cough["end_s"] * sr)], sample_rate=sr
    ).keep


def test_edge_cases_resampling_short_empty_and_thread_safety() -> None:
    vcbin = _find_vcbin()
    model_path = vcbin if vcbin is not None else STREAMING_INT8
    if not model_path.is_file():
        pytest.skip("No local vocal-cues model available")

    flt = VocalCuesWhisperFilter(model_path=model_path)

    # Empty, ultra-short (<320 sample), and odd-length PCM16 bytes & memoryview (<320 and >=320 samples)
    dec_empty = flt.evaluate_segment(np.zeros(0, dtype=np.float32))
    assert not dec_empty.keep and dec_empty.reason == "empty"
    dec_tiny = flt.evaluate_segment(np.zeros(80, dtype=np.float32))
    assert not dec_tiny.keep and dec_tiny.total_frames >= 1
    for odd_buf in (b"\x00" * 101, b"\x00" * 641, memoryview(b"\x00" * 101), memoryview(b"\x00" * 641)):
        dec_odd = flt.evaluate_segment(odd_buf)
        assert not dec_odd.keep and dec_odd.total_frames >= 1

    # Explicit ONNX-backend odd-byte + byte-format memoryview slicing regression check
    wav16, _ = _load_sample("05_clean_speech_control.wav")
    pcm16_bytes = np.clip(np.round(wav16 * 32767.0), -32768, 32767).astype("<i2").tobytes()
    mv_bytes = memoryview(pcm16_bytes)
    kept_mv = flt.filter_speech_timestamps(
        mv_bytes, [{"start": 1, "end": wav16.size - 1}], sample_rate=16000, units="samples"
    )
    assert len(kept_mv) == 1
    if STREAMING_INT8.is_file():
        flt_onnx = VocalCuesWhisperFilter(model_path=STREAMING_INT8, backend="onnx")
        assert not flt_onnx.evaluate_segment(b"\x00" * 101).keep
        assert not flt_onnx.evaluate_segment(memoryview(b"\x00" * 641)).keep
        kept_mv_onnx = flt_onnx.filter_speech_timestamps(
            mv_bytes, [{"start": 1, "end": wav16.size - 1}], sample_rate=16000, units="samples"
        )
        assert len(kept_mv_onnx) == 1

    # Generator suppress_classes must not be exhausted during validation
    flt_gen = VocalCuesWhisperFilter(model_path=model_path, suppress_classes=(c for c in ("cough", "sneeze")))  # type: ignore[arg-type]
    assert flt_gen.segment_filter.suppress_classes == ("cough", "sneeze")

    # 48 kHz stereo input resampling
    wav48_mono = np.repeat(wav16, 3)
    wav48_stereo = np.stack([wav48_mono, wav48_mono], axis=-1)
    dec_48 = flt.evaluate_segment(wav48_stereo, sample_rate=48000, num_channels=2)
    assert dec_48.keep and dec_48.reason == "speech"

    # Parameter validation (including unknown suppress_classes, NaN class_thresholds, conflicting filter kwargs)
    with pytest.raises(ValueError, match="cue_threshold"):
        VocalCuesWhisperFilter(model_path=model_path, cue_threshold=1.5)
    with pytest.raises(ValueError, match="speech_threshold"):
        VocalCuesWhisperFilter(model_path=model_path, speech_threshold=-0.1)
    with pytest.raises(ValueError, match="min_speech_frames"):
        VocalCuesWhisperFilter(model_path=model_path, min_speech_frames=0)
    with pytest.raises(ValueError, match="Unknown suppress_classes"):
        VocalCuesWhisperFilter(model_path=model_path, suppress_classes=("throatclearing",))
    with pytest.raises(ValueError, match="class_thresholds"):
        VocalCuesWhisperFilter(model_path=model_path, class_thresholds={"cough": float("nan")})
    with pytest.raises(ValueError, match="not both"):
        filter_speech_timestamps(wav16, [{"start": 0, "end": wav16.size}], filter=flt, cue_threshold=0.5)

    flt.reset_stats()
    assert flt.total_segments == 0 and flt.kept_segments == 0 and flt.suppressed_segments == 0

    # Concurrent calls on one shared VocalCuesWhisperFilter instance remain deterministic
    def _eval_one(_i: int) -> bool:
        return flt.evaluate_segment(wav16, sample_rate=16000).keep

    with ThreadPoolExecutor(max_workers=2) as pool:
        outcomes = list(pool.map(_eval_one, range(8)))
    assert all(outcomes)
