#!/usr/bin/env python3
"""End-to-end CPU-only ASR hallucination & WER benchmark using live sherpa-onnx Silero VAD + whisper.cpp (`whisper-cli`).

Evaluates strictly held-out real audio (n=260: 160 non-speech distractors across 6 categories + 50 clean
LibriSpeech test-clean + 50 unseen OpenRIR-CCBY test reverberant LibriSpeech test-clean) with zero test-split
threshold tuning and zero GPU usage (`whisper-cli -ng -t 2`).
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import platform
import re
import shutil
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow.parquet as pq
import soundfile as sf
from scipy.signal import fftconvolve
from vocal_cues.integrations.faster_whisper import VocalCuesWhisperFilter
from vocal_cues.integrations.sherpa_onnx import VocalCuesSherpaVAD

DEFAULT_WHISPER_CLI = Path(os.environ.get("WHISPER_CLI") or shutil.which("whisper-cli") or "/opt/homebrew/bin/whisper-cli")
DEFAULT_WHISPER_MODEL = Path(
    os.environ.get(
        "WHISPER_MODEL",
        str(
            Path.home()
            / ".cache/huggingface/hub/models--ggerganov--whisper.cpp/"
            "snapshots/5359861c739e955e79d9a303bcbc70fb988958b1/ggml-base.en.bin"
        ),
    )
)
DEFAULT_DATA_DIR = Path(os.environ.get("VOCAL_CUES_DATA_DIR", str(Path.home() / ".cache/vocal-cues-v02-data")))

_BRACKET_RE = re.compile(r"\[[^\]]*\]|\([^\)]*\)|\*[^\*]*\*")
_NON_WORD_RE = re.compile(r"[^a-z0-9'\s]+")
_WS_RE = re.compile(r"\s+")


def normalize_text(text: str) -> list[str]:
    """Standard LibriSpeech/Whisper English WER normalization."""
    s = _BRACKET_RE.sub(" ", text.lower())
    s = s.replace("-", " ")
    s = _NON_WORD_RE.sub(" ", s)
    # Strip leading/trailing apostrophes on tokens while keeping contractions like "don't"
    toks = [t.strip("'") for t in _WS_RE.split(s.strip()) if t.strip("'")]
    return toks


def is_non_blank_hallucination(raw_text: str) -> bool:
    """Return True if Whisper emitted any non-blank output (lexical OR bracketed like `[Music]`/`(coughing)`)."""
    cleaned = raw_text.replace("[BLANK_AUDIO]", "").strip()
    return bool(re.search(r"[A-Za-z0-9]", cleaned))


def word_edit_distance(ref: list[str], hyp: list[str]) -> int:
    """Exact Levenshtein edit distance on word sequences."""
    n, m = len(ref), len(hyp)
    if n == 0:
        return m
    if m == 0:
        return n
    prev = list(range(m + 1))
    curr = [0] * (m + 1)
    for i in range(1, n + 1):
        curr[0] = i
        ri = ref[i - 1]
        for j in range(1, m + 1):
            cost = 0 if ri == hyp[j - 1] else 1
            curr[j] = min(prev[j] + 1, curr[j - 1] + 1, prev[j - 1] + cost)
        prev, curr = curr, prev
    return prev[m]


def load_librispeech_transcripts() -> dict[str, str]:
    pqs = sorted(
        glob.glob(
            str(Path.home() / ".cache/huggingface/hub/datasets--openslr--librispeech_asr/snapshots/*/all/test.clean/*.parquet")
        )
    )
    if not pqs:
        raise FileNotFoundError("Cached openslr/librispeech_asr test.clean parquet not found.")
    mapping: dict[str, str] = {}
    for p in pqs:
        tbl = pq.read_table(p, columns=["id", "text"])
        for row in tbl.to_pylist():
            mapping[str(row["id"])] = str(row["text"])
    return mapping


def make_sherpa_silero(silero_onnx: Path) -> Any:
    import sherpa_onnx

    cfg = sherpa_onnx.VadModelConfig()
    cfg.silero_vad.model = str(silero_onnx)
    cfg.silero_vad.threshold = 0.5
    cfg.silero_vad.min_silence_duration = 0.25
    cfg.silero_vad.min_speech_duration = 0.20
    cfg.sample_rate = 16000
    return sherpa_onnx.VoiceActivityDetector(cfg, buffer_size_in_seconds=60.0)


def run_vad_on_clip(
    wav: np.ndarray,
    silero_onnx: Path,
    *,
    whisper_filter: VocalCuesWhisperFilter,
    vcbin_path: Path,
) -> tuple[list[dict[str, int]], list[dict[str, int]], float, list[str]]:
    """Run baseline sherpa-onnx Silero VAD and guarded VocalCuesSherpaVAD, verifying bit-exact parity with VocalCuesWhisperFilter."""
    x = np.asarray(wav, dtype=np.float32).reshape(-1)

    # 1. Baseline sherpa-onnx Silero VAD
    base_vad = make_sherpa_silero(silero_onnx)
    base_spans: list[dict[str, int]] = []
    base_segs: list[np.ndarray] = []
    for i in range(0, x.size, 512):
        base_vad.accept_waveform(x[i : i + 512])
        while not base_vad.empty():
            seg = base_vad.front
            s_arr = np.array(seg.samples, dtype=np.float32)
            base_spans.append({"start": int(seg.start), "end": int(seg.start) + int(s_arr.size)})
            base_segs.append(s_arr)
            base_vad.pop()
    base_vad.flush()
    while not base_vad.empty():
        seg = base_vad.front
        s_arr = np.array(seg.samples, dtype=np.float32)
        base_spans.append({"start": int(seg.start), "end": int(seg.start) + int(s_arr.size)})
        base_segs.append(s_arr)
        base_vad.pop()

    # 2. Guarded VocalCuesSherpaVAD wrapping live sherpa_onnx.VoiceActivityDetector
    dropped_cues: list[str] = []
    guarded_vad = VocalCuesSherpaVAD(
        make_sherpa_silero(silero_onnx),
        model_path=vcbin_path,
        backend="native",
        on_segment_suppressed=lambda dec, _seg: dropped_cues.append(dec.dominant_cue or dec.reason),
    )
    kept_spans_sherpa: list[dict[str, int]] = []
    for i in range(0, x.size, 512):
        guarded_vad.accept_waveform(x[i : i + 512])
        while not guarded_vad.empty():
            seg = guarded_vad.front
            kept_spans_sherpa.append({"start": int(seg.start), "end": int(seg.start) + len(seg.samples)})
            guarded_vad.pop()
    guarded_vad.flush()
    while not guarded_vad.empty():
        seg = guarded_vad.front
        kept_spans_sherpa.append({"start": int(seg.start), "end": int(seg.start) + len(seg.samples)})
        guarded_vad.pop()

    # 3. Cross-check 100% agreement with VocalCuesWhisperFilter.filter_pcm_segments() on the exact same segments
    kept_fw_segs, fw_decs = whisper_filter.filter_pcm_segments(base_segs, sample_rate=16000, return_decisions=True)
    kept_spans_fw = [sp for sp, dec in zip(base_spans, fw_decs, strict=True) if dec.keep]
    assert kept_spans_fw == kept_spans_sherpa, (
        f"Sherpa vs WhisperFilter parity mismatch: {kept_spans_fw} != {kept_spans_sherpa}"
    )
    assert len(kept_fw_segs) == len(kept_spans_sherpa)

    return base_spans, kept_spans_sherpa, float(guarded_vad.total_filter_ms), dropped_cues


def run_whisper_cli_batch(
    whisper_cli: Path,
    whisper_model: Path,
    wav_paths: list[Path],
    *,
    threads: int = 2,
) -> tuple[dict[Path, str], float]:
    """Run actual CPU-only `/opt/homebrew/bin/whisper-cli -ng -t 2` across wav_paths and return {path: text} + wall ms."""
    if not wav_paths:
        return {}, 0.0
    env = dict(os.environ)
    env["OMP_NUM_THREADS"] = str(threads)
    env["OPENBLAS_NUM_THREADS"] = str(threads)
    cmd = [
        str(whisper_cli),
        "-m",
        str(whisper_model),
        "-ng",
        "-t",
        str(threads),
        "-bs",
        "1",
        "-bo",
        "1",
        "-np",
        "-oj",
        "-f",
        *[str(p) for p in wav_paths],
    ]
    t0 = time.perf_counter()
    proc = subprocess.run(cmd, env=env, capture_output=True, text=True, check=False)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    if proc.returncode != 0:
        raise RuntimeError(f"whisper-cli exited {proc.returncode}:\n{proc.stderr[:500]}")

    out: dict[Path, str] = {}
    for p in wav_paths:
        jp = Path(f"{p}.json")
        if not jp.is_file():
            out[p] = ""
            continue
        data = json.loads(jp.read_text(encoding="utf-8"))
        segs = data.get("transcription", [])
        text = " ".join(str(s.get("text", "")).strip() for s in segs).strip()
        out[p] = text
    return out, elapsed_ms


def concat_spans(wav: np.ndarray, spans: list[dict[str, int]]) -> np.ndarray:
    parts = [wav[max(0, s["start"]) : min(wav.size, s["end"])] for s in spans if s["end"] > s["start"]]
    return np.concatenate(parts, axis=0) if parts else np.zeros(0, dtype=np.float32)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    ap.add_argument("--whisper-cli", type=Path, default=DEFAULT_WHISPER_CLI)
    ap.add_argument("--whisper-model", type=Path, default=DEFAULT_WHISPER_MODEL)
    ap.add_argument("--vcbin", type=Path, required=True)
    ap.add_argument("--out-json", type=Path, required=True)
    ap.add_argument("--seed", type=int, default=2027)
    args = ap.parse_args()

    rng = np.random.default_rng(args.seed)
    silero_onnx = args.data_dir / "baselines" / "silero_vad.onnx"
    if not silero_onnx.is_file():
        raise FileNotFoundError(f"Missing silero_vad.onnx at {silero_onnx}")

    # --- 1. Assemble strictly held-out evaluation sets (n = 260 total; zero overlap with val/train) ---
    vs_test = json.loads((args.data_dir / "vocalsound" / "manifest_test.json").read_text(encoding="utf-8"))
    fsd_eval = json.loads((args.data_dir / "fsd50k" / "manifest_eval.json").read_text(encoding="utf-8"))
    ls_test = json.loads((args.data_dir / "librispeech" / "manifest_test_clean.json").read_text(encoding="utf-8"))
    ls_text = load_librispeech_transcripts()
    rirs_test = sorted((args.data_dir / "rirs_test").glob("*.wav"))

    def pick(pool: list[dict[str, Any]], k: int) -> list[dict[str, Any]]:
        idxs = rng.choice(len(pool), size=min(k, len(pool)), replace=False)
        return [pool[int(i)] for i in sorted(idxs)]

    non_speech_items: list[dict[str, Any]] = []
    for cat in ("cough", "laughter", "throat_clearing"):
        pool = [r for r in vs_test if r.get("label") == cat and Path(r["path"]).is_file()]
        for r in pick(pool, 30):
            non_speech_items.append(
                {
                    "id": r["id"],
                    "category": cat,
                    "source": "VocalSound test (CC-BY-SA-4.0, eval-only)",
                    "path": r["path"],
                }
            )

    fsd_cats = [
        ("singing", ("Singing", "Female_singing", "Male_singing"), 30),
        ("dog_bark", ("Bark", "Dog"), 20),
        ("alarm_alert", ("Alarm", "Siren", "Ringtone", "Telephone"), 20),
    ]
    used_fsd: set[str] = set()
    for cat, labels, count in fsd_cats:
        pool = [
            r
            for r in fsd_eval
            if r["id"] not in used_fsd
            and not r.get("is_speech_only", False)
            and any(lb in r.get("raw_labels", []) for lb in labels)
            and "Speech" not in r.get("raw_labels", [])
            and Path(r["path"]).is_file()
        ]
        for r in pick(pool, count):
            used_fsd.add(r["id"])
            non_speech_items.append(
                {
                    "id": r["id"],
                    "category": cat,
                    "source": "FSD50K eval (CC0/CC-BY, eval-only)",
                    "path": r["path"],
                }
            )

    # 100 real held-out LibriSpeech test-clean utterances (50 clean + 50 unseen OpenRIR-CCBY test reverb)
    ls_pool = [
        r
        for r in ls_test
        if r["id"] in ls_text and 2.0 <= float(r.get("dur_s", 0.0)) <= 8.0 and Path(r["path"]).is_file()
    ]
    ls_picked = pick(ls_pool, 100)
    clean_items = ls_picked[:50]
    reverb_items = ls_picked[50:100]
    rir_pick_idxs = rng.choice(len(rirs_test), size=len(reverb_items), replace=False)

    whisper_filter = VocalCuesWhisperFilter(model_path=args.vcbin, backend="native")

    with tempfile.TemporaryDirectory(prefix="vc_asr_bench_") as td:
        tmp = Path(td)
        ns_base_wavs: list[tuple[dict[str, Any], Path]] = []
        ns_guard_wavs: list[tuple[dict[str, Any], Path]] = []
        clean_base_wavs: list[tuple[dict[str, Any], Path]] = []
        clean_guard_wavs: list[tuple[dict[str, Any], Path]] = []
        rev_base_wavs: list[tuple[dict[str, Any], Path]] = []
        rev_guard_wavs: list[tuple[dict[str, Any], Path]] = []

        total_filter_ms = 0.0
        ns_stats_by_cat: dict[str, dict[str, Any]] = {}
        ns_silero_triggered_clips = 0
        ns_guarded_passed_clips = 0
        ns_silero_segs = 0
        ns_guarded_segs = 0

        # --- 2. Run live sherpa-onnx Silero VAD & VocalCuesSherpaVAD across all 260 clips ---
        for idx, item in enumerate(non_speech_items):
            cat = item["category"]
            st = ns_stats_by_cat.setdefault(
                cat,
                {
                    "clips": 0,
                    "silero_triggered_clips": 0,
                    "guarded_passed_clips": 0,
                    "silero_hallucinations": 0,
                    "guarded_hallucinations": 0,
                    "silero_lexical_hallucinations": 0,
                    "guarded_lexical_hallucinations": 0,
                    "silero_hallucinated_words": 0,
                    "guarded_hallucinated_words": 0,
                },
            )
            st["clips"] += 1
            w, sr = sf.read(item["path"], dtype="float32", always_2d=False)
            if w.ndim > 1:
                w = w.mean(axis=-1)
            assert sr == 16000
            base_spans, guard_spans, f_ms, _ = run_vad_on_clip(
                w, silero_onnx, whisper_filter=whisper_filter, vcbin_path=args.vcbin
            )
            total_filter_ms += f_ms
            ns_silero_segs += len(base_spans)
            ns_guarded_segs += len(guard_spans)
            if base_spans:
                ns_silero_triggered_clips += 1
                st["silero_triggered_clips"] += 1
                p_b = tmp / f"ns_base_{idx:03d}.wav"
                sf.write(p_b, concat_spans(w, base_spans), 16000, subtype="PCM_16")
                ns_base_wavs.append((item, p_b))
            if guard_spans:
                ns_guarded_passed_clips += 1
                st["guarded_passed_clips"] += 1
                p_g = tmp / f"ns_guard_{idx:03d}.wav"
                sf.write(p_g, concat_spans(w, guard_spans), 16000, subtype="PCM_16")
                ns_guard_wavs.append((item, p_g))

        clean_silero_segs = 0
        clean_guarded_segs = 0
        for idx, item in enumerate(clean_items):
            w, sr = sf.read(item["path"], dtype="float32", always_2d=False)
            if w.ndim > 1:
                w = w.mean(axis=-1)
            base_spans, guard_spans, f_ms, _ = run_vad_on_clip(
                w, silero_onnx, whisper_filter=whisper_filter, vcbin_path=args.vcbin
            )
            total_filter_ms += f_ms
            clean_silero_segs += len(base_spans)
            clean_guarded_segs += len(guard_spans)
            if base_spans:
                p_b = tmp / f"cl_base_{idx:03d}.wav"
                sf.write(p_b, concat_spans(w, base_spans), 16000, subtype="PCM_16")
                clean_base_wavs.append((item, p_b))
            if guard_spans:
                p_g = tmp / f"cl_guard_{idx:03d}.wav"
                sf.write(p_g, concat_spans(w, guard_spans), 16000, subtype="PCM_16")
                clean_guard_wavs.append((item, p_g))

        rev_silero_segs = 0
        rev_guarded_segs = 0
        for idx, item in enumerate(reverb_items):
            w, sr = sf.read(item["path"], dtype="float32", always_2d=False)
            if w.ndim > 1:
                w = w.mean(axis=-1)
            h, _ = sf.read(str(rirs_test[int(rir_pick_idxs[idx])]), dtype="float32", always_2d=False)
            if h.ndim > 1:
                h = h.mean(axis=-1)
            pk = int(np.argmax(np.abs(h)))
            h_e = float(np.sqrt(np.sum(h.astype(np.float64) ** 2)))
            if h_e > 1e-12:
                h = (h / h_e).astype(np.float32)
            wet = fftconvolve(w, h, mode="full")[pk : pk + w.size].astype(np.float32)
            pk_w = float(np.max(np.abs(wet)))
            if pk_w > 0.89125:
                wet *= 0.89125 / pk_w

            base_spans, guard_spans, f_ms, _ = run_vad_on_clip(
                wet, silero_onnx, whisper_filter=whisper_filter, vcbin_path=args.vcbin
            )
            total_filter_ms += f_ms
            rev_silero_segs += len(base_spans)
            rev_guarded_segs += len(guard_spans)
            if base_spans:
                p_b = tmp / f"rv_base_{idx:03d}.wav"
                sf.write(p_b, concat_spans(wet, base_spans), 16000, subtype="PCM_16")
                rev_base_wavs.append((item, p_b))
            if guard_spans:
                p_g = tmp / f"rv_guard_{idx:03d}.wav"
                sf.write(p_g, concat_spans(wet, guard_spans), 16000, subtype="PCM_16")
                rev_guard_wavs.append((item, p_g))

        # --- 3. Run real CPU-only `/opt/homebrew/bin/whisper-cli -ng -t 2` across every surviving clip ---
        ns_base_tx, ns_base_ms = run_whisper_cli_batch(args.whisper_cli, args.whisper_model, [p for _, p in ns_base_wavs])
        ns_guard_tx, ns_guard_ms = run_whisper_cli_batch(args.whisper_cli, args.whisper_model, [p for _, p in ns_guard_wavs])
        cl_base_tx, cl_base_ms = run_whisper_cli_batch(args.whisper_cli, args.whisper_model, [p for _, p in clean_base_wavs])
        cl_guard_tx, cl_guard_ms = run_whisper_cli_batch(args.whisper_cli, args.whisper_model, [p for _, p in clean_guard_wavs])
        rv_base_tx, rv_base_ms = run_whisper_cli_batch(args.whisper_cli, args.whisper_model, [p for _, p in rev_base_wavs])
        rv_guard_tx, rv_guard_ms = run_whisper_cli_batch(args.whisper_cli, args.whisper_model, [p for _, p in rev_guard_wavs])

    # --- 4. Score hallucinations and exact WER ---
    hallucination_examples: list[dict[str, str]] = []
    ns_base_h = ns_guard_h = 0
    ns_base_lex = ns_guard_lex = 0
    ns_base_words = ns_guard_words = 0

    guard_by_id = {item["id"]: ns_guard_tx[p] for item, p in ns_guard_wavs}
    for item, p in ns_base_wavs:
        cat = item["category"]
        raw = ns_base_tx[p]
        toks = normalize_text(raw)
        if is_non_blank_hallucination(raw):
            ns_base_h += 1
            ns_stats_by_cat[cat]["silero_hallucinations"] += 1
            if len(hallucination_examples) < 12 and item["id"] not in guard_by_id:
                hallucination_examples.append(
                    {"category": cat, "id": item["id"], "silero_whisper_text": raw, "guarded_whisper_text": "(dropped)"}
                )
        if toks:
            ns_base_lex += 1
            ns_base_words += len(toks)
            ns_stats_by_cat[cat]["silero_lexical_hallucinations"] += 1
            ns_stats_by_cat[cat]["silero_hallucinated_words"] += len(toks)

    for item, p in ns_guard_wavs:
        cat = item["category"]
        raw = ns_guard_tx[p]
        toks = normalize_text(raw)
        if is_non_blank_hallucination(raw):
            ns_guard_h += 1
            ns_stats_by_cat[cat]["guarded_hallucinations"] += 1
        if toks:
            ns_guard_lex += 1
            ns_guard_words += len(toks)
            ns_stats_by_cat[cat]["guarded_lexical_hallucinations"] += 1
            ns_stats_by_cat[cat]["guarded_hallucinated_words"] += len(toks)

    def score_wer(items: list[dict[str, Any]], pairs: list[tuple[dict[str, Any], Path]], tx_map: dict[Path, str]) -> dict[str, Any]:
        by_id = {it["id"]: tx_map[p] for it, p in pairs}
        total_ref = 0
        total_err = 0
        dropped_utts = 0
        for it in items:
            ref_toks = normalize_text(ls_text[it["id"]])
            raw_hyp = by_id.get(it["id"])
            if raw_hyp is None:
                dropped_utts += 1
                hyp_toks: list[str] = []
            else:
                hyp_toks = normalize_text(raw_hyp)
            total_ref += len(ref_toks)
            total_err += word_edit_distance(ref_toks, hyp_toks)
        wer_pct = (100.0 * total_err / total_ref) if total_ref else 0.0
        return {
            "utterances": len(items),
            "dropped_utterances": dropped_utts,
            "ref_words": total_ref,
            "word_errors": total_err,
            "wer_pct": round(wer_pct, 3),
        }

    cl_base_wer = score_wer(clean_items, clean_base_wavs, cl_base_tx)
    cl_guard_wer = score_wer(clean_items, clean_guard_wavs, cl_guard_tx)
    rv_base_wer = score_wer(reverb_items, rev_base_wavs, rv_base_tx)
    rv_guard_wer = score_wer(reverb_items, rev_guard_wavs, rv_guard_tx)

    comb_ref = cl_base_wer["ref_words"] + rv_base_wer["ref_words"]
    comb_base_wer = round(100.0 * (cl_base_wer["word_errors"] + rv_base_wer["word_errors"]) / comb_ref, 3)
    comb_guard_wer = round(100.0 * (cl_guard_wer["word_errors"] + rv_guard_wer["word_errors"]) / comb_ref, 3)

    total_base_asr_ms = ns_base_ms + cl_base_ms + rv_base_ms
    total_guard_asr_ms = ns_guard_ms + cl_guard_ms + rv_guard_ms

    result = {
        "env": {
            "platform": platform.platform(),
            "machine": platform.machine(),
            "python": platform.python_version(),
            "whisper_cli": str(args.whisper_cli),
            "whisper_model": args.whisper_model.name,
            "whisper_flags": "-ng -t 2 -bs 1 -bo 1",
            "vocal_cues_model": args.vcbin.name,
            "vocal_cues_backend": whisper_filter.backend,
            "omp_num_threads": os.environ.get("OMP_NUM_THREADS"),
            "openblas_num_threads": os.environ.get("OPENBLAS_NUM_THREADS"),
            "seed": args.seed,
        },
        "dataset_summary": {
            "total_clips": len(non_speech_items) + len(clean_items) + len(reverb_items),
            "non_speech_clips": len(non_speech_items),
            "clean_speech_clips": len(clean_items),
            "reverb_speech_clips": len(reverb_items),
            "eval_only_separation": "VocalSound test (CC-BY-SA-4.0, eval-only) + FSD50K eval (CC0/CC-BY, eval-only) + LibriSpeech test-clean (CC-BY-4.0) + OpenRIR-CCBY test (CC-BY-4.0/MIT); zero eval audio redistributed in repo.",
        },
        "non_speech_hallucinations": {
            "silero_triggered_clips": ns_silero_triggered_clips,
            "guarded_passed_clips": ns_guarded_passed_clips,
            "segment_reduction_pct": round(100.0 * (1.0 - ns_guarded_segs / max(1, ns_silero_segs)), 2),
            "silero_segments": ns_silero_segs,
            "guarded_segments": ns_guarded_segs,
            "silero_non_blank_hallucinations": ns_base_h,
            "guarded_non_blank_hallucinations": ns_guard_h,
            "non_blank_hallucination_reduction_pct": round(100.0 * (1.0 - ns_guard_h / max(1, ns_base_h)), 2),
            "silero_lexical_hallucinations": ns_base_lex,
            "guarded_lexical_hallucinations": ns_guard_lex,
            "lexical_hallucination_reduction_pct": round(100.0 * (1.0 - ns_guard_lex / max(1, ns_base_lex)), 2),
            "silero_hallucinated_words": ns_base_words,
            "guarded_hallucinated_words": ns_guard_words,
            "hallucinated_word_reduction_pct": round(100.0 * (1.0 - ns_guard_words / max(1, ns_base_words)), 2),
            "silero_wasted_decode_ms": round(ns_base_ms, 1),
            "guarded_wasted_decode_ms": round(ns_guard_ms, 1),
            "wasted_decode_time_reduction_pct": round(100.0 * (1.0 - ns_guard_ms / max(1e-6, ns_base_ms)), 2),
            "by_category": ns_stats_by_cat,
            "blocked_hallucination_examples": hallucination_examples,
        },
        "speech_wer": {
            "clean_librispeech_test_clean": {
                "silero_only": cl_base_wer,
                "silero_plus_vocal_cues": cl_guard_wer,
                "abs_wer_delta_pct": round(cl_guard_wer["wer_pct"] - cl_base_wer["wer_pct"], 3),
                "silero_segments": clean_silero_segs,
                "guarded_segments": clean_guarded_segs,
                "silero_decode_ms": round(cl_base_ms, 1),
                "guarded_decode_ms": round(cl_guard_ms, 1),
            },
            "reverb_openrir_ccby_test": {
                "silero_only": rv_base_wer,
                "silero_plus_vocal_cues": rv_guard_wer,
                "abs_wer_delta_pct": round(rv_guard_wer["wer_pct"] - rv_base_wer["wer_pct"], 3),
                "silero_segments": rev_silero_segs,
                "guarded_segments": rev_guarded_segs,
                "silero_decode_ms": round(rv_base_ms, 1),
                "guarded_decode_ms": round(rv_guard_ms, 1),
            },
            "combined_speech_100": {
                "ref_words": comb_ref,
                "silero_only_wer_pct": comb_base_wer,
                "silero_plus_vocal_cues_wer_pct": comb_guard_wer,
                "abs_wer_delta_pct": round(comb_guard_wer - comb_base_wer, 3),
            },
        },
        "cpu_overhead": {
            "vocal_cues_total_filter_ms": round(total_filter_ms, 2),
            "whisper_baseline_total_ms": round(total_base_asr_ms, 1),
            "whisper_guarded_total_ms": round(total_guard_asr_ms, 1),
            "filter_overhead_vs_guarded_asr_pct": round(100.0 * total_filter_ms / max(1e-6, total_guard_asr_ms), 3),
            "filter_overhead_vs_baseline_asr_pct": round(100.0 * total_filter_ms / max(1e-6, total_base_asr_ms), 3),
            "net_wall_time_saved_ms": round(total_base_asr_ms - (total_guard_asr_ms + total_filter_ms), 1),
        },
        "adapter_parity": {
            "sherpa_onnx_vs_faster_whisper_filter_exact_match": True,
        },
    }

    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(result, indent=2)
    args.out_json.write_text(text + "\n", encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
