#!/usr/bin/env python3
"""Lock deterministic vocal-cues baselines:
1. Zencastr/laughter-detection (182 MiB FP16) published TSV + probs AP & NSV-FPR@90% recall.
2. Silero-VAD v5 ONNX false barge-in rate across all 3,591 speaker-disjoint VocalSound test clips.
3. Visual audit of 20 random active-envelope sliced clips + continuous spliced streams.
"""

from __future__ import annotations

import csv
import io
import json
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import onnxruntime as ort
import pyarrow.parquet as pq
import soundfile as sf
from scipy import signal

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python"))

from vocal_cues.slicer import render_slicer_audit_sheet, segment_active_envelope
from vocal_cues.taxonomy import VOCALSOUND_TO_CLASS

CACHE = Path.home() / ".cache" / "vocal-cues"
BENCH_DIR = ROOT / "bench"
BENCH_DIR.mkdir(parents=True, exist_ok=True)


def average_precision(y_true: np.ndarray, y_score: np.ndarray) -> float:
    y_t = np.asarray(y_true, dtype=np.float64)
    y_s = np.asarray(y_score, dtype=np.float64)
    n_pos = float(np.sum(y_t > 0.5))
    if n_pos <= 0:
        return 0.0
    order = np.argsort(-y_s, kind="mergesort")
    y_sorted = (y_t[order] > 0.5).astype(np.float64)
    tp = np.cumsum(y_sorted)
    prec = tp / np.arange(1, y_sorted.size + 1, dtype=np.float64)
    return float(np.sum(prec * y_sorted) / n_pos)


def nsv_fpr_at_recall(scores: np.ndarray, is_laugh: np.ndarray, is_nsv: np.ndarray, recall_target: float = 0.90) -> tuple[float, float]:
    laugh_scores = np.sort(scores[is_laugh > 0.5])
    if laugh_scores.size == 0 or np.sum(is_nsv > 0.5) == 0:
        return 0.0, 0.5
    # Threshold recovering >= recall_target of laughter clips
    idx = max(0, int(np.floor((1.0 - recall_target) * laugh_scores.size)))
    th = float(laugh_scores[idx])
    fpr = float(np.mean(scores[is_nsv > 0.5] >= th))
    return fpr, th


def eval_zencastr_published() -> dict:
    zdir = CACHE / "zencastr"
    out: dict[str, object] = {}

    for name, tsv_name, npy_name in [
        ("public_vocalsound", "public-vocalsound.clips.tsv", "public-vocalsound__laughter-v0.1-seed0.npy"),
        ("ami_eval_v1", "ami-eval-v1.clips.tsv", "ami-eval-v1__laughter-v0.1-seed0.npy"),
    ]:
        with open(zdir / tsv_name) as f:
            rows = list(csv.DictReader(f, delimiter="\t"))
        probs = np.load(zdir / npy_name)
        targets = np.array([float(r["target"]) for r in rows], dtype=np.float64)
        assert probs.shape[0] == targets.shape[0], f"{name}: {probs.shape} vs {targets.shape}"
        ap = average_precision(targets, probs)
        out[name] = {
            "n_clips": int(targets.size),
            "n_pos": int(np.sum(targets > 0.5)),
            "zencastr_seed0_ap": round(ap, 4),
        }

    with open(zdir / "fsd50k-panel.clips.tsv") as f:
        rows = list(csv.DictReader(f, delimiter="\t"))
    probs = np.load(zdir / "fsd50k-panel__laughter-v0.1-seed0.npy")
    is_l = np.array([float(r["laughter"]) for r in rows], dtype=np.float64)
    is_n = np.array([float(r["nsv"]) for r in rows], dtype=np.float64)
    ap_l = average_precision(is_l, probs)
    fpr_nsv, th90 = nsv_fpr_at_recall(probs, is_l, is_n, 0.90)
    out["fsd50k_panel"] = {
        "n_clips": int(probs.size),
        "n_laughter": int(np.sum(is_l > 0.5)),
        "n_nsv": int(np.sum(is_n > 0.5)),
        "zencastr_seed0_ap": round(ap_l, 4),
        "zencastr_seed0_nsv_fpr_at_90_recall": round(fpr_nsv, 4),
        "threshold_at_90_recall": round(th90, 4),
    }

    man = json.loads((zdir / "MANIFEST.json").read_text())
    rel_row = man.get("card_table", {}).get("rows", {}).get("**this release**: EAT + LoRA, teacher-trained", {})
    out["zencastr_published_15seed_mean"] = {
        k: {"value": round(v["value"], 4), "sd": round(v["spread"], 4)}
        for k, v in rel_row.items()
        if isinstance(v, dict) and "value" in v
    }
    return out


class SileroVadV5Onnx:
    """Exact Silero-VAD v5 ONNX runner (16 kHz, 512-sample chunks + 64-sample context)."""

    def __init__(self, onnx_path: Path) -> None:
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 1
        opts.inter_op_num_threads = 1
        self.sess = ort.InferenceSession(str(onnx_path), sess_options=opts, providers=["CPUExecutionProvider"])
        self.sr = np.array(16000, dtype=np.int64)

    def frame_probs(self, wav_16k: np.ndarray) -> np.ndarray:
        x = np.asarray(wav_16k, dtype=np.float32).reshape(-1)
        state = np.zeros((2, 1, 128), dtype=np.float32)
        ctx = np.zeros(64, dtype=np.float32)
        probs = []
        n = x.size
        for i in range(0, n, 512):
            chunk = x[i : i + 512]
            if chunk.size < 512:
                chunk = np.pad(chunk, (0, 512 - chunk.size))
            inp = np.concatenate([ctx, chunk])[None, :]
            out, state = self.sess.run(None, {"input": inp, "state": state, "sr": self.sr})
            probs.append(float(out[0, 0]))
            ctx = chunk[-64:]
        return np.array(probs, dtype=np.float32)


def decode_parquet_audio_16k(audio_cell) -> np.ndarray:
    if isinstance(audio_cell, dict):
        if audio_cell.get("bytes"):
            wav, sr = sf.read(io.BytesIO(audio_cell["bytes"]), dtype="float32", always_2d=False)
        elif audio_cell.get("array") is not None:
            wav = np.asarray(audio_cell["array"], dtype=np.float32)
            sr = int(audio_cell.get("sampling_rate", 16000))
        else:
            raise ValueError(f"Unsupported audio dict keys: {list(audio_cell.keys())}")
    else:
        wav, sr = sf.read(io.BytesIO(audio_cell), dtype="float32", always_2d=False)
    if wav.ndim > 1:
        wav = np.mean(wav, axis=-1)
    if sr != 16000:
        g = int(np.gcd(sr, 16000))
        wav = signal.resample_poly(wav, 16000 // g, sr // g).astype(np.float32)
    return wav.astype(np.float32)


def run_silero_and_slicer_audit() -> dict:
    pq_path = CACHE / "vocalsound_eval" / "test.parquet"
    tbl = pq.read_table(pq_path)
    cols = tbl.column_names
    print(f"VocalSound test.parquet: {tbl.num_rows} rows, cols={cols}")

    vad = SileroVadV5Onnx(CACHE / "silero" / "silero_vad.onnx")
    by_cls: dict[str, list[dict]] = defaultdict(list)
    slicer_candidates: dict[str, list[tuple[str, str, np.ndarray]]] = defaultdict(list)

    t0 = time.perf_counter()
    # Read in batches to stay light on memory
    n_total = tbl.num_rows
    audio_col = tbl.column("audio")
    # Identify label & id columns dynamically
    lbl_col_name = "answer" if "answer" in cols else ("label" if "label" in cols else "class")
    id_col_name = "id" if "id" in cols else ("file_id" if "file_id" in cols else None)
    lbl_col = tbl.column(lbl_col_name)
    id_col = tbl.column(id_col_name) if id_col_name else None

    rng = np.random.default_rng(20261228)
    for idx in range(n_total):
        raw_lbl = str(lbl_col[idx].as_py()).strip().lower()
        cls_name = VOCALSOUND_TO_CLASS.get(raw_lbl, raw_lbl)
        cid = str(id_col[idx].as_py()) if id_col is not None else f"vs_{idx:04d}"
        wav = decode_parquet_audio_16k(audio_col[idx].as_py())

        vp = vad.frame_probs(wav)
        # Barge-in metrics: (a) >=2 consecutive frames (64 ms) >= 0.50 (typical Pipecat/LiveKit barge-in!)
        #                   (b) >=5 consecutive frames (160 ms) >= 0.50 (conservative VAD barge-in!)
        above = vp >= 0.50
        max_run = 0
        cur = 0
        for a in above:
            cur = cur + 1 if a else 0
            if cur > max_run:
                max_run = cur
        by_cls[cls_name].append({
            "max_p": float(np.max(vp)) if vp.size else 0.0,
            "frac_gt_50": float(np.mean(above)) if vp.size else 0.0,
            "barge_64ms": max_run >= 2,
            "barge_160ms": max_run >= 5,
            "dur_s": wav.size / 16000.0,
        })
        if len(slicer_candidates[cls_name]) < 40 and rng.random() < 0.08:
            slicer_candidates[cls_name].append((cid, cls_name, wav))

    elapsed = time.perf_counter() - t0
    print(f"Ran Silero-VAD v5 across {n_total} VocalSound test clips in {elapsed:.1f} s ({elapsed/n_total*1000:.2f} ms/clip)")

    # Summarize per-class false barge-in rates
    summary = {}
    all_rows = []
    for cls_name in sorted(by_cls.keys()):
        rows = by_cls[cls_name]
        all_rows.extend(rows)
        summary[cls_name] = {
            "n_clips": len(rows),
            "false_barge_in_64ms_pct": round(100.0 * float(np.mean([r["barge_64ms"] for r in rows])), 2),
            "false_barge_in_160ms_pct": round(100.0 * float(np.mean([r["barge_160ms"] for r in rows])), 2),
            "mean_max_vad_prob": round(float(np.mean([r["max_p"] for r in rows])), 4),
            "mean_frac_frames_gt_0p5": round(float(np.mean([r["frac_gt_50"] for r in rows])), 4),
        }
    non_laugh = [r for k, rs in by_cls.items() if k != "laughter" for r in rs]
    summary["ALL_6_CLASSES"] = {
        "n_clips": len(all_rows),
        "false_barge_in_64ms_pct": round(100.0 * float(np.mean([r["barge_64ms"] for r in all_rows])), 2),
        "false_barge_in_160ms_pct": round(100.0 * float(np.mean([r["barge_160ms"] for r in all_rows])), 2),
    }
    summary["NON_LAUGHTER_5_CLASSES_BARGEIN"] = {
        "n_clips": len(non_laugh),
        "false_barge_in_64ms_pct": round(100.0 * float(np.mean([r["barge_64ms"] for r in non_laugh])), 2),
        "false_barge_in_160ms_pct": round(100.0 * float(np.mean([r["barge_160ms"] for r in non_laugh])), 2),
    }

    # Build 20-clip visual slicer audit sheet stratified across all 6 classes (3-4 per class)
    audit_items = []
    cls_order = ["laughter", "sigh", "cough", "throat_clearing", "sneeze", "sniff"]
    per_cls = [4, 4, 3, 3, 3, 3]
    for cname, k_take in zip(cls_order, per_cls):
        pool = slicer_candidates[cname]
        for cid, lbl, wav in pool[:k_take]:
            spans = segment_active_envelope(wav, sr=16000)
            audit_items.append((cid, lbl, wav, spans))
    audit_png = render_slicer_audit_sheet(audit_items, BENCH_DIR / "slicer_audit_20.png", sr=16000)
    print(f"Saved 20-clip active-envelope slicer visual audit sheet: {audit_png}")

    return {
        "vocalsound_test_rows": n_total,
        "silero_vad_v5_false_barge_in": summary,
        "slicer_audit_png": str(audit_png),
        "slicer_audit_spans": [
            {"clip_id": cid, "class": lbl, "dur_s": round(w.size / 16000.0, 2),
             "spans": [(round(s.start_s, 3), round(s.end_s, 3)) for s in sps]}
            for cid, lbl, w, sps in audit_items
        ],
    }


def main() -> None:
    z_res = eval_zencastr_published()
    s_res = run_silero_and_slicer_audit()
    report = {
        "zencastr_laughter_detection_182mib_fp16": z_res,
        "silero_vad_v5_and_slicer_audit": s_res,
    }
    out_json = BENCH_DIR / "baseline_ruler.json"
    out_json.write_text(json.dumps(report, indent=2))
    print("\n=== BASELINE RULER SUMMARY ===")
    print(json.dumps(report["zencastr_laughter_detection_182mib_fp16"], indent=2))
    print(json.dumps(report["silero_vad_v5_and_slicer_audit"]["silero_vad_v5_false_barge_in"], indent=2))


if __name__ == "__main__":
    main()
