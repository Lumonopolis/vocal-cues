#!/usr/bin/env python3
"""Refresh the read-only demo_bundle/ from verified MIT-free CC-BY-4.0 ONNX exports.

Preserves frozen demo_bundle/samples/*.wav and demo_bundle/fixtures/parity_clip_1s.wav,
copies the verified streaming INT8 + FP16 ONNX models, measures 1-core speed and
lookahead-aligned offline<->streaming parity, and writes the full parity_fixture.json
schema (including full 100x80 Log-Mel, FP32/FP16/INT8 50 Hz probs, and Silero-VAD).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort
import soundfile as sf
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python"))

from vocal_cues.decode import BargeInGate, decode_events
from vocal_cues.features import CHUNK_SAMPLES, SAMPLE_RATE, extract_log_mel_np
from vocal_cues.runtime import StreamingVocalCuesSession, VocalCuesDetector
from vocal_cues.taxonomy import CLASSES

SR = SAMPLE_RATE
BUNDLE = ROOT / "demo_bundle"
DEFAULT_ONNX_DIR = ROOT / "artifacts" / "iter4_mps" / "onnx_full"
DEFAULT_EVAL_JSON = ROOT / "bench" / "eval_results_iter4.json"
BUNDLE_VERSION = "iter4-distilled-openrir-v02"
SHORT_CHART_LABELS = ["laugh", "sigh", "cough", "throat", "sneeze", "sniff", "breath"]


class SileroVadRunner:
    def __init__(self, onnx_path: Path) -> None:
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 1
        self.sess = ort.InferenceSession(str(onnx_path), sess_options=opts, providers=["CPUExecutionProvider"])
        self.sr = np.array(SR, dtype=np.int64)

    def frame_probs(self, wav: np.ndarray) -> np.ndarray:
        x = np.asarray(wav, dtype=np.float32).reshape(-1)
        state = np.zeros((2, 1, 128), dtype=np.float32)
        ctx = np.zeros(64, dtype=np.float32)
        out_p = []
        for i in range(0, x.size, 512):
            ch = x[i : i + 512]
            if ch.size < 512:
                ch = np.pad(ch, (0, 512 - ch.size))
            o, state = self.sess.run(None, {"input": np.concatenate([ctx, ch])[None, :], "state": state, "sr": self.sr})
            out_p.append(float(o[0, 0]))
            ctx = ch[-64:]
        return np.array(out_p, dtype=np.float32)


def _stream_probs_aligned(onnx_path: Path, wav: np.ndarray, time_steady: bool = False) -> tuple[np.ndarray, float]:
    sess = StreamingVocalCuesSession(onnx_path, threads=1, lookahead_frames=2)
    n_chunks = wav.size // CHUNK_SAMPLES
    if time_steady:
        for k in range(min(5, n_chunks)):
            sess.push_pcm(wav[k * CHUNK_SAMPLES : (k + 1) * CHUNK_SAMPLES])
        sess.reset()
    preds = []
    t0 = time.perf_counter()
    for i in range(0, wav.size, CHUNK_SAMPLES):
        preds.extend(sess.push_pcm(wav[i : i + CHUNK_SAMPLES]))
    dt = time.perf_counter() - t0
    preds.extend(sess.flush())
    probs = np.stack([p.raw_probs for p in preds[2:]], axis=0).astype(np.float32)
    return probs, dt


def _render_trace_preview(samples_meta: list[dict], out_png: Path, gate_th: float = 0.06) -> None:
    """Render a Bruel & Kjaer style verification preview (black=env, blue=Silero-VAD, red=vocal-cues)."""
    W, row_h, pad = 1240, 156, 14
    H = 40 + len(samples_meta) * (row_h + pad) + pad
    im = Image.new("RGB", (W, H), (238, 243, 234))
    draw = ImageDraw.Draw(im)
    try:
        font = ImageFont.truetype("/System/Library/Fonts/Menlo.ttc", 12)
        font_h = ImageFont.truetype("/System/Library/Fonts/Menlo.ttc", 14)
    except Exception:
        font = ImageFont.load_default()
        font_h = font

    for gx in range(0, W, 20):
        draw.line([(gx, 0), (gx, H)], fill=(214, 226, 209), width=1)
    for gy in range(0, H, 20):
        draw.line([(0, gy), (W, gy)], fill=(214, 226, 209), width=1)
    draw.text(
        (16, 11),
        "demo_bundle/ Live ONNX Traces (OpenRIR-CCBY v0.2) | BLACK: input | BLUE: Silero-VAD | RED: INT8 (per-class th 0.03 / 0.06)",
        fill=(24, 30, 24),
        font=font_h,
    )

    for idx, sm in enumerate(samples_meta):
        y0 = 40 + idx * (row_h + pad)
        x0, x1 = 16, W - 16
        pw = x1 - x0
        draw.rectangle([x0, y0, x1, y0 + row_h], outline=(145, 168, 138), width=1)
        wav = sm["_wav"]
        vp = sm["_vad"]
        cp = sm["_cue"]
        dur = wav.size / float(SR)
        ev_str = ", ".join(f"{e['label']}@{e['start_s']:.2f}-{e['end_s']:.2f}s" for e in sm["detected_events_int8"])
        if not ev_str:
            hold_gate = BargeInGate()
            best_margin, best_lbl, best_prob, best_t = -1.0, None, 0.0, 0.0
            for fi in range(cp.shape[0]):
                lbl, prob = hold_gate.suppressing_cue(cp[fi])
                if lbl is not None:
                    th = hold_gate.class_thresholds[CLASSES.index(lbl)]
                    margin = prob - th
                    if margin > best_margin:
                        best_margin, best_lbl, best_prob, best_t = margin, lbl, prob, fi * 0.02
            if best_lbl is not None:
                ev_str = f"no long event; gate hold {best_lbl} {best_prob:.2f}@{best_t:.2f}s"
            else:
                ev_str = "none"
        draw.text((x0 + 8, y0 + 5), f"{sm['file']} ({dur:.2f}s) | {sm['title']} | red: [{ev_str}]", fill=(25, 34, 25), font=font)

        cy, hh = y0 + 44, 18
        edges = np.linspace(0, wav.size, pw + 1, dtype=int)
        pk = max(1e-4, float(np.max(np.abs(wav))))
        for px in range(pw):
            seg = wav[edges[px] : max(edges[px] + 1, edges[px + 1])]
            lo = float(np.min(seg)) / pk
            hi = float(np.max(seg)) / pk
            draw.line([(x0 + px, cy - int(hi * hh)), (x0 + px, cy - int(lo * hh))], fill=(26, 28, 26), width=1)

        by_base, bh = y0 + 102, 28
        draw.line([(x0, by_base), (x1, by_base)], fill=(185, 205, 179), width=1)
        pts_v = [(x0 + int((k / max(1, vp.size - 1)) * (pw - 1)), by_base - int(vp[k] * bh)) for k in range(vp.size)]
        if len(pts_v) >= 2:
            draw.line(pts_v, fill=(28, 86, 178), width=2)

        ry_base, rh = y0 + 149, 36
        draw.line([(x0, ry_base), (x1, ry_base)], fill=(185, 205, 179), width=1)
        ry_th_lo = ry_base - max(1, int(round(0.03 * rh)))
        ry_th = ry_base - max(2, int(round(gate_th * rh)))
        for dx in range(x0, x1 - 72, 10):
            draw.line([(dx, ry_th_lo), (min(dx + 4, x1 - 72), ry_th_lo)], fill=(192, 148, 96), width=1)
            draw.line([(dx, ry_th), (min(dx + 5, x1 - 72), ry_th)], fill=(176, 94, 24), width=1)
        draw.text((x1 - 68, ry_th - 11), f"0.03/{gate_th:g}", fill=(148, 72, 12), font=font)
        cmax = np.max(cp, axis=1)
        pts_c = [(x0 + int((k / max(1, cmax.size - 1)) * (pw - 1)), ry_base - int(cmax[k] * rh)) for k in range(cmax.size)]
        if len(pts_c) >= 2:
            draw.line(pts_c, fill=(196, 36, 32), width=2)

    im.save(out_png, format="PNG", optimize=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Refresh verified MIT-free vocal-cues demo_bundle/ artifacts.")
    parser.add_argument("--onnx-dir", type=Path, default=DEFAULT_ONNX_DIR, help="Directory with MIT-free ONNX exports")
    parser.add_argument("--eval-json", type=Path, default=DEFAULT_EVAL_JSON, help="Verified MIT-free eval_results_iter3.json")
    parser.add_argument("--skip-speed", action="store_true", help="Keep existing local_onnx_parity_and_speed.json untouched")
    args = parser.parse_args()

    onnx_dir: Path = args.onnx_dir.resolve()
    eval_path: Path = args.eval_json.resolve()

    # Fail closed if required ONNX models, MIT-free provenance flag, or frozen WAVs are missing
    required_onnx = [
        "vocal_cues_offline_fp32.onnx",
        "vocal_cues_streaming_fp32.onnx",
        "vocal_cues_streaming_fp16.onnx",
        "vocal_cues_streaming_int8.onnx",
    ]
    for fn in required_onnx:
        if not (onnx_dir / fn).is_file():
            raise FileNotFoundError(f"Missing required ONNX artifact: {onnx_dir / fn}")

    ev = json.loads(eval_path.read_text(encoding="utf-8"))
    if not ev.get("rir_provenance", {}).get("mit_ir_survey_excluded", False):
        raise ValueError(f"Refusing to stage bundle without verified mit_ir_survey_excluded provenance in {eval_path}")

    silero_path = BUNDLE / "models" / "silero_vad.onnx"
    if not silero_path.is_file():
        raise FileNotFoundError(f"Missing frozen Silero-VAD model: {silero_path}")

    fixture_wav_path = BUNDLE / "fixtures" / "parity_clip_1s.wav"
    man_path = BUNDLE / "samples" / "manifest.json"
    if not fixture_wav_path.is_file() or not man_path.is_file():
        raise FileNotFoundError("Frozen demo_bundle/samples and fixtures/parity_clip_1s.wav must exist before refresh")

    # 1. Copy verified MIT-free ONNX models (INT8 4.31 MiB, FP16 7.48 MiB; Silero-VAD v6.3 2.10 MiB frozen, SHA f6f4407b)
    shutil.copy2(onnx_dir / "vocal_cues_streaming_int8.onnx", BUNDLE / "models" / "vocal_cues_streaming_int8.onnx")
    shutil.copy2(onnx_dir / "vocal_cues_streaming_fp16.onnx", BUNDLE / "models" / "vocal_cues_streaming_fp16.onnx")

    # 2. Measure 1-core speed & lookahead-aligned offline<->streaming parity on 10 s audio
    p_clip, sr_p = sf.read(fixture_wav_path, dtype="float32")
    assert sr_p == SR and p_clip.size == SR
    if not args.skip_speed:
        wav10 = np.tile(p_clip, 10)[: 10 * SR]
        det = VocalCuesDetector(onnx_dir / "vocal_cues_offline_fp32.onnx", threads=1)
        off_p, _ = det.predict_probs(wav10)
        speed = {}
        for name in ("streaming_fp32", "streaming_fp16", "streaming_int8"):
            path = onnx_dir / f"vocal_cues_{name}.onnx"
            sp, dt = _stream_probs_aligned(path, wav10, time_steady=True)
            ms = 1000.0 * dt / 500.0
            speed[name] = {
                "size_mib": round(path.stat().st_size / (1024 * 1024), 2),
                "ms_per_20ms_frame": round(ms, 3),
                "rtf": round(ms / 20.0, 4),
                "max_abs_diff_vs_offline_fp32": float(np.max(np.abs(sp - off_p))),
            }
        (ROOT / "bench" / "local_onnx_parity_and_speed.json").write_text(json.dumps(speed, indent=2) + "\n", encoding="utf-8")
        (BUNDLE / "local_onnx_parity_and_speed.json").write_text(json.dumps(speed, indent=2) + "\n", encoding="utf-8")

    # 3. Copy verified benchmark & license audit JSONs
    shutil.copy2(eval_path, BUNDLE / "eval_results_iter4.json")
    for jf in ("baseline_ruler.json", "license_audit.json"):
        src_j = ROOT / "bench" / jf
        if src_j.exists():
            shutil.copy2(src_j, BUNDLE / jf)

    # 4. Update config.json from VAL-calibrated thresholds & gate
    full = ev["vocal_cues_full"]
    th_map = full["thresholds"]
    bi = full["silero_vad_barge_in"]
    gate_th = float(bi["calibrated_val_gate_threshold_non_laughter"])
    cfg_path = BUNDLE / "config.json"
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    cfg["bundle_version"] = BUNDLE_VERSION
    cfg["barge_in_gate"]["cue_suppress_threshold"] = gate_th
    if "calibrated_val_per_class_thresholds" in bi:
        cfg["barge_in_gate"]["class_thresholds"] = {k: round(float(v), 3) for k, v in bi["calibrated_val_per_class_thresholds"].items()}
    if "class_hangover_frames" in bi:
        cfg["barge_in_gate"]["class_hangover_frames"] = {k: int(v) for k, v in bi["class_hangover_frames"].items()}
    cfg["barge_in_gate"]["qualifier"] = "validation-calibrated per-class thresholds 0.03 and 0.06, laughter allowed, 64 ms default"
    cfg["event_decoder"]["thresholds"] = {k: round(float(v), 3) for k, v in th_map.items()}
    cfg_path.write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")

    # 5. Refresh full parity_fixture.json (100x80 Mel + lookahead-aligned FP32/FP16/INT8 + Silero-VAD + tolerances)
    vad = SileroVadRunner(silero_path)
    mel_ref = extract_log_mel_np(p_clip, norm="fixed")
    p_fp32, _ = _stream_probs_aligned(onnx_dir / "vocal_cues_streaming_fp32.onnx", p_clip)
    p_fp16, _ = _stream_probs_aligned(onnx_dir / "vocal_cues_streaming_fp16.onnx", p_clip)
    p_int8, _ = _stream_probs_aligned(onnx_dir / "vocal_cues_streaming_int8.onnx", p_clip)
    p_vad = vad.frame_probs(p_clip)

    pf_path = BUNDLE / "fixtures" / "parity_fixture.json"
    prev_pf = json.loads(pf_path.read_text(encoding="utf-8")) if pf_path.is_file() else {}
    parity_tolerances = prev_pf.get(
        "parity_tolerances",
        {
            "mel_max_abs_diff": 1e-5,
            "streaming_fp32_max_abs_diff": 1e-4,
            "streaming_fp16_cross_isa_max_abs_diff": 5e-4,
            "streaming_int8_cross_isa_max_abs_diff": 1e-3,
            "streaming_int8_long_clip_note": (
                "On 6-10 s GRU streams, cross-ISA INT8 DynamicQuantizeLinear rounding accumulates up to ~3e-3 "
                "while preserving event labels, onsets, and interruption timestamps."
            ),
            "silero_vad_max_abs_diff": 1e-4,
            "fp16_note": "IEEE-754 FP16 1-ULP spacing on [0.5, 1) is 2^-11 = 4.8828e-4; cross-ISA limit set to 5e-4.",
        },
    )
    fixture = {
        "description": "1.0 s real 16 kHz PCM window containing cough onset for bit-checked Python <-> JS/TS parity.",
        "audio_file": "parity_clip_1s.wav",
        "sample_rate": SR,
        "n_samples": int(p_clip.size),
        "classes": list(CLASSES),
        "short_chart_labels": list(SHORT_CHART_LABELS),
        "lookahead_frames": 2,
        "mel_shape": list(mel_ref.shape),
        "mel_sample_frames": {
            "frame_0": [round(float(x), 6) for x in mel_ref[0]],
            "frame_25": [round(float(x), 6) for x in mel_ref[25]],
            "frame_50": [round(float(x), 6) for x in mel_ref[50]],
        },
        "streaming_int8_probs_50hz": [[round(float(x), 6) for x in row] for row in p_int8],
        "streaming_fp16_probs_50hz": [[round(float(x), 6) for x in row] for row in p_fp16],
        "silero_vad_probs_32ms": [round(float(x), 5) for x in p_vad],
        "reference_runtime": "onnxruntime CPU (macOS ARM64 NEON)",
        "parity_tolerances": parity_tolerances,
        "streaming_fp32_probs_50hz": [[round(float(x), 6) for x in row] for row in p_fp32],
        "bundle_version": BUNDLE_VERSION,
        "mel_100hz_80": [[float(x) for x in row] for row in mel_ref],
        "silero_vad_probs_31hz": [float(x) for x in p_vad],
    }
    pf_path.write_text(json.dumps(fixture, indent=2) + "\n", encoding="utf-8")

    # 6. Re-score the 5 frozen demo WAVs and render Bruel & Kjaer trace verification PNG
    man = json.loads(man_path.read_text(encoding="utf-8"))
    preview_rows = []
    for entry in man:
        if not any(str(s).startswith("vs_") for s in entry.get("sources", [])):
            entry["attribution"] = "Speech: LibriSpeech (CC-BY-4.0)"
        wav, sr = sf.read(BUNDLE / "samples" / entry["file"], dtype="float32")
        assert sr == SR
        cp8, _ = _stream_probs_aligned(BUNDLE / "models" / "vocal_cues_streaming_int8.onnx", wav)
        vp = vad.frame_probs(wav)
        evs8 = decode_events(cp8, thresholds=th_map, off_ratio=0.50, min_dur_s=0.10, merge_gap_s=0.28, exclusive=True)
        entry["detected_events_int8"] = [e.to_dict() for e in evs8]
        entry["silero_vad_max_prob"] = round(float(np.max(vp)), 4) if vp.size else 0.0
        preview_rows.append({**entry, "_wav": wav, "_vad": vp, "_cue": cp8})
    man_path.write_text(json.dumps(man, indent=2) + "\n", encoding="utf-8")
    _render_trace_preview(preview_rows, BUNDLE / "samples_preview_traces.png", gate_th=gate_th)

    for fn in ("vocal_cues_streaming_int8.onnx", "vocal_cues_streaming_fp16.onnx", "silero_vad.onnx"):
        p = BUNDLE / "models" / fn
        print(f"SHA256 {fn}: {hashlib.sha256(p.read_bytes()).hexdigest()[:16]} ({p.stat().st_size} B)")


if __name__ == "__main__":
    main()
