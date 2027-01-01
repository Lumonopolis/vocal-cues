"""Command-line interface for vocal-cues analysis, detection, and streaming latency benchmarking."""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
import soundfile as sf

from vocal_cues.decode import BargeInGate, FRAME_HOP_S, decode_events
from vocal_cues.features import CHUNK_SAMPLES, SAMPLE_RATE
from vocal_cues.integrations._audio import pcm_to_float32_16k
from vocal_cues.runtime import SileroVadSession, StreamingVocalCuesSession, VocalCuesDetector
from vocal_cues.taxonomy import (
    DEFAULT_CLASS_HANGOVER_FRAMES,
    DEFAULT_GATE_THRESHOLD,
    DEFAULT_VAD_THRESHOLD,
)


def _load_16k(path: Path) -> tuple[np.ndarray, int]:
    wav, sr = sf.read(str(path), dtype="float32", always_2d=False)
    if wav.ndim > 1:
        wav = np.mean(wav, axis=-1, dtype=np.float32)
    if sr != SAMPLE_RATE:
        try:
            from scipy import signal

            g = int(np.gcd(sr, SAMPLE_RATE))
            wav = signal.resample_poly(wav, SAMPLE_RATE // g, sr // g).astype(np.float32)
        except Exception:
            wav = pcm_to_float32_16k(wav, sample_rate=sr, num_channels=1)
    return wav.astype(np.float32), int(sr)


DEFAULT_HF_REPO_ID = "Lumonopolis/vocal-cues"


def _is_hf_offline() -> bool:
    return os.environ.get("HF_HUB_OFFLINE", "").strip().lower() in {"1", "true", "yes"}


def _resolve_default_model(
    explicit: Path | None,
    filename: str,
    *,
    allow_hub: bool = True,
    repo_id: str = DEFAULT_HF_REPO_ID,
) -> Path | None:
    if explicit is not None:
        return explicit
    pkg_root = Path(__file__).resolve().parents[2]
    for cand in (
        pkg_root / "demo_bundle" / "models" / filename,
        Path.cwd() / "demo_bundle" / "models" / filename,
        Path.cwd() / filename,
    ):
        if cand.is_file():
            return cand
    if not allow_hub:
        return None
    try:
        from huggingface_hub import hf_hub_download

        downloaded = hf_hub_download(
            repo_id=repo_id,
            filename=filename,
            local_files_only=_is_hf_offline(),
        )
        p = Path(downloaded)
        return p if p.is_file() else None
    except Exception:
        return None


def _analyze_file(
    path: Path,
    sess: StreamingVocalCuesSession,
    *,
    silero: SileroVadSession | None,
    thresholds: dict[str, float] | None,
    vad_threshold: float,
    gate_threshold: float | None,
    use_class_hangover: bool,
) -> dict[str, object]:
    wav, orig_sr = _load_16k(path)
    dur_s = wav.size / float(SAMPLE_RATE)
    sess.reset()

    t0 = time.perf_counter()
    preds = []
    for i in range(0, wav.size, CHUNK_SAMPLES):
        ch = wav[i : i + CHUNK_SAMPLES]
        if ch.size < CHUNK_SAMPLES:
            ch = np.pad(ch, (0, CHUNK_SAMPLES - ch.size))
        preds.extend(sess.push_pcm(ch))
    preds.extend(sess.flush())
    dt_ms = (time.perf_counter() - t0) * 1000.0

    aligned = preds[sess.lookahead_frames :] if len(preds) > sess.lookahead_frames else preds
    probs = (
        np.stack([p.raw_probs for p in aligned], axis=0)
        if aligned
        else np.zeros((0, sess.n_cue_classes), dtype=np.float32)
    )
    speech_probs = [p.speech_prob for p in aligned]
    events = decode_events(probs, thresholds=thresholds)

    result: dict[str, object] = {
        "file": str(path),
        "sample_rate_orig": orig_sr,
        "duration_s": round(dur_s, 3),
        "inference_ms": round(dt_ms, 2),
        "rtf": round((dt_ms / 1000.0) / max(1e-6, dur_s), 4),
        "events": [e.to_dict() for e in events],
    }

    if silero is not None and probs.shape[0] > 0:
        silero.reset()
        vad_probs: list[float] = []
        for i in range(0, wav.size, silero.WINDOW_SAMPLES):
            vad_probs.append(silero.step_window(wav[i : i + silero.WINDOW_SAMPLES]))
        gate = BargeInGate(
            vad_threshold=vad_threshold,
            cue_suppress_threshold=gate_threshold,
            class_hangover_frames=DEFAULT_CLASS_HANGOVER_FRAMES if use_class_hangover else None,
        )
        raw_hits = 0
        allowed_hits = 0
        suppressed_frames = 0
        suppressed_segs: list[dict[str, object]] = []
        cur_seg: dict[str, object] | None = None

        for fi in range(probs.shape[0]):
            t_s = fi * FRAME_HOP_S
            vi = min(len(vad_probs) - 1, int(t_s / 0.032))
            vp = vad_probs[vi]
            sp = speech_probs[fi] if fi < len(speech_probs) else None
            allow, eff = gate.allow_barge_in_step(vp, probs[fi], speech_prob=sp)
            if vp >= vad_threshold:
                raw_hits += 1
                if allow:
                    allowed_hits += 1
                    if cur_seg is not None:
                        suppressed_segs.append(cur_seg)
                        cur_seg = None
                else:
                    suppressed_frames += 1
                    cue, cprob = gate.suppressing_cue(eff, speech_prob=gate.effective_speech_prob())
                    if cur_seg is not None and (t_s - float(cur_seg["end_s"])) <= 0.16:
                        cur_seg["end_s"] = round(t_s + FRAME_HOP_S, 3)
                        if cprob > float(cur_seg["max_prob"]):
                            cur_seg["max_prob"] = round(cprob, 4)
                            cur_seg["cue"] = cue
                    else:
                        if cur_seg is not None:
                            suppressed_segs.append(cur_seg)
                        cur_seg = {
                            "cue": cue,
                            "start_s": round(t_s, 3),
                            "end_s": round(t_s + FRAME_HOP_S, 3),
                            "max_prob": round(cprob, 4),
                        }
            elif cur_seg is not None:
                suppressed_segs.append(cur_seg)
                cur_seg = None
        if cur_seg is not None:
            suppressed_segs.append(cur_seg)

        result["barge_in"] = {
            "vad_threshold": vad_threshold,
            "gate_threshold": DEFAULT_GATE_THRESHOLD if gate_threshold is None else gate_threshold,
            "class_hangover": use_class_hangover,
            "silero_active_frames": raw_hits,
            "barge_in_allowed_frames": allowed_hits,
            "suppressed_frames": suppressed_frames,
            "suppressed_segments": suppressed_segs,
        }
    return result


def _format_analyze_text(item: dict[str, object]) -> str:
    lines = [
        f"File: {item['file']} ({item['duration_s']} s, {item['inference_ms']} ms, RTF {item['rtf']})",
    ]
    evs = item["events"]
    assert isinstance(evs, list)
    if evs:
        lines.append("Vocal cues:")
        for e in evs:
            lines.append(f"  {e['start_s']:6.2f}s - {e['end_s']:6.2f}s  {e['label']:<16s} conf={e['confidence']:.3f}")
    else:
        lines.append("Vocal cues: none")
    bi = item.get("barge_in")
    if isinstance(bi, dict):
        segs = bi["suppressed_segments"]
        lines.append(
            f"Barge-in gate (Silero >= {bi['vad_threshold']}, cue >= {bi['gate_threshold']}): "
            f"{bi['suppressed_frames']}/{bi['silero_active_frames']} active VAD frames suppressed "
            f"({len(segs)} burst(s))"
        )
        for s in segs:
            lines.append(f"  suppressed {s['start_s']:6.2f}s - {s['end_s']:6.2f}s  {s['cue']} (p={s['max_prob']:.3f})")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(prog="vocal-cues", description="Streaming non-speech vocalization & breath detector")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_an = sub.add_parser("analyze", help="Stream-analyze call recordings for vocal cues and barge-in suppression")
    p_an.add_argument("audio", nargs="+", type=Path)
    p_an.add_argument("--model", type=Path, default=None, help="Streaming vocal_cues ONNX path (auto-detected if omitted)")
    p_an.add_argument("--silero-model", type=Path, default=None, help="Optional Silero-VAD ONNX for barge-in simulation")
    p_an.add_argument("--no-silero", action="store_true", help="Skip Silero-VAD barge-in simulation")
    p_an.add_argument("--thresholds", type=Path, default=None, help="Optional JSON event threshold overrides")
    p_an.add_argument("--vad-threshold", type=float, default=DEFAULT_VAD_THRESHOLD)
    p_an.add_argument("--gate-threshold", type=float, default=None)
    p_an.add_argument("--class-hangover", action="store_true", help="Use class-aware impulse vs breath hangover")
    p_an.add_argument("--json", action="store_true", dest="as_json", help="Emit JSON output")
    p_an.add_argument("--pretty", action="store_true", help="Pretty-print JSON output")

    p_det = sub.add_parser("detect", help="Detect vocal-cue events in one or more audio files (offline ONNX)")
    p_det.add_argument("audio", nargs="+", type=Path)
    p_det.add_argument("--model", type=Path, default=None, help="Offline vocal_cues ONNX path (auto-detected if omitted)")
    p_det.add_argument("--thresholds", type=Path, default=None, help="Optional JSON threshold overrides")
    p_det.add_argument("--pretty", action="store_true")

    p_bench = sub.add_parser("bench", help="Benchmark single-core 20 ms streaming latency")
    p_bench.add_argument("--model", type=Path, default=None, help="Streaming vocal_cues ONNX path (auto-detected if omitted)")
    p_bench.add_argument("--seconds", type=float, default=10.0)

    args = ap.parse_args(argv)
    if args.cmd == "analyze":
        model_path = _resolve_default_model(args.model, "vocal_cues_streaming_int8.onnx")
        if model_path is None or not model_path.is_file():
            ap.error("No streaming ONNX model found; pass --model /path/to/vocal_cues_streaming_int8.onnx")
        silero_sess = None
        if not args.no_silero:
            s_path = args.silero_model or (model_path.parent / "silero_vad.onnx")
            if not s_path.is_file():
                s_path = _resolve_default_model(None, "silero_vad.onnx", allow_hub=False)
            if s_path is not None and s_path.is_file():
                silero_sess = SileroVadSession(s_path, threads=1)
        th = json.loads(args.thresholds.read_text()) if args.thresholds else None
        sess = StreamingVocalCuesSession(model_path, thresholds=th, threads=1)
        results = [
            _analyze_file(
                p,
                sess,
                silero=silero_sess,
                thresholds=th,
                vad_threshold=args.vad_threshold,
                gate_threshold=args.gate_threshold,
                use_class_hangover=args.class_hangover,
            )
            for p in args.audio
        ]
        if args.as_json or args.pretty:
            out = results[0] if len(results) == 1 else results
            print(json.dumps(out, indent=2 if args.pretty else None))
        else:
            print("\n\n".join(_format_analyze_text(r) for r in results))
    elif args.cmd == "detect":
        model_path = _resolve_default_model(args.model, "vocal_cues_offline_fp16.onnx")
        if model_path is None or not model_path.is_file():
            ap.error("No offline ONNX model found; pass --model /path/to/vocal_cues_offline_fp16.onnx")
        th = json.loads(args.thresholds.read_text()) if args.thresholds else None
        det = VocalCuesDetector(model_path, thresholds=th)
        results = []
        for path in args.audio:
            wav, _ = _load_16k(path)
            t0 = time.perf_counter()
            evs = det.detect(wav)
            dt_ms = (time.perf_counter() - t0) * 1000.0
            results.append({
                "file": str(path),
                "duration_s": round(wav.size / float(SAMPLE_RATE), 3),
                "inference_ms": round(dt_ms, 2),
                "events": [e.to_dict() for e in evs],
            })
        out = results[0] if len(results) == 1 else results
        print(json.dumps(out, indent=2 if args.pretty else None))
    elif args.cmd == "bench":
        model_path = _resolve_default_model(args.model, "vocal_cues_streaming_int8.onnx")
        if model_path is None or not model_path.is_file():
            ap.error("No streaming ONNX model found; pass --model /path/to/vocal_cues_streaming_int8.onnx")
        sess = StreamingVocalCuesSession(model_path, threads=1)
        n_chunks = int(round(args.seconds / 0.020))
        rng = np.random.default_rng(0)
        chunks = [rng.standard_normal(CHUNK_SAMPLES).astype(np.float32) * 0.05 for _ in range(n_chunks)]
        for ch in chunks[:10]:
            sess.push_pcm(ch)
        sess.reset()
        t0 = time.perf_counter()
        for ch in chunks:
            sess.push_pcm(ch)
        dt_ms = (time.perf_counter() - t0) * 1000.0
        print(json.dumps({
            "model": str(model_path),
            "size_mib": round(model_path.stat().st_size / (1024 * 1024), 2),
            "chunks_20ms": n_chunks,
            "total_ms": round(dt_ms, 2),
            "ms_per_20ms_frame": round(dt_ms / max(1, n_chunks), 3),
            "rtf": round((dt_ms / 1000.0) / max(1e-6, args.seconds), 4),
        }, indent=2))


if __name__ == "__main__":
    main()
