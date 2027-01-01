"""Drop-in faster-whisper / whisper.cpp non-speech guard example using VocalCuesWhisperFilter.

Usage (runs locally on CPU using the bundled CC0/CC-BY demo WAV):
    pip install vocal-cues soundfile
    python examples/faster_whisper_guard_example.py --wav demo_bundle/samples/03_dialogue_throat_sneeze.wav
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import soundfile as sf
from vocal_cues.integrations.faster_whisper import VocalCuesWhisperFilter


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    ap = argparse.ArgumentParser(description="faster-whisper / whisper.cpp vocal-cues non-speech filter example.")
    ap.add_argument("--wav", type=Path, default=root / "demo_bundle" / "samples" / "03_dialogue_throat_sneeze.wav")
    ap.add_argument("--model", type=Path, default=None, help="Optional .vcbin or .onnx path (defaults to native .vcbin).")
    args = ap.parse_args()

    wav, sr = sf.read(str(args.wav), dtype="float32", always_2d=False)
    if wav.ndim > 1:
        wav = wav.mean(axis=-1)

    manifest = json.loads((root / "demo_bundle" / "samples" / "manifest.json").read_text(encoding="utf-8"))
    entry = next((e for e in manifest if e["file"] == args.wav.name), None)
    if entry is not None:
        candidate_ts = [
            {"start": round(s["start_s"] * sr), "end": round(s["end_s"] * sr), "gt": s["kind"]}
            for s in entry["ground_truth_segments"]
        ]
    else:
        candidate_ts = [{"start": 0, "end": len(wav)}]

    flt = VocalCuesWhisperFilter(model_path=args.model)
    res = flt.filter_speech_timestamps(wav, candidate_ts, sample_rate=sr, units="samples", return_details=True)
    clips_for_batched = flt.to_clip_timestamps(res.kept_timestamps, input_units="samples", sample_rate=sr, output_format="batched")

    print(f"Audio: {args.wav.name} ({len(wav) / sr:.2f}s, backend={flt.backend})")
    print(f"  Candidate segments: {len(candidate_ts)} -> Kept: {len(res.kept_timestamps)}, Dropped: {len(res.dropped_timestamps)}")
    print(f"  BatchedInferencePipeline clip_timestamps (s): {clips_for_batched}")
    print(f"  Filter CPU time: {res.total_filter_ms:.2f} ms")


if __name__ == "__main__":
    main()
