"""Drop-in sherpa-onnx VoiceActivityDetector + vocal-cues non-speech ASR guard example.

Usage (runs locally on CPU using the bundled CC0/CC-BY demo WAV):
    pip install vocal-cues sherpa-onnx soundfile
    python examples/sherpa_onnx_asr_guard_example.py --wav demo_bundle/samples/01_dialogue_cough_bargein.wav
"""

from __future__ import annotations

import argparse
from pathlib import Path

import sherpa_onnx
import soundfile as sf
from vocal_cues.integrations.sherpa_onnx import VocalCuesSherpaVAD


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    ap = argparse.ArgumentParser(description="sherpa-onnx Silero VAD + vocal-cues non-speech ASR guard.")
    ap.add_argument("--wav", type=Path, default=root / "demo_bundle" / "samples" / "01_dialogue_cough_bargein.wav")
    ap.add_argument("--silero-model", type=Path, default=root / "demo_bundle" / "models" / "silero_vad.onnx")
    ap.add_argument("--model", type=Path, default=None, help="Optional .vcbin or .onnx path (defaults to native .vcbin).")
    args = ap.parse_args()

    wav, sr = sf.read(str(args.wav), dtype="float32", always_2d=False)
    if wav.ndim > 1:
        wav = wav.mean(axis=-1)

    cfg = sherpa_onnx.VadModelConfig()
    cfg.silero_vad.model = str(args.silero_model)
    cfg.silero_vad.threshold = 0.5
    cfg.silero_vad.min_silence_duration = 0.25
    cfg.silero_vad.min_speech_duration = 0.20
    cfg.sample_rate = int(sr)

    raw_vad = sherpa_onnx.VoiceActivityDetector(cfg, buffer_size_in_seconds=60.0)
    guarded_vad = VocalCuesSherpaVAD.from_config(
        cfg,
        buffer_size_in_seconds=60.0,
        model_path=args.model,
        on_segment_suppressed=lambda dec, seg: print(
            f"  [BLOCKED] start={seg.start / sr:.2f}s dur={dec.duration_s:.2f}s "
            f"reason={dec.reason} cue={dec.dominant_cue}({dec.dominant_cue_prob:.2f}) sp={dec.max_speech_prob:.2f}"
        ),
    )

    raw_spans: list[tuple[float, float]] = []
    kept_spans: list[tuple[float, float]] = []
    for i in range(0, len(wav), 512):
        chunk = wav[i : i + 512]
        raw_vad.accept_waveform(chunk)
        while not raw_vad.empty():
            s = raw_vad.front
            raw_spans.append((round(s.start / sr, 2), round((s.start + len(s.samples)) / sr, 2)))
            raw_vad.pop()

        guarded_vad.accept_waveform(chunk)
        while not guarded_vad.empty():
            s = guarded_vad.front
            kept_spans.append((round(s.start / sr, 2), round((s.start + len(s.samples)) / sr, 2)))
            guarded_vad.pop()

    raw_vad.flush()
    while not raw_vad.empty():
        s = raw_vad.front
        raw_spans.append((round(s.start / sr, 2), round((s.start + len(s.samples)) / sr, 2)))
        raw_vad.pop()

    guarded_vad.flush()
    while not guarded_vad.empty():
        s = guarded_vad.front
        kept_spans.append((round(s.start / sr, 2), round((s.start + len(s.samples)) / sr, 2)))
        guarded_vad.pop()

    print(f"Audio: {args.wav.name} ({len(wav) / sr:.2f}s, backend={guarded_vad.backend})")
    print(f"  Raw sherpa-onnx Silero segments ({len(raw_spans)}): {raw_spans}")
    print(f"  VocalCuesSherpaVAD kept         ({len(kept_spans)}): {kept_spans}")
    print(f"  Suppressed: {guarded_vad.suppressed_segments} seg(s), filter CPU: {guarded_vad.total_filter_ms:.2f} ms")


if __name__ == "__main__":
    main()
