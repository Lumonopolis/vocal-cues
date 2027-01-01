"""Foundational LiveKit Agents example: gate silero.VAD barge-in against non-speech vocal cues.

Usage (runs locally on CPU using the bundled demo WAV — zero API keys needed):
    pip install vocal-cues livekit-agents livekit-plugins-silero
    python examples/livekit_barge_in_example.py --wav demo_bundle/samples/01_dialogue_cough_bargein.wav
"""

from __future__ import annotations

import argparse
import asyncio
from pathlib import Path

import numpy as np
import soundfile as sf
from livekit import rtc
from livekit.agents.vad import VADEventType
from livekit.plugins import silero

from vocal_cues.integrations.livekit import VocalCuesVAD


async def compare_raw_vs_gated(wav_path: Path, model_path: Path | None) -> None:
    wav, sr = sf.read(str(wav_path), dtype="float32", always_2d=False)
    if wav.ndim > 1:
        wav = wav.mean(axis=-1)
    if sr != 16000:
        raise ValueError(f"Expected 16 kHz WAV for LiveKit Silero example, got {sr} Hz")
    pcm16 = np.clip(np.round(wav * 32767.0), -32768, 32767).astype("<i2")

    raw_vad = silero.VAD.load(min_speech_duration=0.05, min_silence_duration=0.30)
    suppressed: list[str] = []
    gated_vad = VocalCuesVAD.load(
        streaming_onnx_path=model_path,
        silero_kwargs={"min_speech_duration": 0.05, "min_silence_duration": 0.30},
        on_cue_suppressed=lambda cue, _p, _ev: suppressed.append(cue),
    )

    async def _run(vad_obj) -> list[float]:
        stream = vad_obj.stream()
        try:
            for i in range(0, pcm16.size - 320 + 1, 320):
                chunk = pcm16[i : i + 320]
                stream.push_frame(
                    rtc.AudioFrame(
                        data=chunk.tobytes(),
                        sample_rate=16000,
                        num_channels=1,
                        samples_per_channel=320,
                    )
                )
            stream.end_input()
            return [
                round(ev.samples_index / 16000.0, 3)
                async for ev in stream
                if ev.type == VADEventType.START_OF_SPEECH
            ]
        finally:
            await stream.aclose()

    raw_starts = await _run(raw_vad)
    gated_starts = await _run(gated_vad)

    print(f"Audio: {wav_path.name} ({pcm16.size / 16000.0:.2f} s)")
    print(f"  Raw livekit silero.VAD turns ({len(raw_starts)}): {raw_starts}")
    print(f"  VocalCuesVAD turns           ({len(gated_starts)}): {gated_starts}")
    if suppressed:
        print(f"  Suppressed barge-in starts   ({len(suppressed)}): cues={sorted(set(suppressed))}")


def main() -> None:
    parser = argparse.ArgumentParser(description="LiveKit Agents silero.VAD + vocal-cues barge-in gate example.")
    parser.add_argument(
        "--wav",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "demo_bundle" / "samples" / "01_dialogue_cough_bargein.wav",
    )
    parser.add_argument("--model", type=Path, default=None, help="Optional local ONNX path (defaults to local/HF INT8).")
    args = parser.parse_args()
    asyncio.run(compare_raw_vs_gated(args.wav, args.model))


if __name__ == "__main__":
    main()
