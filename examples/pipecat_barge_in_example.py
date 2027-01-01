"""Foundational Pipecat example: gate Silero VAD barge-in against coughs, sighs, and breaths.

Usage (runs completely locally on CPU using the bundled demo WAV — zero API keys needed):
    pip install vocal-cues "pipecat-ai[silero]"
    python examples/pipecat_barge_in_example.py --wav demo_bundle/samples/01_dialogue_cough_bargein.wav
"""

from __future__ import annotations

import argparse
import asyncio
from pathlib import Path

import numpy as np
import soundfile as sf
from pipecat.audio.vad.silero import SileroVADAnalyzer
from pipecat.audio.vad.vad_analyzer import VADParams, VADState

from vocal_cues.integrations.pipecat import VocalCuesVADAnalyzer


async def compare_raw_vs_gated(wav_path: Path, model_path: Path | None) -> None:
    wav, sr = sf.read(str(wav_path), dtype="float32", always_2d=False)
    if wav.ndim > 1:
        wav = wav.mean(axis=-1)
    if sr != 16000:
        raise ValueError(f"Expected 16 kHz WAV for Silero VAD example, got {sr} Hz")
    pcm16 = np.clip(np.round(wav * 32767.0), -32768, 32767).astype("<i2")

    params = VADParams(confidence=0.5, start_secs=0.064, stop_secs=0.384, min_volume=0.0)
    raw_vad = SileroVADAnalyzer(params=params)
    raw_vad.set_sample_rate(16000)

    suppressed: list[tuple[float, str, float]] = []
    gated_vad = VocalCuesVADAnalyzer(
        SileroVADAnalyzer(params=params),
        model_path,
        on_cue_suppressed=lambda cue, cue_p, _vad_p: suppressed.append((cur_time[0], cue, cue_p)),
    )
    gated_vad.set_sample_rate(16000)

    async def _collect_starts(analyzer, track_time: bool = False) -> list[float]:
        starts: list[float] = []
        in_speech = False
        for i in range(0, pcm16.size - 512 + 1, 512):
            t_s = (i + 512) / 16000.0
            if track_time:
                cur_time[0] = t_s
            state = await analyzer.analyze_audio(pcm16[i : i + 512].tobytes())
            if state == VADState.SPEAKING and not in_speech:
                starts.append(round(t_s, 3))
                in_speech = True
            elif state == VADState.QUIET and in_speech:
                in_speech = False
        return starts

    cur_time = [0.0]
    try:
        raw_starts = await _collect_starts(raw_vad)
        gated_starts = await _collect_starts(gated_vad, track_time=True)
    finally:
        await raw_vad.cleanup()
        await gated_vad.cleanup()

    print(f"Audio: {wav_path.name} ({pcm16.size / 16000.0:.2f} s)")
    print(f"  Raw SileroVADAnalyzer turns     ({len(raw_starts)}): {raw_starts}")
    print(f"  VocalCuesVADAnalyzer turns      ({len(gated_starts)}): {gated_starts}")
    if suppressed:
        cues = sorted({c for _, c, _ in suppressed})
        print(f"  Suppressed non-speech frames    ({len(suppressed)}): cues={cues}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Pipecat SileroVADAnalyzer + vocal-cues barge-in gate example.")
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
