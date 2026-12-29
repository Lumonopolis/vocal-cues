# One conversation, two stops

Play the [21-second comparison](https://lumonopolis.github.io/vocal-cues/showcase/) with sound. The assistant says your dentist moved your appointment. You cough as it tells you which entrance to use. With Silero VAD alone, you lose the directions. With vocal-cues, you hear “Elm Street” before you interrupt.

We staged this exchange. Both passes play the same assistant recording and use the same listener track. Only the listener goes to the models. The first interruption decision fades the assistant out over 10 ms. The two mixes share one gain envelope.

| Event | Silero v6.3 | Silero v6.3 with vocal-cues |
| --- | ---: | ---: |
| Cough begins | 4.590 s | 13.590 s |
| Decision on the cough | Stop at 4.708 s | Keep talking at 13.740 s |
| “Sorry, could you repeat that last part?” | 6.310 s | 15.310 s |
| Assistant stops | Already silent | 15.500 s |

## What the models heard

The listener is speaker D from AMI meeting ES2004c. The [training script](../train/prepare_data_colab.py) excludes that meeting via the [evaluation list](https://huggingface.co/zencastr/laughter-detection/blob/main/eval/ami-eval-v1.clips.tsv). All times below refer to the same 16 kHz Headset-3 recording.

- The 1.50 seconds before the picture include “Yeah” (1320.95–1321.43 s).
- The cough (474.46–474.99 s) is the first of two. We left out the second to avoid another voice.
- The question (1958.75–1961.79 s) includes the breath before “Sorry”. The 190 ms delay starts at the AMI word boundary, 1959.77 s.
- The excerpts fade into the headset’s own room tone over 60 ms. The room tone loops with an 80 ms crossfade. We adjusted each excerpt’s gain.

Kokoro-82M reads the assistant’s reply at default speed. The [source script](prepare.py) includes the text, voice and file hashes. The [credits](credits.txt) identify both sources.

Silero checks 32 ms windows. Two consecutive windows at or above 0.5 trigger a stop. The second pass also runs streaming INT8 on 20 ms chunks with the default class thresholds and hold times. Each decision waits for the aligned prediction, including 40 ms of lookahead.

This example depends on the recording, model version and preceding audio. With the same input, Silero v5.1.2 missed the cough. Starting v6.3 at the first visible frame also missed the cough, and the gated stop moved to 6.80 s into the pass. The [event log](events.json) includes both versions’ results with pre-roll.

## Rebuild locally

Run from the project root with the Iter 4 INT8 and bundled Silero models in `demo_bundle/models`. Place [Silero v5.1.2](https://raw.githubusercontent.com/snakers4/silero-vad/v5.1.2/src/silero_vad/data/silero_vad.onnx) at `artifacts/film/v5.1.2.onnx` for the comparison and [JetBrains Mono Bold](https://github.com/JetBrains/JetBrainsMono/tree/v2.304/fonts/ttf) at `artifacts/film/JetBrainsMono-Bold.ttf`.

Use Python 3.12, curl, FFmpeg with libx264, kokoro-onnx 0.7.0, ONNX Runtime 1.32.0, NumPy, SciPy, SoundFile and Pillow. Browser checks use aiohttp, Playwright, WebKit and Chrome.

```sh
python film/prepare.py
PYTHONPATH=python python film/mix.py
python film/render.py
python film/check.py
cp artifacts/film/vocal-cues.mp4 docs/assets/
python film/play.py
```

The [showcase player](https://lumonopolis.github.io/vocal-cues/showcase/) includes optional English captions. The film and mix are available under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/).
