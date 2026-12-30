# vocal-cues

[21 s Sound Demo](https://lumonopolis.github.io/vocal-cues/showcase/) · [Hugging Face Model](https://huggingface.co/Lumonopolis/vocal-cues) · [Live Demo](https://huggingface.co/spaces/Lumonopolis/vocal-cues) · [Benchmarks](BENCHMARKS.md) · Apache-2.0

[![Voice assistant receives three audio segments — speech, cough, speech. The speech detector alone stops on all three. With the vocal-cues model, it stops only on speech and keeps talking through the cough.](docs/assets/vocal-cues-hero.png)](https://lumonopolis.github.io/vocal-cues/showcase/)

*Click to watch and listen to the [21 s side-by-side interruption demo](https://lumonopolis.github.io/vocal-cues/showcase/) (with English captions · [how we made it](film/README.md)).*

Voice-activity detectors like Silero VAD trigger false barge-ins whenever a listener coughs, sighs, or clears their throat — on a held-out test set, roughly 69% of non-laughter vocalizations fire a 64 ms interruption. **vocal-cues** is a 4.3 MiB causal streaming ONNX model that detects seven non-speech human vocalizations (`laughter`, `sigh`, `cough`, `throat_clearing`, `sneeze`, `sniff`, `breathing`) and sits next to Silero VAD as a companion gate for WebRTC, Pipecat, and LiveKit voice pipelines.

With its default validation-calibrated per-class gate (laughter allowed), it cuts false interruptions by 95.7% at 64 ms and 98.5% at 160 ms, while keeping 100.0% of held-out speech turns (400/400 LibriSpeech and AMI utterances; median +96 ms, p95 +290 ms added onset delay).

## Why use it

- **Catches what standard VAD can't separate.** Seven vocalization classes each carry their own threshold and hangover, so a cough doesn't need the same sensitivity as a sigh.
- **Keeps every real speech turn.** On 400 held-out LibriSpeech and AMI utterances, the gated stream still fires an interruption in every single turn, with a median added delay of 96 ms (p95 290 ms).
- **Runs fast on one CPU core.** The 4.3 MiB INT8 model takes 0.51 ms per 20 ms frame on an Apple M4 Max core (0.73 ms for the 7.5 MiB FP16 checkpoint), and the same ONNX graphs run in browser WASM via `onnxruntime-web` with 40 ms of lookahead.
- **Drops straight into LiveKit, Pipecat, and WebRTC.** Lazy framework adapters handle mono downmix, sample-rate conversion (8/16/24/48 kHz), lookahead alignment with Silero VAD, class-aware hangover, and deferred speech recovery without pulling in unrelated dependencies.
- **Permissive licensing.** Code and weights are Apache-2.0; training uses VocalSound (CC-BY-SA-4.0), CC0/CC-BY-only FSD50K (NC and Sampling+ dropped), LibriSpeech (CC-BY-4.0), AMI (CC-BY-4.0), and OpenRIR-CCBY room impulse responses (CC-BY-4.0 / MIT).

## Quick start

```bash
pip install vocal-cues

vocal-cues analyze voice.wav --json --pretty
vocal-cues bench --seconds 10
```

The CLI auto-downloads INT8 weights from Hugging Face on first run. Pass `--model path/to/local.onnx` to run completely offline.

## Voice-agent integrations

Both Python adapters are tested end to end against `livekit-agents==1.9.7` (`livekit-plugins-silero==1.9.7`) and `pipecat-ai==1.19.0`.

**LiveKit Agents** (`VAD` / `VADStream` decorator — runnable example in [examples/livekit_barge_in_example.py](examples/livekit_barge_in_example.py)):

```python
from livekit.plugins import silero
from vocal_cues.integrations.livekit import VocalCuesVAD

vad = VocalCuesVAD(base_vad=silero.VAD.load())  # auto-resolves default INT8 ONNX
# Pass directly to AgentSession(vad=vad, ...)
```

**Pipecat** (`VADAnalyzer` decorator — runnable example in [examples/pipecat_barge_in_example.py](examples/pipecat_barge_in_example.py)):

```python
from pipecat.audio.vad.silero import SileroVADAnalyzer
from pipecat.pipeline.pipeline import Pipeline
from pipecat.processors.aggregators.llm_response_universal import (
    LLMContextAggregatorPair,
    LLMUserAggregatorParams,
)
from vocal_cues.integrations.pipecat import VocalCuesVADAnalyzer

vad_analyzer = VocalCuesVADAnalyzer(SileroVADAnalyzer())
user_aggregator, assistant_aggregator = LLMContextAggregatorPair(
    context,
    user_params=LLMUserAggregatorParams(vad_analyzer=vad_analyzer),
)
pipeline = Pipeline([transport.input(), stt, user_aggregator, llm, tts, transport.output(), assistant_aggregator])
```

Run the bundled CPU example (no API keys required):

```bash
pip install "vocal-cues>=0.1.1" pipecat-ai
python examples/pipecat_barge_in_example.py
```

**Browser / WebRTC** (`packages/vocal-cues-web`, install via `npm install vocal-cues-web`):

```ts
import * as ort from "onnxruntime-web";
import { StreamingVocalCues, SileroCompanionGate, createVocalCuesWorkletNode } from "vocal-cues-web";

const session = await ort.InferenceSession.create("vocal_cues_streaming_int8.onnx");
const companion = new SileroCompanionGate(new StreamingVocalCues(session, ort.Tensor));
const worklet = await createVocalCuesWorkletNode(audioContext, async (pcm16k320) => {
  const { allowBargeIn } = await companion.step(pcm16k320, sileroVadProb);
  if (allowBargeIn) interruptAgent();
});
micSource.connect(worklet.node);
```

## Benchmarks

On the 2,992-clip VocalSound test set (non-laughter), the default per-class gate cuts Silero VAD's false barge-ins from 68.9% to 3.0% at a 64 ms window, and from 51.0% to 0.8% at 160 ms, while keeping all 400 held-out speech turns. On VocalSound test overall (3,591 clips), the model reaches 0.985 Laughter AP and 92.3% 6-class accuracy. On 120 held-out pause-spliced dialogue streams it scores 0.808 frame mAP and 0.735 event overlap F1 with a 59 ms median onset error.

Full per-class breakdowns, scalar vs per-class gate comparisons, dark-room and telephony stress tests, clean-speech false-positive rates, FSD50K eval tables, cross-ISA WASM parity tolerances, and runtime footprint measurements are in [BENCHMARKS.md](BENCHMARKS.md) and [MODEL_CARD.md](MODEL_CARD.md).

## Limitations

- **Added barge-in delay.** The gate adds a median 96 ms to barge-in onset (p95 290 ms at 64 ms, 320 ms at 160 ms). Breaths right at the start of a turn can briefly score as a cough or throat-clear and push the first interruption later; raising `cue_suppress_threshold` or shortening breath hangover relaxes this.
- **Noisy field recordings.** On FSD50K eval with overlapping music, crowds, and distant microphones, larger offline classifiers still lead. This model is built for close-mic voice agents rather than ambient field audio.
- **ShareAlike vocalization corpus.** VocalSound is licensed CC-BY-SA-4.0, which is commercially permissive, though teams with strict ShareAlike policies should review it before shipping. All other training corpora are CC0, CC-BY, or MIT.

## License and data

Code and weights are Apache-2.0. The training pool combines VocalSound (CC-BY-SA-4.0), CC0/CC-BY FSD50K clips, LibriSpeech (CC-BY-4.0), AMI Meeting Corpus (CC-BY-4.0), and OpenRIR-CCBY room impulse responses (CC-BY-4.0 / MIT), with full split details and DOIs in [MODEL_CARD.md](MODEL_CARD.md).
