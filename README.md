# vocal-cues

[21 s Sound Demo](https://lumonopolis.github.io/vocal-cues/showcase/) · [Hugging Face Model](https://huggingface.co/Lumonopolis/vocal-cues) · [Live Demo](https://huggingface.co/spaces/Lumonopolis/vocal-cues) · [Benchmarks](BENCHMARKS.md) · Apache-2.0

[![Voice assistant receives three audio segments — speech, cough, speech. The speech detector alone stops on all three. With the vocal-cues model, it stops only on speech and keeps talking through the cough.](docs/assets/vocal-cues-hero.png)](https://lumonopolis.github.io/vocal-cues/showcase/)

*Click to watch and listen to the [21 s side-by-side interruption demo](https://lumonopolis.github.io/vocal-cues/showcase/) (with English captions · [how we made it](film/README.md)).*

Voice-activity detectors like Silero VAD trigger false barge-ins whenever a listener coughs, sighs, or clears their throat — on a held-out test set, roughly 69% of non-laughter vocalizations fire a 64 ms interruption. **vocal-cues** is a 4.3 MiB causal streaming ONNX model that detects seven non-speech human vocalizations (`laughter`, `sigh`, `cough`, `throat_clearing`, `sneeze`, `sniff`, `breathing`) and sits next to Silero VAD as a companion gate for WebRTC, Pipecat, and LiveKit voice pipelines.

With its default validation-calibrated per-class gate (laughter allowed), it cuts false interruptions by 95.7% at 64 ms and 98.5% at 160 ms, while keeping 100.0% of held-out speech turns (400/400 LibriSpeech and AMI utterances; median +96 ms, p95 +290 ms added onset delay).

## Why use it

- **Catches what VAD can't distinguish:** Seven vocalization classes, each with its own threshold and hangover, so a cough doesn't need the same sensitivity as a sigh.
- **Keeps every real speech turn:** On 400 held-out LibriSpeech and AMI utterances, the gated stream still fires an interruption in every single turn, with a median added delay of 96 ms (p95 290 ms).
- **Runs anywhere, fast:** The INT8 model (4.3 MiB) takes 0.51 ms per 20 ms frame on a single Apple M4 Max CPU core (0.73 ms for the 7.5 MiB FP16). The same ONNX graphs run in browser WASM via `onnxruntime-web` with 40 ms of bounded lookahead.
- **Drops into existing pipelines:** Framework adapters for LiveKit Agents, Pipecat, and browser WebRTC handle mono downmix, sample-rate conversion (8/16/24/48 kHz), lookahead alignment with Silero VAD, class-aware impulse/breath hangover, and deferred speech recovery.
- **Clean commercial license:** Apache-2.0 code and weights. Training data uses VocalSound (CC-BY-SA-4.0), FSD50K (CC0/CC-BY only — NC and Sampling+ dropped), LibriSpeech (CC-BY-4.0), AMI (CC-BY-4.0), and OpenRIR-CCBY room impulse responses (CC-BY-4.0 / MIT).

## Quick start

```bash
pip install https://github.com/Lumonopolis/vocal-cues/releases/download/v0.1.0/vocal_cues-0.1.0-py3-none-any.whl

vocal-cues analyze voice.wav --json --pretty
vocal-cues bench --seconds 10
```

The CLI auto-downloads INT8 weights from Hugging Face on first run. Pass `--model path/to/local.onnx` to run completely offline.

## Voice-agent integrations

Framework adapters load lazily and handle mono downmix, sample-rate conversion, 40 ms lookahead alignment with Silero VAD, class-aware impulse/breath hangover, and deferred speech recovery.

**LiveKit Agents** (`VAD` / `VADStream` decorator):

```python
from livekit.plugins import silero
from vocal_cues.integrations.livekit import VocalCuesVAD

vad = VocalCuesVAD(
    base_vad=silero.VAD.load(),
    streaming_onnx_path="vocal_cues_streaming_int8.onnx",
)
# Pass directly to AgentSession(vad=vad, ...)
```

**Pipecat** (`VADAnalyzer` decorator or `FrameProcessor`):

```python
from pipecat.audio.vad.silero import SileroVADAnalyzer
from vocal_cues.integrations.pipecat import VocalCuesVADAnalyzer, VocalCuesBargeInProcessor

model = "vocal_cues_streaming_int8.onnx"
vad_analyzer = VocalCuesVADAnalyzer(SileroVADAnalyzer(), model)
gate_proc = VocalCuesBargeInProcessor(model)
```

**Browser / WebRTC** (`packages/vocal-cues-web`, install via `npm install https://github.com/Lumonopolis/vocal-cues/releases/download/v0.1.0/vocal-cues-web-0.1.0.tgz`):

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

- **Added barge-in delay:** The gate adds a median 96 ms to barge-in onset (p95 290 ms at 64 ms, 320 ms at 160 ms). Breaths at the start of a speech turn can briefly score as cough or throat-clear and push the first interruption later. Raising `cue_suppress_threshold` or shortening breath hangover relaxes this.
- **Noisy field audio:** On FSD50K eval with overlapping music, crowds, and distant microphones, larger offline classifiers still lead. This model is built for close-mic voice agent pipelines, not noisy public recordings.
- **VocalSound CC-BY-SA-4.0:** The main vocalization training corpus is ShareAlike — commercially permissive, though the clause matters for some corporate policies. FSD50K clips are CC0/CC-BY only (NC and Sampling+ dropped), and all other data is CC-BY-4.0 or MIT.

## License & data

Code and weights are Apache-2.0. Training data: VocalSound (CC-BY-SA-4.0), FSD50K (CC0-1.0 / CC-BY-3.0/4.0 only), LibriSpeech (CC-BY-4.0), AMI Meeting Corpus (CC-BY-4.0), and OpenRIR-CCBY room impulse responses (CC-BY-4.0 / MIT). Full split details and corpus DOIs are in [MODEL_CARD.md](MODEL_CARD.md).
