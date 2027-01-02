# vocal-cues

[Live Playground](https://lumonopolis.github.io/vocal-cues/) · [30 s Video Demo](https://lumonopolis.github.io/vocal-cues/showcase/) · [Hugging Face Model](https://huggingface.co/Lumonopolis/vocal-cues) · [HF Space](https://huggingface.co/spaces/Lumonopolis/vocal-cues) · [Benchmarks](BENCHMARKS.md) · Apache-2.0

[![In a staged Pipecat Playground call, a cough, singing, and a barking dog each cut the agent off mid-sentence with default VAD. With vocal-cues, the agent talks through all three and stops only when the caller speaks.](docs/assets/vocal-cues-hero.webp)](https://lumonopolis.github.io/vocal-cues/showcase/)

*Click to watch and listen to the [30-second Pipecat staged-call comparison](https://lumonopolis.github.io/vocal-cues/showcase/) (with English captions), or test live in the [zero-ORT browser playground](https://lumonopolis.github.io/vocal-cues/).*

Voice-activity detectors like Silero VAD and TEN-VAD fire false barge-ins and trigger Whisper hallucinations whenever someone coughs, clears their throat, laughs, cries, or sits near a barking dog, a guitar, or a song playing in the room. **vocal-cues** is a zero-ORT native C99 (`.vcbin`) and 2.4 MiB ONNX causal streaming gate that runs in 0.0179 ms per 20 ms frame (`1,115×` RT, `B=4` batched) / 0.0242 ms (`B=1`, native C99) / 0.20 ms (INT8 ONNX) on one CPU core across Pipecat, LiveKit Agents, `sherpa-onnx`, `faster-whisper` / `whisper.cpp`, C/C++/Rust/Go servers, and browser WebRTC pipelines.

Version 0.2.0 cuts the INT8 checkpoint nearly in half (4.3 MiB down to 2.4 MiB), runs 2.6× faster, and expands from seven vocal cues to ten (`laughter`, `sigh`, `cough`, `throat_clearing`, `sneeze`, `sniff`, `breathing`, `music_singing`, `crying_sobbing`, `non_speech_alert`) alongside a `speech_present` head. Because `speech_present` tracks whether someone is actually talking, the gate blocks music, singing, and barking dogs on their own while still letting a person interrupt cleanly when they talk over background music or inside a reverberant room.

## Why use it

- **Blocks the distractors standard VAD misses.** On 5,331 held-out clips, the default validation-calibrated gate (laughter allowed) cuts non-laughter vocalization false barge-ins by 96.5% at 64 ms and 98.1% at 160 ms on Silero v6.3 (98.0% on TEN-VAD), cuts music and singing false triggers by 82.8% / 87.5% on Silero and 92.2% / 94.4% on TEN-VAD, and drops dog barks and alarms to 3.0% on both detectors.
- **Holds up in real rooms and over background music.** On 200 speech turns convolved with unseen OpenRIR-CCBY rooms, 98.5% stay intact (up from 86.2% in v0.1.1), 97.9% survive 8 kHz reverberant telephony, and 99.0% of speech-over-music turns (5–12 dB SNR) still barge in cleanly.
- **Fast enough for a browser tab or a Raspberry Pi.** The 2.4 MiB INT8 checkpoint takes 0.20 ms per 20 ms frame on one Apple M4 Max core (~100× real-time, including Log-Mel extraction) with 40 ms of bounded lookahead, and drops median added barge-in delay from 96 ms down to 32 ms.
- **Drops straight into LiveKit, Pipecat, and WebRTC.** Lazy adapters handle mono downmix, sample-rate conversion (8/16/24/48 kHz), lookahead alignment, `cleanup()` and `min_silence_duration` forwarding, class-aware hangover, and deferred speech recovery without pulling in unrelated dependencies. Across concurrent calls on one server, adapters automatically share a thread-safe ONNX session (`0.06 ms` per new call and `45×` lower RAM across 100 live streams with bit-exact state isolation).
- **Commercial-safe data and weights.** Code and weights are Apache-2.0. Training combines VocalSound (CC-BY-SA-4.0), CC0/CC-BY-only FSD50K (NC and Sampling+ dropped), MUSAN music (CC-BY-4.0), LibriSpeech (CC-BY-4.0), AMI (CC-BY-4.0), and OpenRIR-CCBY room impulse responses (CC-BY-4.0 / MIT).

## Quick start

```bash
pip install vocal-cues

vocal-cues analyze voice.wav --json --pretty
vocal-cues bench --seconds 10
```

The CLI downloads the 2.4 MiB INT8 checkpoint from Hugging Face on first run and caches it locally. Pass `--model path/to/local.onnx` to run completely offline.

## Voice-agent integrations

Both Python adapters are tested end to end against `livekit-agents==1.9.7` (`livekit-plugins-silero==1.9.7`) and `pipecat-ai==1.19.0`.

**LiveKit Agents** (`VAD` / `VADStream` decorator — runnable example in [examples/livekit_barge_in_example.py](examples/livekit_barge_in_example.py)):

```python
from vocal_cues.integrations.livekit import VocalCuesVAD

vad = VocalCuesVAD.load()  # wraps silero.VAD.load() and resolves the default INT8 ONNX
# Pass directly to AgentSession(vad=vad, ...)
```

**Pipecat** (`VADAnalyzer` decorator — runnable example in [examples/pipecat_barge_in_example.py](examples/pipecat_barge_in_example.py), also in the [official Pipecat docs](https://docs.pipecat.ai/api-reference/server/services/vad/vocal-cues-vad-analyzer)):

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
pip install "vocal-cues>=0.2.0" "pipecat-ai[silero]"
python examples/pipecat_barge_in_example.py
```

**`sherpa-onnx`** (`VoiceActivityDetector` decorator — runnable example in [examples/sherpa_onnx_asr_guard_example.py](examples/sherpa_onnx_asr_guard_example.py)):

```python
import sherpa_onnx
from vocal_cues.integrations.sherpa_onnx import VocalCuesSherpaVAD

cfg = sherpa_onnx.VadModelConfig()
cfg.silero_vad.model = "silero_vad.onnx"
vad = VocalCuesSherpaVAD.from_config(cfg)  # drops coughs, laughter, singing, alerts before ASR
```

**`faster-whisper` / `whisper.cpp`** (`VocalCuesWhisperFilter` & `filter_speech_timestamps` — runnable example in [examples/faster_whisper_guard_example.py](examples/faster_whisper_guard_example.py)):

```python
from faster_whisper import WhisperModel
from vocal_cues.integrations.faster_whisper import VocalCuesWhisperFilter, filter_speech_timestamps

guard = VocalCuesWhisperFilter()  # zero-ORT native C99 by default
segments, info = guard.transcribe(WhisperModel("base.en"), "audio.wav", vad_filter=True)
# Or filter faster-whisper get_speech_timestamps() dicts directly and convert for BatchedInferencePipeline:
kept_ts = filter_speech_timestamps(audio_16k, speech_timestamps, filter=guard)
batched_clips = guard.to_clip_timestamps(kept_ts, input_units="samples", output_format="batched")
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

### C99 SDK (`libvocal_cues`) & Embedded CLI (`zero ORT`, `zero Python`)

If your voice server or local STT binary runs in C, C++, Rust, Go, or Swift, `vocal-cues v0.2.2` packages the streaming engine as a zero-dependency ISO C99 library (`libvocal_cues.{a,so,dylib,dll,lib}`, `CMake` + `pkg-config` `vocal-cues.pc`), a standalone single-binary CLI with embedded quantized weights, and halved browser weights (`1.149 MiB` `Q4Q8` + `34.35 KiB` / `13.67 KiB` gzip zero-import WASM-SIMD128):

- **Immutable shared model (`vc_model_t`):** Load once via `vc_model_init_from_file()`, `vc_model_init_from_buffer()`, or zero-copy `vc_model_init_from_buffer_nocopy()` and share safely across `1,000+` concurrent voice streams (`35.44 MiB` RSS delta for `1,000` live `Q4Q8` rooms = `36.3 KiB`/room, or `~25.0 MiB` for `Q4`).
- **Single-core `1,115×` RT streaming & `B=4` batching (`vc_detector_t`):** Feed mono `float` (`vc_detector_accept_waveform()`) or `int16_t` (`vc_detector_accept_pcm16()`) PCM at `8`, `16`, `24`, `44.1`, or `48 kHz` in any chunk size (including `32 ms` Silero/WebRTC buffers), then pop `20 ms` frames via `vc_detector_step()` or LiveKit-style `vc_detector_step_event()` (`VC_EVENT_SPEECH_START`, `VC_EVENT_CUE_SUPPRESSED`, `VC_EVENT_SPEECH_END`) at **`0.0242–0.0268 ms / 20 ms`** (`745–826×` RT, `B=1`). For high-density servers, `vc_detector_step_batch()` / `vc_stream_step_batch_pcm()` / `vc_stream_step_batch_gate()` evaluate 4 streams together via `4×4` NEON/AVX2 kernels at **`0.0179 ms / 20 ms` frame (`1,115×` RT)** on 1 CPU core with `0.00e+00` batch parity.
- **Single-pass ASR hallucination guards:** `vc_filter_pcm_for_asr()` and `vc_filter_segment_for_asr()` decide whether a VAD segment holds real speech and mute non-speech cue frames in one pass — see the `22`-line `whisper.cpp` example (`examples/c/whisper_cpp_guard.c`) and `23`-line `sherpa-onnx` barge-in guard (`examples/c/sherpa_onnx_bargein_guard.c`).
- **Standalone embedded `1.26 MiB` CLI (`vocal-cues`) & prebuilt cross-OS CI:** Zero runtime files outside `libc`/`libm`, supporting WAV inspection, `--json`, `--filter-wav`, and `--bench` across macOS (`arm64` / `x64`), Linux (`x64`), and Windows (`MSVC x64`), built with checksums (`SHA256SUMS-native-cli.txt`) in `.github/workflows/native-cli.yml`. Default sensitivity-pruned **`Q4Q8`** (`1.149 MiB` weights -> **`1.26 MiB`** binary) clears the `5,331`-clip 13-slice held-out eval vs FP16 (`vs_non_laughter_cut` **`96.48%`** `+0.20 pp` Silero 64 ms / **`97.42%`** `+0.21 pp` TEN 64 ms, `music_singing_cut` TEN **`91.62%`** `+0.56 pp`, `clean_speech_400` **`99.75%`** `0.0 ms` delay drift, `unseen_openrir_200` **`98.99%`** `+0.50 pp`, `unseen_openrir_8khz_200` **`97.93%`**, `speech_over_music_100` **`99.0%`**); `Q8` (`2.07 MiB` CLI) stays within `<= 0.07 pp` across all `13` slices.
- **Halved browser weights (`1.149 MiB` `Q4Q8` + `34.35 KiB` WASM-SIMD128):** `vocal-cues-web`, `vocal-cues-edge`, and the Playground default to `1.149 MiB` `Q4Q8` with the freestanding `34.35 KiB` (`13.67 KiB` gzip) zero-import WASM kernel (`0.087–0.115 ms / 20 ms` in V8; `72/72` live `AudioWorklet` cough frames blocked in Chromium and WebKit).

```bash
# Build libvocal_cues + vocal-cues.pc + standalone embedded CLI
cmake -S native -B build \
  -DVOCAL_CUES_EMBED_VCBIN=/path/to/vocal_cues_v02_q4q8.vcbin
cmake --build build -j
```

```c
#include "vocal_cues_api.h"

vc_model_t *m = vc_model_init_from_file("vocal_cues_v02_q4q8.vcbin");
vc_detector_t *det = vc_detector_create(m, NULL);

vc_detector_accept_waveform(det, 16000, chunk, n_samples);
vc_event_t ev;
while (vc_detector_step_event(det, silero_vad_prob, &ev) > 0) {
    /* check ev.type and ev.gate.allow_barge_in */
}

vc_detector_destroy(det);
vc_model_free(m);
```

## Benchmarks

Across 5,331 held-out clips (zero test-split threshold tuning), the 2.4 MiB INT8 checkpoint cuts Silero v6.3 false barge-ins on VocalSound non-laughter by 96.5% at 64 ms and 98.1% at 160 ms (98.0% on TEN-VAD), cuts music and singing triggers by 82.8% / 87.5% on Silero and 92.2% / 94.4% on TEN-VAD, and cuts dog barks and alarms to 3.0% on both VADs. Real speech retention is 99.8% on clean close-mic audio (400 utterances, median +32 ms added onset delay), 98.5% in unseen reverberant rooms, 97.9% over 8 kHz reverberant telephony, and 99.0% when someone talks over background music. On VocalSound test overall (3,591 clips), the model hits 92.3% 6-class accuracy and 0.985 Laughter AP.

Full 28-category tables, rival streaming and offline comparisons (`Silero v6.3`, `TEN-VAD 1.0.6`, `OmniStreamVAD`, `OmniAED`, `Trelis/barge-in-detector`, `CED-Tiny`, `YAMNet`, `backchannel-detector`, `euphon-vad-r`, plus out-of-envelope offline notes for `BEATs` and `PANNs CNN14`), unseen meeting stress tests (`ICSI`, all four `AMI SDM` rooms, `LibriSpeech test_other`, and `FLEURS`), onset-delay percentiles, synthetic-vs-real shares, and small-sample Wilson 95% confidence intervals live in [BENCHMARKS.md](BENCHMARKS.md) and [MODEL_CARD.md](MODEL_CARD.md).

## Where it works well and where it struggles

`vocal-cues` is built for close-talking, headset, and desktop WebRTC microphones running at normal speech levels (`-45 dBFS` active RMS or louder), using the default `Q8` weights. Across unseen meeting headsets (`ICSI`), harder LibriVox speech (`LibriSpeech test_other`), and multilingual consumer recordings (`FLEURS` English, Hindi, and tonal Mandarin), `Silero + Q8` keeps 98.3% to 100% of real speech intact. Outside that envelope, a few real walls show up:

- **Very quiet, unnormalized microphones (`-55 dBFS` or quieter).** The streaming Log-Mel frontend uses fixed global normalization, so speech confidence falls as mic gain drops. Clean female utterances recorded around `-57` to `-59 dBFS` can get dropped entirely by the default `speech_confirm_threshold=0.63` unless WebRTC AGC or pre-gain brings them into normal speech levels (or you relax `speech_confirm_threshold`). If your inputs run quiet, stick with the default `Q8` weights rather than `Q4`, which degrades earlier below `-50 dBFS`.
- **Far-field conference tabletop microphones.** On unseen distant tabletop mics (`AMI SDM` across four rooms and `ICSI` PZM), false speech suppression rises to 2–3% (mostly room hum or drawn-out vowels scoring as `music_singing`) and the 90th-percentile added onset delay stretches to 100–242 ms. Turning up raw linear AGC on a noisy conference table actually widens that delay tail because it boosts the room drone along with the speaker.
- **Extreme hall reverberation (`RT60` above 1.5 seconds).** Everyday rooms up to 1.5 s stay at 96.7–100% retention, but cathedral-length tails (`> 1.5 s`, median `3.2 s` in `OpenRIR-CCBY test`) drop conditional speech retention to 89.1% (`Q8`) / 87.3% (`Q4`) as echoing vowels start looking like non-speech cues.
- **Multi-speaker bleed and lexical backchannels.** Because the gate inspects a single microphone channel, it cannot suppress a cough when someone else in the room is talking loudly into the same mic at the same moment (in real `ICSI` meetings, all 13/41 leaking headset coughs had simultaneous overlapping speech). It also filters non-speech acoustic cues and room noise rather than verbal backchannels like "yeah" or "uh-huh" — pair it with a lexical backchannel model (such as `Trelis/barge-in-detector` or `pipecat-ai/backchannel-detector`) if you need spoken-word turn filtering too.
- **Tail onset delay and small crying evaluation sets.** Median added barge-in delay is 32 ms on close-mic speech, though the 95th percentile reaches 259 ms when a turn starts with a loud inhale or mic click. Crying and sobbing has only 68 commercial-safe training clips and 21–25 held-out evaluation clips, so its `9.5%` Silero (`[2.7%, 28.9%]` 95% CI) and `23.8%` TEN-VAD (`[10.6%, 45.1%]`) rates carry wide uncertainty.
- **ShareAlike vocalization corpus.** VocalSound is licensed CC-BY-SA-4.0, which allows commercial use, though teams with strict ShareAlike policies should review it before shipping. Every other training corpus is CC0, CC-BY, or MIT.

## License and data

Code and weights are Apache-2.0. All bundled demo samples, parity fixtures, and browser playground audio shipped in this repository (`demo_bundle/` and `playground/`) are strictly `CC0-1.0` (FSD50K) and `CC-BY-4.0` (LibriSpeech, OpenRIR-CCBY) with zero ShareAlike (`CC-BY-SA`) audio redistributed in the repo. The training pool combines VocalSound (CC-BY-SA-4.0), CC0/CC-BY FSD50K clips, MUSAN music (CC-BY-4.0), LibriSpeech (CC-BY-4.0), AMI Meeting Corpus (CC-BY-4.0), and OpenRIR-CCBY room impulse responses (CC-BY-4.0 / MIT), with full split details in [MODEL_CARD.md](MODEL_CARD.md).
