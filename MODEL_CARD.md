---
license: apache-2.0
library_name: onnx
pipeline_tag: audio-classification
language:
- multilingual
tags:
- audio
- sound-event-detection
- voice-activity-detection
- vocalization-detection
- streaming
- onnx
- wasm
- webrtc
- pipecat
- livekit
datasets:
- YuxinXie/VocalSound
- philgzl/fsd50k
- openslr/librispeech_asr
- edinburghcstr/ami
metrics:
- average_precision
- accuracy
- f1
---

# Model Card: vocal-cues

![Voice assistant receives three audio segments — speech, cough, speech. The speech detector alone stops on all three. With the vocal-cues model, it stops only on speech and keeps talking through the cough.](docs/assets/vocal-cues-hero.png)

Voice-activity detectors trigger false barge-ins when a listener coughs, sighs, or clears their throat. `vocal-cues` is a 3.90M-parameter causal streaming audio classifier (4.3 MiB INT8 / 7.5 MiB FP16 ONNX) for seven non-speech human vocalizations and breath intakes (`laughter`, `sigh`, `cough`, `throat_clearing`, `sneeze`, `sniff`, `breathing`). It's built as a companion gate that suppresses non-laughter interruptions by default, with optional laughter gating. On a single Apple M4 Max CPU core, the INT8 model runs in 0.51 ms per 20 ms frame (0.73 ms for FP16) with 40 ms bounded lookahead; the same ONNX graphs run in browser WASM via `onnxruntime-web`.

## Architecture and streaming contract

Audio enters as 16 kHz mono PCM and is converted to causal 80-bin Slaney Log-Mel frames (25 ms Hann window, 10 ms hop, 512-point FFT, 64–7800 Hz, fixed log normalization). A chunk-stateless 2D frequency stem feeds 10 dilated causal ConvNeXt blocks (`k = 5`, 4.98 s receptive field) and a 1-layer unidirectional `GRU(256)` with a mutually exclusive 8-way `[background + 7 cues]` head and two auxiliary heads (`gasp`, `crying_sobbing`), distilled offline on training splits from `mispeech/ced-base` (Apache-2.0) and `Scicom-intl/Melati-AudioSet-EAT-Large` (MIT). Explicit-state streaming ONNX models accept `mel_chunk [1, 2*K, 80]`, `h_in [1, 1, 256]`, and `conv_cache_in [1, 256, 248]`, emitting `cue_logits [1, K, 7]`, `aux_logits [1, K, 2]`, `h_out`, and `conv_cache_out` (indices `0..6`: `laughter`, `sigh`, `cough`, `throat_clearing`, `sneeze`, `sniff`, `breathing`).

| File | Size | 1-Core CPU Speed (Apple M4 Max) | Intended Use |
|---|---|---|---|
| `vocal_cues_streaming_int8.onnx` | `4.3 MiB` | `0.51 ms / 20 ms` | Default for CPU edge pipelines and browser WASM |
| `vocal_cues_streaming_fp16.onnx` | `7.5 MiB` | `0.73 ms / 20 ms` | Higher precision with FP32 I/O wrappers |
| `vocal_cues_streaming_fp32.onnx` | `14.9 MiB` | `0.63 ms / 20 ms` | Reference parity model |
| `vocal_cues_offline_fp16.onnx` | `7.5 MiB` | batch mode | Whole-file analysis |

## Held-out test evaluation

All thresholds are recalibrated strictly on validation splits before evaluating held-out test splits. Every barge-in metric is paired with its speech retention rate at the same threshold, VAD window, and laughter policy (2,992 non-laughter / 3,591 total VocalSound test clips, and 400 held-out LibriSpeech/AMI utterances, where a turn is counted as kept when the gated stream fires a consecutive 64 ms or 160 ms run within that utterance; added onset delay is reported in [BENCHMARKS.md](BENCHMARKS.md)).

| Policy | Operating point | Window | False barge-in (raw -> gated) | Reduction | Speech preserved (within-utterance run) |
|---|---|---|---|---|---|
| Default per-class (`n = 2,992`) | per-class validation-calibrated, laughter allowed | `64 ms` | `68.9% -> 3.0%` | `95.7%` | `100.0%` (`400/400`; med `+96 ms`, p95 `+290 ms`) |
| Default per-class (`n = 2,992`) | per-class validation-calibrated, laughter allowed | `160 ms` | `51.0% -> 0.8%` | `98.5%` | `100.0%` (`400/400`; med `+96 ms`, p95 `+320 ms`) |
| Scalar option (`n = 2,992`) | `th 0.06`, validation-calibrated, laughter allowed | `64 ms` | `68.9% -> 6.2%` | `91.0%` | `100.0%` (`400/400`; med `+64 ms`, p95 `+256 ms`) |
| Scalar option (`n = 2,992`) | `th 0.06`, validation-calibrated, laughter allowed | `160 ms` | `51.0% -> 1.1%` | `97.8%` | `100.0%` (`400/400`; med `+64 ms`, p95 `+288 ms`) |
| All 7 classes (`n = 3,591`) | `th 0.06`, validation-calibrated, laughter gated | `64 ms` | `73.4% -> 3.5%` | `95.2%` | `99.5%` (`398/400`) |
| All 7 classes (`n = 3,591`) | `th 0.06`, validation-calibrated, laughter gated | `160 ms` | `57.0% -> 0.5%` | `99.1%` | `99.0%` (`396/400`) |

On VocalSound test (n = 3,591) the model reaches 0.985 Laughter AP and 92.3% 6-class accuracy. On FSD50K eval (n = 8,403 CC0/CC-BY clips) it scores 0.554 Laughter AP and 0.484 5-class mAP. On 120 held-out pause-spliced dialogue streams it reaches 0.808 frame mAP and 0.735 event overlap F1 with a 59 ms median onset error. Per-class breakdowns, dark-room/telephony stress tests, overlapping-speech streams, clean-speech false-positive rates, and cross-ISA WASM parity tolerances are in [BENCHMARKS.md](BENCHMARKS.md).

## Training data and provenance

| Corpus | License | Split discipline |
|---|---|---|
| VocalSound (Gong et al., ICASSP 2022) | `CC-BY-SA-4.0` | Official speaker-disjoint train / val / test |
| FSD50K (Fonseca et al.) | `CC0-1.0` and `CC-BY-3.0/4.0` only | Per-clip license filter (NC and Sampling+ dropped); uploader-disjoint dev / eval |
| LibriSpeech | `CC-BY-4.0` | `train-clean-100` / `dev-clean` / `test-clean` |
| AMI Meeting Corpus (`ihm`) | `CC-BY-4.0` | Eval meeting IDs excluded from train |
| OpenRIR-CCBY room impulse responses | `CC-BY-4.0` / `MIT` | 1,052 train RIRs (66 rooms); 247 disjoint test RIRs (22 unseen rooms) |

No CC-BY-NC, Sampling+, or unlicensed room-IR archives are used. Full clip counts and DOIs are in [BENCHMARKS.md](BENCHMARKS.md).

## Limitations

In noisy multi-source field audio (FSD50K eval) with overlapping music, crowds, or distant microphones, quiet sighs and breathing are harder to separate than close-mic vocalizations, and larger offline classifiers still lead. With 40 ms lookahead, vocalizations preceded by soft 200–400 ms inhales lock onto the main acoustic burst and can lag strict 200 ms onset collars. Breaths at the start of a speech turn can briefly score as cough or throat-clear, delaying a barge-in — on the 400 held-out turns under the default per-class gate, the added onset delay is median +96 ms, p95 +290 ms at 64 ms and +320 ms at 160 ms. Raising `cue_suppress_threshold` or shortening breath hangover relaxes this trade-off.
