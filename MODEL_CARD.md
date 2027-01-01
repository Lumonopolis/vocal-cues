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
- barge-in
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
- Lumonopolis/openrir-ccby
metrics:
- average_precision
- accuracy
- f1
---

# Model Card: vocal-cues (v0.2.0)

![In a staged Pipecat Playground call, a cough, singing, and a barking dog each cut the agent off mid-sentence with default VAD. With vocal-cues, the agent talks through all three and stops only when the caller speaks.](docs/assets/vocal-cues.jpg)

Voice-activity detectors trigger false barge-ins when a listener coughs, clears their throat, cries, or has music, singing, or a barking dog in the room. `vocal-cues v0.2.0` is a 1.84M-parameter causal streaming ONNX classifier (2.44 MiB INT8 / 3.54 MiB FP16) covering ten non-speech classes (`laughter`, `sigh`, `cough`, `throat_clearing`, `sneeze`, `sniff`, `breathing`, `music_singing`, `crying_sobbing`, `non_speech_alert`) plus a multi-label `speech_present` output. It runs in 0.20 ms per 20 ms frame on a single Apple M4 Max CPU core (~100× real-time, including Log-Mel extraction) with 40 ms bounded lookahead, and runs in browser WASM via `onnxruntime-web`.

## Architecture and streaming contract

Audio enters as 16 kHz mono PCM and is converted to causal 80-bin Slaney Log-Mel frames (25 ms Hann window, 10 ms hop, 512-point FFT, 64–7800 Hz, fixed log normalization). A 3-layer chunk-stateless 2D frequency stem feeds 5 dilated causal ConvNeXt blocks (`c = 208`, `k = 5`, dilations `1, 2, 4, 8, 16`) and a 2-layer unidirectional `GRU(224)`. The network is trained with a mutually exclusive 12-way `[bg, speech, 10 cues]` Softmax head plus a multi-label `aux` head (`[gasp, speech_present]`), distilled strictly on training splits from `mispeech/ced-base` (Apache-2.0) and `Scicom-intl/Melati-AudioSet-EAT-Large` (MIT) with teacher `speech_present` zeroed on verified pure non-speech clips and 25% exact digital-zero carriers for WebRTC DTX silence robustness.

Explicit-state streaming ONNX models accept `mel_chunk [1, 2*K, 80]`, `h_in [2, 1, 224]`, and `conv_cache_in [1, 208, 124]`, emitting `cue_logits [1, K, 10]`, `aux_logits [1, K, 2]` (`[:, :, 1]` = `speech_present`), `h_out`, and `conv_cache_out`. Indices `0..6` match `v0.1.x` (`laughter`, `sigh`, `cough`, `throat_clearing`, `sneeze`, `sniff`, `breathing`), followed by `7: music_singing`, `8: crying_sobbing`, and `9: non_speech_alert`.

| File | Size | 1-Core CPU Speed (Apple M4 Max) | Intended Use |
|---|---:|---:|---|
| `vocal_cues_streaming_int8.onnx` | `2.44 MiB` | `0.20 ms / 20 ms` (`~100×` RT) | Default ONNX for CPU edge pipelines and browser `onnxruntime-web` |
| `vocal_cues_streaming_fp16.onnx` | `3.54 MiB` | `0.26 ms / 20 ms` (`77×` RT) | Higher precision ONNX with FP32 I/O wrappers |
| `vocal_cues_streaming_fp32.onnx` | `7.05 MiB` | `0.26 ms / 20 ms` (`76×` RT) | Reference parity ONNX (`1.49e-8` vs offline FP32) |
| `vocal_cues_offline_fp16.onnx` | `3.55 MiB` | batch mode | Whole-file ONNX analysis |
| `vocal_cues_v02_q8.vcbin` | `1.98 MiB` | `0.055 ms / 20 ms` (`364×` RT) | Default zero-ORT native C99 & WASM-SIMD128 weights |
| `vocal_cues_v02_q4q8.vcbin` | `1.20 MiB` | `0.044 ms / 20 ms` (`455×` RT) | Compact mixed Q4/Q8 native C99 & WASM-SIMD128 weights |
| `vocal_cues_v02_q4.vcbin` | `0.84 MiB` | `0.023 ms / 20 ms` (`873×` RT) | Ultra-compact Q4 native C99 & Cloudflare Workers WASM weights |
| `vocal_cues_v02_fp16.vcbin` | `3.58 MiB` | `0.081 ms / 20 ms` (`247×` RT) | Reference FP16 native C99 & WASM-SIMD128 weights |

## Held-out evaluation (5,331 unseen clips, zero test-split tuning)

All thresholds and gate parameters (`speech_confirm_threshold = 0.63`, background-only `speech_override_threshold = 0.86` for `music_singing` and `non_speech_alert`, `speech_history_frames = 1`, 4-frame impulse / 2-frame breath hangover, laughter allowed) are frozen strictly on validation splits before evaluating held-out test splits on the exported 2.44 MiB INT8 ONNX model.

| Benchmark Slice | `Silero v6.3` (`64 / 160 ms`) | `Silero + vocal-cues v0.2.0` | `TEN-VAD 1.0.6` (`64 / 160 ms`) | `TEN + vocal-cues v0.2.0` |
|---|---:|---:|---:|---:|
| VocalSound non-laughter (`n = 2,992`) false barge-in cut | — | **`96.5% / 98.1%`** | — | **`98.0%`** (`64 ms`) |
| Music & singing (`n = 250`, 5 categories) false barge-in cut | — | **`82.8% / 87.5%`** | — | **`92.2% / 94.4%`** |
| Singing only (`FSD50K eval`, `n = 50`) | `76.0% / 62.0%` | **`12.0% / 8.0%`** | `98.0% / 98.0%` | **`12.0% / 10.0%`** |
| Dog bark & alarms (`FSD50K eval`, `n = 100`) | `15.0% / 7.0%` | **`3.0% / 1.0%`** | `66.0% / 64.0%` | **`3.0% / 2.0%`** |
| Crying & sobbing (`FSD50K eval`, `n = 21`) | `28.6% / 23.8%` | **`9.5% / 9.5%`** (`2/21`) | `90.5% / 90.5%` | **`23.8% / 19.1%`** (`5/21`) |
| Clean speech kept (`n = 400`, LibriSpeech + AMI) | `100.0% / 100.0%` | **`99.8% / 99.5%`** (med `+32 ms`, p95 `+259 ms`) | `100.0% / 100.0%` | **`99.8% / 99.5%`** |
| Unseen `OpenRIR-CCBY` reverberant speech (`n = 200`) | `99.5% / 99.5%` | **`98.5%`** kept (`98.0% / 96.5%` abs) | `100.0% / 100.0%` | **`98.5%`** kept (`98.5% / 97.5%` abs) |
| Unseen `OpenRIR-CCBY` + `8 kHz` telephony (`n = 200`) | `96.5% / 94.5%` | **`97.9%`** kept (`94.5% / 92.5%` abs) | `97.5% / 96.0%` | `96.9%` kept (`94.5% / 91.0%` abs) |
| Speech over background music (`n = 100`, SNR 5–12 dB) | `100.0% / 100.0%` | **`99.0% / 99.0%`** | `100.0% / 100.0%` | **`99.0% / 99.0%`** |

On VocalSound test overall (`n = 3,591`), `v0.2.0` reaches 92.34% 6-class accuracy and 0.9854 Laughter AP. Full 28-category breakdowns and rival comparisons (`OmniStreamVAD`, `OmniAED`, `CED-Tiny`, `YAMNet`, `backchannel-detector`, `euphon-vad-r`) are in [BENCHMARKS.md](BENCHMARKS.md).

## Training data and provenance

| Corpus | License | Split discipline |
|---|---|---|
| VocalSound (Gong et al., ICASSP 2022) | `CC-BY-SA-4.0` | Official speaker-disjoint train / val / test |
| FSD50K (Fonseca et al.) | `CC0-1.0` and `CC-BY-3.0/4.0` only | Per-clip license filter (NC and Sampling+ dropped); uploader-disjoint dev / eval |
| MUSAN Music (Snyder et al. / LiveKit mirror) | `CC-BY-4.0` | Disjoint train (`2,166`), val (`199`), and test (`100`: 50 vocal, 50 instrumental) |
| LibriSpeech | `CC-BY-4.0` | `train-clean-100` (eval speakers excluded) / `dev-clean` / `test-clean` |
| AMI Meeting Corpus (`ihm`) | `CC-BY-4.0` | Eval meeting IDs excluded from train |
| OpenRIR-CCBY room impulse responses | `CC-BY-4.0` / `MIT` | 1,052 train RIRs (66 rooms), 195 val (15 rooms), 247 disjoint test RIRs (22 unseen rooms) |

No CC-BY-NC, Sampling+, or unlicensed room-IR archives are used.

## Limitations

On clean speech, median added onset delay is 32 ms, while the 95th percentile reaches 259 ms when a turn opens with a sharp inhale or mic click that briefly scores as a breath or cough; raising `cue_suppress_threshold` or lowering `speech_confirm_threshold` trims tail delay. Crying and sobbing has only 68 CC0/CC-BY training clips in FSD50K and 21 held-out eval clips (leaving 2/21 leaks on Silero and 5/21 on TEN-VAD). In heavy multi-source field recordings with distant microphones, larger offline audio taggers still lead on clip-level mAP.
