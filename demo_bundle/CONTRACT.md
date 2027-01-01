# `vocal-cues` v0.2.0 Studio Runtime Contract (`demo_bundle/`)

Read-only verified staging bundle for the browser WASM demo and static Hugging Face Space.
All ONNX models, audio samples, and reference parity fixtures are real outputs from **`vocal-cues v0.2.0`** (`1,840,566` deploy params, 12-way `[bg, speech, 10 cues]` Softmax CE + multi-label `speech_present` aux head, distilled strictly on training splits from `CED-Base` + `Melati-AudioSet-EAT-Large`) and **`Silero-VAD v6.3`** (`f6f4407b`, v5/v6 ONNX schema).

## 1. Model Artifacts (`models/`)
| File | Size | SHA256 Prefix | 1-Core M4 Max Speed (incl. Mel) | Recommended Default |
|---|---|---|---|---|
| `vocal_cues_streaming_int8.onnx` | `2.437 MiB` (`2,555,715 B`) | `48753ced` | `0.20 ms/frame` (`0.190–0.198 ms`, `~100×` RT) | **Primary browser WASM & edge CPU default** |
| `vocal_cues_streaming_fp16.onnx` | `3.541 MiB` (`3,712,890 B`) | `03023368` | `0.261 ms/frame` (`RTF 0.0130×`) | Higher-precision FP16 toggle |
| `silero_vad.onnx` | `2.102 MiB` (`2,204,103 B`) | `f6f4407b` | Companion VAD trace | `Silero-VAD v6.3` blue-ink pen |

## 2. Exact Streaming Tensor Contracts

### A. `vocal-cues v0.2.0` (`20 ms` / `50 Hz` frames, `16 kHz` mono PCM)
- **Frontend:** Use `packages/vocal-cues-web` (`StreamingMelExtractor`, `16 kHz`, `25 ms` Hann window `400`, `10 ms` hop `160`, `512`-pt FFT, `80`-bin Slaney Mel `64–7800 Hz`, causal left-pad `240` samples, `(log(mel + 1e-6) + 6.0) / 4.0`). Verified full `100×80` Log-Mel Python↔TS parity: **`8.345e-7`**.
- **Chunking:** Push `320` PCM samples (`20 ms`) → `2` Mel frames (`[1, 2, 80]` float32) → `1` output frame (`20 ms`).
- **ONNX Inputs (all `float32` — FP16 model wraps internal casts cleanly):**
  - `mel_chunk`: `[1, 2 * K, 80]` (for live streaming `K = 1` → `[1, 2, 80]`)
  - `h_in`: `[2, 1, 224]` (2-layer UniGRU state, zero-initialized on reset)
  - `conv_cache_in`: `[1, 208, 124]` (5-block dilated ConvNeXt-TCN ring buffer, zero-initialized on reset)
- **ONNX Outputs (`float32`):**
  - `cue_logits`: `[1, K, 10]` → `sigmoid(x)` gives `[0, 1]` probabilities (`sum <= 1.0`, mutually exclusive)
  - `aux_logits`: `[1, K, 2]` → `sigmoid(x)` gives `[gasp, speech_present]` (`aux_logits[:, :, 1]` drives `speech_confirm` and background `speech_override`)
  - `h_out`: `[2, 1, 224]` → feed back as next `h_in`
  - `conv_cache_out`: `[1, 208, 124]` → feed back as next `conv_cache_in`
- **Bounded algorithmic lookahead:** `2` frames (`40 ms`). Output frame `i` aligns to audio timestamp `max(0, (i - 2) * 0.020) s`. Call `flush()` (feeding `[1, 4, 80]` zeros) at end-of-file to emit the final 2 frames cleanly.
- **Class order (`0..9`) and short chart-paper stroke labels (`0..6` unchanged from v0.1):**
  - `0`: `laughter` → `laugh` (unsuppressed by default; dominant laughter `raw_l >= 0.55` & `raw_l > 2.5 * max(other)` passes `speech_confirm`)
  - `1`: `sigh` → `sigh`
  - `2`: `cough` → `cough`
  - `3`: `throat_clearing` → `throat`
  - `4`: `sneeze` → `sneeze`
  - `5`: `sniff` → `sniff`
  - `6`: `breathing` → `breath`
  - `7`: `music_singing` → `music` (background-overridable when `speech_present >= 0.86`)
  - `8`: `crying_sobbing` → `cry`
  - `9`: `non_speech_alert` → `alert` (background-overridable when `speech_present >= 0.86`)
- **Event decoding & Barge-In Gate:** Use `decodeEvents(..., { exclusive: true, offRatio: 0.50, mergeGapS: 0.28 })` and `BargeInGate` from `packages/vocal-cues-web` (`0.2.0`). All VAL-frozen defaults live in `config.json`:
  - `speech_confirm_threshold = 0.63`, `speech_override_threshold = 0.86` (applied to `["music_singing", "non_speech_alert"]` only), `speech_history_frames = 1`.
  - `class_thresholds`: `{cough: 0.06, sigh: 0.14, throat_clearing: 0.06, sneeze: 0.06, sniff: 0.08, breathing: 0.16, music_singing: 0.16, crying_sobbing: 0.08, non_speech_alert: 0.18}`.
  - `class_hangover_frames`: `{cough: 4, throat_clearing: 4, sneeze: 4, sniff: 4, crying_sobbing: 4, non_speech_alert: 4, sigh: 2, breathing: 2, music_singing: 2}`.
  - **Space / Browser integration note (`engine.js`):** pass `gruLayers: s.gru_layers ?? 2` to `StreamingVocalCues`, record `f.speechProb` per frame, and pass `speechProb` into `gate.pushFrame(cue, speechProb)` plus `speechConfirmThreshold`, `speechOverrideThreshold`, `speechOverrideClasses`, and `speechHistoryFrames` from `config.json` (do NOT pass `cueSuppressThreshold` when using per-class defaults).

### B. `Silero-VAD v6.3` (`32 ms` chunks, `16 kHz` mono PCM; v5/v6 ONNX schema)
- **Chunking:** `512` new PCM samples prepended with the previous `64` PCM samples (zero-initialized context) → `input: [1, 576]` `float32`.
- **ONNX Inputs:** `input [1, 576]` `float32`, `state [2, 1, 128]` `float32`, `sr []` `int64` (`16000n`).
- **ONNX Outputs:** `output [1, 1]` `float32`, `stateN [2, 1, 128]` `float32`.

## 3. Held-Out Gate-1 Summary (`gate1_v02_int8_rivals.json`, `5,331` Unseen Clips)
- **VocalSound test (`3,591` clips):** `92.34%` 6-class accuracy, `0.9854` laughter AP; non-laughter false barge-in cut **`96.54%` (`64 ms`) / `98.09%` (`160 ms`)** on `Silero v6.3` and **`97.96%`** on `TEN-VAD v1.0.6`.
- **`music_singing` (`singing`, `musan_vocal`, `musan_instr`, `piano`, `guitar`):** **`82.76%` (`64 ms`) / `87.50%` (`160 ms`)** cut on `Silero v6.3` and **`92.18%` / `94.38%`** on `TEN-VAD`.
- **`non_speech_alert` (`dog_bark`, `alarm_siren`, `64 ms`):** **`3.0%`** Silero / **`3.0%`** TEN (down from `15%` / `66%` raw).
- **`crying_sobbing` (`n = 21`, `64 ms`):** **`9.52%`** (`2/21`) Silero / **`23.81%`** (`5/21`) TEN (down from `28.6%` / `90.5%` raw).
- **Speech controls:** clean (`n = 400`) **`99.75%`** Silero & TEN (`+32.0 ms` median / `+259.2 ms` p95 added delay); unseen `OpenRIR-CCBY test` (`n = 200`) **`98.49%`** Silero / **`98.50%`** TEN (`8 kHz`: `97.93%`); speech-over-music (`n = 100`, SNR `5–12 dB`) **`99.0%`** Silero & TEN.

## 4. Parity Fixture (`fixtures/`)
- `fixtures/parity_clip_1s.wav` (`16,000` samples, real cough onset) + `fixtures/parity_fixture.json` (`[100, 80]` Log-Mel, lookahead-aligned `[50, 10]` FP32/FP16/INT8 cue probs, `[50]` `speech_present` probs, and `[32]` Silero-VAD v6.3 probs).
- **Measured CPU offline↔streaming parity (`10 s` stream):** FP32 `1.49e-8` cue / `0.0` `speech_present`, FP16 `1.44e-3` / `6.52e-4`, INT8 `8.82e-3` / `3.75e-3`.
