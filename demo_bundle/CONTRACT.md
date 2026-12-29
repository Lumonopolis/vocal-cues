# `vocal-cues` Studio Runtime Contract (`demo_bundle/`)

Read-only verified staging bundle for the Brüel & Kjær millimetre chart-paper static HF Space.
All ONNX models, audio samples, and reference parity fixtures are real outputs from the **distilled `OpenRIR-CCBY v0.2` `VocalCuesNet`** (`3.90M` params, `8-way` Softmax CE mutually-exclusive head -> drop-in 7-class log-odds, offline distilled from `Melati-AudioSet-EAT-Large` + `CED-Base`) and **`Silero-VAD v6.3`** (`f6f4407b`, v5/v6 ONNX schema).

## 1. Drop-In ONNX Signature Guarantee
- Exposes the **exact same ONNX graph signature, shapes, sample rate, Mel frontend, and `40 ms` bounded lookahead** (`0` JS/TS code changes required when loading the updated models, `config.json`, and `parity_fixture.json`).

## 2. Model Artifacts (`models/`)
| File | Size | SHA256 Prefix | 1-Core CPU Speed (incl. Mel) | Recommended Default |
|---|---|---|---|---|
| `vocal_cues_streaming_int8.onnx` | `4.31 MiB` (`4,519,595 B`) | `5be70671` | `0.514 ms/frame` (`RTF 0.0257`) | **Primary browser WASM default** |
| `vocal_cues_streaming_fp16.onnx` | `7.48 MiB` (`7,847,677 B`) | `e5df2d7a` | `0.726 ms/frame` (`RTF 0.0363`) | Optional toggle / fallback |
| `silero_vad.onnx` | `2.10 MiB` (`2,204,103 B`) | `f6f4407b` | Companion VAD trace | `Silero-VAD v6.3` blue-ink pen |

## 3. Exact Streaming Tensor Contracts

### A. `vocal-cues` (`20 ms` / `50 Hz` frames, `16 kHz` mono PCM)
- **Frontend:** Use `packages/vocal-cues-web` (`StreamingMelExtractor`, `16 kHz`, `25 ms` Hann window `400`, `10 ms` hop `160`, `512`-pt FFT, `80`-bin Slaney Mel `64–7800 Hz`, causal left-pad `240` samples, `(log(mel + 1e-6) + 6.0) / 4.0`). Verified full `100×80` Log-Mel Python↔TS parity: **`8.345e-7`** identically in Node, Chromium, and Mobile WebKit.
- **Chunking:** Push `320` PCM samples (`20 ms`) → `2` Mel frames (`[1, 2, 80]` float32) → `1` output frame (`20 ms`).
- **ONNX Inputs (all `float32` — FP16 model wraps internal casts cleanly):**
  - `mel_chunk`: `[1, 2 * K, 80]` (for live streaming `K = 1` → `[1, 2, 80]`)
  - `h_in`: `[1, 1, 256]` (zero-initialized on reset)
  - `conv_cache_in`: `[1, 256, 248]` (zero-initialized on reset)
- **ONNX Outputs (`float32`):**
  - `cue_logits`: `[1, K, 7]` → apply `sigmoid(x)` for `[0, 1]` probabilities (`sum <= 1.0` mutually exclusive)
  - `aux_logits`: `[1, K, 2]` (`["gasp", "crying_sobbing"]`)
  - `h_out`: `[1, 1, 256]` → feed back as next `h_in`
  - `conv_cache_out`: `[1, 256, 248]` → feed back as next `conv_cache_in`
- **Bounded algorithmic lookahead:** `2` frames (`40 ms`). Output frame `i` aligns to audio timestamp `max(0, (i - 2) * 0.020) s`. Call `flush()` (feeding `[1, 4, 80]` zeros) at end-of-file to emit the final 2 frames cleanly.
- **Class order (`0..6`) and short chart-paper stroke labels:**
  - `0`: `laughter` → `laugh`
  - `1`: `sigh` → `sigh`
  - `2`: `cough` → `cough`
  - `3`: `throat_clearing` → `throat`
  - `4`: `sneeze` → `sneeze`
  - `5`: `sniff` → `sniff`
  - `6`: `breathing` → `breath`
- **Event decoding & Barge-In Gate:** Use `decodeEvents(..., { exclusive: true, offRatio: 0.50, mergeGapS: 0.28 })` and `BargeInGate` from `packages/vocal-cues-web` (all VAL-calibrated thresholds live in `config.json`). Verified strictly matched held-out test pairs (`OpenRIR-CCBY v0.2`, `0` MIT IR Survey clips):
  - **Per-class non-laughter gate (VAL-calibrated `cough/sniff/breath: 0.03, sigh/throat/sneeze: 0.06`, impulse hangover `6` / soft `2`, laughter allowed, `64 ms`):** **`95.68%`** false barge-in reduction (`68.85% -> 2.97%`, `n = 2,992`) with **`400/400` (`100.0%`)** true speech preserved.
  - **Per-class non-laughter gate (`160 ms`):** **`98.49%`** false barge-in reduction (`50.97% -> 0.77%`, `n = 2,992`) with **`400/400` (`100.0%`)** true speech preserved.
  - **Scalar non-laughter gate (`th = 0.06`, laughter allowed, `64 ms` / `160 ms`):** **`90.97%`** (`68.85% -> 6.22%`) / **`97.77%`** (`50.97% -> 1.14%`) reduction with **`400/400` (`100.0%`)** true speech preserved.
  - **All-7-cues gate (`th = 0.06`, laughter suppressed, `64 ms` / `160 ms`):** **`95.22%`** (`73.41% -> 3.51%`, `398/400` `99.5%` speech) / **`99.12%`** (`57.00% -> 0.50%`, `396/400` `99.0%` speech).

### B. `Silero-VAD v6.3` (`32 ms` chunks, `16 kHz` mono PCM; compatible with v5/v6 ONNX schema)
- **Chunking:** `512` new PCM samples prepended with the previous `64` PCM samples (zero-initialized context) → `input: [1, 576]` `float32`.
- **ONNX Inputs:** `input [1, 576]` `float32`, `state [2, 1, 128]` `float32` (zero-init), `sr []` `int64` (`16000n`).
- **ONNX Outputs:** `output [1, 1]` `float32` (speech probability in `[0, 1]`), `stateN [2, 1, 128]` `float32`.

## 4. Curated Demo Samples (`samples/`) & Attributions
All 5 clips are `16 kHz` mono `PCM_16` WAVs built exclusively from **LibriSpeech** (`CC-BY-4.0`) clean speech and **VocalSound `test`** (`CC-BY-SA-4.0`, strictly held-out speaker-disjoint split):
1. `01_dialogue_cough_bargein.wav` (`7.74 s`) — Speech + mid-pause cough (`cough@3.12–4.68 s`, `3.58 s` false barge-in 100% blocked; both speech turns pass cleanly at `1.04 s` and `5.84 s`).
2. `02_dialogue_laughter_sigh.wav` (`9.65 s`) — Speech + laughter + sigh (`laughter@2.86–4.72 s`, `sigh@5.92–6.90 s`; `6.02 s` sigh blocked, laughter allowed, both speech turns pass).
3. `03_dialogue_throat_sneeze.wav` (`8.37 s`) — Speech + throat clear + sneeze (`throat_clearing@3.02–4.60 s`, sneeze peak `0.333` at `5.06–5.40 s`; both throat clear and sneeze false barge-ins 100% blocked under `40 ms` aligned gating, both speech turns pass).
4. `04_dialogue_sniff_cough.wav` (`9.30 s`) — Speech + sniff + cough (`sniff@3.08–4.54 s`, `cough@5.04–6.60 s`; both sniff and cough blocked, AND dark-voice Turn 1 now passes naturally at `1.10 s` alongside Turn 2 at `7.64 s`!).
5. `05_clean_speech_control.wav` (`6.15 s`) — Speech with natural breaths (LibriSpeech `CC-BY-4.0` only; `detected_events_int8` empty; brief pre-speech onset breath holds gate as `cough` `0.27` at `0.90 s` under the largest-margin-over-threshold rule, delaying Turn 1 tick by `96 ms` to `1.088 s` under the default per-class gate; both speech turns retain a tick).

See `samples/manifest.json` for exact per-clip ground-truth intervals, source IDs, and verified INT8 detections, and `samples_preview_traces.png` for the reference waveform / blue VAD / red cue chart traces.

## 5. Parity Fixture (`fixtures/`)
- `fixtures/parity_clip_1s.wav` (`16,000` samples, real cough onset window) + `fixtures/parity_fixture.json` (`[100, 80]` Log-Mel reference frames, lookahead-aligned `[50, 7]` FP32 / FP16 / INT8 streaming probabilities, and `[32]` Silero-VAD v6.3 probabilities) generated on macOS ARM64 NEON (`onnxruntime` CPU).
- **Per-precision automated parity limits** (stored in `parity_fixture.json -> parity_tolerances`):
  - **Log-Mel frontend (`Python <-> JS/TS`, full `100×80` fixture):** `<= 1e-5` max abs diff (`8.345e-7` identically in Node, Chromium, and Mobile WebKit).
  - **FP32 streaming ONNX (`PyTorch <-> ORT CPU <-> ORT-Web WASM`):** `<= 1e-4` max abs diff (`1.49e-8` offline↔streaming on CPU).
  - **FP16 cross-ISA (`ARM64 NEON <-> WASM SIMD128`, 1 s fixture):** `<= 5e-4` max abs diff (1-ULP IEEE-754 FP16 spacing on `[0.5, 1)` is `2^-11 = 4.883e-4`).
  - **INT8 cross-ISA (`ARM64 SDOT <-> WASM SIMD128`, 1 s fixture):** `<= 1e-3` max abs diff (`3.12e-3` max drift vs offline FP32 over `10 s` stream).
  - **Silero-VAD v6.3 (`FP32`):** `<= 1e-4` max abs diff.
