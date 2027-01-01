# vocal-cues Benchmarks & Ablations (`v0.2.0`)

Deterministic zero-leakage evaluation log for `vocal-cues`. Every model checkpoint, per-class threshold, `speech_confirm_threshold`, and `speech_override_threshold` is frozen strictly on validation splits before evaluating held-out test splits on the exact exported **`2.437 MiB` `vocal_cues_streaming_int8.onnx`** (`48753ced`, zero PyTorch).

## 1. Zero-Leakage Data & Commercial-Safe Provenance

- **VocalSound (`CC-BY-SA-4.0`):** Official speaker-disjoint splits (`train = 15,531`, `val = 1,855`, `test = 3,591`).
- **FSD50K (`CC0-1.0` + `CC-BY-3.0/4.0` only):** Per-clip license whitelist drops all `6,041` `CC-BY-NC-3.0` and `1,777` `Sampling+ 1.0` clips (`15.3%` dropped), keeping `31,566` train, `3,090` val, and `8,403` eval clips (`0` uploader overlap). All non-speech evaluation categories additionally exclude clips carrying any `Speech` subclass co-label.
- **MUSAN Music (`CC-BY-4.0`):** Disjoint `train = 2,166` (`544` vocal, `1,622` instrumental), `val = 199`, and `test = 100` (`50` vocal, `50` instrumental).
- **Speech Controls (`CC-BY-4.0`):** `LibriSpeech` (`train = 7,500` excluding all eval speakers, `val = 1,600`, `test = 1,600` across `25/40` `test-clean` speakers) and `AMI` (`train = 4,500` excluding eval meetings, `val = 1,000`, `test = 1,500` — note: `ami/manifest_test.json` draws all `1,500` close-mic IHM clips from a single 4-speaker test room `EN2002a/b/c`; all 4 unseen AMI test rooms `EN2002/ES2004/IS1009/TS3003` and 4 unseen `ICSI` meetings are evaluated separately in Sec. 10).
- **OpenRIR-CCBY (`CC-BY-4.0` / `MIT`, `0` MIT IR Survey clips):** Room-disjoint splits (`train = 1,052` RIRs / `66` rooms, `val = 195` RIRs / `15` rooms, `test = 247` RIRs / `22` unseen rooms; `0` room overlap).
- **Offline Teacher Distillation (TRAIN SPLITS ONLY, `val_or_test_touched = false`):** `61,263` training clips scored by `mispeech/ced-base` (`Apache-2.0`, 13-ch targets + 768-d embeddings + `130,145` sliding windows) and `11,825` FSD50K/AMI clips blended 50/50 with `Scicom-intl/Melati-AudioSet-EAT-Large` (`MIT`). Teacher `speech_present` (ch 11) is strictly zeroed on verified pure non-speech training clips so AudioSet co-labels on singing, crying, and sneezes never contaminate the `speech_present` head.

## 2. `v0.2.0` vs `v0.1.1` Summary (`5,331` Unseen Held-Out Clips, Exported INT8 ONNX)

All barge-in evaluations warm up every VAD with `500 ms` of `-60 dB` room tone (matching a live call floor) and measure exact consecutive `64 ms` (`2 × 32 ms` Silero / `4 × 16 ms` TEN-VAD) and `160 ms` (`5 × 32 ms` / `10 × 16 ms`) runs (`bench/gate1_v02_int8_rivals.json`).

| Metric | `v0.1.1` (`4.31 MiB` INT8) | **`v0.2.0` (`2.44 MiB` INT8)** | Delta |
|---|---:|---:|---:|
| Streaming INT8 ONNX size | `4.31 MiB` | **`2.437 MiB`** | **`-43.5%`** |
| Streaming FP16 ONNX size | `7.48 MiB` | **`3.541 MiB`** | **`-52.7%`** |
| 1-core M4 Max streaming speed (incl. Mel) | `0.514 ms / 20 ms` | **`0.20 ms / 20 ms`** (`0.190–0.198 ms`, `~100×` RT) | **`2.6×` faster** |
| `VocalSound test` (`3,591`) 6-class acc / Laughter AP | `92.34%` / `0.9846` | **`92.34%` / `0.9854`** | Parity at half size |
| `VocalSound` non-laughter cut (`Silero v6.3` `64 / 160 ms`) | `95.7% / 98.5%` | **`96.54% / 98.09%`** | `+0.84 / -0.41 pts` |
| `VocalSound` non-laughter cut (`TEN-VAD 1.0.6` `64 ms`) | `95.8%` | **`97.96%`** | **`+2.16 pts`** |
| `music_singing` cut (`Silero v6.3` `64 / 160 ms`) | `~56%` | **`82.76% / 87.50%`** | **`+27–31 pts`** |
| `music_singing` cut (`TEN-VAD 1.0.6` `64 / 160 ms`) | `~31%` | **`92.18% / 94.38%`** | **`+61–63 pts`** |
| `non_speech_alert` (`dog_bark` + `alarm_siren`, `64 ms`) | Silero `3.0%` / TEN `38.0%` | **Silero `3.0%` / TEN `3.0%`** | **`-35.0 pts` TEN** |
| `crying_sobbing` (`n = 21`, `64 ms`) | Silero `12.0%` / TEN `60.0%` | **Silero `9.52%` (`2/21`) / TEN `23.81%` (`5/21`)** | **`-36.2 pts` TEN** |
| Clean speech kept (`n = 400`, `64 ms`) | `100.0%` | **`99.75%` Silero / `99.75%` TEN** | `-0.25 pts` |
| Clean speech added barge-in delay (`median / p95`) | `+96 ms / +290 ms` | **`+32.0 ms / +259.2 ms`** | **`3×` lower median** |
| Unseen `OpenRIR-CCBY test` speech (`n = 200`, `64 ms`) | **`86.2%`** | **`98.49%` Silero / `98.50%` TEN** | **`+12.3 pts` fix** |
| Unseen `OpenRIR-CCBY` + `8 kHz` telephony (`n = 200`) | `97.5%` (`85.5%` on v5) | **`97.93%` Silero** | Hardened default |
| Speech over background music (`n = 100`, SNR `5–12 dB`) | untested | **`99.0%` Silero / `99.0%` TEN** | New capability |

## 3. Full 28-Category Held-Out INT8 ONNX Matrix (`5,331` Unseen Clips, `bench/gate1_v02_int8_rivals.json`)

Default VAL-frozen `BargeInGate`: `speech_confirm_threshold = 0.63`, `speech_override_threshold = 0.86` (applied to `music_singing` and `non_speech_alert` only), `speech_history_frames = 1`, `class_thresholds = {cough: 0.06, sigh: 0.14, throat_clearing: 0.06, sneeze: 0.06, sniff: 0.08, breathing: 0.16, music_singing: 0.16, crying_sobbing: 0.08, non_speech_alert: 0.18}`, `class_hangover_frames = 4` (`80 ms`) on impulses/crying/alerts and `2` (`40 ms`) on sigh/breathing/music, laughter allowed.

| Category | `n` | `Silero v6.3` `64 / 160` | **`Silero + v0.2.0`** `64 / 160` | `TEN-VAD 1.0.6` `64 / 160` | **`TEN + v0.2.0`** `64 / 160` |
|---|---:|---:|---:|---:|---:|
| `vs_full_cough` | `598` | `65.9% / 41.0%` | **`1.7% / 1.2%`** | `99.3% / 96.2%` | **`1.8% / 1.0%`** |
| `vs_full_sigh` | `598` | `64.2% / 52.5%` | **`3.0% / 1.5%`** | `94.5% / 88.5%` | **`2.7% / 1.5%`** |
| `vs_full_sneeze` | `598` | `78.6% / 66.7%` | **`3.5% / 1.2%`** | `97.8% / 93.3%` | **`2.8% / 1.5%`** |
| `vs_full_sniff` | `599` | `36.4% / 14.7%` | **`1.5% / 0.3%`** | `76.1% / 57.3%` | **`0.8% / 0.3%`** |
| `vs_full_throat_clearing` | `599` | `78.8% / 61.4%` | **`1.5% / 0.3%`** | `99.7% / 98.0%` | **`1.3% / 0.7%`** |
| `vs_full_laughter` (allowed by default) | `599` | `93.8% / 85.1%` | `83.5% / 72.3%` | `99.8% / 98.5%` | `94.2% / 90.8%` |
| `fsd_cough` | `50` | `64.0% / 36.0%` | **`0.0% / 0.0%`** | `92.0% / 88.0%` | **`4.0% / 0.0%`** |
| `fsd_sneeze` | `45` | `77.8% / 68.9%` | **`6.7% / 2.2%`** | `100.0% / 100.0%` | **`8.9% / 4.4%`** |
| `fsd_sigh_gasp` | `50` | `44.0% / 18.0%` | **`0.0% / 0.0%`** | `90.0% / 88.0%` | **`2.0% / 0.0%`** |
| `fsd_breathing` | `50` | `26.0% / 8.0%` | **`0.0% / 0.0%`** | `66.0% / 64.0%` | **`0.0% / 0.0%`** |
| `fsd_crying_sobbing` | `21` | `28.6% / 23.8%` | **`9.5% / 9.5%`** | `90.5% / 90.5%` | **`23.8% / 19.1%`** |
| `dog_bark` | `50` | `22.0% / 10.0%` | **`6.0% / 2.0%`** | `82.0% / 82.0%` | **`4.0% / 2.0%`** |
| `alarm_siren` | `50` | `8.0% / 4.0%` | **`0.0% / 0.0%`** | `50.0% / 46.0%` | **`2.0% / 2.0%`** |
| `singing` (no Speech co-label) | `50` | `76.0% / 62.0%` | **`12.0% / 8.0%`** | `98.0% / 98.0%` | **`12.0% / 10.0%`** |
| `musan_music_vocal` | `50` | `34.0% / 26.0%` | **`8.0% / 4.0%`** | `74.0% / 64.0%` | **`6.0% / 4.0%`** |
| `musan_music_instr` | `50` | `26.0% / 16.0%` | **`2.0% / 2.0%`** | `64.0% / 56.0%` | **`4.0% / 4.0%`** |
| `piano` | `50` | `16.0% / 8.0%` | **`6.0% / 2.0%`** | `54.0% / 44.0%` | **`6.0% / 0.0%`** |
| `guitar` | `50` | `22.0% / 16.0%` | **`2.0% / 0.0%`** | `68.0% / 58.0%` | **`0.0% / 0.0%`** |
| `keyboard_typing` *(zero added class)* | `50` | `2.0% / 0.0%` | **`0.0% / 0.0%`** | `14.0% / 2.0%` | **`0.0% / 0.0%`** |
| `door_slam` *(zero added class)* | `50` | `6.0% / 4.0%` | **`2.0% / 0.0%`** | `42.0% / 22.0%` | **`0.0% / 0.0%`** |
| `doorbell` *(zero added class)* | `24` | `0.0% / 0.0%` | **`0.0% / 0.0%`** | `33.3% / 25.0%` | **`0.0% / 0.0%`** |
| `mic_tap_knock` *(zero added class)* | `50` | `4.0% / 0.0%` | **`0.0% / 0.0%`** | `34.0% / 8.0%` | **`2.0% / 0.0%`** |
| `applause_clapping` *(zero added class)* | `50` | `2.0% / 0.0%` | **`0.0% / 0.0%`** | `24.0% / 10.0%` | **`0.0% / 0.0%`** |
| `finger_snapping` *(zero added class)* | `50` | `0.0% / 0.0%` | **`0.0% / 0.0%`** | `8.0% / 0.0%` | **`0.0% / 0.0%`** |
| **`SPEECH_clean_400`** (LibriSpeech + AMI) | `400` | `100.0% / 100.0%` | **`99.8% / 99.5%`** | `100.0% / 100.0%` | **`99.8% / 99.5%`** |
| **`SPEECH_unseen_openrir_200`** (22 unseen rooms) | `200` | `99.5% / 99.5%` | **`98.0% / 96.5%`** (`98.5%` kept) | `100.0% / 100.0%` | **`98.5% / 97.5%`** (`98.5%` kept) |
| **`SPEECH_openrir_8khz_200`** (reverb + 8 kHz) | `200` | `96.5% / 94.5%` | **`94.5% / 92.5%`** (`97.9%` kept) | `97.5% / 96.0%` | **`94.5% / 91.0%`** (`96.9%` kept) |
| **`SPEECH_over_musan_music_100`** (SNR 5–12 dB) | `100` | `100.0% / 100.0%` | **`99.0% / 99.0%`** | `100.0% / 100.0%` | **`99.0% / 99.0%`** |

### FSD50K Eval (`7,339` Active Commercial-Safe Clips, `bench/eval_v02_results.json`)
Per-class AP: `music_singing 0.7186`, `cough 0.7019`, `sneeze 0.6691`, `laughter 0.6334`, `non_speech_alert 0.4500`, `sigh 0.3885`, `crying_sobbing 0.3166`, `breathing 0.3010`.

## 4. Comparison Against Streaming VADs, Offline Audio Taggers, and Backchannel Models

Measured locally on the same commercial-safe evaluation pool (full rival matrix in `GATE0_DEMAND_RIVALS.md`):

| Model | License | Streaming? | Size | 1-Core CPU Speed (M4 Max) | Measured Barge-In Limitation |
|---|---|---|---:|---:|---|
| **`Silero VAD v6.3`** | `MIT` | Yes (`32 ms`) | `2.1 MiB` | `0.08 ms / 32 ms` | Fires on `64–79%` of vocal cues, `76%` singing, `26–34%` MUSAN music, `29%` crying, `22%` dog bark (`64 ms`). |
| **`TEN-VAD v1.0.6`** | Custom permissive | Yes (`16 ms`) | `~0.3 MiB` | `0.14 ms / 16 ms` | Fires on `76–100%` of vocal cues, `54–98%` music/singing, `91%` crying, `82%` dog bark, `50%` alarms. |
| **`OmniStreamVAD`** (`FireRedVAD`) | `Apache-2.0` | Yes (`10 ms`) | `2.2 MiB` | `1.57 ms / 10 ms` (`RTF 0.157×`) | Fires on `66–100%` of vocal cues, `100%` singing, `96%` crying, `66%` dog bark, `36–42%` MUSAN music. |
| **`OmniAED`** (`FireRedVAD`) | `Apache-2.0` | No (offline) | `2.2 MiB` | Batch only | Labels `63.3%` coughs, `100%` laughter, `100%` crying, `68%` dog bark, and `68%` singing as speech. |
| **`mispeech/ced-tiny`** | `Apache-2.0` | No (clip ViT) | `6.37 MiB` | `5.14 ms / 1 s` | Collapses at causal `160 ms` onset (`17.5%` cough, `15.0%` sigh, `17.5%` sneeze, `7.5%` sniff, `12.5%` throat clear). |
| **`YAMNet` ONNX** | `Apache-2.0` | No (`975 ms`) | `15.32 MiB` | `4.21 ms / 975 ms` | Collapses at causal `160 ms` onset (`39.5%` avg non-laughter recall). |
| **`pipecat-ai/backchannel-detector`** | `BSD-2-Clause` | Yes (`32 ms`) | `2.33 MiB` | `0.30 ms / 32 ms` | Verbal backchannel specialist; still fires false floor-takes on `70.7%` of VocalSound non-laughter. |
| **`tetiai/euphon-vad-r v1.1.1`** | `Apache-2.0` | Yes | `9.90 MiB` | `~0.50 ms` | Verbal turn/backchannel VAD; still fires false floor-takes on `81.3%` of VocalSound non-laughter. |
| **`Trelis/barge-in-detector`** *(Dec 2026)* | `Apache-2.0` | Guarded (`160 ms` + `2 s` ctx) | `105.45 MiB` ONNX | `9.37 ms / 2 s` call (`15.5 ms` loaded) | Moonshine-Tiny LoRA trained for spoken backchannels (TurnBench); raw-audio pipeline fires on `10.0%` coughs, `7.5–11.3%` throat-clearing, `28.8–31.3%` sneezes, `10.0–11.3%` sighs, and `38.0–44.0%` singing (full head-to-head in Sec. 10.2). Optional FT8 isolator requires x86-64 Linux `libweya_nc.so`. |
| **`Microsoft BEATs`** / **`PANNs CNN14`** | `MIT` | No (offline clip) | `~360 MB` / `~327 MB` | Batch clip (`>100 ms`) | Non-streaming full-clip audio taggers; strictly out-of-envelope for `20 ms` real-time barge-in gating (`CNN14` is also dominated in AudioSet mAP and CPU cost by `ced-tiny` above). |
| **`vocal-cues v0.2.0` + Silero / TEN** | `Apache-2.0` | **Yes (`20 ms`)** | **`2.44 MiB`** (`0.84–1.98 MiB` `.vcbin`) | **`0.20 ms`** ORT / **`0.023–0.033 ms`** C99 | Cuts `96.5% / 98.0%` vocal cues, `82.8–94.4%` music/singing, and drops alerts to `3.0%` while keeping `98.5–99.8%` close-mic/reverb speech (`96.9–98.0%` unseen far-field tabletop in Sec. 10). |

## 5. Runtime Footprint, Single-Core Speed & Cross-ISA Parity (`bench/local_onnx_parity_and_speed.json`)

Measured end-to-end (including Python Log-Mel extraction + streaming session) on `10.0 s` (`500` frames @ `20 ms`) single-threaded CPU (`onnxruntime`, Apple M4 Max macOS ARM64):

| Variant | Size | 1-Core CPU Speed (incl. Mel) | RTF | Cue Max Diff vs Offline FP32 | `speech_present` Max Diff |
|---|---:|---:|---:|---:|---:|
| `streaming_fp32` | `7.051 MiB` | `0.264 ms / 20 ms` | `0.0132×` | `1.49e-08` | `0.00e+00` |
| `streaming_fp16` | `3.541 MiB` | `0.261 ms / 20 ms` | `0.0130×` | `1.44e-03` | `6.52e-04` |
| `streaming_int8` | **`2.437 MiB`** | **`0.20 ms / 20 ms`** (`0.190 ms` quiet / `0.198 ms` Gate-1) | **`0.010×`** | `8.82e-03` (`10 s`) | `3.75e-03` |
| **Log-Mel Frontend (`Py <-> JS/TS`)** | zero-dep | `< 0.05 ms / 20 ms` | — | `8.345e-07` (`100×80` Node) | — |

## 6. 100-Concurrent-Call Server Scaling (`bench/concurrent_100_calls.json`)

By default (`share_session=True`), `StreamingVocalCuesSession`, `VocalCuesVADAnalyzer` (Pipecat), and `VocalCuesVAD` (LiveKit) share a thread-safe LRU-pooled `ort.InferenceSession` keyed by `(resolved_path, mtime_ns, size, threads, providers)` while isolating all mutable GRU, ConvNeXt ring cache, Mel, and `BargeInGate` buffers per call. Measured in isolated subprocesses across `100` live streams driven concurrently by `16` worker threads (`30 × 20 ms` frames per stream = `3,000` frames):

| Metric (`100` Concurrent Calls, `16` Threads) | Unshared (`share_session=False`) | **Shared Pool (`share_session=True`)** | Improvement |
|---|---:|---:|---:|
| Call-connect instantiation latency | `22.10 ms / call` | **`0.057 ms / call`** (`56.9 µs`) | **`388.5×` faster** |
| Incremental RSS at connect (idle/listening) | `5,284 KiB / call` (`516.0 MiB` total) | **`0.64 KiB / call`** (`64 KiB` total) | **`8,256×` smaller** |
| Incremental RSS while all `100` streams active | `6,344 KiB / call` (`619.5 MiB` total) | **`141.4 KiB / call`** (`13.8 MiB` total) | **`44.9×` smaller** |
| `16`-thread `100 × 30`-frame throughput | `1,004.7 ms` (`0.335 ms/f`) | **`831.5 ms` (`0.277 ms/f`)** | **`1.21×` faster** |
| Max abs diff vs isolated sequential (`100/100` streams) | `0.0` | **`0.0`** (bit-exact zero bleed) | Exact isolation |

Active per-call RSS sits near the lossless FP32 state floor (`conv_cache` `[1, 208, 124]` = `100.75 KiB` + GRU `h` `[2, 1, 224]` = `1.75 KiB`, rounded to 16 KiB OS pages); idle/reset calls drop back to a shared immutable zero array (`0.64 KiB / call`).

## 7. Freestanding C99 & WASM-SIMD128 Inference Kernel (`bench/native_kernel_bench.json`)

One freestanding C99 source (`native/vocal_cues.h` + `native/vocal_cues.c`) compiles with zero runtime dependencies (zero `onnxruntime`, zero `onnxruntime-web`, zero libc/libm on WASM) to both a `22.34 KiB` (`9.63 KiB` gzipped) browser WASM-SIMD128 `AudioWorkletProcessor` kernel and a `66.2 KiB` C-ABI native shared library (`ARM64` NEON+DotProd/FP16, `x86-64` AVX2, portable scalar). Weights use `.vcbin` v3 (`1.981 MiB` Q8 or `3.579 MiB` FP16) exported directly from the locked `v0.2.0` checkpoint with zero retraining.

| Surface & Metric | Locked `v0.2.0` ORT | **Freestanding C99 / WASM (`Q8` / `FP16`)** | Gain |
|---|---:|---:|---:|
| Browser runtime binary | `onnxruntime-web` (`~10–24 MB` WASM) | **`22.34 KiB`** (`9.63 KiB` gzipped, `0` imports) | **Zero ORT-Web** |
| Browser cold mobile load (`390×844` median) | `567 ms` (HF Space ORT-Web) | **`101.1 ms`** Chromium `161` / **`76.0 ms`** WebKit `27.2` | **`5.6–7.5×` faster** |
| Browser `20 ms` frame (WASM-SIMD128 Q8) | `0.452 ms` Chromium / `0.318 ms` WebKit | **`0.0955 ms`** (`209×` RT) / **`0.080 ms`** (`250×` RT) | **`3.8–4.7×` faster** |
| Browser streaming heap growth (main + worklet) | Managed ORT WASM heap | **`0 B`** WASM, **`0.0 KiB`** JS (`2.12 MiB` linear) | **Zero alloc** |
| Native `1`-core P-core speed (`M4 Max`, incl. Mel) | `0.20 ms` (ORT INT8) / `0.754 ms` (Py+ORT E2E) | **`0.055 ms`** Q8 (`363×` RT) / **`0.165 ms`** FP16 | **`3.6–13.7×` faster** |
| Native `100`-call active RSS (`16` threads, no ORT) | `13.8 MiB` shared (`619.5 MiB` unshared) | **`2.89 MiB`** Q8 (`29.6 KiB/call`) / `5.89 MiB` FP16 | **`4.78×` / `214×` smaller** |
| Full `5,331`-clip (`1,245,833`-frame) parity vs FP32 ONNX | `8.82e-3` (10 s INT8) | **`6.81e-4`** max cue / **`4.63e-4`** max sp (`4e-6` MAE, FP16) | **`<= 1e-3` across 1.24M frames** |
| Full `5,331`-clip Gate-1 (`Q8` / `FP16`) | `96.54%` non-laughter cut, `99.75%` clean speech | **`96.60%` / `96.60%`** cut, **`99.75%`** clean (`32 / 256 ms` delay) | **Zero regression** |

## 8. Zero-ORT Python C-API Wheel & Standalone JS/Edge Package vs 2026 Rivals (`bench/zero_ort_rivals_bench.json`)

Wrapping the audited freestanding C99 kernel (`native/vocal_cues.c`) in a CPython C-API extension (`vocal_cues._native`, `dependencies = []`, GIL-released inference, PEP 3118 `bytes`/`memoryview`/`array`/`ndarray` buffers) and shipping the untouched `22.34 KiB` (`9.63 KiB` gzip) WASM-SIMD128 kernel in standalone zero-dependency `vocal-cues-edge@0.2.0` eliminates `onnxruntime`, `onnxruntime-web`, and `onnxruntime-node` end-to-end across Python, Pipecat, LiveKit, Node.js, Deno, and browsers.

### 8.1 Python Stack Head-to-Head (Apple M4 Max ARM64, Python 3.12, same loaded host)

| Runtime / Package | Required Deps | Installed Size (+ Weights) | 1-Core CPU Speed (20 ms equiv) | 100-Call Active OS RSS | Gate-1 Non-Laughter Cut / Clean Speech |
|---|---|---:|---:|---:|---:|
| **`vocal-cues` C-API (`_native` Q8)** | **None (`[]`)** | **`2.26 MiB`** (`91 KiB` wheel + `1.98 MiB` `.vcbin`) | **`0.081 ms`** (`247×` RT; `0.055 ms` / `363×` idle P-core) | **`2.80 MiB`** (`28.6 KiB/call`) | **`96.60%` / `99.75%`** (`0.0` diff vs audited C99) |
| `vocal-cues[onnx]` (shared ORT INT8) | `onnxruntime`, `numpy` | `104.2 MiB` macOS (`~220 MB` Linux) | `0.20 ms` ORT (`0.75 ms` Py E2E) | `13.8 MiB` (`619.5 MiB` unshared) | `96.54%` / `99.75%` |
| `ten-vad` `v1.0.6.10` | `numpy` | `24.86 MiB` (`1.97 MiB` + `22.89 MiB` NumPy) | `0.379 ms` (`0.303 ms / 16 ms`, `53×` RT) | `70.22 MiB` (`719 KiB/call`) | VAD-only (`~16%` non-speech cut) |
| `livekit-plugins-silero` `v1.9.7` | `onnxruntime`, `numpy` | `104.5 MiB` macOS | `0.116 ms` (`0.185 ms / 32 ms`, `173×` RT) | `647.1 MiB` (100 unshared streams) | `16.46%` / `99.9%+` (VAD-only) |
| `silero-vad` `v6.3` | `torch>=1.12` | `6.84 MiB` wheel + `200–900 MB` PyTorch | PyTorch CPU | PyTorch runtime | `16.46%` / `99.9%+` (VAD-only) |

- **Bit-exactness & isolation:** `0.0` max abs diff and `0` gate mismatches between `vocal_cues._native` and `libvocal_cues` across all `821` chunks of `01_gauntlet_cc0.wav` (both Q8 and FP16), and `0.0` max abs diff across `100/100` concurrent calls on `16` GIL-released threads (`0.265 ms` cold start, `0.137 ms/call` connect, `ort_imported: false`, `numpy_imported: false`).
- **Live Pipecat (`pipecat-ai==1.19.0`):** `VocalCuesVADAnalyzer(base_vad, vcbin_q8, backend="native")` on `01_gauntlet_cc0.wav` imported zero `vocal_cues.runtime` / zero `vocal_cues` ORT sessions, eliminated all `5/5` false Silero distractor starts (`1.41, 2.30, 3.97, 5.50, 7.26 s`; `138` frames suppressed), and preserved real speech (`13.25 s`).
- **Live LiveKit (`livekit-agents==1.9.7` + `livekit-plugins-silero==1.9.7`):** `VocalCuesVAD(base_vad, vcbin_q8, backend="native")` on `01_gauntlet_cc0.wav` imported zero `vocal_cues.runtime`, cut all `5/5` false Silero distractor `START_OF_SPEECH` events (`0.90, 3.90, 5.34, 9.02, 11.71 s`), and emitted the single real speech turn (`13.15–16.29 s`).

### 8.2 JavaScript / Edge Package Head-to-Head (`packages/vocal-cues-edge/`)

| Package | Required Deps | npm Tarball / Unpacked Size | Linear Memory / Heap Delta | Verified Runtimes |
|---|---|---:|---:|---|
| **`vocal-cues-edge@0.2.0`** | **None (`0` deps)** | **`18.16 KiB` gzip / `51.25 KiB` unpacked** (`+ 1.98 MiB` `.vcbin`) | **`2.13 MiB` linear / `0 B` delta** | Node `v24.24.0`, Deno `2.9.6`, Chromium `161`, WebKit `27.2` (+ Bun / Workers APIs) |
| `@ricky0123/vad-web@0.0.31` | `onnxruntime-web@1.31.1` | `157.4 MB` unpacked (`6.76 MB` + `150.6 MB` ORT-Web) | Managed ORT WASM heap | Browser |
| `@ricky0123/vad-node@0.0.3` | `onnxruntime-node@1.31.1` | `309.5 MB` unpacked (`1.86 MB` + `307.6 MB` ORT-Node) | Native ORT C++ heap | Node.js |

- **Live JS/Browser verification:** Node `v24.24.0` (`14.5 ms` init, `0.295 ms / 20 ms`, `0 B` heap delta), Deno `2.9.6` (`15.1 ms` init, `0.335 ms / 20 ms`, `0 B` heap delta), Playwright mobile `390×844` Chromium `161` & WebKit `27.2` (`VocalCuesGate.fromUrl` `28–38 ms`, `createMicGate` `AudioWorkletProcessor` `100` frames / `48` suppressed / `52` barge-in callbacks identical in both engines, `0 B` main & worklet heap delta, `0` ORT requests, `0` page errors).
- **Verification boundaries:** Benchmarked live on macOS ARM64 (`M4 Max`), Node `v24.24.0`, Deno `2.9.6`, Playwright Chromium `161`, WebKit `27.2`, `pipecat-ai==1.19.0`, and `livekit-agents==1.9.7`. Bun, Cloudflare Workers edge runtime, Linux `x86-64`/`aarch64`, and Windows were not executed on physical hardware here (note: untouched frozen `native/vocal_cues.c` uses GCC/Clang `__builtin_sqrtf`, requiring Clang/MinGW-w64 rather than raw MSVC `cl.exe` on Windows until a 1-line `#ifdef _MSC_VER` guard is allowed in a future kernel revision).

## 9. `.vcbin` v4 Q4 / Mixed-Bit Pareto Frontier, Real Cloudflare `workerd`, 1,000-Call RSS, & Barge-In Torture Bench (`bench/v4_q4_frontier_bench.json`, `bench/workerd_edge_bench.json`, `bench/concurrent_1000_calls_q4.json`, `bench/bargein_torture_bench.json`)

Upgrading `native/vocal_cues.h` + `native/vocal_cues.c` to strict ISO C99 (`-std=c99 -pedantic -Wall -Wextra -Werror`, zero `__builtin_sqrtf`, zero `__fp16` keyword) with 8-row interleaved `Q4_0` GEMV (ARM64 NEON `SDOT`, x86-64 AVX2 `VPMADDUBSW`, WASM-SIMD128 `i32x4.dot_i16x8`, portable scalar), INT8 `SDOT` stem `conv2`/`conv3`, Q4 block-32 ring cache (`18,000 B` = `17.58 KiB/stream`), per-matrix mixed-bit `v4` dispatch, and a 64-slot thread-safe CPython stream slab allocator (`native/_vocal_cues_py.c`) delivers four verified local frontier benchmarks at `$0` GPU and zero runtime dependencies.

### 9.1 Per-Layer Sensitivity & Paired Same-Seed 5,331-Clip Quantization Pareto Frontier (`bench/v4_q4_frontier_bench.json`)

Single-layer Q4 quantization sensitivity across all 15 GEMVs (evaluated on `60` strictly non-test `val`/`dev_clean` clips = `8,280` frames, zero overlap with the `5,331`-clip held-out test set) shows a **`16.2×` max-to-min cue MAE gap** (`4.3×` mean ratio) between the 5 sensitive sequence/stem layers (`stem.proj` `5.11e-4`, `gru.weight_{ih,hh}_l{0,1}` `4.09e-4..5.86e-4`) and the 10 ConvNeXt pointwise layers (`blocks.0..4.pwconv{1,2}` `3.61e-5..3.03e-4`, dropping to `3.61e-5` in block 4). Strictly non-test closed-form ridge-refit pruning of ConvNeXt hidden widths `(512, 480, 416, 352, 320)` reduces MACs per `20 ms` frame from `2,011,536` to `1,795,216` (**`-10.75%`**).

All four profiles below were evaluated in ONE paired `PYTHONHASHSEED=0` pass across all `5,331` held-out clips (identical clip noise pads, zero cross-seed baseline mixing) and ONE sequential single-thread speed pass on Apple M4 Max:

| Profile (`.vcbin` + `91.10 KiB` `579e7aa` wheel) | `.vcbin` / Total (`whl+.vcbin`) | Stream State | Single-Thread `20 ms` (`VocalCuesGate.step`) | Non-Laughter Cut (`Silero 64 ms`) | Music/Singing Cut (`Silero 64 ms`) | Alerts (`n=100`, lower better) | Clean Speech (`400`, `p50/p95` delay) | Unseen OpenRIR (`200` / `8 kHz`) | Strict `<= 0.15 pp` All-Slice Floor vs Same-Seed `q8 v3` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **`q4` v4** (all 15 `Q4_0`, `Q4_ring`) | **`858.25 KiB`** / **`949.35 KiB`** | **`17.58 KiB`** | **`0.0229 ms`** (`873×` RT) | **`96.90%`** (`+0.31 pp`) | **`81.18%`** (`0.00 pp`) | **`2.0%`** (`0.00 pp`) | **`99.75%`** (`32 / 288 ms`, `+32 ms`) | `97.49%` / `97.93%` (`-1.00 / -0.52 pp`) | **No** (`2/199` & `1/194` OpenRIR flips, `+32 ms` p95) |
| **`q4q8` v4** (`Q8` GRU+proj, `Q4` 10×PW) | **`1.205 MiB`** / **`1.294 MiB`** | `31.62 KiB` | **`0.0241 ms`** (`830×` RT) | **`96.79%`** (`+0.20 pp`) | **`81.18%`** (`0.00 pp`) | `3.0%` (`-1.00 pp`, `1/100` clip) | **`99.75%`** (`32 / 256 ms`, `0.0 ms`) | **`98.99%`** / **`98.45%`** (`+0.50 / 0.00 pp`) | **No (`1/100` alert clip)**; `>= 0.00 pp` on 12/13 slices, `0 ms` delay |
| `q8` v3 (locked default, all 15 `Q8_0`) | `1.981 MiB` / `2.070 MiB` | `31.62 KiB` | `0.0333 ms` (`601×` RT) | `96.59%` | `81.18%` | `2.0%` | `99.75%` (`32 / 256 ms`) | `98.49%` / `98.45%` | Reference (`0.00 pp`) |
| `fp16` v3 (reference) | `3.579 MiB` / `3.668 MiB` | `53.42 KiB` | `0.0726 ms` (`275×` RT) | `96.59%` | `81.18%` | `2.0%` | `99.75%` (`32 / 256 ms`) | `98.49%` / `98.45%` | Reference (`6.81e-4` max cue / `4e-6` MAE vs FP32 ONNX, Sec. 7) |

- **Pareto pushback on `<= 0.15 pp` floor:** Because several held-out slices have `n = 85..200`, a single discrete clip flip equals `0.50–1.18 pp`. At `$0` GPU post-training quantization, uniform `q4 v4` clears `<= 950 KiB` (`949.35 KiB`) and `>= 800×` RT (`873×`) but flips 3 OpenRIR clips (`-1.00 / -0.52 pp`) and adds `+32 ms` clean `p95` delay (`288 ms`); mixed-bit `q4q8 v4` clears `>= 800×` RT (`830×`), recovers OpenRIR (`+0.50 pp`) and `p95` delay (`256 ms`), and matches or beats `q8 v3` on `12/13` slices, differing only by `1/100` clip on `non_speech_alert` (`3.0%` vs `2.0%`, matching locked `bench/native_kernel_bench.json` `q8`/`fp16` `3.0%`). Recommended positioning: keep `q8 v3` as the zero-regression default, offer `q4q8 v4` (`1.205 MiB`) as the fast accuracy-preserving profile, and offer `q4 v4` (`858 KiB`) as opt-in sub-1 MiB / edge / 1,000-call mode (or run 1-epoch QAT in v0.3.0 to eliminate the 3 OpenRIR flips).
- **Same-run single-thread CPU speed vs 2026 rivals (Apple M4 Max, `5`-trial median × `400` frames):** `vocal-cues` `q4 v4` (`0.0229 ms`, `873×` RT; `step_chunk` `0.0230 ms`) and `q4q8 v4` (`0.0241 ms`, `830×` RT; `step_chunk` `0.0235 ms`) run **`1.45×` / `1.38×` faster** than `q8 v3` (`0.0333 ms`), **`1.91×` / `1.82×` faster** than Silero v6.3 ONNX (`0.0701 ms / 32 ms` = `0.0438 ms / 20 ms` eq), and **`5.75×` / `5.46×` faster** than TEN-VAD v1.0.6 (`0.1053 ms / 16 ms` = `0.1316 ms / 20 ms` eq). Under `16`-thread concurrent load, per-thread `VocalCuesGate.step` medians are `0.1027 ms` (`q4`), `0.1006 ms` (`q4q8`), `0.1074 ms` (`q8`), and `0.1380 ms` (`fp16`).
- **Strict ISO C99 portability:** Compiles with zero warnings under `-std=c99 -pedantic -Wall -Wextra -Werror` across 4 verified targets (portable scalar `-DVC_FORCE_SCALAR`, ARM64 NEON+DotProd+FP16, x86-64 AVX2+FMA+F16C cross-compile, and freestanding WASM-SIMD128 `33,631 B` = `32.84 KiB` / `12.99 KiB` gzip-9 in `579e7aa`; updated to `35,091 B` = `34.27 KiB` / `13.62 KiB` gzip-9 with the Sec. 9.4 causal gate), passes ASan + UBSan, and removes `__builtin_sqrtf` / `__fp16` (plus `_CRT_SECURE_NO_WARNINGS` in `_vocal_cues_py.c`).

### 9.2 Real Local Cloudflare `workerd` (`bench/workerd_edge_bench.json`) & 1,000-Call Tail-Latency / RSS (`bench/concurrent_1000_calls_q4.json`)

- **Cloudflare `workerd 2026-12-17` (`v8 16.0.141.12`, `compatibilityDate = "2024-09-01"`, `compatibilityFlags = []`, `hasProcess = false`, `hasBuffer = false`, `hasRequire = false`, `userAgent = "Cloudflare-Workers"`, `35,091 B` = `34.27 KiB` WASM / `13.62 KiB` gzip-9 with `0` imports):**
  - `q4 v4` (`858.25 KiB`): `0 ms` cold init, **`1.063 MiB` linear WASM memory (`0.83%` of Workers' `128 MiB` isolate cap)**, **`0 B` heap delta**, `698` suppressed / `123` allowed (`firstAllowIdx = 664`), 5-trial median **`0.0796 ms / 20 ms` external wall (`251.3×` RT, `125.6` frames / `2.51 s` audio per `10 ms` Free-tier CPU cap)** and **`0.0800 ms / 20 ms` internal `performance.now()`**.
  - `q8 v3` (`2,028.31 KiB`): `1 ms` cold init, `2.250 MiB` linear memory (`1.76%` of `128 MiB` cap), `0 B` heap delta, `695` suppressed / `126` allowed (`firstAllowIdx = 662`), 5-trial median `0.0891 ms / 20 ms` external wall (`224.5×` RT, `112.2` frames / `2.24 s` per `10 ms` cap) and `0.0900 ms / 20 ms` internal `performance.now()`.
- **1,000 live concurrent Python calls (`eval/bench_1000_calls_tail.py`, zero ORT, zero NumPy, `50,000` frames across `16` threads):**
  - **`19.344 MiB` active `phys_footprint` delta (`19.81 KiB / call`; `19.359 MiB` `ps` RSS delta; total process active `34.141 MiB` phys / `44.688 MiB` `ps` RSS — clears `< 20 MiB` delta target)**, vs `~6.32 GiB` (`6,471 MiB`) extrapolated for `livekit-plugins-silero` unshared (`334×` smaller) and `~702 MiB` extrapolated for `ten-vad` (`36.3×` smaller). `vc_stream_size(q4)` remains unchanged at `18,000 B` (`17.58 KiB`); updated Sec. 9.4 causal-gate native artifacts are `84,608 B` (`libvocal_cues.dylib`) and `97,564 B` (`95.28 KiB` zero-ORT wheel; `953.53 KiB` total with `q4 v4`).
  - Open latency: `27.93 ms` for all `1,000` calls (`0.028 ms / call`); `50,000` frames completed in `369.79 ms` (`2,704.2×` aggregate RT); per-frame latency: `min 0.0245 ms`, `p50 0.1040 ms`, `p95 0.3139 ms`, `p99 0.4763 ms`, `p99.9 0.7312 ms`, `max 1.4751 ms`; **`0.0` max abs diff** and `0` gate mismatches across `25/25` checked streams.

### 9.3 1-Command Reference Barge-In Torture Bench (`eval/bench_bargein_torture.py`, `bargein-torture-v1` & Fixed `v1.1`, 440 Scenarios)

Deterministic, strictly held-out test-only, **strictly causal alignment** (zero future-audio lookahead past each VAD window end; `seed=20261231`, matched `vad_threshold=0.50`, locked `vocal-cues` causal onset-release defaults with zero per-suite tuning). **Denominator composition:** `80 / 440` (`18.2%`) are unmodified real recordings (`40` AMI IHM `EN2002` clean turns, `20` non-laughter bursts, `20` laughter controls) and `360 / 440` (**`81.8%`**) are synthetic mixes, splices, or convolutions (`aec_residual_*`, `tv_podcast_*`, `cough_prespeech_bleed`, `cough_midsentence_overlap`, `turn_taking_latency_reverb`).

The table below shows archived `bargein-torture-v1` (`manifest_sha256_16 = 43cc32387e288889`, `bench/bargein_torture_bench.json`, reproducible via `--legacy-v1-filter`), followed immediately by fixed `bargein-torture-v1.1` (`manifest_sha256_16 = fffdc53edf0bccd1`, `bench/bargein_torture_v1_1_bench.json`), which fixes the `'throatclearing'` string typo in `eval/bench_bargein_torture.py` and enforces non-empty canonical class matching across all `599` held-out `throat_clearing` clips (`tests/test_bargein_torture_filters.py`).

| Torture Suite (`440` scenarios total) | Silero v6.3 Raw | Silero + `Q4 v4` | **Silero + `Q4Q8 v4`** | TEN-VAD Raw | TEN + `Q4Q8 v4` |
|---|---:|---:|---:|---:|---:|
| `aec_residual_pure` (`60`, false self-barge-in, lower better) | `96.7%` | `78.3%` | `81.7%` | `71.7%` | **`36.7%`** |
| `aec_residual_doubletalk` (`60`, kept / pre-false / `p50` / `p95` / `<=150ms`) | `100%` / `90.0%` / `64/96 ms` (`96.7%`) | `83.3%` / `33.3%` / `864/1606 ms` (`12.0%`) | `85.0%` / `35.0%` / `896/1824 ms` (`11.8%`) | `100%` / `81.7%` / `80/179 ms` (`88.3%`) | `85.0%` / `20.0%` / `960/1744 ms` (`9.8%`) |
| `tv_podcast_crosstalk_bg` (`60`, false barge-in @64ms / @160ms) | `38.3%` / `25.0%` | **`1.7%` / `0.0%`** | **`1.7%` / `0.0%`** | `61.7%` / `51.7%` | **`1.7%` / `0.0%`** |
| `tv_podcast_user_bargein` (`60`, rev. bed: kept / pre / `p50/p95` / `<=150ms`) | `100%` / `23.3%` / `64/96 ms` (`96.7%`) | `98.3%` / `5.0%` / `192/877 ms` (`22.0%`) | `98.3%` / `5.0%` / `192/806 ms` (`28.8%`) | `100%` / `35.0%` / `96/258 ms` (`78.3%`) | `98.3%` / `5.0%` / `192/822 ms` (`27.1%`) |
| `cough_prespeech_bleed` (`40`, pre-false -> kept, `p50/p95` / `<=150ms`) | `52.5%` -> `100%` (`78/111 ms`, `100%`) | **`0.0%`** -> `100%` (**`93.8/244 ms`**, **`87.5%`**) | **`0.0%`** -> `100%` (**`93.8/243 ms`**, **`87.5%`**) | `100%` -> `100%` (`78/94 ms`, `100%`) | **`0.0%`** -> `100%` (**`100.3/243 ms`**, **`87.5%`**) |
| `cough_midsentence_overlap` (`40`, init / post-cough recov. / `p50/p95`) | `100%` / `100%` (`76/185 ms`) | `100%` / `97.5%` (**`76/462 ms`**) | `100%` / `95.0%` (**`76/462 ms`**) | `100%` / `100%` (`76/110 ms`) | `100%` / `97.5%` (**`92/477 ms`**) |
| `nonlaughter_bursts_suppress` (`20`, lower better; `q8` is `5.0%` @64ms) | `55.0%` | **`0.0%`** | **`0.0%`** | `100.0%` | **`0.0%`** |
| `laughter_preserved_control` (`20`, kept @64ms / @160ms, default gate) | `85.0%` / `85.0%` | `85.0%` / `70.0%` | `85.0%` / `70.0%` | `100.0%` / `100.0%` | `90.0%` / `90.0%` |
| `turn_taking_latency_clean` (`40` AMI meeting, kept / `p50/p95` / `<=150ms`) | `100%` / `52/89 ms` (`95.0%`) | `92.5%` / `116/359 ms` (**`73.0%`**) | `92.5%` / `116/359 ms` (**`73.0%`**) | `100%` / `52/105 ms` (`95.0%`) | `92.5%` / `132/314 ms` (`70.3%`) |
| `turn_taking_latency_reverb` (`40`, kept / `p50/p95` / `<=150ms`) | `97.5%` / `52/151 ms` (`94.9%`) | `90.0%` / **`244/1284 ms`** (`36.1%`) | `90.0%` / `276/1316 ms` (`33.3%`) | `100%` / `52/258 ms` (`90.0%`) | `92.5%` / `308/1462 ms` (`28.9%`) |

**Fixed-filter `bargein-torture-v1.1` delta (`fffdc53edf0bccd1`, `bench/bargein_torture_v1_1_bench.json` — includes all `599` `throat_clearing` clips: `18/40` in `s3a`, `23/40` in `s3b`, `6/20` in `s3c`; all other 7 suites bit-identical to `v1`):**
- `cough_prespeech_bleed` (`40`, `22` cough + `18` throat_clearing): Silero raw pre-false `65.0%` -> `Silero+Q4/Q4Q8/Q8` **`2.5%`** (`1/40`), `100%` kept, `p50/p95` **`96.2/163.0 ms`** (`Q4`, `92.5% <=150 ms`) / **`93.1/177.3 ms`** (`Q8`, `90.0% <=150 ms`); `TEN raw` `100%` -> `TEN+Q8` **`0.0%`** pre-false, `100%` kept, `p50/p95` **`100.8/192.5 ms`** (`90.0% <=150 ms`).
- `cough_midsentence_overlap` (`40`, `17` cough + `23` throat_clearing): `Silero+Q4/Q4Q8/Q8` `100%` initial / **`97.5%`** post-cough recovery (`p50 76.0 ms`); `TEN+Q4/Q4Q8/Q8` `100%` / **`97.5%`** (`p50 92.0 ms`).
- `nonlaughter_bursts_suppress` (`20`, `8` cough + `6` throat_clearing + `4` sneeze + `2` sniff): Silero raw `65.0% / 55.0%` (`64 / 160 ms`) -> `Silero+Q4/Q4Q8/Q8` **`5.0% / 0.0%`** (`1/20` at `64 ms`); `TEN raw` `100.0% / 100.0%` -> `TEN+Q4/Q4Q8/Q8` **`5.0% / 0.0%`**.

### 9.4 Causal Onset-Release Gate & Forensic Root-Cause Audit (`bench/causal_gate_ablation_bench.json`)

Forensic frame traces and raw-audio playback on the four failure modes exposed by `bargein-torture-v1` cleanly separate **gate-fixable state/hysteresis bugs** from **hard v0.2.0 model-acoustic walls**. All state-machine thresholds were calibrated strictly on disjoint `val`/`dev_clean` splits (`vocalsound/val`, `librispeech/dev_clean`, `ami/val`, `musan_music/val`, `fsd50k/val`, `rirs_val`) and evaluated blind on held-out torture and `5,331`-clip Gate-1 (`PYTHONHASHSEED=0`), bit-identical across Python, C99, and WASM (`18,000 B` Q4 stream struct unchanged):

1. **Two-stage physical-silence GRU reset (fixes `cough_prespeech_bleed` & `cough_midsentence_overlap`):** In `579e7aa`, `idle_reset` waited for `mx_cue < 0.05` for `500 ms`, creating a catch-22 where stale GRU memory (`raw_cough = 0.11–0.29`) blocked its own reset during `180–320 ms` of `-58 dBFS` silence. Adding a Stage-1 GRU-only reset (`8` frames = `160 ms` at `rms < 0.005` / `-46 dBFS` after strong non-music/non-laughter cues `0x37E >= 0.35`, disarmed on confirmed speech `sp >= 0.75 && mx_imp < 0.08`, preserving ConvNeXt `ring_data`, STFT `pcm_buf`, and Stage-2 `500 ms` `idle_reset`) cuts **`cough_prespeech_bleed` `p50` from `195.0–206.0 ms` to `93.8 ms` (`+15.9 ms` over raw Silero `77.9 ms`, `< 120 ms` cleared; `p95` `438 -> 241–244 ms`; `<= 150 ms` `5.0% -> 87.5%`, `17.5×` jump; TEN `206 -> 100.3 ms`, `2.5% -> 87.5%`)** and **`cough_midsentence_overlap` `p50` from `124–140 ms` to `76.0 ms` (`+0.0 ms` over raw Silero)** while holding `0.0%` pre-speech cough triggers and `1.7% / 0.0%` TV/music background false triggers.
2. **Hysteresis-off speech hangover release + silence-armed 2-chunk (`40 ms`) fresh-onset ramp (fixes close-mic clean turns & trims meeting-room tails):** When speech is active (`sp >= 0.75`), decaying hangover releases once `raw_c < 0.50 * th` (standard Schmitt-trigger off-ratio; strong speech `sp >= 0.84` releases non-music cues at `raw_c < th` while preserving music hysteresis-off protection). From `80 ms` of physical silence (`rms < 0.012`), Chunk 1 (`20 ms`) confirms onset at `sp >= 0.50` while deferring borderline spikes (`< 0.18` impulsive, `< 0.35` music); Chunk 2 (`40 ms`) clamps impulsive cues immediately and defers only borderline music `< 0.35` on rising speech (`sp >= 0.68`, `+0.03` rise).
   - **Close-mic clean speech (`LibriSpeech test_clean`, `40/40` kept = `100%`, same `620 ms` onset harness):** paired added delay `p50` drops **`+64.0 -> +0.0 ms`** (`52.5–62.5%` zero added delay vs `25.0%`), mean added delay drops **`68.0 -> 24.0–25.6 ms`** (`q4: 24.0 ms`, `q4q8: 24.8 ms`, `q8: 25.6 ms`), absolute `p50/p95` drops `116.0/412.0 -> 84.0/344.8 ms`, and `<= 150 ms` rises `77.5% -> 82.5%`.
   - **Meeting-room AMI (`turn_taking_latency_clean`, `speech_pool[160:200]` = `40/40` AMI clips):** paired per-clip added delay `p50` halves **`+64.0 -> +32.0 ms`** (`zero-delay` rises `1.89–2.00×`: `24.3% -> 45.9%` `q8`/`q4q8`, `48.6%` `q4`), `p95` drops `384.8 -> 359.2 ms`, and `<= 150 ms` rises `64.9% -> 73.0%` (`TEN q8 p50: 132 -> 116 ms`). Unpaired `p50` stays `116 ms` (`+64 ms` over raw `52 ms`) due to a hard model-acoustic wall: meeting-room coloration triggers `raw_music_singing = 0.25–0.45` on `25–35%` of AMI speech onsets (2–3× close-mic levels), overlapping vocal singing.
3. **Honest model-acoustic walls & label noise (targets for v0.3.0 training, not gate hacks):**
   - **`3/40` missed AMI turns (`turn_taking_latency_clean` `92.5%`):** Raw-audio playback verified `#38` (`ami_test_00064.wav`) is a **literal throat-clearing/groan with zero spoken words** (`throat_clearing = 0.820` — AMI label noise, correct suppression), while `#16` (`ami_test_00041.wav`, exaggerated high-pitched falsetto/sing-song speech, `music_singing = 0.963`) and `#17` (`ami_test_00042.wav`, soft distant murmur behind room drone, `sp = 0.269`, `music_singing = 0.854`) are genuine model-acoustic room/falsetto confusions.
   - **`laughter_preserved_control` (`85% -> 70%` @ `160 ms`):** All `3` dropped clips (`f1349_1_laughter.wav`, `m0431_0_laughter.wav`, `m2041_0_laughter.wav`) emit `13–39` peak single-class active raw suppressible frames (`28–80` total class-frame hits across classes; `sneeze = 0.339`, `cough = 0.135–0.234`, `throat_clearing = 0.226–0.347`). Validation `(raw_l, other_max)` distributions overlap identically across `vs_laugh`, `vs_nl`, and `crying`, so overriding active cues on high laughter immediately leaks coughs and crying; fixing chuckle-vs-cough separation requires v0.3.0 training.
   - **Heavy reverb & residual-echo double-talk:** Causal gate improves `turn_taking_latency_reverb` `p50` (`308/292 -> 244 ms` on `q4`/`q8`; `292 -> 276 ms` on `q4q8`), `tv_podcast_user_bargein` `<= 150 ms` (`17.0–22.0% -> 22.0–28.8%`), and doubles `aec_residual_doubletalk` `<= 150 ms` (`6.0–6.4% -> 11.8–12.5%`), but `864–960 ms` double-talk latency remains a single-channel model-acoustic floor: far-end AEC remains primary for echo, and low-latency reverb/double-talk onset + AMI speech-vs-singing hard negatives are the top v0.3.0 training targets.
4. **Full `5,331`-clip held-out Gate-1 paired verification (`PYTHONHASHSEED=0`, `q8` / `fp16`):** Matches `579e7aa` with `0.00 pp` delta on `11/15` slices (`music_singing_cut_silero_64ms = 81.18%`, `crying_sobbing = 9.52%`, `non_speech_alert = 2.0%`, `clean_speech_400 = 99.75%`, `clean_speech_delay = 32 / 256 ms`, `unseen_openrir_200 = 98.49%`, `unseen_openrir_8khz = 98.45%`, `speech_over_music_100 = 99.0%`), with minor shifts on `4/15` slices from Stage-1 post-cue GRU resets on multi-burst clips: `vs_non_laughter_cut` Silero `64 ms` (`96.59% -> 96.28%`, `-0.31 pp`), Silero `160 ms` (`97.80% -> 97.16%`, `-0.64 pp` `q8`; `97.87% -> 97.30%`, `-0.57 pp` `fp16`), TEN `64 ms` (`97.64% -> 97.25%`, `-0.39 pp` `q8`; `97.64% -> 97.21%`, `-0.43 pp` `fp16`), and `music_singing_cut_ten_64ms` (`91.62% -> 91.06%`, `-0.56 pp`, `1` clip).

### 9.5 FireRedVAD (`Stream-VAD`, Apache-2.0) Companion & LiveKit Agents `1.9.7` Self-Hosted Interruption (`bench/firered_companion_bench.json`)

Strictly held-out (`test` / `eval` only), strictly causal 10 ms / 20 ms alignment (`torture_manifest_sha256_16 = 43cc32387e288889`, `seed = 20261231`, `1,290` clips total: `440` `bargein-torture-v1` + `850` key non-speech and clean-speech clips; bit-exact `0.0` diff verified between `fire_red_vad.onnx` and upstream `fireredvad_stream_vad_with_cache.onnx + cmvn.ark`, locked `cfe7566` defaults). All `pp` deltas below are computed from raw JSON percentages:

| Suite / Held-Out Slice | `n` | FireRedVAD Raw (`60 ms`) | FireRed + `Q4 v4` (`60 ms`) | FireRed + `Q8 v3` (`60 ms`) | FireRed `smooth5` (`80 ms`) | FireRed `smooth5` + `Q8 v3` |
|---|---:|---:|---:|---:|---:|---:|
| `slice_cough` (VocalSound + FSD50K, lower better) | `215` | `80.00%` | **`4.65%`** (`-75.35 pp`) | **`4.65%`** (`-75.35 pp`) | `76.74%` | **`4.65%`** (`-72.09 pp`) |
| `slice_singing_music` (FSD50K Singing + MUSAN) | `160` | `74.38%` | **`19.38%`** (`-55.00 pp`) | `20.00%` (`-54.38 pp`) | `73.75%` | **`17.50%`** (`-56.25 pp`) |
| `slice_crying` (FSD50K `Crying_and_sobbing`) | `25` | `96.00%` | **`16.00%`** (`-80.00 pp`) | **`16.00%`** (`-80.00 pp`) | `96.00%` | **`16.00%`** (`-80.00 pp`) |
| `slice_other_vocal_cues` (50 each: sneeze/throat_clearing/sniff/sigh) | `200` | `88.00%` | **`2.00%`** (`-86.00 pp`) | `2.50%` (`-85.50 pp`) | `83.50%` | **`2.50%`** (`-81.00 pp`) |
| `slice_clean_speech` (LibriSpeech + AMI, higher better) | `250` | `100.00%` | **`99.60%`** | `99.20%` | `100.00%` | `99.20%` |
| `tv_podcast_crosstalk_bg` (torture, lower better) | `60` | `55.00%` | **`1.67%`** (`-53.33 pp`) | **`1.67%`** (`-53.33 pp`) | `53.33%` | **`1.67%`** (`-51.66 pp`) |
| `tv_podcast_user_bargein` (torture, higher better) | `60` | `100.00%` | `98.33%` | `98.33%` | `100.00%` | `98.33%` |
| `cough_prespeech_bleed` (pre-false -> kept / `p50 ms`) | `40` | `65.0%` -> `100%` (`81.0 ms`) | **`0.0%`** -> `100%` (`99.9 ms`) | **`0.0%`** -> `100%` (`99.9 ms`) | `65.0%` -> `100%` (`120.2 ms`) | **`0.0%`** -> `100%` (`123.9 ms`) |
| `cough_midsentence_overlap` (init / post-cough recov.) | `40` | `100%` / `100%` | `100%` / `97.5%` | `100%` / `97.5%` | `100%` / `100%` | `100%` / `97.5%` |
| `nonlaughter_bursts_suppress` (lower better) | `20` | `90.00%` | **`0.00%`** | `5.00%` | `80.00%` | **`0.00%`** |
| `laughter_preserved_control` (higher better) | `20` | `95.00%` | `90.00%` | `90.00%` | `95.00%` | `90.00%` |
| `aec_residual_pure` / `aec_residual_doubletalk` | `60` / `60` | `95.00%` / `100.00%` | `76.67%` / `85.00%` | `78.33%` / `80.00%` | `93.33%` / `100.00%` | `78.33%` / `75.00%` |
| `turn_taking_latency_clean` (`p50` / `p95` ms) | `40` | `55.0 / 197.0 ms` | `135.0 / 507.0 ms` (`+80.0 ms` p50) | `115.0 / 507.0 ms` (`+60.0 ms` p50) | `95.0 / 237.5 ms` | `135.0 / 591.0 ms` (`+40.0 ms` p50) |
| `turn_taking_latency_reverb` (`p50` / `p95` ms) | `40` | `65.0 / 735.0 ms` | `315.0 / 1411.0 ms` | `315.0 / 1389.5 ms` | `95.0 / 784.5 ms` | `335.0 / 1479.0 ms` |

- **Torture-v1 parity note:** `bench/firered_companion_bench.json` ran `build_torture_suites(..., legacy_v1_filter=True)` for exact `43cc32387e288889` parity with archived `bench/bargein_torture_bench.json` (`slice_other_vocal_cues` explicitly evaluates `50` held-out `throat_clearing` clips). `eval/bench_bargein_torture.py` and `eval/bench_firered_companion.py` now default to the fixed canonical `bargein-torture-v1.1` filter (pass `--legacy-v1-filter` to reproduce `v1`).
- **Isolated-subprocess CPU & RSS footprint (`Apple M4 Max`, 1-thread ORT + zero-ORT C99 slab):** `FireRedVAD` alone uses `64.45 MiB` (`1` stream) / `80.83 MiB` (`100` concurrent streams with shared ORT, `+16.38 MiB`) at `0.67–1.36 ms` per `10 ms` frame (`1.35–2.73 ms` per `20 ms`). Pairing `vocal-cues Q4 v4` adds **`+1.05 MiB` (`1` stream) / `+2.69 MiB` (`100` concurrent streams)** and **`0.029–0.056 ms` per `20 ms` chunk (`< 3%` of FireRedVAD CPU)**; pairing `Q8 v3` adds `+2.11 MiB` (`1` stream) / `+2.77 MiB` (`100` streams) and `0.074–0.077 ms / 20 ms`.
- **Native LiveKit Agents `1.9.7` plugin (`packages/livekit-plugins-vocal-cues`):** Zero-ORT base package (`livekit-agents>=1.9.7`, `vocal-cues>=0.2.0`) providing `vocal_cues.InterruptionDetector` (`turn_handling={"interruption": {"mode": ...}}`), `vocal_cues.VAD`, and optional `[firered]` `vocal_cues.FireRedVAD`. Verified end-to-end inside real `livekit-agents 1.9.7` `AudioRecognition` + `AgentSession` + `silero.VAD` on `01_gauntlet_cc0.wav` (`16 kHz` mono and `48 kHz` stereo `10 ms` WebRTC frames), `02_singing_then_speech_override.wav`, mid-overlap cough-to-speech recovery, and `100` concurrent streams sharing one `.vcbin` mmap.
- **Verification boundaries:** Executed live on macOS ARM64 (`M4 Max`), real local Cloudflare `workerd 2026-12-17` (`v8 16.0.141.12`), LiveKit Agents `1.9.7` (`livekit-rtc 1.3.0`, `livekit-plugins-silero 1.9.7`), FireRedVAD `Stream-VAD` ONNX (`Apache-2.0`), Node `v24.24.0`, Deno `2.9.6`, and Python `3.12.12`. Bun (`not installed`), physical x86-64 Linux/Windows hosts, and native MSVC `cl.exe` were not executed on physical hardware (AVX2 and strict scalar ISO C99 were verified via Clang `-std=c99 -pedantic -Wall -Wextra -Werror` cross-compilation).

## 10. Unseen Real-Meeting Stress Test, Tail Audits, `Trelis` Rival & Denominator Accounting (`bench/hostile_production_audit_bench.json`)

Strictly read-only CPU evaluation (`2027-01-01 KST` / `2026-12-31 UTC`, locked `cfe7566` + `e4e2914` defaults, zero threshold retuning) on 100% unseen real meetings, far-field conference tabletop mics, non-English/tonal consumer speech, extreme reverb, ultra-quiet mic levels, and `Trelis/barge-in-detector`.

### 10.1 Unseen Real-Meeting & Multi-Corpus Tail Matrix

*Grid note:* `ICSI` headset (`part1`) and real-span LiveKit checks use `0.50–0.60 s` `-60 dBFS` room-tone pre-roll on native Silero ticks; `ICSI` PZM, `AMI SDM`, `LibriSpeech`, `FLEURS`, `OpenRIR` RT60, and the `-20..-50 dBFS` sweep use `0.24 s` zero pre-roll and `3 × 20 ms` (`60 ms`) vs `2 × 32 ms` (`64 ms`) causal polling (`+8..+24 ms`, mean `+16 ms` upward bias on zero-delay clips), with Sec. 2 corpora capped at `5.0 s` and `FLEURS` filtered to `<= 12 s` (excluding `44` `en_us`, `82` `hi_in`, and `67` `cmn_hans_cn` clips).

| Unseen / Held-Out Speech Slice | `n` (`spk`) | Mean Active RMS | `Silero raw` (`64 ms`) | `Sil+Q8 \| raw` | `Sil+Q4 \| raw` | `FR+Q8 \| raw` | Added `Sil+Q8` (`p50 / p90`) | Worst-10% Spk (`Q8\|raw`) | Real-Span LiveKit `raw / lk_vad\|raw / lk_int\|raw` (`Q8`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `ICSI` headset solo (`4` meetings, `interaction.wav`) | `346` (`18`) | `-30.0 dBFS` *(581-clip pool)* | `100.0%` | **`100.0%`** | **`100.0%`** | **`100.0%`** | `+32 / +64 ms` | `100.0%` | `100.0% / 98.75% / 98.75%` (`n=80`) |
| `ICSI` headset crosstalk overlap | `120` (`10`) | `-26.8 dBFS` | `100.0%` | **`100.0%`** | **`100.0%`** | **`100.0%`** | `+32 / +96 ms` | `100.0%` | — |
| `ICSI` far-field PZM tabletop (`chanE`, raw) | `490` (`23`) | `-41.5 dBFS` | `93.27%` | **`98.03%`** | `98.03%` | `98.47%` | `+20 / +100 ms` | **`90.82%`** (`me034`: `85.7%`, `n=7`) | `97.5% / 100.0% / 100.0%` (`n=80`) |
| `ICSI` far-field PZM tabletop (AGC `-26 dBFS`) | `490` (`23`) | `-26.0 dBFS` | `99.39%` | `98.56%` | `98.56%` | `98.37%` | `+24 / +184 ms` | `83.89%` (`fn043`: `66.7%`, `n=3`) | `100.0% / 97.5% / 97.5%` (`n=80`) |
| `AMI SDM` tabletop all 4 rooms (raw) | `480` (`16`) | `-43.7 dBFS` | `93.96%` | **`96.90%`** | `96.90%` | `96.99%` | **`+24 / +242 ms`** | **`90.98%`** (`FIO089`: `89.7%`) | `93.75% / 93.33% / 96.0%` (`n=80`) |
| `AMI SDM` tabletop all 4 rooms (AGC `-26 dBFS`) | `480` (`16`) | `-26.0 dBFS` | `98.33%` | `97.03%` | `97.25%` | `96.84%` | **`+36 / +465 ms`** | `90.00%` | `96.25% / 93.51% / 96.1%` (`n=80`) |
| `LibriSpeech test_other` (unseen, all `33` spk) | `660` (`33`) | `-21.3 dBFS` | `100.0%` | **`99.85%`** (`F 100% / M 99.7%`) | **`100.0%`** | `99.85%` | `+84 / +477 ms` | `98.75%` (`1688`: `95.0%`) | — |
| `AMI IHM test` (full manifest, `EN2002` only) | `1,500` (`1` room) | `-36.7 dBFS` *(40-clip subset)* | `100.0%` | **`99.87%`** | `99.87%` | — | `+28 / +140 ms` | `99.57%` (`EN2002a` meeting) | — |
| `FLEURS en_us` (unseen consumer mics) | `156` | `F -58.8 / M -29.8` | `100.0%` | `98.72%` (`F 97.7% / M 100%`) | `98.72%` | `97.37%` | `+152 / +548 ms` | `83.33%` (`2` quiet `F` drops) | — |
| `FLEURS hi_in` (unseen Hindi) | `118` | `F -30.5 / M -23.4` | `100.0%` | `98.31%` (`F 96.2% / M 100%`) | **`100.0%`** | `98.31%` | `+92 / +402 ms` | `85.00%` | — |
| `FLEURS cmn_hans_cn` (unseen tonal Mandarin) | `133` | `F -30.4 / M -34.0` | `100.0%` | **`100.0%`** (`0` drops) | **`100.0%`** | **`100.0%`** | `+88 / +354 ms` | **`100.0%`** | — |
| `OpenRIR-CCBY test` `RT60 > 1.50 s` (med `3.22 s`) | `60` (`52` RIRs) | `-26.0 dBFS` | `91.67%` | **`89.09%`** (`F 87.1% / M 91.7%`) | **`87.27%`** | `91.67%` | `+60 / +861 ms` | — (`<1.50 s` bins: `96.7–100%`) | — |

- **Measured safe operating envelope & real failure walls:**
  - **Close-mic / headset / desktop WebRTC (`>= -45 dBFS` active RMS):** `98.7–100.0%` conditional speech retention across English, Hindi, tonal Mandarin, and non-native English (`ICSI` native `100.0%`, non-native `100.0%`).
  - **Ultra-quiet unnormalized mics (`<= -55 dBFS`):** Fixed `(log(mel + 1e-6) + 6) / 4` normalization lowers median peak `speech_present` on clean speech (`LibriSpeech`, `n=20`) from `0.906` (`-26 dBFS`) -> `0.816` (`-46 dBFS`) -> `0.737` (`-54 dBFS`) -> `0.706` (`-58 dBFS`), colliding with `speech_confirm_threshold = 0.63` (`95% Q8 / 90% Q4` at `-66 dBFS`, `85%` at `-70 dBFS`, `60% Q8 / 65% Q4` at `-74 dBFS` vs Silero `95–100%`). Three clean female utterances (`FLEURS en_us_1742`, `en_us_1680`, `hi_in_1839`; `-56.9` to `-59.2 dBFS` full-clip active RMS, `-56.4` to `-58.4 dBFS` on `part2`'s 5 s window) dropped `100%` as `non_speech` and recovered (`max_sp = 0.870–0.911`, no-pad) when boosted to `-26 dBFS` active RMS. Setting `speech_confirm_threshold=None` recovers `100.0%` across `-42` to `-58 dBFS`. Keep **`Q8 v3`** as default (`Q4 v4` dropped to `87.5%` vs `Q8` `95.0%` at `-54 dBFS` on `FLEURS en_us`). Noise-floor safety remains intact (`0/100` frames allowed on silence and `-80..-46 dBFS` white noise; `VocalSound` coughs `n=40` stay at `0.0–2.5%` FPR down to `-66 dBFS`).
  - **Far-field conference tabletop mics (`AMI SDM`, `ICSI` PZM):** `2.0–3.1%` false-suppression (`10/14` AMI SDM and `7/9` ICSI PZM drops blamed on `music_singing`, worst rooms `TS3003` `95.37%` and `IS1009` `95.76%`), plus `p90 +100–242 ms` added latency. Naive linear AGC to `-26 dBFS` amplifies continuous room/HVAC hum and **worsens** far-field latency tails (`AMI SDM p90 242 -> 465 ms`, `ICSI Female p90 197 -> 665 ms`).
  - **Heavy hall/cathedral reverb (`RT60 > 1.50 s`):** Conditional recall drops to `89.09% Q8 / 87.27% Q4` (`sneeze`, `music_singing`, `sigh`, `crying_sobbing` confusions on echoing vowels).
  - **Single-channel headset crosstalk bleed & natural meeting laughter (`ICSI` headsets):** On `41` real-meeting ICSI headset cough/throat-clear/sniff clips, `Silero raw` `75.61%` dropped to `31.71%` (`FireRed` `73.17% -> 29.27%`; LiveKit `58.54% -> 29.27%`), because **`13/13` (`100%`) of the leaking clips had another meeting participant actively speaking into the headset mic** (`0/2` leaked on strictly-solo coughs). On `60` natural ICSI headset laughter clips, `Sil+Q8 | raw` kept `60.0%` (`40.0% / 66.67%`; LiveKit `72.2%` `lk_vad|raw`, `75.0%` `lk_int|raw`) vs `89%` conditional `Silero+INT8 | raw` (`83.47% / 93.82%`) on acted `VocalSound`.

### 10.2 Live 1-Core CPU Head-to-Head vs `Trelis/barge-in-detector` (`2026-12-23`, `Apache-2.0`)

Benchmarked on macOS ARM64 (`M4 Max`) CPU using `Trelis`'s shipped `105.45 MiB` (`110.57 MB`) `barge-in-detector.onnx` + raw-audio `BargeDetector` (`Silero >= 0.8` for `160 ms` guard + `threshold = 0.5`; optional x86-64-Linux-only `libweya_nc.so` FT8 isolator cannot run on macOS ARM64). `vocal-cues` is **`53.2×` smaller (`Q8`) / `125.8×` smaller (`Q4`)** and runs at **`0.033–0.047 ms` unloaded (`0.057–0.081 ms` loaded) per `20 ms` frame** vs `Trelis`'s **`9.37 ms` unloaded (`15.49 ms` loaded) per `2 s` window call**.

| Held-Out / Unseen Slice (`n`) | `Silero raw` (`64 ms`) | `Trelis` Raw ONNX (`>=0.5`) | `Trelis` Pipeline (`cls` / `1s-reflex`) | **`Silero + vocal-cues Q8`** | **`Silero + vocal-cues Q4`** |
|---|---:|---:|---:|---:|---:|
| `vs_cough` (`80`, lower better) | `58.75%` | `17.50%` | `10.00%` / `10.00%` | **`2.50%`** | **`2.50%`** |
| `vs_throat_clearing` (`80`, lower) | `72.50%` | `7.50%` | `7.50%` / `11.25%` | **`1.25%`** | **`1.25%`** |
| `vs_sneeze` (`80`, lower) | `83.75%` | `15.00%` | `28.75%` / `31.25%` | **`3.75%`** | **`3.75%`** |
| `vs_sniff` (`80`, lower) | `37.50%` | `3.75%` | `1.25%` / `1.25%` | **`0.00%`** | **`0.00%`** |
| `vs_sigh` (`80`, lower) | `62.50%` | `10.00%` | `10.00%` / `11.25%` | **`2.50%`** | **`2.50%`** |
| `fsd_singing` (`50`, lower) | `74.00%` | `50.00%` | `38.00%` / `44.00%` | **`14.00%`** | `16.00%` |
| `fsd_crying` (`21`, lower) | `33.33%` | `0.00%` | `9.52%` / `9.52%` | `9.52%` | **`4.76%`** |
| `fsd_dog_bark` (`50`, lower) | `24.00%` | `20.00%` | `2.00%` / `4.00%` | `4.00%` | **`2.00%`** |
| `musan_music_vocal` / `instr` (`50` ea, lower) | `34%` / `30%` | `6%` / `8%` | `8–10%` / `6%` | **`6.0%` / `2.0%`** | **`6.0%` / `2.0%`** |
| `vs_laughter` (`80`, allowed default) | `92.50%` | `8.75%` | `23.75%` / `36.25%` | `77.50%` | `78.75%` |
| `ls_clean_speech` / `icsi_unseen_speech` (`80` ea) | `100%` / `100%` | `91.3%` / `88.8%` | `100%` / `98.8–100%` | **`100%` / `100%`** | **`100%` / `100%`** |
| `icsi_quiet_42 / -46 dBFS`* (`50`) | `100%` / `100%` | `96%` / `96%` | `98% / 96%` (`cls`), `100% / 98%` (`1s`) | **`100%` / `100%`** | **`100%` / `100%`** |

*\*Note: `icsi_quiet_42 / -46 dBFS` scales clips by whole-clip RMS (whereas Sec. 10.1 uses active-frame RMS).*

### 10.3 Benchmark Denominator Transparency (Real vs Synthetic & Small-`n` Wilson 95% CIs)

| Benchmark Suite | Total | Real Recordings | Synthetic / Convolved / Spliced | Synthetic Share | Small-`n` Wilson 95% CIs & Scope Notes |
|---|---:|---:|---:|---:|---|
| `gate1_v02_int8_rivals.json` | `5,331` | `4,831` | `500` | `9.4%` | `fsd_crying_sobbing` (`n=21`): Silero `9.52%` `[2.65%, 28.91%]`, TEN `23.81%` `[10.63%, 45.09%]`; `doorbell` (`n=24`): `0.0%` `[0.0%, 13.80%]`; `AMI IHM` manifest = `1` room (`EN2002`, `4` spk); `LS test_clean` = `25/40` spk. |
| `bargein_torture_bench.json` (`v1`) & `v1_1` | `440` | `80` | `360` | **`81.8%`** | `turn_taking_latency_clean` (`n=40`) is `100%` AMI IHM `EN2002`; `nonlaughter_bursts_suppress` and `laughter_preserved_control` have `n=20`; `v1.1` fixes `throat_clearing` (`599` clips). |
| `firered_companion_bench.json` | `1,290` | `930` | `360` | `27.9%` | `slice_crying` (`n=25`): FireRed+Q8 `16.0%` `[6.40%, 34.65%]`. |

## 11. End-to-End Local ASR Guard Benchmark: `sherpa-onnx` + `whisper.cpp` Hallucinations & WER (`bench/eval_asr_hallucination_wer.json`)

CPU-only end-to-end ASR benchmark (`nice -n 10`, `OMP_NUM_THREADS=2`, `OPENBLAS_NUM_THREADS=2`, GPU disabled via `whisper-cli -ng -t 2 -bs 1 -bo 1`) pairing live `sherpa-onnx` Silero VAD (`threshold=0.5`, `min_silence_duration=0.25 s`, `min_speech_duration=0.20 s`) with `VocalCuesSherpaVAD` (`vocal_cues_v02_q8.vcbin`, zero-ORT native C99 extension, `100%` segment-decision parity verified against `VocalCuesWhisperFilter`) feeding `/opt/homebrew/bin/whisper-cli` (`ggml-base.en.bin`). All ASR guard defaults (`speech_threshold=0.55`, `cue_threshold=0.25`, `speech_override_threshold=0.82`, `min_speech_frames=3`, `min_speech_ratio=0.10`, all 10 non-speech classes including `laughter`) were calibrated strictly on disjoint validation splits (`vocalsound/val`, `fsd50k/val`, `librispeech/dev_clean`, `rirs_val`) and evaluated blind on **`n = 260`** strictly held-out real clips (`seed = 2027`): `160` non-speech clips (`VocalSound test` CC-BY-SA-4.0 eval-only + `FSD50K eval` CC0/CC-BY eval-only; zero eval audio redistributed in repo) plus `50` clean `LibriSpeech test-clean` utterances (`658` ref words) and `50` unseen `OpenRIR-CCBY test` reverberant `LibriSpeech test-clean` utterances (`624` ref words, spanning everyday rooms and extreme halls up to `6.76 s` RT60).

```bash
nice -n 10 env OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 \
  python eval/bench_asr_hallucination_wer.py \
  --vcbin vocal_cues_v02_q8.vcbin \
  --out-json bench/eval_asr_hallucination_wer.json
```

### 11.1 Non-Speech Whisper Hallucinations, Wasted Decode Time & CPU Overhead

| Metric (`n = 160` held-out non-speech clips) | `sherpa-onnx` Silero VAD Only | Silero + `vocal-cues` Q8 (Native C99) | Reduction / Overhead |
|---|---:|---:|---:|
| Silero-triggered non-speech clips passed to ASR | `67` (`83` segments) | **`4`** (`6` segments) | **`-94.03%`** clips / **`-92.77%`** segs |
| Non-blank Whisper hallucinations (`45/60` bracket tags like `(coughing)`/`[laughs]`, `15/60` words) | `60` | **`4`** | **`-93.33%`** |
| Lexical-word Whisper hallucinations (`13` singing clips `170 -> 57` lyric words + `2` phantom words) | `15` (`172` words) | **`4`** (`58` words) | **`-73.33%`** clips / **`-66.28%`** words |
| Wasted `whisper-cli` CPU decode time on non-speech clips | `194,708.6 ms` (`194.7 s`) | **`17,271.8 ms`** (`17.3 s`) | **`-91.13%`** (`-177.4 s` saved) |
| `vocal-cues` C99 filter total CPU time (all `260` clips) | — | **`1,434.74 ms`** (`1.43 s`) | **`0.64%`** of guarded ASR (`0.31%` of baseline) |

*Timing note:* Under `nice -n 10` on a shared host, sequential speech-batch wall-clock timings show host-load variance (`clean_librispeech` `169.0 s` baseline vs `95.0 s` guarded on identical speech outputs; `reverb_openrir` `102.9 s` baseline vs `111.9 s` guarded). The isolated non-speech savings (`194.7 s -> 17.3 s`, `-177.4 s` / `-91.13%`) and `vocal-cues` C99 filter cost (`1.43 s`, `0.64%` of guarded ASR) reflect the actual non-speech decode work eliminated.

Per-category non-speech breakdown (Silero-triggered -> Guarded passed; non-blank Whisper hallucinations): `cough` (`30` clips): `6 -> 0` (`6 -> 0` hallucinations, e.g. `"Come."`, `"(coughing)"`, `"[laughs]"`), `laughter` (`30`): `24 -> 1` (`24 -> 1`), `throat_clearing` (`30`): `19 -> 0` (`14 -> 0`), `singing` (`30`): `17 -> 3` (`16 -> 3`, accounting for `57/58` remaining hallucinated words on lyrics-heavy solo vocal clips), `dog_bark` (`20`): `0 -> 0` (filtered by Silero's `0.20 s` min-speech duration), `alarm_alert` (`20`): `1 -> 0` (`0 -> 0`).

### 11.2 Held-Out Speech WER (`LibriSpeech test-clean`, `ggml-base.en.bin`)

| Speech Evaluation Slice (`n = 50` each) | Ref Words | Silero Only WER (dropped utts) | Silero + `vocal-cues` Q8 WER (dropped utts) | Abs WER Delta |
|---|---:|---:|---:|---:|
| Clean close-mic (`LibriSpeech test-clean`) | `658` | `7.295%` (`0/50`) | **`7.295%`** (`0/50`) | **`+0.000%`** |
| Unseen `OpenRIR-CCBY test` reverb (all rooms, incl. `10/50` halls `> 1.5 s` RT60) | `624` | `29.327%` (`2/50`) | `32.853%` (`5/50`) | `+3.526%` |
| Combined speech (`n = 100`) | `1,282` | `18.019%` (`2/100`) | `19.735%` (`5/100`) | `+1.716%` |

**Honest reverb wall note:** On clean close-mic speech, `vocal-cues` adds **`+0.000%` absolute WER** (`48 / 658` word errors identically) while eliminating `93.33%` of non-speech Whisper hallucinations and `91.13%` of wasted ASR decode time at `0.64%` CPU overhead. Across unfiltered `OpenRIR-CCBY test` reverb (`+3.526%` WER delta), `2` of the `3` extra dropped utterances are inside `St. Nicholas Chapel` medieval stone cathedral responses (`RT60 = 3.97–4.10 s`, outside the `<= 1.5 s` everyday room envelope documented in Section 10.1, where Silero alone also dropped `2` cathedral utterances and hit `29.3%` baseline WER) and `1` is a distant `1.12 s` lecture hall where echoing vowels triggered the `v0.2.0` `music_singing` false-suppression wall (`0.838`). For heavy-reverb transcription deployments, relax `cue_threshold` or exclude `music_singing` from `suppress_classes`.
