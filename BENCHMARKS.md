# vocal-cues Benchmarks & Ablations

Deterministic zero-leakage evaluation log for `vocal-cues`. All thresholds and `BargeInGate` operating points are tuned strictly on `val` splits before evaluating held-out `test` splits.

## 1. Zero-Leakage Protocol & Baseline Ruler

### Leakage Check on `zencastr/laughter-detection`
Inspecting `eval/fsd50k-panel.clips.tsv` (`4,269` clips) against official Zenodo `FSD50K.ground_truth/{dev,eval}.csv` confirmed `100%` of `fsd50k-panel.clips.tsv` originates from `FSD50K dev` (`0` clips from `eval`), covering all commercial-safe vocal clips in `dev`. Evaluating any `FSD50K dev`-trained model on `fsd50k-panel.clips.tsv` would leak training data.

Instead, we evaluate `zencastr/laughter-detection` (`model_fp16.onnx`, `182.3 MiB`, exact `waveform [B, 64000], n_valid [B]` interface, `37,744` windows on CUDA) and `vocal-cues` head-to-head on all **`8,403` strictly held-out commercial-safe `FSD50K eval` clips**, plus the official speaker-disjoint **`3,591`-clip `VocalSound test` split** (`public-vocalsound.clips.tsv`).

### FSD50K Per-Clip License Audit (`bench/license_audit.json`)

| Split | Kept (`CC0-1.0`) | Kept (`CC-BY-3.0`) | Kept Total | Dropped (`CC-BY-NC-3.0`) | Dropped (`Sampling+ 1.0`) | Dropped Total |
|---|---:|---:|---:|---:|---:|---:|
| `dev` | `14,959` | `20,017` | **`34,976`** | `4,616` | `1,374` | `5,990` |
| `eval` | `4,914` | `3,489` | **`8,403`** | `1,425` | `403` | `1,828` |
| **Total** | `19,873` | `23,506` | **`43,379` (84.7%)** | `6,041` | `1,777` | `7,818` (15.3%) |

### OpenRIR-CCBY v0.2 Room Impulse Response Provenance (`0` MIT IR Survey clips, `0` room overlap)
- **Training RIRs (`1,052` RIRs / `66` rooms / `15` corpora):** `aachen_air`, `arni_aalto`, `but_reverbdb`, `churchir`, `darmstadt_helsinki`, `dechorate`, `detmold_srir`, `flair`, `motus_aalto`, `mrtd_coupled`, `nbi_auditorium`, `ok5_workspaces`, `sauna_aalto`, `th_koeln_srir`, `tu_ilmenau_srir`.
- **Unseen Stress-Test RIRs (`247` RIRs / `22` unseen rooms / `8` corpora):** `aachen_air`, `but_reverbdb`, `darmstadt_helsinki`, `homula_rir`, `ieee_ace`, `openair_r1_reactor`, `st_nicholas_chapel`, `tu_ilmenau_srir` (`0` overlap with training rooms).

### Offline Teacher Distillation Provenance (`bench/teacher_cache_summary_iter4.json`)
- Teachers scored strictly on training splits ONLY (`val_or_test_touched = false`, `58,097` training clips total):
  - `mispeech/ced-base` (`Apache-2.0`, `0.500` AudioSet mAP): clip probabilities, 768-dim normalized embeddings, and `36,128` localized `2.0 s / 0.5 s` sliding windows across `5,476` long FSD50K & AMI train clips.
  - `Scicom-intl/Melati-AudioSet-EAT-Large` (`MIT`, `0.5152` AudioSet mAP): 50/50 ensemble blend across all `36,066` FSD50K dev/train + AMI train clips.

### Silero-VAD v6.3 Baseline False Barge-In (`3,591` VocalSound `test` clips)
Sanity check on held-out real speech (`400` LibriSpeech + AMI test utterances): `400/400` (`100.0%`) triggered at both `64 ms` and `160 ms`.

| VocalSound Class | `n` | Raw Silero `64 ms` (PCM16 / float32) | Raw Silero `160 ms` (float32) | Mean Max VAD Prob |
|---|---:|---:|---:|---:|
| `laughter` | `599` | `96.16%` / `97.16%` | `88.65%` | `0.9514` |
| `sneeze` | `598` | `82.27%` / `87.46%` | `76.59%` | `0.8796` |
| `throat_clearing` | `599` | `76.63%` / `79.80%` | `65.78%` | `0.8179` |
| `cough` | `598` | `69.57%` / `73.24%` | `51.17%` | `0.7805` |
| `sigh` | `598` | `67.56%` / `71.24%` | `55.85%` | `0.7465` |
| `sniff` | `599` | `48.25%` / `57.60%` | `27.88%` | `0.6547` |
| **All 6 classes** | `3,591` | **`73.41%`** / `77.75%` | `57.00%` (PCM16) / `60.99%` | — |
| **Non-laughter 5 classes** | `2,992` | **`68.85%`** / `73.86%` | `50.97%` (PCM16) / `55.45%` | — |

## 2. Shipped Model Held-Out Evaluation (`bench/eval_results_iter4.json` vs prior `iter3`)

| Metric | `zencastr` (`182.3 MiB` offline) | Prior `iter3` (`3.68 MiB` INT8) | **Shipped `iter4` (`4.31 MiB` INT8 / `7.48 MiB` FP16)** |
|---|---:|---:|---:|
| VocalSound `test` Laughter AP (`3,591` clips) | `0.9551` (`15`-seed) | `0.9684` | **`0.9846`** (`+2.95 pts` vs `zencastr`) |
| VocalSound `test` 6-Class Acc (LSE / causal max) | — | `88.11%` / `87.44%` | **`92.34%`** / **`91.90%`** |
| VocalSound Gender / Age Gap | — | `3.05%` / `2.05%` | **`1.98%`** / `3.05%` |
| FSD50K `eval` (`8,403`) Laughter AP | `0.6116` | `0.4963` | **`0.5540`** |
| FSD50K `eval` (`8,403`) 5-Class Mean AP | — | `0.3919` | **`0.4835`** (`cough 0.666`, `sneeze 0.643`, `laugh 0.554`, `sigh 0.297`, `breath 0.257`) |
| **Non-Laugh Per-Class Gate `64 ms` Cut / Speech Kept (`n=400`)** | — | — | **`95.68%` / `100.0%`** (`68.85% -> 2.97%`, `400/400` kept, median `+96 ms` / p95 `+290 ms`) |
| **Non-Laugh Per-Class Gate `160 ms` Cut / Speech Kept (`n=400`)** | — | — | **`98.49%` / `100.0%`** (`50.97% -> 0.77%`, `400/400` kept, median `+96 ms` / p95 `+320 ms`) |
| **Non-Laugh Scalar Gate `64 ms` Cut / Speech Kept (`n=400`)** | — | `91.70%` / `99.75%` | **`90.97%` / `100.0%`** (`th = 0.06`, `68.85% -> 6.22%`, `400/400` kept, median `+64 ms` / p95 `+256 ms`) |
| **Non-Laugh Scalar Gate `160 ms` Cut / Speech Kept (`n=400`)** | — | `97.05%` / `99.75%` | **`97.77%` / `100.0%`** (`th = 0.06`, `50.97% -> 1.14%`, `400/400` kept, median `+64 ms` / p95 `+288 ms`) |
| **All-7 Gate `64 ms` Cut / Speech Kept (`n=400`)** | — | `86.99%` / `98.75%` | **`95.22%` / `99.50%`** (`th = 0.06`, `73.41% -> 3.51%`, `398/400` kept) |
| **All-7 Gate `160 ms` Cut / Speech Kept (`n=400`)** | — | `95.95%` / `98.50%` | **`99.12%` / `99.00%`** (`th = 0.06`, `57.00% -> 0.50%`, `396/400` kept) |
| **Dark / Telephony / Unseen OpenRIR Stress `64 ms` (`247` RIRs)** | — | — | **`93.55%` cut @ `94.64%` speech** (scalar) / **`96.77%` @ `93.62%`** (per-class) |
| Pause-Spliced Dialogue Frame mAP / Overlap F1 (`120` str) | — | `0.7320` / `0.6966` | **`0.8084` / `0.7354`** |
| Pause-Spliced `500 ms` / `200 ms` Event Macro-F1 | — | `0.6222` / `0.4050` | **`0.6844` / `0.5504`** |
| Overlap-Speech Streams Frame mAP / Overlap F1 (`150` str) | — | `0.5746` / `0.6411` | **`0.6664` / `0.6805`** (`0.5789` `500 ms` / `0.3879` `200 ms`) |
| Clean FP/min (`LibriSpeech` all / non-breath / `Music`) | — | `2.30` / `1.56` / `2.16` | **`1.16` / `0.07` / `0.73`** (`0` cough/sneeze/sigh/throat/sniff in 30 min LibriSpeech!) |
| Median Onset Error (`zencastr`: `1,600 ms`) | `1,600 ms` | `84.3 ms` / `81.4 ms` | **`59.0 ms`** (pause) / **`72.0 ms`** (overlap) |

### Per-Class Breakdown (`bench/eval_results_iter4.json`)
- **VocalSound `test` per-class accuracy (`n=3,591`):** `laughter 97.16%`, `cough 93.65%`, `sniff 93.16%`, `sneeze 91.81%`, `sigh 90.30%`, `throat_clearing 87.98%`.
- **Silero-VAD `64 ms` scalar non-laughter gate per-class reduction (`th = 0.06`, `400/400` speech kept):** `cough 92.07%`, `sneeze 92.07%`, `throat_clearing 91.94%`, `sigh 91.09%`, `sniff 85.81%` (`laughter` allowed: `85.14%` passes through; under all-7 `th = 0.06`, `laughter` cut `96.88%`).
- **VAL-calibrated per-class gate (`95.68%` `64 ms` / `98.49%` `160 ms`, `400/400` speech kept):** thresholds `{cough: 0.03, sigh: 0.06, throat_clearing: 0.06, sneeze: 0.06, sniff: 0.03, breathing: 0.03}`, hangover frames `{cough: 6, throat_clearing: 6, sneeze: 6, sniff: 6, sigh: 2, breathing: 2}` (`120 ms` on sharp impulses, `40 ms` on soft breath/sigh).
- **Pause-spliced streaming dialogue per-class frame AP / event overlap F1 (`120` streams):** `laughter 0.907 / 0.797`, `cough 0.878 / 0.810`, `sniff 0.846 / 0.826`, `breathing 0.839 / 0.667`, `throat_clearing 0.834 / 0.756`, `sigh 0.710 / 0.587`, `sneeze 0.644 / 0.706`.

### Speech Retention Definition & Added Barge-In Delay (`n = 400`: `250` LibriSpeech `test-clean` + `150` AMI `test`)
A speech turn is counted as **kept** when raw Silero-VAD (`>= 0.50`) fires a consecutive `64 ms` (`2 × 32 ms` frames) or `160 ms` (`5 × 32 ms` frames) run AND the gated stream also fires a consecutive `64 ms` / `160 ms` run within that utterance. Added onset delay (`t_gated - t_raw` on the `32 ms` Silero clock, excluding the fixed `40 ms` causal lookahead) measured on `vocal_cues_streaming_int8.onnx`:

| Gate Operating Point | Window | Kept | `0 ms` Added Delay | `<= 160 ms` Delay | Median (`p50`) | `p90` | `p95` | Mean |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Default Per-Class (`cough/sniff/breath 0.03`, `sigh/throat/sneeze 0.06`, `6`/`2`f)** | `64 ms` | `400/400` (`100.0%`) | `35.2%` | `82.8%` | **`96 ms`** | `224 ms` | **`290 ms`** | `97.8 ms` |
| **Default Per-Class** | `160 ms` | `400/400` (`100.0%`) | `33.0%` | `81.8%` | **`96 ms`** | `224 ms` | **`320 ms`** | `105.8 ms` |
| Scalar `th = 0.06` (`6`f history) | `64 ms` | `400/400` (`100.0%`) | `41.2%` | `86.2%` | **`64 ms`** | `195 ms` | **`256 ms`** | `86.6 ms` |
| Scalar `th = 0.06` (`6`f history) | `160 ms` | `400/400` (`100.0%`) | `41.2%` | `84.2%` | **`64 ms`** | `224 ms` | **`288 ms`** | `92.5 ms` |

## 3. Runtime Footprint, Single-Core Speed & Cross-ISA Parity (`bench/local_onnx_parity_and_speed.json`)

Measured end-to-end (including Python Log-Mel extraction + streaming session) on `10.0 s` (`500` frames @ `20 ms`) single-threaded CPU (`onnxruntime`, Apple M4 Max macOS ARM64):

| Variant | Size | 1-Core CPU Speed (incl. Mel) | RTF | Offline↔Stream Max Diff | Browser WASM Cross-ISA Limit (`1 s` fixture) |
|---|---:|---:|---:|---:|---:|
| `streaming_fp32` | `14.92 MiB` | `0.629 ms/frame` | `0.0314` | `1.49e-08` | `<= 1e-4` |
| `streaming_fp16` | `7.48 MiB` | `0.726 ms/frame` | `0.0363` | `7.89e-04` | `<= 5e-4` (1-ULP `2^-11`) |
| `streaming_int8` | `4.31 MiB` | **`0.514 ms/frame`** | **`0.0257`** | `3.12e-03` (`10 s`) | `<= 1e-3` (`1 s` fixture) |
| **Log-Mel Frontend (`Py <-> JS/TS`)** | zero-dep | `< 0.05 ms/frame` | — | `0.00e+00` | `<= 1e-5` (`8.345e-7` full `100×80` in Node, Chromium & Mobile WebKit) |

## 4. Cross-Detector & Unseen `OpenRIR-CCBY` Benchmarks (`TEN-VAD`, `pipecat-ai/backchannel-detector`, `tetiai/euphon-vad-r`)

### Companion Gate Across `Silero v5` and `TEN-VAD 1.0.6` (`n = 500` VocalSound `test` non-laughter + `132` LibriSpeech/AMI speech)
Both detectors are warmed up with `500 ms` of leading clip room tone (matching a live call mic floor and eliminating `TEN-VAD`'s cold-start digital-zero step transient) and evaluated at an exact `64 ms` trigger window (`2 × 32 ms` Silero frames; `4 × 16 ms` TEN-VAD frames) using the default per-class `vocal-cues` gate across `178` unseen `OpenRIR-CCBY test` RIRs (`16` physical rooms, `RT60 0.25–1.2 s`):

| Regime | Base VAD (`64 ms`) | Raw False Barge-In | Gated (`+ vocal-cues`) | Reduction | Speech Kept (`n = 132`) |
|---|---|---:|---:|---:|---:|
| **Clean close-mic** | `Silero v5` | `71.6%` | **`1.0%`** | **`98.6%`** | **`100.0%`** (`132/132`) |
| **Clean close-mic** | `TEN-VAD 1.0.6` | `96.2%` | **`1.8%`** | **`98.1%`** | **`100.0%`** (`132/132`) |
| **Unseen `OpenRIR-CCBY` rooms** | `Silero v5` | `65.0%` | **`1.0%`** | **`98.5%`** | `93.9%` (`123/131`) |
| **Unseen `OpenRIR-CCBY` rooms** | `TEN-VAD 1.0.6` | `96.4%` | **`4.0%`** | **`95.9%`** | `95.5%` (`126/132`) |
| **Unseen `OpenRIR-CCBY` + `8 kHz` telephony** | `Silero v5` | `59.2%` | **`1.0%`** | **`98.3%`** | `85.5%` (`112/131`) |
| **Unseen `OpenRIR-CCBY` + `8 kHz` telephony** | `TEN-VAD 1.0.6` | `96.6%` | **`5.6%`** | **`94.2%`** | `87.9%` (`116/132`) |

*(Note: under heavy reverberation + `8 kHz` narrowband telephony, the default `0.03` impulse threshold increases onset delay and suppresses ~12–14% of speech turns; raising `cue_suppress_threshold` to `0.10–0.15` restores speech retention for telephony channels.)*

### Complementarity vs Streaming Verbal Backchannel / Barge-In Models (Clean `VocalSound test`, Bot Actively Speaking)
Dedicated verbal backchannel and turn-taking models distinguish `"mm-hmm"` from `"wait"`, but still fire false floor-take interruptions on non-speech vocalizations at their shipped `0.7` interruption thresholds:

| Model (Shipped INT8 ONNX, Threshold `0.7`) | `cough` | `sigh` | `throat_clearing` | `sneeze` | `sniff` | Non-Laughter Avg | `laughter` | Real Speech Recall |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `pipecat-ai/backchannel-detector` (`2.33 MiB`, `n = 30`/cls) | `76.7%` | `46.7%` | `70.0%` | `90.0%` | `70.0%` | **`70.7%`** | `90.0%` | `100.0%` |
| `tetiai/euphon-vad-r v1.1.1` (`9.90 MiB`, `n = 15`/cls) | `86.7%` | `66.7%` | `86.7%` | `86.7%` | `80.0%` | **`81.3%`** | `86.7%` | `100.0%` |
| **`Silero v5` + `vocal-cues` (`4.31 MiB`, `n = 100`/cls)** | **`1.0%`** | **`1.0%`** | **`1.0%`** | **`1.0%`** | **`1.0%`** | **`1.0%`** | allowed | **`100.0%`** |
| **`TEN-VAD 1.0.6` + `vocal-cues` (`4.31 MiB`, `n = 100`/cls)** | **`1.0%`** | **`1.0%`** | **`3.0%`** | **`4.0%`** | **`0.0%`** | **`1.8%`** | allowed | **`100.0%`** |
