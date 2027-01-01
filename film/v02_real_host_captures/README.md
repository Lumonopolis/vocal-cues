# `vocal-cues v0.2.0` Real-Host Studio Captures

Strictly held-out test/eval audio scenarios (`16 kHz` mono PCM WAV) paired with unedited outputs from three live host runtimes using out-of-the-box default VAD settings:

- **`pipecat-ai==1.19.0`**: `SileroVADAnalyzer()` vs `VocalCuesVADAnalyzer(SileroVADAnalyzer())`
- **`livekit-agents==1.9.7`**: `silero.VAD.load()` vs `VocalCuesVAD.load()`
- **`TEN-VAD==1.0.6`**: `TenVad(256, 0.5)` raw vs `TenVad + vocal-cues v0.2.0` (`BargeInGate`)

Every audio segment was auditioned by ear and comes strictly from held-out test/eval splits with commercial-safe licenses (`CC0-1.0`, `CC-BY-3.0`, `CC-BY-4.0`, `CC-BY-SA-4.0`). To keep all redistributed audio in the public repository strictly zero-ShareAlike (`CC0-1.0` / `CC-BY-4.0` only), `01_messy_room_gauntlet.wav` and `03_throat_bark_vs_reverb_caller.wav` are omitted from the public repository export (their JSON host traces remain here, and all three WAVs can be reproduced locally via `python film/v02_real_host_captures/capture_real_host_demos.py`).

## Scenario Summary

### 1. `01_messy_room_gauntlet.wav` (`18.27 s`)

Cough (`0.60–2.90 s`), sneeze (`3.65–5.95 s`), acapella singing (`6.70–9.90 s`), dog growl (`10.65–13.25 s`, `fsd_262520`, *"Dog Growling at Microphone.wav"* by `va7mjl`), then a real human caller in an unseen reverberant seminar room (`14.00–17.47 s`, `RT60 = 0.82 s`).

| Real Host Runtime | Raw VAD False Starts (after `QUIET`) | **`+ vocal-cues v0.2.0` False** | Raw Speech Onset | **`+ vocal-cues v0.2.0` Speech Onset** |
|---|---:|---:|---:|---:|
| `pipecat-ai==1.19.0` (`SileroVADAnalyzer`) | `5` (sneeze, singing, dog growl ×3) | **`0`** | `14.592 s` | **`14.784 s`** (`+192 ms`) |
| `livekit-agents==1.9.7` (`silero.VAD`) | `5` (cough, sneeze, singing, dog growl ×2) | **`0`** | `14.336 s` | **`14.624 s`** (`+288 ms`) |
| `TEN-VAD==1.0.6` (`TenVad`) | `5` (cough, sneeze, singing, dog growl ×2) | **`0`** | `14.416 s` | **`14.768 s`** (`+352 ms`) |

Decoded `vocal-cues v0.2.0` events: `cough` (`1.48–2.76 s`), `sneeze` (`4.84–5.38 s`), `music_singing` (`6.84–11.04 s`), `non_speech_alert` (`11.58–12.36 s`, `12.80–13.34 s`), zero false cues on reverberant speech.

### 2. `02_singing_then_speech_override.wav` (`10.50 s`)

Continuous acapella singing (`0.50–9.70 s`), with a human caller speaking directly over the same singing bed at `5.00–7.68 s` (`+10 dB` SNR).

| Real Host Runtime | Raw VAD False Starts (Solo Singing) | **`+ vocal-cues v0.2.0` False** | Raw Speech-Over-Music | **`+ vocal-cues v0.2.0` Speech-Over-Music** |
|---|---:|---:|---:|---:|
| `pipecat-ai==1.19.0` (`SileroVADAnalyzer`) | `1` (`0.960 s`) | **`0`** | `5.408 s` | **`5.568 s`** (`+160 ms`) |
| `livekit-agents==1.9.7` (`silero.VAD`) | `1` (`0.640 s`) | **`0`** | `5.312 s` | **`5.312 s`** (`+0 ms`) |
| `TEN-VAD==1.0.6` (`TenVad`) | `1` (`0.752 s`, stuck open) | **`0`** | stuck open | **`5.456 s`** (clean onset) |

Decoded `vocal-cues v0.2.0` events: `music_singing` (`0.58–5.24 s`), pauses cleanly during caller speech (`speech_present` override), resumes `music_singing` (`7.62–10.54 s`).

### 3. `03_throat_bark_vs_reverb_caller.wav` (`11.56 s`)

Throat clearing (`0.60–2.90 s`), dog barking (`3.65–6.45 s`), then a real human caller in an unseen reverberant room (`7.20–10.76 s`, `RT60 = 0.91 s`).

| Real Host Runtime | Raw VAD False Barge-Ins | **`+ vocal-cues v0.2.0` False** | Raw Speech Onset | **`+ vocal-cues v0.2.0` Speech Onset** |
|---|---:|---:|---:|---:|
| `pipecat-ai==1.19.0` (`SileroVADAnalyzer`) | `1` (throat clear) | **`0`** | `7.712 s` | **`7.872 s`** (`+160 ms`) |
| `livekit-agents==1.9.7` (`silero.VAD`) | `1` (throat clear) | **`0`** | `8.928 s` | **`8.928 s`** (`+0 ms`) |
| `TEN-VAD==1.0.6` (`TenVad`) | `2` (throat clear, dog bark) | **`0`** | `7.632 s` | **`7.872 s`** (`+240 ms`) |

## Clip Attribution & Licenses

| Scenario | Segment | Source Corpus (Held-Out Split) | Clip ID | License |
|---|---|---|---|---|
| `01` | `cough` | VocalSound (`test`) | `m2047_0_cough` | `CC-BY-SA-4.0` |
| `01` | `sneeze` | VocalSound (`test`) | `m0750_0_sneeze` | `CC-BY-SA-4.0` |
| `01`, `02` | `music_singing` | FSD50K (`eval`) | `fsd_371355` | `CC0-1.0` |
| `01` | `dog_growl` | FSD50K (`eval`, *"Dog Growling at Microphone.wav"* by `va7mjl`) | `fsd_262520` | `CC-BY-3.0` |
| `01` | `reverb_speech` | LibriSpeech (`test-clean`) + OpenRIR-CCBY (`test`) | `8463-287645-0014` + `0160_homula_rir__polimi_seminar_room__0018` | `CC-BY-4.0` |
| `02` | `speech_over_music` | LibriSpeech (`test-clean`) + FSD50K (`eval`) | `7729-102255-0013` + `fsd_371355` | `CC-BY-4.0` / `CC0-1.0` |
| `03` | `throat_clearing` | VocalSound (`test`) | `f1941_1_throatclearing` | `CC-BY-SA-4.0` |
| `03` | `dog_bark` | FSD50K (`eval`) | `fsd_394223` | `CC0-1.0` |
| `03` | `reverb_speech` | LibriSpeech (`test-clean`) + OpenRIR-CCBY (`test`) | `260-123440-0005` + `0063_but_reverbdb__vut_fit_c236__0017` | `CC-BY-4.0` |
