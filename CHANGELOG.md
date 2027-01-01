# Changelog

## 0.2.0 (2026-12-31)

- **Compact 10-class + `speech_present` streaming model:** Redesigned architecture (3-conv spectral stem, 5 dilated causal ConvNeXt blocks, 2-layer 224-d UniGRU; 1.84M params) cuts streaming INT8 size by 43.5% (`4.31 -> 2.44 MiB`), cuts FP16 by 52.7% (`7.48 -> 3.54 MiB`), and runs 2.6× faster (`0.20 ms / 20 ms`, ~100× real-time on 1 Apple M4 Max core).
- **Expanded distractor coverage:** Adds `music_singing` (singing, vocal/instrumental music, piano, guitar), `crying_sobbing`, and `non_speech_alert` (dog bark, alarms/sirens) while preserving indices `0..6` backward compatibility.
- **Unified `speech_confirm` + background `speech_override` gate:** Cuts median added barge-in delay 3× (`+96 -> +32 ms`), fixes `v0.1.1`'s unseen reverberant room speech drop (`86.2% -> 98.5%` on unseen OpenRIR-CCBY rooms; `97.9%` at 8 kHz), keeps `99.0%` of speech-over-background-music turns (5–12 dB SNR), adds exact digital-zero WebRTC DTX silence robustness, and adds one-shot post-cue idle state reset (`0.5 s` quiet) in both Python and TypeScript so prior coughs or alerts never carry stale GRU bias into later speech turns.
- **Pipecat & LiveKit adapter upgrades:** Adds `async def cleanup()` forwarding on `VocalCuesVADAnalyzer`, `@property def min_silence_duration` forwarding and `VocalCuesVAD.load(...)` on LiveKit `VocalCuesVAD`, and `speech_confirm_threshold` / `speech_override_threshold` forwarding across Python and `vocal-cues-web` (`0.2.0`).
- **100-concurrent-call shared ONNX session pool (`share_session=True`):** Adds a thread-safe LRU-cached `ort.InferenceSession` pool (`get_shared_onnx_session`, `clear_session_cache`, `session_cache_info`) keyed by `(resolved_path, mtime_ns, size, threads, providers)` with per-key cold-start locking and strictly isolated per-call state. Cuts 100-call connect latency `389×` (`22.10 -> 0.057 ms/call`) and active incremental RSS `45×` (`619.5 -> 13.8 MiB`; `0.64 KiB/call` idle, `141.4 KiB/call` active) with bit-exact (`0.0` diff) 16-thread isolation.
- **Browser AudioWorklet & Safari/WebKit WASM hardening (`vocal-cues-web@0.2.0`):** Fixes inline `VOCAL_CUES_WORKLET_SOURCE` module-binding isolation, prevents duplicate `registerProcessor` throws across restarts on one `AudioContext` via `WeakSet`, adds a zero-feedback silent `GainNode` keep-alive for Safari/WebKit, eliminates per-frame audio-thread closures and `~105 KiB/frame` ONNX state array churn, and accelerates Log-Mel via sparse triangular filterbank bounds (`0.45 ms` Chromium / `0.32 ms` WebKit per `20 ms` WASM frame).

## 0.1.1 (2026-12-30)

- Fix `VocalCuesVAD` initialization on real `livekit-agents >= 1.9` (`VADCapabilities(update_interval=...)` fallback and `metrics_collected` event forwarding).
- Fix `VocalCuesVADAnalyzer` on real `pipecat-ai >= 1.19` (handle uninitialized `sample_rate == 0`, lazy `_vad_frames_num_bytes` init, and 1-element NumPy array return from `SileroVADAnalyzer.voice_confidence()`).
- Make `streaming_onnx_path` optional in `VocalCuesVAD`, `VocalCuesVADAnalyzer`, and `VocalCuesBargeInProcessor` via shared `resolve_default_model()`.
- Add runnable single-file Pipecat and LiveKit foundational examples (`examples/`) and live end-to-end tests against real `pipecat-ai` and `livekit-agents` + `livekit-plugins-silero`.
- Add cross-detector `BENCHMARKS.md` evaluations across `Silero v5`, `TEN-VAD 1.0.6`, unseen `OpenRIR-CCBY` rooms + `8 kHz` telephony, `pipecat-ai/backchannel-detector`, and `tetiai/euphon-vad-r`.

## 0.1.0 (2026-12-29)

- Initial release: 4.3 MiB INT8 / 7.5 MiB FP16 causal 20 ms streaming ONNX/WASM 7-class non-speech vocalization and breath detector, Python CLI/library, `vocal-cues-web`, and companion barge-in adapters.
