# Changelog

## 0.1.1 (2026-12-30)

- Fix `VocalCuesVAD` initialization on real `livekit-agents >= 1.9` (`VADCapabilities(update_interval=...)` fallback and `metrics_collected` event forwarding).
- Fix `VocalCuesVADAnalyzer` on real `pipecat-ai >= 1.19` (handle uninitialized `sample_rate == 0`, lazy `_vad_frames_num_bytes` init, and 1-element NumPy array return from `SileroVADAnalyzer.voice_confidence()`).
- Make `streaming_onnx_path` optional in `VocalCuesVAD`, `VocalCuesVADAnalyzer`, and `VocalCuesBargeInProcessor` via shared `resolve_default_model()`.
- Add runnable single-file Pipecat and LiveKit foundational examples (`examples/`) and live end-to-end tests against real `pipecat-ai` and `livekit-agents` + `livekit-plugins-silero`.
- Add cross-detector `BENCHMARKS.md` evaluations across `Silero v5`, `TEN-VAD 1.0.6`, unseen `OpenRIR-CCBY` rooms + `8 kHz` telephony, `pipecat-ai/backchannel-detector`, and `tetiai/euphon-vad-r`.

## 0.1.0 (2026-12-29)

- Initial release: 4.3 MiB INT8 / 7.5 MiB FP16 causal 20 ms streaming ONNX/WASM 7-class non-speech vocalization and breath detector, Python CLI/library, `vocal-cues-web`, and companion barge-in adapters.
