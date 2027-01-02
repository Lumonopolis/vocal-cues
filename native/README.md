# Native C99 SDK, Standalone CLI & WASM-SIMD128 Kernel (`vocal-cues v0.2.2`)

Zero-ORT, zero-Python C99 inference stack for C/C++/Rust/Go/Swift voice servers and browsers:

1. **Public C99 SDK (`vocal_cues_api.h` + `libvocal_cues.{dylib,so,a,dll,lib}` + `CMakeLists.txt` + `vocal-cues.pc`):**
   - Immutable shared model (`vc_model_init_from_file`, `vc_model_init_from_buffer`, `vc_model_free`) safe across 1,000+ concurrent voice rooms.
   - Arbitrary-chunk, arbitrary-sample-rate streaming detector (`vc_detector_accept_waveform`, `vc_detector_accept_pcm16`, `vc_detector_is_ready`, `vc_detector_step`, `vc_detector_step_event`) plus single-core `B=4` weight-shared multi-stream batching (`vc_detector_step_batch`, `vc_stream_step_batch_pcm`, `vc_stream_step_batch_gate`) with bit-exact `0.00` parity against single-stream execution and zero heap allocations per frame.
   - One-call ASR guards (`vc_filter_segment_for_asr`, `vc_filter_pcm_for_asr`) for `whisper.cpp` and `sherpa-onnx` (see `examples/c/`).
   - Compact per-call state: `21.7 KiB` (`Q4`) / `35.7 KiB` (`Q4Q8`/`Q8`) — `1,000` concurrent rooms in `25.0 MiB` (`Q4`) / `35.4 MiB` (`Q4Q8`) RSS delta, running up to **`0.0179 ms` / `20 ms` frame (`1,115×` RT)** on 1 Apple M4 Max P-core (`B=4` batched `Q4Q8`).
2. **Standalone Embedded Single-Binary CLI (`vocal-cues`):** Zero runtime files or dependencies beyond `libc`/`libm`; runs WAV timeline inspection, `--json`, `--filter-wav`, and `--bench` out of the box across macOS (arm64/x64), Linux (x64), and Windows (MSVC x64). Recommended embedded profile: `vocal_cues_v02_q4q8.vcbin` (`1.149 MiB` sensitivity-pruned Q4/Q8 weights -> `~1.26 MiB` single binary, zero reverb/speech/alert regression across 5,331 held-out clips).
3. **Freestanding WASM-SIMD128 Kernel (`vocal_cues_kernel.wasm`, `< 35 KiB`, zero imports):** Built strictly from `vocal_cues.c` (`-nostdlib`) for `AudioWorkletProcessor` and Cloudflare Workers, paired with `1.149 MiB` `Q4Q8` default browser weights (`< 0.10 ms / 20 ms` frame on V8 P-core, `0 B` per-frame heap growth).

## Build (CMake or Shell)

```bash
# CMake: builds libvocal_cues.{a,so,dylib}, vocal-cues.pc, and optional embedded CLI
# (pass -DVOCAL_CUES_ENABLE_AVX2=OFF on pre-2013 x86_64 CPUs without AVX2/FMA/F16C)
cmake -S native -B build -DVOCAL_CUES_EMBED_VCBIN=/path/to/vocal_cues_v02_q4q8.vcbin
cmake --build build -j

# Or build native + WASM-SIMD128 + standalone CLI directly
VC_EMBED_VCBIN=/path/to/vocal_cues_v02_q4q8.vcbin ./native/build.sh
```

## C99 Quickstart (`vocal_cues_api.h`)

```c
#include "vocal_cues_api.h"

vc_model_t *model = vc_model_init_from_file("vocal_cues_v02_q4q8.vcbin");
vc_detector_t *det = vc_detector_create(model, NULL); /* locked v0.2.2 defaults */

vc_detector_accept_waveform(det, 16000, chunk_512, 512);
vc_event_t ev;
while (vc_detector_step_event(det, silero_vad_prob, &ev) > 0) {
    /* ev.type (START / SUPPRESSED / END), ev.gate.allow_barge_in, ev.gate.cue_probs[10] */
}

vc_detector_destroy(det);
vc_model_free(model);
```

Drop-in `< 30`-line integrations for `whisper.cpp` and `sherpa-onnx` live in `examples/c/whisper_cpp_guard.c` and `examples/c/sherpa_onnx_bargein_guard.c`.
