# Freestanding C99 & WASM-SIMD128 Kernel (`vocal-cues v0.2.0`)

One single-file C99 kernel (`vocal_cues.h` + `vocal_cues.c`) replaces both `onnxruntime` on CPU servers and `onnxruntime-web` in browsers. It compiles with zero runtime dependencies (no libc/libm on WASM) to:

1. **Browser WASM-SIMD128 (`vocal_cues_kernel.wasm`, ~22.3 KiB, zero external imports):** executes directly inside an `AudioWorkletProcessor` on the browser audio thread with zero per-frame allocations across Safari/WebKit and Chromium.
2. **Native C-ABI shared library (`libvocal_cues.{dylib,so}`, ~66 KiB):** uses ARM64 NEON+DotProd (`SDOT`) / FP16 or x86-64 AVX2, shares one read-only `mmap` weights view across threads, and holds per-call state in a compact `31.6 KiB` (`Q8`) or `53.4 KiB` (`FP16`) struct.

## Build & Export

```bash
# Compile libvocal_cues.{dylib,so} and vocal_cues_kernel.wasm
./native/build.sh

# Export locked v0.2.0 weights (.vcbin v3: Q8 ~1.98 MiB and FP16 ~3.58 MiB)
python3 native/export_vcbin.py --ckpt /path/to/vocal_cues_v02_best.pt --out-dir native/weights
```

## C-ABI Quickstart

```c
#include "vocal_cues.h"

vc_weights_t w;
vc_weights_init(&w, vcbin_mmap_ptr, vcbin_size);

void *mem = aligned_alloc(64, (vc_stream_size(&w) + 63) & ~63);
vc_stream_t *stream = (vc_stream_t *)mem;
vc_stream_init(stream, &w, NULL); /* locked v0.2.0 barge-in gate defaults */

vc_gate_result_t res;
vc_stream_step_gate(stream, pcm320_16k, silero_vad_prob, &res);
/* res.allow_barge_in, res.suppressing_class, res.speech_prob, res.cue_probs[10] */
```

## Browser AudioWorklet Quickstart (Zero `onnxruntime-web`)

```ts
import { createNativeWasmWorkletNode } from "vocal-cues-web/native";

const [wasmBytes, weightsBytes] = await Promise.all([
  fetch("/vocal_cues_kernel.wasm").then((r) => r.arrayBuffer()),
  fetch("/vocal_cues_v02_q8.vcbin").then((r) => r.arrayBuffer()),
]);

const handle = await createNativeWasmWorkletNode(audioCtx, wasmBytes, weightsBytes, (frame) => {
  // frame.allowBargeIn, frame.suppressingClass, frame.speechProb
});
micSource.connect(handle.node);
```
