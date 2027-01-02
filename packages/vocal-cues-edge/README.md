# vocal-cues-edge

Zero-dependency 34.4 KiB (13.7 KiB gzip) WASM-SIMD128 streaming barge-in gate (`.vcbin` v3/v4: Q4, mixed-bit Q4/Q8 `1.15 MiB`, Q8, FP16) for Node.js, Bun, Deno, Cloudflare Workers, and browsers. No `onnxruntime-web`, no `onnxruntime-node`, and no bundler asset shims.

Blocks coughs, throat clears, sniffs, sneezes, sighs, breathing, music/singing, crying, and phone alerts from falsely interrupting your voice agent, while letting real speech barge in at 20 ms hop.

## Node.js / Bun / Deno

```ts
import { VocalCuesGate } from "vocal-cues-edge";

const gate = await VocalCuesGate.fromFile("./vocal_cues_v02_q4q8.vcbin");
const res = gate.push(pcm16kChunk, vadProb); // Float32Array or Int16Array
if (res && !res.allowBargeIn) {
  console.log("suppressed:", res.suppressingClass, res.suppressingProb);
}
```

## Cloudflare Workers

```ts
import { VocalCuesGate } from "vocal-cues-edge";
import wasm from "vocal-cues-edge/wasm";

const gate = await VocalCuesGate.create(weightsArrayBuffer, { wasm });
const res = gate.step(pcm320, vadProb);
```

## Browser AudioWorklet (live mic)

```ts
import { createMicGate } from "vocal-cues-edge";

const weights = await (await fetch("/vocal_cues_v02_q4q8.vcbin")).arrayBuffer();
const micGate = await createMicGate(audioContext, weights, {
  onSuppressed: (label, prob) => console.log("muted false barge-in:", label, prob),
  onBargeIn: () => interruptAgent(),
});
sourceNode.connect(micGate.node);
```

## License

Apache-2.0.
