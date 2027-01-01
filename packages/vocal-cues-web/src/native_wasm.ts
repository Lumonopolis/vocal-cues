/**
 * Zero-dependency freestanding WASM-SIMD128 runtime for vocal-cues v0.2.0.
 *
 * Eliminates onnxruntime-web completely (~22.3 KiB kernel, zero external imports).
 * Runs synchronously in main thread, Web Workers, Node.js, or directly inside
 * an AudioWorkletProcessor with zero per-frame heap allocations.
 */

import { CLASSES, type VocalCueClass } from "./decode.js";
import { CHUNK_SAMPLES, SAMPLE_RATE } from "./mel.js";

export interface NativeWasmExports {
  memory: WebAssembly.Memory;
  vc_wasm_alloc(bytes: number): number;
  vc_wasm_heap_used(): number;
  vc_wasm_init_weights(bufPtr: number, bufLen: number): number;
  vc_wasm_create_stream(): number;
  vc_wasm_reset(streamPtr: number): void;
  vc_wasm_set_idle_reset(streamPtr: number, frames: number): void;
  vc_wasm_pcm_ptr(): number;
  vc_wasm_out_ptr(): number;
  vc_wasm_step_gate(streamPtr: number, vadProb: number): number;
  vc_wasm_step_pcm(streamPtr: number): void;
  vc_wasm_flush(streamPtr: number, cues20Ptr: number, sp2Ptr: number): void;
}

export interface NativeWasmGateResult {
  allowBargeIn: boolean;
  suppressingClass: VocalCueClass | "non_speech" | null;
  suppressingProb: number;
  speechProb: number;
  cueProbs: Float32Array;
  effectiveProbs: Float32Array;
}

export class NativeWasmVocalCues {
  private readonly ex: NativeWasmExports;
  private readonly streamPtr: number;
  private readonly pcmPtr: number;
  private readonly outPtr: number;
  private readonly flushCuePtr: number;
  private readonly flushSpPtr: number;
  private pcmView: Float32Array;
  private outI32: Int32Array;
  private outF32: Float32Array;
  private cachedBuf: ArrayBufferLike;
  private readonly cueScratch = new Float32Array(10);
  private readonly effScratch = new Float32Array(10);

  private constructor(ex: NativeWasmExports, streamPtr: number) {
    this.ex = ex;
    this.streamPtr = streamPtr;
    this.pcmPtr = ex.vc_wasm_pcm_ptr();
    this.outPtr = ex.vc_wasm_out_ptr();
    this.flushCuePtr = ex.vc_wasm_alloc(20 * 4);
    this.flushSpPtr = ex.vc_wasm_alloc(2 * 4);
    if (this.flushCuePtr === 0 || this.flushSpPtr === 0) {
      throw new Error("vc_wasm_alloc failed for flush scratch buffers");
    }
    this.cachedBuf = ex.memory.buffer;
    this.pcmView = new Float32Array(this.cachedBuf, this.pcmPtr, CHUNK_SAMPLES);
    this.outI32 = new Int32Array(this.cachedBuf, this.outPtr, 24);
    this.outF32 = new Float32Array(this.cachedBuf, this.outPtr, 24);
  }

  static async create(
    wasmBytes: BufferSource,
    weightsBytes: ArrayBuffer | Uint8Array,
    opts?: { idleResetFrames?: number }
  ): Promise<NativeWasmVocalCues> {
    const inst = await WebAssembly.instantiate(wasmBytes, {});
    const ex = inst.instance.exports as unknown as NativeWasmExports;
    const wU8 = weightsBytes instanceof Uint8Array ? weightsBytes : new Uint8Array(weightsBytes);
    const wPtr = ex.vc_wasm_alloc(wU8.byteLength);
    if (wPtr === 0) throw new Error("vc_wasm_alloc failed for weights buffer");
    new Uint8Array(ex.memory.buffer, wPtr, wU8.byteLength).set(wU8);
    const rc = ex.vc_wasm_init_weights(wPtr, wU8.byteLength);
    if (rc !== 0) throw new Error(`vc_wasm_init_weights failed with code ${rc}`);
    const streamPtr = ex.vc_wasm_create_stream();
    if (streamPtr === 0) throw new Error("vc_wasm_create_stream failed");
    if (opts?.idleResetFrames !== undefined) {
      ex.vc_wasm_set_idle_reset(streamPtr, opts.idleResetFrames);
    }
    return new NativeWasmVocalCues(ex, streamPtr);
  }

  private refreshViews(): void {
    const buf = this.ex.memory.buffer;
    if (buf !== this.cachedBuf) {
      this.cachedBuf = buf;
      this.pcmView = new Float32Array(buf, this.pcmPtr, CHUNK_SAMPLES);
      this.outI32 = new Int32Array(buf, this.outPtr, 24);
      this.outF32 = new Float32Array(buf, this.outPtr, 24);
    }
  }

  reset(): void {
    this.ex.vc_wasm_reset(this.streamPtr);
  }

  setIdleResetFrames(frames: number): void {
    this.ex.vc_wasm_set_idle_reset(this.streamPtr, frames);
  }

  heapUsedBytes(): number {
    return this.ex.vc_wasm_heap_used();
  }

  memoryBytes(): number {
    return this.ex.memory.buffer.byteLength;
  }

  /** Zero-allocation 20 ms (320-sample) step returning live scratch views (copy if storing). */
  stepGateInPlace(pcm320: Float32Array, vadProb: number): NativeWasmGateResult {
    if (pcm320.length !== CHUNK_SAMPLES) {
      throw new RangeError(`Expected ${CHUNK_SAMPLES} samples, got ${pcm320.length}`);
    }
    this.refreshViews();
    this.pcmView.set(pcm320);
    const allow = this.ex.vc_wasm_step_gate(this.streamPtr, vadProb) !== 0;
    const sc = this.outI32[1];
    const supCls: VocalCueClass | "non_speech" | null =
      sc < 0 ? null : sc < CLASSES.length ? CLASSES[sc] : "non_speech";
    for (let c = 0; c < 10; c++) {
      this.cueScratch[c] = this.outF32[4 + c];
      this.effScratch[c] = this.outF32[14 + c];
    }
    return {
      allowBargeIn: allow,
      suppressingClass: supCls,
      suppressingProb: this.outF32[2],
      speechProb: this.outF32[3],
      cueProbs: this.cueScratch,
      effectiveProbs: this.effScratch,
    };
  }

  /** Zero-allocation 20 ms (320-sample) raw model step (populates cueProbs & speechProb). */
  stepPcmInPlace(pcm320: Float32Array): { cueProbs: Float32Array; speechProb: number } {
    if (pcm320.length !== CHUNK_SAMPLES) {
      throw new RangeError(`Expected ${CHUNK_SAMPLES} samples, got ${pcm320.length}`);
    }
    this.refreshViews();
    this.pcmView.set(pcm320);
    this.ex.vc_wasm_step_pcm(this.streamPtr);
    for (let c = 0; c < 10; c++) this.cueScratch[c] = this.outF32[4 + c];
    return { cueProbs: this.cueScratch, speechProb: this.outF32[3] };
  }

  flush(): { cueProbs: [Float32Array, Float32Array]; speechProbs: [number, number] } {
    this.ex.vc_wasm_flush(this.streamPtr, this.flushCuePtr, this.flushSpPtr);
    this.refreshViews();
    const cView = new Float32Array(this.cachedBuf, this.flushCuePtr, 20);
    const sView = new Float32Array(this.cachedBuf, this.flushSpPtr, 2);
    return {
      cueProbs: [cView.slice(0, 10), cView.slice(10, 20)],
      speechProbs: [sView[0], sView[1]],
    };
  }
}

export const NATIVE_WASM_WORKLET_NAME = "vocal-cues-native-wasm-processor";

/**
 * Self-contained AudioWorkletProcessor that resamples directly into WASM linear memory
 * and executes vocal_cues_kernel.wasm on the browser audio rendering thread
 * (zero onnxruntime-web, zero per-frame Float32Array allocations).
 */
export const NATIVE_WASM_WORKLET_SOURCE = `
class VocalCuesNativeWasmProcessor extends AudioWorkletProcessor {
  constructor(options) {
    super();
    const p = (options && options.processorOptions) || {};
    const inRate = Math.max(1, Math.round(sampleRate || 48000));
    const outRate = Math.max(1, Math.round(p.outputSampleRate || 16000));
    this.frameSamples = Math.max(1, Math.round(p.frameSamples || 320));
    this.intFactor = inRate % outRate === 0 ? inRate / outRate : 0;
    this.ratio = inRate / outRate;
    this.monoScratch = new Float32Array(128);
    this.ringPos = 0;
    this.decAccum = 0;
    this.decCount = 0;
    this.phase = 0;
    this.prev = 0;
    this.hasPrev = false;
    this.ready = false;
    this.ex = null;
    this.streamPtr = 0;
    this.pcmView = null;
    this.outI32 = null;
    this.outF32 = null;
    this.vadProb = 1.0;
    this.frames = 0;
    this.port.onmessage = (ev) => {
      const msg = ev.data;
      if (!msg || !msg.type) return;
      if (msg.type === "init") {
        this._initWasm(msg.wasmBytes, msg.weightsBytes, msg.idleResetFrames);
      } else if (msg.type === "vad") {
        this.vadProb = msg.vadProb;
      } else if (msg.type === "reset") {
        this.ringPos = this.decAccum = this.decCount = this.phase = this.prev = 0;
        this.hasPrev = false;
        this.frames = 0;
        if (this.ex && this.streamPtr) this.ex.vc_wasm_reset(this.streamPtr);
      }
    };
  }

  _stepReadyFrame() {
    const t0 = typeof performance !== "undefined" ? performance.now() : 0;
    const allow = this.ex.vc_wasm_step_gate(this.streamPtr, this.vadProb);
    const dt = typeof performance !== "undefined" ? (performance.now() - t0) : 0;
    this.frames += 1;
    const outF = this.outF32;
    const outI = this.outI32;
    this.port.postMessage({
      type: "frame",
      frame: this.frames,
      allowBargeIn: allow !== 0,
      suppressingClass: outI[1],
      suppressingProb: outF[2],
      speechProb: outF[3],
      cue0: outF[4], cue1: outF[5], cue2: outF[6], cue3: outF[7], cue4: outF[8],
      cue5: outF[9], cue6: outF[10], cue7: outF[11], cue8: outF[12], cue9: outF[13],
      stepMs: dt,
      heapUsed: this.ex.vc_wasm_heap_used(),
    });
  }

  async _initWasm(wasmBytes, weightsBytes, idleResetFrames) {
    try {
      const t0 = typeof performance !== "undefined" ? performance.now() : 0;
      const inst = await WebAssembly.instantiate(wasmBytes, {});
      const ex = inst.instance.exports;
      const wU8 = new Uint8Array(weightsBytes);
      const wPtr = ex.vc_wasm_alloc(wU8.byteLength);
      if (!wPtr) throw new Error("vc_wasm_alloc OOM");
      new Uint8Array(ex.memory.buffer, wPtr, wU8.byteLength).set(wU8);
      const rc = ex.vc_wasm_init_weights(wPtr, wU8.byteLength);
      if (rc !== 0) throw new Error("vc_wasm_init_weights rc=" + rc);
      const sPtr = ex.vc_wasm_create_stream();
      if (!sPtr) throw new Error("vc_wasm_create_stream OOM");
      if (typeof idleResetFrames === "number") ex.vc_wasm_set_idle_reset(sPtr, idleResetFrames);
      this.ex = ex;
      this.streamPtr = sPtr;
      this.pcmView = new Float32Array(ex.memory.buffer, ex.vc_wasm_pcm_ptr(), 320);
      this.outI32 = new Int32Array(ex.memory.buffer, ex.vc_wasm_out_ptr(), 24);
      this.outF32 = new Float32Array(ex.memory.buffer, ex.vc_wasm_out_ptr(), 24);
      this.ready = true;
      const initMs = typeof performance !== "undefined" ? (performance.now() - t0) : 0;
      this.port.postMessage({
        type: "ready",
        initMs,
        heapUsed: ex.vc_wasm_heap_used(),
        memoryBytes: ex.memory.buffer.byteLength,
      });
    } catch (err) {
      this.port.postMessage({ type: "error", message: String(err && err.message || err) });
    }
  }

  process(inputs) {
    const ch = inputs[0];
    if (!this.ready || !ch || !ch.length || !ch[0].length) return true;
    let mono;
    const monoLen = ch[0].length;
    if (ch.length === 1) {
      mono = ch[0];
    } else {
      if (this.monoScratch.length < monoLen) this.monoScratch = new Float32Array(monoLen);
      mono = this.monoScratch;
      const invCh = 1 / ch.length;
      for (let i = 0; i < monoLen; i++) {
        let sum = 0;
        for (let c = 0; c < ch.length; c++) sum += ch[c][i];
        mono[i] = sum * invCh;
      }
    }
    const dst = this.pcmView;
    const fs = this.frameSamples;
    let rp = this.ringPos;
    if (this.intFactor === 1) {
      for (let i = 0; i < monoLen; i++) {
        dst[rp++] = mono[i];
        if (rp === fs) { rp = 0; this._stepReadyFrame(); }
      }
    } else if (this.intFactor > 1) {
      const f = this.intFactor, inv = 1 / f;
      let acc = this.decAccum, cnt = this.decCount;
      for (let i = 0; i < monoLen; i++) {
        acc += mono[i];
        if (++cnt === f) {
          dst[rp++] = acc * inv;
          acc = 0; cnt = 0;
          if (rp === fs) { rp = 0; this._stepReadyFrame(); }
        }
      }
      this.decAccum = acc; this.decCount = cnt;
    } else if (monoLen > 0) {
      let pos = this.phase;
      const ratio = this.ratio, prev = this.prev, hasPrev = this.hasPrev;
      while (pos < monoLen) {
        const i0 = Math.floor(pos), i1 = i0 + 1;
        if (i1 >= monoLen) break;
        const s0 = i0 < 0 ? (hasPrev ? prev : mono[0]) : mono[i0];
        dst[rp++] = s0 + (mono[i1] - s0) * (pos - i0);
        if (rp === fs) { rp = 0; this._stepReadyFrame(); }
        pos += ratio;
      }
      this.prev = mono[monoLen - 1];
      this.hasPrev = true;
      this.phase = pos - monoLen;
    }
    this.ringPos = rp;
    return true;
  }
}
registerProcessor("${NATIVE_WASM_WORKLET_NAME}", VocalCuesNativeWasmProcessor);
`;

const _nativeWorkletContexts = new WeakSet<BaseAudioContext>();

export interface NativeWasmWorkletFrame {
  frame: number;
  allowBargeIn: boolean;
  suppressingClass: number;
  suppressingProb: number;
  speechProb: number;
  cue0: number;
  cue1: number;
  cue2: number;
  cue3: number;
  cue4: number;
  cue5: number;
  cue6: number;
  cue7: number;
  cue8: number;
  cue9: number;
  stepMs: number;
  heapUsed: number;
}

export interface NativeWasmWorkletHandle {
  node: AudioWorkletNode;
  initMs: number;
  heapUsedBytes: number;
  memoryBytes: number;
  setVadProb: (vadProb: number) => void;
  reset: () => void;
  dispose: () => void;
}

/**
 * Instantiate the freestanding WASM-SIMD128 vocal-cues kernel directly inside an
 * AudioWorkletProcessor (Safari/WebKit + Chromium, zero onnxruntime-web).
 */
export async function createNativeWasmWorkletNode(
  audioContext: BaseAudioContext,
  wasmBytes: ArrayBuffer,
  weightsBytes: ArrayBuffer,
  onFrame: (msg: NativeWasmWorkletFrame) => void,
  options?: { idleResetFrames?: number; connectSilentSink?: boolean }
): Promise<NativeWasmWorkletHandle> {
  if (!_nativeWorkletContexts.has(audioContext)) {
    const url = URL.createObjectURL(new Blob([NATIVE_WASM_WORKLET_SOURCE], { type: "application/javascript" }));
    try {
      await audioContext.audioWorklet.addModule(url);
      _nativeWorkletContexts.add(audioContext);
    } finally {
      URL.revokeObjectURL(url);
    }
  }
  const keepAlive = options?.connectSilentSink ?? true;
  const node = new AudioWorkletNode(audioContext, NATIVE_WASM_WORKLET_NAME, {
    numberOfInputs: 1,
    numberOfOutputs: keepAlive ? 1 : 0,
    ...(keepAlive ? { outputChannelCount: [1] } : {}),
    processorOptions: {
      outputSampleRate: SAMPLE_RATE,
      frameSamples: CHUNK_SAMPLES,
    },
  });
  let silentSink: GainNode | null = null;
  const dispose = (): void => {
    node.port.onmessage = null;
    node.disconnect();
    if (silentSink) {
      silentSink.disconnect();
      silentSink = null;
    }
  };
  if (keepAlive) {
    silentSink = audioContext.createGain();
    silentSink.gain.value = 0;
    node.connect(silentSink);
    silentSink.connect(audioContext.destination);
  }

  let readyInfo: { initMs: number; heapUsed: number; memoryBytes: number };
  try {
    readyInfo = await new Promise<{ initMs: number; heapUsed: number; memoryBytes: number }>((resolve, reject) => {
      node.port.onmessage = (ev: MessageEvent) => {
        const d = ev.data;
        if (!d) return;
        if (d.type === "ready") {
          node.port.onmessage = (fev: MessageEvent) => {
            if (fev.data && fev.data.type === "frame") onFrame(fev.data);
          };
          resolve({ initMs: d.initMs, heapUsed: d.heapUsed, memoryBytes: d.memoryBytes });
        } else if (d.type === "error") {
          reject(new Error(d.message || "AudioWorklet WASM init failed"));
        }
      };
      const wasmCopy = wasmBytes.slice(0);
      const weightsCopy = weightsBytes.slice(0);
      node.port.postMessage(
        {
          type: "init",
          wasmBytes: wasmCopy,
          weightsBytes: weightsCopy,
          idleResetFrames: options?.idleResetFrames ?? 25,
        },
        [wasmCopy, weightsCopy]
      );
    });
  } catch (err) {
    dispose();
    throw err;
  }

  return {
    node,
    initMs: readyInfo.initMs,
    heapUsedBytes: readyInfo.heapUsed,
    memoryBytes: readyInfo.memoryBytes,
    setVadProb: (vadProb: number) => node.port.postMessage({ type: "vad", vadProb }),
    reset: () => node.port.postMessage({ type: "reset" }),
    dispose,
  };
}
