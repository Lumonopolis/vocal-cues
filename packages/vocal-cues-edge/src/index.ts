/**
 * vocal-cues-edge — Zero-dependency 34.27 KiB (13.62 KiB gzip) WASM-SIMD128
 * streaming barge-in gate for Node.js, Bun, Deno, Cloudflare Workers, and browsers.
 *
 * Eliminates onnxruntime-web (150+ MB) and onnxruntime-node (300+ MB) completely.
 * Apache-2.0 — Lumonopolis / vocal-cues
 */

export const SAMPLE_RATE = 16000;
export const CHUNK_SAMPLES = 320;
export const FRAME_HOP_MS = 20;

export const CLASSES = [
  "laughter",
  "sigh",
  "cough",
  "throat_clearing",
  "sneeze",
  "sniff",
  "breathing",
  "music_singing",
  "crying_sobbing",
  "non_speech_alert",
] as const;

export type VocalCueClass = (typeof CLASSES)[number];
export type SuppressingLabel = VocalCueClass | "non_speech" | null;
export type PcmInput = Float32Array | Int16Array;
export type BinaryInput = ArrayBuffer | ArrayBufferView;

interface WasmExports {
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

export interface GateResult {
  allowBargeIn: boolean;
  suppressingClass: SuppressingLabel;
  suppressingProb: number;
  speechProb: number;
  /** Live 10-class raw frame probabilities (call `.slice()` if retaining across steps). */
  cueProbs: Float32Array;
  /** Live 10-class hangover-smoothed probabilities (call `.slice()` if retaining across steps). */
  effectiveProbs: Float32Array;
}

export interface GateOptions {
  /** Preloaded WASM module (Cloudflare Workers static import) or raw WASM bytes. */
  wasm?: WebAssembly.Module | BinaryInput;
  /** Custom URL or file path to `vocal_cues_kernel.wasm` when auto-loading. */
  wasmUrl?: string | URL;
  /** Post-cue quiet frames (20 ms each) before automatic state reset (default 25; 0 disables). */
  idleResetFrames?: number;
}

const INV_I16 = 1.0 / 32768.0;

function toUint8View(src: BinaryInput): Uint8Array {
  if (src instanceof Uint8Array) return src;
  if (ArrayBuffer.isView(src)) {
    return new Uint8Array(src.buffer, src.byteOffset, src.byteLength);
  }
  return new Uint8Array(src);
}

function toExactArrayBuffer(src: BinaryInput): ArrayBuffer {
  const u8 = toUint8View(src);
  const out = new ArrayBuffer(u8.byteLength);
  new Uint8Array(out).set(u8);
  return out;
}

function fileUrlToPath(url: URL): string {
  let p = decodeURIComponent(url.pathname);
  if (/^\/[A-Za-z]:\//.test(p)) p = p.slice(1);
  return p;
}

async function readBytesUniversal(target: string | URL): Promise<Uint8Array> {
  const g = globalThis as Record<string, unknown>;
  const isUrl = target instanceof URL;
  const str = isUrl ? target.href : target;
  const isRemote = isUrl ? target.protocol !== "file:" : /^(https?|data|blob):/i.test(target);
  const isFileUrlStr = !isUrl && /^file:\/\//i.test(target);

  if (!isRemote) {
    const fileUrl = isUrl ? target : isFileUrlStr ? new URL(target) : null;
    const fsPath = fileUrl ? fileUrlToPath(fileUrl) : (target as string);
    const deno = g.Deno as { readFile?: (p: string | URL) => Promise<Uint8Array> } | undefined;
    if (deno && typeof deno.readFile === "function") {
      return await deno.readFile(fileUrl ?? fsPath);
    }
    const bun = g.Bun as { file?: (p: string) => { arrayBuffer: () => Promise<ArrayBuffer> } } | undefined;
    if (bun && typeof bun.file === "function") {
      return new Uint8Array(await bun.file(fsPath).arrayBuffer());
    }
    const proc = g.process as { versions?: { node?: string } } | undefined;
    if (proc?.versions?.node) {
      const fsMod = "node:fs/promises";
      const fs = (await import(/* @vite-ignore */ fsMod)) as {
        readFile: (p: string | URL) => Promise<Uint8Array>;
      };
      return new Uint8Array(await fs.readFile(fileUrl ?? fsPath));
    }
  }

  if (typeof fetch === "function") {
    const resp = await fetch(str);
    if (!resp.ok) throw new Error(`Failed to fetch ${str}: HTTP ${resp.status}`);
    return new Uint8Array(await resp.arrayBuffer());
  }
  throw new Error(`Unable to load ${str}: no filesystem or fetch API available`);
}

/** Resolve and read the bundled 34.27 KiB `vocal_cues_kernel.wasm` across Node, Bun, Deno, and browsers. */
export async function loadDefaultWasmBytes(wasmUrl?: string | URL): Promise<Uint8Array> {
  const url = wasmUrl ?? new URL("../wasm/vocal_cues_kernel.wasm", import.meta.url);
  return await readBytesUniversal(url);
}

async function instantiateKernel(
  wasm?: WebAssembly.Module | BinaryInput,
  wasmUrl?: string | URL
): Promise<WasmExports> {
  if (wasm instanceof WebAssembly.Module) {
    const instance = await WebAssembly.instantiate(wasm, {});
    return instance.exports as unknown as WasmExports;
  }
  const bytes = wasm ? toExactArrayBuffer(wasm) : toExactArrayBuffer(await loadDefaultWasmBytes(wasmUrl));
  const res = await WebAssembly.instantiate(bytes, {});
  return res.instance.exports as unknown as WasmExports;
}

export class VocalCuesGate {
  private readonly ex: WasmExports;
  private readonly streamPtr: number;
  private readonly pcmPtr: number;
  private readonly outPtr: number;
  private readonly flushCuePtr: number;
  private readonly flushSpPtr: number;
  private pcmView: Float32Array;
  private outI32: Int32Array;
  private outF32: Float32Array;
  private cachedBuf: ArrayBufferLike;
  private readonly carry = new Float32Array(CHUNK_SAMPLES);
  private carryLen = 0;
  private readonly cueScratch = new Float32Array(10);
  private readonly effScratch = new Float32Array(10);
  private readonly resultScratch: GateResult;

  private constructor(ex: WasmExports, streamPtr: number) {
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
    this.resultScratch = {
      allowBargeIn: false,
      suppressingClass: null,
      suppressingProb: 0,
      speechProb: 0,
      cueProbs: this.cueScratch,
      effectiveProbs: this.effScratch,
    };
  }

  /** Create a streaming gate from `.vcbin` weights bytes (auto-loads bundled WASM unless `opts.wasm` is supplied). */
  static async create(weights: BinaryInput, opts?: GateOptions): Promise<VocalCuesGate> {
    const ex = await instantiateKernel(opts?.wasm, opts?.wasmUrl);
    const wU8 = toUint8View(weights);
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
    return new VocalCuesGate(ex, streamPtr);
  }

  /** Load `.vcbin` weights from disk (Node.js, Bun, or Deno) and create a ready gate. */
  static async fromFile(vcbinPath: string | URL, opts?: GateOptions): Promise<VocalCuesGate> {
    const weights = await readBytesUniversal(vcbinPath);
    return await VocalCuesGate.create(weights, opts);
  }

  /** Fetch `.vcbin` weights over HTTP/HTTPS (Browser, Edge, or Workers) and create a ready gate. */
  static async fromUrl(vcbinUrl: string | URL, opts?: GateOptions): Promise<VocalCuesGate> {
    const [weights, wasm] = await Promise.all([
      readBytesUniversal(vcbinUrl),
      opts?.wasm ? Promise.resolve(opts.wasm) : loadDefaultWasmBytes(opts?.wasmUrl),
    ]);
    return await VocalCuesGate.create(weights, { ...opts, wasm });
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

  private writePcmIntoView(pcm: PcmInput, offset: number, count: number, dstOffset: number): void {
    const dst = this.pcmView;
    if (pcm instanceof Float32Array) {
      dst.set(pcm.subarray(offset, offset + count), dstOffset);
    } else {
      for (let i = 0; i < count; i++) dst[dstOffset + i] = pcm[offset + i] * INV_I16;
    }
  }

  private runLoadedGate(vadProb: number): GateResult {
    const allow = this.ex.vc_wasm_step_gate(this.streamPtr, vadProb) !== 0;
    const sc = this.outI32[1];
    const supCls: SuppressingLabel =
      sc < 0 ? null : sc < CLASSES.length ? CLASSES[sc] : "non_speech";
    for (let c = 0; c < 10; c++) {
      this.cueScratch[c] = this.outF32[4 + c];
      this.effScratch[c] = this.outF32[14 + c];
    }
    const r = this.resultScratch;
    r.allowBargeIn = allow;
    r.suppressingClass = supCls;
    r.suppressingProb = this.outF32[2];
    r.speechProb = this.outF32[3];
    return r;
  }

  reset(): void {
    this.ex.vc_wasm_reset(this.streamPtr);
    this.carryLen = 0;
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

  /** Zero-allocation 20 ms (320-sample @ 16 kHz) barge-in gate step (`Float32Array` or `Int16Array`). */
  step(pcm320: PcmInput, vadProb = 1.0): GateResult {
    if (pcm320.length !== CHUNK_SAMPLES) {
      throw new RangeError(`Expected ${CHUNK_SAMPLES} samples, got ${pcm320.length}`);
    }
    this.refreshViews();
    this.writePcmIntoView(pcm320, 0, CHUNK_SAMPLES, 0);
    return this.runLoadedGate(vadProb);
  }

  /** Stream arbitrary-length 16 kHz PCM (`Float32Array` or `Int16Array`); returns latest GateResult or null. */
  push(pcm: PcmInput, vadProb = 1.0): GateResult | null {
    const n = pcm.length;
    if (n === 0) return null;
    this.refreshViews();
    const total = this.carryLen + n;
    const nChunks = Math.floor(total / CHUNK_SAMPLES);
    if (nChunks === 0) {
      if (pcm instanceof Float32Array) {
        this.carry.set(pcm, this.carryLen);
      } else {
        for (let i = 0; i < n; i++) this.carry[this.carryLen + i] = pcm[i] * INV_I16;
      }
      this.carryLen += n;
      return null;
    }

    let pos = 0;
    let last: GateResult | null = null;
    for (let ci = 0; ci < nChunks; ci++) {
      if (this.carryLen > 0) {
        const need = CHUNK_SAMPLES - this.carryLen;
        this.pcmView.set(this.carry.subarray(0, this.carryLen), 0);
        this.writePcmIntoView(pcm, pos, need, this.carryLen);
        pos += need;
        this.carryLen = 0;
      } else {
        this.writePcmIntoView(pcm, pos, CHUNK_SAMPLES, 0);
        pos += CHUNK_SAMPLES;
      }
      last = this.runLoadedGate(vadProb);
    }

    const rem = n - pos;
    if (rem > 0) {
      if (pcm instanceof Float32Array) {
        this.carry.set(pcm.subarray(pos, n), 0);
      } else {
        for (let i = 0; i < rem; i++) this.carry[i] = pcm[pos + i] * INV_I16;
      }
      this.carryLen = rem;
    }
    return last;
  }

  /** Zero-allocation 20 ms raw model step returning live `cueProbs` and `speechProb`. */
  stepPcm(pcm320: PcmInput): { cueProbs: Float32Array; speechProb: number } {
    if (pcm320.length !== CHUNK_SAMPLES) {
      throw new RangeError(`Expected ${CHUNK_SAMPLES} samples, got ${pcm320.length}`);
    }
    this.refreshViews();
    this.writePcmIntoView(pcm320, 0, CHUNK_SAMPLES, 0);
    this.ex.vc_wasm_step_pcm(this.streamPtr);
    for (let c = 0; c < 10; c++) this.cueScratch[c] = this.outF32[4 + c];
    return { cueProbs: this.cueScratch, speechProb: this.outF32[3] };
  }

  /** Flush final 2 bounded lookahead frames (40 ms) at end-of-stream. */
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

export const MIC_WORKLET_NAME = "vocal-cues-edge-worklet";

const MIC_WORKLET_SOURCE = `
class VocalCuesEdgeWorklet extends AudioWorkletProcessor {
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
    this.stopped = false;
    this.ex = null;
    this.streamPtr = 0;
    this.pcmView = null;
    this.outI32 = null;
    this.outF32 = null;
    this.vadProb = 1.0;
    this.frames = 0;
    this.port.onmessage = (ev) => {
      const m = ev.data;
      if (!m || !m.type) return;
      if (m.type === "init") this._init(m.wasmBytes, m.weightsBytes, m.idleResetFrames);
      else if (m.type === "vad") this.vadProb = m.vadProb;
      else if (m.type === "stop") {
        this.stopped = true;
        this.ready = false;
      } else if (m.type === "reset") {
        this.ringPos = this.decAccum = this.decCount = this.phase = this.prev = 0;
        this.hasPrev = false;
        this.frames = 0;
        if (this.ex && this.streamPtr) this.ex.vc_wasm_reset(this.streamPtr);
      }
    };
  }

  _step() {
    const t0 = typeof performance !== "undefined" ? performance.now() : 0;
    const allow = this.ex.vc_wasm_step_gate(this.streamPtr, this.vadProb) !== 0;
    const dt = typeof performance !== "undefined" ? (performance.now() - t0) : 0;
    this.frames += 1;
    const f = this.outF32, i = this.outI32;
    this.port.postMessage({
      type: "frame",
      frame: this.frames,
      allowBargeIn: allow,
      suppressingClassIndex: i[1],
      suppressingProb: f[2],
      speechProb: f[3],
      cueProbs: [f[4], f[5], f[6], f[7], f[8], f[9], f[10], f[11], f[12], f[13]],
      stepMs: dt,
      heapUsed: this.ex.vc_wasm_heap_used(),
    });
  }

  async _init(wasmBytes, weightsBytes, idleResetFrames) {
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
      this.port.postMessage({ type: "error", message: String((err && err.message) || err) });
    }
  }

  process(inputs) {
    if (this.stopped) return false;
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
    const dst = this.pcmView, fs = this.frameSamples;
    let rp = this.ringPos;
    if (this.intFactor === 1) {
      for (let i = 0; i < monoLen; i++) {
        dst[rp++] = mono[i];
        if (rp === fs) { rp = 0; this._step(); }
      }
    } else if (this.intFactor > 1) {
      const f = this.intFactor, inv = 1 / f;
      let acc = this.decAccum, cnt = this.decCount;
      for (let i = 0; i < monoLen; i++) {
        acc += mono[i];
        if (++cnt === f) {
          dst[rp++] = acc * inv;
          acc = 0; cnt = 0;
          if (rp === fs) { rp = 0; this._step(); }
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
        if (rp === fs) { rp = 0; this._step(); }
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
registerProcessor("${MIC_WORKLET_NAME}", VocalCuesEdgeWorklet);
`;

const _registeredContexts = new WeakMap<BaseAudioContext, Promise<void>>();

export interface MicGateFrame {
  frame: number;
  allowBargeIn: boolean;
  suppressingClass: SuppressingLabel;
  suppressingProb: number;
  speechProb: number;
  cueProbs: number[];
  stepMs: number;
  heapUsedBytes: number;
}

export interface MicGateCallbacks {
  onFrame?: (frame: MicGateFrame) => void;
  onSuppressed?: (label: Exclude<SuppressingLabel, null>, prob: number, frame: MicGateFrame) => void;
  onBargeIn?: (frame: MicGateFrame) => void;
}

export interface MicGateHandle {
  node: AudioWorkletNode;
  initMs: number;
  heapUsedBytes: number;
  memoryBytes: number;
  setVadProb: (vadProb: number) => void;
  reset: () => void;
  dispose: () => void;
}

export interface MicGateOptions {
  wasmBytes?: BinaryInput;
  wasmUrl?: string | URL;
  idleResetFrames?: number;
  connectSilentSink?: boolean;
}

/**
 * Browser drop-in AudioWorkletProcessor running vocal-cues directly on the audio render thread
 * with zero onnxruntime-web and zero WASM heap growth (Safari/WebKit + Chromium).
 */
export async function createMicGate(
  audioContext: BaseAudioContext,
  weights: BinaryInput,
  callbacks: MicGateCallbacks,
  options?: MicGateOptions
): Promise<MicGateHandle> {
  let regPromise = _registeredContexts.get(audioContext);
  if (!regPromise) {
    regPromise = (async () => {
      const url = URL.createObjectURL(new Blob([MIC_WORKLET_SOURCE], { type: "application/javascript" }));
      try {
        await audioContext.audioWorklet.addModule(url);
      } catch (err) {
        _registeredContexts.delete(audioContext);
        throw err;
      } finally {
        URL.revokeObjectURL(url);
      }
    })();
    _registeredContexts.set(audioContext, regPromise);
  }
  await regPromise;

  const wasmRaw = options?.wasmBytes ?? (await loadDefaultWasmBytes(options?.wasmUrl));
  const keepAlive = options?.connectSilentSink ?? true;
  const node = new AudioWorkletNode(audioContext, MIC_WORKLET_NAME, {
    numberOfInputs: 1,
    numberOfOutputs: keepAlive ? 1 : 0,
    ...(keepAlive ? { outputChannelCount: [1] } : {}),
    processorOptions: { outputSampleRate: SAMPLE_RATE, frameSamples: CHUNK_SAMPLES },
  });

  let silentSink: GainNode | null = null;
  const dispose = (): void => {
    try {
      node.port.postMessage({ type: "stop" });
    } catch {
      // Ignore if port is already closed.
    }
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
    readyInfo = await new Promise((resolve, reject) => {
      node.port.onmessage = (ev: MessageEvent) => {
        const d = ev.data;
        if (!d) return;
        if (d.type === "ready") {
          node.port.onmessage = (fev: MessageEvent) => {
            const fd = fev.data;
            if (!fd || fd.type !== "frame") return;
            const sc: number = fd.suppressingClassIndex;
            const supLbl: SuppressingLabel =
              sc < 0 ? null : sc < CLASSES.length ? CLASSES[sc] : "non_speech";
            const frame: MicGateFrame = {
              frame: fd.frame,
              allowBargeIn: fd.allowBargeIn,
              suppressingClass: supLbl,
              suppressingProb: fd.suppressingProb,
              speechProb: fd.speechProb,
              cueProbs: fd.cueProbs,
              stepMs: fd.stepMs,
              heapUsedBytes: fd.heapUsed,
            };
            callbacks.onFrame?.(frame);
            if (!frame.allowBargeIn && supLbl !== null) {
              callbacks.onSuppressed?.(supLbl, frame.suppressingProb, frame);
            } else if (frame.allowBargeIn) {
              callbacks.onBargeIn?.(frame);
            }
          };
          resolve({ initMs: d.initMs, heapUsed: d.heapUsed, memoryBytes: d.memoryBytes });
        } else if (d.type === "error") {
          reject(new Error(d.message || "AudioWorklet WASM init failed"));
        }
      };
      const wasmCopy = toExactArrayBuffer(wasmRaw);
      const weightsCopy = toExactArrayBuffer(weights);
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
