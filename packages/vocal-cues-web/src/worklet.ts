/** Zero-dependency WebRTC / AudioWorklet 16 kHz resampler and 20 ms (320-sample) ring buffer. */

import { CHUNK_SAMPLES, SAMPLE_RATE } from "./mel.js";

/**
 * Streaming mono resampler + fixed-size ring buffer turning WebAudio render quanta
 * (e.g. 128 samples @ 48 kHz or 44.1 kHz) into exact 320-sample (20 ms @ 16 kHz) Float32Array frames.
 *
 * Uses literal numeric defaults so PcmResamplerRingBuffer.toString() stays 100% self-contained
 * inside inline Blob AudioWorkletProcessor modules (safe across tsc, Vite, Rollup, and esbuild).
 */
export class PcmResamplerRingBuffer {
  private readonly intFactor: number;
  private readonly ratio: number;
  private readonly frameSamples: number;
  private readonly ring: Float32Array;
  private monoScratch = new Float32Array(128);
  private ringPos = 0;
  private decAccum = 0;
  private decCount = 0;
  private phase = 0;
  private prev = 0;
  private hasPrev = false;

  constructor(inputSampleRate: number, outputSampleRate = 16000, frameSamples = 320) {
    const inRate = Math.max(1, Math.round(inputSampleRate));
    const outRate = Math.max(1, Math.round(outputSampleRate));
    this.frameSamples = Math.max(1, Math.round(frameSamples));
    this.intFactor = inRate % outRate === 0 ? inRate / outRate : 0;
    this.ratio = inRate / outRate;
    this.ring = new Float32Array(this.frameSamples);
  }

  reset(): void {
    this.ringPos = this.decAccum = this.decCount = this.phase = this.prev = 0;
    this.hasPrev = false;
  }

  /** Zero-closure, zero-scratch-allocation streaming push invoking onFrame per completed frame. */
  pushEach(input: Float32Array | readonly Float32Array[], onFrame: (frame: Float32Array) => void): void {
    let mono: Float32Array;
    let monoLen: number;
    if (input instanceof Float32Array) {
      mono = input;
      monoLen = input.length;
    } else if (input.length === 0) {
      return;
    } else if (input.length === 1) {
      mono = input[0];
      monoLen = mono.length;
    } else {
      monoLen = input[0].length;
      if (this.monoScratch.length < monoLen) this.monoScratch = new Float32Array(monoLen);
      mono = this.monoScratch;
      const nCh = input.length;
      const invCh = 1 / nCh;
      for (let i = 0; i < monoLen; i++) {
        let sum = 0;
        for (let c = 0; c < nCh; c++) sum += input[c][i];
        mono[i] = sum * invCh;
      }
    }

    const ring = this.ring;
    const frameSamples = this.frameSamples;
    let ringPos = this.ringPos;

    if (this.intFactor === 1) {
      for (let i = 0; i < monoLen; i++) {
        ring[ringPos++] = mono[i];
        if (ringPos === frameSamples) {
          onFrame(ring.slice());
          ringPos = 0;
        }
      }
    } else if (this.intFactor > 1) {
      const factor = this.intFactor;
      const inv = 1 / factor;
      let acc = this.decAccum;
      let cnt = this.decCount;
      for (let i = 0; i < monoLen; i++) {
        acc += mono[i];
        if (++cnt === factor) {
          ring[ringPos++] = acc * inv;
          acc = 0;
          cnt = 0;
          if (ringPos === frameSamples) {
            onFrame(ring.slice());
            ringPos = 0;
          }
        }
      }
      this.decAccum = acc;
      this.decCount = cnt;
    } else if (monoLen > 0) {
      let pos = this.phase;
      const ratio = this.ratio;
      const prev = this.prev;
      const hasPrev = this.hasPrev;
      while (pos < monoLen) {
        const i0 = Math.floor(pos);
        const i1 = i0 + 1;
        if (i1 >= monoLen) break;
        const s0 = i0 < 0 ? (hasPrev ? prev : mono[0]) : mono[i0];
        ring[ringPos++] = s0 + (mono[i1] - s0) * (pos - i0);
        if (ringPos === frameSamples) {
          onFrame(ring.slice());
          ringPos = 0;
        }
        pos += ratio;
      }
      this.prev = mono[monoLen - 1];
      this.hasPrev = true;
      this.phase = pos - monoLen;
    }
    this.ringPos = ringPos;
  }

  push(input: Float32Array | readonly Float32Array[]): Float32Array[] {
    const out: Float32Array[] = [];
    this.pushEach(input, (frame) => {
      out.push(frame);
    });
    return out;
  }
}

export const VOCAL_CUES_WORKLET_NAME = "vocal-cues-pcm-processor";

/** Inline AudioWorkletProcessor script emitting transferable 320-sample 16 kHz frames via Blob URL. */
export const VOCAL_CUES_WORKLET_SOURCE = `
${PcmResamplerRingBuffer.toString()}
class VocalCuesPcmProcessor extends AudioWorkletProcessor {
  constructor(options) {
    super();
    const p = (options && options.processorOptions) || {};
    this.buf = new PcmResamplerRingBuffer(sampleRate || 48000, p.outputSampleRate || 16000, p.frameSamples || 320);
    this._emit = (frame) => { this.port.postMessage(frame, [frame.buffer]); };
  }
  process(inputs) {
    const ch = inputs[0];
    if (!ch || !ch.length || !ch[0].length) return true;
    this.buf.pushEach(ch, this._emit);
    return true;
  }
}
registerProcessor("${VOCAL_CUES_WORKLET_NAME}", VocalCuesPcmProcessor);
`;

const _registeredContexts = new WeakSet<BaseAudioContext>();

export interface VocalCuesWorkletHandle {
  node: AudioWorkletNode;
  dispose: () => void;
}

/** Register the inline AudioWorkletProcessor and attach a zero-jank 20 ms 16 kHz frame callback. */
export async function createVocalCuesWorkletNode(
  audioContext: BaseAudioContext,
  onFrame: (pcm16kChunk: Float32Array) => void,
  options?: { outputSampleRate?: number; frameSamples?: number; connectSilentSink?: boolean }
): Promise<VocalCuesWorkletHandle> {
  if (!_registeredContexts.has(audioContext)) {
    const url = URL.createObjectURL(new Blob([VOCAL_CUES_WORKLET_SOURCE], { type: "application/javascript" }));
    try {
      await audioContext.audioWorklet.addModule(url);
      _registeredContexts.add(audioContext);
    } finally {
      URL.revokeObjectURL(url);
    }
  }
  const keepAlive = options?.connectSilentSink ?? true;
  const node = new AudioWorkletNode(audioContext, VOCAL_CUES_WORKLET_NAME, {
    numberOfInputs: 1,
    numberOfOutputs: keepAlive ? 1 : 0,
    ...(keepAlive ? { outputChannelCount: [1] } : {}),
    processorOptions: {
      outputSampleRate: options?.outputSampleRate ?? SAMPLE_RATE,
      frameSamples: options?.frameSamples ?? CHUNK_SAMPLES,
    },
  });
  let silentSink: GainNode | null = null;
  if (keepAlive) {
    // Keep Safari / iOS WebKit audio graph pulling process() with zero microphone feedback
    silentSink = audioContext.createGain();
    silentSink.gain.value = 0;
    node.connect(silentSink);
    silentSink.connect(audioContext.destination);
  }
  node.port.onmessage = (ev: MessageEvent<Float32Array>) => {
    if (ev.data instanceof Float32Array) onFrame(ev.data);
  };
  return {
    node,
    dispose: () => {
      node.port.onmessage = null;
      node.disconnect();
      if (silentSink) {
        silentSink.disconnect();
        silentSink = null;
      }
    },
  };
}
