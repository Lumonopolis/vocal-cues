/** Zero-dependency WebRTC / AudioWorklet 16 kHz resampler and 20 ms (320-sample) ring buffer. */

import { CHUNK_SAMPLES, SAMPLE_RATE } from "./mel.js";

/**
 * Streaming mono resampler + fixed-size ring buffer turning WebAudio render quanta
 * (e.g. 128 samples @ 48 kHz or 44.1 kHz) into exact 320-sample (20 ms @ 16 kHz) Float32Array frames.
 */
export class PcmResamplerRingBuffer {
  private readonly intFactor: number;
  private readonly ratio: number;
  private readonly frameSamples: number;
  private readonly ring: Float32Array;
  private ringPos = 0;
  private decAccum = 0;
  private decCount = 0;
  private phase = 0;
  private prev = 0;
  private hasPrev = false;

  constructor(inputSampleRate: number, outputSampleRate = SAMPLE_RATE, frameSamples = CHUNK_SAMPLES) {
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

  push(input: Float32Array | readonly Float32Array[]): Float32Array[] {
    let mono: Float32Array;
    if (input instanceof Float32Array) {
      mono = input;
    } else if (input.length === 0) {
      return [];
    } else if (input.length === 1) {
      mono = input[0];
    } else {
      const n = input[0].length;
      mono = new Float32Array(n);
      const s = 1 / input.length;
      for (let i = 0; i < n; i++) {
        let sum = 0;
        for (let c = 0; c < input.length; c++) sum += input[c][i];
        mono[i] = sum * s;
      }
    }

    const out: Float32Array[] = [];
    const emit = (v: number): void => {
      this.ring[this.ringPos++] = v;
      if (this.ringPos === this.frameSamples) {
        out.push(this.ring.slice());
        this.ringPos = 0;
      }
    };

    if (this.intFactor === 1) {
      for (let i = 0; i < mono.length; i++) emit(mono[i]);
    } else if (this.intFactor > 1) {
      const inv = 1 / this.intFactor;
      for (let i = 0; i < mono.length; i++) {
        this.decAccum += mono[i];
        if (++this.decCount === this.intFactor) {
          emit(this.decAccum * inv);
          this.decAccum = this.decCount = 0;
        }
      }
    } else if (mono.length > 0) {
      let pos = this.phase;
      while (pos < mono.length) {
        const i0 = Math.floor(pos);
        const i1 = i0 + 1;
        if (i1 >= mono.length) break;
        const s0 = i0 < 0 ? (this.hasPrev ? this.prev : mono[0]) : mono[i0];
        emit(s0 + (mono[i1] - s0) * (pos - i0));
        pos += this.ratio;
      }
      this.prev = mono[mono.length - 1];
      this.hasPrev = true;
      this.phase = pos - mono.length;
    }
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
  }
  process(inputs) {
    const ch = inputs[0];
    if (!ch || !ch.length || !ch[0].length) return true;
    const frames = this.buf.push(ch);
    for (let i = 0; i < frames.length; i++) this.port.postMessage(frames[i], [frames[i].buffer]);
    return true;
  }
}
registerProcessor("${VOCAL_CUES_WORKLET_NAME}", VocalCuesPcmProcessor);
`;

export interface VocalCuesWorkletHandle {
  node: AudioWorkletNode;
  dispose: () => void;
}

/** Register the inline AudioWorkletProcessor and attach a zero-jank 20 ms 16 kHz frame callback. */
export async function createVocalCuesWorkletNode(
  audioContext: AudioContext,
  onFrame: (pcm16kChunk: Float32Array) => void,
  options?: { outputSampleRate?: number; frameSamples?: number }
): Promise<VocalCuesWorkletHandle> {
  const url = URL.createObjectURL(new Blob([VOCAL_CUES_WORKLET_SOURCE], { type: "application/javascript" }));
  try {
    await audioContext.audioWorklet.addModule(url);
  } finally {
    URL.revokeObjectURL(url);
  }
  const node = new AudioWorkletNode(audioContext, VOCAL_CUES_WORKLET_NAME, {
    numberOfInputs: 1,
    numberOfOutputs: 0,
    processorOptions: {
      outputSampleRate: options?.outputSampleRate ?? SAMPLE_RATE,
      frameSamples: options?.frameSamples ?? CHUNK_SAMPLES,
    },
  });
  node.port.onmessage = (ev: MessageEvent<Float32Array>) => {
    if (ev.data instanceof Float32Array) onFrame(ev.data);
  };
  return {
    node,
    dispose: () => {
      node.port.onmessage = null;
      node.disconnect();
    },
  };
}
