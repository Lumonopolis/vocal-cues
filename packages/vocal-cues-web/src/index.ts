export * from "./mel.js";
export * from "./decode.js";
export * from "./worklet.js";

import { N_MELS, StreamingMelExtractor } from "./mel.js";
import { BargeInGate, CLASSES, type BargeInGateOptions, type VocalCueClass } from "./decode.js";

export interface OnnxTensorLike {
  data: Float32Array;
  dims: readonly number[];
}

export interface OnnxSessionLike {
  run(feeds: Record<string, OnnxTensorLike>): Promise<Record<string, OnnxTensorLike>>;
}

export type TensorConstructor = new (type: "float32", data: Float32Array, dims: number[]) => OnnxTensorLike;

export interface StreamingFrame {
  time_s: number;
  probs: Record<VocalCueClass, number>;
  rawProbs: Float32Array;
}

/**
 * Runtime-agnostic streaming vocal-cues session (works with onnxruntime-web WASM/WebGPU or onnxruntime-node).
 */
export class StreamingVocalCues {
  private readonly session: OnnxSessionLike;
  private readonly TensorCtor: TensorConstructor;
  private readonly mel = new StreamingMelExtractor("fixed");
  private readonly channels: number;
  private readonly convCacheFrames: number;
  private readonly gruHidden: number;
  private readonly lookaheadFrames: number;
  private melCarry = new Float32Array(0);
  private hState: Float32Array;
  private ccState: Float32Array;
  private emitted = 0;

  constructor(
    session: OnnxSessionLike,
    TensorCtor: TensorConstructor,
    opts?: { channels?: number; convCacheFrames?: number; gruHidden?: number; lookaheadFrames?: number }
  ) {
    this.session = session;
    this.TensorCtor = TensorCtor;
    this.channels = opts?.channels ?? 256;
    this.convCacheFrames = opts?.convCacheFrames ?? 248;
    this.gruHidden = opts?.gruHidden ?? 256;
    this.lookaheadFrames = opts?.lookaheadFrames ?? 2;
    this.hState = new Float32Array(this.gruHidden);
    this.ccState = new Float32Array(this.channels * this.convCacheFrames);
  }

  reset(): void {
    this.mel.reset();
    this.melCarry = new Float32Array(0);
    this.hState.fill(0);
    this.ccState.fill(0);
    this.emitted = 0;
  }

  async pushPcm(pcm16k: Float32Array): Promise<StreamingFrame[]> {
    const { data, frames } = this.mel.push(pcm16k);
    if (frames === 0) return [];
    const carryFrames = this.melCarry.length / N_MELS;
    const totalFrames = carryFrames + frames;
    const merged = new Float32Array(totalFrames * N_MELS);
    if (carryFrames > 0) merged.set(this.melCarry, 0);
    merged.set(data, carryFrames * N_MELS);

    const nPairs = Math.floor(totalFrames / 2);
    if (nPairs === 0) {
      this.melCarry = merged;
      return [];
    }
    const runFrames = nPairs * 2;
    const melRun = merged.subarray(0, runFrames * N_MELS);
    this.melCarry = merged.slice(runFrames * N_MELS);

    const outputs = await this.session.run({
      mel_chunk: new this.TensorCtor("float32", new Float32Array(melRun), [1, runFrames, N_MELS]),
      h_in: new this.TensorCtor("float32", this.hState, [1, 1, this.gruHidden]),
      conv_cache_in: new this.TensorCtor("float32", this.ccState, [1, this.channels, this.convCacheFrames]),
    });

    const logits = outputs.cue_logits.data;
    this.hState = new Float32Array(outputs.h_out.data);
    this.ccState = new Float32Array(outputs.conv_cache_out.data);

    const nCls = CLASSES.length;
    const out: StreamingFrame[] = [];
    for (let i = 0; i < nPairs; i++) {
      const raw = new Float32Array(nCls);
      const probs = {} as Record<VocalCueClass, number>;
      for (let c = 0; c < nCls; c++) {
        const lg = Math.max(-30, Math.min(30, logits[i * nCls + c]));
        const p = 1.0 / (1.0 + Math.exp(-lg));
        raw[c] = p;
        probs[CLASSES[c]] = p;
      }
      const frameIdx = this.emitted - this.lookaheadFrames;
      this.emitted += 1;
      out.push({
        time_s: Math.round(Math.max(0, frameIdx * 0.02) * 1000) / 1000,
        probs,
        rawProbs: raw,
      });
    }
    return out;
  }

  async flush(): Promise<StreamingFrame[]> {
    if (this.lookaheadFrames <= 0) return [];
    const runFrames = this.lookaheadFrames * 2;
    const melPad = new Float32Array(runFrames * N_MELS);
    const outputs = await this.session.run({
      mel_chunk: new this.TensorCtor("float32", melPad, [1, runFrames, N_MELS]),
      h_in: new this.TensorCtor("float32", this.hState, [1, 1, this.gruHidden]),
      conv_cache_in: new this.TensorCtor("float32", this.ccState, [1, this.channels, this.convCacheFrames]),
    });
    const logits = outputs.cue_logits.data;
    this.hState = new Float32Array(outputs.h_out.data);
    this.ccState = new Float32Array(outputs.conv_cache_out.data);
    const nCls = CLASSES.length;
    const out: StreamingFrame[] = [];
    for (let i = 0; i < this.lookaheadFrames; i++) {
      const raw = new Float32Array(nCls);
      const probs = {} as Record<VocalCueClass, number>;
      for (let c = 0; c < nCls; c++) {
        const lg = Math.max(-30, Math.min(30, logits[i * nCls + c]));
        const p = 1.0 / (1.0 + Math.exp(-lg));
        raw[c] = p;
        probs[CLASSES[c]] = p;
      }
      const frameIdx = this.emitted - this.lookaheadFrames;
      this.emitted += 1;
      out.push({
        time_s: Math.round(Math.max(0, frameIdx * 0.02) * 1000) / 1000,
        probs,
        rawProbs: raw,
      });
    }
    return out;
  }
}

export interface CompanionStepResult {
  allowBargeIn: boolean;
  cueMax: Float32Array;
  dominantCue: VocalCueClass | null;
  dominantCueProb: number;
}

/**
 * Stateful browser/Node Silero-VAD companion gate (exact parity with Python SileroCompanionGate).
 */
export class SileroCompanionGate {
  readonly session: StreamingVocalCues;
  readonly gate: BargeInGate;

  constructor(session: StreamingVocalCues, options?: BargeInGateOptions) {
    this.session = session;
    this.gate = new BargeInGate(options);
  }

  reset(): void {
    this.session.reset();
    this.gate.reset();
  }

  async pushAudio(pcm16kChunk: Float32Array): Promise<Float32Array> {
    const frames = await this.session.pushPcm(pcm16kChunk);
    for (const f of frames) this.gate.pushFrame(f.rawProbs);
    return this.gate.effectiveProbs();
  }

  async step(pcm16kChunk: Float32Array, sileroVadProb: number): Promise<CompanionStepResult> {
    const cueMax = await this.pushAudio(pcm16kChunk);
    const allowBargeIn = this.gate.allowBargeIn(sileroVadProb, cueMax);
    const sup = this.gate.suppressingCue(cueMax);
    return {
      allowBargeIn,
      cueMax,
      dominantCue: sup.label,
      dominantCueProb: sup.prob,
    };
  }
}
