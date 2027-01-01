export * from "./mel.js";
export * from "./decode.js";
export * from "./worklet.js";
export * from "./native_wasm.js";

import { N_MELS, StreamingMelExtractor } from "./mel.js";
import { BargeInGate, CLASSES, type BargeInGateOptions, type VocalCueClass } from "./decode.js";

export interface OnnxTensorLike {
  data: Float32Array;
  dims: readonly number[];
  dispose?: () => void;
}

export interface OnnxSessionLike {
  run(feeds: Record<string, OnnxTensorLike>): Promise<Record<string, OnnxTensorLike>>;
}

export type TensorConstructor = new (type: "float32", data: Float32Array, dims: number[]) => OnnxTensorLike;

export interface StreamingFrame {
  time_s: number;
  probs: Partial<Record<VocalCueClass, number>>;
  rawProbs: Float32Array;
  speechProb: number | null;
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
  private readonly gruLayers: number;
  private readonly lookaheadFrames: number;
  private readonly idleResetFrames: number;
  private melCarry = new Float32Array(0);
  private readonly melChunk2 = new Float32Array(2 * N_MELS);
  private readonly hState: Float32Array;
  private readonly ccState: Float32Array;
  private readonly hDims: number[];
  private readonly ccDims: number[];
  private emitted = 0;
  private cueSeen = false;
  private idleQuietRun = 0;

  constructor(
    session: OnnxSessionLike,
    TensorCtor: TensorConstructor,
    opts?: {
      channels?: number;
      convCacheFrames?: number;
      gruHidden?: number;
      gruLayers?: number;
      lookaheadFrames?: number;
      idleResetFrames?: number;
    }
  ) {
    this.session = session;
    this.TensorCtor = TensorCtor;
    this.channels = opts?.channels ?? 208;
    this.convCacheFrames = opts?.convCacheFrames ?? 124;
    this.gruHidden = opts?.gruHidden ?? 224;
    this.gruLayers = opts?.gruLayers ?? 2;
    this.lookaheadFrames = opts?.lookaheadFrames ?? 2;
    this.idleResetFrames = Math.max(0, opts?.idleResetFrames ?? 25);
    this.hState = new Float32Array(this.gruLayers * this.gruHidden);
    this.ccState = new Float32Array(this.channels * this.convCacheFrames);
    this.hDims = [this.gruLayers, 1, this.gruHidden];
    this.ccDims = [1, this.channels, this.convCacheFrames];
  }

  reset(): void {
    this.mel.reset();
    this.melCarry = new Float32Array(0);
    this.hState.fill(0);
    this.ccState.fill(0);
    this.emitted = 0;
    this.cueSeen = false;
    this.idleQuietRun = 0;
  }

  private packOutputs(outputs: Record<string, OnnxTensorLike>, nSteps: number): StreamingFrame[] {
    const logits = outputs.cue_logits.data;
    const auxLogits = outputs.aux_logits?.data;
    const nCueOut = outputs.cue_logits.dims[outputs.cue_logits.dims.length - 1] ?? CLASSES.length;
    const nAuxOut = outputs.aux_logits?.dims[outputs.aux_logits.dims.length - 1] ?? 0;
    const hasSpeechPresent = nCueOut >= 10 && auxLogits !== undefined && nAuxOut >= 2;
    const nCls = Math.min(nCueOut, CLASSES.length);

    // Copy in-place into pre-allocated state buffers (eliminates ~105 KiB/frame GC churn)
    this.hState.set(outputs.h_out.data);
    this.ccState.set(outputs.conv_cache_out.data);

    const out: StreamingFrame[] = new Array(nSteps);
    for (let i = 0; i < nSteps; i++) {
      const raw = new Float32Array(nCls);
      const probs: Partial<Record<VocalCueClass, number>> = {};
      const base = i * nCueOut;
      let mx = 0;
      for (let c = 0; c < nCls; c++) {
        const lg = Math.max(-30, Math.min(30, logits[base + c]));
        const p = 1.0 / (1.0 + Math.exp(-lg));
        raw[c] = p;
        probs[CLASSES[c]] = p;
        if (p > mx) mx = p;
      }
      let speechProb: number | null = null;
      if (hasSpeechPresent && auxLogits) {
        const slg = Math.max(-30, Math.min(30, auxLogits[i * nAuxOut + 1]));
        speechProb = 1.0 / (1.0 + Math.exp(-slg));
      }
      if (this.idleResetFrames > 0) {
        if (mx >= 0.25) {
          this.cueSeen = true;
          this.idleQuietRun = 0;
        } else if (this.cueSeen && mx < 0.05 && (speechProb === null || speechProb < 0.15)) {
          this.idleQuietRun += 1;
          if (this.idleQuietRun >= this.idleResetFrames) {
            this.hState.fill(0);
            this.ccState.fill(0);
            this.cueSeen = false;
            this.idleQuietRun = 0;
          }
        } else {
          this.idleQuietRun = 0;
        }
      }
      const frameIdx = this.emitted - this.lookaheadFrames;
      this.emitted += 1;
      out[i] = {
        time_s: Math.round(Math.max(0, frameIdx * 0.02) * 1000) / 1000,
        probs,
        rawProbs: raw,
        speechProb,
      };
    }

    outputs.cue_logits.dispose?.();
    outputs.aux_logits?.dispose?.();
    outputs.h_out.dispose?.();
    outputs.conv_cache_out.dispose?.();
    return out;
  }

  async pushPcm(pcm16k: Float32Array): Promise<StreamingFrame[]> {
    // Zero-alloc fast path for standard 320-sample (20 ms) streaming cadence
    if (this.melCarry.length === 0 && pcm16k.length === 320) {
      const { frames } = this.mel.pushInto(pcm16k, this.melChunk2);
      if (frames === 2) {
        const outputs = await this.session.run({
          mel_chunk: new this.TensorCtor("float32", this.melChunk2, [1, 2, N_MELS]),
          h_in: new this.TensorCtor("float32", this.hState, this.hDims),
          conv_cache_in: new this.TensorCtor("float32", this.ccState, this.ccDims),
        });
        return this.packOutputs(outputs, 1);
      }
      if (frames === 0) return [];
      this.melCarry = this.melChunk2.slice(0, frames * N_MELS);
      return [];
    }

    const { data, frames } = this.mel.pushInto(pcm16k);
    if (frames === 0) return [];
    const carryFrames = this.melCarry.length / N_MELS;
    const totalFrames = carryFrames + frames;
    let merged: Float32Array;
    if (carryFrames === 0) {
      merged = data;
    } else {
      merged = new Float32Array(totalFrames * N_MELS);
      merged.set(this.melCarry, 0);
      merged.set(data, carryFrames * N_MELS);
    }

    const nPairs = Math.floor(totalFrames / 2);
    if (nPairs === 0) {
      this.melCarry = merged.slice();
      return [];
    }
    const runFrames = nPairs * 2;
    const melRun = totalFrames === runFrames ? merged : merged.slice(0, runFrames * N_MELS);
    this.melCarry = totalFrames === runFrames ? new Float32Array(0) : merged.slice(runFrames * N_MELS);

    const outputs = await this.session.run({
      mel_chunk: new this.TensorCtor("float32", melRun, [1, runFrames, N_MELS]),
      h_in: new this.TensorCtor("float32", this.hState, this.hDims),
      conv_cache_in: new this.TensorCtor("float32", this.ccState, this.ccDims),
    });
    return this.packOutputs(outputs, nPairs);
  }

  async flush(): Promise<StreamingFrame[]> {
    if (this.lookaheadFrames <= 0) return [];
    const runFrames = this.lookaheadFrames * 2;
    const melPad = new Float32Array(runFrames * N_MELS);
    const outputs = await this.session.run({
      mel_chunk: new this.TensorCtor("float32", melPad, [1, runFrames, N_MELS]),
      h_in: new this.TensorCtor("float32", this.hState, this.hDims),
      conv_cache_in: new this.TensorCtor("float32", this.ccState, this.ccDims),
    });
    return this.packOutputs(outputs, this.lookaheadFrames);
  }
}

export interface CompanionStepResult {
  allowBargeIn: boolean;
  cueMax: Float32Array;
  dominantCue: VocalCueClass | "non_speech" | null;
  dominantCueProb: number;
  speechProb: number | null;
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
    let pcmRms: number | null = null;
    if (pcm16kChunk.length > 0) {
      let sumSq = 0;
      for (let i = 0; i < pcm16kChunk.length; i++) sumSq += pcm16kChunk[i] * pcm16kChunk[i];
      pcmRms = Math.sqrt(sumSq / pcm16kChunk.length);
    }
    const frames = await this.session.pushPcm(pcm16kChunk);
    for (const f of frames) this.gate.pushFrame(f.rawProbs, f.speechProb, pcmRms);
    return this.gate.effectiveProbs();
  }

  async step(pcm16kChunk: Float32Array, sileroVadProb: number): Promise<CompanionStepResult> {
    const cueMax = await this.pushAudio(pcm16kChunk);
    const speechProb = this.gate.effectiveSpeechProb();
    const allowBargeIn = this.gate.allowBargeIn(sileroVadProb, cueMax, speechProb);
    const sup = this.gate.suppressingCue(cueMax, speechProb);
    return {
      allowBargeIn,
      cueMax,
      dominantCue: sup.label,
      dominantCueProb: sup.prob,
      speechProb,
    };
  }
}
