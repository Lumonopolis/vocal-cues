/** Hysteresis event decoder and Silero-VAD companion barge-in gate (parity with decode.py). */

export const CLASSES = [
  "laughter",
  "sigh",
  "cough",
  "throat_clearing",
  "sneeze",
  "sniff",
  "breathing",
] as const;

export type VocalCueClass = (typeof CLASSES)[number];

export const DEFAULT_VAD_THRESHOLD = 0.5;
export const DEFAULT_GATE_THRESHOLD = 0.06; // Matches Python DEFAULT_GATE_THRESHOLD & demo_bundle/config.json
export const DEFAULT_GATE_SUPPRESS_CLASSES: readonly VocalCueClass[] = [
  "cough",
  "sigh",
  "throat_clearing",
  "sneeze",
  "sniff",
  "breathing",
];

export const DEFAULT_GATE_CLASS_THRESHOLDS: Record<VocalCueClass, number> = {
  laughter: 0.06,
  sigh: 0.06,
  cough: 0.03,
  throat_clearing: 0.06,
  sneeze: 0.06,
  sniff: 0.03,
  breathing: 0.03,
};

/** Class-aware barge-in hangover (frames @ 50 Hz / 20 ms): 120 ms on impulses, 40 ms on soft breaths/sighs. */
export const DEFAULT_CLASS_HANGOVER_FRAMES: Record<VocalCueClass, number> = {
  laughter: 6,
  sigh: 2,
  cough: 6,
  throat_clearing: 6,
  sneeze: 6,
  sniff: 6,
  breathing: 2,
};

export const DEFAULT_THRESHOLDS: Record<VocalCueClass, number> = {
  laughter: 0.4,
  sigh: 0.35,
  cough: 0.3,
  throat_clearing: 0.35,
  sneeze: 0.45,
  sniff: 0.58,
  breathing: 0.35,
};

export interface VocalCueEvent {
  label: VocalCueClass;
  start_s: number;
  end_s: number;
  confidence: number;
}

export function decodeEvents(
  probsFlat: Float32Array,
  nFrames: number,
  thresholds: Partial<Record<VocalCueClass, number>> = {},
  offRatio = 0.5,
  minDurS = 0.1,
  mergeGapS = 0.28,
  hopS = 0.02,
  exclusive = true
): VocalCueEvent[] {
  const nCls = CLASSES.length;
  let src = probsFlat;
  if (exclusive && nCls > 1) {
    const pw = new Float32Array(nFrames * nCls);
    for (let t = 0; t < nFrames; t++) {
      let bestC = 0;
      let bestV = probsFlat[t * nCls];
      for (let c = 1; c < nCls; c++) {
        const v = probsFlat[t * nCls + c];
        if (v > bestV) {
          bestV = v;
          bestC = c;
        }
      }
      pw[t * nCls + bestC] = bestV;
    }
    src = pw;
  }
  const minFrames = Math.max(1, Math.round(minDurS / hopS));
  const gapFrames = Math.max(0, Math.round(mergeGapS / hopS));
  const events: VocalCueEvent[] = [];

  for (let c = 0; c < nCls; c++) {
    const label = CLASSES[c];
    const onTh = thresholds[label] ?? DEFAULT_THRESHOLDS[label];
    const offTh = onTh * offRatio;

    let active = false;
    let start = 0;
    const runs: [number, number][] = [];
    for (let t = 0; t < nFrames; t++) {
      const val = src[t * nCls + c];
      if (!active && val >= onTh) {
        active = true;
        start = t;
      } else if (active && val < offTh) {
        active = false;
        runs.push([start, t]);
      }
    }
    if (active) runs.push([start, nFrames]);

    const merged: [number, number][] = [];
    for (const r of runs) {
      if (merged.length > 0 && r[0] - merged[merged.length - 1][1] <= gapFrames) {
        merged[merged.length - 1][1] = r[1];
      } else {
        merged.push([r[0], r[1]]);
      }
    }

    for (const [a, b] of merged) {
      if (b - a < minFrames) continue;
      let conf = 0;
      for (let t = a; t < b; t++) {
        const v = src[t * nCls + c];
        if (v > conf) conf = v;
      }
      events.push({
        label,
        start_s: Math.round(a * hopS * 1000) / 1000,
        end_s: Math.round(b * hopS * 1000) / 1000,
        confidence: Math.round(conf * 10000) / 10000,
      });
    }
  }
  events.sort((a, b) => a.start_s - b.start_s || b.confidence - a.confidence);
  return events;
}

export interface BargeInGateOptions {
  vadThreshold?: number;
  cueSuppressThreshold?: number;
  suppressClasses?: readonly VocalCueClass[];
  classThresholds?: Partial<Record<VocalCueClass, number>>;
  historyFrames?: number;
  classHangoverFrames?: Partial<Record<VocalCueClass, number>>;
}

export class BargeInGate {
  readonly vadThreshold: number;
  readonly cueSuppressThreshold: number;
  readonly suppressIndices: number[];
  readonly classThresholds: Map<number, number>;
  readonly classHangover: number[];
  readonly historyFrames: number;
  private recent: Float32Array[] = [];

  constructor(options?: BargeInGateOptions) {
    this.vadThreshold = options?.vadThreshold ?? DEFAULT_VAD_THRESHOLD;
    const customScalar = options?.cueSuppressThreshold !== undefined;
    this.cueSuppressThreshold = options?.cueSuppressThreshold ?? DEFAULT_GATE_THRESHOLD;
    const clsList = options?.suppressClasses ?? DEFAULT_GATE_SUPPRESS_CLASSES;
    this.suppressIndices = clsList.map((c) => CLASSES.indexOf(c)).filter((i) => i >= 0);
    const useDefaultPc = options?.classThresholds === undefined && !customScalar;
    const thSrc = useDefaultPc ? DEFAULT_GATE_CLASS_THRESHOLDS : (options?.classThresholds ?? {});
    this.classThresholds = new Map();
    for (const idx of this.suppressIndices) {
      const cls = CLASSES[idx];
      this.classThresholds.set(idx, thSrc[cls] ?? this.cueSuppressThreshold);
    }
    const baseHist = Math.max(1, Math.trunc(options?.historyFrames ?? 6));
    const hangSrc =
      options?.classHangoverFrames === undefined && !customScalar
        ? DEFAULT_CLASS_HANGOVER_FRAMES
        : (options?.classHangoverFrames ?? {});
    this.classHangover = CLASSES.map((c) =>
      Math.max(1, Math.trunc(hangSrc[c] ?? baseHist))
    );
    this.historyFrames = Math.max(baseHist, ...this.classHangover);
  }

  reset(): void {
    this.recent = [];
  }

  pushFrame(cueProbs: Float32Array): Float32Array {
    if (cueProbs.length > 0) {
      const copy = new Float32Array(Math.min(CLASSES.length, cueProbs.length));
      copy.set(cueProbs.subarray(0, copy.length));
      this.recent.push(copy);
      if (this.recent.length > this.historyFrames) {
        this.recent = this.recent.slice(this.recent.length - this.historyFrames);
      }
    }
    return this.effectiveProbs();
  }

  effectiveProbs(): Float32Array {
    const out = new Float32Array(CLASSES.length);
    const n = this.recent.length;
    if (n === 0) return out;
    for (let c = 0; c < CLASSES.length; c++) {
      const start = Math.max(0, n - this.classHangover[c]);
      let maxVal = 0;
      for (let i = start; i < n; i++) {
        const v = this.recent[i][c] ?? 0;
        if (v > maxVal) maxVal = v;
      }
      out[c] = maxVal;
    }
    return out;
  }

  suppressingCue(cueProbs: Float32Array): { label: VocalCueClass | null; prob: number } {
    let bestCls: VocalCueClass | null = null;
    let bestProb = 0;
    let bestMargin = -1;
    for (const idx of this.suppressIndices) {
      if (idx < cueProbs.length) {
        const val = cueProbs[idx];
        const th = this.classThresholds.get(idx) ?? this.cueSuppressThreshold;
        if (val >= th && val - th > bestMargin) {
          bestMargin = val - th;
          bestCls = CLASSES[idx];
          bestProb = val;
        }
      }
    }
    return { label: bestCls, prob: bestProb };
  }

  allowBargeIn(vadProb: number, cueProbs: Float32Array): boolean {
    if (vadProb < this.vadThreshold) return false;
    if (cueProbs.length === 0 || this.suppressIndices.length === 0) return true;
    return this.suppressingCue(cueProbs).label === null;
  }

  allowBargeInStep(
    vadProb: number,
    cueProbs: Float32Array
  ): { allowBargeIn: boolean; effectiveProbs: Float32Array } {
    const effectiveProbs = this.pushFrame(cueProbs);
    return { allowBargeIn: this.allowBargeIn(vadProb, effectiveProbs), effectiveProbs };
  }
}
