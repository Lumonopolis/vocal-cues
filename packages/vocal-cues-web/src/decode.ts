/** Hysteresis event decoder and Silero/TEN-VAD companion barge-in gate (parity with decode.py). */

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

export const DEFAULT_VAD_THRESHOLD = 0.5;
export const DEFAULT_GATE_THRESHOLD = 0.08;
export const DEFAULT_GATE_SUPPRESS_CLASSES: readonly VocalCueClass[] = [
  "cough",
  "sigh",
  "throat_clearing",
  "sneeze",
  "sniff",
  "breathing",
  "music_singing",
  "crying_sobbing",
  "non_speech_alert",
];

export const DEFAULT_SPEECH_CONFIRM_THRESHOLD = 0.63;
export const DEFAULT_SPEECH_OVERRIDE_CLASSES: readonly VocalCueClass[] = ["music_singing", "non_speech_alert"];
export const DEFAULT_SPEECH_OVERRIDE_THRESHOLD = 0.86;

export const DEFAULT_HANGOVER_RELEASE_SPEECH_THRESHOLD = 0.75;
export const DEFAULT_HANGOVER_RELEASE_OFF_RATIO = 0.5;
export const DEFAULT_HANGOVER_RELEASE_HIGH_SPEECH_THRESHOLD = 0.84;
export const DEFAULT_ONSET_QUIET_FRAMES = 4;
export const DEFAULT_ONSET_QUIET_RMS = 0.012;
export const DEFAULT_ONSET_DISARM_RMS = 0.025;
export const DEFAULT_ONSET_C1_SPEECH_THRESHOLD = 0.5;
export const DEFAULT_ONSET_C2_SPEECH_THRESHOLD = 0.68;
export const DEFAULT_ONSET_C2_SPEECH_RISE = 0.03;
export const DEFAULT_ONSET_C1_STRONG_IMPULSIVE = 0.18;
export const DEFAULT_ONSET_STRONG_MUSIC = 0.35;

export const DEFAULT_GATE_CLASS_THRESHOLDS: Record<VocalCueClass, number> = {
  laughter: 0.08,
  sigh: 0.14,
  cough: 0.06,
  throat_clearing: 0.06,
  sneeze: 0.06,
  sniff: 0.08,
  breathing: 0.16,
  music_singing: 0.16,
  crying_sobbing: 0.08,
  non_speech_alert: 0.18,
};

export const DEFAULT_CLASS_HANGOVER_FRAMES: Record<VocalCueClass, number> = {
  laughter: 6,
  sigh: 2,
  cough: 4,
  throat_clearing: 4,
  sneeze: 4,
  sniff: 4,
  breathing: 2,
  music_singing: 2,
  crying_sobbing: 4,
  non_speech_alert: 4,
};

export const DEFAULT_THRESHOLDS: Record<VocalCueClass, number> = {
  laughter: 0.4,
  sigh: 0.35,
  cough: 0.3,
  throat_clearing: 0.35,
  sneeze: 0.45,
  sniff: 0.58,
  breathing: 0.35,
  music_singing: 0.45,
  crying_sobbing: 0.4,
  non_speech_alert: 0.4,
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
  exclusive = true,
  nCols?: number
): VocalCueEvent[] {
  const nCls = nCols ?? (nFrames > 0 ? Math.min(CLASSES.length, Math.floor(probsFlat.length / nFrames)) : CLASSES.length);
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
  speechConfirmThreshold?: number | null;
  speechOverrideThreshold?: number | null;
  speechOverrideClasses?: readonly VocalCueClass[];
  speechHistoryFrames?: number;
  hangoverReleaseSpeechThreshold?: number | null;
  hangoverReleaseOffRatio?: number;
  hangoverReleaseHighSpeechThreshold?: number | null;
  onsetHysteresis?: boolean;
}

export class BargeInGate {
  readonly vadThreshold: number;
  readonly cueSuppressThreshold: number;
  readonly suppressIndices: number[];
  readonly classThresholds: Map<number, number>;
  readonly classHangover: number[];
  readonly historyFrames: number;
  readonly speechConfirmThreshold: number | null;
  readonly speechOverrideThreshold: number | null;
  readonly speechOverrideIndices: Set<number>;
  readonly speechHistoryFrames: number;
  readonly hangoverReleaseSpeechThreshold: number | null;
  readonly hangoverReleaseOffRatio: number;
  readonly hangoverReleaseHighSpeechThreshold: number | null;
  readonly onsetHysteresis: boolean;
  private readonly musicIdx: number = CLASSES.indexOf("music_singing");
  private readonly recentBuf: Float32Array[];
  private readonly recentRawBuf: Float32Array[];
  private recentLen = 0;
  private recentHead = 0;
  private readonly recentSpeechBuf: Float64Array;
  private recentSpeechLen = 0;
  private recentSpeechHead = 0;
  private readonly effectiveBuf = new Float32Array(CLASSES.length);
  private onsetQuietRun = 0;
  private onsetLoudNsRun = 0;
  private onsetArmed = true;
  private onsetRem = 0;
  private prevSp = 0;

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
    this.speechConfirmThreshold =
      options?.speechConfirmThreshold === undefined
        ? DEFAULT_SPEECH_CONFIRM_THRESHOLD
        : options.speechConfirmThreshold;
    this.speechOverrideThreshold =
      options?.speechOverrideThreshold === undefined
        ? DEFAULT_SPEECH_OVERRIDE_THRESHOLD
        : options.speechOverrideThreshold;
    const ovList = options?.speechOverrideClasses ?? DEFAULT_SPEECH_OVERRIDE_CLASSES;
    this.speechOverrideIndices = new Set(ovList.map((c) => CLASSES.indexOf(c)).filter((i) => i >= 0));
    this.speechHistoryFrames = Math.max(1, Math.trunc(options?.speechHistoryFrames ?? 1));
    this.hangoverReleaseSpeechThreshold =
      options?.hangoverReleaseSpeechThreshold === undefined
        ? DEFAULT_HANGOVER_RELEASE_SPEECH_THRESHOLD
        : options.hangoverReleaseSpeechThreshold;
    this.hangoverReleaseOffRatio = options?.hangoverReleaseOffRatio ?? DEFAULT_HANGOVER_RELEASE_OFF_RATIO;
    this.hangoverReleaseHighSpeechThreshold =
      options?.hangoverReleaseHighSpeechThreshold === undefined
        ? DEFAULT_HANGOVER_RELEASE_HIGH_SPEECH_THRESHOLD
        : options.hangoverReleaseHighSpeechThreshold;
    this.onsetHysteresis = options?.onsetHysteresis ?? true;
    this.recentBuf = Array.from({ length: this.historyFrames }, () => new Float32Array(CLASSES.length));
    this.recentRawBuf = Array.from({ length: this.historyFrames }, () => new Float32Array(CLASSES.length));
    this.recentSpeechBuf = new Float64Array(this.speechHistoryFrames);
  }

  reset(): void {
    this.recentLen = 0;
    this.recentHead = 0;
    this.recentSpeechLen = 0;
    this.recentSpeechHead = 0;
    this.onsetQuietRun = 0;
    this.onsetLoudNsRun = 0;
    this.onsetArmed = true;
    this.onsetRem = 0;
    this.prevSp = 0;
  }

  pushFrame(cueProbs: Float32Array, speechProb?: number | null, pcmRms?: number | null): Float32Array {
    const spVal = speechProb !== undefined && speechProb !== null ? speechProb : null;
    if (spVal !== null) {
      this.recentSpeechBuf[this.recentSpeechHead] = spVal;
      this.recentSpeechHead = (this.recentSpeechHead + 1) % this.speechHistoryFrames;
      if (this.recentSpeechLen < this.speechHistoryFrames) this.recentSpeechLen += 1;
    }

    if (cueProbs.length > 0) {
      const rawSlot = this.recentRawBuf[this.recentHead];
      const slot = this.recentBuf[this.recentHead];
      const n = Math.min(CLASSES.length, cueProbs.length);
      rawSlot.fill(0);
      for (let c = 0; c < n; c++) rawSlot[c] = cueProbs[c];
      slot.set(rawSlot);

      if (this.onsetHysteresis && pcmRms !== undefined && pcmRms !== null && spVal !== null) {
        let anyStrong = false;
        for (const c of this.suppressIndices) {
          const strongTh = c === this.musicIdx ? DEFAULT_ONSET_STRONG_MUSIC : DEFAULT_ONSET_C1_STRONG_IMPULSIVE;
          if (rawSlot[c] >= strongTh) {
            anyStrong = true;
            break;
          }
        }
        if (pcmRms < DEFAULT_ONSET_QUIET_RMS) {
          this.onsetQuietRun += 1;
          this.onsetLoudNsRun = 0;
          this.onsetRem = 0;
          if (this.onsetQuietRun >= DEFAULT_ONSET_QUIET_FRAMES && !anyStrong) {
            this.onsetArmed = true;
          }
        } else {
          this.onsetQuietRun = 0;
          if (this.onsetArmed) {
            if (anyStrong) {
              this.onsetArmed = false;
              this.onsetRem = 0;
            } else if (spVal >= DEFAULT_ONSET_C1_SPEECH_THRESHOLD) {
              this.onsetRem = 2;
              this.onsetArmed = false;
              this.onsetLoudNsRun = 0;
            } else if (pcmRms >= DEFAULT_ONSET_DISARM_RMS) {
              this.onsetLoudNsRun += 1;
              if (this.onsetLoudNsRun >= 2) this.onsetArmed = false;
            }
          } else if (this.onsetRem > 0) {
            this.onsetRem -= 1;
          }
        }
      } else {
        this.onsetRem = 0;
      }

      const isC1 = this.onsetRem === 2;
      const isC2 = this.onsetRem === 1;
      const spRising = spVal !== null && spVal > this.prevSp + DEFAULT_ONSET_C2_SPEECH_RISE;
      const spRel =
        spVal !== null &&
        this.hangoverReleaseSpeechThreshold !== null &&
        spVal >= this.hangoverReleaseSpeechThreshold;
      const spHiRel =
        spVal !== null &&
        this.hangoverReleaseHighSpeechThreshold !== null &&
        spVal >= this.hangoverReleaseHighSpeechThreshold;

      for (const c of this.suppressIndices) {
        const v = rawSlot[c];
        const th = this.classThresholds.get(c) ?? this.cueSuppressThreshold;
        if (v >= th) {
          let defer = false;
          if (isC1 && spVal !== null) {
            const strong = c === this.musicIdx ? DEFAULT_ONSET_STRONG_MUSIC : DEFAULT_ONSET_C1_STRONG_IMPULSIVE;
            if (spVal >= DEFAULT_ONSET_C1_SPEECH_THRESHOLD && v < strong) defer = true;
          } else if (isC2 && spVal !== null && c === this.musicIdx) {
            if (spVal >= DEFAULT_ONSET_C2_SPEECH_THRESHOLD && spRising && v < DEFAULT_ONSET_STRONG_MUSIC) {
              defer = true;
            }
          }
          if (defer) slot[c] = 0;
        } else if (
          (spRel && v < th * this.hangoverReleaseOffRatio) ||
          (spHiRel && c !== this.musicIdx)
        ) {
          for (let k = 1; k <= this.recentLen; k++) {
            const prevIdx = (this.recentHead - k + this.historyFrames) % this.historyFrames;
            this.recentBuf[prevIdx][c] = 0;
          }
        }
      }

      this.recentHead = (this.recentHead + 1) % this.historyFrames;
      if (this.recentLen < this.historyFrames) this.recentLen += 1;
    }
    if (spVal !== null) this.prevSp = spVal;
    return this.effectiveProbs();
  }

  effectiveSpeechProb(): number | null {
    if (this.recentSpeechLen === 0) return null;
    let s = 0;
    for (let i = 0; i < this.recentSpeechLen; i++) s += this.recentSpeechBuf[i];
    return s / this.recentSpeechLen;
  }

  effectiveProbs(): Float32Array {
    const out = this.effectiveBuf;
    out.fill(0);
    const n = this.recentLen;
    if (n === 0) return out.slice();
    const cap = this.historyFrames;
    for (let c = 0; c < CLASSES.length; c++) {
      const win = Math.min(n, this.classHangover[c]);
      let maxVal = 0;
      for (let k = 1; k <= win; k++) {
        const idx = (this.recentHead - k + cap) % cap;
        const v = this.recentBuf[idx][c];
        if (v > maxVal) maxVal = v;
      }
      out[c] = maxVal;
    }
    return out.slice();
  }

  private isDominantAllowedLaughter(cueProbs: Float32Array): boolean {
    if (this.suppressIndices.includes(0) || cueProbs.length === 0) return false;
    const latestIdx = (this.recentHead - 1 + this.historyFrames) % this.historyFrames;
    const rawL = this.recentLen > 0 ? this.recentRawBuf[latestIdx][0] : cueProbs[0];
    if (rawL < 0.55) return false;
    let otherMax = 0;
    for (let c = 1; c < cueProbs.length; c++) {
      if (cueProbs[c] > otherMax) otherMax = cueProbs[c];
    }
    return rawL > otherMax * 2.5;
  }

  suppressingCue(
    cueProbs: Float32Array,
    speechProb?: number | null
  ): { label: VocalCueClass | "non_speech" | null; prob: number } {
    const sp = speechProb === undefined ? this.effectiveSpeechProb() : speechProb;
    const speechOverride =
      sp !== null &&
      this.speechOverrideThreshold !== null &&
      sp >= this.speechOverrideThreshold;
    let bestCls: VocalCueClass | null = null;
    let bestProb = 0;
    let bestMargin = -1;
    for (const idx of this.suppressIndices) {
      if (speechOverride && this.speechOverrideIndices.has(idx)) continue;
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
    if (bestCls !== null) return { label: bestCls, prob: bestProb };

    if (
      sp !== null &&
      this.speechConfirmThreshold !== null &&
      sp < this.speechConfirmThreshold &&
      !this.isDominantAllowedLaughter(cueProbs)
    ) {
      let topCls: VocalCueClass | "non_speech" = "non_speech";
      let topProb = Math.max(0, 1 - sp);
      let bestVal = 0.02;
      for (const idx of this.suppressIndices) {
        if (idx < cueProbs.length && cueProbs[idx] >= bestVal) {
          bestVal = cueProbs[idx];
          topCls = CLASSES[idx];
          topProb = bestVal;
        }
      }
      return { label: topCls, prob: topProb };
    }
    return { label: null, prob: 0 };
  }

  allowBargeIn(vadProb: number, cueProbs: Float32Array, speechProb?: number | null): boolean {
    if (vadProb < this.vadThreshold) return false;
    if (cueProbs.length === 0 || this.suppressIndices.length === 0) return true;
    return this.suppressingCue(cueProbs, speechProb).label === null;
  }

  allowBargeInStep(
    vadProb: number,
    cueProbs: Float32Array,
    speechProb?: number | null,
    pcmRms?: number | null
  ): { allowBargeIn: boolean; effectiveProbs: Float32Array } {
    const effectiveProbs = this.pushFrame(cueProbs, speechProb, pcmRms);
    return {
      allowBargeIn: this.allowBargeIn(vadProb, effectiveProbs, this.effectiveSpeechProb()),
      effectiveProbs,
    };
  }
}
