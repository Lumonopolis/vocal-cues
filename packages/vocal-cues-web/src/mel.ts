/**
 * Bit-matched causal 16 kHz -> 80-bin Slaney Log-Mel frontend (exact parity with vocal_cues/features.py).
 */

export const SAMPLE_RATE = 16000;
export const N_FFT = 512;
export const WIN_LENGTH = 400;
export const HOP_LENGTH = 160;
export const CHUNK_SAMPLES = 320;
export const N_MELS = 80;
export const F_MIN = 64.0;
export const F_MAX = 7800.0;
export const LOG_EPS = 1e-6;
export const CAUSAL_LEFT_PAD = WIN_LENGTH - HOP_LENGTH; // 240
export const DEFAULT_MEL_MEAN = -6.0;
export const DEFAULT_MEL_STD = 4.0;

function hzToMelSlaney(hz: number): number {
  const fSp = 200.0 / 3.0;
  const minLogHz = 1000.0;
  const minLogMel = minLogHz / fSp;
  const logstep = Math.log(6.4) / 27.0;
  return hz >= minLogHz ? minLogMel + Math.log(hz / minLogHz) / logstep : hz / fSp;
}

function melToHzSlaney(mel: number): number {
  const fSp = 200.0 / 3.0;
  const minLogHz = 1000.0;
  const minLogMel = minLogHz / fSp;
  const logstep = Math.log(6.4) / 27.0;
  return mel >= minLogMel ? minLogHz * Math.exp(logstep * (mel - minLogMel)) : mel * fSp;
}

export function buildHannWindow(): Float32Array {
  const w = new Float32Array(WIN_LENGTH);
  for (let n = 0; n < WIN_LENGTH; n++) {
    w[n] = 0.5 - 0.5 * Math.cos((2.0 * Math.PI * n) / WIN_LENGTH);
  }
  return w;
}

export function buildMelFilterbank(): Float32Array {
  const nFreqs = N_FFT / 2 + 1;
  const fftFreqs = new Float64Array(nFreqs);
  for (let k = 0; k < nFreqs; k++) {
    fftFreqs[k] = (k * (SAMPLE_RATE / 2.0)) / (nFreqs - 1);
  }
  const melMin = hzToMelSlaney(F_MIN);
  const melMax = hzToMelSlaney(F_MAX);
  const hzPoints = new Float64Array(N_MELS + 2);
  for (let i = 0; i < N_MELS + 2; i++) {
    const m = melMin + ((melMax - melMin) * i) / (N_MELS + 1);
    hzPoints[i] = melToHzSlaney(m);
  }
  const fb = new Float32Array(N_MELS * nFreqs);
  for (let i = 0; i < N_MELS; i++) {
    const fDiff0 = hzPoints[i + 1] - hzPoints[i];
    const fDiff1 = hzPoints[i + 2] - hzPoints[i + 1];
    const enorm = 2.0 / (hzPoints[i + 2] - hzPoints[i]);
    const rowOff = i * nFreqs;
    for (let k = 0; k < nFreqs; k++) {
      const lower = (fftFreqs[k] - hzPoints[i]) / fDiff0;
      const upper = (hzPoints[i + 2] - fftFreqs[k]) / fDiff1;
      const v = Math.max(0.0, Math.min(lower, upper)) * enorm;
      fb[rowOff + k] = Math.fround(v);
    }
  }
  return fb;
}

// Precomputed radix-2 512-point FFT tables (Float64 internal for <1e-6 match vs numpy.fft.rfft)
const FFT_BITREV = new Uint16Array(N_FFT);
const FFT_COS = new Float64Array(N_FFT / 2);
const FFT_SIN = new Float64Array(N_FFT / 2);
{
  const bits = 9; // log2(512)
  for (let i = 0; i < N_FFT; i++) {
    let x = i;
    let r = 0;
    for (let b = 0; b < bits; b++) {
      r = (r << 1) | (x & 1);
      x >>= 1;
    }
    FFT_BITREV[i] = r;
  }
  for (let k = 0; k < N_FFT / 2; k++) {
    const ang = (-2.0 * Math.PI * k) / N_FFT;
    FFT_COS[k] = Math.cos(ang);
    FFT_SIN[k] = Math.sin(ang);
  }
}

function rfftPower512(frame400: Float32Array, win: Float32Array, re: Float64Array, im: Float64Array, powerOut: Float32Array): void {
  re.fill(0);
  im.fill(0);
  for (let i = 0; i < WIN_LENGTH; i++) {
    re[FFT_BITREV[i]] = frame400[i] * win[i];
  }
  for (let len = 2; len <= N_FFT; len <<= 1) {
    const half = len >> 1;
    const step = N_FFT / len;
    for (let i = 0; i < N_FFT; i += len) {
      for (let j = 0; j < half; j++) {
        const tw = j * step;
        const wr = FFT_COS[tw];
        const wi = FFT_SIN[tw];
        const uRe = re[i + j];
        const uIm = im[i + j];
        const vRe = re[i + j + half] * wr - im[i + j + half] * wi;
        const vIm = re[i + j + half] * wi + im[i + j + half] * wr;
        re[i + j] = uRe + vRe;
        im[i + j] = uIm + vIm;
        re[i + j + half] = uRe - vRe;
        im[i + j + half] = uIm - vIm;
      }
    }
  }
  const nFreqs = N_FFT / 2 + 1;
  for (let k = 0; k < nFreqs; k++) {
    powerOut[k] = Math.fround(re[k] * re[k] + im[k] * im[k]);
  }
}

export class StreamingMelExtractor {
  private readonly win = buildHannWindow();
  private readonly fb = buildMelFilterbank();
  private readonly re = new Float64Array(N_FFT);
  private readonly im = new Float64Array(N_FFT);
  private readonly power = new Float32Array(N_FFT / 2 + 1);
  private readonly frame = new Float32Array(WIN_LENGTH);
  private buf = new Float32Array(CAUSAL_LEFT_PAD);
  private readonly norm: "fixed" | "none";

  constructor(norm: "fixed" | "none" = "fixed") {
    this.norm = norm;
  }

  reset(): void {
    this.buf = new Float32Array(CAUSAL_LEFT_PAD);
  }

  /** Push 16 kHz mono PCM -> flat Float32Array [nFrames * 80] and frame count. */
  push(pcmChunk: Float32Array): { data: Float32Array; frames: number } {
    if (pcmChunk.length === 0) return { data: new Float32Array(0), frames: 0 };
    const combined = new Float32Array(this.buf.length + pcmChunk.length);
    combined.set(this.buf, 0);
    for (let i = 0; i < pcmChunk.length; i++) {
      const v = pcmChunk[i];
      combined[this.buf.length + i] = Number.isFinite(v) ? v : 0;
    }
    if (combined.length < WIN_LENGTH) {
      this.buf = combined;
      return { data: new Float32Array(0), frames: 0 };
    }
    const nFrames = 1 + Math.floor((combined.length - WIN_LENGTH) / HOP_LENGTH);
    this.buf = combined.slice(nFrames * HOP_LENGTH);

    const out = new Float32Array(nFrames * N_MELS);
    const nFreqs = N_FFT / 2 + 1;
    for (let t = 0; t < nFrames; t++) {
      const base = t * HOP_LENGTH;
      this.frame.set(combined.subarray(base, base + WIN_LENGTH));
      rfftPower512(this.frame, this.win, this.re, this.im, this.power);
      const outOff = t * N_MELS;
      for (let m = 0; m < N_MELS; m++) {
        let acc = 0.0;
        const fbOff = m * nFreqs;
        for (let k = 0; k < nFreqs; k++) {
          acc += this.power[k] * this.fb[fbOff + k];
        }
        const lm = Math.log(Math.max(0.0, acc) + LOG_EPS);
        out[outOff + m] = this.norm === "fixed" ? (lm - DEFAULT_MEL_MEAN) / DEFAULT_MEL_STD : lm;
      }
    }
    return { data: out, frames: nFrames };
  }
}

export function extractLogMel(audio: Float32Array, norm: "fixed" | "none" = "fixed"): { data: Float32Array; frames: number } {
  const ex = new StreamingMelExtractor(norm);
  return ex.push(audio);
}
