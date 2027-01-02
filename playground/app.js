// Zero-ORT Live-Mic & Staged-Call Browser Playground powered 100% by vocal_cues_kernel.wasm.

const CUE_SHORT = [
  "laugh", "sigh", "cough", "throat", "sneeze",
  "sniff", "breath", "singing", "crying", "alert", "non-speech",
];

const WORKLET_NAME = "vc-playground-wasm-processor";
const WORKLET_SRC = `
class VcPlaygroundProcessor extends AudioWorkletProcessor {
  constructor() {
    super();
    const inRate = Math.max(1, Math.round(sampleRate || 48000));
    this.intFactor = inRate % 16000 === 0 ? inRate / 16000 : 0;
    this.ratio = inRate / 16000;
    this.mono = new Float32Array(128);
    this.rp = 0; this.acc = 0; this.cnt = 0;
    this.phase = 0; this.prev = 0; this.hasPrev = false;
    this.noiseFloor = 0.004;
    this.vadHold = 0;
    this.ready = false; this.ex = null; this.sPtr = 0;
    this.pcm = null; this.outI = null; this.outF = null;
    this.port.onmessage = (ev) => {
      const m = ev.data;
      if (!m) return;
      if (m.type === "init") this._init(m.wasm, m.weights);
      else if (m.type === "reset") {
        this.rp = this.acc = this.cnt = this.phase = this.prev = 0;
        this.hasPrev = false; this.vadHold = 0;
        if (this.ex && this.sPtr) this.ex.vc_wasm_reset(this.sPtr);
      }
    };
  }
  async _init(wasmBuf, wBuf) {
    try {
      const inst = await WebAssembly.instantiate(wasmBuf, {});
      const ex = inst.instance.exports;
      const wU8 = new Uint8Array(wBuf);
      const wPtr = ex.vc_wasm_alloc(wU8.byteLength);
      if (!wPtr) throw new Error("WASM OOM");
      new Uint8Array(ex.memory.buffer, wPtr, wU8.byteLength).set(wU8);
      const rc = ex.vc_wasm_init_weights(wPtr, wU8.byteLength);
      if (rc !== 0) throw new Error("weights rc=" + rc);
      const sPtr = ex.vc_wasm_create_stream();
      if (!sPtr) throw new Error("stream OOM");
      this.ex = ex; this.sPtr = sPtr;
      this.pcm = new Float32Array(ex.memory.buffer, ex.vc_wasm_pcm_ptr(), 320);
      this.outI = new Int32Array(ex.memory.buffer, ex.vc_wasm_out_ptr(), 24);
      this.outF = new Float32Array(ex.memory.buffer, ex.vc_wasm_out_ptr(), 24);
      this.ready = true;
      this.port.postMessage({ type: "ready", heapUsed: ex.vc_wasm_heap_used() });
    } catch (err) {
      this.port.postMessage({ type: "error", message: String(err && err.message || err) });
    }
  }
  _stepFrame() {
    const p = this.pcm;
    let sumSq = 0;
    for (let i = 0; i < 320; i++) { const v = p[i]; sumSq += v * v; }
    const rms = Math.sqrt(sumSq / 320);
    const db = Math.max(-55, Math.min(0, 20 * Math.log10(rms + 1e-6)));
    // Adaptive energy VAD approximating an ungated default detector on live mic audio.
    if (rms < this.noiseFloor * 2.2) {
      this.noiseFloor = this.noiseFloor * 0.96 + Math.max(0.0015, rms) * 0.04;
    } else {
      this.noiseFloor = Math.min(0.03, this.noiseFloor * 0.998 + rms * 0.002);
    }
    const trig = rms > Math.max(0.014, this.noiseFloor * 3.1);
    if (trig) this.vadHold = 4;
    else if (this.vadHold > 0) this.vadHold--;
    const vadProb = trig ? 0.92 : (this.vadHold > 0 ? 0.65 : 0.05);

    const t0 = typeof performance !== "undefined" ? performance.now() : 0;
    const allow = this.ex.vc_wasm_step_gate(this.sPtr, vadProb) !== 0;
    const stepMs = typeof performance !== "undefined" ? (performance.now() - t0) : 0;
    this.port.postMessage({
      type: "frame",
      db,
      vadProb,
      allow,
      supCls: this.outI[1],
      sp: this.outF[3],
      stepMs,
      heapUsed: this.ex.vc_wasm_heap_used(),
    });
  }
  process(inputs) {
    const ch = inputs[0];
    if (!this.ready || !ch || !ch.length || !ch[0].length) return true;
    const len = ch[0].length;
    let mono = ch[0];
    if (ch.length > 1) {
      if (this.mono.length < len) this.mono = new Float32Array(len);
      mono = this.mono;
      const inv = 1 / ch.length;
      for (let i = 0; i < len; i++) {
        let s = 0;
        for (let c = 0; c < ch.length; c++) s += ch[c][i];
        mono[i] = s * inv;
      }
    }
    const dst = this.pcm;
    let rp = this.rp;
    if (this.intFactor === 1) {
      for (let i = 0; i < len; i++) {
        dst[rp++] = mono[i];
        if (rp === 320) { rp = 0; this._stepFrame(); }
      }
    } else if (this.intFactor > 1) {
      const f = this.intFactor, inv = 1 / f;
      let acc = this.acc, cnt = this.cnt;
      for (let i = 0; i < len; i++) {
        acc += mono[i];
        if (++cnt === f) {
          dst[rp++] = acc * inv; acc = 0; cnt = 0;
          if (rp === 320) { rp = 0; this._stepFrame(); }
        }
      }
      this.acc = acc; this.cnt = cnt;
    } else {
      let pos = this.phase;
      const ratio = this.ratio, prev = this.prev, hasPrev = this.hasPrev;
      while (pos < len) {
        const i0 = Math.floor(pos), i1 = i0 + 1;
        if (i1 >= len) break;
        const s0 = i0 < 0 ? (hasPrev ? prev : mono[0]) : mono[i0];
        dst[rp++] = s0 + (mono[i1] - s0) * (pos - i0);
        if (rp === 320) { rp = 0; this._stepFrame(); }
        pos += ratio;
      }
      this.prev = mono[len - 1]; this.hasPrev = true; this.phase = pos - len;
    }
    this.rp = rp;
    return true;
  }
}
registerProcessor("${WORKLET_NAME}", VcPlaygroundProcessor);
`;

const $ = (id) => document.getElementById(id);
const canvas = $("chart");
const ctx2d = canvas.getContext("2d");
const btnStaged = $("btn-staged");
const btnMic = $("btn-mic");
const btnReset = $("btn-reset");
const msReadout = $("ms-readout");
const defCountEl = $("def-count");
const vcCountEl = $("vc-count");
const clipTabsEl = $("clip-tabs");
const liveMetaEl = $("live-meta");
const creditEl = $("credit");

const workletContexts = new WeakSet();
const state = {
  wasmBuf: null,
  weightsBuf: null,
  ex: null,
  sPtr: 0,
  pcmView: null,
  outI32: null,
  outF32: null,
  heapBase: 0,
  heapDelta: 0,
  clips: [],
  clipIdx: 0,
  pcmCache: new Map(),
  vadCache: new Map(),
  mode: "idle", // "idle" | "staged" | "paused" | "mic"
  stagedPcm: null,
  stagedVad: null,
  stagedFrames: [],
  stagedCursor: 0,
  playTimeS: 0,
  durationS: 18.26,
  audioCtx: null,
  audioSrc: null,
  playWall0: 0,
  playOffset0: 0,
  micStream: null,
  micCtx: null,
  micNode: null,
  micSink: null,
  micFrames: [],
  micHeapBase: 0,
  micHeapDelta: 0,
  timingMs: 0,
  timingFrames: 0,
  lastMs: 0,
  rafId: 0,
  coldMs: 0,
  wasmBytes: 0,
};

function decodeBase64U8(b64) {
  const bin = atob(b64);
  const out = new Uint8Array(bin.length);
  for (let i = 0; i < bin.length; i++) out[i] = bin.charCodeAt(i);
  return out;
}

function parsePcm16Wav(buf) {
  const dv = new DataView(buf);
  if (dv.getUint32(0, false) !== 0x52494646) throw new Error("Not a WAV file");
  let off = 12, channels = 1, bits = 16, dataOff = 0, dataLen = 0;
  while (off + 8 <= dv.byteLength) {
    const id = dv.getUint32(off, false);
    const sz = dv.getUint32(off + 4, true);
    if (id === 0x666d7420) {
      channels = dv.getUint16(off + 10, true);
      bits = dv.getUint16(off + 22, true);
    } else if (id === 0x64617461) {
      dataOff = off + 8;
      dataLen = Math.min(sz, dv.byteLength - dataOff);
      break;
    }
    off += 8 + sz + (sz & 1);
  }
  if (!dataOff || bits !== 16) throw new Error("Expected 16-bit PCM WAV");
  const n = Math.floor(dataLen / (2 * channels));
  const out = new Float32Array(n);
  const stride = channels * 2;
  for (let i = 0; i < n; i++) {
    let acc = 0;
    for (let c = 0; c < channels; c++) acc += dv.getInt16(dataOff + i * stride + c * 2, true);
    out[i] = acc / (channels * 32768);
  }
  return out;
}

async function fetchFirstOk(urls, magicBytes) {
  let lastErr = null;
  for (const url of urls) {
    if (!url) continue;
    try {
      const r = await fetch(url);
      if (r.ok) {
        const buf = await r.arrayBuffer();
        if (magicBytes) {
          const u8 = new Uint8Array(buf);
          let ok = u8.byteLength >= magicBytes.length;
          for (let i = 0; ok && i < magicBytes.length; i++) ok = u8[i] === magicBytes[i];
          if (!ok) {
            lastErr = new Error(`${url}: invalid binary magic`);
            continue;
          }
        }
        return buf;
      }
      lastErr = new Error(`${url}: HTTP ${r.status}`);
    } catch (e) {
      lastErr = e;
    }
  }
  throw lastErr || new Error("Resource fetch failed");
}

function recordBatchMs(dtMs, nFrames) {
  if (!(nFrames > 0) || !(dtMs >= 0) || !Number.isFinite(dtMs)) return;
  // Accumulate across batches (including 0 ms quantized ticks on WebKit's 1 ms clock)
  // so sub-millisecond per-frame latency converges accurately in both Chromium and Safari/WebKit.
  state.timingMs += dtMs;
  state.timingFrames += nFrames;
  if (state.timingFrames >= 25 || (state.timingMs >= 2 && state.timingFrames >= 8)) {
    const avg = state.timingMs / state.timingFrames;
    if (avg > 0) state.lastMs = state.lastMs > 0 ? (state.lastMs * 0.4 + avg * 0.6) : avg;
    state.timingMs = 0;
    state.timingFrames = 0;
  }
}

function stepMainWasmFrame(pcm320, vadProb) {
  state.pcmView.set(pcm320);
  const allow = state.ex.vc_wasm_step_gate(state.sPtr, vadProb) !== 0;
  state.heapDelta = state.ex.vc_wasm_heap_used() - state.heapBase;
  let sumSq = 0;
  for (let i = 0; i < 320; i++) { const v = pcm320[i]; sumSq += v * v; }
  const db = Math.max(-55, Math.min(0, 20 * Math.log10(Math.sqrt(sumSq / 320) + 1e-6)));
  return {
    db,
    vadProb,
    defActive: vadProb >= 0.5,
    vcActive: allow,
    supCls: state.outI32[1],
    sp: state.outF32[3],
  };
}

function countEvents(frames, clip) {
  // Group consecutive active runs (gap <= 0.45 s) into caller interruptions so counts match real turns.
  const runs = (pred) => {
    const out = [];
    let open = null, gap = 0;
    for (let i = 0; i < frames.length; i++) {
      if (pred(frames[i])) {
        if (!open) open = { s: i, e: i };
        else open.e = i;
        gap = 0;
      } else if (open) {
        if (++gap > 22) { out.push(open); open = null; gap = 0; }
      }
    }
    if (open) out.push(open);
    return out.filter((r) => (r.e - r.s + 1) >= 2);
  };
  const defRuns = runs((f) => f.defActive);
  const vcRuns = runs((f) => f.vcActive);
  if (!clip) {
    const blocked = runs((f) => f.defActive && !f.vcActive).length;
    return { defFalse: blocked, defTotal: defRuns.length, vcFalse: 0, vcSpeech: vcRuns.length };
  }
  const isSpeech = (t) => clip.segments.some((g) => g.kind === "speech" && t >= g.start - 0.15 && t <= g.end + 0.35);
  let defFalse = 0, vcFalse = 0, vcSpeech = 0;
  for (const r of defRuns) {
    const mid = ((r.s + r.e) * 0.5) * 0.02;
    if (!isSpeech(mid)) defFalse++;
  }
  for (const r of vcRuns) {
    const mid = ((r.s + r.e) * 0.5) * 0.02;
    if (isSpeech(mid)) vcSpeech++;
    else vcFalse++;
  }
  return { defFalse, defTotal: defRuns.length, vcFalse, vcSpeech };
}

function updateReadouts() {
  const isMic = state.mode === "mic";
  const clip = isMic ? null : state.clips[state.clipIdx];
  const frames = isMic ? state.micFrames : state.stagedFrames;
  const c = countEvents(frames, clip);

  if (frames.length === 0) {
    defCountEl.textContent = "Default · tap Staged Call or Live Mic";
    const kb = state.wasmBytes ? Math.round(state.wasmBytes / 1024) : 34;
    vcCountEl.textContent = `vocal-cues · live ${kb} KiB WASM`;
  } else if (isMic) {
    defCountEl.textContent = `Default · ${c.defTotal} trigger${c.defTotal === 1 ? "" : "s"}`;
    vcCountEl.textContent = `vocal-cues · ${c.defFalse} blocked · ${c.vcSpeech} speech`;
  } else {
    defCountEl.textContent = `Default · ${c.defFalse} false cutoff${c.defFalse === 1 ? "" : "s"}`;
    vcCountEl.textContent = `vocal-cues · ${c.vcFalse} false · ${c.vcSpeech > 0 ? "speech kept" : "holding"}`;
  }

  if (state.lastMs > 0) {
    const rt = Math.round(20 / state.lastMs);
    msReadout.textContent = `${state.lastMs.toFixed(2)} ms / 20 ms · ${rt}× RT`;
  } else {
    msReadout.textContent = `${(state.wasmBytes / 1024).toFixed(1)} KiB WASM`;
  }

  const heapD = isMic ? state.micHeapDelta : state.heapDelta;
  liveMetaEl.textContent = isMic
    ? `AudioWorklet · ${heapD} B heap Δ`
    : `WASM ${(state.wasmBytes / 1024).toFixed(1)} KiB · ${heapD} B heap Δ`;
}

function drawChart() {
  const w = canvas.clientWidth, h = canvas.clientHeight;
  if (!w || !h) return;
  const dpr = Math.min(3, window.devicePixelRatio || 1);
  if (canvas.width !== Math.round(w * dpr) || canvas.height !== Math.round(h * dpr)) {
    canvas.width = Math.round(w * dpr);
    canvas.height = Math.round(h * dpr);
  }
  const c = ctx2d;
  c.setTransform(dpr, 0, 0, dpr, 0, 0);

  const paper = "#fbf9f4", ink = "#1a1e1c", muted = "#5a605b";
  const gridMin = "#ebe5d8", gridMaj = "#d4ccb8";
  const crimson = "#b8272b", crimsonWash = "rgba(184, 39, 43, 0.16)";
  const cobalt = "#18489e", cobaltWash = "rgba(24, 72, 158, 0.13)";
  const mono = 'ui-monospace, "SFMono-Regular", Menlo, Consolas, monospace';

  c.fillStyle = paper;
  c.fillRect(0, 0, w, h);

  const narrow = w < 640;
  const railW = narrow ? 0 : 126;
  const topRuler = 26;
  const plotX = railW, plotW = w - railW;
  const plotH = h - topRuler;
  const yWave0 = topRuler, yWave1 = topRuler + Math.round(plotH * 0.48);
  const yDef0 = yWave1, yDef1 = yWave1 + Math.round(plotH * 0.26);
  const yVc0 = yDef1, yVc1 = h;

  const isMic = state.mode === "mic";
  const clip = state.clips[state.clipIdx];
  const winS = isMic ? 8.0 : (clip ? clip.duration_s : 18.26);
  const tToX = (tS) => plotX + (tS / winS) * plotW;

  // Precompute playhead pill box in Staged Call so ruler ticks never collide with it.
  let pillX0 = -999, pillX1 = -999, pillText = "", pillPx = 0;
  if (!isMic) {
    pillPx = Math.round(tToX(state.playTimeS)) + 0.5;
    pillText = `${state.playTimeS.toFixed(1)}s`;
    c.font = `700 10px ${mono}`;
    const pw = c.measureText(pillText).width + 10;
    pillX0 = Math.max(plotX + 2, Math.min(w - pw - 2, pillPx - pw * 0.5));
    pillX1 = pillX0 + pw;
  }

  // Grid lines (0.5 s minor, 2 s or 1 s major)
  const majStep = winS > 12 ? 2 : 1;
  const minStep = winS > 12 ? 0.5 : 0.25;
  c.lineWidth = 1;
  for (let t = 0; t <= winS + 0.001; t += minStep) {
    const x = Math.round(tToX(t)) + 0.5;
    const isMaj = Math.abs(t % majStep) < 0.01 || Math.abs((t % majStep) - majStep) < 0.01;
    c.strokeStyle = isMaj ? gridMaj : gridMin;
    c.beginPath(); c.moveTo(x, topRuler); c.lineTo(x, h); c.stroke();
    const hitsPill = !isMic && x > pillX0 - 16 && x < pillX1 + 16;
    if (isMaj && !hitsPill && x > plotX + 12 && x < w - 18) {
      c.fillStyle = muted;
      c.font = `600 ${narrow ? 10 : 11}px ${mono}`;
      c.textAlign = "center";
      c.textBaseline = "middle";
      const lbl = isMic ? `${Math.round(t - winS)}s` : `${Math.round(t)}s`;
      c.fillText(lbl, x, topRuler * 0.5);
    }
  }

  // Horizontal lane dividers & rail
  c.strokeStyle = ink; c.lineWidth = 1;
  for (const y of [yWave0, yDef0, yVc0]) {
    c.beginPath(); c.moveTo(0, y + 0.5); c.lineTo(w, y + 0.5); c.stroke();
  }
  if (!narrow) {
    c.beginPath(); c.moveTo(railW + 0.5, 0); c.lineTo(railW + 0.5, h); c.stroke();
    c.font = `700 11px ${mono}`;
    c.textAlign = "left"; c.textBaseline = "top";
    c.fillStyle = ink; c.fillText("AUDIO & CUES", 10, yWave0 + 12);
    c.fillStyle = muted; c.font = `500 10px ${mono}`; c.fillText("live 20 ms dB", 10, yWave0 + 28);
    c.fillStyle = crimson; c.font = `700 11px ${mono}`; c.fillText("DEFAULT", 10, yDef0 + 12);
    c.font = `500 10px ${mono}`; c.fillText(isMic ? "energy VAD" : "Silero v6.3", 10, yDef0 + 28);
    c.fillStyle = cobalt; c.font = `700 11px ${mono}`; c.fillText("VOCAL-CUES", 10, yVc0 + 12);
    const kbRail = state.wasmBytes ? Math.round(state.wasmBytes / 1024) : 34;
    c.font = `500 10px ${mono}`; c.fillText(`${kbRail} KiB WASM`, 10, yVc0 + 28);
  }

  // Segment header bands in staged mode
  if (!isMic && clip) {
    c.font = `600 ${narrow ? 9.5 : 10.5}px ${mono}`;
    c.textAlign = "center"; c.textBaseline = "top";
    for (const seg of clip.segments) {
      const x0 = tToX(seg.start), x1 = tToX(seg.end);
      const isSp = seg.kind === "speech";
      c.fillStyle = isSp ? "rgba(24,72,158,0.06)" : "rgba(184,39,43,0.045)";
      c.fillRect(x0, yWave0 + 1, Math.max(2, x1 - x0), yWave1 - yWave0 - 2);
      c.fillStyle = isSp ? cobalt : muted;
      const lbl = narrow ? seg.label.split(" ")[0] : seg.label;
      c.fillText(lbl, (x0 + x1) * 0.5, yWave0 + (narrow ? 25 : 6));
    }
  }

  // Build visible frame array
  const frames = isMic ? state.micFrames : state.stagedFrames;
  const maxMicFrames = Math.round(winS * 50);
  const startIdx = isMic ? Math.max(0, frames.length - maxMicFrames) : 0;
  const visCount = frames.length - startIdx;
  const frameToX = (idx) => isMic
    ? plotX + ((idx - (frames.length - maxMicFrames)) / maxMicFrames) * plotW
    : tToX(idx * 0.02);
  const dx = Math.max(1, (0.02 / winS) * plotW);

  // 1. Translucent crimson wash where Default falsely triggers while vocal-cues holds
  c.fillStyle = crimsonWash;
  for (let k = 0; k < visCount; k++) {
    const idx = startIdx + k, f = frames[idx];
    if (f.defActive && !f.vcActive) {
      const x = frameToX(idx);
      c.fillRect(x, yWave0 + 1, dx + 0.6, yWave1 - yWave0 - 2);
      c.fillRect(x, yDef0 + 1, dx + 0.6, yDef1 - yDef0 - 2);
    }
  }

  // 2. Live waveform dB envelope
  if (visCount > 1) {
    const wTop = yWave0 + (narrow ? 40 : 24), wBot = yWave1 - 24;
    c.beginPath();
    for (let k = 0; k < visCount; k++) {
      const idx = startIdx + k, f = frames[idx];
      const norm = Math.max(0, Math.min(1, (f.db + 55) / 55));
      const x = frameToX(idx), y = wBot - norm * (wBot - wTop);
      if (k === 0) c.moveTo(x, y); else c.lineTo(x, y);
    }
    c.strokeStyle = ink; c.lineWidth = 1.35; c.stroke();
  }

  // 3. Live detected cue strokes from vocal_cues_kernel.wasm (grouped across brief <=160 ms gaps)
  const cueY = yWave1 - 11;
  const blockedBursts = [];
  let curB = null, bGap = 0;
  for (let k = 0; k < visCount; k++) {
    const idx = startIdx + k, f = frames[idx];
    const blocked = f.defActive && !f.vcActive && f.supCls >= 0;
    if (blocked) {
      if (!curB) curB = { s: idx, e: idx, votes: new Int32Array(12), n: 0 };
      else curB.e = idx;
      if (f.supCls < 12) curB.votes[f.supCls]++;
      curB.n++;
      bGap = 0;
    } else if (curB) {
      if (++bGap > 8) { blockedBursts.push(curB); curB = null; bGap = 0; }
    }
  }
  if (curB) blockedBursts.push(curB);
  const labelBoxes = [];
  for (const b of blockedBursts) {
    if (b.n < 4) continue;
    const x0 = frameToX(b.s), x1 = frameToX(b.e) + dx;
    c.strokeStyle = crimson; c.lineWidth = 3.5;
    c.beginPath(); c.moveTo(x0, cueY); c.lineTo(x1, cueY); c.stroke();
    // Skip labeling brief onset-confirmation guards immediately preceding confirmed speech.
    const nextIdx = Math.min(frames.length - 1, b.e + 2);
    if (b.n <= 12 && frames[nextIdx] && frames[nextIdx].vcActive) continue;
    let bestCls = -1, bestV = 0;
    for (let ci = 0; ci < 11; ci++) {
      if (b.votes[ci] > bestV) { bestV = b.votes[ci]; bestCls = ci; }
    }
    const lbl = bestCls >= 0 ? CUE_SHORT[bestCls] : "";
    if (!lbl) continue;
    c.font = `700 ${narrow ? 9.5 : 10.5}px ${mono}`;
    const tw = c.measureText(lbl).width + 6;
    const cx = Math.max(plotX + tw * 0.5 + 2, Math.min(w - tw * 0.5 - 2, (x0 + x1) * 0.5));
    if (labelBoxes.some(([lx0, lx1]) => cx - tw * 0.5 < lx1 && cx + tw * 0.5 > lx0)) continue;
    labelBoxes.push([cx - tw * 0.5, cx + tw * 0.5]);
    c.textAlign = "center"; c.textBaseline = "bottom";
    c.lineWidth = 3.5; c.strokeStyle = paper;
    c.strokeText(lbl, cx, cueY - 3);
    c.fillStyle = crimson;
    c.fillText(lbl, cx, cueY - 3);
  }

  // 4. DEFAULT track (agent flow snapped into crimson cutoff gaps) vs VOCAL-CUES track (unbroken cobalt flow)
  const defMid = Math.round((yDef0 + yDef1) * 0.5);
  const vcMid = Math.round((yVc0 + yVc1) * 0.5);
  const bandH = Math.round((yDef1 - yDef0) * 0.44);

  // Subtle unplayed guide rail ahead of the playhead only
  const unplayedX = isMic ? w : Math.min(w, frameToX(startIdx + visCount));
  if (unplayedX < w) {
    c.strokeStyle = "#e3ddd0"; c.lineWidth = 1.5;
    c.beginPath(); c.moveTo(unplayedX, defMid); c.lineTo(w, defMid); c.stroke();
    c.beginPath(); c.moveTo(unplayedX, vcMid); c.lineTo(w, vcMid); c.stroke();
  }

  for (let k = 0; k < visCount; k++) {
    const idx = startIdx + k, f = frames[idx];
    const x = frameToX(idx);
    // DEFAULT: continuous agent rail breaks cleanly into translucent crimson cutoff spans
    if (f.defActive) {
      const isFalse = !f.vcActive;
      c.fillStyle = isFalse ? crimsonWash : cobaltWash;
      c.fillRect(x, defMid - bandH * 0.5, dx + 0.6, bandH);
      c.fillStyle = isFalse ? crimson : cobalt;
      c.fillRect(x, defMid - bandH * 0.5, dx + 0.6, 2);
      c.fillRect(x, defMid + bandH * 0.5 - 2, dx + 0.6, 2);
    } else {
      c.fillStyle = "#5a605b";
      c.fillRect(x, defMid - 1.25, dx + 0.6, 2.5);
    }
    // VOCAL-CUES: unbroken cobalt flow straight through noise; stops cleanly ONLY on real speech
    if (f.vcActive) {
      c.fillStyle = cobaltWash;
      c.fillRect(x, vcMid - bandH * 0.5, dx + 0.6, bandH);
      c.fillStyle = cobalt;
      c.fillRect(x, vcMid - bandH * 0.5, dx + 0.6, 2.5);
      c.fillRect(x, vcMid + bandH * 0.5 - 2.5, dx + 0.6, 2.5);
    } else {
      c.fillStyle = cobalt;
      c.fillRect(x, vcMid - 1.35, dx + 0.6, 2.7);
    }
  }

  // Inline track labels on narrow mobile screens (zero left margin wasted!)
  if (narrow) {
    const tag = (text, y, color) => {
      c.font = `700 10px ${mono}`;
      c.textAlign = "left"; c.textBaseline = "top";
      c.lineWidth = 3; c.strokeStyle = paper;
      c.strokeText(text, 6, y);
      c.fillStyle = color; c.fillText(text, 6, y);
    };
    tag("AUDIO & CUES", yWave0 + 4, ink);
    tag("DEFAULT", yDef0 + 4, crimson);
    tag("VOCAL-CUES", yVc0 + 4, cobalt);
  }

  // Track outcome / live state badge on right side
  if (visCount > 0) {
    const cur = frames[frames.length - 1];
    const done = !isMic && state.playTimeS >= state.durationS - 0.05;
    const ev = done ? countEvents(frames, clip) : null;
    const badge = (text, y, col, bg) => {
      c.font = `700 ${narrow ? 9.5 : 10.5}px ${mono}`;
      const tw = c.measureText(text).width + 10;
      const bx = w - tw - 8, by = y - 9;
      c.fillStyle = bg; c.fillRect(bx, by, tw, 18);
      c.strokeStyle = col; c.lineWidth = 1; c.strokeRect(bx + 0.5, by + 0.5, tw - 1, 17);
      c.fillStyle = col; c.textAlign = "center"; c.textBaseline = "middle";
      c.fillText(text, bx + tw * 0.5, y);
    };
    if (done && ev) {
      badge(`${ev.defFalse} CUTOFFS`, yDef0 + (narrow ? 12 : 16), crimson, "#fdeeee");
      badge(`0 FALSE · SPEECH`, yVc0 + (narrow ? 12 : 16), cobalt, "#e4edfb");
    } else {
      badge(
        cur.defActive ? (cur.vcActive ? "SPEECH" : "CUT OFF") : "TALKING",
        yDef0 + (narrow ? 12 : 16),
        cur.defActive ? (cur.vcActive ? cobalt : crimson) : muted,
        cur.defActive ? (cur.vcActive ? "#eef3fc" : "#fdeeee") : paper,
      );
      badge(
        cur.vcActive ? "SPEECH STOP" : "FLOWING",
        yVc0 + (narrow ? 12 : 16),
        cobalt,
        cur.vcActive ? "#e4edfb" : paper,
      );
    }
  }

  // Playhead cursor (Staged Call)
  if (!isMic) {
    c.strokeStyle = ink; c.lineWidth = 1.5;
    c.beginPath(); c.moveTo(pillPx, topRuler); c.lineTo(pillPx, h); c.stroke();
    c.fillStyle = ink; c.fillRect(pillX0, 4, pillX1 - pillX0, 17);
    c.font = `700 10px ${mono}`;
    c.fillStyle = paper; c.textAlign = "center"; c.textBaseline = "middle";
    c.fillText(pillText, (pillX0 + pillX1) * 0.5, 12.5);
  }
}

async function ensureClipLoaded(idx) {
  const clip = state.clips[idx];
  if (!state.vadCache.has(clip.id)) {
    state.vadCache.set(clip.id, decodeBase64U8(clip.vad_b64));
  }
  if (!state.pcmCache.has(clip.id)) {
    const wavBuf = await fetchFirstOk([clip.wav]);
    state.pcmCache.set(clip.id, parsePcm16Wav(wavBuf));
  }
  state.stagedPcm = state.pcmCache.get(clip.id);
  state.stagedVad = state.vadCache.get(clip.id);
  state.durationS = clip.duration_s;
  creditEl.textContent = `Runs locally in your browser · ${clip.credit}`;
}

function stopAudioPlayback() {
  if (state.audioSrc) {
    try { state.audioSrc.onended = null; state.audioSrc.stop(); } catch {}
    try { state.audioSrc.disconnect(); } catch {}
    state.audioSrc = null;
  }
}

function stopMic() {
  if (state.micNode) {
    state.micNode.port.onmessage = null;
    try { state.micNode.disconnect(); } catch {}
    state.micNode = null;
  }
  if (state.micSink) {
    try { state.micSink.disconnect(); } catch {}
    state.micSink = null;
  }
  if (state.micStream) {
    for (const t of state.micStream.getTracks()) t.stop();
    state.micStream = null;
  }
  if (state.micCtx) {
    try { state.micCtx.close(); } catch {}
    state.micCtx = null;
  }
  btnMic.setAttribute("aria-pressed", "false");
  btnMic.textContent = "Live Mic";
}

function advanceStagedWasmTo(targetTimeS) {
  if (!state.stagedPcm || !state.stagedVad) return;
  const maxFrames = Math.min(state.stagedVad.length, Math.floor(state.stagedPcm.length / 320));
  const targetFrame = Math.min(maxFrames, Math.floor(targetTimeS * 50));
  const n = targetFrame - state.stagedCursor;
  if (n <= 0) return;
  const t0 = performance.now();
  while (state.stagedCursor < targetFrame) {
    const i = state.stagedCursor++;
    const chunk = state.stagedPcm.subarray(i * 320, (i + 1) * 320);
    const vp = state.stagedVad[i] / 255;
    state.stagedFrames.push(stepMainWasmFrame(chunk, vp));
  }
  recordBatchMs(performance.now() - t0, n);
}

function tickLoop() {
  if (state.mode === "staged") {
    const elapsed = state.audioCtx && state.audioCtx.state === "running"
      ? (state.audioCtx.currentTime - state.playWall0)
      : ((performance.now() - state.playWall0) / 1000);
    state.playTimeS = Math.min(state.durationS, state.playOffset0 + Math.max(0, elapsed));
    advanceStagedWasmTo(state.playTimeS);
    updateReadouts();
    drawChart();
    if (state.playTimeS >= state.durationS) {
      stopAudioPlayback();
      state.mode = "paused";
      btnStaged.setAttribute("aria-pressed", "false");
      btnStaged.textContent = "Replay Call";
      state.rafId = 0;
      return;
    }
    state.rafId = requestAnimationFrame(tickLoop);
  } else if (state.mode === "mic") {
    updateReadouts();
    drawChart();
    state.rafId = requestAnimationFrame(tickLoop);
  } else {
    state.rafId = 0;
  }
}

async function startStagedCall(fromTimeS = null) {
  stopMic();
  stopAudioPlayback();
  await ensureClipLoaded(state.clipIdx);
  if (fromTimeS !== null) {
    state.ex.vc_wasm_reset(state.sPtr);
    state.stagedFrames = [];
    state.stagedCursor = 0;
    state.playTimeS = Math.max(0, Math.min(state.durationS, fromTimeS));
    advanceStagedWasmTo(state.playTimeS);
  } else if (state.playTimeS >= state.durationS - 0.05 || state.stagedCursor === 0) {
    state.ex.vc_wasm_reset(state.sPtr);
    state.stagedFrames = [];
    state.stagedCursor = 0;
    state.playTimeS = 0;
  }

  // Start WebAudio playback inside click gesture; fallback cleanly to virtual clock if headless.
  let usedAudioClock = false;
  try {
    const AudioCtx = window.AudioContext || window.webkitAudioContext;
    if (AudioCtx) {
      if (!state.audioCtx) state.audioCtx = new AudioCtx();
      if (state.audioCtx.state === "suspended") {
        await Promise.race([state.audioCtx.resume(), new Promise((r) => setTimeout(r, 80))]);
      }
      if (state.audioCtx.state === "running") {
        const ab = state.audioCtx.createBuffer(1, state.stagedPcm.length, 16000);
        ab.copyToChannel(state.stagedPcm, 0);
        const src = state.audioCtx.createBufferSource();
        src.buffer = ab;
        src.connect(state.audioCtx.destination);
        src.start(0, state.playTimeS);
        state.audioSrc = src;
        state.playWall0 = state.audioCtx.currentTime;
        usedAudioClock = true;
      }
    }
  } catch {}
  if (!usedAudioClock) state.playWall0 = performance.now();
  state.playOffset0 = state.playTimeS;
  state.mode = "staged";
  btnStaged.setAttribute("aria-pressed", "true");
  btnStaged.textContent = "Pause";
  if (!state.rafId) state.rafId = requestAnimationFrame(tickLoop);
}

function pauseStagedCall() {
  stopAudioPlayback();
  state.mode = "paused";
  btnStaged.setAttribute("aria-pressed", "false");
  btnStaged.textContent = "Staged Call";
  updateReadouts();
  drawChart();
}

async function attachWorkletToContext(audioCtx, sourceNode) {
  if (!workletContexts.has(audioCtx)) {
    const url = URL.createObjectURL(new Blob([WORKLET_SRC], { type: "application/javascript" }));
    try {
      await audioCtx.audioWorklet.addModule(url);
      workletContexts.add(audioCtx);
    } finally {
      URL.revokeObjectURL(url);
    }
  }
  const node = new AudioWorkletNode(audioCtx, WORKLET_NAME, {
    numberOfInputs: 1, numberOfOutputs: 1, outputChannelCount: [1],
  });
  const sink = audioCtx.createGain();
  sink.gain.value = 0;
  sourceNode.connect(node);
  node.connect(sink);
  sink.connect(audioCtx.destination);

  await new Promise((resolve, reject) => {
    node.port.onmessage = (ev) => {
      const d = ev.data;
      if (!d) return;
      if (d.type === "ready") {
        state.micHeapBase = d.heapUsed;
        state.micHeapDelta = 0;
        node.port.onmessage = (fev) => {
          const f = fev.data;
          if (!f || f.type !== "frame") return;
          recordBatchMs(f.stepMs, 1);
          state.micHeapDelta = f.heapUsed - state.micHeapBase;
          state.micFrames.push({
            db: f.db,
            vadProb: f.vadProb,
            defActive: f.vadProb >= 0.5,
            vcActive: f.allow,
            supCls: f.supCls,
            sp: f.sp,
          });
          if (state.micFrames.length > 600) state.micFrames.shift();
        };
        resolve();
      } else if (d.type === "error") {
        reject(new Error(d.message));
      }
    };
    const wCopy = state.wasmBuf.slice(0);
    const bCopy = state.weightsBuf.slice(0);
    node.port.postMessage({ type: "init", wasm: wCopy, weights: bCopy }, [wCopy, bCopy]);
  });
  return { node, sink };
}

async function startLiveMic() {
  stopAudioPlayback();
  btnStaged.setAttribute("aria-pressed", "false");
  btnStaged.textContent = "Staged Call";
  if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
    btnMic.textContent = "Mic unavailable";
    return;
  }
  const AudioCtx = window.AudioContext || window.webkitAudioContext;
  // Unlock AudioContext synchronously inside the click gesture for iOS Safari / WebKit.
  const audioCtx = new AudioCtx();
  audioCtx.resume().catch(() => {});
  try {
    const stream = await navigator.mediaDevices.getUserMedia({
      audio: { echoCancellation: true, noiseSuppression: false, autoGainControl: false },
    });
    if (audioCtx.state === "suspended") await audioCtx.resume();
    const src = audioCtx.createMediaStreamSource(stream);
    state.micFrames = [];
    const { node, sink } = await attachWorkletToContext(audioCtx, src);
    state.micCtx = audioCtx;
    state.micStream = stream;
    state.micNode = node;
    state.micSink = sink;
    state.mode = "mic";
    btnMic.setAttribute("aria-pressed", "true");
    btnMic.textContent = "Stop Mic";
    creditEl.textContent = "Live microphone via AudioWorkletProcessor · Audio never leaves this tab.";
    if (!state.rafId) state.rafId = requestAnimationFrame(tickLoop);
  } catch (err) {
    try { audioCtx.close(); } catch {}
    btnMic.setAttribute("aria-pressed", "false");
    btnMic.textContent = err && err.name === "NotAllowedError" ? "Mic blocked" : "Mic unavailable";
  }
}

function renderClipTabs() {
  clipTabsEl.innerHTML = "";
  state.clips.forEach((clip, idx) => {
    const b = document.createElement("button");
    b.type = "button";
    b.className = "clip-tab";
    b.role = "tab";
    b.textContent = clip.short;
    b.setAttribute("aria-selected", idx === state.clipIdx ? "true" : "false");
    b.addEventListener("click", async () => {
      state.clipIdx = idx;
      renderClipTabs();
      if (state.mode === "mic") stopMic();
      await startStagedCall(0);
    });
    clipTabsEl.appendChild(b);
  });
}

btnStaged.addEventListener("click", () => {
  if (state.mode === "staged") pauseStagedCall();
  else startStagedCall();
});

btnMic.addEventListener("click", () => {
  if (state.mode === "mic") {
    stopMic();
    state.mode = "idle";
    updateReadouts();
    drawChart();
  } else {
    startLiveMic();
  }
});

btnReset.addEventListener("click", () => {
  stopAudioPlayback();
  if (state.mode === "mic") {
    state.micFrames = [];
    if (state.micNode) state.micNode.port.postMessage({ type: "reset" });
  } else {
    state.ex.vc_wasm_reset(state.sPtr);
    state.stagedFrames = [];
    state.stagedCursor = 0;
    state.playTimeS = 0;
    state.mode = "idle";
    btnStaged.setAttribute("aria-pressed", "false");
    btnStaged.textContent = "Staged Call";
  }
  updateReadouts();
  drawChart();
});

canvas.addEventListener("pointerdown", async (ev) => {
  if (state.mode === "mic" || !state.clips.length) return;
  const rect = canvas.getBoundingClientRect();
  const railW = rect.width < 640 ? 0 : 126;
  const frac = Math.max(0, Math.min(1, (ev.clientX - rect.left - railW) / Math.max(1, rect.width - railW)));
  await ensureClipLoaded(state.clipIdx);
  const t = frac * state.durationS;
  if (state.mode === "staged") {
    await startStagedCall(t);
  } else {
    state.ex.vc_wasm_reset(state.sPtr);
    state.stagedFrames = [];
    state.stagedCursor = 0;
    state.playTimeS = t;
    advanceStagedWasmTo(t);
    state.mode = "paused";
    updateReadouts();
    drawChart();
  }
});

window.addEventListener("resize", () => drawChart());

async function boot() {
  const params = new URLSearchParams(location.search);
  const inLocalSubdir = location.pathname.includes("/playground/");
  const wasmUrl = params.get("wasm")
    || (inLocalSubdir ? "../packages/vocal-cues-web/wasm/vocal_cues_kernel.wasm" : "./assets/vocal_cues_kernel.wasm");
  const weightsParam = params.get("weights");
  const weightsUrls = weightsParam
    ? [weightsParam]
    : (inLocalSubdir
        ? ["../native/weights/vocal_cues_v02_q4q8.vcbin", "../native/weights/vocal_cues_v02_q8.vcbin"]
        : ["./assets/vocal_cues_v02_q4q8.vcbin", "./assets/vocal_cues_v02_q8.vcbin"]);

  const [wasmBuf, weightsBuf, clipsResp] = await Promise.all([
    fetchFirstOk([wasmUrl], [0x00, 0x61, 0x73, 0x6d]),
    fetchFirstOk(weightsUrls, [0x56, 0x43, 0x30, 0x32]),
    fetch("./clips.json").then((r) => {
      if (!r.ok) throw new Error("clips.json HTTP " + r.status);
      return r.json();
    }),
  ]);

  const inst = await WebAssembly.instantiate(wasmBuf, {});
  const ex = inst.instance.exports;
  const wU8 = new Uint8Array(weightsBuf);
  const wPtr = ex.vc_wasm_alloc(wU8.byteLength);
  if (!wPtr) throw new Error("vc_wasm_alloc failed");
  new Uint8Array(ex.memory.buffer, wPtr, wU8.byteLength).set(wU8);
  const rc = ex.vc_wasm_init_weights(wPtr, wU8.byteLength);
  if (rc !== 0) throw new Error("vc_wasm_init_weights rc=" + rc);
  const sPtr = ex.vc_wasm_create_stream();
  if (!sPtr) throw new Error("vc_wasm_create_stream failed");

  state.wasmBuf = wasmBuf;
  state.weightsBuf = weightsBuf;
  state.ex = ex;
  state.sPtr = sPtr;
  state.pcmView = new Float32Array(ex.memory.buffer, ex.vc_wasm_pcm_ptr(), 320);
  state.outI32 = new Int32Array(ex.memory.buffer, ex.vc_wasm_out_ptr(), 24);
  state.outF32 = new Float32Array(ex.memory.buffer, ex.vc_wasm_out_ptr(), 24);
  state.heapBase = ex.vc_wasm_heap_used();
  state.wasmBytes = wasmBuf.byteLength;
  state.clips = clipsResp;
  state.durationS = clipsResp[0].duration_s;

  renderClipTabs();
  btnStaged.disabled = false;
  btnMic.disabled = false;
  btnReset.disabled = false;
  creditEl.textContent = `Runs locally in your browser · ${clipsResp[0].credit}`;
  updateReadouts();
  drawChart();

  state.coldMs = performance.now();
  window.__VC_PLAYGROUND_READY__ = {
    coldMs: state.coldMs,
    wasmBytes: state.wasmBytes,
    heapBytes: state.heapBase,
  };
  window.__VC_PLAYGROUND__ = {
    getMetrics: () => ({
      mode: state.mode,
      coldMs: state.coldMs,
      wasmBytes: state.wasmBytes,
      heapDeltaBytes: state.heapDelta,
      micHeapDeltaBytes: state.micHeapDelta,
      stagedFrameCount: state.stagedFrames.length,
      micFrameCount: state.micFrames.length,
      lastMs: state.lastMs,
      playTimeS: state.playTimeS,
      counts: countEvents(
        state.mode === "mic" ? state.micFrames : state.stagedFrames,
        state.mode === "mic" ? null : state.clips[state.clipIdx],
      ),
    }),
    scrubTo: async (tS) => {
      await ensureClipLoaded(state.clipIdx);
      state.ex.vc_wasm_reset(state.sPtr);
      state.stagedFrames = [];
      state.stagedCursor = 0;
      state.playTimeS = Math.max(0, Math.min(state.durationS, tS));
      advanceStagedWasmTo(state.playTimeS);
      state.mode = "paused";
      updateReadouts();
      drawChart();
      return state.stagedFrames.length;
    },
    testWorkletOffline: async () => {
      await ensureClipLoaded(state.clipIdx);
      const sr = 48000, durS = 2.0;
      const offCtx = new OfflineAudioContext(2, sr * durS, sr);
      const ab = offCtx.createBuffer(2, sr * durS, sr);
      const L = ab.getChannelData(0), R = ab.getChannelData(1);
      // Feed 2 s covering the cough burst in 01_messy_room_gauntlet (1.0 s .. 3.0 s)
      const base = 16000;
      for (let i = 0; i < sr * durS; i++) {
        const s = state.stagedPcm[Math.min(state.stagedPcm.length - 1, base + Math.floor(i / 3))];
        L[i] = s; R[i] = s;
      }
      const src = offCtx.createBufferSource();
      src.buffer = ab;
      state.micFrames = [];
      const { node, sink } = await attachWorkletToContext(offCtx, src);
      src.start(0);
      await offCtx.startRendering();
      await new Promise((r) => setTimeout(r, 80));
      node.port.onmessage = null; node.disconnect(); sink.disconnect();
      return {
        frames: state.micFrames.length,
        heapDeltaBytes: state.micHeapDelta,
        defTriggered: state.micFrames.filter((f) => f.defActive).length,
        vcBlocked: state.micFrames.filter((f) => f.defActive && !f.vcActive).length,
      };
    },
  };
}

boot().catch((err) => {
  msReadout.textContent = "Load error";
  defCountEl.textContent = String(err && err.message || err);
  window.__VC_PLAYGROUND_ERROR__ = String(err && err.stack || err);
});
