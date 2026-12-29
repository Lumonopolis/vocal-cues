"""Multi-feature active-envelope segmenter for clip-to-frame boundary extraction & visual audit."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from vocal_cues.features import SAMPLE_RATE, build_hann_window, extract_log_mel_np


@dataclass(frozen=True)
class ActiveSpan:
    start_sample: int
    end_sample: int
    start_s: float
    end_s: float
    peak_score: float


def _frame_features_10ms(
    wav: np.ndarray, sr: int = SAMPLE_RATE
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return (rms_norm, hf_norm, flux_norm, rms_db, hf_db) at 10 ms hop."""
    hop = int(round(0.010 * sr))
    win = int(round(0.025 * sr))
    n_fft = 512
    x = np.asarray(wav, dtype=np.float32).reshape(-1)
    if x.size < win:
        z = np.zeros(1, dtype=np.float32)
        return z, z, z, np.full(1, -100.0, dtype=np.float32), np.full(1, -100.0, dtype=np.float32)

    n_frames = 1 + (x.size - win) // hop
    stride = x.strides[0]
    frames = np.lib.stride_tricks.as_strided(
        x, shape=(n_frames, win), strides=(hop * stride, stride)
    ).copy()
    w = build_hann_window(win)
    wframes = frames * w[None, :]

    rms = np.sqrt(np.mean(frames * frames, axis=-1) + 1e-10)
    rms_db = (20.0 * np.log10(rms + 1e-10)).astype(np.float32)

    mag = np.abs(np.fft.rfft(wframes, n=n_fft, axis=-1))
    freqs = np.fft.rfftfreq(n_fft, d=1.0 / sr)
    hf_mask = (freqs >= 1500.0) & (freqs <= 7500.0)
    hf_rms = np.sqrt(np.mean(mag[:, hf_mask] ** 2, axis=-1) + 1e-10)
    hf_db = (20.0 * np.log10(hf_rms + 1e-10)).astype(np.float32)

    log_mag = np.log1p(mag)
    flux = np.zeros(n_frames, dtype=np.float32)
    if n_frames > 1:
        diff = np.maximum(0.0, log_mag[1:] - log_mag[:-1])
        flux[1:] = np.mean(diff, axis=-1)

    # Ignore digital-zero padding when computing adaptive noise floor
    valid = rms_db > -78.0
    if np.sum(valid) >= 5:
        rms_floor = float(np.percentile(rms_db[valid], 25))
        hf_floor = float(np.percentile(hf_db[valid], 25))
        peak_rms_db = float(np.percentile(rms_db[valid], 99))
        peak_hf_db = float(np.percentile(hf_db[valid], 99))
    else:
        rms_floor = float(np.percentile(rms_db, 25))
        hf_floor = float(np.percentile(hf_db, 25))
        peak_rms_db = float(np.max(rms_db))
        peak_hf_db = float(np.max(hf_db))

    rms_rel = np.maximum(0.0, rms_db - rms_floor)
    hf_rel = np.maximum(0.0, hf_db - hf_floor)

    p98_rms = float(np.percentile(rms_rel, 98))
    p98_hf = float(np.percentile(hf_rel, 98))
    rms_norm = rms_rel / max(15.0, p98_rms + 1e-6)
    # Prevent flat room-hiss amplification when HF dynamic range is narrow
    hf_gain = min(1.0, p98_hf / 12.0)
    hf_norm = (hf_rel / max(12.0, p98_hf + 1e-6)) * hf_gain
    # Gate frames far below clip peak so steady background hum/hiss never triggers
    rms_gate = np.clip((rms_db - (peak_rms_db - 28.0)) / 8.0, 0.0, 1.0)
    hf_gate = np.clip((hf_db - (peak_hf_db - 22.0)) / 8.0, 0.0, 1.0)
    rms_norm = rms_norm * rms_gate
    hf_norm = hf_norm * hf_gate

    flux_norm = (flux / max(0.10, float(np.percentile(flux, 98)) + 1e-6)) * np.maximum(rms_gate, hf_gate)
    return (
        np.clip(rms_norm, 0.0, 1.5).astype(np.float32),
        np.clip(hf_norm, 0.0, 1.5).astype(np.float32),
        np.clip(flux_norm, 0.0, 1.5).astype(np.float32),
        rms_db,
        hf_db,
    )


def segment_active_envelope(
    wav: np.ndarray,
    sr: int = SAMPLE_RATE,
    on_thresh: float = 0.28,
    off_thresh: float = 0.14,
    merge_gap_s: float = 0.28,
    min_dur_s: float = 0.12,
    pad_s: float = 0.035,
) -> list[ActiveSpan]:
    """Extract frame-accurate active vocalization spans from an isolated clip.

    Combines broadband RMS, HF fricative energy (1.5-7.5 kHz for sighs/breaths/sniffs),
    and positive spectral flux (for sharp cough/sneeze/throat-clear transients),
    with peak-relative gating and edge mic-click rejection.
    """
    x = np.nan_to_num(np.asarray(wav, dtype=np.float32).reshape(-1), nan=0.0, posinf=0.0, neginf=0.0)
    n_samp = x.size
    if n_samp < int(0.05 * sr):
        return []
    peak_amp = float(np.max(np.abs(x)))
    if peak_amp < 1e-4:
        return []

    rms_n, hf_n, flux_n, rms_db, hf_db = _frame_features_10ms(x, sr)
    # 5-frame (50 ms) box smooth on combined acoustic cue score
    score = np.maximum(rms_n, np.maximum(0.90 * hf_n, 0.65 * flux_n))
    if score.size >= 5:
        score = np.convolve(score, np.ones(5, dtype=np.float32) / 5.0, mode="same")

    # Hysteresis state machine
    active = np.zeros(score.size, dtype=bool)
    on = False
    for i, s in enumerate(score):
        if not on and s >= on_thresh:
            on = True
        elif on and s < off_thresh:
            on = False
        active[i] = on

    # Expand onset left while score stays >= off_thresh (recovers soft breath/laugh attack)
    for i in range(1, score.size):
        if active[i] and not active[i - 1]:
            j = i - 1
            while j >= 0 and score[j] >= off_thresh:
                active[j] = True
                j -= 1

    # Extract raw frame runs
    runs: list[list[int]] = []
    i = 0
    while i < active.size:
        if active[i]:
            j = i
            while j < active.size and active[j]:
                j += 1
            runs.append([i, j])
            i = j
        else:
            i += 1

    # Merge nearby runs (e.g. multi-syllable laughter ha-ha-ha or double cough)
    gap_frames = int(round(merge_gap_s / 0.010))
    merged: list[list[int]] = []
    for r in runs:
        if merged and (r[0] - merged[-1][1]) <= gap_frames:
            merged[-1][1] = r[1]
        else:
            merged.append(r)

    min_frames = max(1, int(round(min_dur_s / 0.010)))
    pad_samp = int(round(pad_s * sr))
    hop = int(round(0.010 * sr))
    dur_s = n_samp / float(sr)
    total_e = float(np.sum(x * x)) + 1e-12

    candidates: list[tuple[ActiveSpan, float, float, float]] = []
    for a, b in merged:
        if (b - a) < min_frames:
            continue
        s0 = max(0, a * hop - pad_samp)
        s1 = min(n_samp, b * hop + int(0.025 * sr) + pad_samp)
        pk = float(np.max(score[a:b]))
        span_rms_pk = float(np.max(rms_db[a:b]))
        span_hf_pk = float(np.max(hf_db[a:b]))
        e_frac = float(np.sum(x[s0:s1] ** 2)) / total_e
        candidates.append((ActiveSpan(s0, s1, s0 / sr, s1 / sr, pk), span_rms_pk, span_hf_pk, e_frac))

    spans: list[ActiveSpan] = []
    if candidates:
        best_rms = max(c[1] for c in candidates)
        best_hf = max(c[2] for c in candidates)
        for sp, r_pk, h_pk, e_frac in candidates:
            sp_dur = sp.end_s - sp.start_s
            at_edge = (sp.start_s < 0.05) or (sp.end_s > dur_s - 0.05)
            # Drop tiny recording start/stop button clicks at clip boundaries
            if len(candidates) > 1 and at_edge and sp_dur < 0.40 and e_frac < 0.04:
                continue
            # Drop faint distant outliers far below primary cue peak
            if len(candidates) > 1 and (r_pk < best_rms - 18.0) and (h_pk < best_hf - 14.0):
                continue
            spans.append(sp)

    # Fallback: if clip is very short or uniform, keep peak-centered window
    if not spans:
        pk_i = int(np.argmax(score))
        half = max(min_frames // 2, int(0.20 / 0.010))
        s0 = max(0, (pk_i - half) * hop)
        s1 = min(n_samp, (pk_i + half) * hop + int(0.025 * sr))
        spans.append(ActiveSpan(s0, s1, s0 / sr, s1 / sr, float(score[pk_i])))
    return spans


def extract_primary_active_clip(
    wav: np.ndarray,
    sr: int = SAMPLE_RATE,
    max_dur_s: float = 4.0,
    fade_ms: float = 25.0,
) -> tuple[np.ndarray, ActiveSpan]:
    """Extract the highest-energy active span with smooth cosine edges for clean stream splicing."""
    spans = segment_active_envelope(wav, sr=sr)
    if not spans:
        x = np.asarray(wav, dtype=np.float32)
        return x, ActiveSpan(0, x.size, 0.0, x.size / sr, 0.0)
    # Pick span with largest energy-duration product (avoids tiny click outliers)
    best = max(spans, key=lambda sp: (sp.end_s - sp.start_s) * (0.4 + sp.peak_score))
    s0, s1 = best.start_sample, best.end_sample
    max_n = int(round(max_dur_s * sr))
    if (s1 - s0) > max_n:
        # Center on highest RMS sub-window
        seg = wav[s0:s1]
        win = max_n
        step = max(1, sr // 20)
        best_off, best_e = 0, -1.0
        for off in range(0, seg.size - win + 1, step):
            e = float(np.mean(seg[off : off + win] ** 2))
            if e > best_e:
                best_e = e
                best_off = off
        s0 = s0 + best_off
        s1 = s0 + win
    out = np.asarray(wav[s0:s1], dtype=np.float32).copy()
    f = min(int(round(fade_ms * sr / 1000.0)), out.size // 4)
    if f > 1:
        ramp = (0.5 - 0.5 * np.cos(np.linspace(0.0, np.pi, f, dtype=np.float32))).astype(np.float32)
        out[:f] *= ramp
        out[-f:] *= ramp[::-1]
    return out, ActiveSpan(s0, s1, s0 / sr, s1 / sr, best.peak_score)


def render_slicer_audit_sheet(
    items: list[tuple[str, str, np.ndarray, list[ActiveSpan]]],
    out_path: str | Path,
    sr: int = SAMPLE_RATE,
) -> Path:
    """Render a 20-panel visual waveform + Log-Mel + shaded active-span audit PNG (PIL only)."""
    from PIL import Image, ImageDraw, ImageFont

    n = len(items)
    cols = 4
    rows = (n + cols - 1) // cols
    pw, ph, pad = 460, 175, 10
    W = cols * (pw + pad) + pad
    H = rows * (ph + pad) + pad + 34
    canvas = Image.new("RGB", (W, H), (18, 20, 24))
    draw = ImageDraw.Draw(canvas)
    try:
        font = ImageFont.truetype("/System/Library/Fonts/HelveticaNeue.ttc", 13)
        font_h = ImageFont.truetype("/System/Library/Fonts/HelveticaNeue.ttc", 16)
    except Exception:
        font = ImageFont.load_default()
        font_h = font

    draw.text((14, 9), f"Active-Envelope Slicer Visual Audit ({n} random clips: waveform + 80-bin Log-Mel + green active spans)", fill=(235, 238, 242), font=font_h)

    for idx, (clip_id, label, wav, spans) in enumerate(items):
        r, c = divmod(idx, cols)
        x0 = pad + c * (pw + pad)
        y0 = 34 + pad + r * (ph + pad)
        draw.rectangle([x0, y0, x0 + pw, y0 + ph], fill=(26, 29, 35), outline=(60, 66, 76))

        dur_s = max(0.01, wav.size / float(sr))
        # Log-mel spectrogram panel (bottom half y0+88 .. y0+168)
        mel = extract_log_mel_np(wav, norm="fixed")
        mel_h, mel_w = 78, pw - 12
        if mel.shape[0] >= 2:
            m_norm = np.clip((mel.T[::-1, :] + 1.8) / 3.4, 0.0, 1.0)
            # Magma-like palette
            r_ch = np.clip(m_norm * 1.8 - 0.15, 0, 1) * 255
            g_ch = np.clip(m_norm ** 1.6 * 1.4 - 0.1, 0, 1) * 225
            b_ch = np.clip(0.35 + 0.65 * np.sin(m_norm * np.pi) * 0.9 - 0.25 * m_norm, 0, 1) * 195
            rgb = np.stack([r_ch, g_ch, b_ch], axis=-1).astype(np.uint8)
            mel_im = Image.fromarray(rgb, mode="RGB").resize((mel_w, mel_h), Image.Resampling.BILINEAR)
            canvas.paste(mel_im, (x0 + 6, y0 + 90))

        # Waveform panel (top half y0+24 .. y0+86)
        wx0, wx1 = x0 + 6, x0 + pw - 6
        wcy, wh = y0 + 55, 28
        draw.line([(wx0, wcy), (wx1, wcy)], fill=(55, 62, 74), width=1)

        # Shade detected active spans across BOTH waveform & spectrogram
        for sp in spans:
            sx0 = wx0 + int(round((sp.start_s / dur_s) * mel_w))
            sx1 = wx0 + int(round((sp.end_s / dur_s) * mel_w))
            draw.rectangle([sx0, y0 + 24, max(sx0 + 2, sx1), y0 + 86], fill=(32, 74, 48))
            draw.line([(sx0, y0 + 24), (sx0, y0 + 168)], fill=(110, 235, 130), width=2)
            draw.line([(sx1, y0 + 24), (sx1, y0 + 168)], fill=(255, 160, 90), width=2)

        # Draw waveform min/max bars
        pk = max(1e-4, float(np.max(np.abs(wav))))
        edges = np.linspace(0, wav.size, mel_w + 1, dtype=int)
        for px in range(mel_w):
            seg = wav[edges[px] : max(edges[px] + 1, edges[px + 1])]
            lo = float(np.min(seg)) / pk
            hi = float(np.max(seg)) / pk
            draw.line([(wx0 + px, wcy - int(hi * wh)), (wx0 + px, wcy - int(lo * wh))], fill=(225, 232, 240), width=1)

        span_txt = ", ".join(f"{s.start_s:.2f}-{s.end_s:.2f}s" for s in spans[:2])
        header = f"{label} | {clip_id[:16]} ({dur_s:.1f}s) [{span_txt}]"
        draw.text((x0 + 7, y0 + 5), header[:62], fill=(246, 199, 122), font=font)

    out_p = Path(out_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_p, format="PNG", optimize=True)
    return out_p
