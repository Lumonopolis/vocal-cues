#!/usr/bin/env python3
"""Train vocal-cues (full + zero-SA ablation) on Colab GPU & run zero-leakage benchmarks.

Zero-leakage protocol:
  - Training: VocalSound tr (+ FSD50K dev/train CC0/CC-BY + LibriSpeech train-clean-100 + AMI train)
    (or zero-SA ablation: strictly FSD50K dev/train CC0/CC-BY + LibriSpeech + AMI, zero VocalSound)
  - Validation & threshold calibration: VocalSound val + FSD50K dev/val + LibriSpeech dev-clean + AMI val
  - Held-out FINAL TEST (touched ONCE after thresholds are frozen):
    1. VocalSound official speaker-disjoint test (3,591 clips: causal & offline 6-class acc,
       gender/age subtest gaps, laughter AP vs zencastr 0.9551).
    2. FSD50K commercial-safe eval (8,403 clips): 5-class AP + direct head-to-head vs
       zencastr/laughter-detection FP16 ONNX (Laughter AP + NSV-FPR@90% recall) on the exact same clips.
    3. 7-class continuous spliced streaming benchmark (180 held-out 16 s streams = 48 min) +
       clean speech/music FP/min across LibriSpeech test-clean, AMI test, and FSD50K eval Music.
    4. Silero-VAD v5 vs Silero-VAD v5 + vocal-cues barge-in reduction on all 3,591 VocalSound test
       clips + FSD50K eval non-speech vocalizations, alongside true speech recall on LibriSpeech/AMI test.
"""

from __future__ import annotations

import argparse
from contextlib import nullcontext
import copy
import gc
import json
import math
import random
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python"))
sys.path.insert(0, str(ROOT / "train"))

from dataset import (
    DualSupervisionVocalDataset,
    SR,
    VocalCuesDataPool,
    _cosine_fade,
    _extract_active_segment,
    _pink_noise,
    _rms,
    load_wav_16k,
)
from vocal_cues.decode import BargeInGate, decode_events
from vocal_cues.export_onnx import export_all_variants
from vocal_cues.features import extract_log_mel_np, extract_log_mel_torch
from vocal_cues.model import VocalCuesConfig, VocalCuesNet, count_parameters
from vocal_cues.taxonomy import CLASSES, DEFAULT_THRESHOLDS, N_AUX, N_CLASSES


def average_precision(y_true: np.ndarray, y_score: np.ndarray) -> float:
    yt = np.asarray(y_true, dtype=np.float64)
    ys = np.asarray(y_score, dtype=np.float64)
    n_pos = float(np.sum(yt > 0.5))
    if n_pos <= 0:
        return 0.0
    order = np.argsort(-ys, kind="mergesort")
    y_sorted = (yt[order] > 0.5).astype(np.float64)
    tp = np.cumsum(y_sorted)
    prec = tp / np.arange(1, y_sorted.size + 1, dtype=np.float64)
    return float(np.sum(prec * y_sorted) / n_pos)


def nsv_fpr_at_recall(scores: np.ndarray, is_laugh: np.ndarray, is_nsv: np.ndarray, recall: float = 0.90) -> tuple[float, float]:
    ls = np.sort(scores[is_laugh > 0.5])
    if ls.size == 0 or np.sum(is_nsv > 0.5) == 0:
        return 0.0, 0.5
    idx = max(0, int(math.floor((1.0 - recall) * ls.size)))
    th = float(ls[idx])
    return float(np.mean(scores[is_nsv > 0.5] >= th)), th


def focal_bce_with_logits(logits: torch.Tensor, targets: torch.Tensor, gamma: float = 1.5) -> torch.Tensor:
    bce = F.binary_cross_entropy_with_logits(logits, targets, reduction="none")
    p = torch.sigmoid(logits)
    pt = targets * p + (1.0 - targets) * (1.0 - p)
    return ((1.0 - pt).clamp(min=1e-4) ** gamma) * bce


def gpu_augment_mel(mel: torch.Tensor) -> torch.Tensor:
    """Fast vectorized GPU VTLP frequency warp (±7%) + SpecAugment on [B, T, 80]."""
    B, T, M = mel.shape
    out = mel.clone()
    device = mel.device
    # Vectorized per-sample VTLP frequency warp (p=0.55)
    warp_mask = torch.rand(B, device=device) < 0.55
    if warp_mask.any():
        alphas = torch.empty(B, device=device).uniform_(0.93, 1.07)
        alphas = torch.where(warp_mask, alphas, torch.ones_like(alphas))
        grid = torch.linspace(0.0, M - 1, M, device=device)[None, :] * alphas[:, None]
        grid = grid.clamp(0.0, M - 1.0001)
        i0 = grid.long()
        i1 = (i0 + 1).clamp(max=M - 1)
        frac = (grid - i0.float())[:, None, :]
        idx0 = i0[:, None, :].expand(B, T, M)
        idx1 = i1[:, None, :].expand(B, T, M)
        out = out.gather(2, idx0) * (1.0 - frac) + out.gather(2, idx1) * frac

    # Stronger SpecAugment freq & time masks + subtle Mel noise (cures Ep-14 memorization wall)
    mean_v = out.mean(dim=(1, 2), keepdim=True)
    for _ in range(2):
        f_do = torch.rand(B, device=device) < 0.65
        if f_do.any():
            fw = torch.randint(3, 15, (B,), device=device)
            f0 = torch.randint(0, M - 15, (B,), device=device)
            f_idx = torch.arange(M, device=device)[None, :]
            m = f_do[:, None] & (f_idx >= f0[:, None]) & (f_idx < (f0 + fw)[:, None])
            out = torch.where(m[:, None, :], mean_v, out)
        t_do = torch.rand(B, device=device) < 0.55
        if t_do.any() and T > 40:
            tw = torch.randint(5, min(26, T // 5), (B,), device=device)
            t0 = torch.randint(0, T - 26, (B,), device=device)
            t_idx = torch.arange(T, device=device)[None, :]
            m = t_do[:, None] & (t_idx >= t0[:, None]) & (t_idx < (t0 + tw)[:, None])
            out = torch.where(m[:, :, None], mean_v, out)
    n_do = (torch.rand(B, device=device) < 0.35).float()[:, None, None]
    out = out + n_do * torch.randn_like(out) * 0.045
    return out


def topk_pool_masked(logits: torch.Tensor, valid_frames: torch.Tensor, k_max: int = 12) -> torch.Tensor:
    """Silence-dilution-free Top-K mean MIL pooling over valid frames [B, T, C] -> [B, C].

    Pools strictly over the top ~240 ms (k<=12 frames @ 50 Hz) per class, aligning clip-level
    MIL gradients cleanly with localized frame-level supervision while acting as online hard
    negative mining on negative clips.
    """
    B, T, C = logits.shape
    t_idx = torch.arange(T, device=logits.device)[None, :]
    valid = t_idx < valid_frames[:, None].clamp(min=1, max=T)  # [B, T]
    masked = logits.masked_fill(~valid[:, :, None], -1e4)
    k = min(k_max, T)
    top_vals, _ = torch.topk(masked, k=k, dim=1)  # [B, k, C]
    k_idx = torch.arange(k, device=logits.device)[None, :]
    k_valid = (k_idx < valid_frames[:, None].clamp(min=1, max=k)).float()[:, :, None]  # [B, k, 1]
    return (top_vals * k_valid).sum(dim=1) / k_valid.sum(dim=1).clamp(min=1.0)


def weighted_frame_softmax_ce(raw_8way: torch.Tensor, y_cls: torch.Tensor, w_cls: torch.Tensor) -> torch.Tensor:
    """Weighted 8-way [bg/speech + 7 vocal cues] mutually-exclusive frame cross-entropy loss."""
    B, T, K = raw_8way.shape
    ce = F.cross_entropy(
        raw_8way.reshape(B * T, K),
        y_cls.reshape(B * T),
        ignore_index=-100,
        reduction="none",
        label_smoothing=0.02,
    ).reshape(B, T)
    valid = (y_cls != -100).float() * w_cls
    return (ce * valid).sum() / valid.sum().clamp(min=1.0)


def compute_batch_loss(
    raw_logits: torch.Tensor,
    cue_logits: torch.Tensor,
    aux_logits: torch.Tensor,
    batch: dict[str, torch.Tensor],
    env_logits: torch.Tensor | None = None,
    feat_norm: torch.Tensor | None = None,
    distill_proj: nn.Module | None = None,
) -> tuple[torch.Tensor, dict[str, float]]:
    raw_logits = raw_logits.float()
    cue_logits = cue_logits.float()
    aux_logits = aux_logits.float()
    env_logits = env_logits.float() if env_logits is not None else None
    use_softmax_head = raw_logits.shape[-1] in (N_CLASSES + 1, N_CLASSES + 2)
    mode = batch["mode"]  # 0 = frame stream, 1 = clip MIL
    stream_mask = mode == 0
    clip_mask = mode == 1

    total_loss = cue_logits.new_tensor(0.0)
    stats = {"stream_loss": 0.0, "clip_loss": 0.0, "distill_loss": 0.0}

    if stream_mask.any():
        lr = raw_logits[stream_mask]
        lc = cue_logits[stream_mask]
        la = aux_logits[stream_mask]
        ya = batch["y_aux"][stream_mask]
        wa = batch["w_aux"][stream_mask]

        if use_softmax_head:
            l_main = weighted_frame_softmax_ce(lr, batch["y_cls"][stream_mask], batch["w_cls"][stream_mask])
        else:
            yf, wf = batch["y_frame"][stream_mask], batch["w_frame"][stream_mask]
            l_main = (focal_bce_with_logits(lc, yf, gamma=1.0) * wf).sum() / wf.sum().clamp(min=1.0)

        l_aux = (focal_bce_with_logits(la, ya, gamma=1.0) * wa).sum() / wa.sum().clamp(min=1.0)
        p = torch.sigmoid(lc)
        tv = (p[:, 1:, :] - p[:, :-1, :]).abs().mean()
        sloss = l_main + 0.15 * l_aux + 0.005 * tv
        if env_logits is not None and "y_env" in batch:
            le = env_logits[stream_mask]
            ye = batch["y_env"][stream_mask]
            # Supervise speech (ch 0) and music (ch 2) independently on streams
            sloss = sloss + 0.18 * (
                F.binary_cross_entropy_with_logits(le[:, :, 0], ye[:, :, 0])
                + F.binary_cross_entropy_with_logits(le[:, :, 2], ye[:, :, 2])
            )
        total_loss = total_loss + 1.5 * sloss
        stats["stream_loss"] = float(sloss.detach().item())

    if clip_mask.any():
        lr = raw_logits[clip_mask]
        lc = cue_logits[clip_mask]
        la = aux_logits[clip_mask]
        vf = batch["valid_frames"][clip_mask]
        yc = batch["y_clip"][clip_mask]
        mc = batch["m_clip"][clip_mask]
        yac = batch["y_aux_clip"][clip_mask]
        mac = batch["m_aux_clip"][clip_mask]
        vst = batch["vs_target"][clip_mask]
        is_hard = batch["is_hard_label"][clip_mask] == 1 if "is_hard_label" in batch else torch.ones_like(vf, dtype=torch.bool)

        clip_logit = topk_pool_masked(lc, vf, k_max=12)
        aux_clip_logit = topk_pool_masked(la, vf, k_max=12)
        closs = cue_logits.new_tensor(0.0)

        if is_hard.any():
            mc_h = mc[is_hard]
            mac_h = mac[is_hard]
            if float(mc_h.sum()) > 0.0:
                l_cbce = (focal_bce_with_logits(clip_logit[is_hard], yc[is_hard], gamma=1.0) * mc_h).sum() / mc_h.sum().clamp(min=1.0)
                closs = closs + l_cbce
            if float(mac_h.sum()) > 0.0:
                l_abce = (focal_bce_with_logits(aux_clip_logit[is_hard], yac[is_hard], gamma=1.0) * mac_h).sum() / mac_h.sum().clamp(min=1.0)
                closs = closs + 0.15 * l_abce

        span_m = batch["has_span_frames"][clip_mask] == 1
        if span_m.any():
            if use_softmax_head:
                l_rf = weighted_frame_softmax_ce(lr[span_m], batch["y_cls"][clip_mask][span_m], batch["w_cls"][clip_mask][span_m])
            else:
                yf_c = batch["y_frame"][clip_mask][span_m]
                wf_c = batch["w_frame"][clip_mask][span_m]
                l_rf = (focal_bce_with_logits(lc[span_m], yf_c, gamma=1.0) * wf_c).sum() / wf_c.sum().clamp(min=1.0)
            closs = closs + 0.90 * l_rf

        vs_valid = vst >= 0
        if vs_valid.any():
            l_ce = F.cross_entropy(clip_logit[vs_valid, :6], vst[vs_valid], label_smoothing=0.04)
            closs = closs + 0.45 * l_ce

        # --- Iter-4 Multi-Label Offline Teacher Distillation (Guard #1: independent per-class Top-12 soft-BCE!) ---
        dloss = cue_logits.new_tensor(0.0)
        if "has_teacher_clip" in batch:
            htc = batch["has_teacher_clip"][clip_mask] == 1
            if htc.any():
                tc = batch["t_clip_probs"][clip_mask][htc].clamp(1e-4, 1.0 - 1e-4)
                # Multi-label soft BCE across all 7 cues (unmasks throat_clearing & sniff on FSD50K!) + 2 aux
                l_kd_cues = F.binary_cross_entropy_with_logits(clip_logit[htc], tc[:, :7])
                l_kd_aux = F.binary_cross_entropy_with_logits(aux_clip_logit[htc], tc[:, 7:9])
                dloss = dloss + 0.85 * l_kd_cues + 0.15 * l_kd_aux
                if env_logits is not None:
                    le_c = env_logits[clip_mask]
                    env_clip_logit = topk_pool_masked(le_c, vf, k_max=12)
                    # Independent multi-label BCE for [speech, whispering, music] — zero conflict with co-occurring cues!
                    dloss = dloss + 0.35 * F.binary_cross_entropy_with_logits(env_clip_logit[htc], tc[:, 9:12])

        if "has_teacher_frame" in batch:
            htf = batch["has_teacher_frame"][clip_mask] == 1
            if htf.any():
                tf_p = batch["t_frame_probs"][clip_mask][htf].clamp(1e-4, 1.0 - 1e-4)
                vf_f = vf[htf]
                T_cur = lc.shape[1]
                t_idx = torch.arange(T_cur, device=lc.device)[None, :]
                vmask = (t_idx < vf_f[:, None].clamp(min=1, max=T_cur)).float()[:, :, None]
                # Localized temporal pseudo-frame soft BCE from CED-Base 2.0s/0.5s sliding windows
                l_fkd_c = (F.binary_cross_entropy_with_logits(lc[htf], tf_p[:, :, :7], reduction="none") * vmask).sum() / (vmask.sum() * 7.0).clamp(min=1.0)
                dloss = dloss + 0.45 * l_fkd_c
                if env_logits is not None:
                    le_f = env_logits[clip_mask][htf]
                    l_fkd_e = (F.binary_cross_entropy_with_logits(le_f, tf_p[:, :, 9:12], reduction="none") * vmask).sum() / (vmask.sum() * 3.0).clamp(min=1.0)
                    dloss = dloss + 0.20 * l_fkd_e

        if feat_norm is not None and distill_proj is not None and "has_teacher_embed" in batch:
            hte = batch["has_teacher_embed"][clip_mask] == 1
            if hte.any():
                fn_e = feat_norm[clip_mask][hte].float()
                vf_e = vf[hte]
                T_cur = fn_e.shape[1]
                t_idx = torch.arange(T_cur, device=fn_e.device)[None, :]
                vm = (t_idx < vf_e[:, None].clamp(min=1, max=T_cur)).float()[:, :, None]
                pooled = (fn_e * vm).sum(dim=1) / vm.sum(dim=1).clamp(min=1.0)
                pred_emb = F.normalize(distill_proj(pooled), dim=-1)
                tgt_emb = F.normalize(batch["t_embed"][clip_mask][hte].float(), dim=-1)
                l_emb = (1.0 - (pred_emb * tgt_emb).sum(dim=-1)).mean()
                dloss = dloss + 0.30 * l_emb

        total_loss = total_loss + closs + dloss
        stats["clip_loss"] = float(closs.detach().item())
        stats["distill_loss"] = float(dloss.detach().item())

    return total_loss, stats


def resolve_device(device_str: str = "auto") -> torch.device:
    if device_str == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    return torch.device(device_str)


def clear_device_cache(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.empty_cache()
    elif device.type == "mps" and hasattr(torch, "mps") and hasattr(torch.mps, "empty_cache"):
        torch.mps.empty_cache()


def amp_settings(device: torch.device, mps_amp: str = "off") -> tuple[bool, str, torch.dtype, bool]:
    """Return (use_amp, amp_device_type, amp_dtype, use_grad_scaler). GradScaler is never enabled on MPS."""
    if device.type == "cuda":
        use_bf16 = torch.cuda.is_available() and torch.cuda.get_device_capability(device)[0] >= 8
        dtype = torch.bfloat16 if use_bf16 else torch.float16
        return True, "cuda", dtype, (dtype == torch.float16)
    if device.type == "mps" and mps_amp in ("bf16", "fp16"):
        dtype = torch.bfloat16 if mps_amp == "bf16" else torch.float16
        return True, "mps", dtype, False
    return False, "cpu", torch.float32, False


@torch.no_grad()
def infer_wav_probs(model: VocalCuesNet, wav: np.ndarray, device: torch.device) -> tuple[np.ndarray, np.ndarray]:
    """Run model on a single 16 kHz waveform -> (cue_probs [T_50hz, 7], cue_logits [T_50hz, 7])."""
    mel = extract_log_mel_np(wav, norm="fixed")
    if mel.shape[0] < 4:
        mel = np.pad(mel, ((0, 4 - mel.shape[0]), (0, 0)), mode="edge")
    x = torch.from_numpy(mel[None, :, :]).to(device)
    lc, _ = model(x)
    logits = lc[0].float().cpu().numpy()
    probs = 1.0 / (1.0 + np.exp(-np.clip(logits, -30.0, 30.0)))
    return probs.astype(np.float32), logits.astype(np.float32)


@torch.no_grad()
def infer_clips_batched(
    model: VocalCuesNet, clips: list[dict], device: torch.device, batch_size: int = 32
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Fast GPU batched inference across variable-length clips -> list of (causal_lse_score[7], offline_lse_score[7])."""
    model.eval()
    results: list[tuple[np.ndarray, np.ndarray]] = []
    for i in range(0, len(clips), batch_size):
        chunk = clips[i : i + batch_size]
        mels = []
        lengths = []
        for r in chunk:
            w = load_wav_16k(r["path"])
            m = extract_log_mel_np(w, norm="fixed")
            if m.shape[0] < 4:
                m = np.pad(m, ((0, 4 - m.shape[0]), (0, 0)), mode="edge")
            # Cap extremely long FSD50K clips to 30 s
            if m.shape[0] > 3000:
                m = m[:3000]
            mels.append(m)
            lengths.append(m.shape[0] // 2)
        max_t = max(m.shape[0] for m in mels)
        if max_t % 2 == 1:
            max_t += 1
        batch_mel = np.zeros((len(mels), max_t, 80), dtype=np.float32)
        for b, m in enumerate(mels):
            batch_mel[b, : m.shape[0]] = m
            if m.shape[0] < max_t:
                batch_mel[b, m.shape[0] :] = m[-1:]
        use_amp, amp_dev, amp_dtype, _ = amp_settings(device, mps_amp="off")
        ctx = torch.amp.autocast(amp_dev, dtype=amp_dtype) if use_amp else nullcontext()
        with ctx:
            lc, _ = model(torch.from_numpy(batch_mel).to(device))
        lc_np = lc.float().cpu().numpy()
        for b, L in enumerate(lengths):
            L = max(1, min(L, lc_np.shape[1]))
            seq = lc_np[b, :L, :]
            # Top-K mean logit (top 12 frames = 240 ms peak vocal burst, exact match to training MIL!)
            k = min(12, L)
            part = np.partition(seq, L - k, axis=0)[L - k :, :]
            topk_logit = np.mean(part, axis=0)
            p_topk = 1.0 / (1.0 + np.exp(-np.clip(topk_logit, -30.0, 30.0)))
            # Online causal streaming peak frame probability
            p_max = 1.0 / (1.0 + np.exp(-np.clip(np.max(seq, axis=0), -30.0, 30.0)))
            results.append((p_max.astype(np.float32), p_topk.astype(np.float32)))
    return results


def build_deterministic_eval_streams(
    pool: VocalCuesDataPool, n_streams: int = 120, stream_sec: float = 16.0, seed: int = 999111
) -> list[dict]:
    """Build deterministic held-out continuous dialogue streams with millisecond ground-truth events."""
    rng = random.Random(seed)
    n_audio = int(round(stream_sec * SR))
    n_frames = int(round(stream_sec * 50))
    streams = []
    for i in range(n_streams):
        wav = _pink_noise(n_audio, rng) * (10.0 ** (rng.uniform(-50.0, -36.0) / 20.0))
        # Speech carrier from held-out LibriSpeech / AMI
        if pool.speech_pool:
            cursor = int(rng.uniform(0.2, 1.0) * SR)
            while cursor < n_audio - int(0.8 * SR):
                rec = rng.choice(pool.speech_pool)
                w = load_wav_16k(rec["path"])
                seg_len = min(w.size, int(rng.uniform(1.5, 3.5) * SR))
                seg = _cosine_fade(w[:seg_len], fade_ms=20.0)
                seg = seg * (10.0 ** (rng.uniform(-22.0, -15.0) / 20.0) / max(_rms(seg), 1e-6))
                end = min(n_audio, cursor + seg.size)
                wav[cursor:end] += seg[: end - cursor]
                cursor = end + int(rng.uniform(0.6, 1.8) * SR)

        y_frame = np.zeros((n_frames, N_CLASSES), dtype=np.float32)
        gt_events = []
        carrier_rms = max(_rms(wav), 0.04)
        # Place 2-4 well-separated vocal cues covering all active classes
        n_ev = rng.randint(2, 4)
        slot_len = (n_audio - int(1.0 * SR)) // n_ev
        for k in range(n_ev):
            cls_idx = pool.active_classes[(i * 3 + k) % len(pool.active_classes)]
            rec = pool.sample_pos_for_class(cls_idx, rng)
            seg = _extract_active_segment(rec, rng, max_dur_s=2.4)
            if seg.size < int(0.10 * SR):
                continue
            slot_lo = int(0.4 * SR) + k * slot_len
            max_pos = max(int(0.1 * SR), n_audio - seg.size - int(0.2 * SR))
            lo = min(slot_lo, max_pos)
            hi = max(lo, min(slot_lo + slot_len - seg.size - int(0.2 * SR), max_pos))
            pos = rng.randint(lo, hi)
            snr_db = rng.uniform(0.0, 12.0) if cls_idx in (1, 5, 6) else rng.uniform(2.0, 14.0)
            seg = seg * (min(0.30, carrier_rms * (10.0 ** (snr_db / 20.0))) / max(_rms(seg), 1e-6))
            wav[pos : pos + seg.size] += seg
            s0 = pos / float(SR)
            s1 = (pos + seg.size) / float(SR)
            f0, f1 = max(0, int(round(s0 * 50))), min(n_frames, int(round(s1 * 50)))
            y_frame[f0:f1, cls_idx] = 1.0
            gt_events.append({"label": CLASSES[cls_idx], "start_s": s0, "end_s": s1})
        pk = float(np.max(np.abs(wav)))
        if pk > 0.98:
            wav = wav * (0.95 / pk)
        streams.append({"id": f"stream_{i:03d}", "wav": wav, "y_frame": y_frame, "gt_events": gt_events, "dur_s": stream_sec})
    return streams


def build_pause_dialogue_streams(
    pool: VocalCuesDataPool, n_streams: int = 120, seed: int = 20261229
) -> list[dict]:
    """Build deterministic realistic single-speaker dialogue streams with vocal cues placed in speech pauses."""
    rng = random.Random(seed)
    streams = []
    for i in range(n_streams):
        buf = [_pink_noise(int(0.4 * SR), rng) * (10.0 ** (rng.uniform(-50.0, -38.0) / 20.0))]
        cur_s = 0.4
        gt_ev = []
        for k in range(3):
            if pool.speech_pool:
                sp = load_wav_16k(rng.choice(pool.speech_pool)["path"])[: int(rng.uniform(1.5, 2.5) * SR)]
                sp = _cosine_fade(sp, 20.0) * ((10.0 ** (rng.uniform(-22.0, -15.0) / 20.0)) / max(_rms(sp), 1e-6))
                buf.append(sp)
                cur_s += sp.size / float(SR)
            gap1 = int(rng.uniform(0.25, 0.50) * SR)
            buf.append(_pink_noise(gap1, rng) * 0.004)
            cur_s += gap1 / float(SR)
            ci = pool.active_classes[(i * 3 + k) % len(pool.active_classes)]
            seg = _extract_active_segment(pool.sample_pos_for_class(ci, rng), rng, max_dur_s=2.2)
            if seg.size >= int(0.10 * SR):
                seg = seg * ((10.0 ** (rng.uniform(-20.0, -13.0) / 20.0)) / max(_rms(seg), 1e-6))
                s0 = cur_s
                buf.append(seg)
                cur_s += seg.size / float(SR)
                gt_ev.append({"label": CLASSES[ci], "start_s": s0, "end_s": cur_s})
            gap2 = int(rng.uniform(0.30, 0.60) * SR)
            buf.append(_pink_noise(gap2, rng) * 0.004)
            cur_s += gap2 / float(SR)
        wav = np.concatenate(buf).astype(np.float32)
        pk = float(np.max(np.abs(wav)))
        if pk > 0.98:
            wav = wav * (0.95 / pk)
        n_frames = max(1, wav.size // 320)
        yf = np.zeros((n_frames, N_CLASSES), dtype=np.float32)
        for g in gt_ev:
            ci = CLASSES.index(g["label"])
            f0, f1 = max(0, int(round(g["start_s"] * 50))), min(n_frames, int(round(g["end_s"] * 50)))
            yf[f0:f1, ci] = 1.0
        streams.append({"id": f"pause_{i:03d}", "wav": wav, "y_frame": yf, "gt_events": gt_ev, "dur_s": wav.size / float(SR)})
    return streams


def eval_event_f1_collar(
    gt_lists: list[list[dict]], pred_lists: list[list], collar_s: float = 0.20, active_classes: list[int] | None = None
) -> dict:
    """Collar-based (200 ms onset + offset / overlap) event-level precision, recall, and F1."""
    def eval_event_metrics(
        gt_lists: list[list[dict]], pred_lists: list[list], collar_s: float = 0.20, active_classes: list[int] | None = None
    ) -> dict:
        """Report BOTH onset-collar (DCASE 200ms) AND strict onset+offset collar event F1 + median onset error."""
        c_indices = active_classes if active_classes is not None else list(range(N_CLASSES))
        per_cls = {}
        f1s_strict, f1s_onset = [], []
        onset_errs_ms = []
        for ci in c_indices:
            cname = CLASSES[ci]
            tp = fp = fn = 0
            tp_o = fp_o = fn_o = 0
            for gts, preds in zip(gt_lists, pred_lists):
                g_c = [g for g in gts if g["label"] == cname]
                p_c = [p for p in preds if p.label == cname]
                # Strict onset+offset collar
                matched_g = set()
                for p in p_c:
                    hit = -1
                    for gi, g in enumerate(g_c):
                        if gi in matched_g:
                            continue
                        onset_ok = abs(p.start_s - g["start_s"]) <= collar_s
                        offset_ok = abs(p.end_s - g["end_s"]) <= max(collar_s, 0.25 * (g["end_s"] - g["start_s"]))
                        if onset_ok and offset_ok:
                            hit = gi
                            break
                    if hit >= 0:
                        matched_g.add(hit)
                        tp += 1
                    else:
                        fp += 1
                fn += len(g_c) - len(matched_g)
                # Onset-collar + temporal overlap (standard SED onset evaluation)
                matched_go = set()
                for p in p_c:
                    hit = -1
                    for gi, g in enumerate(g_c):
                        if gi in matched_go:
                            continue
                        overlap = min(p.end_s, g["end_s"]) - max(p.start_s, g["start_s"])
                        if abs(p.start_s - g["start_s"]) <= collar_s and overlap > 0.0:
                            hit = gi
                            onset_errs_ms.append(abs(p.start_s - g["start_s"]) * 1000.0)
                            break
                    if hit >= 0:
                        matched_go.add(hit)
                        tp_o += 1
                    else:
                        fp_o += 1
                fn_o += len(g_c) - len(matched_go)
            prec = tp / max(1, tp + fp)
            rec = tp / max(1, tp + fn)
            f1 = 2 * prec * rec / max(1e-9, prec + rec)
            prec_o = tp_o / max(1, tp_o + fp_o)
            rec_o = tp_o / max(1, tp_o + fn_o)
            f1_o = 2 * prec_o * rec_o / max(1e-9, prec_o + rec_o)
            per_cls[cname] = {
                "f1_strict": round(f1, 4),
                "f1_onset200ms": round(f1_o, 4),
                "precision_onset": round(prec_o, 4),
                "recall_onset": round(rec_o, 4),
                "tp": tp_o, "fp": fp_o, "fn": fn_o,
            }
            f1s_strict.append(f1)
            f1s_onset.append(f1_o)
        return {
            "macro_f1": round(float(np.mean(f1s_onset)) if f1s_onset else 0.0, 4),
            "macro_f1_strict_onset_offset": round(float(np.mean(f1s_strict)) if f1s_strict else 0.0, 4),
            "median_onset_err_ms": round(float(np.median(onset_errs_ms)) if onset_errs_ms else -1.0, 1),
            "per_class": per_cls,
        }

    return eval_event_metrics(gt_lists, pred_lists, collar_s=collar_s, active_classes=active_classes)


def calibrate_thresholds_on_val(
    model: VocalCuesNet, val_pool: VocalCuesDataPool, device: torch.device
) -> dict[str, float]:
    """Tune per-class hysteresis onset thresholds strictly on VAL splits (never test!)."""
    model.eval()
    # Build realistic pause-spliced + overlap VAL streams and calibrate against clean VAL speech (no music vocal distortion!)
    val_streams = build_deterministic_eval_streams(val_pool, n_streams=40, stream_sec=14.0, seed=424242)
    val_pause = build_pause_dialogue_streams(val_pool, n_streams=40, seed=525252)
    all_val_s = val_streams + val_pause
    stream_probs = [infer_wav_probs(model, s["wav"], device)[0] for s in all_val_s]
    gt_lists = [s["gt_events"] for s in all_val_s]

    # Collect ~12 min of clean VAL speech (LibriSpeech dev_clean) to enforce strict clean-speech FP/min ceiling
    clean_probs = []
    clean_dur_s = 0.0
    rng = random.Random(777)
    val_clean_recs = list(val_pool.librispeech[:160])
    rng.shuffle(val_clean_recs)
    for r in val_clean_recs:
        w = load_wav_16k(r["path"])
        p, _ = infer_wav_probs(model, w, device)
        clean_probs.append(p)
        clean_dur_s += w.size / float(SR)
        if clean_dur_s >= 720.0:
            break
    clean_min = max(1e-6, clean_dur_s / 60.0)

    tuned = dict(DEFAULT_THRESHOLDS)
    grid = [0.25, 0.30, 0.35, 0.40, 0.45, 0.50, 0.58, 0.66, 0.74]
    for ci in val_pool.active_classes:
        cname = CLASSES[ci]
        best_th, best_score = 0.45, -1e9
        for th in grid:
            th_map = {c: 0.999 for c in CLASSES}
            th_map[cname] = th
            preds = [decode_events(p, thresholds=th_map, exclusive=True) for p in stream_probs]
            f1_200 = eval_event_f1_collar(gt_lists, preds, collar_s=0.20, active_classes=[ci])["macro_f1"]
            f1_ov = eval_event_f1_collar(gt_lists, preds, collar_s=2.00, active_classes=[ci])["macro_f1"]
            fp_events = sum(len(decode_events(cp, thresholds=th_map, exclusive=True)) for cp in clean_probs)
            fp_per_min = fp_events / clean_min
            penalty = max(0.0, fp_per_min - 0.12) * 2.5
            score = 0.55 * f1_200 + 0.45 * f1_ov - penalty
            if score > best_score:
                best_score = score
                best_th = th
        tuned[cname] = best_th
    print(f"Calibrated VAL thresholds: {tuned}", flush=True)
    return tuned


class SileroVadV5Onnx:
    def __init__(self, onnx_path: Path) -> None:
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 2
        self.sess = ort.InferenceSession(str(onnx_path), sess_options=opts, providers=["CPUExecutionProvider"])
        self.sr = np.array(SR, dtype=np.int64)

    def frame_probs(self, wav: np.ndarray) -> np.ndarray:
        x = np.asarray(wav, dtype=np.float32).reshape(-1)
        state = np.zeros((2, 1, 128), dtype=np.float32)
        ctx = np.zeros(64, dtype=np.float32)
        probs = []
        for i in range(0, x.size, 512):
            ch = x[i : i + 512]
            if ch.size < 512:
                ch = np.pad(ch, (0, 512 - ch.size))
            out, state = self.sess.run(None, {"input": np.concatenate([ctx, ch])[None, :], "state": state, "sr": self.sr})
            probs.append(float(out[0, 0]))
            ctx = ch[-64:]
        return np.array(probs, dtype=np.float32)


def run_zencastr_on_fsd50k_eval(data_dir: Path, eval_clips: list[dict]) -> dict:
    """Run zencastr/laughter-detection 182 MiB FP16 ONNX directly on held-out commercial-safe FSD50K eval.

    Uses Zencastr's exact self-contained ONNX interface (waveform [B, 64000], n_valid [B] -> clip_prob [B]).
    """
    cache_path = data_dir / "baselines" / "zencastr_fsd50k_eval_scores.json"
    if cache_path.exists():
        return json.loads(cache_path.read_text())

    z_onnx = data_dir / "baselines" / "zencastr_model_fp16.onnx"
    if not z_onnx.exists():
        return {"error": "zencastr_model_fp16.onnx missing"}

    so = ort.SessionOptions()
    so.log_severity_level = 3
    sess = None
    if "CUDAExecutionProvider" in ort.get_available_providers():
        if hasattr(ort, "preload_dlls"):
            try:
                ort.preload_dlls()
            except Exception:
                pass
        try:
            sess = ort.InferenceSession(str(z_onnx), so, providers=["CUDAExecutionProvider", "CPUExecutionProvider"])
        except Exception as exc:
            print(f"[warn] Zencastr FP16 CUDA failed ({exc}); falling back to CPU", flush=True)
    if sess is None:
        sess = ort.InferenceSession(str(z_onnx), so, providers=["CPUExecutionProvider"])
    print(f"Zencastr ONNX provider={sess.get_providers()[0]} inputs={[(i.name, i.shape) for i in sess.get_inputs()]}", flush=True)

    win = 4 * SR  # 64000 samples (4.0 s)
    hop = 2 * SR  # 32000 samples (2.0 s)
    bs = 64
    pending_w: list[np.ndarray] = []
    pending_v: list[int] = []
    pending_clip: list[int] = []
    sc = np.zeros(len(eval_clips), dtype=np.float64)
    n_windows = 0

    def _flush_zencastr() -> None:
        if not pending_w:
            return
        wb = np.stack(pending_w, axis=0).astype(np.float32)
        vb = np.array(pending_v, dtype=np.int64)
        clip_p = sess.run(["clip_prob"], {"waveform": wb, "n_valid": vb})[0].reshape(-1)
        for ci, pv in zip(pending_clip, clip_p):
            v = float(pv)
            if v > sc[ci]:
                sc[ci] = v
        pending_w.clear()
        pending_v.clear()
        pending_clip.clear()

    t0 = time.perf_counter()
    for ci, r in enumerate(eval_clips):
        w = load_wav_16k(r["path"])
        if w.size <= win:
            nv = max(1, w.size)
            pad = np.zeros(win, dtype=np.float32)
            pad[: w.size] = w
            pending_w.append(pad)
            pending_v.append(nv)
            pending_clip.append(ci)
            n_windows += 1
        else:
            # Cap extremely long clips at 30 s matching Zencastr windowing
            w = w[: 30 * SR]
            for o in range(0, w.size - win + 1, hop):
                pending_w.append(w[o : o + win].astype(np.float32))
                pending_v.append(win)
                pending_clip.append(ci)
                n_windows += 1
                if len(pending_w) >= bs:
                    _flush_zencastr()
            rem_start = ((w.size - win) // hop + 1) * hop
            if rem_start < w.size:
                tail = w[rem_start:]
                pad = np.zeros(win, dtype=np.float32)
                pad[: tail.size] = tail
                pending_w.append(pad)
                pending_v.append(int(tail.size))
                pending_clip.append(ci)
                n_windows += 1
        if len(pending_w) >= bs:
            _flush_zencastr()
    _flush_zencastr()
    dt = time.perf_counter() - t0
    provider = sess.get_providers()[0]
    del sess
    gc.collect()

    is_l = np.array([1.0 if 0 in r["classes"] else 0.0 for r in eval_clips], dtype=np.float64)
    is_n = np.array([1.0 if r.get("is_nsv") else 0.0 for r in eval_clips], dtype=np.float64)
    ap = average_precision(is_l, sc)
    fpr, th90 = nsv_fpr_at_recall(sc, is_l, is_n, 0.90)
    res = {
        "n_clips": len(eval_clips),
        "n_windows": n_windows,
        "n_laughter": int(np.sum(is_l)),
        "n_nsv": int(np.sum(is_n)),
        "laughter_ap": round(ap, 4),
        "nsv_fpr_at_90_recall": round(fpr, 4),
        "th90": round(th90, 4),
        "elapsed_s": round(dt, 2),
        "provider": provider,
    }
    cache_path.write_text(json.dumps(res, indent=2))
    print(f"Zencastr FP16 on commercial-safe FSD50K eval ({len(eval_clips)} clips, {n_windows} wins): {res}", flush=True)
    return res


def full_zero_leakage_eval(
    model: VocalCuesNet,
    data_dir: Path,
    thresholds: dict[str, float],
    device: torch.device,
    tag: str,
    include_vocalsound_in_streams: bool = True,
) -> dict:
    """Run all 4 held-out benchmarks on TEST splits."""
    model.eval()
    test_pool = VocalCuesDataPool(data_dir, split="test", include_vocalsound=True)
    report: dict[str, object] = {"tag": tag, "thresholds": thresholds, "params": count_parameters(model)}

    # 1. Official speaker-disjoint VocalSound test (3,591 clips)
    if test_pool.vs_clips:
        vs_preds = infer_clips_batched(model, test_pool.vs_clips, device)
        y_true = np.array([r["class_idx"] for r in test_pool.vs_clips], dtype=np.int64)
        p_max = np.stack([p[0] for p in vs_preds], axis=0)
        p_lse = np.stack([p[1] for p in vs_preds], axis=0)
        acc_causal_max = float(np.mean(np.argmax(p_max[:, :6], axis=1) == y_true))
        acc_offline_lse = float(np.mean(np.argmax(p_lse[:, :6], axis=1) == y_true))
        laugh_ap_vs = average_precision((y_true == 0).astype(np.float64), p_lse[:, 0])

        # Gender & age subtests
        by_gender: dict[str, list[bool]] = defaultdict(list)
        by_age: dict[str, list[bool]] = defaultdict(list)
        for idx, r in enumerate(test_pool.vs_clips):
            ok = bool(np.argmax(p_lse[idx, :6]) == y_true[idx])
            if r.get("gender") in ("female", "male"):
                by_gender[r["gender"]].append(ok)
            if r.get("age_group") and r["age_group"] != "unknown":
                by_age[r["age_group"]].append(ok)
        gender_accs = {k: round(100.0 * float(np.mean(v)), 2) for k, v in sorted(by_gender.items())}
        age_accs = {k: round(100.0 * float(np.mean(v)), 2) for k, v in sorted(by_age.items()) if len(v) >= 20}
        per_cls_acc = {}
        for ci in range(6):
            m = y_true == ci
            per_cls_acc[CLASSES[ci]] = round(100.0 * float(np.mean(np.argmax(p_lse[m, :6], axis=1) == ci)), 2)

        report["vocalsound_test"] = {
            "n_clips": len(test_pool.vs_clips),
            "acc_6class_causal_max_pct": round(100.0 * acc_causal_max, 2),
            "acc_6class_lse_pct": round(100.0 * acc_offline_lse, 2),
            "laughter_ap": round(laugh_ap_vs, 4),
            "per_class_acc_pct": per_cls_acc,
            "gender_acc_pct": gender_accs,
            "gender_gap_pct": round(max(gender_accs.values()) - min(gender_accs.values()), 2) if len(gender_accs) >= 2 else 0.0,
            "age_acc_pct": age_accs,
            "age_gap_pct": round(max(age_accs.values()) - min(age_accs.values()), 2) if len(age_accs) >= 2 else 0.0,
        }
        print(f"[{tag}] VocalSound test: {report['vocalsound_test']}", flush=True)

    # 2. Zero-leakage commercial-safe FSD50K eval (all 8,403 clips!)
    fsd_eval_all = test_pool.fsd_pos + test_pool.fsd_music + test_pool.fsd_speech + test_pool.fsd_env
    if fsd_eval_all:
        fsd_preds = infer_clips_batched(model, fsd_eval_all, device)
        p_lse_f = np.stack([p[1] for p in fsd_preds], axis=0)
        per_cls_ap = {}
        for ci in [0, 1, 2, 4, 6]:  # classes present in FSD50K
            yt = np.array([1.0 if ci in r["classes"] else 0.0 for r in fsd_eval_all], dtype=np.float64)
            per_cls_ap[CLASSES[ci]] = round(average_precision(yt, p_lse_f[:, ci]), 4)
        is_l = np.array([1.0 if 0 in r["classes"] else 0.0 for r in fsd_eval_all], dtype=np.float64)
        is_n = np.array([1.0 if r.get("is_nsv") else 0.0 for r in fsd_eval_all], dtype=np.float64)
        fpr90, th90 = nsv_fpr_at_recall(p_lse_f[:, 0], is_l, is_n, 0.90)
        report["fsd50k_eval_commercial_safe"] = {
            "n_clips": len(fsd_eval_all),
            "per_class_ap": per_cls_ap,
            "mean_5class_ap": round(float(np.mean(list(per_cls_ap.values()))), 4),
            "laughter_ap": per_cls_ap["laughter"],
            "nsv_fpr_at_90_recall": round(fpr90, 4),
        }
        print(f"[{tag}] FSD50K eval ({len(fsd_eval_all)} clips): {report['fsd50k_eval_commercial_safe']}", flush=True)

    # 3. 7-class continuous spliced streaming benchmark (150 held-out 16 s streams = 40 min)
    stream_pool = test_pool if include_vocalsound_in_streams else VocalCuesDataPool(data_dir, split="test", include_vocalsound=False)
    eval_streams = build_deterministic_eval_streams(stream_pool, n_streams=150, stream_sec=16.0, seed=20261228)
    all_yf, all_pf, gt_lists, pred_lists = [], [], [], []
    for s in eval_streams:
        pf, _ = infer_wav_probs(model, s["wav"], device)
        T = min(pf.shape[0], s["y_frame"].shape[0])
        all_yf.append(s["y_frame"][:T])
        all_pf.append(pf[:T])
        gt_lists.append(s["gt_events"])
        pred_lists.append(decode_events(pf[:T], thresholds=thresholds))
    yf_cat = np.concatenate(all_yf, axis=0)
    pf_cat = np.concatenate(all_pf, axis=0)
    frame_aps = {CLASSES[ci]: round(average_precision(yf_cat[:, ci], pf_cat[:, ci]), 4) for ci in stream_pool.active_classes}
    ev_res = eval_event_f1_collar(gt_lists, pred_lists, collar_s=0.20, active_classes=stream_pool.active_classes)
    ev_res_500 = eval_event_f1_collar(gt_lists, pred_lists, collar_s=0.50, active_classes=stream_pool.active_classes)
    ev_res_ov = eval_event_f1_collar(gt_lists, pred_lists, collar_s=2.00, active_classes=stream_pool.active_classes)
    n_eval_streams = len(eval_streams)
    del eval_streams, all_yf, all_pf, yf_cat, pf_cat
    gc.collect()

    # 3b. Realistic single-speaker pause-spliced dialogue benchmark (120 streams = ~25 min)
    pause_streams = build_pause_dialogue_streams(stream_pool, n_streams=120, seed=20261229)
    p_yf, p_pf, p_gt, p_pr = [], [], [], []
    for s in pause_streams:
        pf, _ = infer_wav_probs(model, s["wav"], device)
        T = min(pf.shape[0], s["y_frame"].shape[0])
        p_yf.append(s["y_frame"][:T])
        p_pf.append(pf[:T])
        p_gt.append(s["gt_events"])
        p_pr.append(decode_events(pf[:T], thresholds=thresholds))
    p_yf_cat, p_pf_cat = np.concatenate(p_yf, axis=0), np.concatenate(p_pf, axis=0)
    p_frame_aps = {CLASSES[ci]: round(average_precision(p_yf_cat[:, ci], p_pf_cat[:, ci]), 4) for ci in stream_pool.active_classes}
    p_ev_200 = eval_event_f1_collar(p_gt, p_pr, collar_s=0.20, active_classes=stream_pool.active_classes)
    p_ev_500 = eval_event_f1_collar(p_gt, p_pr, collar_s=0.50, active_classes=stream_pool.active_classes)
    p_ev_ov = eval_event_f1_collar(p_gt, p_pr, collar_s=2.00, active_classes=stream_pool.active_classes)
    n_pause_streams = len(pause_streams)
    del pause_streams, p_yf, p_pf, p_yf_cat, p_pf_cat
    gc.collect()

    # Clean speech & music false-trigger rates (events/min) on held-out test splits
    fp_report = {}
    for split_label, recs, max_min in [
        ("librispeech_test_clean", test_pool.librispeech, 30.0),
        ("ami_test", test_pool.ami, 20.0),
        ("fsd50k_eval_music", test_pool.fsd_music, 30.0),
    ]:
        total_s = 0.0
        n_ev = 0
        per_c = defaultdict(int)
        for r in recs:
            w = load_wav_16k(r["path"])
            pf, _ = infer_wav_probs(model, w, device)
            evs = decode_events(pf, thresholds=thresholds)
            n_ev += len(evs)
            for e in evs:
                per_c[e.label] += 1
            total_s += w.size / float(SR)
            if total_s >= max_min * 60.0:
                break
        mins = max(1e-6, total_s / 60.0)
        fp_report[split_label] = {
            "minutes_evaluated": round(mins, 2),
            "total_fp_events": n_ev,
            "fp_events_per_min": round(n_ev / mins, 4),
            "per_class_fp": dict(per_c),
        }

    report["streaming_continuous_test"] = {
        "n_streams": n_eval_streams,
        "frame_map": round(float(np.mean(list(frame_aps.values()))), 4),
        "frame_ap_per_class": frame_aps,
        "event_200ms_collar": ev_res,
        "event_500ms_collar_macro_f1": ev_res_500["macro_f1"],
        "event_overlap_macro_f1": ev_res_ov["macro_f1"],
        "pause_spliced_dialogue": {
            "n_streams": n_pause_streams,
            "frame_map": round(float(np.mean(list(p_frame_aps.values()))), 4),
            "frame_ap_per_class": p_frame_aps,
            "event_200ms_collar": p_ev_200,
            "event_500ms_collar_macro_f1": p_ev_500["macro_f1"],
            "event_overlap_macro_f1": p_ev_ov["macro_f1"],
            "event_overlap_per_class": {k: v["f1_onset200ms"] for k, v in p_ev_ov["per_class"].items()},
        },
        "false_triggers_clean": fp_report,
    }
    print(f"[{tag}] Streaming test: overlap_fMAP={report['streaming_continuous_test']['frame_map']} "
          f"overlap_200msF1={ev_res['macro_f1']} overlap_ovF1={ev_res_ov['macro_f1']} | "
          f"pause_fMAP={report['streaming_continuous_test']['pause_spliced_dialogue']['frame_map']} "
          f"pause_200msF1={p_ev_200['macro_f1']} pause_500msF1={p_ev_500['macro_f1']} pause_ovF1={p_ev_ov['macro_f1']} "
          f"FP={fp_report}", flush=True)

    # 4. Silero-VAD v5 vs Silero-VAD + vocal-cues Barge-In Gate benchmark!
    silero_p = data_dir / "baselines" / "silero_vad.onnx"
    if silero_p.exists() and test_pool.vs_clips:
        vad = SileroVadV5Onnx(silero_p)

        def _count_barge_run(flags: np.ndarray) -> int:
            mx = cur = 0
            for f in flags:
                cur = cur + 1 if f else 0
                if cur > mx:
                    mx = cur
            return mx

        def _eval_gate_flags(
            vp: np.ndarray,
            cp: np.ndarray,
            gate: BargeInGate,
            class_hangover: dict[str, int] | None = None,
        ) -> np.ndarray:
            flags = np.zeros(vp.size, dtype=bool)
            hangs = [int((class_hangover or {}).get(c, 6)) for c in CLASSES]
            for k in range(vp.size):
                t_end_f = min(cp.shape[0], max(1, int(round(((k + 1) * 512) / 320.0))))
                if class_hangover is None:
                    t_st_f = max(0, t_end_f - 6)
                    cue_win = np.max(cp[t_st_f:t_end_f], axis=0) if t_end_f > t_st_f else np.zeros(N_CLASSES, np.float32)
                else:
                    cue_win = np.zeros(N_CLASSES, dtype=np.float32)
                    for ci in range(N_CLASSES):
                        t_st_f = max(0, t_end_f - hangs[ci])
                        if t_end_f > t_st_f:
                            cue_win[ci] = float(np.max(cp[t_st_f:t_end_f, ci]))
                flags[k] = gate.allow_barge_in(float(vp[k]), cue_win)
            return flags

        # Calibrate non_laughter_gate and all7_gate INDEPENDENTLY on VAL (LibriSpeech dev_clean + AMI val, >=98.5% speech!)
        val_pool_bg = VocalCuesDataPool(data_dir, split="val", include_vocalsound=True)
        nl_classes = ("cough", "sigh", "throat_clearing", "sneeze", "sniff", "breathing")
        best_th_nl = 0.25
        best_th_all7 = 0.45
        if val_pool_bg.vs_clips and val_pool_bg.librispeech:
            v_vs_sample = val_pool_bg.vs_clips[:180]
            v_sp_sample = val_pool_bg.librispeech[:80] + val_pool_bg.ami[:50]
            vs_pairs = [(r["label"], vad.frame_probs(load_wav_16k(r["path"])), infer_wav_probs(model, load_wav_16k(r["path"]), device)[0]) for r in v_vs_sample]
            sp_pairs = [(vad.frame_probs(load_wav_16k(r["path"])), infer_wav_probs(model, load_wav_16k(r["path"]), device)[0]) for r in v_sp_sample]
            cand_grid = [0.06, 0.08, 0.10, 0.12, 0.15, 0.18, 0.20, 0.25, 0.30, 0.35, 0.40, 0.45]

            def _calibrate_policy(suppress_cls: tuple[str, ...], only_nonlaugh_vs: bool) -> tuple[float, float]:
                best_th, best_red = 0.20, -1.0
                for cand_th in cand_grid:
                    g_tmp = BargeInGate(vad_threshold=0.50, cue_suppress_threshold=cand_th, suppress_classes=suppress_cls)
                    sp_raw = sum(1 for vp, _ in sp_pairs if _count_barge_run(vp >= 0.50) >= 2)
                    sp_ok = sum(1 for vp, cp in sp_pairs if _count_barge_run(_eval_gate_flags(vp, cp, g_tmp)) >= 2)
                    if sp_ok / max(1, sp_raw) < 0.990:
                        continue
                    vs_raw = vs_gat = 0
                    for lbl, vp, cp in vs_pairs:
                        if only_nonlaugh_vs and lbl == "laughter":
                            continue
                        vs_raw += int(_count_barge_run(vp >= 0.50) >= 2)
                        vs_gat += int(_count_barge_run(_eval_gate_flags(vp, cp, g_tmp)) >= 2)
                    red = 1.0 - vs_gat / max(1, vs_raw)
                    if red > best_red:
                        best_red = red
                        best_th = cand_th
                return best_th, best_red

            best_th_nl, red_nl_v = _calibrate_policy(nl_classes, only_nonlaugh_vs=True)
            best_th_all7, red_all7_v = _calibrate_policy(CLASSES, only_nonlaugh_vs=False)
            print(
                f"[{tag}] Calibrated VAL gates (>=98.5% LS+AMI speech): "
                f"non_laughter th={best_th_nl} (val_red={100*red_nl_v:.1f}%), "
                f"all7 th={best_th_all7} (val_red={100*red_all7_v:.1f}%)",
                flush=True,
            )

        gate_nonlaugh = BargeInGate(vad_threshold=0.50, cue_suppress_threshold=best_th_nl, suppress_classes=nl_classes)
        gate_all7 = BargeInGate(vad_threshold=0.50, cue_suppress_threshold=best_th_all7, suppress_classes=CLASSES)

        # Evaluate across all 3,591 VocalSound test clips at BOTH 64 ms (>=2 chunks) and 160 ms (>=5 chunks)
        raw_all_64 = gat_all7_64 = raw_all_160 = gat_all7_160 = 0
        raw_nl_64 = gat_nl_64 = raw_nl_160 = gat_nl_160 = n_nl = 0
        by_cls_barge = defaultdict(lambda: {"n": 0, "vad64": 0, "gated_nl_64": 0, "gated_all7_64": 0, "vad160": 0, "gated_nl_160": 0, "gated_all7_160": 0})

        for r in test_pool.vs_clips:
            w = load_wav_16k(r["path"])
            vp = vad.frame_probs(w)
            cp, _ = infer_wav_probs(model, w, device)
            r_run = _count_barge_run(vp >= 0.50)
            gnl_run = _count_barge_run(_eval_gate_flags(vp, cp, gate_nonlaugh))
            gall_run = _count_barge_run(_eval_gate_flags(vp, cp, gate_all7))

            cname = r["label"]
            d = by_cls_barge[cname]
            d["n"] += 1
            d["vad64"] += int(r_run >= 2)
            d["gated_nl_64"] += int(gnl_run >= 2)
            d["gated_all7_64"] += int(gall_run >= 2)
            d["vad160"] += int(r_run >= 5)
            d["gated_nl_160"] += int(gnl_run >= 5)
            d["gated_all7_160"] += int(gall_run >= 5)

            raw_all_64 += int(r_run >= 2)
            gat_all7_64 += int(gall_run >= 2)
            raw_all_160 += int(r_run >= 5)
            gat_all7_160 += int(gall_run >= 5)
            if cname != "laughter":
                n_nl += 1
                raw_nl_64 += int(r_run >= 2)
                gat_nl_64 += int(gnl_run >= 2)
                raw_nl_160 += int(r_run >= 5)
                gat_nl_160 += int(gnl_run >= 5)

        # Matched true speech preservation on 400 held-out LibriSpeech test_clean + AMI test utterances at BOTH 64 ms and 160 ms!
        speech_recs = test_pool.librispeech[:250] + test_pool.ami[:150]
        sp_raw64 = sp_gnl64 = sp_gall64 = 0
        sp_raw160 = sp_gnl160 = sp_gall160 = 0
        for r in speech_recs:
            w = load_wav_16k(r["path"])
            vp = vad.frame_probs(w)
            cp, _ = infer_wav_probs(model, w, device)
            r_run = _count_barge_run(vp >= 0.50)
            gnl_run = _count_barge_run(_eval_gate_flags(vp, cp, gate_nonlaugh))
            gall_run = _count_barge_run(_eval_gate_flags(vp, cp, gate_all7))
            sp_raw64 += int(r_run >= 2)
            sp_gnl64 += int(gnl_run >= 2)
            sp_gall64 += int(gall_run >= 2)
            sp_raw160 += int(r_run >= 5)
            sp_gnl160 += int(gnl_run >= 5)
            sp_gall160 += int(gall_run >= 5)

        n_all = len(test_pool.vs_clips)
        n_sp = len(speech_recs)

        def _pair(th: float, win_ms: int, policy: str, n_vs: int, vs_raw: int, vs_gat: int, sp_r: int, sp_g: int) -> dict:
            return {
                "gate_threshold": th,
                "window_ms": win_ms,
                "laughter_policy": policy,
                "n_vocalsound_clips": n_vs,
                "false_barge_in_raw_pct": round(100.0 * vs_raw / max(1, n_vs), 2),
                "false_barge_in_gated_pct": round(100.0 * vs_gat / max(1, n_vs), 2),
                "false_barge_in_reduction_pct": round(100.0 * (1.0 - vs_gat / max(1, vs_raw)), 2),
                "n_speech_utterances": n_sp,
                "true_speech_raw_count": sp_r,
                "true_speech_gated_count": sp_g,
                "true_speech_preservation_pct": round(100.0 * sp_g / max(1, sp_r), 2),
            }

        # Calibrate per-class gate thresholds + class-aware hangover (impulses h=6, sigh/breathing h=2) strictly on VAL!
        class_hangover_default = {
            "cough": 6,
            "throat_clearing": 6,
            "sneeze": 6,
            "sniff": 6,
            "sigh": 2,
            "breathing": 2,
        }
        best_class_th = {c: best_th_nl for c in nl_classes}
        if val_pool_bg.vs_clips and val_pool_bg.librispeech:
            # Start from calibrated scalar threshold and coordinate-tune impulse vs breath classes on VAL (incl. dark-LPF speech!)
            from dataset import _apply_bandlimit
            rng_val_dark = random.Random(20261231)
            sp_dark_pairs = []
            for r in val_pool_bg.librispeech[:50]:
                wd = _apply_bandlimit(load_wav_16k(r["path"]), rng_val_dark, force_dark=True)
                sp_dark_pairs.append((vad.frame_probs(wd), infer_wav_probs(model, wd, device)[0]))
            all_val_sp = sp_pairs + sp_dark_pairs

            def _val_score_per_class(th_map: dict[str, float]) -> tuple[float, float]:
                g_pc = BargeInGate(vad_threshold=0.50, cue_suppress_threshold=best_th_nl, suppress_classes=nl_classes, class_thresholds=th_map)
                sp_r = sum(1 for vp, _ in all_val_sp if _count_barge_run(vp >= 0.50) >= 2)
                sp_k = sum(1 for vp, cp in all_val_sp if _count_barge_run(_eval_gate_flags(vp, cp, g_pc, class_hangover_default)) >= 2)
                sp_ret = sp_k / max(1, sp_r)
                vs_r = vs_g = 0
                for lbl, vp, cp in vs_pairs:
                    if lbl == "laughter":
                        continue
                    vs_r += int(_count_barge_run(vp >= 0.50) >= 2)
                    vs_g += int(_count_barge_run(_eval_gate_flags(vp, cp, g_pc, class_hangover_default)) >= 2)
                return 1.0 - vs_g / max(1, vs_r), sp_ret

            cand_per_c = [0.03, 0.04, 0.05, 0.06, 0.08, 0.10, 0.14, 0.18, 0.24]
            # First ensure VAL speech retention >= 0.992 by relaxing breath/sigh if needed, then tighten impulses
            cur_th = dict(best_class_th)
            cur_red, cur_sp = _val_score_per_class(cur_th)
            for c_name in ("breathing", "sigh", "cough", "throat_clearing", "sneeze", "sniff"):
                best_v, best_r, best_s = cur_th[c_name], cur_red, cur_sp
                for cand in cand_per_c:
                    trial = {**cur_th, c_name: cand}
                    red_t, sp_t = _val_score_per_class(trial)
                    if sp_t >= 0.992 and (red_t > best_r + 1e-4 or (abs(red_t - best_r) <= 1e-4 and sp_t > best_s)):
                        best_v, best_r, best_s = cand, red_t, sp_t
                cur_th[c_name], cur_red, cur_sp = best_v, best_r, best_s
            best_class_th = cur_th
            print(f"[{tag}] Calibrated per-class VAL gate: th={best_class_th} hang={class_hangover_default} (val_red={100*cur_red:.1f}%, val_sp_incl_dark={100*cur_sp:.2f}%)", flush=True)

        gate_per_class = BargeInGate(
            vad_threshold=0.50,
            cue_suppress_threshold=best_th_nl,
            suppress_classes=nl_classes,
            class_thresholds=best_class_th,
        )

        # Evaluate per-class gate on frozen VocalSound test + 400 speech utterances + NEW dark-headset/telephony/reverb stress!
        gat_pc_64 = gat_pc_160 = 0
        for r in test_pool.vs_clips:
            if r["label"] == "laughter":
                continue
            w = load_wav_16k(r["path"])
            vp = vad.frame_probs(w)
            cp, _ = infer_wav_probs(model, w, device)
            gpc_run = _count_barge_run(_eval_gate_flags(vp, cp, gate_per_class, class_hangover_default))
            gat_pc_64 += int(gpc_run >= 2)
            gat_pc_160 += int(gpc_run >= 5)

        sp_gpc64 = sp_gpc160 = 0
        for r in speech_recs:
            w = load_wav_16k(r["path"])
            vp = vad.frame_probs(w)
            cp, _ = infer_wav_probs(model, w, device)
            gpc_run = _count_barge_run(_eval_gate_flags(vp, cp, gate_per_class, class_hangover_default))
            sp_gpc64 += int(gpc_run >= 2)
            sp_gpc160 += int(gpc_run >= 5)

        # NEW Stress Eval: 400 held-out LibriSpeech + AMI test utterances under dark-headset/telephony + unseen OpenRIR-CCBY test rooms!
        from dataset import _apply_bandlimit, _apply_rir
        test_rirs: list[np.ndarray] = []
        trir_dir = data_dir / "rirs_test"
        if (trir_dir / "manifest.json").is_file():
            for entry in json.loads((trir_dir / "manifest.json").read_text()):
                rp = trir_dir / str(entry["rel_path"])
                if rp.is_file():
                    test_rirs.append(load_wav_16k(rp))
        rng_st = random.Random(20261230)
        st_sp_raw64 = st_sp_sc64 = st_sp_pc64 = 0
        for r in speech_recs:
            w = load_wav_16k(r["path"])
            if test_rirs:
                w = _apply_rir(w, rng_st.choice(test_rirs), rng_st)
            w = _apply_bandlimit(w, rng_st, force_dark=True)
            w = w * (10.0 ** (-12.0 / 20.0) / max(_rms(w), 1e-6))
            vp = vad.frame_probs(w)
            cp, _ = infer_wav_probs(model, w, device)
            if _count_barge_run(vp >= 0.50) >= 2:
                st_sp_raw64 += 1
                st_sp_sc64 += int(_count_barge_run(_eval_gate_flags(vp, cp, gate_nonlaugh)) >= 2)
                st_sp_pc64 += int(_count_barge_run(_eval_gate_flags(vp, cp, gate_per_class, class_hangover_default)) >= 2)

        st_vs_raw64 = st_vs_sc64 = st_vs_pc64 = 0
        if test_rirs:
            nl_vs_sub = [r for r in test_pool.vs_clips if r["label"] != "laughter"][::5][:500]
            for r in nl_vs_sub:
                w = _apply_rir(load_wav_16k(r["path"]), rng_st.choice(test_rirs), rng_st)
                vp = vad.frame_probs(w)
                cp, _ = infer_wav_probs(model, w, device)
                if _count_barge_run(vp >= 0.50) >= 2:
                    st_vs_raw64 += 1
                    st_vs_sc64 += int(_count_barge_run(_eval_gate_flags(vp, cp, gate_nonlaugh)) >= 2)
                    st_vs_pc64 += int(_count_barge_run(_eval_gate_flags(vp, cp, gate_per_class, class_hangover_default)) >= 2)

        report["silero_vad_barge_in"] = {
            "calibrated_val_gate_threshold_non_laughter": best_th_nl,
            "calibrated_val_gate_threshold_all7": best_th_all7,
            "calibrated_val_per_class_thresholds": best_class_th,
            "class_hangover_frames": class_hangover_default,
            "matched_pairs": {
                "non_laughter_gate_64ms": _pair(best_th_nl, 64, "allowed", n_nl, raw_nl_64, gat_nl_64, sp_raw64, sp_gnl64),
                "non_laughter_gate_160ms": _pair(best_th_nl, 160, "allowed", n_nl, raw_nl_160, gat_nl_160, sp_raw160, sp_gnl160),
                "non_laughter_per_class_gate_64ms": _pair(best_th_nl, 64, "allowed_per_class_hangover", n_nl, raw_nl_64, gat_pc_64, sp_raw64, sp_gpc64),
                "non_laughter_per_class_gate_160ms": _pair(best_th_nl, 160, "allowed_per_class_hangover", n_nl, raw_nl_160, gat_pc_160, sp_raw160, sp_gpc160),
                "all7_gate_64ms": _pair(best_th_all7, 64, "suppressed", n_all, raw_all_64, gat_all7_64, sp_raw64, sp_gall64),
                "all7_gate_160ms": _pair(best_th_all7, 160, "suppressed", n_all, raw_all_160, gat_all7_160, sp_raw160, sp_gall160),
            },
            "dark_telephony_reverb_stress_64ms": {
                "n_unseen_openrir_test_rirs": len(test_rirs),
                "speech_raw_count": st_sp_raw64,
                "speech_kept_scalar_gate": st_sp_sc64,
                "speech_kept_scalar_pct": round(100.0 * st_sp_sc64 / max(1, st_sp_raw64), 2),
                "speech_kept_per_class_gate": st_sp_pc64,
                "speech_kept_per_class_pct": round(100.0 * st_sp_pc64 / max(1, st_sp_raw64), 2),
                "reverb_nonlaugh_raw_count": st_vs_raw64,
                "reverb_nonlaugh_cut_scalar_pct": round(100.0 * (1.0 - st_vs_sc64 / max(1, st_vs_raw64)), 2) if st_vs_raw64 else None,
                "reverb_nonlaugh_cut_per_class_pct": round(100.0 * (1.0 - st_vs_pc64 / max(1, st_vs_raw64)), 2) if st_vs_raw64 else None,
            },
            "per_class_barge_in": {
                k: {
                    "raw_64ms_pct": round(100.0 * v["vad64"] / max(1, v["n"]), 2),
                    "gated_nonlaugh_64ms_pct": round(100.0 * v["gated_nl_64"] / max(1, v["n"]), 2),
                    "gated_all7_64ms_pct": round(100.0 * v["gated_all7_64"] / max(1, v["n"]), 2),
                    "reduction_nonlaugh_64ms_pct": round(100.0 * (1.0 - v["gated_nl_64"] / max(1, v["vad64"])), 2),
                    "reduction_all7_64ms_pct": round(100.0 * (1.0 - v["gated_all7_64"] / max(1, v["vad64"])), 2),
                }
                for k, v in sorted(by_cls_barge.items())
            },
        }
        print(f"[{tag}] Barge-in matched pairs: {report['silero_vad_barge_in']['matched_pairs']}", flush=True)
        print(f"[{tag}] Dark/Telephony/OpenRIR-test stress: {report['silero_vad_barge_in']['dark_telephony_reverb_stress_64ms']}", flush=True)

    return report


def train_one_run(
    data_dir: Path,
    out_dir: Path,
    tag: str,
    include_vocalsound: bool,
    epochs: int,
    samples_per_epoch: int,
    batch_size: int,
    lr: float,
    workers: int,
    device: torch.device | None = None,
    mps_amp: str = "off",
) -> tuple[VocalCuesNet, dict[str, float], Path]:
    device = device or resolve_device("auto")
    pin = device.type == "cuda"
    print(f"\n========== TRAINING {tag} (include_vocalsound={include_vocalsound}, epochs={epochs}, device={device}) ==========", flush=True)

    train_pool = VocalCuesDataPool(data_dir, split="train", include_vocalsound=include_vocalsound)
    val_pool = VocalCuesDataPool(data_dir, split="val", include_vocalsound=include_vocalsound)
    print(f"[{tag}] train active_classes={[CLASSES[c] for c in train_pool.active_classes]} "
          f"(vs={len(train_pool.vs_clips)}, fsd_pos={len(train_pool.fsd_pos)}, speech={len(train_pool.speech_pool)})", flush=True)

    train_ds = DualSupervisionVocalDataset(train_pool, n_samples=samples_per_epoch, stream_sec=6.0, training=True)
    loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=workers,
        pin_memory=pin,
        drop_last=True,
        persistent_workers=False,
        prefetch_factor=2 if workers > 0 else None,
    )

    cfg = VocalCuesConfig()
    model = VocalCuesNet(cfg).to(device)
    ema_model = copy.deepcopy(model).eval()
    use_amp, amp_dev, amp_dtype, use_scaler = amp_settings(device, mps_amp=mps_amp)
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)
    print(
        f"[{tag}] VocalCuesNet params = {count_parameters(model):,} | amp={use_amp} ({amp_dtype}) "
        f"| scaler={use_scaler} | steps/ep={len(loader)}",
        flush=True,
    )

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=4e-2)
    total_steps = epochs * len(loader)
    warmup_steps = min(len(loader) * 2, total_steps // 8)

    def _lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(max(1, warmup_steps))
        prog = (step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * prog))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, _lr_lambda)

    out_dir.mkdir(parents=True, exist_ok=True)
    val_streams_quick = build_deterministic_eval_streams(val_pool, n_streams=30, stream_sec=12.0, seed=111222)
    best_score = -1.0
    best_ckpt = out_dir / f"{tag}_best.pt"
    history = []
    global_step = 0

    for ep in range(1, epochs + 1):
        train_ds.set_epoch(ep)
        model.train()
        t0 = time.perf_counter()
        loss_sum = 0.0
        n_b = 0

        for batch in loader:
            if device.type == "mps":
                with torch.no_grad():
                    mel_gpu = extract_log_mel_torch(batch["wav"], norm="fixed").to(device)
                    mel_gpu = gpu_augment_mel(mel_gpu)
                batch_gpu = {k: v.to(device) for k, v in batch.items() if k != "wav"}
            else:
                batch_gpu = {k: v.to(device, non_blocking=pin) for k, v in batch.items()}
                with torch.no_grad():
                    mel_gpu = extract_log_mel_torch(batch_gpu["wav"], norm="fixed")
                    mel_gpu = gpu_augment_mel(mel_gpu)
            opt.zero_grad(set_to_none=True)
            ctx = torch.amp.autocast(amp_dev, dtype=amp_dtype) if use_amp else nullcontext()
            with ctx:
                lr_raw, lc, la, le, fn = model.forward_train(mel_gpu, return_extras=True)
                loss, _ = compute_batch_loss(
                    lr_raw, lc, la, batch_gpu,
                    env_logits=le, feat_norm=fn, distill_proj=model.distill_proj,
                )
            if use_scaler:
                scaler.scale(loss).backward()
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.5)
                scaler.step(opt)
                scaler.update()
            else:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.5)
                opt.step()
            sched.step()
            global_step += 1

            # Update EMA weights
            ema_decay = min(0.996, (1.0 + global_step) / (10.0 + global_step))
            with torch.no_grad():
                for pe, pm in zip(ema_model.parameters(), model.parameters()):
                    pe.data.mul_(ema_decay).add_(pm.data, alpha=1.0 - ema_decay)

            loss_sum += float(loss.item())
            n_b += 1
            if ep == 1 and n_b in (25, 100):
                print(f"    [{tag}] ep 01 step {n_b}/{len(loader)} | loss={loss_sum/n_b:.4f} | {time.perf_counter()-t0:.1f}s", flush=True)

        dt = time.perf_counter() - t0
        avg_loss = loss_sum / max(1, n_b)

        # Quick validation check every 2 epochs (and final epoch)
        val_metric = -1.0
        val_info = {}
        if ep % 2 == 0 or ep == epochs:
            ema_model.eval()
            if include_vocalsound and val_pool.vs_clips:
                vp = infer_clips_batched(ema_model, val_pool.vs_clips, device)
                yt = np.array([r["class_idx"] for r in val_pool.vs_clips], dtype=np.int64)
                pl = np.stack([p[1] for p in vp], axis=0)
                vs_acc = float(np.mean(np.argmax(pl[:, :6], axis=1) == yt))
                val_info["vs_val_acc"] = round(100.0 * vs_acc, 2)
                val_metric = vs_acc
            if val_pool.fsd_pos:
                fsd_val_sub = val_pool.fsd_pos + val_pool.fsd_music[:200] + val_pool.fsd_speech[:100]
                fp = infer_clips_batched(ema_model, fsd_val_sub, device)
                plf = np.stack([p[1] for p in fp], axis=0)
                aps = [
                    average_precision(
                        np.array([1.0 if ci in r["classes"] else 0.0 for r in fsd_val_sub], dtype=np.float64),
                        plf[:, ci],
                    )
                    for ci in [0, 1, 2, 4, 6]
                ]
                fsd_map = float(np.mean(aps))
                val_info["fsd_val_5cls_map"] = round(fsd_map, 4)
                val_metric = fsd_map if val_metric < 0 else (0.45 * val_metric + 0.30 * fsd_map)
            if val_streams_quick:
                vyf, vpf = [], []
                for s in val_streams_quick:
                    pf, _ = infer_wav_probs(ema_model, s["wav"], device)
                    T = min(pf.shape[0], s["y_frame"].shape[0])
                    vyf.append(s["y_frame"][:T])
                    vpf.append(pf[:T])
                vyc, vpc = np.concatenate(vyf, axis=0), np.concatenate(vpf, axis=0)
                sf_map = float(np.mean([average_precision(vyc[:, ci], vpc[:, ci]) for ci in val_pool.active_classes]))
                val_info["val_stream_fmap"] = round(sf_map, 4)
                val_metric = (val_metric + 0.25 * sf_map) if val_metric >= 0 else sf_map

            if val_metric > best_score:
                best_score = val_metric
                torch.save({"model": ema_model.state_dict(), "config": cfg.__dict__, "epoch": ep, "val_info": val_info}, best_ckpt)

        rec = {"epoch": ep, "loss": round(avg_loss, 4), "sec": round(dt, 1), "lr": round(opt.param_groups[0]["lr"], 6), **val_info}
        history.append(rec)
        print(f"  [{tag}] ep {ep:02d}/{epochs} | loss={avg_loss:.4f} | {dt:.1f}s | {val_info}", flush=True)

    # Reload best EMA checkpoint and tune thresholds strictly on VAL
    del loader, train_ds, train_pool, val_streams_quick
    gc.collect()
    ckpt = torch.load(best_ckpt, map_location="cpu", weights_only=False)
    ema_model.load_state_dict(ckpt["model"])
    ema_model.to(device).eval()
    thresholds = calibrate_thresholds_on_val(ema_model, val_pool, device)
    ckpt["thresholds"] = thresholds
    ckpt["history"] = history
    torch.save(ckpt, best_ckpt)
    del val_pool, model, opt, sched
    gc.collect()
    clear_device_cache(device)
    return ema_model, thresholds, best_ckpt


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", type=Path, default=Path("/content/vc_data"))
    ap.add_argument("--out-dir", type=Path, default=Path("/content/vc_out"))
    ap.add_argument("--epochs-full", type=int, default=30)
    ap.add_argument("--epochs-zero-sa", type=int, default=22)
    ap.add_argument("--samples-per-epoch", type=int, default=12000)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1.5e-3)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--device", type=str, default="auto")
    ap.add_argument("--mps-amp", type=str, default="off", choices=("off", "bf16", "fp16"))
    ap.add_argument("--skip-zero-sa", action="store_true")
    args = ap.parse_args()

    device = resolve_device(args.device)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Lock Zencastr FP16 head-to-head on held-out commercial-safe FSD50K eval FIRST (then free pool RAM before training!)
    test_pool = VocalCuesDataPool(args.data_dir, split="test", include_vocalsound=True)
    fsd_eval_all = test_pool.fsd_pos + test_pool.fsd_music + test_pool.fsd_speech + test_pool.fsd_env
    zencastr_fsd_eval = run_zencastr_on_fsd50k_eval(args.data_dir, fsd_eval_all)
    del test_pool, fsd_eval_all
    gc.collect()

    # 2. Train vocal-cues-full (VocalSound + ALL commercial-safe FSD50K + AMI + LibriSpeech + teacher distillation)
    full_model, full_th, full_ckpt = train_one_run(
        args.data_dir, args.out_dir, "vocal_cues_full", True,
        args.epochs_full, args.samples_per_epoch, args.batch_size, args.lr, args.workers,
        device=device, mps_amp=args.mps_amp,
    )
    gc.collect()
    clear_device_cache(device)
    full_eval = full_zero_leakage_eval(full_model, args.data_dir, full_th, device, "vocal_cues_full", True)

    # Export ONNX variants (FP32, FP16 < 8 MiB, INT8 < 4 MiB) for full model
    full_onnx_dir = args.out_dir / "onnx_full"
    exported = export_all_variants(full_model.cpu(), full_onnx_dir, prefix="vocal_cues")
    full_eval["onnx_sizes_mib"] = {k: round(p.stat().st_size / (1024 * 1024), 2) for k, p in exported.items()}
    print(f"Exported full ONNX sizes (MiB): {full_eval['onnx_sizes_mib']}", flush=True)
    (args.out_dir / "vocal_cues_full_eval.json").write_text(json.dumps({
        "zencastr_fsd50k_eval_commercial_safe": zencastr_fsd_eval,
        "vocal_cues_full": full_eval,
    }, indent=2))

    # 3. Train zero-SA ablation (strictly FSD50K CC0/CC-BY + AMI + LibriSpeech, zero VocalSound)
    zsa_eval = None
    if not args.skip_zero_sa:
        zsa_model, zsa_th, zsa_ckpt = train_one_run(
            args.data_dir, args.out_dir, "vocal_cues_zero_sa", False,
            args.epochs_zero_sa, int(args.samples_per_epoch * 0.75), args.batch_size, args.lr, args.workers,
            device=device, mps_amp=args.mps_amp,
        )
        zsa_eval = full_zero_leakage_eval(zsa_model, args.data_dir, zsa_th, device, "vocal_cues_zero_sa", False)

    final_report = {
        "zencastr_fsd50k_eval_commercial_safe": zencastr_fsd_eval,
        "vocal_cues_full": full_eval,
        "vocal_cues_zero_sa": zsa_eval,
    }
    (args.out_dir / "eval_results.json").write_text(json.dumps(final_report, indent=2))
    print("\n=== ALL TRAINING & ZERO-LEAKAGE EVAL COMPLETE ===", flush=True)
    print(json.dumps(final_report, indent=2), flush=True)


if __name__ == "__main__":
    main()
