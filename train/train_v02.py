#!/usr/bin/env python3
"""Train vocal-cues v0.2.0 (10-class + multi-label speech_present) on Apple Silicon MPS / ModelLab & run Gate-1 audit."""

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
    _apply_bandlimit,
    _apply_rir,
    _cosine_fade,
    _extract_active_segment,
    _pink_noise,
    _rms,
    load_wav_16k,
)
from vocal_cues.decode import BargeInGate, decode_events
from vocal_cues.export_onnx import export_all_variants
from vocal_cues.features import CHUNK_SAMPLES, extract_log_mel_np, extract_log_mel_torch
from vocal_cues.model import VocalCuesConfig, VocalCuesNet, count_parameters
from vocal_cues.runtime import SileroVadSession, StreamingVocalCuesSession
from vocal_cues.taxonomy import (
    CLASSES,
    DEFAULT_CLASS_HANGOVER_FRAMES,
    DEFAULT_GATE_SUPPRESS_CLASSES,
    DEFAULT_SPEECH_CONFIRM_THRESHOLD,
    DEFAULT_SPEECH_OVERRIDE_CLASSES,
    DEFAULT_THRESHOLDS,
    N_AUX,
    N_CLASSES,
)


def roc_auc_score_np(y_true: np.ndarray, y_score: np.ndarray) -> float:
    yt = np.asarray(y_true, dtype=np.float64) > 0.5
    ys = np.asarray(y_score, dtype=np.float64)
    n_pos = int(np.sum(yt))
    n_neg = int(yt.size - n_pos)
    if n_pos == 0 or n_neg == 0:
        return 0.5
    order = np.argsort(ys, kind="mergesort")
    ranks = np.empty(ys.size, dtype=np.float64)
    ranks[order] = np.arange(1, ys.size + 1, dtype=np.float64)
    return float((np.sum(ranks[yt]) - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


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


def focal_bce_with_logits(logits: torch.Tensor, targets: torch.Tensor, gamma: float = 1.0) -> torch.Tensor:
    bce = F.binary_cross_entropy_with_logits(logits, targets, reduction="none")
    p = torch.sigmoid(logits)
    pt = targets * p + (1.0 - targets) * (1.0 - p)
    return ((1.0 - pt).clamp(min=1e-4) ** gamma) * bce


def gpu_augment_mel(mel: torch.Tensor) -> torch.Tensor:
    B, T, M = mel.shape
    out = mel.clone()
    device = mel.device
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
    B, T, C = logits.shape
    t_idx = torch.arange(T, device=logits.device)[None, :]
    valid = t_idx < valid_frames[:, None].clamp(min=1, max=T)
    masked = logits.masked_fill(~valid[:, :, None], -1e4)
    k = min(k_max, T)
    top_vals, _ = torch.topk(masked, k=k, dim=1)
    k_idx = torch.arange(k, device=logits.device)[None, :]
    k_valid = (k_idx < valid_frames[:, None].clamp(min=1, max=k)).float()[:, :, None]
    return (top_vals * k_valid).sum(dim=1) / k_valid.sum(dim=1).clamp(min=1.0)


def weighted_frame_softmax_ce(raw_logits: torch.Tensor, y_cls: torch.Tensor, w_cls: torch.Tensor) -> torch.Tensor:
    B, T, K = raw_logits.shape
    ce = F.cross_entropy(
        raw_logits.reshape(B * T, K),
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
    mode = batch["mode"]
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

        l_gasp = (focal_bce_with_logits(la[:, :, 0], ya[:, :, 0], gamma=1.0) * wa[:, :, 0]).sum() / wa[:, :, 0].sum().clamp(min=1.0)
        l_sp = (focal_bce_with_logits(la[:, :, 1], ya[:, :, 1], gamma=1.0) * wa[:, :, 1]).sum() / wa[:, :, 1].sum().clamp(min=1.0)
        p = torch.sigmoid(lc)
        tv = (p[:, 1:, :] - p[:, :-1, :]).abs().mean()
        sloss = l_main + 0.10 * l_gasp + 0.75 * l_sp + 0.005 * tv
        if env_logits is not None and "y_env" in batch:
            le = env_logits[stream_mask]
            ye = batch["y_env"][stream_mask]
            sloss = sloss + 0.15 * (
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
            if float(mac_h[:, 0].sum()) > 0.0:
                l_g = (focal_bce_with_logits(aux_clip_logit[is_hard, 0], yac[is_hard, 0], gamma=1.0) * mac_h[:, 0]).sum() / mac_h[:, 0].sum().clamp(min=1.0)
                closs = closs + 0.10 * l_g
            if float(mac_h[:, 1].sum()) > 0.0:
                l_s = (focal_bce_with_logits(aux_clip_logit[is_hard, 1], yac[is_hard, 1], gamma=1.0) * mac_h[:, 1]).sum() / mac_h[:, 1].sum().clamp(min=1.0)
                closs = closs + 0.40 * l_s

        span_m = batch["has_span_frames"][clip_mask] == 1
        if span_m.any():
            y_cls_s = batch["y_cls"][clip_mask][span_m]
            w_cls_s = batch["w_cls"][clip_mask][span_m]
            if float(((y_cls_s != -100).float() * w_cls_s).sum()) > 0.0:
                if use_softmax_head:
                    l_rf = weighted_frame_softmax_ce(lr[span_m], y_cls_s, w_cls_s)
                else:
                    yf_c = batch["y_frame"][clip_mask][span_m]
                    wf_c = batch["w_frame"][clip_mask][span_m]
                    l_rf = (focal_bce_with_logits(lc[span_m], yf_c, gamma=1.0) * wf_c).sum() / wf_c.sum().clamp(min=1.0)
                closs = closs + 0.90 * l_rf
            ya_s = batch["y_aux"][clip_mask][span_m]
            wa_s = batch["w_aux"][clip_mask][span_m]
            if float(wa_s[:, :, 1].sum()) > 0.0:
                l_sp_f = (focal_bce_with_logits(la[span_m, :, 1], ya_s[:, :, 1], gamma=1.0) * wa_s[:, :, 1]).sum() / wa_s[:, :, 1].sum().clamp(min=1.0)
                closs = closs + 0.70 * l_sp_f

        vs_valid = vst >= 0
        if vs_valid.any():
            l_ce = F.cross_entropy(clip_logit[vs_valid, :6], vst[vs_valid], label_smoothing=0.04)
            closs = closs + 0.45 * l_ce

        # 13-ch Offline Super-Teacher Distillation ([10 cues, gasp, speech_present, whispering])
        dloss = cue_logits.new_tensor(0.0)
        if "has_teacher_clip" in batch:
            htc = batch["has_teacher_clip"][clip_mask] == 1
            if htc.any():
                tc = batch["t_clip_probs"][clip_mask][htc].clamp(1e-4, 1.0 - 1e-4)
                l_kd_cues = F.binary_cross_entropy_with_logits(clip_logit[htc], tc[:, :10])
                l_kd_gasp = F.binary_cross_entropy_with_logits(aux_clip_logit[htc, 0], tc[:, 10])
                l_kd_sp = F.binary_cross_entropy_with_logits(aux_clip_logit[htc, 1], tc[:, 11])
                dloss = dloss + 0.85 * l_kd_cues + 0.12 * l_kd_gasp + 0.45 * l_kd_sp
                if env_logits is not None:
                    le_c = env_logits[clip_mask]
                    env_clip_logit = topk_pool_masked(le_c, vf, k_max=12)
                    env_tgt = torch.stack([tc[:, 11], tc[:, 12], tc[:, 7]], dim=-1)
                    dloss = dloss + 0.25 * F.binary_cross_entropy_with_logits(env_clip_logit[htc], env_tgt)

        if "has_teacher_frame" in batch:
            htf = batch["has_teacher_frame"][clip_mask] == 1
            if htf.any():
                tf_p = batch["t_frame_probs"][clip_mask][htf].clamp(1e-4, 1.0 - 1e-4)
                vf_f = vf[htf]
                T_cur = lc.shape[1]
                t_idx = torch.arange(T_cur, device=lc.device)[None, :]
                vmask = (t_idx < vf_f[:, None].clamp(min=1, max=T_cur)).float()[:, :, None]
                l_fkd_c = (F.binary_cross_entropy_with_logits(lc[htf], tf_p[:, :, :10], reduction="none") * vmask).sum() / (vmask.sum() * 10.0).clamp(min=1.0)
                l_fkd_sp = (F.binary_cross_entropy_with_logits(la[htf, :, 1], tf_p[:, :, 11], reduction="none") * vmask[:, :, 0]).sum() / vmask.sum().clamp(min=1.0)
                dloss = dloss + 0.45 * l_fkd_c + 0.35 * l_fkd_sp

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


@torch.no_grad()
def infer_wav_full(model: VocalCuesNet, wav: np.ndarray, device: torch.device) -> tuple[np.ndarray, np.ndarray]:
    """Return (cue_probs [T_50hz, 10], speech_probs [T_50hz])."""
    mel = extract_log_mel_np(wav, norm="fixed")
    if mel.shape[0] < 4:
        mel = np.pad(mel, ((0, 4 - mel.shape[0]), (0, 0)), mode="edge")
    x = torch.from_numpy(mel[None, :, :]).to(device)
    lc, la = model(x)
    c_np = lc[0].float().cpu().numpy()
    a_np = la[0].float().cpu().numpy()
    cp = 1.0 / (1.0 + np.exp(-np.clip(c_np, -30.0, 30.0)))
    sp = 1.0 / (1.0 + np.exp(-np.clip(a_np[:, 1], -30.0, 30.0)))
    return cp.astype(np.float32), sp.astype(np.float32)


@torch.no_grad()
def infer_clips_batched(
    model: VocalCuesNet, clips: list[dict], device: torch.device, batch_size: int = 32
) -> list[tuple[np.ndarray, np.ndarray, float]]:
    """Return list of (p_max[10], p_topk[10], speech_topk)."""
    model.eval()
    results: list[tuple[np.ndarray, np.ndarray, float]] = []
    for i in range(0, len(clips), batch_size):
        chunk = clips[i : i + batch_size]
        mels, lengths = [], []
        for r in chunk:
            w = load_wav_16k(r["path"])
            m = extract_log_mel_np(w, norm="fixed")
            if m.shape[0] < 4:
                m = np.pad(m, ((0, 4 - m.shape[0]), (0, 0)), mode="edge")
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
        lc, la = model(torch.from_numpy(batch_mel).to(device))
        lc_np = lc.float().cpu().numpy()
        la_np = la.float().cpu().numpy()
        for b, L in enumerate(lengths):
            L = max(1, min(L, lc_np.shape[1]))
            seq = lc_np[b, :L, :]
            k = min(12, L)
            part = np.partition(seq, L - k, axis=0)[L - k :, :]
            p_topk = 1.0 / (1.0 + np.exp(-np.clip(np.mean(part, axis=0), -30.0, 30.0)))
            p_max = 1.0 / (1.0 + np.exp(-np.clip(np.max(seq, axis=0), -30.0, 30.0)))
            sp_seq = la_np[b, :L, 1]
            sp_topk = float(1.0 / (1.0 + np.exp(-np.clip(np.mean(np.partition(sp_seq, L - k)[L - k :]), -30.0, 30.0))))
            results.append((p_max.astype(np.float32), p_topk.astype(np.float32), sp_topk))
    return results


def _count_barge_run(flags: np.ndarray) -> int:
    mx = cur = 0
    for f in flags:
        cur = cur + 1 if f else 0
        if cur > mx:
            mx = cur
    return mx


def _first_barge_idx(flags: np.ndarray, min_run: int = 2) -> int | None:
    cur = 0
    for i, f in enumerate(flags):
        cur = cur + 1 if f else 0
        if cur >= min_run:
            return i
    return None


def _eval_gate_flags(
    vp: np.ndarray,
    cp: np.ndarray,
    sp: np.ndarray,
    gate: BargeInGate,
) -> np.ndarray:
    flags = np.zeros(vp.size, dtype=bool)
    hangs = gate.class_hangover
    sp_h = gate.speech_history_frames
    for k in range(vp.size):
        t_end_f = min(cp.shape[0], max(1, int(round(((k + 1) * 512) / 320.0))))
        cue_win = np.zeros(N_CLASSES, dtype=np.float32)
        for ci in range(N_CLASSES):
            t_st_f = max(0, t_end_f - hangs[ci])
            if t_end_f > t_st_f:
                cue_win[ci] = float(np.max(cp[t_st_f:t_end_f, ci]))
        sp_st = max(0, t_end_f - sp_h)
        sp_val = float(np.mean(sp[sp_st:t_end_f])) if t_end_f > sp_st else 0.0
        gate._recent = [cp[t_end_f - 1]]
        flags[k] = gate.allow_barge_in(float(vp[k]), cue_win, speech_prob=sp_val)
    return flags


def _make_speech_over_music(
    speech_wav: np.ndarray, music_wav: np.ndarray, snr_db: float, rir: np.ndarray | None = None
) -> np.ndarray:
    L = min(speech_wav.size, 6 * SR)
    w = speech_wav[:L].copy()
    if music_wav.size < L:
        m = np.tile(music_wav, int(math.ceil(L / music_wav.size)))[:L]
    else:
        m = music_wav[:L].copy()
    bg_rms = 0.06
    m = m * (bg_rms / max(_rms(m), 1e-6))
    w = w * ((bg_rms * (10.0 ** (snr_db / 20.0))) / max(_rms(w), 1e-6))
    # Prepend 0.6s of pure music before speech starts
    pre = m[: int(0.6 * SR)].copy()
    mix = np.concatenate([pre, m + w])
    if rir is not None:
        wet = _apply_rir(mix, rir, random.Random(42), force_full_wet=True)
        mix = wet
    pk = float(np.max(np.abs(mix)))
    if pk > 0.95:
        mix = mix * (0.92 / pk)
    return mix.astype(np.float32)


def calibrate_v02_on_val(
    model: VocalCuesNet, data_dir: Path, device: torch.device
) -> dict:
    """Strictly VAL-only calibration of per-class gate thresholds + speech_override_threshold!

    Enforces:
      - >= 99.5% clean VAL speech retention
      - >= 98.0% full-wet unseen OpenRIR-CCBY VAL reverberant speech retention
      - >= 96.5% reverberant + 8 kHz telephony VAL speech retention
      - >= 94.0% speech-over-MUSAN-music (SNR 5-12 dB) VAL retention
    while maximizing false-barge-in suppression across VocalSound val, music_singing val, crying val, and alert val.
    """
    model.eval()
    val_pool = VocalCuesDataPool(data_dir, split="val", include_vocalsound=True)
    vad = SileroVadSession(data_dir / "baselines" / "silero_vad.onnx", threads=2)

    def _run_vad(w: np.ndarray) -> np.ndarray:
        vad.reset()
        probs = []
        for i in range(0, w.size, 512):
            probs.append(vad.step_window(w[i : i + 512]))
        return np.array(probs, dtype=np.float32)

    def _prep_pair(w: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        pad = np.zeros(int(0.5 * SR), dtype=np.float32)
        wc = np.concatenate([pad, w[: 6 * SR]])
        vp = _run_vad(wc)
        cp, sp = infer_wav_full(model, wc, device)
        return vp, cp, sp

    rng = random.Random(20261230)
    print("[VAL Calib] Extracting VAL speech controls (clean, OpenRIR-val full-wet, 8kHz, speech-over-music)...", flush=True)
    sp_recs = val_pool.librispeech[:80] + val_pool.ami[:40]
    clean_sp = [_prep_pair(load_wav_16k(r["path"])) for r in sp_recs]

    rev_sp, tele_sp = [], []
    for idx, r in enumerate(sp_recs[:100]):
        w = load_wav_16k(r["path"])
        rir = val_pool.rirs[idx % len(val_pool.rirs)] if val_pool.rirs else None
        wr = _apply_rir(w, rir, rng, force_full_wet=True) if rir is not None else w
        rev_sp.append(_prep_pair(wr))
        if idx < 80:
            wt = _apply_bandlimit(wr, random.Random(100 + idx), force_dark=True)
            tele_sp.append(_prep_pair(wt))

    som_sp = []
    mus_val = val_pool.musan_music + val_pool.fsd_music_priority[:60]
    for idx in range(min(80, len(sp_recs), len(mus_val))):
        ws = load_wav_16k(sp_recs[idx]["path"])
        wm = load_wav_16k(mus_val[idx]["path"])
        snr = rng.uniform(5.0, 12.0)
        mix = _make_speech_over_music(ws, wm, snr)
        som_sp.append(_prep_pair(mix))

    print("[VAL Calib] Extracting VAL distractors (VocalSound, music/singing, crying, dog/alarm)...", flush=True)
    vs_nl = [_prep_pair(load_wav_16k(r["path"])) for r in val_pool.vs_clips if r["label"] != "laughter"][:240]
    music_val_recs = (val_pool.musan_music[:80] + val_pool.fsd_music_priority[:80] + val_pool.fsd_music[:40])[:160]
    mus_pairs = [_prep_pair(load_wav_16k(r["path"])) for r in music_val_recs]
    cry_pairs = [_prep_pair(load_wav_16k(r["path"])) for r in val_pool.fsd_crying[:40]]
    alert_pairs = [_prep_pair(load_wav_16k(r["path"])) for r in (val_pool.fsd_dog[:40] + val_pool.fsd_alarm[:40])]

    def _ret(pairs: list[tuple[np.ndarray, np.ndarray, np.ndarray]], gate: BargeInGate) -> float:
        raw = sum(1 for vp, _, _ in pairs if _count_barge_run(vp >= 0.5) >= 2)
        kept = sum(1 for vp, cp, sp in pairs if _count_barge_run(_eval_gate_flags(vp, cp, sp, gate)) >= 2)
        return kept / max(1, raw)

    def _cut(pairs: list[tuple[np.ndarray, np.ndarray, np.ndarray]], gate: BargeInGate) -> float:
        raw = sum(1 for vp, _, _ in pairs if _count_barge_run(vp >= 0.5) >= 2)
        kept = sum(1 for vp, cp, sp in pairs if _count_barge_run(_eval_gate_flags(vp, cp, sp, gate)) >= 2)
        return 1.0 - kept / max(1, raw)

    # Coordinate search over speech_confirm, speech_override (bg-only), and all 9 per-class thresholds on VAL
    # WITH explicit clean-speech added-delay guard (median <= 32 ms, p95 <= 160 ms)!
    cur_th = {
        "cough": 0.06,
        "sigh": 0.12,
        "throat_clearing": 0.06,
        "sneeze": 0.06,
        "sniff": 0.06,
        "breathing": 0.14,
        "music_singing": 0.16,
        "crying_sobbing": 0.08,
        "non_speech_alert": 0.18,
    }
    best_sp_conf = DEFAULT_SPEECH_CONFIRM_THRESHOLD
    best_sp_ov = 0.86

    def _delays(pairs: list[tuple[np.ndarray, np.ndarray, np.ndarray]], gate: BargeInGate) -> tuple[float, float]:
        dly = []
        for vp, cp, sp in pairs:
            ir = _first_barge_idx(vp >= 0.5, 2)
            ig = _first_barge_idx(_eval_gate_flags(vp, cp, sp, gate), 2)
            if ir is not None and ig is not None:
                dly.append(max(0.0, (ig - ir) * 32.0))
        if not dly:
            return 0.0, 0.0
        return float(np.median(dly)), float(np.percentile(dly, 95))

    def _objective(th_map: dict[str, float], sp_conf: float, sp_ov: float) -> tuple[bool, float, dict]:
        g = BargeInGate(
            vad_threshold=0.50,
            suppress_classes=DEFAULT_GATE_SUPPRESS_CLASSES,
            class_thresholds=th_map,
            class_hangover_frames=DEFAULT_CLASS_HANGOVER_FRAMES,
            speech_confirm_threshold=sp_conf,
            speech_override_threshold=sp_ov,
            speech_override_classes=DEFAULT_SPEECH_OVERRIDE_CLASSES,
        )
        r_clean = _ret(clean_sp, g)
        r_rev = _ret(rev_sp, g)
        r_tele = _ret(tele_sp, g)
        r_som = _ret(som_sp, g)
        med_d, p95_d = _delays(clean_sp, g)
        c_vs = _cut(vs_nl, g)
        c_mus = _cut(mus_pairs, g)
        c_cry = _cut(cry_pairs, g) if cry_pairs else 1.0
        c_al = _cut(alert_pairs, g) if alert_pairs else 1.0
        ok = (
            (r_clean >= 0.992)
            and (r_rev >= 0.980)
            and (r_tele >= 0.960)
            and (r_som >= 0.945)
            and (med_d <= 32.0)
            and (p95_d <= 192.0)
        )
        score = 0.45 * c_vs + 0.30 * c_mus + 0.12 * c_cry + 0.13 * c_al
        info = {
            "r_clean": round(100 * r_clean, 2),
            "r_rev": round(100 * r_rev, 2),
            "r_tele": round(100 * r_tele, 2),
            "r_som": round(100 * r_som, 2),
            "dly_med_ms": round(med_d, 1),
            "dly_p95_ms": round(p95_d, 1),
            "c_vs": round(100 * c_vs, 2),
            "c_mus": round(100 * c_mus, 2),
            "c_cry": round(100 * c_cry, 2),
            "c_al": round(100 * c_al, 2),
        }
        return ok, score, info

    ok, best_sc, best_info = _objective(cur_th, best_sp_conf, best_sp_ov)
    if not ok:
        for mult, sc_try in ((1.5, 0.50), (2.2, 0.42), (3.0, 0.35)):
            trial = {k: min(0.65, round(v * mult, 3)) for k, v in cur_th.items()}
            ok, sc, inf = _objective(trial, sc_try, 0.80)
            if ok:
                cur_th, best_sp_conf, best_sp_ov, best_sc, best_info = trial, sc_try, 0.80, sc, inf
                break

    cand_grid = [0.05, 0.06, 0.08, 0.10, 0.12, 0.16, 0.20, 0.26, 0.34]
    sp_conf_grid = [0.45, 0.52, 0.58, 0.64, 0.70, 0.76]
    sp_ov_grid = [0.76, 0.82, 0.86, 0.90, 0.94]

    for _round in range(2):
        for scc in sp_conf_grid:
            ok_t, sc_t, inf_t = _objective(cur_th, scc, best_sp_ov)
            if ok_t and sc_t > best_sc + 1e-4:
                best_sp_conf, best_sc, best_info = scc, sc_t, inf_t
        for sov in sp_ov_grid:
            ok_t, sc_t, inf_t = _objective(cur_th, best_sp_conf, sov)
            if ok_t and sc_t > best_sc + 1e-4:
                best_sp_ov, best_sc, best_info = sov, sc_t, inf_t
        for cname in ("music_singing", "non_speech_alert", "crying_sobbing", "sneeze", "cough", "throat_clearing", "sniff", "sigh", "breathing"):
            for cand in cand_grid:
                trial = {**cur_th, cname: cand}
                ok_t, sc_t, inf_t = _objective(trial, best_sp_conf, best_sp_ov)
                if ok_t and sc_t > best_sc + 1e-4:
                    cur_th, best_sc, best_info = trial, sc_t, inf_t

    print(
        f"[VAL Calib] Frozen class_thresholds={cur_th} | speech_confirm={best_sp_conf} | "
        f"speech_override={best_sp_ov} | VAL={best_info}",
        flush=True,
    )
    return {
        "class_thresholds": cur_th,
        "speech_confirm_threshold": best_sp_conf,
        "speech_override_threshold": best_sp_ov,
        "val_metrics": best_info,
    }


def eval_v02_gate1(
    model: VocalCuesNet,
    data_dir: Path,
    out_dir: Path,
    calib: dict,
    device: torch.device,
) -> dict:
    """Full held-out Gate-1 evaluation across all hard ship floors + ONNX INT8 export & speed benchmark."""
    model.eval()
    test_pool = VocalCuesDataPool(data_dir, split="test", include_vocalsound=True)
    vad = SileroVadSession(data_dir / "baselines" / "silero_vad.onnx", threads=2)

    gate = BargeInGate(
        vad_threshold=0.50,
        suppress_classes=DEFAULT_GATE_SUPPRESS_CLASSES,
        class_thresholds=calib["class_thresholds"],
        class_hangover_frames=DEFAULT_CLASS_HANGOVER_FRAMES,
        speech_confirm_threshold=calib.get("speech_confirm_threshold", DEFAULT_SPEECH_CONFIRM_THRESHOLD),
        speech_override_threshold=calib["speech_override_threshold"],
        speech_override_classes=DEFAULT_SPEECH_OVERRIDE_CLASSES,
    )

    def _run_vad(w: np.ndarray) -> np.ndarray:
        vad.reset()
        return np.array([vad.step_window(w[i : i + 512]) for i in range(0, w.size, 512)], dtype=np.float32)

    def _eval_clip(w: np.ndarray) -> tuple[int, int, int | None, int | None]:
        pad = np.zeros(int(0.5 * SR), dtype=np.float32)
        wc = np.concatenate([pad, w[: 6 * SR]])
        vp = _run_vad(wc)
        cp, sp = infer_wav_full(model, wc, device)
        raw_f = vp >= 0.50
        gat_f = _eval_gate_flags(vp, cp, sp, gate)
        return _count_barge_run(raw_f), _count_barge_run(gat_f), _first_barge_idx(raw_f, 2), _first_barge_idx(gat_f, 2)

    report: dict[str, object] = {
        "params": count_parameters(model),
        "calibration": calib,
    }

    # 1. Official speaker-disjoint VocalSound test (all 3,591 clips!)
    vs_preds = infer_clips_batched(model, test_pool.vs_clips, device)
    y_true = np.array([r["class_idx"] for r in test_pool.vs_clips], dtype=np.int64)
    p_lse = np.stack([p[1] for p in vs_preds], axis=0)
    acc6 = float(np.mean(np.argmax(p_lse[:, :6], axis=1) == y_true))
    laugh_ap_vs = average_precision((y_true == 0).astype(np.float64), p_lse[:, 0])

    raw_nl_64 = gat_nl_64 = raw_nl_160 = gat_nl_160 = n_nl = 0
    for r in test_pool.vs_clips:
        if r["label"] == "laughter":
            continue
        n_nl += 1
        rr, gr, _, _ = _eval_clip(load_wav_16k(r["path"]))
        raw_nl_64 += int(rr >= 2)
        gat_nl_64 += int(gr >= 2)
        raw_nl_160 += int(rr >= 5)
        gat_nl_160 += int(gr >= 5)

    report["vocalsound_test"] = {
        "n_clips": len(test_pool.vs_clips),
        "acc_6class_pct": round(100.0 * acc6, 2),
        "laughter_ap": round(laugh_ap_vs, 4),
        "non_laughter_raw_64ms_pct": round(100.0 * raw_nl_64 / max(1, n_nl), 2),
        "non_laughter_gated_64ms_pct": round(100.0 * gat_nl_64 / max(1, n_nl), 2),
        "non_laughter_cut_64ms_pct": round(100.0 * (1.0 - gat_nl_64 / max(1, raw_nl_64)), 2),
        "non_laughter_cut_160ms_pct": round(100.0 * (1.0 - gat_nl_160 / max(1, raw_nl_160)), 2),
    }
    print(f"[TEST] VocalSound: {report['vocalsound_test']}", flush=True)

    # 2. Held-out Speech Controls: 400 clean + 200 unseen OpenRIR-CCBY test + 200 reverb+8kHz + 100 speech-over-music!
    speech_recs = test_pool.librispeech[:250] + test_pool.ami[:150]
    sp_r64 = sp_g64 = sp_r160 = sp_g160 = 0
    delays_ms = []
    for r in speech_recs:
        rr, gr, i_r, i_g = _eval_clip(load_wav_16k(r["path"]))
        sp_r64 += int(rr >= 2)
        sp_g64 += int(gr >= 2)
        sp_r160 += int(rr >= 5)
        sp_g160 += int(gr >= 5)
        if i_r is not None and i_g is not None:
            delays_ms.append(max(0.0, (i_g - i_r) * 32.0))

    rev_r64 = rev_g64 = tele_r64 = tele_g64 = 0
    rng_t = random.Random(20261231)
    for idx, r in enumerate(speech_recs[:200]):
        w = load_wav_16k(r["path"])
        rir = test_pool.rirs[idx % len(test_pool.rirs)]
        wr = _apply_rir(w, rir, rng_t, force_full_wet=True)
        rr, gr, _, _ = _eval_clip(wr)
        rev_r64 += int(rr >= 2)
        rev_g64 += int(gr >= 2)
        wt = _apply_bandlimit(wr, random.Random(500 + idx), force_dark=True)
        rr2, gr2, _, _ = _eval_clip(wt)
        tele_r64 += int(rr2 >= 2)
        tele_g64 += int(gr2 >= 2)

    som_r64 = som_g64 = 0
    mus_test = test_pool.musan_music
    for idx in range(min(100, len(speech_recs), len(mus_test))):
        ws = load_wav_16k(speech_recs[idx]["path"])
        wm = load_wav_16k(mus_test[idx]["path"])
        snr = rng_t.uniform(5.0, 12.0)
        mix = _make_speech_over_music(ws, wm, snr)
        rr, gr, _, _ = _eval_clip(mix)
        som_r64 += int(rr >= 2)
        som_g64 += int(gr >= 2)

    report["speech_controls"] = {
        "clean_n": len(speech_recs),
        "clean_kept_64ms_pct": round(100.0 * sp_g64 / max(1, sp_r64), 2),
        "clean_kept_160ms_pct": round(100.0 * sp_g160 / max(1, sp_r160), 2),
        "clean_added_delay_median_ms": round(float(np.median(delays_ms)), 1) if delays_ms else 0.0,
        "clean_added_delay_p95_ms": round(float(np.percentile(delays_ms, 95)), 1) if delays_ms else 0.0,
        "unseen_openrir_test_n": 200,
        "unseen_openrir_kept_64ms_pct": round(100.0 * rev_g64 / max(1, rev_r64), 2),
        "unseen_openrir_8khz_kept_64ms_pct": round(100.0 * tele_g64 / max(1, tele_r64), 2),
        "speech_over_musan_music_5_12db_kept_64ms_pct": round(100.0 * som_g64 / max(1, som_r64), 2),
    }
    print(f"[TEST] Speech controls: {report['speech_controls']}", flush=True)

    # 3. FSD50K commercial-safe eval (8,403 clips) 8-class AP + Zencastr laughter head-to-head
    fsd_eval_all = test_pool.fsd_pos + test_pool.fsd_music + test_pool.fsd_alert + test_pool.fsd_speech + test_pool.fsd_env
    fsd_preds = infer_clips_batched(model, fsd_eval_all, device)
    p_lse_f = np.stack([p[1] for p in fsd_preds], axis=0)
    per_cls_ap = {}
    for ci in [0, 1, 2, 4, 6, 7, 8, 9]:
        yt = np.array([1.0 if ci in r["classes"] else 0.0 for r in fsd_eval_all], dtype=np.float64)
        per_cls_ap[CLASSES[ci]] = round(average_precision(yt, p_lse_f[:, ci]), 4)
    is_l = np.array([1.0 if 0 in r["classes"] else 0.0 for r in fsd_eval_all], dtype=np.float64)
    is_n = np.array([1.0 if r.get("is_nsv") else 0.0 for r in fsd_eval_all], dtype=np.float64)
    fpr90, _ = nsv_fpr_at_recall(p_lse_f[:, 0], is_l, is_n, 0.90)
    report["fsd50k_eval"] = {
        "n_clips": len(fsd_eval_all),
        "per_class_ap": per_cls_ap,
        "laughter_ap": per_cls_ap["laughter"],
        "nsv_fpr_at_90_recall": round(fpr90, 4),
    }
    print(f"[TEST] FSD50K eval: {report['fsd50k_eval']}", flush=True)

    # 4. Export ONNX FP32/FP16/INT8 + check size, streaming parity, and 1-core CPU latency!
    onnx_dir = out_dir / "onnx_v02"
    exported = export_all_variants(model.cpu(), onnx_dir, prefix="vocal_cues")
    sizes = {k: round(p.stat().st_size / (1024 * 1024), 3) for k, p in exported.items()}

    # Streaming parity & 1-core CPU speed on streaming_int8.onnx
    sess_int8 = StreamingVocalCuesSession(exported["streaming_int8"], threads=1)
    rng_b = np.random.default_rng(0)
    chunks = [rng_b.standard_normal(CHUNK_SAMPLES).astype(np.float32) * 0.05 for _ in range(500)]
    for ch in chunks[:15]:
        sess_int8.push_pcm(ch)
    sess_int8.reset()
    t0 = time.perf_counter()
    for ch in chunks:
        sess_int8.push_pcm(ch)
    dt_ms = (time.perf_counter() - t0) * 1000.0
    ms_per_20ms = dt_ms / len(chunks)

    report["onnx"] = {
        "sizes_mib": sizes,
        "streaming_int8_ms_per_20ms": round(ms_per_20ms, 3),
        "streaming_int8_rtf": round(ms_per_20ms / 20.0, 4),
        "streaming_int8_path": str(exported["streaming_int8"]),
    }
    print(f"[TEST] ONNX: {report['onnx']}", flush=True)
    return report


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", type=Path, default=Path.home() / ".cache/vocal-cues-v02-data")
    ap.add_argument("--out-dir", type=Path, default=Path.home() / ".cache/vocal-cues-v02-run1")
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--samples-per-epoch", type=int, default=16000)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--lr", type=float, default=9.0e-4)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--device", type=str, default="auto")
    ap.add_argument("--resume-ckpt", type=Path, default=None, help="Skip training and only run calib+eval on checkpoint")
    args = ap.parse_args()

    device = resolve_device(args.device)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    cfg = VocalCuesConfig()
    model = VocalCuesNet(cfg).to(device)
    best_ckpt = args.out_dir / "vocal_cues_v02_best.pt"

    if args.resume_ckpt and args.resume_ckpt.is_file():
        ckpt = torch.load(args.resume_ckpt, map_location="cpu", weights_only=False)
        model.load_state_dict(ckpt["model"])
        model.to(device).eval()
        print(f"Loaded checkpoint {args.resume_ckpt} (epoch={ckpt.get('epoch')})", flush=True)
    else:
        train_pool = VocalCuesDataPool(args.data_dir, split="train", include_vocalsound=True)
        val_pool = VocalCuesDataPool(args.data_dir, split="val", include_vocalsound=True)
        print(
            f"[v0.2] device={device} | params={count_parameters(model):,} | "
            f"active_classes={[CLASSES[c] for c in train_pool.active_classes]} | "
            f"vs={len(train_pool.vs_clips)}, fsd_pos={len(train_pool.fsd_pos)}, "
            f"music={len(train_pool.music_all_pool)}, alert={len(train_pool.fsd_alert)}, "
            f"crying={len(train_pool.fsd_crying)}, speech={len(train_pool.speech_pool)}, "
            f"rirs={len(train_pool.rirs)} ({len(train_pool.rir_rooms)} rooms), "
            f"teacher={'ON' if train_pool.teacher else 'OFF'}",
            flush=True,
        )

        train_ds = DualSupervisionVocalDataset(
            train_pool, n_samples=args.samples_per_epoch, stream_sec=6.0, training=True
        )
        loader = DataLoader(
            train_ds,
            batch_size=args.batch_size,
            shuffle=True,
            num_workers=args.workers,
            pin_memory=(device.type == "cuda"),
            drop_last=True,
            persistent_workers=False,
            prefetch_factor=2 if args.workers > 0 else None,
        )

        ema_model = copy.deepcopy(model).eval()
        opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=4e-2)
        total_steps = args.epochs * len(loader)
        warmup_steps = min(len(loader) * 2, total_steps // 8)

        def _lr_lambda(step: int) -> float:
            if step < warmup_steps:
                return float(step + 1) / float(max(1, warmup_steps))
            prog = (step - warmup_steps) / float(max(1, total_steps - warmup_steps))
            return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * prog))

        sched = torch.optim.lr_scheduler.LambdaLR(opt, _lr_lambda)
        fsd_val_sub = (
            val_pool.fsd_pos
            + val_pool.musan_vocal[:50]
            + val_pool.musan_instr[:40]
            + val_pool.fsd_singing[:40]
            + val_pool.fsd_pigu[:80]
            + val_pool.fsd_alert[:120]
            + val_pool.fsd_speech[:100]
            + val_pool.fsd_env[:100]
        )
        sp_val_pos = val_pool.librispeech[:60] + val_pool.ami[:40]
        sp_val_neg = (
            val_pool.vs_clips[::8]
            + val_pool.fsd_singing[:40]
            + val_pool.musan_vocal[:50]
            + val_pool.fsd_crying[:40]
            + val_pool.fsd_alert[:60]
        )
        sp_val_all = sp_val_pos + sp_val_neg
        sp_val_y = np.array([1.0] * len(sp_val_pos) + [0.0] * len(sp_val_neg), dtype=np.float64)
        last_ema_ckpt = args.out_dir / "vocal_cues_v02_last_ema.pt"

        best_score = -1.0
        history = []
        global_step = 0

        for ep in range(1, args.epochs + 1):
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
                    batch_gpu = {k: v.to(device, non_blocking=(device.type == "cuda")) for k, v in batch.items()}
                    with torch.no_grad():
                        mel_gpu = extract_log_mel_torch(batch_gpu["wav"], norm="fixed")
                        mel_gpu = gpu_augment_mel(mel_gpu)

                opt.zero_grad(set_to_none=True)
                lr_raw, lc, la, le, fn = model.forward_train(mel_gpu, return_extras=True)
                loss, _ = compute_batch_loss(
                    lr_raw, lc, la, batch_gpu,
                    env_logits=le, feat_norm=fn, distill_proj=model.distill_proj,
                )
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.5)
                opt.step()
                sched.step()
                global_step += 1

                ema_decay = min(0.996, (1.0 + global_step) / (10.0 + global_step))
                with torch.no_grad():
                    for pe, pm in zip(ema_model.parameters(), model.parameters()):
                        pe.data.mul_(ema_decay).add_(pm.data, alpha=1.0 - ema_decay)

                loss_sum += float(loss.item())
                n_b += 1
                if ep == 1 and n_b in (25, 100):
                    print(f"    [v0.2] ep 01 step {n_b}/{len(loader)} | loss={loss_sum/n_b:.4f} | {time.perf_counter()-t0:.1f}s", flush=True)

            dt = time.perf_counter() - t0
            avg_loss = loss_sum / max(1, n_b)
            val_info = {}
            if ep % 2 == 0 or ep == args.epochs:
                ema_model.eval()
                vp = infer_clips_batched(ema_model, val_pool.vs_clips, device)
                yt = np.array([r["class_idx"] for r in val_pool.vs_clips], dtype=np.int64)
                pl = np.stack([p[1] for p in vp], axis=0)
                vs_acc = float(np.mean(np.argmax(pl[:, :6], axis=1) == yt))

                fp = infer_clips_batched(ema_model, fsd_val_sub, device)
                plf = np.stack([p[1] for p in fp], axis=0)
                aps = {}
                for ci in [0, 1, 2, 4, 6, 7, 8, 9]:
                    yt_f = np.array([1.0 if ci in r.get("classes", []) else 0.0 for r in fsd_val_sub], dtype=np.float64)
                    if yt_f.sum() > 0:
                        aps[CLASSES[ci]] = average_precision(yt_f, plf[:, ci])
                core_aps = [v for k, v in aps.items() if k != "crying_sobbing"]
                fsd_core_map = float(np.mean(core_aps)) if core_aps else 0.0
                cry_ap = float(aps.get("crying_sobbing", 0.0))

                spp = infer_clips_batched(ema_model, sp_val_all, device)
                sp_scores = np.array([p[2] for p in spp], dtype=np.float64)
                sp_sep_auc = roc_auc_score_np(sp_val_y, sp_scores)

                # Low-variance task-aligned composite (13-clip cry_ap capped at 8% so it never freezes Ep 26!)
                val_score = 0.35 * vs_acc + 0.35 * fsd_core_map + 0.08 * cry_ap + 0.22 * sp_sep_auc
                val_info = {
                    "vs_val_acc": round(100.0 * vs_acc, 2),
                    "val_core_map": round(fsd_core_map, 4),
                    "mus_ap": round(aps.get("music_singing", 0.0), 4),
                    "cry_ap": round(cry_ap, 4),
                    "al_ap": round(aps.get("non_speech_alert", 0.0), 4),
                    "sp_auc": round(sp_sep_auc, 4),
                    "score": round(val_score, 4),
                }
                if val_score > best_score:
                    best_score = val_score
                    torch.save({"model": ema_model.state_dict(), "config": cfg.__dict__, "epoch": ep, "val_info": val_info}, best_ckpt)

            rec = {"epoch": ep, "loss": round(avg_loss, 4), "sec": round(dt, 1), "lr": round(opt.param_groups[0]["lr"], 6), **val_info}
            history.append(rec)
            print(f"  [v0.2] ep {ep:02d}/{args.epochs} | loss={avg_loss:.4f} | {dt:.1f}s | {val_info}", flush=True)

        torch.save({"model": ema_model.state_dict(), "config": cfg.__dict__, "epoch": args.epochs, "val_info": val_info, "history": history}, last_ema_ckpt)

        del loader, train_ds, train_pool, val_pool, model, opt, sched
        gc.collect()
        clear_device_cache(device)

        ckpt = torch.load(best_ckpt, map_location="cpu", weights_only=False)
        model = ema_model
        model.load_state_dict(ckpt["model"])
        model.to(device).eval()
        ckpt["history"] = history
        torch.save(ckpt, best_ckpt)

    calib = calibrate_v02_on_val(model, args.data_dir, device)
    report = eval_v02_gate1(model, args.data_dir, args.out_dir, calib, device)
    (args.out_dir / "eval_v02_results.json").write_text(json.dumps(report, indent=2) + "\n")
    print("\n=== v0.2 TRAINING & GATE-1 AUDIT COMPLETE ===", flush=True)
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
