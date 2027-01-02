#!/usr/bin/env python3
"""Export locked vocal-cues v0.2.0 weights + exact Log-Mel/FFT tables into .vcbin v3 (Q8/FP16) or v4 (Q4).

v3 layout (all sections 64-byte aligned, little-endian, version=3):
  - dtype=1 (Q8_0, ~1.981 MiB): row-major per-row asym-ready Q8 + FP32 stem/norms/heads
  - dtype=2 (FP16, ~3.579 MiB): IEEE-754 FP16 matrices + FP32 stem/norms/heads

v4 layout (all sections 64-byte aligned, little-endian, version=4):
  - dtype=3 (Q4_0, ~845 KiB):
    * MSE-clipped per-row asymmetric 4-bit weights packed in 8-row sequential tiles
      ([out_d/8, in_d//32, 8, 16] + optional 64B tail [8, 8] for in_d % 32 == 16; zero padding)
    * Per-row FP16 scale + FP16 min (unpacked once at vc_weights_init)
    * INT8 SDOT 4-row packed stem conv2/conv3 ([C_out/4, k_dim/16, 4, 16])
    * FP16 non-matrix biases/norms/dw/heads (unpacked once at vc_weights_init)
    * Optional strictly non-test (train/val) closed-form ridge-refit ConvNeXt PW pruning
      (e.g., hidden=[512, 480, 416, 352, 320]) with zero overlap with held-out eval clips
    * Flags bit 0: Q4 block-32 ring cache (~17.6 KiB/stream -> < 20 MiB for 1,000 live calls)
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import struct
import sys
from pathlib import Path

import numpy as np
import torch

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "python"))

from vocal_cues.features import (
    N_FFT,
    N_MELS,
    build_hann_window,
    build_mel_filterbank,
    extract_log_mel_torch,
)
from vocal_cues.model import VocalCuesConfig, VocalCuesNet


def _pad64(buf: bytearray) -> None:
    rem = len(buf) & 63
    if rem:
        buf.extend(b"\x00" * (64 - rem))


def _append_f32(buf: bytearray, arr: np.ndarray) -> None:
    buf.extend(np.ascontiguousarray(arr, dtype="<f4").tobytes())


def _append_f16(buf: bytearray, arr: np.ndarray) -> None:
    buf.extend(np.ascontiguousarray(arr, dtype="<f2").tobytes())


def _append_matrix_v3(buf: bytearray, w: np.ndarray, dtype_code: int) -> None:
    assert w.ndim == 2
    out_d, in_d = w.shape
    assert out_d % 4 == 0 and in_d % 8 == 0, f"Unexpected shape {w.shape}"
    if dtype_code == 1:
        in_pad = ((in_d + 31) // 32) * 32
        sc = np.maximum(np.max(np.abs(w), axis=-1) / 127.0, 1e-12).astype("<f4")
        q = np.clip(np.round(w / sc[:, None]), -127, 127).astype(np.int8)
        row_sum = (np.sum(q.astype(np.float64), axis=-1) * sc.astype(np.float64)).astype("<f4")
        qp = np.pad(q, ((0, 0), (0, in_pad - in_d))) if in_pad > in_d else q
        _pad64(buf)
        buf.extend(np.ascontiguousarray(qp).tobytes())
        _pad64(buf)
        buf.extend(np.ascontiguousarray(sc, dtype="<f4").tobytes())
        _pad64(buf)
        buf.extend(np.ascontiguousarray(row_sum, dtype="<f4").tobytes())
    elif dtype_code == 2:
        _pad64(buf)
        buf.extend(np.ascontiguousarray(w, dtype="<f2").tobytes())
    else:
        raise ValueError(f"Unsupported v3 dtype_code={dtype_code}")


def _quant_q4_row_mse_clip(w: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Per-row asymmetric unsigned 4-bit quantization (0..15) with MSE-optimal range clipping."""
    out_d, in_d = w.shape
    mn0 = w.min(axis=-1, keepdims=True)
    mx0 = w.max(axis=-1, keepdims=True)
    mid = 0.5 * (mn0 + mx0)
    half = 0.5 * (mx0 - mn0)

    best_err = np.full(out_d, np.inf, dtype=np.float64)
    best_q = np.zeros((out_d, in_d), dtype=np.uint8)
    best_sc = np.zeros(out_d, dtype=np.float32)
    best_mn = np.zeros(out_d, dtype=np.float32)

    for alpha in (1.0, 0.96, 0.92, 0.88, 0.84, 0.80, 0.76, 0.72):
        mn = (mid - alpha * half).astype(np.float32)
        mx = (mid + alpha * half).astype(np.float32)
        # Round scale and min through IEEE FP16 so quantization accounts for exact stored FP16 values!
        mn_h = mn.astype("<f2").astype(np.float32)
        sc_h = np.maximum((mx - mn_h) / 15.0, 1e-7).astype("<f2").astype(np.float32)
        sc_safe = np.maximum(sc_h, 1e-7)
        q = np.clip(np.round((w - mn_h) / sc_safe), 0, 15).astype(np.uint8)
        dq = q.astype(np.float32) * sc_h + mn_h
        err = np.sum((dq - w).astype(np.float64) ** 2, axis=-1)
        better = err < best_err
        best_err = np.where(better, err, best_err)
        best_q[better] = q[better]
        best_sc[better] = sc_h[better, 0]
        best_mn[better] = mn_h[better, 0]
    return best_q, best_sc, best_mn


def _pack_q4_8row(q: np.ndarray) -> bytes:
    """Pack uint8 [out_d, in_d] (values 0..15, out_d%8==0, in_d%16==0) into 8-row sequential tiles.

    Each 8-row tile stores:
      - for each full 32-col block: 8 x 16 bytes (low nibble = j, high nibble = j+16)
      - if in_d % 32 == 16: 8 x 8 bytes tail (low nibble = j, high nibble = j+8)
    """
    out_d, in_d = q.shape
    assert out_d % 8 == 0 and in_d % 16 == 0, f"Unexpected Q4 shape {q.shape}"
    n_full = in_d // 32
    has_tail = (in_d % 32) == 16
    chunks: list[bytes] = []
    for r in range(0, out_d, 8):
        tile = q[r : r + 8]
        for b in range(n_full):
            lo = tile[:, b * 32 : b * 32 + 16]
            hi = tile[:, b * 32 + 16 : b * 32 + 32]
            packed = (lo | (hi << 4)).astype(np.uint8)  # [8, 16]
            chunks.append(np.ascontiguousarray(packed).tobytes())
        if has_tail:
            k0 = n_full * 32
            lo = tile[:, k0 : k0 + 8]
            hi = tile[:, k0 + 8 : k0 + 16]
            packed = (lo | (hi << 4)).astype(np.uint8)  # [8, 8]
            chunks.append(np.ascontiguousarray(packed).tobytes())
    return b"".join(chunks)


def _append_matrix_v4_q4(buf: bytearray, w: np.ndarray) -> None:
    q, sc, mn = _quant_q4_row_mse_clip(w)
    packed = _pack_q4_8row(q)
    _pad64(buf)
    buf.extend(packed)
    _pad64(buf)
    _append_f16(buf, sc)
    _pad64(buf)
    _append_f16(buf, mn)


def _pack_conv_q8_4row(w_oc_k: np.ndarray) -> tuple[bytes, np.ndarray]:
    """Quantize Conv1d [C_out, k_dim] to per-row symmetric int8 packed [C_out/4, k_dim/16, 4, 16]."""
    c_out, k_dim = w_oc_k.shape
    assert c_out % 4 == 0 and k_dim % 16 == 0, f"Unexpected conv shape {w_oc_k.shape}"
    sc_h = np.maximum(np.max(np.abs(w_oc_k), axis=-1) / 127.0, 1e-7).astype("<f2")
    sc_f = sc_h.astype(np.float32)
    q = np.clip(np.round(w_oc_k / sc_f[:, None]), -127, 127).astype(np.int8)
    packed = q.reshape(c_out // 4, 4, k_dim // 16, 16).transpose(0, 2, 1, 3)
    return np.ascontiguousarray(packed).tobytes(), sc_h


def _build_frontend_tables() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    hann = build_hann_window().astype("<f4")
    fb = build_mel_filterbank().astype("<f4")
    fft_cos = np.array([math.cos(-2.0 * math.pi * k / N_FFT) for k in range(N_FFT // 2)], dtype="<f4")
    fft_sin = np.array([math.sin(-2.0 * math.pi * k / N_FFT) for k in range(N_FFT // 2)], dtype="<f4")
    fft_bitrev = np.zeros(N_FFT, dtype="<u2")
    for i in range(N_FFT):
        x, r = i, 0
        for _ in range(9):
            r = (r << 1) | (x & 1)
            x >>= 1
        fft_bitrev[i] = r

    mel_start = np.zeros(N_MELS, dtype="<u2")
    mel_end = np.zeros(N_MELS, dtype="<u2")
    mel_packed_list: list[np.ndarray] = []
    for m in range(N_MELS):
        nz = np.nonzero(fb[m])[0]
        if nz.size > 0:
            s, e = int(nz[0]), int(nz[-1]) + 1
            mel_start[m] = s
            mel_end[m] = e
            mel_packed_list.append(fb[m, s:e])
    mel_packed = np.concatenate(mel_packed_list).astype("<f4")
    return hann, fft_cos, fft_sin, fft_bitrev, mel_start, mel_end, mel_packed


def _prune_and_refit_pw_blocks(
    model: VocalCuesNet,
    W: dict[str, np.ndarray],
    block_hidden: list[int],
    cal_data_dir: Path | None,
) -> tuple[list[np.ndarray], list[np.ndarray], list[np.ndarray], list[np.ndarray]]:
    """Optionally slim ConvNeXt PW hidden dims using strictly NON-TEST train/val ridge refitting."""
    pw1_ws: list[np.ndarray] = []
    pw1_bs: list[np.ndarray] = []
    pw2_ws: list[np.ndarray] = []
    pw2_bs: list[np.ndarray] = []

    need_prune = any(h < 520 for h in block_hidden)
    H_cal: list[torch.Tensor] | None = None

    if need_prune and cal_data_dir is not None and cal_data_dir.is_dir():
        import soundfile as sf

        # Strictly NON-TEST train/val manifests only — zero overlap with held-out 5,331-clip eval!
        cal_paths: list[str] = []
        for rel, nmax in (
            ("vocalsound/manifest_val.json", 40),
            ("vocalsound/manifest_train.json", 40),
            ("fsd50k/manifest_val.json", 50),
            ("librispeech/manifest_dev_clean.json", 60),
            ("musan_music/manifest_val.json", 20),
            ("musan_music/manifest_train.json", 20),
            ("ami/manifest_val.json", 30),
        ):
            mp = cal_data_dir / rel
            if mp.is_file():
                rows = json.loads(mp.read_text())
                cal_paths.extend(str(r["path"]) for r in rows[:nmax])

        cal_mels: list[torch.Tensor] = []
        for p in cal_paths:
            if not Path(p).is_file():
                continue
            wav, sr = sf.read(p, dtype="float32")
            if wav.ndim > 1:
                wav = wav.mean(axis=-1)
            if sr != 16000 or wav.size < 3200:
                continue
            mel = extract_log_mel_torch(torch.from_numpy(wav[: int(16000 * 3.5)]), norm="fixed")
            if mel.shape[0] >= 20:
                cal_mels.append(mel.unsqueeze(0))

        if cal_mels:
            H_buf: list[list[torch.Tensor]] = [[] for _ in range(5)]
            hooks = []
            for bi in range(5):
                def _make_hook(idx: int):
                    def _hook(_mod, inp, _out):
                        H_buf[idx].append(inp[0].detach().reshape(-1, 520))
                    return _hook
                hooks.append(model.blocks[bi].pwconv2.register_forward_hook(_make_hook(bi)))
            with torch.no_grad():
                for mel in cal_mels:
                    model(mel)
            for h in hooks:
                h.remove()
            H_cal = [torch.cat(xs, dim=0) for xs in H_buf]
            print(f"Collected {H_cal[0].shape[0]} strictly non-test calibration frames from {len(cal_mels)} clips.")

    for bi in range(5):
        keep = int(block_hidden[bi])
        assert 8 <= keep <= 520 and keep % 8 == 0, f"Invalid block_hidden[{bi}]={keep}"
        w1 = W[f"blocks.{bi}.pwconv1.weight"]
        b1 = W[f"blocks.{bi}.pwconv1.bias"]
        gamma = W[f"blocks.{bi}.gamma"]
        w2_fused = W[f"blocks.{bi}.pwconv2.weight"] * gamma[:, None]
        b2_fused = W[f"blocks.{bi}.pwconv2.bias"] * gamma

        if keep == 520:
            pw1_ws.append(w1)
            pw1_bs.append(b1)
            pw2_ws.append(w2_fused)
            pw2_bs.append(b2_fused)
            continue

        if H_cal is not None:
            H = H_cal[bi]  # [N, 520]
            w2_t = torch.from_numpy(w2_fused)
            b2_t = torch.from_numpy(b2_fused)
            rms = torch.sqrt((H * H).mean(dim=0))
            score = rms * w2_t.norm(dim=0)
            keep_idx = torch.sort(torch.argsort(score, descending=True)[:keep]).values
            Y_target = H @ w2_t.T + b2_t[None, :]
            Hk = H[:, keep_idx]
            X = torch.cat([Hk, torch.ones((Hk.shape[0], 1))], dim=1)
            XtX = X.T @ X
            XtX[:-1, :-1] += 1e-2 * torch.eye(keep)
            sol = torch.linalg.solve(XtX, X.T @ Y_target)
            keep_np = keep_idx.numpy()
            pw1_ws.append(np.ascontiguousarray(w1[keep_np], dtype=np.float32))
            pw1_bs.append(np.ascontiguousarray(b1[keep_np], dtype=np.float32))
            pw2_ws.append(np.ascontiguousarray(sol[:-1, :].T.numpy(), dtype=np.float32))
            pw2_bs.append(np.ascontiguousarray(sol[-1, :].numpy(), dtype=np.float32))
        else:
            score = np.linalg.norm(w1, axis=1) * np.linalg.norm(w2_fused, axis=0)
            keep_np = np.sort(np.argsort(-score)[:keep])
            pw1_ws.append(np.ascontiguousarray(w1[keep_np], dtype=np.float32))
            pw1_bs.append(np.ascontiguousarray(b1[keep_np], dtype=np.float32))
            pw2_ws.append(np.ascontiguousarray(w2_fused[:, keep_np], dtype=np.float32))
            pw2_bs.append(np.ascontiguousarray(b2_fused, dtype=np.float32))

    return pw1_ws, pw1_bs, pw2_ws, pw2_bs


def export_vcbin(
    ckpt_path: Path,
    out_path: Path,
    dtype: str = "q8",
    *,
    block_hidden: list[int] | None = None,
    cal_data_dir: Path | None = None,
    q4_ring: bool = True,
    q8_gru: bool = False,
    q8_proj: bool = False,
) -> None:
    if dtype not in ("q8", "fp16", "q4", "q4q8"):
        raise ValueError(f"Unsupported dtype={dtype!r}; expected 'q4', 'q4q8', 'q8', or 'fp16'")
    if dtype == "q4q8":
        q8_gru = True
        q8_proj = True

    raw = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
    sd_raw = raw["model"] if isinstance(raw, dict) and "model" in raw else raw
    model = VocalCuesNet(VocalCuesConfig()).eval()
    model.load_state_dict(sd_raw, strict=True)
    W = {k: v.detach().cpu().numpy().astype(np.float32) for k, v in model.state_dict().items()}

    hann, fft_cos, fft_sin, fft_bitrev, mel_start, mel_end, mel_packed = _build_frontend_tables()
    buf = bytearray(64)

    # Section 1: Frontend tables (always exact FP32 + u16)
    _pad64(buf)
    _append_f32(buf, hann)
    _append_f32(buf, fft_cos)
    _append_f32(buf, fft_sin)
    buf.extend(fft_bitrev.tobytes())
    buf.extend(mel_start.tobytes())
    buf.extend(mel_end.tobytes())
    _append_f32(buf, mel_packed)

    if dtype in ("q8", "fp16"):
        dtype_code = 1 if dtype == "q8" else 2
        _pad64(buf)
        _append_f32(buf, W["stem.conv1.weight"])
        _append_f32(buf, W["stem.conv1.bias"])
        _append_f32(buf, W["stem.gn1.weight"])
        _append_f32(buf, W["stem.gn1.bias"])
        c2_lc = np.transpose(W["stem.conv2.weight"], (0, 2, 1)).reshape(12, 4, 96).transpose(0, 2, 1)
        _append_f32(buf, c2_lc)
        _append_f32(buf, W["stem.conv2.bias"])
        _append_f32(buf, W["stem.gn2.weight"])
        _append_f32(buf, W["stem.gn2.bias"])
        c3_lc = np.transpose(W["stem.conv3.weight"], (0, 2, 1)).reshape(16, 4, 144).transpose(0, 2, 1)
        _append_f32(buf, c3_lc)
        _append_f32(buf, W["stem.conv3.bias"])
        _append_f32(buf, W["stem.gn3.weight"])
        _append_f32(buf, W["stem.gn3.bias"])
        proj_lc = W["stem.proj.weight"].reshape(208, 64, 10).transpose(0, 2, 1).reshape(208, 640)
        _append_matrix_v3(buf, proj_lc, dtype_code)
        _pad64(buf)
        _append_f32(buf, W["stem.proj.bias"])
        _append_f32(buf, W["stem.out_norm.weight"])
        _append_f32(buf, W["stem.out_norm.bias"])

        for bi in range(5):
            _pad64(buf)
            dw_t = np.ascontiguousarray(W[f"blocks.{bi}.dwconv.weight"][:, 0, :].T, dtype="<f4")
            _append_f32(buf, dw_t)
            _append_f32(buf, W[f"blocks.{bi}.dwconv.bias"])
            _append_f32(buf, W[f"blocks.{bi}.norm.weight"])
            _append_f32(buf, W[f"blocks.{bi}.norm.bias"])
            _append_matrix_v3(buf, W[f"blocks.{bi}.pwconv1.weight"], dtype_code)
            _pad64(buf)
            _append_f32(buf, W[f"blocks.{bi}.pwconv1.bias"])
            gamma = W[f"blocks.{bi}.gamma"]
            pw2_w = W[f"blocks.{bi}.pwconv2.weight"] * gamma[:, None]
            pw2_b = W[f"blocks.{bi}.pwconv2.bias"] * gamma
            _append_matrix_v3(buf, pw2_w, dtype_code)
            _pad64(buf)
            _append_f32(buf, pw2_b)

        for li in range(2):
            _append_matrix_v3(buf, W[f"gru.weight_ih_l{li}"], dtype_code)
            _append_matrix_v3(buf, W[f"gru.weight_hh_l{li}"], dtype_code)
            _pad64(buf)
            _append_f32(buf, W[f"gru.bias_ih_l{li}"])
            _append_f32(buf, W[f"gru.bias_hh_l{li}"])

        _pad64(buf)
        _append_f32(buf, W["out_norm.weight"])
        _append_f32(buf, W["out_norm.bias"])
        _append_f32(buf, W["cue_head.weight"])
        _append_f32(buf, W["cue_head.bias"])
        _append_f32(buf, W["aux_head.weight"])
        _append_f32(buf, W["aux_head.bias"])
        _pad64(buf)

        header = struct.pack(
            "<4sIIIIIIIIIIIIIII",
            b"VC02", 3, dtype_code, 0,
            208, 520, 224, 2, 5, 2, 10, 2,
            int(mel_packed.size), len(buf), 0, 0,
        )
        buf[0:64] = header
    else:
        # v4 compact Q4_0: 8-row Q4 matrices, Q8 stem conv2/3, FP16 non-matrix, per-block hidden
        hid = list(block_hidden) if block_hidden is not None else [512, 480, 416, 352, 320]
        assert len(hid) == 5 and all(8 <= h <= 520 and h % 16 == 0 for h in hid), f"Invalid hidden={hid}"
        pw1_ws, pw1_bs, pw2_ws, pw2_bs = _prune_and_refit_pw_blocks(model, W, hid, cal_data_dir)

        # Section 2: Stem (conv1 FP16, conv2/conv3 Q8 4-row packed, proj Q4 8-row)
        _pad64(buf)
        _append_f16(buf, W["stem.conv1.weight"])
        _append_f16(buf, W["stem.conv1.bias"])
        _append_f16(buf, W["stem.gn1.weight"])
        _append_f16(buf, W["stem.gn1.bias"])

        c2_oc_k = np.transpose(W["stem.conv2.weight"], (0, 2, 1)).reshape(48, 96)
        c2_q, c2_sc = _pack_conv_q8_4row(c2_oc_k)
        _pad64(buf)
        buf.extend(c2_q)
        _pad64(buf)
        _append_f16(buf, c2_sc)
        _append_f16(buf, W["stem.conv2.bias"])
        _append_f16(buf, W["stem.gn2.weight"])
        _append_f16(buf, W["stem.gn2.bias"])

        c3_oc_k = np.transpose(W["stem.conv3.weight"], (0, 2, 1)).reshape(64, 144)
        c3_q, c3_sc = _pack_conv_q8_4row(c3_oc_k)
        _pad64(buf)
        buf.extend(c3_q)
        _pad64(buf)
        _append_f16(buf, c3_sc)
        _append_f16(buf, W["stem.conv3.bias"])
        _append_f16(buf, W["stem.gn3.weight"])
        _append_f16(buf, W["stem.gn3.bias"])

        proj_lc = W["stem.proj.weight"].reshape(208, 64, 10).transpose(0, 2, 1).reshape(208, 640)
        if q8_proj:
            _append_matrix_v3(buf, proj_lc, 1)
        else:
            _append_matrix_v4_q4(buf, proj_lc)
        _pad64(buf)
        _append_f16(buf, W["stem.proj.bias"])
        _append_f16(buf, W["stem.out_norm.weight"])
        _append_f16(buf, W["stem.out_norm.bias"])

        # Section 3: 5 ConvNeXt blocks with per-block hidden widths
        for bi in range(5):
            _pad64(buf)
            dw_t = np.ascontiguousarray(W[f"blocks.{bi}.dwconv.weight"][:, 0, :].T, dtype=np.float32)
            _append_f16(buf, dw_t)
            _append_f16(buf, W[f"blocks.{bi}.dwconv.bias"])
            _append_f16(buf, W[f"blocks.{bi}.norm.weight"])
            _append_f16(buf, W[f"blocks.{bi}.norm.bias"])
            _append_matrix_v4_q4(buf, pw1_ws[bi])
            _pad64(buf)
            _append_f16(buf, pw1_bs[bi])
            _append_matrix_v4_q4(buf, pw2_ws[bi])
            _pad64(buf)
            _append_f16(buf, pw2_bs[bi])

        # Section 4: 2-layer UniGRU
        for li in range(2):
            if q8_gru:
                _append_matrix_v3(buf, W[f"gru.weight_ih_l{li}"], 1)
                _append_matrix_v3(buf, W[f"gru.weight_hh_l{li}"], 1)
            else:
                _append_matrix_v4_q4(buf, W[f"gru.weight_ih_l{li}"])
                _append_matrix_v4_q4(buf, W[f"gru.weight_hh_l{li}"])
            _pad64(buf)
            _append_f16(buf, W[f"gru.bias_ih_l{li}"])
            _append_f16(buf, W[f"gru.bias_hh_l{li}"])

        # Section 5: Output LayerNorm + Heads (FP16)
        _pad64(buf)
        _append_f16(buf, W["out_norm.weight"])
        _append_f16(buf, W["out_norm.bias"])
        _append_f16(buf, W["cue_head.weight"])
        _append_f16(buf, W["cue_head.bias"])
        _append_f16(buf, W["aux_head.weight"])
        _append_f16(buf, W["aux_head.bias"])
        _pad64(buf)

        flags = (1 if q4_ring else 0) | 2 | 4 | (8 if q8_gru else 0) | (16 if q8_proj else 0)
        packed_h03 = (
            ((hid[0] // 8) & 0xFF)
            | (((hid[1] // 8) & 0xFF) << 8)
            | (((hid[2] // 8) & 0xFF) << 16)
            | (((hid[3] // 8) & 0xFF) << 24)
        )
        packed_h4 = (hid[4] // 8) & 0xFF
        header = struct.pack(
            "<4sIIIIIIIIIIIIIII",
            b"VC02", 4, 3, flags,
            208, max(hid), 224, 2, 5, 2, 10, 2,
            int(mel_packed.size), len(buf), packed_h03, packed_h4,
        )
        buf[0:64] = header

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_bytes(buf)
    sha = hashlib.sha256(buf).hexdigest()[:16]
    ver = 4 if dtype in ("q4", "q4q8") else 3
    print(f"Exported {out_path.name}: {len(buf)/1024:.2f} KiB ({len(buf)/1024/1024:.3f} MiB, {len(buf)} B) dtype={dtype} v{ver} sha256={sha}")


def main() -> None:
    ap = argparse.ArgumentParser()
    env_ckpt = os.environ.get("VOCAL_CUES_CKPT")
    ap.add_argument("--ckpt", type=Path, default=Path(env_ckpt) if env_ckpt else None, required=env_ckpt is None)
    ap.add_argument("--out-dir", type=Path, default=REPO / "native/weights")
    ap.add_argument("--dtypes", default="q4,q4q8,q8,fp16", help="Comma-separated list: q4,q4q8,q8,fp16")
    ap.add_argument("--hidden", default=None, help="Per-block PW hidden dims override (default: 512,480,416,352,320 for q4; 512,464,384,256,192 for q4q8 <=1.15 MiB)")
    ap.add_argument("--cal-data-dir", type=Path, default=Path.home() / ".cache/vocal-cues-v02-data")
    ap.add_argument("--q8-ring", action="store_true", help="Use Q8 ring cache instead of Q4 ring for q4 exports (q4q8 always uses Q8 ring)")
    args = ap.parse_args()

    hid_override = [int(x.strip()) for x in args.hidden.split(",")] if args.hidden else None
    for dt in [d.strip().lower() for d in args.dtypes.split(",") if d.strip()]:
        if dt == "q4":
            export_vcbin(
                args.ckpt,
                args.out_dir / "vocal_cues_v02_q4.vcbin",
                dtype="q4",
                block_hidden=hid_override or [512, 480, 416, 352, 320],
                cal_data_dir=args.cal_data_dir,
                q4_ring=not args.q8_ring,
            )
        elif dt == "q4q8":
            export_vcbin(
                args.ckpt,
                args.out_dir / "vocal_cues_v02_q4q8.vcbin",
                dtype="q4q8",
                block_hidden=hid_override or [512, 464, 384, 256, 192],
                cal_data_dir=args.cal_data_dir,
                q4_ring=False,
            )
        elif dt == "q8":
            export_vcbin(args.ckpt, args.out_dir / "vocal_cues_v02_q8.vcbin", dtype="q8")
        elif dt == "fp16":
            export_vcbin(args.ckpt, args.out_dir / "vocal_cues_v02_fp16.vcbin", dtype="fp16")


if __name__ == "__main__":
    main()
