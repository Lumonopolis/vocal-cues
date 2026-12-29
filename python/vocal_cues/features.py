"""Shared causal 16 kHz -> 80-bin Log-Mel frontend (NumPy, PyTorch, and chunked streaming)."""

from __future__ import annotations

import math
from typing import Literal

import numpy as np

SAMPLE_RATE: int = 16000
N_FFT: int = 512
WIN_LENGTH: int = 400       # 25 ms @ 16 kHz
HOP_LENGTH: int = 160       # 10 ms @ 16 kHz (100 Hz mel -> 2x stem stride = 50 Hz / 20 ms output)
CHUNK_SAMPLES: int = 320    # 20 ms @ 16 kHz (2 mel frames = 1 output frame)
N_MELS: int = 80
F_MIN: float = 64.0
F_MAX: float = 7800.0
LOG_EPS: float = 1e-6
CAUSAL_LEFT_PAD: int = WIN_LENGTH - HOP_LENGTH  # 240 samples

DEFAULT_MEL_MEAN: float = -6.0
DEFAULT_MEL_STD: float = 4.0

NormMode = Literal["fixed", "none"]

_MEL_FB_CACHE: np.ndarray | None = None
_HANN_WIN_CACHE: np.ndarray | None = None


def _hz_to_mel_slaney(hz: np.ndarray | float) -> np.ndarray | float:
    f_sp = 200.0 / 3.0
    min_log_hz = 1000.0
    min_log_mel = min_log_hz / f_sp
    logstep = math.log(6.4) / 27.0
    hz_arr = np.asarray(hz, dtype=np.float64)
    mels = hz_arr / f_sp
    log_mask = hz_arr >= min_log_hz
    mels = np.where(log_mask, min_log_mel + np.log(np.maximum(hz_arr, min_log_hz) / min_log_hz) / logstep, mels)
    return float(mels) if np.ndim(hz) == 0 else mels


def _mel_to_hz_slaney(mels: np.ndarray | float) -> np.ndarray | float:
    f_sp = 200.0 / 3.0
    min_log_hz = 1000.0
    min_log_mel = min_log_hz / f_sp
    logstep = math.log(6.4) / 27.0
    mel_arr = np.asarray(mels, dtype=np.float64)
    hz = mel_arr * f_sp
    log_mask = mel_arr >= min_log_mel
    hz = np.where(log_mask, min_log_hz * np.exp(logstep * (mel_arr - min_log_mel)), hz)
    return float(hz) if np.ndim(mels) == 0 else hz


def build_mel_filterbank(
    sample_rate: int = SAMPLE_RATE,
    n_fft: int = N_FFT,
    n_mels: int = N_MELS,
    f_min: float = F_MIN,
    f_max: float = F_MAX,
) -> np.ndarray:
    global _MEL_FB_CACHE
    if (
        _MEL_FB_CACHE is not None
        and sample_rate == SAMPLE_RATE
        and n_fft == N_FFT
        and n_mels == N_MELS
        and f_min == F_MIN
        and f_max == F_MAX
    ):
        return _MEL_FB_CACHE
    n_freqs = n_fft // 2 + 1
    fft_freqs = np.linspace(0.0, sample_rate / 2.0, n_freqs, dtype=np.float64)
    mel_points = np.linspace(_hz_to_mel_slaney(f_min), _hz_to_mel_slaney(f_max), n_mels + 2, dtype=np.float64)
    hz_points = _mel_to_hz_slaney(mel_points)
    f_diff = np.diff(hz_points)
    ramps = hz_points[:, None] - fft_freqs[None, :]
    fb = np.zeros((n_mels, n_freqs), dtype=np.float64)
    for i in range(n_mels):
        lower = -ramps[i] / f_diff[i]
        upper = ramps[i + 2] / f_diff[i + 1]
        enorm = 2.0 / (hz_points[i + 2] - hz_points[i])
        fb[i] = np.maximum(0.0, np.minimum(lower, upper)) * enorm
    out = fb.astype(np.float32)
    if sample_rate == SAMPLE_RATE and n_fft == N_FFT and n_mels == N_MELS and f_min == F_MIN and f_max == F_MAX:
        _MEL_FB_CACHE = out
    return out


def build_hann_window(win_length: int = WIN_LENGTH) -> np.ndarray:
    global _HANN_WIN_CACHE
    if _HANN_WIN_CACHE is not None and win_length == WIN_LENGTH:
        return _HANN_WIN_CACHE
    n = np.arange(win_length, dtype=np.float64)
    out = (0.5 - 0.5 * np.cos(2.0 * np.pi * n / win_length)).astype(np.float32)
    if win_length == WIN_LENGTH:
        _HANN_WIN_CACHE = out
    return out


def extract_log_mel_np(audio: np.ndarray, norm: NormMode = "fixed") -> np.ndarray:
    """Strictly causal [T_10ms, 80] Log-Mel spectrogram from 16 kHz mono float32 waveform."""
    wav = np.nan_to_num(np.asarray(audio, dtype=np.float32).reshape(-1), nan=0.0, posinf=0.0, neginf=0.0)
    if wav.size == 0:
        return np.zeros((0, N_MELS), dtype=np.float32)
    padded = np.pad(wav, (CAUSAL_LEFT_PAD, 0), mode="constant")
    if padded.shape[0] < WIN_LENGTH:
        return np.zeros((0, N_MELS), dtype=np.float32)
    n_frames = 1 + (padded.shape[0] - WIN_LENGTH) // HOP_LENGTH
    stride = padded.strides[0]
    frames = np.lib.stride_tricks.as_strided(
        padded, shape=(n_frames, WIN_LENGTH), strides=(HOP_LENGTH * stride, stride)
    ).copy()
    frames *= build_hann_window()[None, :]
    spec = np.fft.rfft(frames, n=N_FFT, axis=-1)
    power = (spec.real * spec.real + spec.imag * spec.imag).astype(np.float32)
    mel = power @ build_mel_filterbank().T
    log_mel = np.log(np.maximum(mel, 0.0) + LOG_EPS).astype(np.float32)
    if norm == "fixed":
        return ((log_mel - DEFAULT_MEL_MEAN) / DEFAULT_MEL_STD).astype(np.float32)
    return log_mel


def extract_log_mel_torch(audio, norm: NormMode = "fixed"):
    """Bit-matched PyTorch causal [B, T_10ms, 80] or [T_10ms, 80] Log-Mel spectrogram."""
    import torch
    import torch.nn.functional as F

    squeeze_batch = audio.ndim == 1
    wav = audio.unsqueeze(0) if squeeze_batch else audio
    wav = wav.to(dtype=torch.float32)
    device = wav.device
    padded = F.pad(wav, (CAUSAL_LEFT_PAD, 0))
    if padded.shape[-1] < WIN_LENGTH:
        empty = torch.zeros((wav.shape[0], 0, N_MELS), dtype=torch.float32, device=device)
        return empty.squeeze(0) if squeeze_batch else empty
    frames = padded.unfold(dimension=-1, size=WIN_LENGTH, step=HOP_LENGTH)
    window = torch.from_numpy(build_hann_window()).to(device=device, dtype=torch.float32)
    frames = (frames * window.view(1, 1, WIN_LENGTH)).contiguous()
    spec = torch.fft.rfft(frames, n=N_FFT, dim=-1)
    power = spec.real.square() + spec.imag.square()
    mel_fb = torch.from_numpy(build_mel_filterbank()).to(device=device, dtype=torch.float32)
    mel = torch.matmul(power, mel_fb.t())
    log_mel = torch.log(torch.clamp(mel, min=0.0) + LOG_EPS)
    if norm == "fixed":
        log_mel = (log_mel - DEFAULT_MEL_MEAN) / DEFAULT_MEL_STD
    return log_mel.squeeze(0) if squeeze_batch else log_mel


class StreamingMelExtractor:
    """Bit-exact causal chunk-by-chunk 16 kHz -> 80-bin Log-Mel extractor (320 samples -> 2 frames)."""

    def __init__(self, norm: NormMode = "fixed") -> None:
        self.norm: NormMode = norm
        self.window = build_hann_window()
        self.mel_fb = build_mel_filterbank()
        self.reset()

    def reset(self) -> None:
        self._buf = np.zeros(CAUSAL_LEFT_PAD, dtype=np.float32)

    def push(self, pcm_chunk: np.ndarray) -> np.ndarray:
        wav = np.nan_to_num(np.asarray(pcm_chunk, dtype=np.float32).reshape(-1), nan=0.0, posinf=0.0, neginf=0.0)
        if wav.size == 0:
            return np.zeros((0, N_MELS), dtype=np.float32)
        combined = np.concatenate([self._buf, wav])
        if combined.size < WIN_LENGTH:
            self._buf = combined
            return np.zeros((0, N_MELS), dtype=np.float32)
        n_frames = 1 + (combined.size - WIN_LENGTH) // HOP_LENGTH
        stride = combined.strides[0]
        frames = np.lib.stride_tricks.as_strided(
            combined, shape=(n_frames, WIN_LENGTH), strides=(HOP_LENGTH * stride, stride)
        ).copy()
        self._buf = combined[n_frames * HOP_LENGTH :].copy()
        frames *= self.window[None, :]
        spec = np.fft.rfft(frames, n=N_FFT, axis=-1)
        power = (spec.real * spec.real + spec.imag * spec.imag).astype(np.float32)
        mel = power @ self.mel_fb.T
        log_mel = np.log(np.maximum(mel, 0.0) + LOG_EPS).astype(np.float32)
        if self.norm == "fixed":
            return ((log_mel - DEFAULT_MEL_MEAN) / DEFAULT_MEL_STD).astype(np.float32)
        return log_mel
