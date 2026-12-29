"""Lightweight PCM normalization and 16 kHz mono resampling (zero scipy dependency)."""

from __future__ import annotations

import numpy as np

from vocal_cues.features import SAMPLE_RATE


def pcm_to_float32_16k(
    pcm: bytes | bytearray | memoryview | np.ndarray,
    sample_rate: int = SAMPLE_RATE,
    num_channels: int = 1,
) -> np.ndarray:
    """Convert raw int16 PCM bytes or int16/float32 array at any rate/channels to 16 kHz mono float32."""
    if isinstance(pcm, (bytes, bytearray, memoryview)):
        raw = np.frombuffer(pcm, dtype="<i2")
        x = raw.astype(np.float32) * (1.0 / 32768.0)
    else:
        arr = np.asarray(pcm)
        if arr.dtype == np.int16:
            x = arr.astype(np.float32) * (1.0 / 32768.0)
        else:
            x = arr.astype(np.float32, copy=False)

    if x.size == 0:
        return np.zeros(0, dtype=np.float32)

    if x.ndim == 2:
        x = x.mean(axis=-1, dtype=np.float32)
    elif num_channels > 1:
        n = (x.size // num_channels) * num_channels
        x = x[:n].reshape(-1, num_channels).mean(axis=1, dtype=np.float32)
    else:
        x = x.reshape(-1)

    sr = int(sample_rate)
    if sr == SAMPLE_RATE or sr <= 0:
        return np.clip(np.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0), -1.0, 1.0).astype(np.float32)

    # Exact fast anti-aliased decimation for common WebRTC integer multiples (48 kHz, 32 kHz)
    if sr % SAMPLE_RATE == 0:
        factor = sr // SAMPLE_RATE
        n = (x.size // factor) * factor
        if n == 0:
            return np.zeros(0, dtype=np.float32)
        return x[:n].reshape(-1, factor).mean(axis=1, dtype=np.float32)

    # Pure-NumPy linear resampling for 8 kHz / 24 kHz / 44.1 kHz / arbitrary rates
    out_len = max(1, int(round(x.size * (SAMPLE_RATE / float(sr)))))
    if x.size == 1:
        return np.full(out_len, float(x[0]), dtype=np.float32)
    pos = np.linspace(0.0, x.size - 1, out_len, dtype=np.float32)
    return np.interp(pos, np.arange(x.size, dtype=np.float32), x).astype(np.float32)
