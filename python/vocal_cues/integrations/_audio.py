"""Lightweight PCM normalization and 16 kHz mono resampling (zero scipy/numpy required for native 16 kHz)."""

from __future__ import annotations

import array
import math
import sys
from typing import Any

SAMPLE_RATE: int = 16000


def _decode_i16_to_floats_stdlib(pcm: bytes | bytearray | memoryview) -> array.array:
    if isinstance(pcm, memoryview):
        raw_bytes = pcm.tobytes() if not pcm.c_contiguous else memoryview(pcm).cast("B").tobytes()
    else:
        raw_bytes = bytes(pcm)
    n_bytes = (len(raw_bytes) // 2) * 2
    if n_bytes == 0:
        return array.array("f")
    arr = array.array("h")
    arr.frombytes(raw_bytes[:n_bytes])
    if sys.byteorder != "little":
        arr.byteswap()
    sc = 1.0 / 32768.0
    return array.array("f", (v * sc for v in arr))


def _resample_stdlib(xs: array.array, sample_rate: int, num_channels: int) -> array.array:
    n = len(xs)
    if n == 0:
        return array.array("f")
    if num_channels > 1:
        frames = n // num_channels
        inv_c = 1.0 / num_channels
        xs = array.array(
            "f",
            (sum(xs[i * num_channels : (i + 1) * num_channels]) * inv_c for i in range(frames)),
        )
        n = len(xs)
    sr = int(sample_rate)
    if sr == SAMPLE_RATE or sr <= 0:
        return array.array("f", (0.0 if not math.isfinite(v) else max(-1.0, min(1.0, v)) for v in xs))
    if sr % SAMPLE_RATE == 0:
        factor = sr // SAMPLE_RATE
        m = n // factor
        if m == 0:
            return array.array("f")
        inv_f = 1.0 / factor
        return array.array("f", (sum(xs[i * factor : (i + 1) * factor]) * inv_f for i in range(m)))
    out_len = max(1, round(n * (SAMPLE_RATE / float(sr))))
    if n == 1:
        return array.array("f", [xs[0]] * out_len)
    scale = (n - 1) / float(max(1, out_len - 1))
    out = array.array("f", [0.0]) * out_len
    for i in range(out_len):
        p = i * scale
        lo = int(p)
        hi = min(n - 1, lo + 1)
        frac = p - lo
        out[i] = xs[lo] * (1.0 - frac) + xs[hi] * frac
    return out


def _memview_little_or_native_fmt(mv: memoryview) -> str | None:
    fmt = mv.format or "B"
    if fmt.startswith((">", "!")):
        return None
    return fmt.lstrip("<=@")


def pcm_to_native_16k(
    pcm: Any,
    sample_rate: int = SAMPLE_RATE,
    num_channels: int = 1,
) -> tuple[Any, int]:
    """Zero-copy fast path for 16 kHz mono PCM buffers; falls back to resampler only when needed.

    Returns `(buffer, n_samples_16k)` directly consumable by `vocal_cues._native.Stream`.
    """
    sr = int(sample_rate)
    ch = int(num_channels)
    if (sr == SAMPLE_RATE or sr <= 0) and ch == 1:
        if isinstance(pcm, (bytes, bytearray)):
            return pcm, len(pcm) // 2
        if isinstance(pcm, memoryview):
            fmt = _memview_little_or_native_fmt(pcm)
            if fmt is not None:
                if pcm.ndim == 1 and fmt in ("f", "h", "d"):
                    buf = pcm if pcm.c_contiguous else array.array(fmt, pcm)
                    return buf, len(pcm)
                if fmt in ("B", "b", "c"):
                    buf = pcm if pcm.c_contiguous else pcm.tobytes()
                    return buf, pcm.nbytes // 2
        if isinstance(pcm, array.array) and pcm.typecode in ("f", "h", "d"):
            return pcm, len(pcm)
        if hasattr(pcm, "ndim") and hasattr(pcm, "dtype") and hasattr(pcm, "size"):
            dt_str = str(pcm.dtype)
            if (
                pcm.ndim == 1
                and dt_str in ("float32", "int16", "float64")
                and getattr(getattr(pcm, "flags", None), "c_contiguous", False)
            ):
                return pcm, int(pcm.size)

    try:
        arr = pcm_to_float32_16k(pcm, sample_rate=sr, num_channels=ch)
        return arr, int(arr.size)
    except ModuleNotFoundError:
        if isinstance(pcm, memoryview):
            fmt = (pcm.format or "B").lstrip("<=>!@")
            if fmt in ("f", "d"):
                xs = array.array("f", (float(v) for v in pcm))
            elif fmt == "h":
                sc = 1.0 / 32768.0
                xs = array.array("f", (float(v) * sc for v in pcm))
            else:
                xs = _decode_i16_to_floats_stdlib(pcm)
        elif isinstance(pcm, (bytes, bytearray)):
            xs = _decode_i16_to_floats_stdlib(pcm)
        elif isinstance(pcm, array.array):
            xs = array.array("f", (v / 32768.0 for v in pcm)) if pcm.typecode == "h" else array.array("f", pcm)
        else:
            xs = array.array("f", (float(v) for v in pcm))
        out = _resample_stdlib(xs, sr, ch)
        return out, len(out)


def pcm_rms(pcm: Any) -> float:
    """Compute float32-normalized RMS of a 16 kHz PCM buffer without requiring NumPy."""
    if hasattr(pcm, "size") and hasattr(pcm, "dtype"):
        if int(pcm.size) == 0:
            return 0.0
        import numpy as np

        arr = np.asarray(pcm)
        f = arr.astype(np.float32) * (1.0 / 32768.0) if arr.dtype == np.int16 else arr.astype(np.float32, copy=False)
        return float(np.sqrt(np.mean(f * f, dtype=np.float64)))
    if isinstance(pcm, memoryview):
        fmt = (pcm.format or "B").lstrip("<=>!@")
        if fmt in ("f", "d"):
            xs: Any = pcm
        elif fmt == "h":
            sc = 1.0 / 32768.0
            xs = array.array("f", (float(v) * sc for v in pcm))
        else:
            xs = _decode_i16_to_floats_stdlib(pcm)
    elif isinstance(pcm, (bytes, bytearray)):
        xs = _decode_i16_to_floats_stdlib(pcm)
    elif isinstance(pcm, array.array) and pcm.typecode == "h":
        sc = 1.0 / 32768.0
        xs = array.array("f", (v * sc for v in pcm))
    else:
        xs = pcm
    n = len(xs)
    if n == 0:
        return 0.0
    return math.sqrt(sum(float(v) * float(v) for v in xs) / n)


def pcm_to_float32_16k(
    pcm: bytes | bytearray | memoryview | Any,
    sample_rate: int = SAMPLE_RATE,
    num_channels: int = 1,
) -> Any:
    """Convert raw int16 PCM bytes or int16/float32 array at any rate/channels to 16 kHz mono float32."""
    import numpy as np

    if isinstance(pcm, (bytes, bytearray)):
        n_even = (len(pcm) // 2) * 2
        raw = np.frombuffer(pcm[:n_even], dtype="<i2")
        x = raw.astype(np.float32) * (1.0 / 32768.0)
    elif isinstance(pcm, memoryview):
        fmt = (pcm.format or "B").lstrip("<=>!@")
        if fmt in ("B", "b", "c"):
            b = pcm if pcm.c_contiguous else pcm.tobytes()
            n_even = (len(b) // 2) * 2
            x = np.frombuffer(b[:n_even], dtype="<i2").astype(np.float32) * (1.0 / 32768.0)
        elif fmt == "h":
            x = np.asarray(pcm, dtype=np.float32) * (1.0 / 32768.0)
        else:
            x = np.asarray(pcm, dtype=np.float32)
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

    if sr % SAMPLE_RATE == 0:
        factor = sr // SAMPLE_RATE
        n = (x.size // factor) * factor
        if n == 0:
            return np.zeros(0, dtype=np.float32)
        return x[:n].reshape(-1, factor).mean(axis=1, dtype=np.float32)

    out_len = max(1, round(x.size * (SAMPLE_RATE / float(sr))))
    if x.size == 1:
        return np.full(out_len, float(x[0]), dtype=np.float32)
    pos = np.linspace(0.0, x.size - 1, out_len, dtype=np.float32)
    return np.interp(pos, np.arange(x.size, dtype=np.float32), x).astype(np.float32)
