"""Streaming FireRedVAD (Stream-VAD, Apache-2.0) session and vocal-cues causal barge-in companion."""

from __future__ import annotations

import os
import struct
import threading
from collections import OrderedDict, deque
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from vocal_cues.integrations._audio import pcm_to_float32_16k, pcm_to_native_16k
from vocal_cues.integrations._backend import (
    BackendMode,
    create_companion_gate,
    prewarm_companion_backend,
    resolve_companion_backend,
)
from vocal_cues.taxonomy import (
    DEFAULT_CLASS_HANGOVER_FRAMES,
    DEFAULT_GATE_SUPPRESS_CLASSES,
    DEFAULT_SPEECH_CONFIRM_THRESHOLD,
    DEFAULT_SPEECH_OVERRIDE_CLASSES,
    DEFAULT_SPEECH_OVERRIDE_THRESHOLD,
    DEFAULT_VAD_THRESHOLD,
)

__all__ = [
    "FireRedGateFrame",
    "FireRedVadSession",
    "VocalCuesFireRedVAD",
    "clear_firered_session_cache",
    "get_shared_firered_session",
    "parse_kaldi_cmvn",
]

SAMPLE_RATE: int = 16000
FRAME_LENGTH_SAMPLES: int = 400  # 25 ms @ 16 kHz
FRAME_SHIFT_SAMPLES: int = 160  # 10 ms @ 16 kHz
FRAME_HOP_S: float = 0.010

_MAX_SESSION_CACHE = 8
_SESSION_LOCK = threading.Lock()
_SESSION_CACHE: OrderedDict[tuple[str, int, int, int], Any] = OrderedDict()


def parse_kaldi_cmvn(cmvn_path: str | Path) -> tuple[Any, Any]:
    """Parse Kaldi binary (DM/FM) or text CMVN stats file into `(neg_mean, inv_stddev)` float32 arrays."""
    import numpy as np

    raw = Path(cmvn_path).read_bytes()
    if raw.startswith(b"\x00B"):
        tok_end = raw.index(b" ", 2)
        mat_type = raw[2:tok_end].decode("ascii")
        pos = tok_end + 1
        if raw[pos] != 4:
            raise ValueError(
                f"Unsupported Kaldi integer header byte {raw[pos]} in {cmvn_path}"
            )
        rows = struct.unpack_from("<i", raw, pos + 1)[0]
        pos += 5
        if raw[pos] != 4:
            raise ValueError(
                f"Unsupported Kaldi integer header byte {raw[pos]} in {cmvn_path}"
            )
        cols = struct.unpack_from("<i", raw, pos + 1)[0]
        pos += 5
        if mat_type == "DM":
            dt = np.float64
        elif mat_type == "FM":
            dt = np.float32
        else:
            raise ValueError(
                f"Unsupported Kaldi binary matrix type {mat_type!r} in {cmvn_path}; expected 'DM' or 'FM'."
            )
        mat = np.frombuffer(raw, dtype=dt, count=rows * cols, offset=pos).reshape(
            rows, cols
        )
    else:
        text = raw.decode("utf-8").replace("[", "").replace("]", "").strip()
        lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
        mat = np.array(
            [[float(tok) for tok in ln.split()] for ln in lines], dtype=np.float64
        )

    if mat.ndim != 2 or mat.shape[0] != 2 or mat.shape[1] < 2:
        raise ValueError(f"Invalid CMVN matrix shape {mat.shape} in {cmvn_path}")
    count = float(mat[0, -1])
    if count < 1.0:
        raise ValueError(f"Invalid CMVN frame count {count} in {cmvn_path}")
    means = mat[0, :-1].astype(np.float64) / count
    variances = np.maximum(
        mat[1, :-1].astype(np.float64) / count - means * means, 1e-20
    )
    neg_mean = (-means).astype(np.float32)
    inv_stddev = (1.0 / np.sqrt(variances)).astype(np.float32)
    return neg_mean, inv_stddev


def _load_onnx_session(model_path: Path, threads: int) -> Any:
    import onnxruntime as ort

    opts = ort.SessionOptions()
    opts.intra_op_num_threads = max(1, int(threads))
    opts.inter_op_num_threads = 1
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    return ort.InferenceSession(
        str(model_path), opts, providers=["CPUExecutionProvider"]
    )


def get_shared_firered_session(
    model_path: str | Path,
    *,
    threads: int = 1,
    share_session: bool = True,
) -> Any:
    """Return a thread-safe mtime-keyed ONNX Runtime InferenceSession for FireRedVAD."""
    resolved = Path(model_path).resolve()
    if not share_session:
        return _load_onnx_session(resolved, threads)
    st = resolved.stat()
    key = (str(resolved), max(1, int(threads)), st.st_mtime_ns, st.st_size)
    with _SESSION_LOCK:
        sess = _SESSION_CACHE.get(key)
        if sess is not None:
            _SESSION_CACHE.move_to_end(key)
            return sess
        sess = _load_onnx_session(resolved, threads)
        _SESSION_CACHE[key] = sess
        _SESSION_CACHE.move_to_end(key)
        while len(_SESSION_CACHE) > _MAX_SESSION_CACHE:
            _SESSION_CACHE.popitem(last=False)
        return sess


def clear_firered_session_cache() -> None:
    """Clear pooled FireRedVAD ONNX Runtime sessions."""
    with _SESSION_LOCK:
        _SESSION_CACHE.clear()


def resolve_default_firered_model(explicit: str | Path | None = None) -> Path:
    """Locate `fire_red_vad.onnx` or `fireredvad_stream_vad_with_cache.onnx` from explicit path or env."""
    if explicit is not None:
        p = Path(explicit)
        if not p.is_file():
            raise FileNotFoundError(f"FireRedVAD ONNX model not found: {p}")
        return p
    env_p = os.environ.get("FIRERED_VAD_ONNX")
    if env_p:
        p = Path(env_p)
        if p.is_file():
            return p
    for cand in (
        Path.cwd() / "fire_red_vad.onnx",
        Path.cwd() / "fireredvad_stream_vad_with_cache.onnx",
        Path.home() / ".cache" / "fireredvad" / "fire_red_vad.onnx",
    ):
        if cand.is_file():
            return cand
    raise FileNotFoundError(
        "Could not locate FireRedVAD ONNX model; pass model_path explicitly or set FIRERED_VAD_ONNX."
    )


class FireRedVadSession:
    """O(1)-RAM streaming FireRedVAD (Stream-VAD) session over ONNX Runtime + kaldi-native-fbank.

    Supports both the self-contained `fire_red_vad.onnx` (embedded CMVN metadata) and the
    upstream `fireredvad_stream_vad_with_cache.onnx` + `cmvn.ark` pair with bit-exact parity.
    """

    SAMPLE_RATE: int = SAMPLE_RATE
    FRAME_LENGTH_SAMPLES: int = FRAME_LENGTH_SAMPLES
    FRAME_SHIFT_SAMPLES: int = FRAME_SHIFT_SAMPLES

    def __init__(
        self,
        model_path: str | Path | None = None,
        *,
        cmvn_path: str | Path | None = None,
        threads: int = 1,
        share_session: bool = True,
        smooth_window_size: int = 1,
    ) -> None:
        import kaldi_native_fbank as knf
        import numpy as np

        self.model_path = resolve_default_firered_model(model_path)
        self.sess = get_shared_firered_session(
            self.model_path, threads=threads, share_session=share_session
        )
        meta = self.sess.get_modelmeta().custom_metadata_map or {}

        self._num_caches = int(meta.get("num_caches", 8))
        self._cache_channels = int(meta.get("cache_channels", 128))
        self._cache_length = int(meta.get("cache_length", 19))
        self._feat_dim = int(meta.get("feat_dim", 80))

        if cmvn_path is not None:
            self._neg_mean, self._inv_stddev = parse_kaldi_cmvn(cmvn_path)
        elif "neg_mean" in meta and "inv_stddev" in meta:
            self._neg_mean = np.array(
                [float(x) for x in meta["neg_mean"].split(",")], dtype=np.float32
            )
            self._inv_stddev = np.array(
                [float(x) for x in meta["inv_stddev"].split(",")], dtype=np.float32
            )
        else:
            sibling = self.model_path.parent / "cmvn.ark"
            if sibling.is_file():
                self._neg_mean, self._inv_stddev = parse_kaldi_cmvn(sibling)
            else:
                raise ValueError(
                    f"Model {self.model_path} has no embedded CMVN metadata and no sibling cmvn.ark; "
                    "pass cmvn_path explicitly."
                )

        if (
            self._neg_mean.size != self._feat_dim
            or self._inv_stddev.size != self._feat_dim
        ):
            raise ValueError(
                f"CMVN dim ({self._neg_mean.size}) does not match feat_dim ({self._feat_dim})."
            )

        self._in_feat = self.sess.get_inputs()[0].name
        self._in_cache = self.sess.get_inputs()[1].name
        self._out_prob = self.sess.get_outputs()[0].name
        self._out_cache = self.sess.get_outputs()[1].name
        self._smooth_window_size = max(1, int(smooth_window_size))

        fopts = knf.FbankOptions()
        fopts.frame_opts.samp_freq = float(SAMPLE_RATE)
        fopts.frame_opts.frame_length_ms = 25.0
        fopts.frame_opts.frame_shift_ms = 10.0
        fopts.frame_opts.dither = 0.0
        fopts.frame_opts.snip_edges = True
        fopts.mel_opts.num_bins = self._feat_dim
        self._fbank_opts = fopts
        self._knf = knf
        self._np = np
        self.reset()

    def reset(self) -> None:
        self._fbank = self._knf.OnlineFbank(self._fbank_opts)
        self._fbank_cursor = 0
        self._cache = self._np.zeros(
            (self._num_caches, 1, self._cache_channels, self._cache_length),
            dtype=self._np.float32,
        )
        self._smooth_buf: deque[float] = deque(maxlen=self._smooth_window_size)
        self._frames_emitted = 0

    def _run_frame(self, feat_80: Any) -> float:
        np = self._np
        norm = ((feat_80 + self._neg_mean) * self._inv_stddev).astype(
            np.float32, copy=False
        )
        prob, out_cache = self.sess.run(
            [self._out_prob, self._out_cache],
            {
                self._in_feat: norm.reshape(1, 1, self._feat_dim),
                self._in_cache: self._cache,
            },
        )
        if out_cache.shape[-1] > self._cache_length:
            out_cache = np.ascontiguousarray(out_cache[:, :, :, -self._cache_length :])
        self._cache = out_cache
        raw_p = float(prob.reshape(-1)[0])
        self._frames_emitted += 1
        if self._smooth_window_size <= 1:
            return raw_p
        self._smooth_buf.append(raw_p)
        return float(sum(self._smooth_buf) / len(self._smooth_buf))

    def push_pcm(
        self,
        pcm: bytes | bytearray | memoryview | Any,
        *,
        sample_rate: int = SAMPLE_RATE,
        num_channels: int = 1,
    ) -> list[float]:
        """Push arbitrary-length PCM and return one speech probability per newly ready 10 ms frame."""
        wav = pcm_to_float32_16k(
            pcm, sample_rate=sample_rate, num_channels=num_channels
        )
        if wav.size == 0:
            return []
        self._fbank.accept_waveform(SAMPLE_RATE, (wav * 32768.0).tolist())
        n_ready = int(self._fbank.num_frames_ready)
        n_new = n_ready - self._fbank_cursor
        if n_new <= 0:
            return []
        feats = [
            self._fbank.get_frame(self._fbank_cursor + i).copy() for i in range(n_new)
        ]
        self._fbank_cursor = n_ready
        self._fbank.pop(n_new)
        return [self._run_frame(f) for f in feats]

    def step_10ms(self, pcm_160: Any) -> float | None:
        """Push one 10 ms (160-sample @ 16 kHz) chunk; returns None during initial 25 ms warmup."""
        probs = self.push_pcm(pcm_160)
        return probs[-1] if probs else None

    def detect_probs(self, wav_16k: Any) -> Any:
        """Reset and run streaming inference over a complete 16 kHz mono waveform."""
        self.reset()
        probs = self.push_pcm(wav_16k)
        return self._np.array(probs, dtype=self._np.float32)


@dataclass(frozen=True)
class FireRedGateFrame:
    frame_idx: int
    time_s: float
    vad_prob: float
    raw_active: bool
    allow_barge_in: bool
    suppressing_class: str | None
    suppressing_prob: float
    speech_prob: float | None


class VocalCuesFireRedVAD:
    """Strictly causal companion pairing FireRedVAD (10 ms hop) with vocal-cues zero-ORT C99 gate.

    Supports either a `FireRedVadSession` (ONNX Runtime, zero PyTorch) or an upstream
    `fireredvad.FireRedStreamVad` instance via `firered_vad=...`.
    """

    def __init__(
        self,
        firered_model_path: str | Path | None = None,
        *,
        firered_vad: Any | None = None,
        cmvn_path: str | Path | None = None,
        vocal_cues_model_path: str | Path | None = None,
        backend: BackendMode = "auto",
        vad_threshold: float = DEFAULT_VAD_THRESHOLD,
        smooth_window_size: int = 1,
        cue_suppress_threshold: float | None = None,
        suppress_classes: tuple[str, ...] = DEFAULT_GATE_SUPPRESS_CLASSES,
        history_frames: int = 6,
        class_thresholds: dict[str, float] | None = None,
        class_hangover_frames: dict[str, int] | None = DEFAULT_CLASS_HANGOVER_FRAMES,
        speech_confirm_threshold: float | None = DEFAULT_SPEECH_CONFIRM_THRESHOLD,
        speech_override_threshold: float | None = DEFAULT_SPEECH_OVERRIDE_THRESHOLD,
        speech_override_classes: tuple[str, ...] = DEFAULT_SPEECH_OVERRIDE_CLASSES,
        share_session: bool = True,
        firered_threads: int = 1,
    ) -> None:
        if firered_vad is not None:
            self.firered = firered_vad
            self._is_upstream_torch = hasattr(
                firered_vad, "detect_frame"
            ) and not hasattr(firered_vad, "push_pcm")
        else:
            self.firered = FireRedVadSession(
                firered_model_path,
                cmvn_path=cmvn_path,
                threads=firered_threads,
                share_session=share_session,
                smooth_window_size=smooth_window_size,
            )
            self._is_upstream_torch = False

        kind, resolved_vc = resolve_companion_backend(
            vocal_cues_model_path, backend=backend
        )
        self.backend: str = kind
        self._is_native = kind == "native"
        self.vocal_cues_model_path = resolved_vc
        prewarm_companion_backend(kind, resolved_vc, share_session=share_session)
        self.companion = create_companion_gate(
            kind,
            resolved_vc,
            vad_threshold=vad_threshold,
            cue_suppress_threshold=cue_suppress_threshold,
            suppress_classes=suppress_classes,
            history_frames=history_frames,
            class_thresholds=class_thresholds,
            class_hangover_frames=class_hangover_frames,
            speech_confirm_threshold=speech_confirm_threshold,
            speech_override_threshold=speech_override_threshold,
            speech_override_classes=speech_override_classes,
            share_session=share_session,
        )
        self.vad_threshold = float(vad_threshold)
        self._frame_idx = 0
        self._torch_carry: Any = None
        self._fr_buf: Any = None
        self._vc_buf: Any = None
        self._vc_samples_fed = 0

    def reset(self) -> None:
        self.firered.reset()
        self.companion.reset()
        self._frame_idx = 0
        self._torch_carry = None
        self._fr_buf = None
        self._vc_buf = None
        self._vc_samples_fed = 0

    def _step_firered_slice(self, slice_16k: Any) -> list[float]:
        if not self._is_upstream_torch:
            return self.firered.push_pcm(slice_16k)
        import numpy as np

        i16 = np.clip(np.round(slice_16k * 32768.0), -32768, 32767).astype(np.int16)
        buf = (
            i16
            if self._torch_carry is None
            else np.concatenate([self._torch_carry, i16])
        )
        if buf.size < FRAME_LENGTH_SAMPLES:
            self._torch_carry = buf
            return []
        n_frames = 1 + (buf.size - FRAME_LENGTH_SAMPLES) // FRAME_SHIFT_SAMPLES
        probs: list[float] = []
        for idx in range(n_frames):
            seg = buf[
                idx * FRAME_SHIFT_SAMPLES : idx * FRAME_SHIFT_SAMPLES
                + FRAME_LENGTH_SAMPLES
            ]
            res = self.firered.detect_frame(seg)
            probs.append(float(res.smoothed_prob))
        consumed = n_frames * FRAME_SHIFT_SAMPLES
        self._torch_carry = buf[consumed:].copy()
        return probs

    def _advance_companion_to(self, end_samp: int) -> None:
        """Feed completed 320-sample chunks strictly up to `end_samp` (zero future peek)."""
        if self._vc_buf is None or self._vc_buf.size == 0:
            return
        target_chunks = max(0, (end_samp - self._vc_samples_fed) // 320)
        avail_chunks = int(self._vc_buf.size) // 320
        n_feed = min(target_chunks, avail_chunks)
        if n_feed <= 0:
            return
        for i in range(n_feed):
            chunk = self._vc_buf[i * 320 : (i + 1) * 320]
            if self._is_native:
                vc_in, _ = pcm_to_native_16k(
                    chunk, sample_rate=SAMPLE_RATE, num_channels=1
                )
                self.companion.push_audio(vc_in)
            else:
                self.companion.push_audio(chunk)
        consumed = n_feed * 320
        self._vc_samples_fed += consumed
        rem = self._vc_buf[consumed:]
        self._vc_buf = rem.copy() if rem.size else None

    def push_pcm(
        self,
        pcm: bytes | bytearray | memoryview | Any,
        *,
        sample_rate: int = SAMPLE_RATE,
        num_channels: int = 1,
    ) -> list[FireRedGateFrame]:
        """Process audio strictly causally in stream-aligned 10 ms / 20 ms steps (chunk-size invariant)."""
        import numpy as np

        wav = pcm_to_float32_16k(
            pcm, sample_rate=sample_rate, num_channels=num_channels
        )
        if wav.size == 0:
            return []

        self._fr_buf = (
            wav if self._fr_buf is None else np.concatenate([self._fr_buf, wav])
        )
        self._vc_buf = (
            wav if self._vc_buf is None else np.concatenate([self._vc_buf, wav])
        )

        out: list[FireRedGateFrame] = []
        n_hops = int(self._fr_buf.size) // FRAME_SHIFT_SAMPLES
        if n_hops <= 0:
            return out

        for h in range(n_hops):
            sub = self._fr_buf[h * FRAME_SHIFT_SAMPLES : (h + 1) * FRAME_SHIFT_SAMPLES]
            probs = self._step_firered_slice(sub)
            for vp in probs:
                frame_end_samp = (
                    self._frame_idx * FRAME_SHIFT_SAMPLES + FRAME_LENGTH_SAMPLES
                )
                self._advance_companion_to(frame_end_samp)
                eff = self.companion.gate.effective_probs()
                sp = self.companion.gate.effective_speech_prob()
                sup_cls, sup_prob = self.companion.gate.suppressing_cue(
                    eff, speech_prob=sp
                )
                raw_active = vp >= self.vad_threshold
                allow = bool(raw_active and (sup_cls is None))
                t_s = round(frame_end_samp / float(SAMPLE_RATE), 4)
                out.append(
                    FireRedGateFrame(
                        frame_idx=self._frame_idx,
                        time_s=t_s,
                        vad_prob=float(vp),
                        raw_active=raw_active,
                        allow_barge_in=allow,
                        suppressing_class=sup_cls if raw_active and not allow else None,
                        suppressing_prob=float(sup_prob)
                        if raw_active and not allow
                        else 0.0,
                        speech_prob=sp,
                    )
                )
                self._frame_idx += 1

        rem_fr = self._fr_buf[n_hops * FRAME_SHIFT_SAMPLES :]
        self._fr_buf = rem_fr.copy() if rem_fr.size else None
        return out
