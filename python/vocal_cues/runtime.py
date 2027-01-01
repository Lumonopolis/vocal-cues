"""Zero-PyTorch ONNX Runtime streaming and batch inference for vocal-cues."""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass
import os
from pathlib import Path
import threading
from typing import Any

import numpy as np
import onnxruntime as ort

from vocal_cues.decode import BargeInGate, FRAME_HOP_S, VocalCueEvent, decode_events
from vocal_cues.features import CHUNK_SAMPLES, SAMPLE_RATE, StreamingMelExtractor, extract_log_mel_np
from vocal_cues.taxonomy import (
    CLASSES,
    DEFAULT_GATE_SUPPRESS_CLASSES,
    DEFAULT_GATE_THRESHOLD,
    DEFAULT_SILENCE_RESET_FRAMES,
    DEFAULT_SILENCE_RESET_RMS,
    DEFAULT_SPEECH_CONFIRM_THRESHOLD,
    DEFAULT_SPEECH_OVERRIDE_CLASSES,
    DEFAULT_SPEECH_OVERRIDE_THRESHOLD,
    DEFAULT_THRESHOLDS,
    DEFAULT_VAD_THRESHOLD,
    N_CLASSES,
)


DEFAULT_HF_REPO_ID = "Lumonopolis/vocal-cues"
DEFAULT_STREAMING_MODEL = "vocal_cues_streaming_int8.onnx"

_MAX_POOLED_SESSIONS = 16
_SessionKey = tuple[str, int, int, int, tuple[str, ...]]


@dataclass(frozen=True)
class _PooledSession:
    session: ort.InferenceSession
    meta: dict[str, Any]


_POOL_LOCK = threading.RLock()
_SESSION_POOL: OrderedDict[_SessionKey, _PooledSession] = OrderedDict()
_KEY_LOCKS: dict[_SessionKey, threading.Lock] = {}
_POOL_HITS = 0
_POOL_MISSES = 0
_ZERO_ARRAY_CACHE: dict[tuple[int, ...], np.ndarray] = {}


def _get_zero_array(shape: tuple[int, ...]) -> np.ndarray:
    arr = _ZERO_ARRAY_CACHE.get(shape)
    if arr is None:
        with _POOL_LOCK:
            arr = _ZERO_ARRAY_CACHE.get(shape)
            if arr is None:
                arr = np.zeros(shape, dtype=np.float32)
                arr.flags.writeable = False
                _ZERO_ARRAY_CACHE[shape] = arr
    return arr


def _extract_session_meta(sess: ort.InferenceSession) -> dict[str, Any]:
    inp_map = {i.name: i.shape for i in sess.get_inputs()}
    out_map = {o.name: o.shape for o in sess.get_outputs()}
    meta: dict[str, Any] = {}
    if "h_in" in inp_map and "conv_cache_in" in inp_map:
        h_shape = inp_map["h_in"]
        cc_shape = inp_map["conv_cache_in"]
        cue_dim = out_map.get("cue_logits", [1, 1, N_CLASSES])[-1]
        n_cue = int(cue_dim) if isinstance(cue_dim, int) else N_CLASSES
        meta["h_shape"] = (int(h_shape[0]), 1, int(h_shape[2]))
        meta["cc_shape"] = (1, int(cc_shape[1]), int(cc_shape[2]))
        meta["n_cue_classes"] = n_cue
        meta["has_speech_present"] = n_cue >= 10
    return meta


def _build_ort_session(
    model_path: Path, *, threads: int, providers: tuple[str, ...], enable_cpu_mem_arena: bool
) -> _PooledSession:
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = int(threads)
    opts.inter_op_num_threads = 1
    opts.enable_cpu_mem_arena = enable_cpu_mem_arena
    opts.enable_mem_pattern = enable_cpu_mem_arena
    opts.log_severity_level = 3
    sess = ort.InferenceSession(str(model_path), sess_options=opts, providers=list(providers))
    return _PooledSession(session=sess, meta=_extract_session_meta(sess))


def get_shared_onnx_session(
    model_path: str | Path,
    *,
    threads: int = 1,
    providers: tuple[str, ...] = ("CPUExecutionProvider",),
    share_session: bool = True,
) -> tuple[ort.InferenceSession, dict[str, Any]]:
    """Return a cached thread-safe ORT InferenceSession (keyed by path, mtime_ns, size, threads, providers)."""
    global _POOL_HITS, _POOL_MISSES
    resolved = Path(model_path).resolve()
    prov_tuple = tuple(providers)
    if not share_session:
        entry = _build_ort_session(resolved, threads=threads, providers=prov_tuple, enable_cpu_mem_arena=True)
        return entry.session, entry.meta

    st = resolved.stat()
    key: _SessionKey = (str(resolved), st.st_mtime_ns, st.st_size, int(threads), prov_tuple)

    with _POOL_LOCK:
        hit = _SESSION_POOL.get(key)
        if hit is not None:
            _SESSION_POOL.move_to_end(key)
            _POOL_HITS += 1
            return hit.session, hit.meta
        key_lock = _KEY_LOCKS.get(key)
        if key_lock is None:
            key_lock = threading.Lock()
            _KEY_LOCKS[key] = key_lock

    with key_lock:
        with _POOL_LOCK:
            hit = _SESSION_POOL.get(key)
            if hit is not None:
                _SESSION_POOL.move_to_end(key)
                _POOL_HITS += 1
                return hit.session, hit.meta
        # Disable global ORT CPU memory arena on shared sessions to avoid cross-thread mutex
        # contention and per-thread arena bloat at 100+ concurrent streams.
        entry = _build_ort_session(resolved, threads=threads, providers=prov_tuple, enable_cpu_mem_arena=False)
        with _POOL_LOCK:
            _SESSION_POOL[key] = entry
            _SESSION_POOL.move_to_end(key)
            _POOL_MISSES += 1
            while len(_SESSION_POOL) > _MAX_POOLED_SESSIONS:
                old_key, _ = _SESSION_POOL.popitem(last=False)
                _KEY_LOCKS.pop(old_key, None)
        return entry.session, entry.meta


def clear_session_cache() -> None:
    """Clear all pooled ONNX Runtime sessions and reset cache counters."""
    global _POOL_HITS, _POOL_MISSES
    with _POOL_LOCK:
        _SESSION_POOL.clear()
        _KEY_LOCKS.clear()
        _POOL_HITS = 0
        _POOL_MISSES = 0


def session_cache_info() -> dict[str, int]:
    """Return current pooled ONNX session count, capacity, hits, and misses."""
    with _POOL_LOCK:
        return {
            "size": len(_SESSION_POOL),
            "max_size": _MAX_POOLED_SESSIONS,
            "hits": _POOL_HITS,
            "misses": _POOL_MISSES,
        }


def resolve_default_model(
    explicit: str | Path | None = None,
    filename: str = DEFAULT_STREAMING_MODEL,
    *,
    allow_hub: bool = True,
    repo_id: str = DEFAULT_HF_REPO_ID,
) -> Path:
    """Resolve an explicit ONNX path, local bundle/CWD cache, or download from Hugging Face Hub."""
    if explicit is not None:
        return Path(explicit)
    pkg_root = Path(__file__).resolve().parents[2]
    for cand in (
        pkg_root / "demo_bundle" / "models" / filename,
        Path.cwd() / "demo_bundle" / "models" / filename,
        Path.cwd() / filename,
    ):
        if cand.is_file():
            return cand
    if allow_hub:
        from huggingface_hub import hf_hub_download

        offline = os.environ.get("HF_HUB_OFFLINE", "").strip().lower() in {"1", "true", "yes"}
        return Path(hf_hub_download(repo_id=repo_id, filename=filename, local_files_only=offline))
    raise FileNotFoundError(f"Could not locate {filename}; pass streaming_onnx_path explicitly.")


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return (1.0 / (1.0 + np.exp(-np.clip(x, -30.0, 30.0)))).astype(np.float32)


@dataclass(frozen=True)
class FramePrediction:
    time_s: float
    probs: dict[str, float]
    raw_probs: np.ndarray
    aux_probs: np.ndarray
    speech_prob: float | None = None
    pcm_rms: float | None = None


def _sanitized_rms2(chunk: np.ndarray) -> float:
    x = np.asarray(chunk, dtype=np.float32)
    if x.size == 0:
        return 0.0
    finite_ok = np.isfinite(x) & (np.abs(x) <= 1e30)
    safe = np.where(finite_ok, np.clip(x, -1e6, 1e6), 0.0)
    return float(np.mean(safe * safe, dtype=np.float64))


class StreamingVocalCuesSession:
    """Strictly causal 20 ms-step streaming ONNX session (zero PyTorch dependency).

    Supports both v0.2 (10-class + speech_present aux) and legacy v0.1 (7-class) ONNX weights.
    Shares read-only ONNX weights across concurrent calls by default (`share_session=True`) while
    isolating all mutable GRU, ConvNeXt ring cache, and Mel buffers strictly per instance.
    """

    def __init__(
        self,
        streaming_onnx_path: str | Path,
        thresholds: dict[str, float] | None = None,
        threads: int = 1,
        lookahead_frames: int = 2,
        idle_reset_frames: int = 25,
        share_session: bool = True,
        suppress_classes: tuple[str, ...] = DEFAULT_GATE_SUPPRESS_CLASSES,
    ) -> None:
        self.sess, meta = get_shared_onnx_session(
            streaming_onnx_path,
            threads=threads,
            providers=("CPUExecutionProvider",),
            share_session=share_session,
        )
        self.share_session = bool(share_session)
        self._h_shape: tuple[int, int, int] = meta["h_shape"]
        self._cc_shape: tuple[int, int, int] = meta["cc_shape"]
        self.n_cue_classes: int = meta["n_cue_classes"]
        self.has_speech_present: bool = meta["has_speech_present"]
        self._zero_h = _get_zero_array(self._h_shape)
        self._zero_cc = _get_zero_array(self._cc_shape)
        self._empty_mel = _get_zero_array((0, 80))
        self._empty_pcm = _get_zero_array((0,))
        self.thresholds = dict(thresholds) if thresholds is not None else DEFAULT_THRESHOLDS
        self.lookahead_frames = lookahead_frames
        self.idle_reset_frames = max(0, int(idle_reset_frames))
        sup_set = set(suppress_classes)
        self._sup_indices: tuple[int, ...] = tuple(i for i, name in enumerate(CLASSES) if name in sup_set)
        self._imp_indices: tuple[int, ...] = tuple(i for i in self._sup_indices if i not in (0, 7))
        self.mel_extractor = StreamingMelExtractor(norm="fixed")
        self.reset()

    def reset(self) -> None:
        self.mel_extractor.reset()
        self._mel_carry = self._empty_mel
        self._pcm_carry = self._empty_pcm
        self._h = self._zero_h
        self._cc = self._zero_cc
        self._frames_emitted = 0
        self._cue_seen = False
        self._imp_cue_seen = False
        self._idle_quiet_run = 0
        self._sil_quiet_run = 0

    def _pack_frames(
        self, pc: np.ndarray, pa: np.ndarray, rms_list: list[float] | None = None
    ) -> list[FramePrediction]:
        n_c = min(pc.shape[1], len(CLASSES))
        out: list[FramePrediction] = []
        imp_idx = [c for c in self._imp_indices if c < pc.shape[1]]
        sup_idx = [c for c in self._sup_indices if c < pc.shape[1]]
        for i in range(pc.shape[0]):
            frame_idx = self._frames_emitted - self.lookahead_frames
            self._frames_emitted += 1
            t_s = max(0.0, frame_idx * FRAME_HOP_S)
            sp = float(pa[i, 1]) if (self.has_speech_present and pa.shape[1] >= 2) else None
            if self.idle_reset_frames > 0:
                laugh_p = float(pc[i, 0]) if pc.shape[1] > 0 else 0.0
                mx_imp = float(pc[i, imp_idx].max()) if imp_idx else 0.0
                mx = float(pc[i, sup_idx].max()) if sup_idx else 0.0
                if mx_imp >= 0.35 and laugh_p < 0.25:
                    self._imp_cue_seen = True
                elif sp is not None and sp >= 0.75 and mx_imp < 0.08:
                    self._imp_cue_seen = False
                if mx >= 0.25 and laugh_p < 0.25:
                    self._cue_seen = True
                    self._idle_quiet_run = 0
                elif self._cue_seen and mx < 0.05 and (sp is None or sp < 0.15):
                    self._idle_quiet_run += 1
                    if self._idle_quiet_run >= self.idle_reset_frames:
                        self._h = self._zero_h
                        self._cc = self._zero_cc
                        self._cue_seen = False
                        self._imp_cue_seen = False
                        self._idle_quiet_run = 0
                        self._sil_quiet_run = 0
                else:
                    self._idle_quiet_run = 0
            out.append(
                FramePrediction(
                    time_s=round(t_s, 3),
                    probs={CLASSES[c]: float(pc[i, c]) for c in range(n_c)},
                    raw_probs=pc[i],
                    aux_probs=pa[i],
                    speech_prob=sp,
                    pcm_rms=float(rms_list[i]) if (rms_list is not None and i < len(rms_list)) else None,
                )
            )
        return out

    def _step_chunk_320(self, chunk: np.ndarray) -> list[FramePrediction]:
        rms2 = _sanitized_rms2(chunk)
        rms = float(np.sqrt(rms2))
        if self.idle_reset_frames > 0:
            if self._imp_cue_seen and rms2 < (DEFAULT_SILENCE_RESET_RMS * DEFAULT_SILENCE_RESET_RMS):
                if self._sil_quiet_run < 255:
                    self._sil_quiet_run += 1
                if self._sil_quiet_run >= DEFAULT_SILENCE_RESET_FRAMES:
                    self._h = self._zero_h
                    self._imp_cue_seen = False
                    self._sil_quiet_run = 0
            else:
                self._sil_quiet_run = 0
        mel_new = self.mel_extractor.push(chunk)
        if mel_new.shape[0] == 0:
            return []
        if self._mel_carry.shape[0] == 0 and mel_new.shape[0] == 2:
            mel_run = mel_new[None, :, :]
        else:
            mel_all = np.concatenate([self._mel_carry, mel_new], axis=0) if self._mel_carry.shape[0] else mel_new
            n_pairs = mel_all.shape[0] // 2
            if n_pairs == 0:
                self._mel_carry = mel_all
                return []
            mel_run = np.asarray(mel_all[: n_pairs * 2, :][None, :, :], dtype=np.float32)
            rem = mel_all[n_pairs * 2 :, :]
            self._mel_carry = rem.copy() if rem.shape[0] else self._empty_mel

        lc, la, self._h, self._cc = self.sess.run(
            None,
            {"mel_chunk": mel_run, "h_in": self._h, "conv_cache_in": self._cc},
        )
        return self._pack_frames(_sigmoid(lc[0]), _sigmoid(la[0]), rms_list=[rms] * lc.shape[1])

    def push_pcm(self, pcm_16k: np.ndarray) -> list[FramePrediction]:
        arr = np.asarray(pcm_16k, dtype=np.float32).reshape(-1)
        if arr.size == 0:
            return []
        buf = np.concatenate([self._pcm_carry, arr]) if self._pcm_carry.size else arr
        n_chunks = buf.size // CHUNK_SAMPLES
        if n_chunks == 0:
            self._pcm_carry = buf.copy()
            return []
        rem = buf[n_chunks * CHUNK_SAMPLES :]
        self._pcm_carry = rem.copy() if rem.size else self._empty_pcm
        if self.idle_reset_frames > 0 or n_chunks == 1:
            preds: list[FramePrediction] = []
            for k in range(n_chunks):
                preds.extend(self._step_chunk_320(buf[k * CHUNK_SAMPLES : (k + 1) * CHUNK_SAMPLES]))
            return preds
        used = buf[: n_chunks * CHUNK_SAMPLES]
        chunks_2d = used.reshape(n_chunks, CHUNK_SAMPLES)
        finite_ok = np.isfinite(chunks_2d) & (np.abs(chunks_2d) <= 1e30)
        safe_2d = np.where(finite_ok, np.clip(chunks_2d, -1e6, 1e6), 0.0)
        rms_list = np.sqrt(np.mean(safe_2d * safe_2d, axis=1, dtype=np.float64)).tolist()
        mel_new = self.mel_extractor.push(used)
        if mel_new.shape[0] == 0:
            return []
        mel_all = np.concatenate([self._mel_carry, mel_new], axis=0) if self._mel_carry.shape[0] else mel_new
        n_pairs = mel_all.shape[0] // 2
        if n_pairs == 0:
            self._mel_carry = mel_all
            return []
        mel_run = np.asarray(mel_all[: n_pairs * 2, :][None, :, :], dtype=np.float32)
        mrem = mel_all[n_pairs * 2 :, :]
        self._mel_carry = mrem.copy() if mrem.shape[0] else self._empty_mel
        lc, la, self._h, self._cc = self.sess.run(
            None,
            {"mel_chunk": mel_run, "h_in": self._h, "conv_cache_in": self._cc},
        )
        return self._pack_frames(_sigmoid(lc[0]), _sigmoid(la[0]), rms_list=rms_list)

    def flush(self) -> list[FramePrediction]:
        """Flush final 40 ms bounded lookahead frames at end-of-stream (matches offline zero-mel pad)."""
        if self.lookahead_frames <= 0:
            return []
        mel_pad = np.zeros((1, self.lookahead_frames * 2, 80), dtype=np.float32)
        lc, la, self._h, self._cc = self.sess.run(
            None,
            {"mel_chunk": mel_pad, "h_in": self._h, "conv_cache_in": self._cc},
        )
        return self._pack_frames(_sigmoid(lc[0]), _sigmoid(la[0]))


class VocalCuesDetector:
    """Offline / batch ONNX Runtime detector (16 kHz mono WAV -> events & frame probabilities)."""

    def __init__(
        self,
        onnx_path: str | Path,
        thresholds: dict[str, float] | None = None,
        threads: int = 2,
        share_session: bool = True,
    ) -> None:
        self.sess, _ = get_shared_onnx_session(
            onnx_path,
            threads=threads,
            providers=("CPUExecutionProvider",),
            share_session=share_session,
        )
        self.thresholds = dict(thresholds or DEFAULT_THRESHOLDS)

    def predict_probs(self, wav_16k: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        mel = extract_log_mel_np(wav_16k, norm="fixed")
        if mel.shape[0] < 4:
            mel = np.pad(mel, ((0, 4 - mel.shape[0]), (0, 0)), mode="edge")
        lc, la = self.sess.run(None, {"mel": mel[None, :, :].astype(np.float32)})
        return _sigmoid(lc[0]), _sigmoid(la[0])

    def detect(
        self,
        wav_16k: np.ndarray,
        thresholds: dict[str, float] | None = None,
        min_dur_s: float = 0.10,
        merge_gap_s: float = 0.24,
    ) -> list[VocalCueEvent]:
        probs, _ = self.predict_probs(wav_16k)
        return decode_events(
            probs,
            thresholds=thresholds or self.thresholds,
            min_dur_s=min_dur_s,
            merge_gap_s=merge_gap_s,
        )


class SileroVadSession:
    """Zero-PyTorch streaming Silero-VAD (v5/v6 schema) ONNX session (512-sample / 32 ms frames @ 16 kHz)."""

    WINDOW_SAMPLES: int = 512
    CONTEXT_SAMPLES: int = 64

    def __init__(
        self,
        silero_onnx_path: str | Path,
        threads: int = 1,
        share_session: bool = True,
    ) -> None:
        self.sess, _ = get_shared_onnx_session(
            silero_onnx_path,
            threads=threads,
            providers=("CPUExecutionProvider",),
            share_session=share_session,
        )
        self._sr = np.array(SAMPLE_RATE, dtype=np.int64)
        self._zero_state = _get_zero_array((2, 1, 128))
        self.reset()

    def reset(self) -> None:
        self._state = self._zero_state
        self._ctx = np.zeros(self.CONTEXT_SAMPLES, dtype=np.float32)
        self._carry = np.zeros(0, dtype=np.float32)

    def step_window(self, frame_512: np.ndarray) -> float:
        x = np.asarray(frame_512, dtype=np.float32).reshape(-1)
        if x.size < self.WINDOW_SAMPLES:
            x = np.pad(x, (0, self.WINDOW_SAMPLES - x.size))
        elif x.size > self.WINDOW_SAMPLES:
            x = x[: self.WINDOW_SAMPLES]
        inp = np.concatenate([self._ctx, x])[None, :].astype(np.float32)
        out, self._state = self.sess.run(None, {"input": inp, "state": self._state, "sr": self._sr})
        self._ctx = x[-self.CONTEXT_SAMPLES :].copy()
        return float(out[0, 0])

    def push_pcm(self, pcm_16k: np.ndarray) -> list[float]:
        x = np.asarray(pcm_16k, dtype=np.float32).reshape(-1)
        if x.size == 0:
            return []
        buf = np.concatenate([self._carry, x]) if self._carry.size else x
        n_win = buf.size // self.WINDOW_SAMPLES
        probs = [
            self.step_window(buf[i * self.WINDOW_SAMPLES : (i + 1) * self.WINDOW_SAMPLES])
            for i in range(n_win)
        ]
        self._carry = buf[n_win * self.WINDOW_SAMPLES :].copy()
        return probs


class SileroCompanionGate:
    """Stateful real-time Silero/TEN-VAD companion gate (Pipecat / LiveKit drop-in pattern)."""

    def __init__(
        self,
        streaming_onnx_path: str | Path,
        vad_threshold: float = DEFAULT_VAD_THRESHOLD,
        cue_suppress_threshold: float | None = None,
        suppress_classes: tuple[str, ...] = DEFAULT_GATE_SUPPRESS_CLASSES,
        history_frames: int = 6,
        class_thresholds: dict[str, float] | None = None,
        class_hangover_frames: dict[str, int] | None = None,
        speech_confirm_threshold: float | None = DEFAULT_SPEECH_CONFIRM_THRESHOLD,
        speech_override_threshold: float | None = DEFAULT_SPEECH_OVERRIDE_THRESHOLD,
        speech_override_classes: tuple[str, ...] = DEFAULT_SPEECH_OVERRIDE_CLASSES,
        share_session: bool = True,
        idle_reset_frames: int = 25,
    ) -> None:
        self.session = StreamingVocalCuesSession(
            streaming_onnx_path,
            threads=1,
            idle_reset_frames=idle_reset_frames,
            share_session=share_session,
            suppress_classes=suppress_classes,
        )
        self.gate = BargeInGate(
            vad_threshold=vad_threshold,
            cue_suppress_threshold=cue_suppress_threshold,
            suppress_classes=suppress_classes,
            class_thresholds=class_thresholds,
            history_frames=history_frames,
            class_hangover_frames=class_hangover_frames,
            speech_confirm_threshold=speech_confirm_threshold,
            speech_override_threshold=speech_override_threshold,
            speech_override_classes=speech_override_classes,
        )
        self.class_hangover = self.gate.class_hangover
        self.history_frames = self.gate.history_frames

    def reset(self) -> None:
        self.session.reset()
        self.gate.reset()

    def push_audio(self, pcm_16k_chunk: np.ndarray) -> np.ndarray:
        """Advance streaming cue session and hangover buffer without evaluating VAD; returns effective cue max."""
        arr = np.asarray(pcm_16k_chunk, dtype=np.float32).reshape(-1)
        preds = self.session.push_pcm(arr)
        for p in preds:
            self.gate.push_frame(p.raw_probs, speech_prob=p.speech_prob, pcm_rms=p.pcm_rms)
        return self.gate.effective_probs()

    def step(self, pcm_16k_chunk: np.ndarray, silero_vad_prob: float) -> tuple[bool, np.ndarray]:
        """Push an audio chunk alongside VAD's current probability; returns (allow_barge_in, effective_cue_probs)."""
        cue_max = self.push_audio(pcm_16k_chunk)
        allow = self.gate.allow_barge_in(
            silero_vad_prob, cue_max, speech_prob=self.gate.effective_speech_prob()
        )
        return allow, cue_max
