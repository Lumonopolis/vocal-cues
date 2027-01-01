"""Zero-ONNX, zero-PyTorch, zero-NumPy-required native C99 runtime for vocal-cues v0.2.0.

Uses the compiled `vocal_cues._native` CPython C-API extension by default (falling back
to `ctypes` against `libvocal_cues.{dylib,so}` when unavailable). Loads one shared
read-only `.vcbin` v3/v4 mmap across threads and allocates one compact 17.6-53.4 KiB
per-call stream state buffer, eliminating onnxruntime (~80-220 MB) completely.
"""

from __future__ import annotations

from collections import OrderedDict
import ctypes
from dataclasses import dataclass
import mmap
import os
from pathlib import Path
import platform
import struct
import threading
from typing import Any

from vocal_cues.taxonomy import (
    CLASSES,
    DEFAULT_CLASS_HANGOVER_FRAMES,
    DEFAULT_GATE_CLASS_THRESHOLDS,
    DEFAULT_GATE_SUPPRESS_CLASSES,
    DEFAULT_GATE_THRESHOLD,
    DEFAULT_SPEECH_CONFIRM_THRESHOLD,
    DEFAULT_SPEECH_OVERRIDE_CLASSES,
    DEFAULT_SPEECH_OVERRIDE_THRESHOLD,
    DEFAULT_THRESHOLDS,
    DEFAULT_VAD_THRESHOLD,
    N_CLASSES,
)

FRAME_HOP_S: float = 0.020
CHUNK_SAMPLES: int = 320
SAMPLE_RATE: int = 16000
DEFAULT_HF_REPO_ID: str = "Lumonopolis/vocal-cues"
DEFAULT_VCBIN_MODEL: str = "vocal_cues_v02_q8.vcbin"

try:
    from vocal_cues import _native as _c_ext  # type: ignore[attr-defined]

    _HAS_C_EXT = True
except Exception:
    _c_ext = None
    _HAS_C_EXT = False

try:
    import numpy as _np  # type: ignore[import-not-found]
except Exception:
    _np = None


def has_native_extension() -> bool:
    """Return True if the compiled CPython C-API extension `vocal_cues._native` is loaded."""
    return _HAS_C_EXT


class _VcGateConfig(ctypes.Structure):
    _fields_ = [
        ("vad_threshold", ctypes.c_float),
        ("speech_confirm_threshold", ctypes.c_float),
        ("speech_override_threshold", ctypes.c_float),
        ("suppress_mask", ctypes.c_uint32),
        ("speech_override_mask", ctypes.c_uint32),
        ("class_thresholds", ctypes.c_float * N_CLASSES),
        ("class_hangover", ctypes.c_uint8 * N_CLASSES),
        ("idle_reset_frames", ctypes.c_uint8),
    ]


class _VcGateResult(ctypes.Structure):
    _fields_ = [
        ("allow_barge_in", ctypes.c_int32),
        ("suppressing_class", ctypes.c_int32),
        ("suppressing_prob", ctypes.c_float),
        ("speech_prob", ctypes.c_float),
        ("cue_probs", ctypes.c_float * N_CLASSES),
        ("effective_probs", ctypes.c_float * N_CLASSES),
    ]


@dataclass(frozen=True)
class NativeFramePrediction:
    time_s: float
    probs: dict[str, float]
    raw_probs: Any
    speech_prob: float


@dataclass(frozen=True)
class NativeGateResult:
    allow_barge_in: bool
    suppressing_class: str | None
    suppressing_prob: float
    speech_prob: float
    cue_probs: Any
    effective_probs: Any


_LIB_LOCK = threading.Lock()
_LIB_CACHE: dict[str, ctypes.CDLL] = {}
_MAX_POOLED_WEIGHTS = 16
_WEIGHTS_LOCK = threading.Lock()
_WEIGHTS_POOL: OrderedDict[tuple[str, str, int, int], Any] = OrderedDict()


def resolve_default_vcbin(
    explicit: str | Path | None = None,
    filename: str = DEFAULT_VCBIN_MODEL,
    *,
    allow_hub: bool = True,
    repo_id: str = DEFAULT_HF_REPO_ID,
) -> Path:
    """Resolve a `.vcbin` weights file from explicit path, env var, local cache, or HF Hub."""
    if explicit is not None:
        return Path(explicit)
    env_file = os.environ.get("VOCAL_CUES_VCBIN")
    if env_file:
        p = Path(env_file)
        if p.is_file():
            return p
    cands: list[Path] = []
    env_dir = os.environ.get("VOCAL_CUES_VCBIN_DIR")
    if env_dir:
        cands.append(Path(env_dir) / filename)
    pkg_dir = Path(__file__).resolve().parent
    pkg_root = pkg_dir.parents[1] if len(pkg_dir.parents) > 1 else pkg_dir
    cands.extend([
        pkg_dir / "weights" / filename,
        pkg_root / "native" / "weights" / filename,
        pkg_root / "demo_bundle" / "models" / filename,
        Path.cwd() / "native" / "weights" / filename,
        Path.cwd() / "demo_bundle" / "models" / filename,
        Path.cwd() / filename,
    ])
    for cand in cands:
        if cand.is_file():
            return cand
    if allow_hub:
        from huggingface_hub import hf_hub_download

        offline = os.environ.get("HF_HUB_OFFLINE", "").strip().lower() in {"1", "true", "yes"}
        return Path(hf_hub_download(repo_id=repo_id, filename=filename, local_files_only=offline))
    raise FileNotFoundError(
        f"Could not locate {filename}; pass vcbin_path explicitly or set VOCAL_CUES_VCBIN / VOCAL_CUES_VCBIN_DIR."
    )


def resolve_native_library(explicit: str | Path | None = None) -> Path:
    if explicit is not None:
        return Path(explicit)
    sys_name = platform.system()
    if sys_name == "Darwin":
        names = ("libvocal_cues.dylib",)
    elif sys_name == "Windows":
        names = ("vocal_cues.dll", "libvocal_cues.dll")
    else:
        names = ("libvocal_cues.so",)
    pkg_root = Path(__file__).resolve().parents[2]
    for name in names:
        for cand in (
            Path(__file__).resolve().parent / name,
            pkg_root / "native" / "build" / name,
            Path.cwd() / "native" / "build" / name,
        ):
            if cand.is_file():
                return cand
    raise FileNotFoundError(f"Could not locate {names[0]}; run native/build.sh or pass lib_path explicitly.")


def _load_lib(lib_path: Path) -> ctypes.CDLL:
    key = str(lib_path.resolve())
    with _LIB_LOCK:
        lib = _LIB_CACHE.get(key)
        if lib is not None:
            return lib
        lib = ctypes.CDLL(key)
        lib.vc_weights_size.argtypes = []
        lib.vc_weights_size.restype = ctypes.c_size_t
        lib.vc_weights_init.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t]
        lib.vc_weights_init.restype = ctypes.c_int
        lib.vc_gate_config_default.argtypes = [ctypes.POINTER(_VcGateConfig)]
        lib.vc_gate_config_default.restype = None
        lib.vc_stream_size.argtypes = [ctypes.c_void_p]
        lib.vc_stream_size.restype = ctypes.c_size_t
        lib.vc_stream_init.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.POINTER(_VcGateConfig)]
        lib.vc_stream_init.restype = ctypes.c_int
        lib.vc_stream_reset.argtypes = [ctypes.c_void_p]
        lib.vc_stream_reset.restype = None
        lib.vc_stream_set_idle_reset.argtypes = [ctypes.c_void_p, ctypes.c_int]
        lib.vc_stream_set_idle_reset.restype = None
        lib.vc_stream_step_pcm.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p]
        lib.vc_stream_step_pcm.restype = None
        lib.vc_stream_step_mel.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p]
        lib.vc_stream_step_mel.restype = None
        lib.vc_stream_flush.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p]
        lib.vc_stream_flush.restype = None
        lib.vc_stream_step_gate.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_float, ctypes.POINTER(_VcGateResult)]
        lib.vc_stream_step_gate.restype = None
        lib.vc_stream_extract_mel.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p]
        lib.vc_stream_extract_mel.restype = None
        _LIB_CACHE[key] = lib
        return lib


def _struct_gate_config_to_dict(cfg: _VcGateConfig) -> dict[str, Any]:
    return {
        "vad_threshold": float(cfg.vad_threshold),
        "speech_confirm_threshold": float(cfg.speech_confirm_threshold),
        "speech_override_threshold": float(cfg.speech_override_threshold),
        "suppress_mask": int(cfg.suppress_mask),
        "speech_override_mask": int(cfg.speech_override_mask),
        "class_thresholds": [float(cfg.class_thresholds[i]) for i in range(N_CLASSES)],
        "class_hangover": [int(cfg.class_hangover[i]) for i in range(N_CLASSES)],
        "idle_reset_frames": int(cfg.idle_reset_frames),
    }


def _dict_to_struct_gate_config(d: dict[str, Any]) -> _VcGateConfig:
    cfg = _VcGateConfig()
    cfg.vad_threshold = float(d["vad_threshold"])
    cfg.speech_confirm_threshold = float(d["speech_confirm_threshold"])
    cfg.speech_override_threshold = float(d["speech_override_threshold"])
    cfg.suppress_mask = int(d["suppress_mask"])
    cfg.speech_override_mask = int(d["speech_override_mask"])
    for i in range(N_CLASSES):
        cfg.class_thresholds[i] = float(d["class_thresholds"][i])
        cfg.class_hangover[i] = int(d["class_hangover"][i])
    cfg.idle_reset_frames = int(d["idle_reset_frames"])
    return cfg


def build_gate_config_dict(
    *,
    vad_threshold: float = DEFAULT_VAD_THRESHOLD,
    cue_suppress_threshold: float | None = None,
    suppress_classes: tuple[str, ...] = DEFAULT_GATE_SUPPRESS_CLASSES,
    history_frames: int = 6,
    class_thresholds: dict[str, float] | None = None,
    class_hangover_frames: dict[str, int] | None = None,
    speech_confirm_threshold: float | None = DEFAULT_SPEECH_CONFIRM_THRESHOLD,
    speech_override_threshold: float | None = DEFAULT_SPEECH_OVERRIDE_THRESHOLD,
    speech_override_classes: tuple[str, ...] = DEFAULT_SPEECH_OVERRIDE_CLASSES,
    idle_reset_frames: int = 25,
) -> dict[str, Any]:
    """Build a C99 `vc_gate_config_t` dict matching Python `BargeInGate` semantics identically."""
    custom_scalar = cue_suppress_threshold is not None
    eff_scalar = DEFAULT_GATE_THRESHOLD if cue_suppress_threshold is None else float(cue_suppress_threshold)
    suppress_mask = 0
    for c in suppress_classes:
        if c in CLASSES:
            suppress_mask |= 1 << CLASSES.index(c)
    override_mask = 0
    for c in speech_override_classes:
        if c in CLASSES:
            override_mask |= 1 << CLASSES.index(c)
    use_default_pc = (class_thresholds is None) and (not custom_scalar)
    th_src = DEFAULT_GATE_CLASS_THRESHOLDS if use_default_pc else (class_thresholds or {})
    th_list = [float(th_src.get(CLASSES[i], eff_scalar)) for i in range(N_CLASSES)]
    hang_src = (
        DEFAULT_CLASS_HANGOVER_FRAMES
        if (class_hangover_frames is None and not custom_scalar)
        else (class_hangover_frames or {})
    )
    hang_list = [max(1, min(6, int(hang_src.get(c, history_frames)))) for c in CLASSES]
    return {
        "vad_threshold": float(vad_threshold),
        "speech_confirm_threshold": -1.0 if speech_confirm_threshold is None else float(speech_confirm_threshold),
        "speech_override_threshold": -1.0 if speech_override_threshold is None else float(speech_override_threshold),
        "suppress_mask": suppress_mask,
        "speech_override_mask": override_mask,
        "class_thresholds": th_list,
        "class_hangover": hang_list,
        "idle_reset_frames": max(0, min(255, int(idle_reset_frames))),
    }


def _sup_label(sc: int) -> str | None:
    if sc < 0:
        return None
    return CLASSES[sc] if sc < N_CLASSES else "non_speech"


class NativeVocalCuesWeights:
    """Thread-safe zero-copy mmap handle for read-only `.vcbin` weights (C-API or ctypes)."""

    def __init__(
        self,
        vcbin_path: str | Path,
        lib_path: str | Path | None = None,
        *,
        use_c_ext: bool = True,
    ) -> None:
        self.path = Path(vcbin_path).resolve()
        self._use_c_ext = bool(use_c_ext and _HAS_C_EXT and lib_path is None)
        if self._use_c_ext:
            self._c_weights = _c_ext.Weights(str(self.path))
            self.stream_bytes: int = int(self._c_weights.stream_bytes)
            self.dtype_code: int = int(self._c_weights.dtype)
            self.nbytes: int = int(self._c_weights.nbytes)
            self._fd = -1
            self._mm = None
            self._buf_keep = None
            self._w_buf = None
            self.lib = None
            return

        self._c_weights = None
        self.lib = _load_lib(resolve_native_library(lib_path))
        self._fd = os.open(str(self.path), os.O_RDONLY)
        self._size = os.fstat(self._fd).st_size
        self._mm = mmap.mmap(self._fd, self._size, access=mmap.ACCESS_READ)
        self._buf_keep = (ctypes.c_char * self._size).from_buffer_copy(self._mm) if _np is None else None
        if _np is not None:
            self._view = _np.frombuffer(self._mm, dtype=_np.uint8)
            data_ptr = int(self._view.ctypes.data)
        else:
            self._view = None
            data_ptr = ctypes.addressof(self._buf_keep)
        w_bytes = int(self.lib.vc_weights_size())
        self._w_buf = ctypes.create_string_buffer(w_bytes)
        rc = self.lib.vc_weights_init(self._w_buf, data_ptr, self._size)
        if rc != 0:
            self.close()
            raise ValueError(f"vc_weights_init failed with code {rc} for {self.path}")
        self.stream_bytes = int(self.lib.vc_stream_size(self._w_buf))
        self.dtype_code = int(struct.unpack_from("<I", self._mm, 8)[0])
        self.nbytes = int(self._size)

    @property
    def ptr(self) -> Any:
        return self._w_buf

    def close(self) -> None:
        if getattr(self, "_view", None) is not None:
            self._view = None
        if getattr(self, "_buf_keep", None) is not None:
            self._buf_keep = None
        if getattr(self, "_mm", None) is not None:
            self._mm.close()
            self._mm = None
        if getattr(self, "_fd", -1) >= 0:
            os.close(self._fd)
            self._fd = -1

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass


def get_shared_native_weights(
    vcbin_path: str | Path,
    lib_path: str | Path | None = None,
    *,
    use_c_ext: bool = True,
) -> NativeVocalCuesWeights:
    resolved = Path(vcbin_path).resolve()
    use_ext = bool(use_c_ext and _HAS_C_EXT and lib_path is None)
    backend_tag = "_native" if use_ext else str(resolve_native_library(lib_path).resolve())
    st = resolved.stat()
    key = (str(resolved), backend_tag, st.st_mtime_ns, st.st_size)
    with _WEIGHTS_LOCK:
        w = _WEIGHTS_POOL.get(key)
        if w is not None:
            _WEIGHTS_POOL.move_to_end(key)
            return w
        w = NativeVocalCuesWeights(resolved, lib_path=lib_path, use_c_ext=use_ext)
        _WEIGHTS_POOL[key] = w
        _WEIGHTS_POOL.move_to_end(key)
        while len(_WEIGHTS_POOL) > _MAX_POOLED_WEIGHTS:
            _WEIGHTS_POOL.popitem(last=False)
        return w


def clear_native_weights_cache() -> None:
    """Drop cached pool references; open mmaps close safely once active streams release them."""
    with _WEIGHTS_LOCK:
        _WEIGHTS_POOL.clear()


def _to_vec(seq: tuple[float, ...] | Any, *, as_numpy: bool) -> Any:
    if as_numpy and _np is not None:
        return _np.array(seq, dtype=_np.float32)
    return tuple(seq)


def _to_f32_ctypes(pcm: Any) -> Any:
    """Normalize bytes/bytearray/memoryview/array/ndarray (int16 or float) to C-contiguous float32."""
    assert _np is not None
    if isinstance(pcm, (bytes, bytearray)):
        return _np.frombuffer(pcm, dtype="<i2").astype(_np.float32) * (1.0 / 32768.0)
    if isinstance(pcm, memoryview):
        fmt = (pcm.format or "B").lstrip("<=>!@")
        if fmt in ("B", "b", "c"):
            b = pcm if pcm.c_contiguous else pcm.tobytes()
            return _np.frombuffer(b, dtype="<i2").astype(_np.float32) * (1.0 / 32768.0)
        if fmt == "h":
            return _np.ascontiguousarray(pcm, dtype=_np.float32) * (1.0 / 32768.0)
        return _np.ascontiguousarray(pcm, dtype=_np.float32).reshape(-1)
    arr = _np.asarray(pcm)
    if arr.dtype == _np.int16:
        return _np.ascontiguousarray(arr, dtype=_np.float32).reshape(-1) * (1.0 / 32768.0)
    return _np.ascontiguousarray(arr, dtype=_np.float32).reshape(-1)


def _count_pcm_samples(pcm: Any) -> int:
    if isinstance(pcm, (bytes, bytearray)):
        return len(pcm) // 2
    if isinstance(pcm, memoryview):
        fmt = (pcm.format or "B").lstrip("<=>!@")
        return pcm.nbytes // 2 if fmt in ("B", "b", "c") else len(pcm)
    if hasattr(pcm, "size"):
        return int(pcm.size)
    return len(pcm)


class NativeStreamingVocalCues:
    """Zero-ORT streaming vocal-cues session backed by freestanding C99 kernel."""

    def __init__(
        self,
        vcbin_path: str | Path,
        *,
        lib_path: str | Path | None = None,
        thresholds: dict[str, float] | None = None,
        lookahead_frames: int = 2,
        idle_reset_frames: int | None = None,
        share_weights: bool = True,
        gate_config: _VcGateConfig | dict[str, Any] | None = None,
        use_c_ext: bool = True,
    ) -> None:
        use_ext = bool(use_c_ext and _HAS_C_EXT and lib_path is None)
        self.weights = (
            get_shared_native_weights(vcbin_path, lib_path=lib_path, use_c_ext=use_ext)
            if share_weights
            else NativeVocalCuesWeights(vcbin_path, lib_path=lib_path, use_c_ext=use_ext)
        )
        self.thresholds = dict(thresholds) if thresholds is not None else dict(DEFAULT_THRESHOLDS)
        self.lookahead_frames = int(lookahead_frames)
        self.n_cue_classes = N_CLASSES
        self.has_speech_present = True
        self._use_c_ext = self.weights._use_c_ext
        self._frames_emitted = 0

        if self._use_c_ext:
            cfg_dict: dict[str, Any] | None = None
            if isinstance(gate_config, _VcGateConfig):
                cfg_dict = _struct_gate_config_to_dict(gate_config)
            elif isinstance(gate_config, dict):
                cfg_dict = gate_config
            self._c_stream = _c_ext.Stream(self.weights._c_weights, idle_reset_frames, cfg_dict)
            self._carry_len_ext = 0
            self.lib = None
            self._s_ptr = 0
            return

        self._c_stream = None
        self.lib = self.weights.lib
        self._carry_len_ext = 0
        self._s_raw = ctypes.create_string_buffer(self.weights.stream_bytes + 64)
        self._s_ptr = (ctypes.addressof(self._s_raw) + 63) & ~63
        if isinstance(gate_config, dict):
            cfg_struct = _dict_to_struct_gate_config(gate_config)
            cfg_ptr = ctypes.byref(cfg_struct)
        elif isinstance(gate_config, _VcGateConfig):
            cfg_ptr = ctypes.byref(gate_config)
        else:
            cfg_ptr = None
        rc = self.lib.vc_stream_init(self._s_ptr, self.weights.ptr, cfg_ptr)
        if rc != 0:
            raise RuntimeError(f"vc_stream_init failed: {rc}")
        if idle_reset_frames is not None:
            self.lib.vc_stream_set_idle_reset(self._s_ptr, int(idle_reset_frames))
        self._cue_out = (ctypes.c_float * N_CLASSES)()
        self._sp_out = ctypes.c_float(0.0)
        self._gate_out = _VcGateResult()
        self._carry = _np.zeros(0, dtype=_np.float32) if _np is not None else []

    def reset(self) -> None:
        if self._use_c_ext:
            self._c_stream.reset()
            self._carry_len_ext = 0
        else:
            self.lib.vc_stream_reset(self._s_ptr)
            self._carry = _np.zeros(0, dtype=_np.float32) if _np is not None else []
        self._frames_emitted = 0

    def extract_mel(self, pcm320: Any) -> Any:
        if self._use_c_ext:
            mel_t = self._c_stream.extract_mel(pcm320)
            return _np.array(mel_t, dtype=_np.float32).reshape(2, 80) if _np is not None else mel_t
        arr = _to_f32_ctypes(pcm320)
        if arr.size != CHUNK_SAMPLES:
            raise ValueError(f"Expected {CHUNK_SAMPLES} samples, got {arr.size}")
        mel_c = _np.zeros((2, 80), dtype=_np.float32)
        self.lib.vc_stream_extract_mel(self._s_ptr, arr.ctypes.data, mel_c.ctypes.data)
        return mel_c

    def step_mel(self, mel160: Any) -> tuple[Any, float]:
        if self._use_c_ext:
            cues_t, sp = self._c_stream.step_mel(mel160)
            self._frames_emitted += 1
            return _to_vec(cues_t, as_numpy=_np is not None), float(sp)
        assert _np is not None
        arr = _np.ascontiguousarray(mel160, dtype=_np.float32).reshape(-1)
        if arr.size != 160:
            raise ValueError(f"Expected 160 float mel values, got {arr.size}")
        self.lib.vc_stream_step_mel(
            self._s_ptr, arr.ctypes.data, ctypes.byref(self._cue_out), ctypes.byref(self._sp_out)
        )
        self._frames_emitted += 1
        return _np.array(self._cue_out, dtype=_np.float32), float(self._sp_out.value)

    def step_chunk(self, pcm320: Any) -> tuple[Any, float]:
        if self._use_c_ext:
            cues_t, sp = self._c_stream.step_pcm(pcm320)
            self._frames_emitted += 1
            return _to_vec(cues_t, as_numpy=_np is not None), float(sp)
        arr = _to_f32_ctypes(pcm320)
        if arr.size != CHUNK_SAMPLES:
            raise ValueError(f"Expected {CHUNK_SAMPLES} samples, got {arr.size}")
        self.lib.vc_stream_step_pcm(
            self._s_ptr, arr.ctypes.data, ctypes.byref(self._cue_out), ctypes.byref(self._sp_out)
        )
        self._frames_emitted += 1
        return _np.array(self._cue_out, dtype=_np.float32), float(self._sp_out.value)

    def push_pcm(self, pcm_16k: Any) -> list[NativeFramePrediction]:
        if self._use_c_ext:
            n_in = _count_pcm_samples(pcm_16k)
            rows = self._c_stream.push_pcm(pcm_16k)
            self._carry_len_ext = (self._carry_len_ext + n_in) % CHUNK_SAMPLES
            out: list[NativeFramePrediction] = []
            for cues_t, sp in rows:
                frame_idx = self._frames_emitted - self.lookahead_frames
                self._frames_emitted += 1
                raw = _to_vec(cues_t, as_numpy=_np is not None)
                out.append(
                    NativeFramePrediction(
                        time_s=round(max(0.0, frame_idx * FRAME_HOP_S), 3),
                        probs={CLASSES[c]: float(cues_t[c]) for c in range(N_CLASSES)},
                        raw_probs=raw,
                        speech_prob=float(sp),
                    )
                )
            return out
        x = _to_f32_ctypes(pcm_16k)
        if x.size == 0:
            return []
        buf = _np.concatenate([self._carry, x]) if self._carry.size else x
        n_chunks = buf.size // CHUNK_SAMPLES
        out = []
        for i in range(n_chunks):
            ch = _np.ascontiguousarray(buf[i * CHUNK_SAMPLES : (i + 1) * CHUNK_SAMPLES], dtype=_np.float32)
            self.lib.vc_stream_step_pcm(
                self._s_ptr, ch.ctypes.data, ctypes.byref(self._cue_out), ctypes.byref(self._sp_out)
            )
            frame_idx = self._frames_emitted - self.lookahead_frames
            self._frames_emitted += 1
            raw = _np.array(self._cue_out, dtype=_np.float32)
            out.append(
                NativeFramePrediction(
                    time_s=round(max(0.0, frame_idx * FRAME_HOP_S), 3),
                    probs={CLASSES[c]: float(raw[c]) for c in range(N_CLASSES)},
                    raw_probs=raw,
                    speech_prob=float(self._sp_out.value),
                )
            )
        rem = buf[n_chunks * CHUNK_SAMPLES :]
        self._carry = rem.copy() if rem.size else _np.zeros(0, dtype=_np.float32)
        return out

    def flush(self) -> list[NativeFramePrediction]:
        if self.lookahead_frames <= 0:
            return []
        if self._use_c_ext:
            rows = self._c_stream.flush()
            out: list[NativeFramePrediction] = []
            for cues_t, sp in rows:
                frame_idx = self._frames_emitted - self.lookahead_frames
                self._frames_emitted += 1
                raw = _to_vec(cues_t, as_numpy=_np is not None)
                out.append(
                    NativeFramePrediction(
                        time_s=round(max(0.0, frame_idx * FRAME_HOP_S), 3),
                        probs={CLASSES[c]: float(cues_t[c]) for c in range(N_CLASSES)},
                        raw_probs=raw,
                        speech_prob=float(sp),
                    )
                )
            return out
        assert _np is not None
        cues2 = _np.zeros((2, N_CLASSES), dtype=_np.float32)
        sps2 = _np.zeros(2, dtype=_np.float32)
        self.lib.vc_stream_flush(self._s_ptr, cues2.ctypes.data, sps2.ctypes.data)
        out = []
        for i in range(2):
            frame_idx = self._frames_emitted - self.lookahead_frames
            self._frames_emitted += 1
            raw = cues2[i].copy()
            out.append(
                NativeFramePrediction(
                    time_s=round(max(0.0, frame_idx * FRAME_HOP_S), 3),
                    probs={CLASSES[c]: float(raw[c]) for c in range(N_CLASSES)},
                    raw_probs=raw,
                    speech_prob=float(sps2[i]),
                )
            )
        return out

    def step_gate(self, pcm320: Any, vad_prob: float) -> NativeGateResult:
        if self._use_c_ext:
            allow, sc, sprob, sp, cues_t, eff_t = self._c_stream.step_gate(pcm320, float(vad_prob))
            self._frames_emitted += 1
            return NativeGateResult(
                allow_barge_in=bool(allow),
                suppressing_class=_sup_label(sc),
                suppressing_prob=float(sprob),
                speech_prob=float(sp),
                cue_probs=_to_vec(cues_t, as_numpy=_np is not None),
                effective_probs=_to_vec(eff_t, as_numpy=_np is not None),
            )
        arr = _to_f32_ctypes(pcm320)
        if arr.size != CHUNK_SAMPLES:
            raise ValueError(f"Expected {CHUNK_SAMPLES} samples, got {arr.size}")
        self.lib.vc_stream_step_gate(
            self._s_ptr, arr.ctypes.data, ctypes.c_float(vad_prob), ctypes.byref(self._gate_out)
        )
        self._frames_emitted += 1
        return NativeGateResult(
            allow_barge_in=bool(self._gate_out.allow_barge_in),
            suppressing_class=_sup_label(int(self._gate_out.suppressing_class)),
            suppressing_prob=float(self._gate_out.suppressing_prob),
            speech_prob=float(self._gate_out.speech_prob),
            cue_probs=_np.ctypeslib.as_array(self._gate_out.cue_probs).copy(),
            effective_probs=_np.ctypeslib.as_array(self._gate_out.effective_probs).copy(),
        )

    def push_gate(self, pcm_16k: Any, vad_prob: float) -> NativeGateResult | None:
        """Push arbitrary-length PCM (bytes/memoryview/array/ndarray) and return latest gate result."""
        if self._use_c_ext:
            n_in = _count_pcm_samples(pcm_16k)
            res = self._c_stream.push_gate(pcm_16k, float(vad_prob))
            total = self._carry_len_ext + n_in
            self._frames_emitted += total // CHUNK_SAMPLES
            self._carry_len_ext = total % CHUNK_SAMPLES
            if res is None:
                return None
            allow, sc, sprob, sp, cues_t, eff_t = res
            return NativeGateResult(
                allow_barge_in=bool(allow),
                suppressing_class=_sup_label(sc),
                suppressing_prob=float(sprob),
                speech_prob=float(sp),
                cue_probs=_to_vec(cues_t, as_numpy=_np is not None),
                effective_probs=_to_vec(eff_t, as_numpy=_np is not None),
            )
        x = _to_f32_ctypes(pcm_16k)
        if x.size == 0:
            return None
        buf = _np.concatenate([self._carry, x]) if self._carry.size else x
        n_chunks = buf.size // CHUNK_SAMPLES
        last: NativeGateResult | None = None
        for i in range(n_chunks):
            last = self.step_gate(buf[i * CHUNK_SAMPLES : (i + 1) * CHUNK_SAMPLES], vad_prob)
        rem = buf[n_chunks * CHUNK_SAMPLES :]
        self._carry = rem.copy() if rem.size else _np.zeros(0, dtype=_np.float32)
        return last


class VocalCuesGate:
    """Ergonomic zero-ORT, zero-NumPy streaming barge-in gate (3-line quickstart API).

    Example:
        gate = VocalCuesGate()  # or VocalCuesGate("vocal_cues_v02_q8.vcbin")
        res = gate.step(pcm_20ms_bytes, vad_prob=0.9)
        if res.allow_barge_in: ...
    """

    __slots__ = ("weights", "_use_c_ext", "_stream", "_fallback")

    def __init__(
        self,
        vcbin_path: str | Path | None = None,
        *,
        vad_threshold: float = DEFAULT_VAD_THRESHOLD,
        cue_suppress_threshold: float | None = None,
        suppress_classes: tuple[str, ...] = DEFAULT_GATE_SUPPRESS_CLASSES,
        history_frames: int = 6,
        class_thresholds: dict[str, float] | None = None,
        class_hangover_frames: dict[str, int] | None = None,
        speech_confirm_threshold: float | None = DEFAULT_SPEECH_CONFIRM_THRESHOLD,
        speech_override_threshold: float | None = DEFAULT_SPEECH_OVERRIDE_THRESHOLD,
        speech_override_classes: tuple[str, ...] = DEFAULT_SPEECH_OVERRIDE_CLASSES,
        idle_reset_frames: int = 25,
        share_weights: bool = True,
        allow_hub: bool = True,
    ) -> None:
        resolved = resolve_default_vcbin(vcbin_path, allow_hub=allow_hub)
        cfg = build_gate_config_dict(
            vad_threshold=vad_threshold,
            cue_suppress_threshold=cue_suppress_threshold,
            suppress_classes=suppress_classes,
            history_frames=history_frames,
            class_thresholds=class_thresholds,
            class_hangover_frames=class_hangover_frames,
            speech_confirm_threshold=speech_confirm_threshold,
            speech_override_threshold=speech_override_threshold,
            speech_override_classes=speech_override_classes,
            idle_reset_frames=idle_reset_frames,
        )
        self.weights = (
            get_shared_native_weights(resolved)
            if share_weights
            else NativeVocalCuesWeights(resolved)
        )
        self._use_c_ext = self.weights._use_c_ext
        if self._use_c_ext:
            self._stream = _c_ext.Stream(self.weights._c_weights, None, cfg)
            self._fallback = None
        else:
            self._stream = None
            self._fallback = NativeStreamingVocalCues(
                resolved, share_weights=share_weights, gate_config=cfg, use_c_ext=False
            )

    @property
    def stream_bytes(self) -> int:
        return self.weights.stream_bytes

    def reset(self) -> None:
        if self._use_c_ext:
            self._stream.reset()
        else:
            self._fallback.reset()

    def step(self, pcm320: Any, vad_prob: float = 1.0) -> NativeGateResult:
        """Process exactly one 20 ms (320-sample @ 16 kHz) chunk (bytes/memoryview/array/ndarray)."""
        if self._use_c_ext:
            allow, sc, sprob, sp, cues_t, eff_t = self._stream.step_gate(pcm320, float(vad_prob))
            return NativeGateResult(
                allow_barge_in=bool(allow),
                suppressing_class=_sup_label(sc),
                suppressing_prob=float(sprob),
                speech_prob=float(sp),
                cue_probs=cues_t,
                effective_probs=eff_t,
            )
        return self._fallback.step_gate(pcm320, float(vad_prob))

    def push(self, pcm: Any, vad_prob: float = 1.0) -> NativeGateResult | None:
        """Process arbitrary-length 16 kHz PCM; returns latest NativeGateResult or None if < 320 buffered."""
        if self._use_c_ext:
            res = self._stream.push_gate(pcm, float(vad_prob))
            if res is None:
                return None
            allow, sc, sprob, sp, cues_t, eff_t = res
            return NativeGateResult(
                allow_barge_in=bool(allow),
                suppressing_class=_sup_label(sc),
                suppressing_prob=float(sprob),
                speech_prob=float(sp),
                cue_probs=cues_t,
                effective_probs=eff_t,
            )
        return self._fallback.push_gate(pcm, float(vad_prob))


_UNSET: Any = object()


class _NativeGateView:
    """Zero-NumPy gate-state adapter matching `decode.BargeInGate` for Pipecat/LiveKit wrappers."""

    __slots__ = (
        "vad_threshold",
        "_suppress_mask",
        "_override_mask",
        "_thresholds",
        "_sp_confirm",
        "_sp_override",
        "class_hangover",
        "history_frames",
        "_last_cues",
        "_last_eff",
        "_last_sp",
        "_last_sup_cls",
        "_last_sup_prob",
        "_has_sup_cache",
        "_has_frame",
    )

    def __init__(self, cfg: dict[str, Any]) -> None:
        self.vad_threshold: float = float(cfg["vad_threshold"])
        self._suppress_mask: int = int(cfg["suppress_mask"])
        self._override_mask: int = int(cfg["speech_override_mask"])
        self._thresholds: list[float] = list(cfg["class_thresholds"])
        self._sp_confirm: float = float(cfg["speech_confirm_threshold"])
        self._sp_override: float = float(cfg["speech_override_threshold"])
        self.class_hangover: list[int] = list(cfg["class_hangover"])
        self.history_frames: int = max(self.class_hangover) if self.class_hangover else 6
        self._last_cues: tuple[float, ...] = (0.0,) * N_CLASSES
        self._last_eff: tuple[float, ...] = (0.0,) * N_CLASSES
        self._last_sp: float | None = None
        self._last_sup_cls: str | None = None
        self._last_sup_prob: float = 0.0
        self._has_sup_cache: bool = False
        self._has_frame: bool = False

    def reset(self) -> None:
        self._last_cues = (0.0,) * N_CLASSES
        self._last_eff = (0.0,) * N_CLASSES
        self._last_sp = None
        self._last_sup_cls = None
        self._last_sup_prob = 0.0
        self._has_sup_cache = False
        self._has_frame = False

    def update(
        self,
        cues: tuple[float, ...],
        eff: tuple[float, ...],
        sp: float,
        sup_cls: Any = _UNSET,
        sup_prob: float = 0.0,
    ) -> None:
        self._last_cues = cues
        self._last_eff = eff
        self._last_sp = float(sp)
        if sup_cls is _UNSET:
            self._last_sup_cls = None
            self._last_sup_prob = 0.0
            self._has_sup_cache = False
        else:
            self._last_sup_cls = sup_cls
            self._last_sup_prob = float(sup_prob)
            self._has_sup_cache = True
        self._has_frame = True

    def effective_probs(self) -> tuple[float, ...]:
        return self._last_eff

    def effective_speech_prob(self) -> float | None:
        return self._last_sp

    def suppressing_cue(
        self, cue_probs: Any, speech_prob: float | None = None
    ) -> tuple[str | None, float]:
        if self._suppress_mask == 0:
            return None, 0.0
        if (
            self._has_frame
            and self._has_sup_cache
            and cue_probs is self._last_eff
            and (speech_prob is None or speech_prob == self._last_sp)
        ):
            return self._last_sup_cls, self._last_sup_prob
        n = min(N_CLASSES, len(cue_probs))
        sp = self._last_sp if speech_prob is None else float(speech_prob)
        sp_override = sp is not None and self._sp_override > 0.0 and sp >= self._sp_override
        best_cls: str | None = None
        best_prob = 0.0
        best_margin = -1.0
        for idx in range(n):
            bit = 1 << idx
            if not (self._suppress_mask & bit):
                continue
            if sp_override and (self._override_mask & bit):
                continue
            val = float(cue_probs[idx])
            th = self._thresholds[idx]
            if val >= th and (val - th) > best_margin:
                best_margin = val - th
                best_cls = CLASSES[idx]
                best_prob = val
        if best_cls is not None:
            return best_cls, best_prob
        if sp is not None and self._sp_confirm > 0.0 and sp < self._sp_confirm:
            dom_laughter = False
            if not (self._suppress_mask & 1) and n > 0:
                raw_l = float(self._last_cues[0]) if (self._has_frame and cue_probs is self._last_eff) else float(cue_probs[0])
                other_max = max((float(cue_probs[i]) for i in range(1, n)), default=0.0)
                if raw_l >= 0.55 and raw_l > other_max * 2.5:
                    dom_laughter = True
            if not dom_laughter:
                top_cls = "non_speech"
                top_prob = max(0.0, 1.0 - sp)
                best_c_val = 0.02
                for idx in range(n):
                    if (self._suppress_mask & (1 << idx)) and float(cue_probs[idx]) >= best_c_val:
                        best_c_val = float(cue_probs[idx])
                        top_cls = CLASSES[idx]
                        top_prob = best_c_val
                return top_cls, top_prob
        return None, 0.0

    def allow_barge_in(
        self, vad_prob: float, cue_probs: Any, speech_prob: float | None = None
    ) -> bool:
        if vad_prob < self.vad_threshold:
            return False
        if len(cue_probs) == 0 or self._suppress_mask == 0:
            return True
        cue, _ = self.suppressing_cue(cue_probs, speech_prob=speech_prob)
        return cue is None


class _NativeSessionMeta:
    lookahead_frames: int = 2
    n_cue_classes: int = N_CLASSES
    has_speech_present: bool = True


class NativeCompanionGate:
    """Zero-ORT, zero-NumPy drop-in equivalent of `SileroCompanionGate` for Pipecat & LiveKit."""

    __slots__ = ("weights", "_use_c_ext", "_stream", "_fallback", "session", "gate", "class_hangover", "history_frames")

    def __init__(
        self,
        vcbin_path: str | Path,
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
        cfg = build_gate_config_dict(
            vad_threshold=vad_threshold,
            cue_suppress_threshold=cue_suppress_threshold,
            suppress_classes=suppress_classes,
            history_frames=history_frames,
            class_thresholds=class_thresholds,
            class_hangover_frames=class_hangover_frames,
            speech_confirm_threshold=speech_confirm_threshold,
            speech_override_threshold=speech_override_threshold,
            speech_override_classes=speech_override_classes,
            idle_reset_frames=idle_reset_frames,
        )
        self.weights = (
            get_shared_native_weights(vcbin_path)
            if share_session
            else NativeVocalCuesWeights(vcbin_path)
        )
        self._use_c_ext = self.weights._use_c_ext
        if self._use_c_ext:
            self._stream = _c_ext.Stream(self.weights._c_weights, None, cfg)
            self._fallback = None
        else:
            self._stream = None
            self._fallback = NativeStreamingVocalCues(
                vcbin_path, share_weights=share_session, gate_config=cfg, use_c_ext=False
            )
        self.session = _NativeSessionMeta()
        self.gate = _NativeGateView(cfg)
        self.class_hangover = self.gate.class_hangover
        self.history_frames = self.gate.history_frames

    def reset(self) -> None:
        if self._use_c_ext:
            self._stream.reset()
        else:
            self._fallback.reset()
        self.gate.reset()

    def push_audio(self, pcm_16k_chunk: Any) -> tuple[float, ...]:
        if self._use_c_ext:
            res = self._stream.push_gate(pcm_16k_chunk, 1.0)
            if res is not None:
                _, sc, sprob, sp, cues_t, eff_t = res
                self.gate.update(cues_t, eff_t, sp, _sup_label(sc), float(sprob))
            return self.gate.effective_probs()
        res_f = self._fallback.push_gate(pcm_16k_chunk, 1.0)
        if res_f is not None:
            self.gate.update(
                tuple(float(v) for v in res_f.cue_probs),
                tuple(float(v) for v in res_f.effective_probs),
                res_f.speech_prob,
                res_f.suppressing_class,
                res_f.suppressing_prob,
            )
        return self.gate.effective_probs()

    def step(self, pcm_16k_chunk: Any, silero_vad_prob: float) -> tuple[bool, tuple[float, ...]]:
        vad_p = float(silero_vad_prob)
        if self._use_c_ext:
            res = self._stream.push_gate(pcm_16k_chunk, vad_p)
            if res is not None:
                allow, sc, sprob, sp, cues_t, eff_t = res
                self.gate.update(cues_t, eff_t, sp, _sup_label(sc), float(sprob))
                return bool(allow), eff_t
            eff = self.gate.effective_probs()
            return self.gate.allow_barge_in(vad_p, eff, speech_prob=self.gate.effective_speech_prob()), eff
        res_f = self._fallback.push_gate(pcm_16k_chunk, vad_p)
        if res_f is not None:
            eff_t = tuple(float(v) for v in res_f.effective_probs)
            self.gate.update(
                tuple(float(v) for v in res_f.cue_probs),
                eff_t,
                res_f.speech_prob,
                res_f.suppressing_class,
                res_f.suppressing_prob,
            )
            return bool(res_f.allow_barge_in), eff_t
        eff = self.gate.effective_probs()
        return self.gate.allow_barge_in(vad_p, eff, speech_prob=self.gate.effective_speech_prob()), eff
