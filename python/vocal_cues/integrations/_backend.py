"""Shared zero-ORT backend resolution for Pipecat, LiveKit, and generic voice-agent adapters."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

BackendMode = Literal["auto", "native", "onnx"]
_DEFAULT_ONNX_NAME = "vocal_cues_streaming_int8.onnx"


def _find_local_onnx_without_importing_ort() -> Path | None:
    pkg_dir = Path(__file__).resolve().parents[1]
    pkg_root = pkg_dir.parents[1] if len(pkg_dir.parents) > 1 else pkg_dir
    for cand in (
        pkg_root / "demo_bundle" / "models" / _DEFAULT_ONNX_NAME,
        Path.cwd() / "demo_bundle" / "models" / _DEFAULT_ONNX_NAME,
        Path.cwd() / _DEFAULT_ONNX_NAME,
    ):
        if cand.is_file():
            return cand
    return None


def resolve_companion_backend(
    model_path: str | Path | None = None,
    backend: BackendMode = "auto",
) -> tuple[Literal["native", "onnx"], Path]:
    """Resolve `('native', vcbin_path)` without importing ORT, or `('onnx', onnx_path)`."""
    if backend not in ("auto", "native", "onnx"):
        raise ValueError(f"Unsupported backend {backend!r}; expected 'auto', 'native', or 'onnx'.")

    if model_path is not None:
        p = Path(model_path)
        suf = p.suffix.lower()
        if backend == "onnx" or (backend == "auto" and suf == ".onnx"):
            return "onnx", p
        if backend == "native" or (backend == "auto" and suf == ".vcbin"):
            return "native", p
        return ("onnx" if backend == "onnx" else "native"), p

    if backend == "onnx":
        from vocal_cues.runtime import resolve_default_model

        return "onnx", resolve_default_model(None)

    from vocal_cues.native_runtime import resolve_default_vcbin

    if backend == "native":
        return "native", resolve_default_vcbin(None, allow_hub=True)

    # backend == "auto" with no explicit path: check local .vcbin first, then local .onnx (without
    # importing onnxruntime if absent), then fall back to Hub .vcbin.
    try:
        return "native", resolve_default_vcbin(None, allow_hub=False)
    except FileNotFoundError:
        pass
    local_onnx = _find_local_onnx_without_importing_ort()
    if local_onnx is not None:
        return "onnx", local_onnx
    return "native", resolve_default_vcbin(None, allow_hub=True)


def prewarm_companion_backend(
    kind: Literal["native", "onnx"],
    resolved_path: Path,
    *,
    share_session: bool = True,
) -> None:
    if not share_session:
        return
    if kind == "native":
        from vocal_cues.native_runtime import get_shared_native_weights

        get_shared_native_weights(resolved_path)
        return
    from vocal_cues.runtime import get_shared_onnx_session

    get_shared_onnx_session(resolved_path, threads=1, share_session=True)


def create_companion_gate(
    kind: Literal["native", "onnx"],
    resolved_path: Path,
    **gate_kwargs: Any,
) -> Any:
    if kind == "native":
        from vocal_cues.native_runtime import NativeCompanionGate

        return NativeCompanionGate(resolved_path, **gate_kwargs)
    from vocal_cues.runtime import SileroCompanionGate

    return SileroCompanionGate(resolved_path, **gate_kwargs)
