"""Zero-PyTorch ONNX Runtime streaming and batch inference for vocal-cues."""

from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path

import numpy as np
import onnxruntime as ort

from vocal_cues.decode import BargeInGate, FRAME_HOP_S, VocalCueEvent, decode_events
from vocal_cues.features import CHUNK_SAMPLES, SAMPLE_RATE, StreamingMelExtractor, extract_log_mel_np
from vocal_cues.taxonomy import (
    CLASSES,
    DEFAULT_GATE_SUPPRESS_CLASSES,
    DEFAULT_GATE_THRESHOLD,
    DEFAULT_THRESHOLDS,
    DEFAULT_VAD_THRESHOLD,
    N_CLASSES,
)


DEFAULT_HF_REPO_ID = "Lumonopolis/vocal-cues"
DEFAULT_STREAMING_MODEL = "vocal_cues_streaming_int8.onnx"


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


class StreamingVocalCuesSession:
    """Strictly causal 20 ms-step streaming ONNX session (zero PyTorch dependency).

    Feed 320-sample (20 ms @ 16 kHz) chunks via ``push_pcm`` to receive per-frame
    7-class probabilities with bounded 40 ms algorithmic lookahead.
    """

    def __init__(
        self,
        streaming_onnx_path: str | Path,
        thresholds: dict[str, float] | None = None,
        threads: int = 1,
        lookahead_frames: int = 2,
    ) -> None:
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = threads
        opts.inter_op_num_threads = 1
        opts.log_severity_level = 3
        self.sess = ort.InferenceSession(
            str(streaming_onnx_path), sess_options=opts, providers=["CPUExecutionProvider"]
        )
        # Inspect state tensor shapes directly from the exported ONNX graph
        inp_map = {i.name: i.shape for i in self.sess.get_inputs()}
        h_shape = inp_map["h_in"]
        cc_shape = inp_map["conv_cache_in"]
        self._h_shape = (int(h_shape[0]), 1, int(h_shape[2]))
        self._cc_shape = (1, int(cc_shape[1]), int(cc_shape[2]))
        self.thresholds = dict(thresholds or DEFAULT_THRESHOLDS)
        self.lookahead_frames = lookahead_frames
        self.mel_extractor = StreamingMelExtractor(norm="fixed")
        self.reset()

    def reset(self) -> None:
        self.mel_extractor.reset()
        self._mel_carry = np.zeros((0, 80), dtype=np.float32)
        self._h = np.zeros(self._h_shape, dtype=np.float32)
        self._cc = np.zeros(self._cc_shape, dtype=np.float32)
        self._frames_emitted = 0

    def push_pcm(self, pcm_16k: np.ndarray) -> list[FramePrediction]:
        mel_new = self.mel_extractor.push(pcm_16k)
        if mel_new.shape[0] == 0:
            return []
        mel_all = np.concatenate([self._mel_carry, mel_new], axis=0) if self._mel_carry.shape[0] else mel_new
        n_pairs = mel_all.shape[0] // 2
        if n_pairs == 0:
            self._mel_carry = mel_all
            return []
        mel_run = mel_all[: n_pairs * 2, :][None, :, :].astype(np.float32)
        self._mel_carry = mel_all[n_pairs * 2 :, :].copy()

        lc, la, self._h, self._cc = self.sess.run(
            None,
            {"mel_chunk": mel_run, "h_in": self._h, "conv_cache_in": self._cc},
        )
        pc = _sigmoid(lc[0])
        pa = _sigmoid(la[0])
        out: list[FramePrediction] = []
        for i in range(pc.shape[0]):
            frame_idx = self._frames_emitted - self.lookahead_frames
            self._frames_emitted += 1
            t_s = max(0.0, frame_idx * FRAME_HOP_S)
            out.append(
                FramePrediction(
                    time_s=round(t_s, 3),
                    probs={CLASSES[c]: float(pc[i, c]) for c in range(N_CLASSES)},
                    raw_probs=pc[i],
                    aux_probs=pa[i],
                )
            )
        return out

    def flush(self) -> list[FramePrediction]:
        """Flush final 40 ms bounded lookahead frames at end-of-stream (matches offline zero-mel pad)."""
        if self.lookahead_frames <= 0:
            return []
        mel_pad = np.zeros((1, self.lookahead_frames * 2, 80), dtype=np.float32)
        lc, la, self._h, self._cc = self.sess.run(
            None,
            {"mel_chunk": mel_pad, "h_in": self._h, "conv_cache_in": self._cc},
        )
        pc = _sigmoid(lc[0])
        pa = _sigmoid(la[0])
        out: list[FramePrediction] = []
        for i in range(pc.shape[0]):
            frame_idx = self._frames_emitted - self.lookahead_frames
            self._frames_emitted += 1
            out.append(
                FramePrediction(
                    time_s=round(max(0.0, frame_idx * FRAME_HOP_S), 3),
                    probs={CLASSES[c]: float(pc[i, c]) for c in range(N_CLASSES)},
                    raw_probs=pc[i],
                    aux_probs=pa[i],
                )
            )
        return out


class VocalCuesDetector:
    """Offline / batch ONNX Runtime detector (16 kHz mono WAV -> events & frame probabilities)."""

    def __init__(
        self,
        onnx_path: str | Path,
        thresholds: dict[str, float] | None = None,
        threads: int = 2,
    ) -> None:
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = threads
        opts.inter_op_num_threads = 1
        opts.log_severity_level = 3
        self.sess = ort.InferenceSession(str(onnx_path), sess_options=opts, providers=["CPUExecutionProvider"])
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

    def __init__(self, silero_onnx_path: str | Path, threads: int = 1) -> None:
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = threads
        opts.inter_op_num_threads = 1
        opts.log_severity_level = 3
        self.sess = ort.InferenceSession(
            str(silero_onnx_path), sess_options=opts, providers=["CPUExecutionProvider"]
        )
        self._sr = np.array(SAMPLE_RATE, dtype=np.int64)
        self.reset()

    def reset(self) -> None:
        self._state = np.zeros((2, 1, 128), dtype=np.float32)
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
    """Stateful real-time Silero-VAD companion gate (Pipecat / LiveKit drop-in pattern)."""

    def __init__(
        self,
        streaming_onnx_path: str | Path,
        vad_threshold: float = DEFAULT_VAD_THRESHOLD,
        cue_suppress_threshold: float | None = None,
        suppress_classes: tuple[str, ...] = DEFAULT_GATE_SUPPRESS_CLASSES,
        history_frames: int = 6,
        class_thresholds: dict[str, float] | None = None,
        class_hangover_frames: dict[str, int] | None = None,
    ) -> None:
        self.session = StreamingVocalCuesSession(streaming_onnx_path, threads=1)
        self.gate = BargeInGate(
            vad_threshold=vad_threshold,
            cue_suppress_threshold=cue_suppress_threshold,
            suppress_classes=suppress_classes,
            class_thresholds=class_thresholds,
            history_frames=history_frames,
            class_hangover_frames=class_hangover_frames,
        )
        self.class_hangover = self.gate.class_hangover
        self.history_frames = self.gate.history_frames

    def reset(self) -> None:
        self.session.reset()
        self.gate.reset()

    def push_audio(self, pcm_16k_chunk: np.ndarray) -> np.ndarray:
        """Advance streaming cue session and hangover buffer without evaluating VAD; returns effective cue max [7]."""
        preds = self.session.push_pcm(pcm_16k_chunk)
        for p in preds:
            self.gate.push_frame(p.raw_probs)
        return self.gate.effective_probs()

    def step(self, pcm_16k_chunk: np.ndarray, silero_vad_prob: float) -> tuple[bool, np.ndarray]:
        """Push an audio chunk alongside Silero-VAD's current probability; returns (allow_barge_in, effective_cue_probs)."""
        cue_max = self.push_audio(pcm_16k_chunk)
        allow = self.gate.allow_barge_in(silero_vad_prob, cue_max)
        return allow, cue_max
