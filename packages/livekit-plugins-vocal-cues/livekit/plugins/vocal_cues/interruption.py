# Copyright 2026 Lumonopolis
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Self-hosted zero-ORT non-speech interruption detector for LiveKit Agents.

Pass :class:`InterruptionDetector` as ``turn_handling={"interruption": {"mode": detector}}``
on ``AgentSession`` or ``Agent``. While the agent speaks, every 20 ms user audio chunk runs
through the shared C99 ``vocal-cues`` kernel (18-53 KiB per-call slab state, zero ONNX
Runtime). Genuine overlapping speech confirms ``is_interruption=True``; non-speech vocal
cues and room distractors (cough, sneeze, throat-clearing, sniff, sigh, breathing, crying,
singing/music, alerts, and optional laughter) hold interruption until the overlap ends
(``is_interruption=False``) or clean speech takes over mid-overlap.

Scope note: ``vocal-cues`` filters non-speech acoustic cues and room distractors locally
without cloud calls or licenses; it does not classify lexical spoken backchannels such as
"yeah" or "okay".
"""

from __future__ import annotations

import array
import asyncio
import math
import struct
import time
from collections.abc import AsyncIterator, Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from livekit import rtc
from livekit.agents import inference, utils
from livekit.agents.inference import (
    AgentSpeechEndedEvent,
    AgentSpeechStartedEvent,
    InterruptionDataFrameType,
    InterruptionDetectionError,
    OverlappingSpeechEvent,
    OverlapSpeechEndedEvent,
    OverlapSpeechStartedEvent,
)
from livekit.agents.metrics.base import InterruptionMetrics, Metadata
from livekit.agents.types import DEFAULT_API_CONNECT_OPTIONS, APIConnectOptions
from livekit.agents.utils import aio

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

from .log import logger

_CHUNK_SAMPLES = 320  # 20 ms @ 16 kHz
_CHUNK_BYTES_I16 = _CHUNK_SAMPLES * 2
_MIN_ACTIVE_RMS = 0.003


@dataclass(frozen=True)
class _DetectorOptions:
    backend_kind: str
    model_path: Path
    min_confirm_frames: int
    share_weights: bool
    gate_kwargs: dict[str, Any]
    on_cue_suppressed: Callable[[str, float], None] | None


class _Pcm16kChunker:
    """Zero-NumPy 320-sample (20 ms @ 16 kHz) chunker for LiveKit rtc.AudioFrame streams."""

    def __init__(self, *, is_native: bool) -> None:
        self._is_native = is_native
        self._i16_buf = bytearray()
        self._f32_buf = array.array("f")

    def reset(self) -> None:
        self._i16_buf.clear()
        del self._f32_buf[:]

    def push(self, frame: rtc.AudioFrame) -> list[tuple[Any, float | None]]:
        """Normalize `frame` and emit exact 320-sample chunks paired with optional RMS."""
        sr = int(frame.sample_rate)
        ch = int(frame.num_channels)
        raw = frame.data
        chunks: list[tuple[Any, float | None]] = []

        if self._is_native and sr == 16000 and ch == 1 and not self._f32_buf:
            self._i16_buf.extend(memoryview(raw).cast("B"))
            n_full = len(self._i16_buf) // _CHUNK_BYTES_I16
            if n_full > 0:
                for i in range(n_full):
                    seg = bytes(
                        self._i16_buf[i * _CHUNK_BYTES_I16 : (i + 1) * _CHUNK_BYTES_I16]
                    )
                    chunks.append((seg, None))
                del self._i16_buf[: n_full * _CHUNK_BYTES_I16]
            return chunks

        if self._i16_buf:
            n_s = len(self._i16_buf) // 2
            if n_s > 0:
                sc = 1.0 / 32768.0
                vals = struct.unpack_from(f"<{n_s}h", self._i16_buf)
                self._f32_buf.extend(v * sc for v in vals)
            self._i16_buf.clear()

        if self._is_native:
            pcm, n_samples = pcm_to_native_16k(raw, sample_rate=sr, num_channels=ch)
        else:
            pcm = pcm_to_float32_16k(raw, sample_rate=sr, num_channels=ch)
            n_samples = int(pcm.size)
        if n_samples <= 0:
            return chunks

        if isinstance(pcm, array.array) and pcm.typecode == "f":
            self._f32_buf.extend(pcm)
        elif isinstance(pcm, (bytes, bytearray)):
            n_s = len(pcm) // 2
            sc = 1.0 / 32768.0
            self._f32_buf.extend(v * sc for v in struct.unpack_from(f"<{n_s}h", pcm))
        else:
            self._f32_buf.extend(float(v) for v in pcm)

        n_full = len(self._f32_buf) // _CHUNK_SAMPLES
        if n_full > 0:
            for i in range(n_full):
                seg = self._f32_buf[i * _CHUNK_SAMPLES : (i + 1) * _CHUNK_SAMPLES]
                chunks.append((seg, None))
            del self._f32_buf[: n_full * _CHUNK_SAMPLES]
        return chunks


def _chunk_rms(chunk: Any) -> float:
    if isinstance(chunk, (bytes, bytearray)):
        n = len(chunk) // 2
        if n == 0:
            return 0.0
        vals = struct.unpack_from(f"<{n}h", chunk)
        inv = 1.0 / 32768.0
        return math.sqrt(sum((v * inv) * (v * inv) for v in vals) / n)
    n = len(chunk)
    if n == 0:
        return 0.0
    return math.sqrt(sum(float(v) * float(v) for v in chunk) / n)


class InterruptionDetector(inference.InterruptionDetector):
    """Self-hosted LiveKit interruption detector powered by the zero-ORT C99 vocal-cues kernel.

    Example:
        ```python
        from livekit.agents import AgentSession
        from livekit.plugins import silero, vocal_cues

        session = AgentSession(
            vad=silero.VAD.load(),
            stt=...,
            llm=...,
            tts=...,
            turn_handling={"interruption": {"mode": vocal_cues.InterruptionDetector()}},
        )
        ```
    """

    def __init__(
        self,
        *,
        model_path: str | Path | None = None,
        backend: BackendMode = "auto",
        min_confirm_frames: int = 2,
        suppress_laughter: bool = False,
        vad_threshold: float = DEFAULT_VAD_THRESHOLD,
        cue_suppress_threshold: float | None = None,
        suppress_classes: tuple[str, ...] = DEFAULT_GATE_SUPPRESS_CLASSES,
        history_frames: int = 6,
        class_thresholds: dict[str, float] | None = None,
        class_hangover_frames: dict[str, int] | None = DEFAULT_CLASS_HANGOVER_FRAMES,
        speech_confirm_threshold: float | None = DEFAULT_SPEECH_CONFIRM_THRESHOLD,
        speech_override_threshold: float | None = DEFAULT_SPEECH_OVERRIDE_THRESHOLD,
        speech_override_classes: tuple[str, ...] = DEFAULT_SPEECH_OVERRIDE_CLASSES,
        share_weights: bool = True,
        on_cue_suppressed: Callable[[str, float], None] | None = None,
    ) -> None:
        """Initialize the self-hosted vocal-cues interruption detector.

        Args:
            model_path: Path to a `.vcbin` (native C99, default) or `.onnx` weights file.
                Auto-resolved when omitted.
            backend: `"auto"` (native `.vcbin` preferred, zero ORT), `"native"`, or `"onnx"`.
            min_confirm_frames: Number of consecutive clean 20 ms speech frames required to
                confirm an overlapping speech interruption (`2` = 40 ms).
            suppress_laughter: When True, also treat user laughter/chuckles during agent speech
                as non-interrupting cues.
            vad_threshold: Companion gate VAD threshold (fixed to 1.0 during active overlaps).
            cue_suppress_threshold: Optional global scalar override for per-class cue thresholds.
            suppress_classes: Cue classes that hold interruption during agent speech.
            history_frames: Causal cue hangover window in 20 ms frames.
            class_thresholds: Optional per-class probability threshold overrides.
            class_hangover_frames: Per-class causal hangover durations in 20 ms frames.
            speech_confirm_threshold: Minimum `speech_present` probability required to confirm
                speech when no explicit cue fires.
            speech_override_threshold: High `speech_present` threshold allowing speech over
                background music/singing or breathing.
            speech_override_classes: Cue classes that high speech probability may override.
            share_weights: Share one read-only `.vcbin` mmap (or ONNX session) across calls.
            on_cue_suppressed: Optional callback `(cue_label, prob)` invoked once per overlap
                when a non-speech cue holds interruption.
        """
        super().__init__()
        if min_confirm_frames < 1:
            raise ValueError("min_confirm_frames must be >= 1")

        eff_suppress = (
            tuple(dict.fromkeys((*suppress_classes, "laughter")))
            if suppress_laughter
            else tuple(suppress_classes)
        )
        kind, resolved_path = resolve_companion_backend(model_path, backend=backend)
        prewarm_companion_backend(
            kind, resolved_path, share_session=bool(share_weights)
        )

        self._model_name = resolved_path.stem
        self._backend_kind = kind
        self._opts = _DetectorOptions(
            backend_kind=kind,
            model_path=resolved_path,
            min_confirm_frames=int(min_confirm_frames),
            share_weights=bool(share_weights),
            gate_kwargs={
                "vad_threshold": vad_threshold,
                "cue_suppress_threshold": cue_suppress_threshold,
                "suppress_classes": eff_suppress,
                "history_frames": history_frames,
                "class_thresholds": class_thresholds,
                "class_hangover_frames": class_hangover_frames,
                "speech_confirm_threshold": speech_confirm_threshold,
                "speech_override_threshold": speech_override_threshold,
                "speech_override_classes": speech_override_classes,
                "share_session": bool(share_weights),
            },
            on_cue_suppressed=on_cue_suppressed,
        )

    @property
    def model(self) -> str:
        return self._model_name

    @property
    def provider(self) -> str:
        return "vocal-cues"

    @property
    def backend(self) -> str:
        return self._backend_kind

    def stream(
        self, *, conn_options: APIConnectOptions = DEFAULT_API_CONNECT_OPTIONS
    ) -> InterruptionDetectorStream:
        """Open a per-session interruption stream backed by one compact C99 slab slot."""
        del conn_options
        return InterruptionDetectorStream(detector=self, opts=self._opts)


class InterruptionDetectorStream:
    """Per-session streaming interruption detector emitting one verdict per overlap."""

    def __init__(
        self, *, detector: InterruptionDetector, opts: _DetectorOptions
    ) -> None:
        self._detector = detector
        self._opts = opts
        self._is_native = opts.backend_kind == "native"
        self._companion = create_companion_gate(
            opts.backend_kind, opts.model_path, **opts.gate_kwargs
        )
        self._chunker = _Pcm16kChunker(is_native=self._is_native)
        self._input_ch = aio.Chan[InterruptionDataFrameType]()
        self._event_ch = aio.Chan[OverlappingSpeechEvent]()

        self._bot_speaking = False
        self._overlap_started_at: float | None = None
        self._clean_streak = 0
        self._last_probability = 0.0
        self._prediction_duration = 0.0
        self._overlap_requests = 0
        self._overlap_top_cue: tuple[str, float] | None = None
        self._require_rms = opts.gate_kwargs.get("speech_confirm_threshold") is None

        self.suppressed_overlaps = 0
        self.confirmed_interruptions = 0

        self._task = asyncio.create_task(
            self._run(), name="vocal_cues.InterruptionDetectorStream"
        )
        self._task.add_done_callback(lambda _: self._event_ch.close())

    def push_frame(self, frame: InterruptionDataFrameType) -> None:
        if self._input_ch.closed:
            raise RuntimeError("vocal_cues.InterruptionDetectorStream input ended")
        self._input_ch.send_nowait(frame)

    def flush(self) -> None:
        pass

    def end_input(self) -> None:
        self._input_ch.close()

    async def aclose(self) -> None:
        self._input_ch.close()
        await aio.cancel_and_wait(self._task)
        self._event_ch.close()
        self._companion.reset()
        self._chunker.reset()

    def __aiter__(self) -> AsyncIterator[OverlappingSpeechEvent]:
        return self

    async def __anext__(self) -> OverlappingSpeechEvent:
        try:
            return await self._event_ch.__anext__()
        except StopAsyncIteration:
            if not self._task.cancelled() and (exc := self._task.exception()):
                raise exc from None
            raise

    @utils.log_exceptions(logger=logger)
    async def _run(self) -> None:
        try:
            await self._process_input()
        except Exception as exc:  # noqa: BLE001
            logger.exception("vocal-cues interruption processing failed")
            await self._fail(exc)

    def _score_chunk(self, chunk: Any) -> tuple[bool, str | None, float, float]:
        if self._is_native:
            allow, eff = self._companion.step(chunk, 1.0)
        else:
            import numpy as np

            arr = np.asarray(chunk, dtype=np.float32)
            allow, eff = self._companion.step(arr, 1.0)
        sp = self._companion.gate.effective_speech_prob()
        sup_cls, sup_prob = self._companion.gate.suppressing_cue(eff, speech_prob=sp)
        if allow and self._require_rms and _chunk_rms(chunk) < _MIN_ACTIVE_RMS:
            allow = False
        prob = (
            float(sp)
            if sp is not None
            else (1.0 if allow else max(0.0, 1.0 - float(sup_prob)))
        )
        return bool(allow), sup_cls, float(sup_prob), prob

    async def _process_input(self) -> None:
        async for item in self._input_ch:
            if isinstance(item, AgentSpeechStartedEvent):
                if not self._bot_speaking:
                    self._companion.reset()
                    self._chunker.reset()
                self._bot_speaking = True
                self._overlap_started_at = None
                self._clean_streak = 0
                self._last_probability = 0.0
                self._overlap_requests = 0
                self._overlap_top_cue = None
            elif isinstance(item, AgentSpeechEndedEvent):
                if self._overlap_started_at is not None:
                    self._emit(is_interruption=False, agent_ended=True)
                self._bot_speaking = False
                self._clean_streak = 0
                self._last_probability = 0.0
                self._overlap_top_cue = None
                self._companion.reset()
                self._chunker.reset()
            elif isinstance(item, OverlapSpeechStartedEvent):
                if self._bot_speaking:
                    self._overlap_started_at = item.started_at
                    self._overlap_requests = 0
                    self._overlap_top_cue = None
                    self._clean_streak = 0
            elif isinstance(item, OverlapSpeechEndedEvent):
                self._clean_streak = 0
                if self._overlap_started_at is not None:
                    self._emit(
                        is_interruption=False,
                        detected_at=item.ended_at,
                        agent_ended=item.agent_ended,
                    )
            elif isinstance(item, rtc.AudioFrame):
                if not self._bot_speaking:
                    continue
                chunks = self._chunker.push(item)
                if not chunks:
                    continue
                for chunk, _ in chunks:
                    t0 = time.perf_counter()
                    allow, sup_cls, sup_prob, prob = self._score_chunk(chunk)
                    self._prediction_duration = time.perf_counter() - t0
                    self._last_probability = prob
                    if self._overlap_started_at is not None:
                        self._overlap_requests += 1
                    if allow:
                        self._clean_streak += 1
                        if (
                            self._overlap_started_at is not None
                            and self._clean_streak >= self._opts.min_confirm_frames
                        ):
                            self._emit(is_interruption=True)
                    else:
                        self._clean_streak = 0
                        if (
                            self._overlap_started_at is not None
                            and sup_cls is not None
                            and (
                                self._overlap_top_cue is None
                                or sup_prob > self._overlap_top_cue[1]
                            )
                        ):
                            self._overlap_top_cue = (sup_cls, sup_prob)

    async def _fail(self, error: Exception) -> None:
        self._detector.emit(
            "error",
            InterruptionDetectionError(
                label=self._detector.label,
                error=error,
                recoverable=False,
            ),
        )
        async for _ in self._input_ch:
            pass

    def _emit(
        self,
        *,
        is_interruption: bool,
        detected_at: float | None = None,
        agent_ended: bool = False,
    ) -> None:
        started_at = self._overlap_started_at
        self._overlap_started_at = None
        self._clean_streak = 0
        detected_at = detected_at if detected_at is not None else time.time()
        delay = max(0.0, detected_at - started_at) if started_at is not None else 0.0
        reqs = max(1, self._overlap_requests)
        ev = OverlappingSpeechEvent(
            detected_at=detected_at,
            is_interruption=is_interruption,
            agent_ended=agent_ended,
            overlap_started_at=started_at,
            probability=self._last_probability,
            prediction_duration=self._prediction_duration,
            total_duration=self._prediction_duration,
            detection_delay=delay,
            num_requests=reqs,
        )
        if is_interruption:
            self.confirmed_interruptions += 1
        elif not agent_ended:
            self.suppressed_overlaps += 1
            if (
                self._opts.on_cue_suppressed is not None
                and self._overlap_top_cue is not None
            ):
                self._opts.on_cue_suppressed(
                    self._overlap_top_cue[0], self._overlap_top_cue[1]
                )
        self._overlap_top_cue = None

        self._event_ch.send_nowait(ev)
        self._detector.emit("overlapping_speech", ev)
        self._detector.emit(
            "metrics_collected",
            InterruptionMetrics(
                timestamp=time.time(),
                total_duration=ev.total_duration,
                prediction_duration=ev.prediction_duration,
                detection_delay=ev.detection_delay,
                num_interruptions=1 if is_interruption else 0,
                num_backchannels=1 if (not is_interruption and not agent_ended) else 0,
                num_requests=ev.num_requests,
                metadata=Metadata(
                    model_name=self._detector.model,
                    model_provider=self._detector.provider,
                ),
            ),
        )
