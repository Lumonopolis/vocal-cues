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

"""Native LiveKit Agents VAD wrappers: zero-ORT vocal-cues gate + optional FireRedVAD."""

from __future__ import annotations

import asyncio
import time
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from livekit import rtc
from livekit.agents import utils
from livekit.agents import vad as lk_vad

from vocal_cues.integrations._audio import pcm_to_float32_16k
from vocal_cues.integrations.livekit import VocalCuesVAD as VAD
from vocal_cues.integrations.livekit import VocalCuesVADStream as VADStream

from .log import logger

__all__ = ["VAD", "FireRedVAD", "FireRedVADStream", "VADStream"]

_FIRERED_SR = 16000
_FIRERED_SHIFT = 160  # 10 ms
_FIRERED_HOP_S = 0.010


@dataclass
class _FireRedOptions:
    model_path: Path
    cmvn_path: Path | None
    min_speech_duration: float
    min_silence_duration: float
    prefix_padding_duration: float
    activation_threshold: float
    smooth_window_size: int
    threads: int
    share_session: bool


class FireRedVAD(lk_vad.VAD):
    """Native LiveKit Agents VAD backed by FireRedVAD (Stream-VAD, Apache-2.0) ONNX.

    Composes directly with :class:`VAD` (``vocal_cues.VAD(base_vad=FireRedVAD.load(...))``)
    and :class:`InterruptionDetector`.
    """

    def __init__(self, *, opts: _FireRedOptions) -> None:
        super().__init__(
            capabilities=lk_vad.VADCapabilities(update_interval=_FIRERED_HOP_S)
        )
        self._opts = opts
        from vocal_cues.integrations.firered import get_shared_firered_session

        if opts.share_session:
            get_shared_firered_session(
                opts.model_path, threads=opts.threads, share_session=True
            )

    @classmethod
    def load(
        cls,
        model_path: str | Path | None = None,
        *,
        cmvn_path: str | Path | None = None,
        min_speech_duration: float = 0.06,
        min_silence_duration: float = 0.30,
        prefix_padding_duration: float = 0.20,
        activation_threshold: float = 0.50,
        smooth_window_size: int = 1,
        threads: int = 1,
        share_session: bool = True,
    ) -> FireRedVAD:
        """Load a streaming FireRedVAD ONNX model (`fire_red_vad.onnx` or `fireredvad_stream_vad_with_cache.onnx`)."""
        from vocal_cues.integrations.firered import (
            parse_kaldi_cmvn,
            resolve_default_firered_model,
        )

        resolved = resolve_default_firered_model(model_path)
        resolved_cmvn: Path | None = None
        if cmvn_path is not None:
            resolved_cmvn = Path(cmvn_path)
            if not resolved_cmvn.is_file():
                raise FileNotFoundError(
                    f"FireRedVAD CMVN file not found: {resolved_cmvn}"
                )
            parse_kaldi_cmvn(resolved_cmvn)
        opts = _FireRedOptions(
            model_path=resolved,
            cmvn_path=resolved_cmvn,
            min_speech_duration=float(min_speech_duration),
            min_silence_duration=float(min_silence_duration),
            prefix_padding_duration=float(prefix_padding_duration),
            activation_threshold=float(activation_threshold),
            smooth_window_size=max(1, int(smooth_window_size)),
            threads=max(1, int(threads)),
            share_session=bool(share_session),
        )
        return cls(opts=opts)

    @property
    def model(self) -> str:
        return self._opts.model_path.stem

    @property
    def provider(self) -> str:
        return "fireredvad"

    @property
    def min_silence_duration(self) -> float:
        return self._opts.min_silence_duration

    def stream(self) -> FireRedVADStream:
        return FireRedVADStream(self, self._opts)


class FireRedVADStream(lk_vad.VADStream):
    """Per-session streaming LiveKit VADStream driven by FireRedVAD (10 ms hop)."""

    def __init__(self, vad: FireRedVAD, opts: _FireRedOptions) -> None:
        self._opts = opts
        super().__init__(vad)

    @utils.log_exceptions(logger=logger)
    async def _main_task(self) -> None:
        import numpy as np

        from vocal_cues.integrations.firered import FireRedVadSession

        session = FireRedVadSession(
            self._opts.model_path,
            cmvn_path=self._opts.cmvn_path,
            threads=self._opts.threads,
            share_session=self._opts.share_session,
            smooth_window_size=self._opts.smooth_window_size,
        )

        loop = asyncio.get_running_loop()
        min_speech_hops = max(1, round(self._opts.min_speech_duration / _FIRERED_HOP_S))
        min_silence_hops = max(
            1, round(self._opts.min_silence_duration / _FIRERED_HOP_S)
        )
        prefix_hops = max(0, round(self._opts.prefix_padding_duration / _FIRERED_HOP_S))
        ring_hops = max(prefix_hops, min_speech_hops)

        pub_speaking = False
        pub_speech_hops = 0
        pub_silence_hops = 0
        pub_current_sample = 0
        pub_timestamp = 0.0
        speech_hops = 0
        silence_hops = 0

        prefix_ring: deque[Any] = deque(maxlen=ring_hops)
        speech_chunks: list[Any] = []
        pcm_carry = np.zeros(0, dtype=np.int16)

        def _make_frame(i16: Any) -> rtc.AudioFrame:
            arr = np.ascontiguousarray(i16, dtype=np.int16)
            return rtc.AudioFrame(
                data=arr.tobytes(),
                sample_rate=_FIRERED_SR,
                num_channels=1,
                samples_per_channel=int(arr.size),
            )

        def _pack_speech_frames() -> list[rtc.AudioFrame]:
            if not speech_chunks:
                return []
            return [_make_frame(np.concatenate(speech_chunks))]

        async for item in self._input_ch:
            if isinstance(item, self._FlushSentinel):
                if pub_speaking:
                    self._event_ch.send_nowait(
                        lk_vad.VADEvent(
                            type=lk_vad.VADEventType.END_OF_SPEECH,
                            samples_index=pub_current_sample,
                            timestamp=pub_timestamp,
                            silence_duration=silence_hops * _FIRERED_HOP_S,
                            speech_duration=max(
                                0.0, (pub_speech_hops - silence_hops) * _FIRERED_HOP_S
                            ),
                            frames=_pack_speech_frames(),
                            speaking=False,
                        )
                    )
                pub_speaking = False
                pub_speech_hops = 0
                pub_silence_hops = 0
                speech_hops = 0
                silence_hops = 0
                prefix_ring.clear()
                speech_chunks.clear()
                pcm_carry = np.zeros(0, dtype=np.int16)
                session.reset()
                continue

            wav_f32 = pcm_to_float32_16k(
                item.data, sample_rate=item.sample_rate, num_channels=item.num_channels
            )
            if wav_f32.size == 0:
                continue

            i16 = np.clip(np.round(wav_f32 * 32768.0), -32768, 32767).astype(np.int16)
            pcm_carry = np.concatenate([pcm_carry, i16]) if pcm_carry.size else i16

            while pcm_carry.size >= _FIRERED_SHIFT:
                hop_i16 = pcm_carry[:_FIRERED_SHIFT].copy()
                pcm_carry = pcm_carry[_FIRERED_SHIFT:]
                pub_current_sample += _FIRERED_SHIFT
                pub_timestamp = pub_current_sample / float(_FIRERED_SR)

                t0 = time.perf_counter()
                probs = await loop.run_in_executor(
                    None,
                    lambda h=hop_i16: session.push_pcm(
                        h, sample_rate=_FIRERED_SR, num_channels=1
                    ),
                )
                inf_dur = time.perf_counter() - t0
                if not probs:
                    prefix_ring.append(hop_i16)
                    continue

                p = float(probs[-1])
                if pub_speaking:
                    speech_chunks.append(hop_i16)
                else:
                    prefix_ring.append(hop_i16)

                is_speech = p >= self._opts.activation_threshold
                if pub_speaking:
                    pub_speech_hops += 1
                else:
                    pub_silence_hops += 1

                trailing_sil_hops = 0 if is_speech else (silence_hops + 1)
                self._event_ch.send_nowait(
                    lk_vad.VADEvent(
                        type=lk_vad.VADEventType.INFERENCE_DONE,
                        samples_index=pub_current_sample,
                        timestamp=pub_timestamp,
                        silence_duration=pub_silence_hops * _FIRERED_HOP_S,
                        speech_duration=max(
                            0.0,
                            (pub_speech_hops - trailing_sil_hops) * _FIRERED_HOP_S,
                        ),
                        probability=p,
                        inference_duration=inf_dur,
                        frames=[_make_frame(hop_i16)],
                        speaking=pub_speaking,
                        raw_accumulated_silence=silence_hops * _FIRERED_HOP_S,
                        raw_accumulated_speech=speech_hops * _FIRERED_HOP_S,
                    )
                )

                if is_speech:
                    speech_hops += 1
                    silence_hops = 0
                    if not pub_speaking and speech_hops >= min_speech_hops:
                        pub_speaking = True
                        pub_silence_hops = 0
                        pub_speech_hops = speech_hops
                        keep = max(prefix_hops, speech_hops)
                        speech_chunks = list(prefix_ring)[-keep:]
                        self._event_ch.send_nowait(
                            lk_vad.VADEvent(
                                type=lk_vad.VADEventType.START_OF_SPEECH,
                                samples_index=pub_current_sample,
                                timestamp=pub_timestamp,
                                silence_duration=0.0,
                                speech_duration=pub_speech_hops * _FIRERED_HOP_S,
                                frames=_pack_speech_frames(),
                                speaking=True,
                            )
                        )
                else:
                    silence_hops += 1
                    speech_hops = 0
                    if pub_speaking and silence_hops >= min_silence_hops:
                        pub_speaking = False
                        pub_silence_hops = silence_hops
                        self._event_ch.send_nowait(
                            lk_vad.VADEvent(
                                type=lk_vad.VADEventType.END_OF_SPEECH,
                                samples_index=pub_current_sample,
                                timestamp=pub_timestamp,
                                silence_duration=pub_silence_hops * _FIRERED_HOP_S,
                                speech_duration=max(
                                    0.0,
                                    (pub_speech_hops - silence_hops) * _FIRERED_HOP_S,
                                ),
                                frames=_pack_speech_frames(),
                                speaking=False,
                            )
                        )
                        pub_speech_hops = 0
                        prefix_ring.clear()
                        if prefix_hops > 0:
                            prefix_ring.extend(speech_chunks[-prefix_hops:])
                        speech_chunks.clear()

        if pub_speaking:
            self._event_ch.send_nowait(
                lk_vad.VADEvent(
                    type=lk_vad.VADEventType.END_OF_SPEECH,
                    samples_index=pub_current_sample,
                    timestamp=pub_timestamp,
                    silence_duration=silence_hops * _FIRERED_HOP_S,
                    speech_duration=max(
                        0.0, (pub_speech_hops - silence_hops) * _FIRERED_HOP_S
                    ),
                    frames=_pack_speech_frames(),
                    speaking=False,
                )
            )
