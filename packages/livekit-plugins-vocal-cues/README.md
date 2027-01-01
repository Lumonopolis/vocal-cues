# livekit-plugins-vocal-cues

Self-hosted non-speech barge-in gate and interruption detector for LiveKit Agents (`>=1.9.7`), backed by the zero-ONNX-Runtime C99 `vocal-cues` kernel (`18-53 KiB` per-call slab state, shared read-only `.vcbin` mmap across calls).

## Install

```bash
pip install livekit-plugins-vocal-cues
# Optional: pair with FireRedVAD (Stream-VAD, Apache-2.0)
pip install "livekit-plugins-vocal-cues[firered]"
```

## 1. Self-Hosted Interruption Detector (`turn_handling`)

Use `vocal_cues.InterruptionDetector` in place of cloud-hosted adaptive interruption to block coughs, sneezes, throat-clearing, sniffs, sighs, singing/music, crying, and room alerts from interrupting agent speech:

```python
from livekit.agents import AgentSession
from livekit.plugins import silero, vocal_cues

session = AgentSession(
    vad=silero.VAD.load(),
    stt=...,
    llm=...,
    tts=...,
    turn_handling={
        "interruption": {
            "mode": vocal_cues.InterruptionDetector(),
        }
    },
)
```

Pass `suppress_laughter=True` if user chuckles during agent speech should also avoid interrupting playback.

## 2. Gated VAD Wrapper (`vad=vocal_cues.VAD(...)`)

Wrap any LiveKit `VAD` (`silero.VAD`, `vocal_cues.FireRedVAD`, or custom) to filter non-speech vocal cues and distractors before `START_OF_SPEECH` fires during both listening and agent playback:

```python
from livekit.agents import AgentSession
from livekit.plugins import silero, vocal_cues

session = AgentSession(
    vad=vocal_cues.VAD(base_vad=silero.VAD.load()),
    stt=...,
    llm=...,
    tts=...,
)
```

## 3. Pairing with FireRedVAD (`Stream-VAD`, Apache-2.0)

```python
from livekit.plugins import vocal_cues

base_vad = vocal_cues.FireRedVAD.load("/path/to/fire_red_vad.onnx")
gated_vad = vocal_cues.VAD(base_vad=base_vad)
```

## Scope

`vocal-cues` filters non-speech vocalizations and acoustic distractors locally on CPU with no cloud calls or proprietary licenses. It does not classify lexical spoken backchannels such as `"yeah"` or `"okay"`.
