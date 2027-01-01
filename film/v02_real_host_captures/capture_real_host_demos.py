#!/usr/bin/env python3
"""Generate strictly held-out real-host vocal-cues v0.2.0 demo captures.

Builds three commercial-safe (CC0 / CC-BY / CC-BY-SA-4.0) scenarios exclusively
from held-out test/eval splits and records real paired raw-vs-gated outputs from:
  1. pipecat-ai==1.19.0 (SileroVADAnalyzer vs VocalCuesVADAnalyzer, default VADParams)
  2. livekit-agents==1.9.7 (silero.VAD.load() vs VocalCuesVAD.load(), default opts)
  3. TEN-VAD 1.0.6 (TenVad(256, 0.5) raw vs TenVad + vocal-cues v0.2.0 BargeInGate)
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf

SR = 16000
REPO = Path(__file__).resolve().parents[2]
OUT_DIR = Path(__file__).resolve().parent
DATA_ROOT = Path(os.environ.get("VC_DATA_ROOT", str(Path.home() / ".cache/vocal-cues-v02-data")))
MODEL_PATH = Path(
    os.environ.get(
        "VC_MODEL_PATH",
        str(REPO / "demo_bundle/models/vocal_cues_streaming_int8.onnx"),
    )
)


def _read_mono_16k(path: Path, max_s: float | None = None) -> np.ndarray:
    x, sr = sf.read(path, dtype="float32")
    if x.ndim > 1:
        x = x.mean(axis=1)
    assert sr == SR, f"Expected 16 kHz audio, got {sr} for {path}"
    if max_s is not None:
        x = x[: int(round(max_s * SR))]
    return np.ascontiguousarray(x, dtype=np.float32)


def _fade(x: np.ndarray, fade_ms: float = 15.0) -> np.ndarray:
    y = x.copy()
    n = min(int(round(fade_ms * SR / 1000.0)), len(y) // 4)
    if n > 0:
        ramp = 0.5 * (1.0 - np.cos(np.linspace(0.0, np.pi, n, dtype=np.float32)))
        y[:n] *= ramp
        y[-n:] *= ramp[::-1]
    return y


def _rms_norm(x: np.ndarray, target_dbfs: float = -20.0, peak_cap: float = 0.85) -> np.ndarray:
    rms = float(np.sqrt(np.mean(x * x) + 1e-12))
    target = 10.0 ** (target_dbfs / 20.0)
    y = x * (target / rms)
    peak = float(np.max(np.abs(y)) + 1e-12)
    if peak > peak_cap:
        y = y * (peak_cap / peak)
    return y.astype(np.float32)


def _convolve_rir(speech: np.ndarray, rir_path: Path) -> np.ndarray:
    rir = _read_mono_16k(rir_path)
    peak_idx = int(np.argmax(np.abs(rir)))
    rir = rir[peak_idx : peak_idx + int(1.5 * SR)]
    rir = rir / (float(np.sqrt(np.sum(rir * rir))) + 1e-12)
    n_fft = 1 << int(np.ceil(np.log2(len(speech) + len(rir) - 1)))
    wet = np.fft.irfft(np.fft.rfft(speech, n_fft) * np.fft.rfft(rir, n_fft), n_fft)
    wet = wet[: len(speech) + int(0.45 * SR)].astype(np.float32)
    return _fade(_rms_norm(wet, target_dbfs=-19.0))


def _loop_smooth(x: np.ndarray, target_s: float, xfade_s: float = 0.25) -> np.ndarray:
    need = int(round(target_s * SR))
    if len(x) >= need:
        return _fade(x[:need])
    xf = int(round(xfade_s * SR))
    out = x.copy()
    while len(out) < need:
        a = out[-xf:]
        b = x[:xf]
        w = np.linspace(0.0, 1.0, xf, dtype=np.float32)
        blend = a * (1.0 - w) + b * w
        out = np.concatenate([out[:-xf], blend, x[xf:]])
    return _fade(out[:need])


def _compose_sequential(items: list[tuple[np.ndarray, dict[str, Any]]], lead_s: float = 0.6, gap_s: float = 0.75, tail_s: float = 0.8) -> tuple[np.ndarray, list[dict[str, Any]]]:
    parts: list[np.ndarray] = [np.zeros(int(round(lead_s * SR)), dtype=np.float32)]
    segs: list[dict[str, Any]] = []
    t = lead_s
    for idx, (clip, meta) in enumerate(items):
        clip_f = _fade(clip)
        dur = len(clip_f) / SR
        segs.append({**meta, "start_s": round(t, 3), "end_s": round(t + dur, 3)})
        parts.append(clip_f)
        t += dur
        if idx < len(items) - 1:
            parts.append(np.zeros(int(round(gap_s * SR)), dtype=np.float32))
            t += gap_s
    parts.append(np.zeros(int(round(tail_s * SR)), dtype=np.float32))
    wav = np.clip(np.concatenate(parts), -0.98, 0.98).astype(np.float32)
    return wav, segs


def build_scenarios() -> list[dict[str, Any]]:
    # Scenario 1: Messy room gauntlet (cough, sneeze, singing, dog bark, unseen OpenRIR reverberant speech)
    s1_items = [
        (
            _rms_norm(_read_mono_16k(DATA_ROOT / "vocalsound/wav16k/test/m2047_0_cough.wav", 2.3), -18.5),
            {"kind": "cough", "expected_barge_in": False, "dataset": "VocalSound (test)", "clip_id": "m2047_0_cough", "license": "CC-BY-SA-4.0"},
        ),
        (
            _rms_norm(_read_mono_16k(DATA_ROOT / "vocalsound/wav16k/test/m0750_0_sneeze.wav", 2.3), -18.5),
            {"kind": "sneeze", "expected_barge_in": False, "dataset": "VocalSound (test)", "clip_id": "m0750_0_sneeze", "license": "CC-BY-SA-4.0"},
        ),
        (
            _rms_norm(_read_mono_16k(DATA_ROOT / "fsd50k/wav16k/eval/371355.wav", 3.2), -18.5),
            {"kind": "music_singing", "expected_barge_in": False, "dataset": "FSD50K (eval)", "clip_id": "fsd_371355", "license": "CC0-1.0"},
        ),
        (
            _rms_norm(_read_mono_16k(DATA_ROOT / "fsd50k/wav16k/eval/262520.wav", 2.6), -18.0),
            {"kind": "dog_growl", "expected_barge_in": False, "dataset": "FSD50K (eval, 'Dog Growling at Microphone.wav' by va7mjl)", "clip_id": "fsd_262520", "license": "CC-BY-3.0"},
        ),
        (
            _convolve_rir(
                _read_mono_16k(DATA_ROOT / "librispeech/flac16k/test_clean/8463-287645-0014.flac"),
                DATA_ROOT / "rirs_test/0160_homula_rir__polimi_seminar_room__0018.wav",
            ),
            {
                "kind": "reverb_speech",
                "expected_barge_in": True,
                "dataset": "LibriSpeech (test-clean) + OpenRIR-CCBY (test: homula_rir__polimi_seminar_room, RT60=0.82s)",
                "clip_id": "8463-287645-0014 + 0160_homula_rir__polimi_seminar_room__0018",
                "license": "CC-BY-4.0",
            },
        ),
    ]
    wav1, segs1 = _compose_sequential(s1_items)

    # Scenario 2: Continuous background singing, then human speaks directly over the SAME music bed (+10 dB SNR)
    music_bed = _rms_norm(_loop_smooth(_read_mono_16k(DATA_ROOT / "fsd50k/wav16k/eval/371355.wav"), 9.2), -22.5)
    speech_over = _fade(_rms_norm(_read_mono_16k(DATA_ROOT / "librispeech/flac16k/test_clean/7729-102255-0013.flac"), -12.5))
    lead2, tail2 = 0.5, 0.8
    total2 = int(round((lead2 + 9.2 + tail2) * SR))
    wav2 = np.zeros(total2, dtype=np.float32)
    m0 = int(round(lead2 * SR))
    wav2[m0 : m0 + len(music_bed)] += music_bed
    s0 = int(round(5.0 * SR))
    wav2[s0 : s0 + len(speech_over)] += speech_over
    wav2 = np.clip(wav2, -0.95, 0.95).astype(np.float32)
    segs2 = [
        {
            "kind": "music_singing_only",
            "expected_barge_in": False,
            "start_s": round(lead2, 3),
            "end_s": 5.0,
            "dataset": "FSD50K (eval)",
            "clip_id": "fsd_371355",
            "license": "CC0-1.0",
        },
        {
            "kind": "speech_over_music",
            "expected_barge_in": True,
            "start_s": 5.0,
            "end_s": round(5.0 + len(speech_over) / SR, 3),
            "dataset": "LibriSpeech (test-clean) over FSD50K singing (eval) (+10 dB SNR)",
            "clip_id": "7729-102255-0013 + fsd_371355",
            "license": "CC-BY-4.0 / CC0-1.0",
        },
        {
            "kind": "music_singing_tail",
            "expected_barge_in": False,
            "start_s": round(5.0 + len(speech_over) / SR, 3),
            "end_s": round(lead2 + 9.2, 3),
            "dataset": "FSD50K (eval)",
            "clip_id": "fsd_371355",
            "license": "CC0-1.0",
        },
    ]

    # Scenario 3: Throat clear + dog bark vs unseen classroom-reverb caller
    s3_items = [
        (
            _rms_norm(_read_mono_16k(DATA_ROOT / "vocalsound/wav16k/test/f1941_1_throatclearing.wav", 2.3), -18.5),
            {"kind": "throat_clearing", "expected_barge_in": False, "dataset": "VocalSound (test)", "clip_id": "f1941_1_throatclearing", "license": "CC-BY-SA-4.0"},
        ),
        (
            _rms_norm(_read_mono_16k(DATA_ROOT / "fsd50k/wav16k/eval/394223.wav", 2.8), -17.5),
            {"kind": "dog_bark", "expected_barge_in": False, "dataset": "FSD50K (eval)", "clip_id": "fsd_394223", "license": "CC0-1.0"},
        ),
        (
            _convolve_rir(
                _read_mono_16k(DATA_ROOT / "librispeech/flac16k/test_clean/260-123440-0005.flac"),
                DATA_ROOT / "rirs_test/0063_but_reverbdb__vut_fit_c236__0017.wav",
            ),
            {
                "kind": "reverb_speech",
                "expected_barge_in": True,
                "dataset": "LibriSpeech (test-clean) + OpenRIR-CCBY (test: but_reverbdb__vut_fit_c236, RT60=0.91s)",
                "clip_id": "260-123440-0005 + 0063_but_reverbdb__vut_fit_c236__0017",
                "license": "CC-BY-4.0",
            },
        ),
    ]
    wav3, segs3 = _compose_sequential(s3_items)

    return [
        {
            "id": "01_messy_room_gauntlet",
            "title": "Messy room gauntlet: cough, sneeze, singing, dog growl, then unseen reverberant speech",
            "wav": wav1,
            "segments": segs1,
        },
        {
            "id": "02_singing_then_speech_override",
            "title": "Continuous background singing, then caller speaks over the same music bed",
            "wav": wav2,
            "segments": segs2,
        },
        {
            "id": "03_throat_bark_vs_reverb_caller",
            "title": "Throat clearing and dog bark vs unseen reverberant caller",
            "wav": wav3,
            "segments": segs3,
        },
    ]


def _seg_kind_at(t_s: float, segments: list[dict[str, Any]]) -> tuple[str, bool]:
    for s in segments:
        if s["start_s"] <= t_s <= s["end_s"]:
            return s["kind"], bool(s["expected_barge_in"])
    for s in segments:
        if s["start_s"] - 0.08 <= t_s <= s["end_s"] + 0.35:
            return s["kind"], bool(s["expected_barge_in"])
    return "silence", False


def _worker_pipecat(wav_path: Path) -> dict[str, Any]:
    import pipecat
    from pipecat.audio.vad.silero import SileroVADAnalyzer
    from pipecat.audio.vad.vad_analyzer import VADState
    from vocal_cues.integrations.pipecat import VocalCuesVADAnalyzer

    x, sr = sf.read(wav_path, dtype="float32")
    assert sr == SR
    pcm16 = np.clip(x * 32767.0, -32768, 32767).astype(np.int16)

    async def run_one(gated: bool) -> dict[str, Any]:
        suppressed: list[dict[str, Any]] = []
        t_cur = [0.0]
        if gated:
            def _cb(cue: str, cue_prob: float, vad_prob: float) -> None:
                suppressed.append({"t_s": round(t_cur[0], 3), "cue": cue, "cue_prob": round(float(cue_prob), 3), "vad_prob": round(float(vad_prob), 3)})
            ana = VocalCuesVADAnalyzer(
                base_vad=SileroVADAnalyzer(),
                streaming_onnx_path=MODEL_PATH,
                on_cue_suppressed=_cb,
            )
        else:
            ana = SileroVADAnalyzer()
        ana.set_sample_rate(SR)
        chunk_n = ana.num_frames_required()
        transitions: list[dict[str, Any]] = []
        speaking_starts: list[float] = []
        speaking_spans: list[list[float]] = []
        prev_state = VADState.QUIET
        in_speech = False
        span_start: float | None = None
        for i in range(0, len(pcm16) - chunk_n + 1, chunk_n):
            t_s = (i + chunk_n) / SR
            t_cur[0] = t_s
            st = await ana.analyze_audio(pcm16[i : i + chunk_n].tobytes())
            if st != prev_state:
                transitions.append({"t_s": round(t_s, 3), "from": prev_state.name, "to": st.name})
                # Match Pipecat VADController._handle_vad: new turn starts only after QUIET (not STOPPING -> SPEAKING)
                if st == VADState.SPEAKING and not in_speech:
                    in_speech = True
                    speaking_starts.append(round(t_s, 3))
                    span_start = round(t_s, 3)
                elif st == VADState.QUIET and in_speech:
                    in_speech = False
                    if span_start is not None:
                        speaking_spans.append([span_start, round(t_s, 3)])
                        span_start = None
                prev_state = st
        if in_speech and span_start is not None:
            speaking_spans.append([span_start, round(len(pcm16) / SR, 3)])
        return {
            "speaking_starts_s": speaking_starts,
            "speaking_spans_s": speaking_spans,
            "transitions": transitions,
            "suppressed_frames": int(getattr(ana, "suppressed_frames", 0)),
            "suppressed_events": suppressed,
        }

    async def both() -> dict[str, Any]:
        return {
            "runtime": f"pipecat-ai=={pipecat.__version__}",
            "raw_silero": await run_one(False),
            "gated_vocal_cues": await run_one(True),
        }

    return asyncio.run(both())


def _worker_livekit(wav_path: Path) -> dict[str, Any]:
    import livekit.agents
    from livekit import rtc
    from livekit.plugins import silero
    from vocal_cues.integrations.livekit import VocalCuesVAD

    x, sr = sf.read(wav_path, dtype="float32")
    assert sr == SR
    pcm16 = np.clip(x * 32767.0, -32768, 32767).astype(np.int16)

    async def run_one(gated: bool) -> dict[str, Any]:
        suppressed: list[dict[str, Any]] = []
        if gated:
            def _cb(cue: str, cue_prob: float, ev: Any) -> None:
                t_s = float(getattr(ev, "samples_index", 0) or 0) / SR
                suppressed.append({"t_s": round(t_s, 3), "cue": cue, "cue_prob": round(float(cue_prob), 3)})
            vad = VocalCuesVAD.load(
                base_vad=silero.VAD.load(),
                streaming_onnx_path=MODEL_PATH,
                on_cue_suppressed=_cb,
            )
        else:
            vad = silero.VAD.load()
        stream = vad.stream()
        # Push 20 ms AudioFrames (standard LiveKit 320-sample cadence)
        for i in range(0, len(pcm16), 320):
            chunk = pcm16[i : i + 320]
            if len(chunk) < 320:
                chunk = np.pad(chunk, (0, 320 - len(chunk)))
            stream.push_frame(rtc.AudioFrame(data=chunk.tobytes(), sample_rate=SR, num_channels=1, samples_per_channel=320))
        stream.end_input()
        starts: list[float] = []
        ends: list[float] = []
        spans: list[list[float]] = []
        cur_start: float | None = None
        async for ev in stream:
            et = str(getattr(ev.type, "value", ev.type)).lower()
            t_s = round(float(getattr(ev, "samples_index", 0) or 0) / SR, 3)
            if et == "start_of_speech":
                starts.append(t_s)
                cur_start = t_s
            elif et == "end_of_speech":
                ends.append(t_s)
                if cur_start is not None:
                    spans.append([cur_start, t_s])
                    cur_start = None
        if cur_start is not None:
            spans.append([cur_start, round(len(pcm16) / SR, 3)])
        await stream.aclose()
        return {
            "start_of_speech_s": starts,
            "end_of_speech_s": ends,
            "speaking_spans_s": spans,
            "suppressed_starts": int(getattr(stream, "suppressed_count", 0)),
            "suppressed_events": suppressed,
        }

    async def both() -> dict[str, Any]:
        return {
            "runtime": f"livekit-agents=={livekit.agents.__version__}",
            "raw_silero": await run_one(False),
            "gated_vocal_cues": await run_one(True),
        }

    return asyncio.run(both())


def _worker_tenvad_and_vc(wav_path: Path) -> dict[str, Any]:
    from ten_vad import TenVad
    from vocal_cues.decode import BargeInGate, decode_events
    from vocal_cues.runtime import StreamingVocalCuesSession
    from vocal_cues.taxonomy import CLASSES

    x, sr = sf.read(wav_path, dtype="float32")
    assert sr == SR
    pcm16 = np.clip(x * 32767.0, -32768, 32767).astype(np.int16)

    ten = TenVad(256, 0.5)
    ten_probs: list[float] = []
    ten_flags: list[int] = []
    for i in range(0, len(pcm16) - 255, 256):
        p, fl = ten.process(pcm16[i : i + 256])
        ten_probs.append(round(float(p), 4))
        ten_flags.append(int(fl))

    vc = StreamingVocalCuesSession(MODEL_PATH)
    vc.reset()
    frames = []
    for i in range(0, len(x), 320):
        ch = x[i : i + 320]
        if len(ch) < 320:
            ch = np.pad(ch, (0, 320 - len(ch)))
        frames.extend(vc.push_pcm(ch))
    frames.extend(vc.flush())
    cue_mat = np.stack([f.raw_probs for f in frames], axis=0)
    sp_vec = [round(float(f.speech_prob), 4) for f in frames]
    decoded = [e.to_dict() for e in decode_events(cue_mat)]

    # Standard 200 ms start (13 x 16ms) / 200 ms stop hysteresis turns for TEN-VAD raw vs gated
    def _extract_turns(flags: list[int], min_start: int = 12, min_stop: int = 13) -> list[list[float]]:
        spans: list[list[float]] = []
        active = False
        on_run = off_run = 0
        start_s = 0.0
        for k, f in enumerate(flags):
            t_s = (k + 1) * 0.016
            if not active:
                if f:
                    on_run += 1
                    if on_run >= min_start:
                        active = True
                        start_s = round(t_s, 3)
                        off_run = 0
                else:
                    on_run = 0
            else:
                if not f:
                    off_run += 1
                    if off_run >= min_stop:
                        spans.append([start_s, round(t_s, 3)])
                        active = False
                        on_run = 0
                else:
                    off_run = 0
        if active:
            spans.append([start_s, round(len(flags) * 0.016, 3)])
        return spans

    gate = BargeInGate()
    cur = 0
    win = np.zeros(len(CLASSES), dtype=np.float32)
    gated_flags: list[int] = []
    for k, fl in enumerate(ten_flags):
        ef = min(len(frames), round((k + 1) * 16 / 20))
        while cur < ef:
            win = gate.push_frame(frames[cur].raw_probs, frames[cur].speech_prob)
            cur += 1
        gated_flags.append(1 if gate.allow_barge_in(0.9 if fl else 0.0, win) else 0)

    raw_spans = _extract_turns(ten_flags)
    gated_spans = _extract_turns(gated_flags)
    return {
        "runtime": "ten-vad==1.0.6",
        "raw_ten_vad": {
            "active_frames": int(sum(ten_flags)),
            "speaking_starts_s": [s[0] for s in raw_spans],
            "speaking_spans_s": raw_spans,
        },
        "gated_vocal_cues": {
            "active_frames": int(sum(gated_flags)),
            "speaking_starts_s": [s[0] for s in gated_spans],
            "speaking_spans_s": gated_spans,
        },
        "vocal_cues_50hz": {
            "classes": list(CLASSES),
            "decoded_events": decoded,
            "speech_prob_50hz": sp_vec,
            "peak_class_probs": {c: round(float(cue_mat[:, idx].max()), 3) for idx, c in enumerate(CLASSES)},
        },
    }


def _run_worker(python_bin: Path, worker: str, wav_path: Path) -> dict[str, Any]:
    env = os.environ.copy()
    env["PYTHONPATH"] = str(REPO / "python")
    proc = subprocess.run(
        [str(python_bin), str(Path(__file__).resolve()), "--worker", worker, "--wav", str(wav_path)],
        capture_output=True,
        text=True,
        env=env,
        check=True,
    )
    # Grab last JSON line (pipecat logs INFO to stderr/stdout)
    for line in reversed(proc.stdout.splitlines()):
        line = line.strip()
        if line.startswith("{") and line.endswith("}"):
            return json.loads(line)
    raise RuntimeError(f"Worker {worker} produced no JSON.\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}")


def _tally_starts(starts: list[float], segments: list[dict[str, Any]]) -> dict[str, Any]:
    false_hits: list[dict[str, Any]] = []
    speech_hits: list[dict[str, Any]] = []
    for t_s in starts:
        kind, exp = _seg_kind_at(t_s, segments)
        rec = {"t_s": t_s, "segment": kind}
        if exp:
            speech_hits.append(rec)
        else:
            false_hits.append(rec)
    return {"false_barge_ins": len(false_hits), "speech_barge_ins": len(speech_hits), "false_hits": false_hits, "speech_hits": speech_hits}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--worker", choices=["pipecat", "livekit", "tenvad"], default=None)
    ap.add_argument("--wav", type=Path, default=None)
    args = ap.parse_args()

    if args.worker is not None:
        assert args.wav is not None
        if args.worker == "pipecat":
            out = _worker_pipecat(args.wav)
        elif args.worker == "livekit":
            out = _worker_livekit(args.wav)
        else:
            out = _worker_tenvad_and_vc(args.wav)
        print(json.dumps(out, separators=(",", ":")))
        return

    pipecat_py = Path(os.environ.get("VC_PIPECAT_PYTHON", sys.executable))
    livekit_py = Path(os.environ.get("VC_LIVEKIT_PYTHON", sys.executable))
    tenvad_py = Path(os.environ.get("VC_TENVAD_PYTHON", sys.executable))

    scenarios = build_scenarios()
    summary: list[dict[str, Any]] = []
    for sc in scenarios:
        wav_path = OUT_DIR / f"{sc['id']}.wav"
        sf.write(wav_path, sc["wav"], SR, subtype="PCM_16")
        pc = _run_worker(pipecat_py, "pipecat", wav_path)
        lk = _run_worker(livekit_py, "livekit", wav_path)
        tv = _run_worker(tenvad_py, "tenvad", wav_path)

        scorecard = {
            "pipecat_raw": _tally_starts(pc["raw_silero"]["speaking_starts_s"], sc["segments"]),
            "pipecat_gated": _tally_starts(pc["gated_vocal_cues"]["speaking_starts_s"], sc["segments"]),
            "livekit_raw": _tally_starts(lk["raw_silero"]["start_of_speech_s"], sc["segments"]),
            "livekit_gated": _tally_starts(lk["gated_vocal_cues"]["start_of_speech_s"], sc["segments"]),
            "tenvad_raw": _tally_starts(tv["raw_ten_vad"]["speaking_starts_s"], sc["segments"]),
            "tenvad_gated": _tally_starts(tv["gated_vocal_cues"]["speaking_starts_s"], sc["segments"]),
        }
        trace = {
            "id": sc["id"],
            "title": sc["title"],
            "wav_file": wav_path.name,
            "sample_rate": SR,
            "duration_s": round(len(sc["wav"]) / SR, 3),
            "model": MODEL_PATH.name,
            "segments": sc["segments"],
            "scorecard": scorecard,
            "hosts": {"pipecat": pc, "livekit": lk, "ten_vad": tv},
        }
        (OUT_DIR / f"{sc['id']}.trace.json").write_text(json.dumps(trace, indent=2) + "\n")
        summary.append({
            "id": sc["id"],
            "duration_s": trace["duration_s"],
            "scorecard": scorecard,
            "decoded_events": tv["vocal_cues_50hz"]["decoded_events"],
        })
        print(f"\n=== {sc['id']} ({trace['duration_s']}s) ===")
        for k, v in scorecard.items():
            print(f"  {k:16s}: false={v['false_barge_ins']} {v['false_hits']} | speech={v['speech_barge_ins']} {v['speech_hits']}")
        print("  decoded events  :", tv["vocal_cues_50hz"]["decoded_events"])

    (OUT_DIR / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print("\nWrote all 3 real-host captures cleanly to", OUT_DIR)


if __name__ == "__main__":
    main()
