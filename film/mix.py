"""Build the two passes from separate mono playback and listener stems."""

import hashlib
import json
import subprocess
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.ndimage import maximum_filter1d, uniform_filter1d
from scipy.signal import resample_poly
from vocal_cues.decode import BargeInGate
from vocal_cues.runtime import SileroVadSession, StreamingVocalCuesSession

WORK = Path("artifacts/film")
MODELS = Path("demo_bundle/models")
SR = 16000
DURATION = 10.5
PREROLL = 1.5
PASS = DURATION - PREROLL
END = 3
ASSISTANT = WORK / "assistant.wav"
SPEECH = 7.81
V5 = WORK / "v5.1.2.onnx"
V6 = MODELS / "silero_vad.onnx"
GATE = MODELS / "vocal_cues_streaming_int8.onnx"


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def recording(part, start, duration):
    pcm = np.fromfile(WORK / f"{part}.pcm", dtype="<i2")
    assert len(pcm) == 12 * SR
    i = round((start - part) * SR)
    return pcm[i : i + round(duration * SR)].astype(np.float32) / 32768.0


def stems():
    mic = np.zeros(round(SR * DURATION), dtype=np.float32)

    def join(clip, pos, gain, fade=960):
        j = np.arange(len(clip))
        weight = np.minimum(np.minimum(j, j[::-1]) / fade, 1)
        start = round(pos * SR)
        target = mic[start : start + len(clip)]
        w = weight[: len(target)]
        target[:] = target * (1 - w) + gain * clip[: len(target)] * w

    room = recording(1952, 1957, 1.08)
    for i in range(int(DURATION) + 1):
        join(room, i, 11, 1280)
    join(recording(1316, 1320.95, 0.48), 0.40, 11)
    join(recording(468, 474.46, 0.53), 5.96, 1.25)
    join(recording(1952, 1958.75, 3.04), SPEECH - (1959.77 - 1958.75), 11)

    voice, sr = sf.read(ASSISTANT)
    assert sr == 24000 and voice.ndim == 1 and np.max(abs(mic)) < 1
    agent = np.zeros(round(48000 * DURATION))
    start = round((PREROLL + 0.18) * 48000)
    agent[start : start + 2 * len(voice)] = 0.8 * resample_poly(voice, 2, 1)
    return agent, mic


def infer(mic):
    model = StreamingVocalCuesSession(GATE)
    gate = BargeInGate()
    vads = [SileroVadSession(p) for p in (V5, V6)]
    frames = []
    for i in range(0, len(mic), 320):
        chunk = mic[i : i + 320]
        (pred,) = model.push_pcm(chunk)
        frames.append(gate.push_frame(pred.raw_probs))
    traces = {}
    for name, vad in zip(("5.1.2", "6.3"), vads):
        raw, kept, rows = [], [], []
        a = b = 0
        for k in range(512, len(mic) - 960, 512):
            prob = vad.step_window(mic[k - 512 : k])
            n = round(k / 320) + model.lookahead_frames
            eff = frames[n - 1]
            cue, score = gate.suppressing_cue(eff)
            decision = max(k, n * 320)
            a = a + 1 if prob >= gate.vad_threshold else 0
            b = b + 1 if gate.allow_barge_in(prob, eff) else 0
            if a == 2:
                raw.append(k)
            if b == 2:
                kept.append(decision)
            rows.append(
                {
                    "sample": k,
                    "vad": prob,
                    "available": decision,
                    "cue": cue,
                    "score": score,
                    "raw_run": a,
                    "passed_run": b,
                }
            )
        traces[name] = {"raw": raw, "kept": kept, "trace": rows}
    return traces


def event(sample, offset=0):
    audio = int((sample + SR * (offset - PREROLL)) * 3)
    return {"sample_48k": audio, "seconds": audio / 48000, "frame": round(audio / 1600)}


def main():
    assert (
        sha(V5).startswith("2623a295") and sha(GATE).startswith("5be70671") and sha(V6).startswith("f6f4407b")
    )
    agent, mic = stems()
    runs = infer(mic)
    trace = runs["6.3"]
    for name, result in runs.items():
        print(name, "raw", np.array(result["raw"]) / SR, "kept", np.array(result["kept"]) / SR)
    raw = next(k for k in trace["raw"] if k > PREROLL * SR)
    kept = next(k for k in trace["kept"] if k > PREROLL * SR)
    first = next(r for r in trace["trace"] if r["sample"] == raw)
    assert first["cue"] == "cough" and raw < SPEECH * SR < kept

    user = resample_poly(mic, 3, 1)
    mixes = []
    marks = {}
    for i, cut in enumerate((raw, kept)):
        track = agent.copy()
        track[cut * 3 : cut * 3 + 480] *= np.linspace(1, 0, 480)
        track[cut * 3 + 480 :] = 0
        mixes.append(track + user)
        base = i * PASS
        marks[str(i + 1)] = {
            "cough": event(np.flatnonzero(abs(mic[5 * SR :]) > 0.05)[0].item() + 5 * SR, base),
            "speech": event(round(SPEECH * SR), base),
            "decision": event(raw if i == 0 else first["available"], base),
            "stop": event(cut, base),
            "silence": event(cut + 160, base),
        }
    data = {
        "fps": 30,
        "silero": "6.3",
        "runs_unit": "samples at 16000 Hz from stream start, including pre-roll",
        "pass_s": PASS,
        "preroll_s": PREROLL,
        "close_s": END,
        "events": marks,
        "sources": {
            p.name: sha(p)
            for p in [
                WORK / "468.pcm",
                WORK / "1316.pcm",
                WORK / "1952.pcm",
                V5,
                V6,
                GATE,
            ]
        },
        "assistant_sha256": hashlib.sha256(agent.tobytes()).hexdigest(),
        "listener_sha256": hashlib.sha256(user.tobytes()).hexdigest(),
        "runs": {key: {k: v for k, v in r.items() if k != "trace"} for key, r in runs.items()},
    }
    assert 0 < marks["2"]["stop"]["seconds"] - marks["2"]["speech"]["seconds"] < 0.2
    print(marks)
    (WORK / "events.json").write_text(json.dumps(data, indent=2) + "\n")
    (WORK / "trace.json").write_text(json.dumps(runs, indent=2) + "\n")
    np.savez(WORK / "stems.npz", agent=agent[int(48000 * PREROLL) :], mic=mic[int(SR * PREROLL) :])
    mixes = [m[int(48000 * PREROLL) :] for m in mixes]
    peak = maximum_filter1d(np.max(np.abs(mixes), axis=0), 481)
    gain_db = 6.4
    for _ in range(9):
        gain = 10 ** (gain_db / 20)
        control = uniform_filter1d(np.minimum(gain, 0.78 / np.maximum(peak, 1e-7)), size=431)
        src = np.concatenate([*(bus * control for bus in mixes), np.zeros(48000 * END)])
        sf.write(WORK / "mix.wav", src, 48000, subtype="FLOAT")
        out = subprocess.run(
            [
                "ffmpeg",
                "-hide_banner",
                "-i",
                WORK / "mix.wav",
                "-af",
                "loudnorm=I=-16:TP=-1.5:print_format=json",
                "-f",
                "null",
                "-",
            ],
            capture_output=True,
            text=True,
            check=True,
        )
        measured = json.JSONDecoder().raw_decode(out.stderr[out.stderr.rindex("{") :])[0]
        print(measured["input_i"], measured["input_tp"])
        gain_db += 1.4 * (-16 - float(measured["input_i"]))
        if abs(float(measured["input_i"]) + 16) < 0.05:
            break


if __name__ == "__main__":
    main()
