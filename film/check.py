"""Verify the decoded film and extract frame-accurate review evidence."""

import hashlib
import json
import subprocess
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import soundfile as sf
from PIL import Image
from scipy.signal import correlate

work = Path("artifacts/film")
file = work / "vocal-cues.mp4"
info = json.loads((work / "events.json").read_text())
one, two = info["events"]["1"], info["events"]["2"]
frames = [
    0,
    75,
    one["cough"]["frame"],
    one["stop"]["frame"],
    one["speech"]["frame"],
    270,
    two["cough"]["frame"],
    two["decision"]["frame"],
    two["speech"]["frame"] - 7,
    two["speech"]["frame"],
    two["stop"]["frame"],
    580,
]
movie = file.read_bytes()
assert movie.index(b"moov") < movie.index(b"mdat")
spec = json.loads(subprocess.check_output(["ffprobe", "-v", "error", "-show_streams", "-of", "json", file]))
v, a = spec["streams"]
assert (v["width"], v["height"], v["pix_fmt"], v["profile"], v["level"], v["nb_frames"]) == (
    1920,
    1080,
    "yuv420p",
    "Main",
    40,
    "630",
)
assert (
    a["codec_name"] == "aac" and a["profile"] == "LC" and a["channels"] == 1 and a["sample_rate"] == "48000"
)
ff = ["ffmpeg", "-v", "error", "-i", file]
pcm = np.frombuffer(subprocess.check_output(ff + ["-f", "f32le", "-"]), dtype="<f4")
master, sr = sf.read(work / "mix.wav", dtype="float32")
assert sr == 48000
stride = round(info["pass_s"] * sr)
start = one["stop"]["sample_48k"]
stop = two["stop"]["sample_48k"] - stride
left, right = master[:stride], master[stride : 2 * stride]
assert np.array_equal(left[:start], right[:start])
assert np.array_equal(left[stop + 480 :], right[stop + 480 :])
delta = pcm[stride : 2 * stride] - pcm[:stride]


def dbfs(chunk):
    return round(float(20 * np.log10(max(1e-12, np.sqrt(np.mean(chunk**2))))), 2)


edges = [dbfs(delta[start + 480 : start + 1440]), dbfs(delta[stop - 960 : stop])]
residual = dbfs(delta[stop + 2400 :])
assert min(edges) > -40 and residual < -55
offsets = []
for marks in info["events"].values():
    for e in marks.values():
        assert abs(e["sample_48k"] - 1600 * e["frame"]) <= 800
    cut = marks["stop"]["sample_48k"]
    ref = master[cut - 14400 : cut + 14400]
    lag = int(correlate(pcm[cut - 16000 : cut + 16000], ref, mode="valid").argmax()) - 1600
    assert abs(lag) <= 1
    offsets.append(lag)
metrics = subprocess.run(
    [
        "ffmpeg",
        "-hide_banner",
        "-i",
        file,
        "-af",
        "loudnorm=I=-16:TP=-1:print_format=json",
        "-f",
        "null",
        "-",
    ],
    capture_output=True,
    text=True,
    check=True,
).stderr
stats = json.JSONDecoder().raw_decode(metrics[metrics.rindex("{") :])[0]
assert abs(float(stats["input_i"]) + 16) < 0.2 and float(stats["input_tp"]) <= -1
report = {
    "sha256": hashlib.sha256(movie).hexdigest(),
    "lufs": stats["input_i"],
    "dBTP": stats["input_tp"],
    "lag_samples": offsets,
    "assistant_edges_dbfs": edges,
    "after_stop_difference_dbfs": residual,
    "frames": {},
}
filters = "select=" + "+".join(f"eq(n\\,{f})" for f in frames)
subprocess.run(ff + ["-y", "-vf", filters, "-fps_mode", "passthrough", work / "decoded-%02d.png"], check=True)
with ZipFile(work / "stills.zip", "w") as z:
    for i, f in enumerate(frames):
        p = work / f"decoded-{i + 1:02d}.png"
        z.write(p, f"frame-{f:03d}.png")
        img = np.asarray(Image.open(p).convert("RGB"), dtype=int)
        yy, xx = np.where(abs(img - img[0, 0]).sum(axis=-1) > 60)
        l, r = np.percentile(xx, [0.2, 99.8]).astype(int)
        t, b = np.percentile(yy, [0.2, 99.8]).astype(int)
        r = 1919 - r
        b = 1079 - b
        cx = round(float(xx.mean() / 1920), 4)
        assert min(l, r) >= 96 and min(t, b) >= 72 and 0.8 <= l / r <= 1.25 and 0.45 <= cx <= 0.55, (
            f,
            l,
            r,
            t,
            b,
            cx,
        )
        report["frames"][f] = [int(l), int(r), int(t), int(b), cx]
subprocess.run(
    [
        "ffmpeg",
        "-v",
        "error",
        "-y",
        "-i",
        work / "decoded-%02d.png",
        "-vf",
        "tile=2x6:padding=6",
        "-frames:v",
        "1",
        work / "beats.png",
    ],
    check=True,
)
(work / "verification.json").write_text(json.dumps(report, indent=2) + "\n")
print(report)
