"""Draw the two channels at the audio sample clock and encode the film."""

import json
import subprocess
import sys
from functools import cache
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

W = Path("artifacts/film")
DATA = json.loads((W / "events.json").read_text())
FPS = DATA["fps"]
N = round(DATA["pass_s"] * FPS)
L, R = 108, 1812
INK = "#141c19"
BLUE = "#174ca6"
RED = "#b52520"
GRID = "#bed0b9"
GHOST = "#acbfae"
PAPER = "#eef3ea"
TYPE = W / "JetBrainsMono-Bold.ttf"
stems = np.load(W / "stems.npz")


@cache
def font(size):
    return ImageFont.truetype(TYPE, size)


def text(d, x, y, s, size, c=INK, anchor="mm"):
    face = font(size)
    box = d.textbbox((x, y), s, font=face, anchor=anchor)
    assert box[0] >= 96 and box[2] <= 1824 and box[1] >= 72 and box[3] <= 1008, (box, s)
    d.text((x, y), s, fill=c, font=face, anchor=anchor)


def levels(track):
    bins = np.array_split(track, 213)
    peak = np.array([np.max(np.abs(b)) for b in bins])
    rms = np.array([np.sqrt(np.mean(b * b)) for b in bins])
    return np.round(181 * np.clip((0.62 * rms + 0.38 * peak - 0.005) / 0.40, 0, 1) ** 0.49).astype(int)


HEIGHTS = list(map(levels, [stems["agent"], stems["mic"]]))


def rule(d, y):
    d.rectangle((L, y, R, y + 5), fill=INK)


def panel(d, y, channel, now, stop, action, speech, after):
    for x in range(L, R + 1, 48):
        d.rectangle((x, y - 190, x + 1, y), fill=GRID)
    for v in range(y - 190, y, 38):
        d.rectangle((L, v, R, v + 1), fill=GRID)
    for j, h in enumerate(HEIGHTS[channel]):
        x = L + 8 * j
        if not h or (not channel and x >= stop and x <= now):
            continue
        color = INK
        if channel and x < speech - 48:
            color = RED
        if not channel and x >= action:
            color = BLUE
        if x > now:
            color = GHOST
        d.rectangle((x, y - h, x + 5, y), fill=color)
    rule(d, y)
    if not channel and now >= stop:
        d.rectangle((stop, y, now, y + 6), fill=after)
        d.rectangle((stop - 5, y - 190, stop + 4, y + 6), fill=after)
    d.rectangle((now - 3, y - 190, now + 3, y + 5), fill=INK)
    d.polygon([(now - 13, y - 200), (now + 13, y - 200), (now, y - 182)], fill=INK)


def pass_frame(d, f):
    second = f >= N
    marks = DATA["events"]["2" if second else "1"]

    def pos(frame):
        return round(L + (R - L) * (frame % N) / (N - 1))

    action = marks["decision"]["frame"]
    stop = marks["stop"]["frame"]
    cough = marks["cough"]["frame"]
    speech = marks["speech"]["frame"]
    after = INK if second else RED
    rule(d, 78)
    text(d, 960, 151, "With vocal-cues" if second else "Speech detector alone", 114)
    rule(d, 224)
    text(d, L, 312, "Assistant", 91, anchor="lm")
    if f >= stop:
        text(d, R, 307, "Stops", 144, after, "rm")
    elif f >= action:
        text(d, R, 307, "Keeps talking", 137, BLUE, "rm")
    elif f % N >= 14:
        text(d, R, 307, "Speaking", 126, INK, "rm")
    text(d, L, 706, "You", 91, anchor="lm")
    if f >= speech:
        text(d, R, 697, "Speech", 132, INK, "rm")
    elif f >= cough:
        text(d, R, 697, "Cough", 144, RED, "rm")
    for i, y in enumerate((603, 994)):
        panel(d, y, i, pos(f), pos(stop), pos(action), pos(speech), after)


def close(d, f):
    rule(d, 78)
    text(d, 960, 249, "vocal-cues", 202)
    text(d, 960, 462, "4.3 MiB", 122, BLUE)
    y = 805
    for i, h in enumerate(HEIGHTS[0]):
        x = L + 8 * i
        d.rectangle((x, y - int(h * 1.06), x + 5, y), fill=BLUE if i <= f * 212 / 89 else GHOST)
    rule(d, y)
    text(d, 960, 913, "AMI · Kokoro af_heart · Film CC BY-SA 4.0", 49)
    rule(d, 994)


def render(f):
    frame = Image.new("RGB", (1920, 1080), PAPER)
    d = ImageDraw.Draw(frame)
    if f < 2 * N:
        pass_frame(d, f)
    else:
        close(d, f - 2 * N)
    return frame


if __name__ == "__main__":
    if "--proof" in sys.argv:
        for f in [0, 90, 138, 141, 240, 408, 412, 502, 575]:
            render(f).save(W / f"proof-{f}.png")
    else:
        cmd = [
            "ffmpeg",
            "-loglevel",
            "error",
            "-y",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-s",
            "1920x1080",
            "-r",
            str(FPS),
            "-i",
            "-",
            "-i",
            W / "mix.wav",
            "-vf",
            "scale=out_color_matrix=bt709:out_range=tv,format=yuv420p",
            "-colorspace",
            "bt709",
            "-color_trc",
            "bt709",
            "-color_primaries",
            "bt709",
            "-c:v",
            "libx264",
            "-preset",
            "fast",
            "-crf",
            "14",
            "-profile:v",
            "main",
            "-level:v",
            "4.0",
            "-maxrate",
            "14M",
            "-bufsize",
            "20M",
            "-g",
            "30",
            "-threads",
            "4",
            "-c:a",
            "aac",
            "-b:a",
            "192k",
            "-ar",
            "48000",
            "-ac",
            "1",
            "-movflags",
            "+faststart",
            "-metadata",
            "title=vocal-cues",
            "-metadata",
            "copyright=Film CC BY-SA 4.0 https://creativecommons.org/licenses/by-sa/4.0/",
            "-metadata",
            "description=" + Path("film/credits.txt").read_text().strip(),
            W / "vocal-cues.mp4",
        ]
        with subprocess.Popen(cmd, stdin=subprocess.PIPE) as proc:
            for f in range(2 * N + DATA["close_s"] * FPS):
                proc.stdin.write(render(f).tobytes())
        if proc.returncode:
            raise SystemExit(proc.returncode)
