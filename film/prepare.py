"""Prepare the film's mono source recordings and assistant voice."""

import hashlib
import subprocess
from pathlib import Path

import soundfile as sf
from kokoro_onnx import Kokoro

W = Path("artifacts/film")
AMI = "https://groups.inf.ed.ac.uk/ami/AMICorpusMirror/amicorpus/ES2004c/audio/ES2004c.Headset-3.wav"
RELEASE = "https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.0/"
LINE = (
    "Your dentist moved you to Thursday at three fifteen. "
    "They said to use the new entrance on Elm Street and check in on the second floor."
)


def fetch(url, name, digest, *options):
    dest = W / name
    if not dest.exists():
        tmp = dest.with_suffix(dest.suffix + ".part")
        subprocess.run(["curl", "-fsSL", "--retry", "5", *options, url, "-o", tmp], check=True)
        if hashlib.sha256(tmp.read_bytes()).hexdigest() != digest:
            raise ValueError(f"Unexpected bytes for {name}")
        tmp.replace(dest)
    if hashlib.sha256(dest.read_bytes()).hexdigest() != digest:
        raise ValueError(f"Unexpected local bytes for {name}")
    return str(dest)


if __name__ == "__main__":
    W.mkdir(parents=True, exist_ok=True)
    for second, digest in [
        (468, "6189d5f3770f763d6c8498d4500d8e081d4634e5d33c9c92528adbf401bf3dd9"),
        (1316, "1423b6c8529f1f1fcc020723aea83c17bfd3bd6364ecc4fc0bb6e04778611fa5"),
        (1952, "ce6555872224e3c7beb258f15fdd1990548287842f5b4c54fe619374083eb9d4"),
    ]:
        start = 44 + 32000 * second
        fetch(AMI, f"{second}.pcm", digest, "-r", f"{start}-{start + 12 * 32000 - 1}")
    engine = Kokoro(
        *[
            fetch(RELEASE + name, name, digest)
            for name, digest in [
                ("kokoro-v1.0.onnx", "7d5df8ecf7d4b1878015a32686053fd0eebe2bc377234608764cc0ef3636a6c5"),
                ("voices-v1.0.bin", "bca610b8308e8d99f32e6fe4197e7ec01679264efed0cac9140fe9c29f1fbf7d"),
            ]
        ]
    )
    samples, sr = engine.create(LINE, voice="af_heart", speed=1, lang="en-us")
    sf.write(W / "assistant.wav", samples, sr, subtype="FLOAT")
