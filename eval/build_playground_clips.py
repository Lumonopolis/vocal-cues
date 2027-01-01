#!/usr/bin/env python3
"""Build strictly CC0-1.0 / CC-BY-4.0 staged calls + clips.json for the zero-ORT WASM playground.

Zero CC-BY-SA-4.0 audio: every distractor comes from CC0-1.0 FSD50K eval clips and every
speech clip comes from CC-BY-4.0 LibriSpeech test-clean + CC-BY-4.0 OpenRIR-CCBY.
Stores ONLY clip metadata and real Silero VAD v6.3 probabilities (base64 uint8); all
vocal-cues inference runs 100% live in vocal_cues_kernel.wasm.
"""

from __future__ import annotations

import base64
import json
import sys
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import fftconvolve, resample_poly

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "python"))

from vocal_cues.runtime import SileroVadSession

SR = 16000


def _load_16k(path: Path, max_s: float | None = None) -> np.ndarray:
    w, sr = sf.read(str(path), dtype="float32", always_2d=False)
    if w.ndim > 1:
        w = w.mean(axis=-1)
    if sr != SR:
        g = int(np.gcd(sr, SR))
        w = resample_poly(w, SR // g, sr // g).astype(np.float32)
    if max_s is not None:
        w = w[: int(max_s * SR)]
    return w.astype(np.float32)


def _norm_fade(w: np.ndarray, rms: float = 0.09, fade_ms: float = 18.0) -> np.ndarray:
    cur = float(np.sqrt(np.mean(w * w)) + 1e-8)
    y = np.clip(w * (rms / cur), -0.95, 0.95).astype(np.float32)
    n_fade = min(int(fade_ms * SR / 1000.0), y.size // 4)
    if n_fade > 1:
        ramp = np.linspace(0.0, 1.0, n_fade, dtype=np.float32)
        y[:n_fade] *= ramp
        y[-n_fade:] *= ramp[::-1]
    return y


def _splice_segments(segs: list[tuple[str, str, np.ndarray]], gap_s: float = 0.65, lead_s: float = 0.55) -> tuple[np.ndarray, list[dict]]:
    rng = np.random.default_rng(20261231)
    parts: list[np.ndarray] = [rng.standard_normal(int(lead_s * SR)).astype(np.float32) * 3e-4]
    meta: list[dict] = []
    t = lead_s
    for idx, (label, kind, wav) in enumerate(segs):
        dur = wav.size / SR
        meta.append({"label": label, "kind": kind, "start": round(t, 2), "end": round(t + dur, 2)})
        parts.append(wav)
        t += dur
        pad_s = 0.70 if idx == len(segs) - 1 else gap_s
        parts.append(rng.standard_normal(int(pad_s * SR)).astype(np.float32) * 3e-4)
        t += pad_s
    return np.concatenate(parts).astype(np.float32), meta


def _convolve_rir(speech: np.ndarray, rir: np.ndarray, rms: float = 0.09) -> np.ndarray:
    y = fftconvolve(speech, rir, mode="full")[: speech.size].astype(np.float32)
    return _norm_fade(y, rms=rms)


def _silero_trace_b64(sil: SileroVadSession, wav: np.ndarray) -> tuple[int, str]:
    sil.reset()
    n_frames = wav.size // 320
    vad_u8 = bytearray(n_frames)
    sil_pos = 0
    last_v = 0.0
    for i in range(n_frames):
        end = (i + 1) * 320
        while sil_pos + 512 <= end:
            last_v = float(sil.step_window(wav[sil_pos : sil_pos + 512]))
            sil_pos += 512
        vad_u8[i] = int(np.clip(round(last_v * 255.0), 0, 255))
    return n_frames, base64.b64encode(bytes(vad_u8)).decode("ascii")


def main() -> None:
    data = Path.home() / ".cache/vocal-cues-v02-data"
    fsd_by_id = {Path(r["path"]).stem: r for r in json.loads((data / "fsd50k/manifest_eval.json").read_text())}
    ls_by_id = {Path(r["path"]).stem: Path(r["path"]) for r in json.loads((data / "librispeech/manifest_test_clean.json").read_text())}
    rir_by_id = {Path(r["path"]).stem: Path(r["path"]) for r in json.loads((data / "rirs_test/manifest.json").read_text())}

    # Enforce strict CC0-1.0 license check on every FSD50K clip used
    cc0_ids = ("401334", "399660", "371355", "207124", "389612", "59513")
    for cid in cc0_ids:
        lic = str(fsd_by_id[cid]["license"])
        assert "zero/1.0" in lic, f"Refusing non-CC0 FSD50K clip {cid}: {lic}"

    audio_dir = REPO / "playground" / "audio"
    audio_dir.mkdir(parents=True, exist_ok=True)

    # Clip 1: Cough (CC0) -> Sneeze (CC0) -> Singing (CC0) -> Dog Bark (CC0) -> Reverb Speech (CC BY 4.0)
    cough = _norm_fade(_load_16k(Path(fsd_by_id["401334"]["path"]), max_s=2.4), rms=0.095)
    sneeze = _norm_fade(_load_16k(Path(fsd_by_id["399660"]["path"]), max_s=1.1), rms=0.095)
    singing = _norm_fade(_load_16k(Path(fsd_by_id["371355"]["path"]), max_s=3.0), rms=0.090)
    dog = _norm_fade(_load_16k(Path(fsd_by_id["207124"]["path"]), max_s=3.2), rms=0.105)
    sp1 = _convolve_rir(
        _load_16k(ls_by_id["8463-287645-0014"], max_s=3.4),
        _load_16k(rir_by_id["0160_homula_rir__polimi_seminar_room__0018"], max_s=1.2),
        rms=0.095,
    )
    wav1, segs1 = _splice_segments([
        ("Cough", "noise", cough),
        ("Sneeze", "noise", sneeze),
        ("Singing", "noise", singing),
        ("Dog", "noise", dog),
        ("Speech", "speech", sp1),
    ])
    w1_path = audio_dir / "01_gauntlet_cc0.wav"
    sf.write(str(w1_path), wav1, SR, subtype="PCM_16")

    # Clip 3: Sigh (CC0) -> Dog Bark (CC0) -> Reverb Speech (CC BY 4.0)
    sigh = _norm_fade(_load_16k(Path(fsd_by_id["389612"]["path"]), max_s=1.3), rms=0.095)
    bark = _norm_fade(_load_16k(Path(fsd_by_id["59513"]["path"]), max_s=2.6), rms=0.105)
    sp3 = _convolve_rir(
        _load_16k(ls_by_id["260-123440-0005"], max_s=3.4),
        _load_16k(rir_by_id["0063_but_reverbdb__vut_fit_c236__0017"], max_s=1.2),
        rms=0.095,
    )
    wav3, segs3 = _splice_segments([
        ("Sigh", "noise", sigh),
        ("Dog bark", "noise", bark),
        ("Reverb speech", "speech", sp3),
    ])
    w3_path = audio_dir / "03_sigh_bark_reverb_cc0.wav"
    sf.write(str(w3_path), wav3, SR, subtype="PCM_16")

    # Clip 2 reuses existing CC0 + CC-BY-4.0 singing-then-speech-override capture
    w2_rel = "../film/v02_real_host_captures/02_singing_then_speech_override.wav"
    wav2 = _load_16k((REPO / "playground" / w2_rel).resolve())

    sil = SileroVadSession(data / "baselines/silero_vad.onnx", threads=1)
    entries = [
        (
            {
                "id": "gauntlet",
                "label": "Cough · Sneeze · Singing · Dog · Speech",
                "short": "Gauntlet",
                "wav": "./audio/01_gauntlet_cc0.wav",
                "credit": "FSD50K (CC0 1.0) · LibriSpeech & OpenRIR-CCBY (CC BY 4.0)",
                "segments": segs1,
            },
            wav1,
        ),
        (
            {
                "id": "singing_override",
                "label": "Singing · Speech Override",
                "short": "Singing + Speech",
                "wav": w2_rel,
                "credit": "FSD50K fsd_371355 (CC0 1.0) · LibriSpeech (CC BY 4.0)",
                "segments": [
                    {"label": "Singing", "kind": "noise", "start": 0.50, "end": 5.00},
                    {"label": "Speech over singing", "kind": "speech", "start": 5.00, "end": 7.68},
                    {"label": "Singing", "kind": "noise", "start": 7.68, "end": 9.70},
                ],
            },
            wav2,
        ),
        (
            {
                "id": "sigh_bark",
                "label": "Sigh · Dog Bark · Reverb Speech",
                "short": "Sigh · Bark",
                "wav": "./audio/03_sigh_bark_reverb_cc0.wav",
                "credit": "FSD50K (CC0 1.0) · LibriSpeech & OpenRIR-CCBY (CC BY 4.0)",
                "segments": segs3,
            },
            wav3,
        ),
    ]

    out = []
    for meta, wav in entries:
        nf, b64 = _silero_trace_b64(sil, wav)
        meta["duration_s"] = round(nf * 0.02, 2)
        meta["frames"] = nf
        meta["vad_b64"] = b64
        out.append(meta)

    dst = REPO / "playground" / "clips.json"
    dst.write_text(json.dumps(out, separators=(",", ":")) + "\n")
    print(f"Wrote {dst.name}: {dst.stat().st_size} B (strictly CC0-1.0 + CC-BY-4.0, 0 CC-BY-SA)")
    for m in out:
        print(f"  {m['id']:18s} {m['duration_s']:5.2f}s  {m['wav']}  credit={m['credit']}")


if __name__ == "__main__":
    main()
