"""Dual-supervision + offline AudioSet teacher-distillation datasets & augmentations for vocal-cues Iter-4."""

from __future__ import annotations

import json
import math
import random
from collections import defaultdict
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from scipy import signal
from torch.utils.data import Dataset

from vocal_cues.features import SAMPLE_RATE
from vocal_cues.taxonomy import CLASSES, N_AUX, N_CLASSES

SR = SAMPLE_RATE
FRAME_HOP_S = 0.020  # 50 Hz output rate
N_TEACHER_CH = 12  # [7 cues, 2 aux, speech, whispering, music]
TEACHER_EMBED_DIM = 768

# Co-labels that contaminate loudest-energy slicing of FSD50K vocal clips (exclude from hard frame splicing)
NOISY_FSD_CO_LABELS: frozenset[str] = frozenset({
    "Speech", "Music", "Crowd", "Applause", "Singing", "Chatter", "Television",
    "Wind", "Vehicle", "Dog", "Bird", "Musical_instrument", "Siren", "Engine",
    "Traffic_noise_and_roadway_noise", "Cheering", "Screaming",
})


def is_clean_single_source_fsd(rec: dict) -> bool:
    """True when an FSD50K vocal clip has a single primary vocal class and no noisy Speech/Music/Crowd co-labels."""
    if len(rec.get("classes", [])) != 1:
        return False
    raw = set(rec.get("raw_labels", []))
    return not bool(raw & NOISY_FSD_CO_LABELS)


def load_wav_16k(path: str | Path) -> np.ndarray:
    wav, sr = sf.read(str(path), dtype="float32", always_2d=False)
    if wav.ndim > 1:
        wav = np.mean(wav, axis=-1)
    if sr != SR:
        g = int(np.gcd(sr, SR))
        wav = signal.resample_poly(wav, SR // g, sr // g).astype(np.float32)
    return np.nan_to_num(wav, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)


def _rms(x: np.ndarray) -> float:
    return float(np.sqrt(np.mean(x * x) + 1e-10))


def _cosine_fade(x: np.ndarray, fade_ms: float = 22.0) -> np.ndarray:
    out = x.copy()
    f = min(int(round(fade_ms * SR / 1000.0)), out.size // 4)
    if f > 1:
        ramp = (0.5 - 0.5 * np.cos(np.linspace(0.0, math.pi, f, dtype=np.float32))).astype(np.float32)
        out[:f] *= ramp
        out[-f:] *= ramp[::-1]
    return out


def _apply_tilt_eq(x: np.ndarray, rng: random.Random) -> np.ndarray:
    """Lightweight 1st-order spectral tilt (±6 dB) to simulate different microphones."""
    alpha = rng.uniform(-0.38, 0.38)
    if abs(alpha) < 0.03:
        return x
    y = np.empty_like(x)
    y[0] = x[0]
    y[1:] = x[1:] - alpha * x[:-1]
    return y * (_rms(x) / max(_rms(y), 1e-6))


def _apply_bandlimit(x: np.ndarray, rng: random.Random, force_dark: bool = False) -> np.ndarray:
    """Simulate dark/muffled headset (<2.6 kHz, matching breathy/dark mics), telephony, WebRTC, or HP rumble."""
    if force_dark:
        mode = rng.choice(["muffled_headset", "telephony", "dark_lpf"])
    else:
        mode = rng.choice(["telephony", "muffled_headset", "dark_lpf", "webrtc_nb", "hp_rumble"])
    if mode == "telephony":
        sos = signal.butter(4, [280.0, 3400.0], btype="bandpass", fs=SR, output="sos")
    elif mode == "muffled_headset":
        sos = signal.butter(4, [140.0, rng.uniform(2100.0, 2900.0)], btype="bandpass", fs=SR, output="sos")
    elif mode == "dark_lpf":
        sos = signal.butter(4, rng.uniform(1800.0, 2800.0), btype="lowpass", fs=SR, output="sos")
    elif mode == "webrtc_nb":
        sos = signal.butter(4, [90.0, 6200.0], btype="bandpass", fs=SR, output="sos")
    else:
        sos = signal.butter(2, rng.uniform(70.0, 180.0), btype="highpass", fs=SR, output="sos")
    y = signal.sosfilt(sos, x).astype(np.float32)
    return y * (_rms(x) / max(_rms(y), 1e-6))


def _apply_speed_perturb(x: np.ndarray, factor: float) -> np.ndarray:
    if abs(factor - 1.0) < 0.015 or x.size < 320:
        return x
    new_len = max(160, int(round(x.size / factor)))
    idx = np.linspace(0.0, x.size - 1, new_len, dtype=np.float32)
    return np.interp(idx, np.arange(x.size, dtype=np.float32), x).astype(np.float32)


def _apply_rir(x: np.ndarray, rir: np.ndarray, rng: random.Random) -> np.ndarray:
    h = rir[: int(1.2 * SR)]
    wet = signal.fftconvolve(x, h, mode="full")[: x.size].astype(np.float32)
    mix = rng.uniform(0.35, 1.0)
    y = (1.0 - mix) * x + mix * wet
    return y * (_rms(x) / max(_rms(y), 1e-6))


_PINK_BANK: np.ndarray | None = None


def _pink_noise(n: int, rng: random.Random) -> np.ndarray:
    """Fast O(1) random slice from a precomputed 60-second pink-noise buffer."""
    global _PINK_BANK
    if _PINK_BANK is None:
        white = np.random.default_rng(12345).standard_normal(SR * 60).astype(np.float32)
        b = [0.049922, -0.095993, 0.050612, -0.004408]
        a = [1.0, -2.494956, 2.017265, -0.522189]
        pink = signal.lfilter(b, a, white).astype(np.float32)
        _PINK_BANK = (pink / max(_rms(pink), 1e-6)).astype(np.float32)
    if n >= _PINK_BANK.size:
        return np.resize(_PINK_BANK, n).astype(np.float32)
    off = rng.randint(0, _PINK_BANK.size - n)
    return _PINK_BANK[off : off + n].copy()


def _extract_active_segment(rec: dict, rng: random.Random, max_dur_s: float = 3.2) -> np.ndarray:
    """Extract a pre-sliced active span from a vocal positive clip."""
    wav = load_wav_16k(rec["path"])
    spans = rec.get("spans") or []
    if spans:
        sp = rng.choice(spans) if len(spans) <= 2 else max(spans, key=lambda s: (s[1] - s[0]) * (0.4 + s[2]))
        s0 = max(0, int(round(sp[0] * SR)))
        s1 = min(wav.size, int(round(sp[1] * SR)))
        seg = wav[s0:s1]
    else:
        seg = wav
    if seg.size < int(0.10 * SR):
        seg = wav
    max_n = int(round(max_dur_s * SR))
    if seg.size > max_n:
        step = SR // 10
        best_o, best_e = 0, -1.0
        for o in range(0, seg.size - max_n + 1, step):
            e = float(np.mean(seg[o : o + max_n] ** 2))
            if e > best_e:
                best_e = e
                best_o = o
        seg = seg[best_o : best_o + max_n]
    return _cosine_fade(seg, fade_ms=22.0)


def _interpolate_windows_to_50hz(
    win_probs: np.ndarray,
    crop_st_s: float,
    dur_s: float,
    n_frames: int,
    valid_frames: int,
    win_s: float = 2.0,
    hop_s: float = 0.5,
) -> np.ndarray:
    """Interpolate 0.5 s-stride teacher window probabilities [W, 12] onto [n_frames, 12] @ 50 Hz."""
    out = np.zeros((n_frames, N_TEACHER_CH), dtype=np.float32)
    if win_probs.shape[0] == 0 or valid_frames <= 0:
        return out
    # Window i spans [i*hop_s, i*hop_s + win_s] with center i*hop_s + 0.5*win_s
    centers = np.arange(win_probs.shape[0], dtype=np.float32) * hop_s + 0.5 * win_s
    t_grid = crop_st_s + (np.arange(valid_frames, dtype=np.float32) + 0.5) * FRAME_HOP_S
    wp = win_probs.astype(np.float32)
    for ch in range(N_TEACHER_CH):
        out[:valid_frames, ch] = np.interp(t_grid, centers, wp[:, ch])
    return out


class TeacherTargetStore:
    """Zero-copy mmap lookup for offline Melati-EAT-Large + CED-Base soft targets and embeddings."""

    def __init__(self, cache_dir: Path) -> None:
        self.cache_dir = Path(cache_dir)
        self.clip_idx: dict[str, int] = {}
        self.clip_probs: np.ndarray | None = None
        self.clip_embeds: np.ndarray | None = None
        self.win_idx: dict[str, int] = {}
        self.win_offsets: np.ndarray | None = None
        self.win_probs: np.ndarray | None = None
        self._load_maps()

    def _load_maps(self) -> None:
        cache_dir = self.cache_dir
        if (cache_dir / "clip_probs.npy").is_file() and (cache_dir / "clip_ids.json").is_file():
            cids = json.loads((cache_dir / "clip_ids.json").read_text())
            self.clip_idx = {str(c): i for i, c in enumerate(cids)}
            self.clip_probs = np.load(cache_dir / "clip_probs.npy", mmap_mode="r")
            self.clip_embeds = np.load(cache_dir / "clip_embeds.npy", mmap_mode="r")
        elif (cache_dir / "clip_targets.npz").is_file():
            z = np.load(cache_dir / "clip_targets.npz", allow_pickle=False)
            self.clip_idx = {str(c): i for i, c in enumerate(z["clip_ids"])}
            self.clip_probs = z["probs"]
            self.clip_embeds = z["embeds"]

        if (cache_dir / "win_probs.npy").is_file() and (cache_dir / "win_ids.json").is_file():
            wids = json.loads((cache_dir / "win_ids.json").read_text())
            self.win_idx = {str(c): i for i, c in enumerate(wids)}
            self.win_offsets = np.load(cache_dir / "win_offsets.npy", mmap_mode="r")
            self.win_probs = np.load(cache_dir / "win_probs.npy", mmap_mode="r")
        elif (cache_dir / "window_targets.npz").is_file():
            z = np.load(cache_dir / "window_targets.npz", allow_pickle=False)
            self.win_idx = {str(c): i for i, c in enumerate(z["clip_ids"])}
            self.win_offsets = z["offsets"]
            self.win_probs = z["probs"]

    def __getstate__(self) -> dict[str, str]:
        return {"cache_dir": str(self.cache_dir)}

    def __setstate__(self, state: dict[str, str]) -> None:
        self.cache_dir = Path(state["cache_dir"])
        self.clip_idx = {}
        self.clip_probs = None
        self.clip_embeds = None
        self.win_idx = {}
        self.win_offsets = None
        self.win_probs = None
        self._load_maps()

    def get_clip(self, clip_id: str) -> tuple[np.ndarray | None, np.ndarray | None]:
        idx = self.clip_idx.get(clip_id)
        if idx is None or self.clip_probs is None or self.clip_embeds is None:
            return None, None
        return self.clip_probs[idx].astype(np.float32), self.clip_embeds[idx].astype(np.float32)

    def get_windows(self, clip_id: str) -> np.ndarray | None:
        idx = self.win_idx.get(clip_id)
        if idx is None or self.win_offsets is None or self.win_probs is None:
            return None
        a, b = int(self.win_offsets[idx]), int(self.win_offsets[idx + 1])
        if b <= a:
            return None
        return self.win_probs[a:b].astype(np.float32)


class VocalCuesDataPool:
    """Holds manifests for VocalSound, FSD50K, LibriSpeech, AMI, room-grouped RIRs, and optional teacher targets."""

    def __init__(self, data_dir: Path, split: str = "train", include_vocalsound: bool = True) -> None:
        self.data_dir = Path(data_dir)
        self.split = split
        self.include_vocalsound = include_vocalsound

        self.vs_clips: list[dict] = []
        if include_vocalsound:
            vs_m = self.data_dir / "vocalsound" / f"manifest_{split}.json"
            if vs_m.exists():
                for r in json.loads(vs_m.read_text()):
                    r["source"] = "vocalsound"
                    r["classes"] = [r["class_idx"]]
                    r["aux_classes"] = []
                    self.vs_clips.append(r)

        fsd_split = "eval" if split == "test" else split
        self.fsd_pos: list[dict] = []
        self.fsd_music: list[dict] = []
        self.fsd_speech: list[dict] = []
        self.fsd_env: list[dict] = []
        self.fsd_human_ambig: list[dict] = []
        fsd_m = self.data_dir / "fsd50k" / f"manifest_{fsd_split}.json"
        if fsd_m.exists():
            for r in json.loads(fsd_m.read_text()):
                r["source"] = "fsd50k"
                if r.get("classes") or r.get("aux_classes"):
                    self.fsd_pos.append(r)
                elif r.get("kind") == "human_ambig_distill":
                    self.fsd_human_ambig.append(r)
                elif r.get("kind") == "music_neg" or r.get("is_music"):
                    self.fsd_music.append(r)
                elif r.get("kind") == "speech_neg" or r.get("is_speech_only"):
                    self.fsd_speech.append(r)
                else:
                    self.fsd_env.append(r)

        ls_name = {"train": "train_clean_100", "val": "dev_clean", "test": "test_clean"}[split]
        ls_m = self.data_dir / "librispeech" / f"manifest_{ls_name}.json"
        self.librispeech: list[dict] = []
        if ls_m.exists():
            for r in json.loads(ls_m.read_text()):
                r.setdefault("source", "librispeech")
                self.librispeech.append(r)

        ami_m = self.data_dir / "ami" / f"manifest_{split}.json"
        self.ami: list[dict] = []
        if ami_m.exists():
            for r in json.loads(ami_m.read_text()):
                r.setdefault("source", "ami")
                self.ami.append(r)

        self.speech_pool: list[dict] = self.librispeech + self.ami

        self.vs_by_class: dict[int, list[dict]] = defaultdict(list)
        self.fsd_by_class: dict[int, list[dict]] = defaultdict(list)
        self.fsd_clean_by_class: dict[int, list[dict]] = defaultdict(list)
        self.pos_by_class: dict[int, list[dict]] = defaultdict(list)
        for r in self.vs_clips:
            r["is_clean_single"] = True
            for c in r["classes"]:
                self.vs_by_class[c].append(r)
                self.pos_by_class[c].append(r)
        for r in self.fsd_pos:
            clean = is_clean_single_source_fsd(r)
            r["is_clean_single"] = clean
            for c in r["classes"]:
                self.fsd_by_class[c].append(r)
                self.pos_by_class[c].append(r)
                if clean:
                    self.fsd_clean_by_class[c].append(r)

        self.active_classes = sorted(self.pos_by_class.keys())
        self.all_raw_clips: list[dict] = (
            self.vs_clips
            + self.fsd_pos
            + self.fsd_human_ambig
            + self.fsd_music
            + self.fsd_speech
            + self.fsd_env
        )

        # Load RIRs grouped by room_id for room-balanced real-space augmentation
        self.rirs: list[np.ndarray] = []
        self.rirs_by_room: dict[str, list[np.ndarray]] = defaultdict(list)
        rir_dir = self.data_dir / "rirs"
        rir_m = rir_dir / "manifest.json"
        if rir_m.exists():
            for idx_r, entry in enumerate(json.loads(rir_m.read_text())):
                try:
                    if isinstance(entry, dict):
                        rp = Path(entry["path"]) if "path" in entry else (rir_dir / str(entry["rel_path"]))
                        rm = str(entry.get("room_id", f"room_{idx_r}"))
                    else:
                        rp = Path(entry)
                        rm = rp.stem.split("_pos")[0]
                    w = load_wav_16k(rp)[: int(1.2 * SR)]
                    self.rirs.append(w)
                    self.rirs_by_room[rm].append(w)
                except Exception:
                    pass
        self.rir_rooms: list[str] = sorted(self.rirs_by_room.keys())

        # Load strictly train-only offline AudioSet teacher cache via zero-copy mmap (NEVER for val/test!)
        self.teacher: TeacherTargetStore | None = None
        tdir = self.data_dir / "teacher_cache"
        if split == "train" and ((tdir / "clip_probs.npy").is_file() or (tdir / "clip_targets.npz").is_file()):
            self.teacher = TeacherTargetStore(tdir)

    def sample_rir(self, rng: random.Random) -> np.ndarray | None:
        if not self.rir_rooms:
            return None
        rm = rng.choice(self.rir_rooms)
        return rng.choice(self.rirs_by_room[rm])

    def sample_pos_for_class(self, cls_idx: int, rng: random.Random) -> dict:
        """Sample clean single-source clips for stream splicing (70% VocalSound / 30% clean FSD50K when both exist)."""
        vs_p = self.vs_by_class.get(cls_idx)
        fsd_clean = self.fsd_clean_by_class.get(cls_idx)
        fsd_any = self.fsd_by_class.get(cls_idx)
        fsd_p = fsd_clean if fsd_clean else fsd_any
        if vs_p and fsd_p:
            return rng.choice(vs_p) if rng.random() < 0.70 else rng.choice(fsd_p)
        if vs_p:
            return rng.choice(vs_p)
        return rng.choice(fsd_p)


class DualSupervisionVocalDataset(Dataset):
    """Iter-4 unified dataset combining:
      - 36% continuous spliced dialogue streams (9-way [bg, speech, 7 cues], sharp onset weighting)
      - 18% pure hard-negative speech/dark-headset/music/env streams
      - 46% raw clips with offline Melati-EAT-Large + CED-Base distillation (VocalSound + ALL ~31k
        commercial-safe FSD50K incl. Whispering/Singing/Crowd/Chatter + cold-start LibriSpeech/AMI speech!)
    """

    def __init__(
        self,
        pool: VocalCuesDataPool,
        n_samples: int = 12800,
        stream_sec: float = 6.0,
        seed: int = 20261228,
        training: bool = True,
    ) -> None:
        self.pool = pool
        self.n_samples = n_samples
        self.stream_sec = stream_sec
        self.n_audio = int(round(stream_sec * SR))
        self.n_mel = int(round(stream_sec * 100))
        self.n_frames = self.n_mel // 2
        self.base_seed = seed
        self.training = training
        self.epoch = 0

    def set_epoch(self, epoch: int) -> None:
        self.epoch = epoch

    def __len__(self) -> int:
        return self.n_samples

    def _build_carrier(self, rng: random.Random, mode: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Build carrier audio + speech_active [n_frames] + music_active [n_frames]."""
        buf = np.zeros(self.n_audio, dtype=np.float32)
        speech_active = np.zeros(self.n_frames, dtype=np.float32)
        music_active = np.zeros(self.n_frames, dtype=np.float32)

        noise_db = rng.uniform(-56.0, -34.0)
        buf += _pink_noise(self.n_audio, rng) * (10.0 ** (noise_db / 20.0))

        if mode in ("speech", "speech_music") and self.pool.speech_pool:
            # 45% start immediately near t=0.0-0.15s to kill zero-state cold-start laughter false positives!
            cursor = int(rng.uniform(0.0, 0.15) * SR) if rng.random() < 0.45 else int(rng.uniform(0.15, 0.85) * SR)
            while cursor < self.n_audio - int(0.4 * SR):
                rec = rng.choice(self.pool.speech_pool)
                w = load_wav_16k(rec["path"])
                if w.size < int(0.4 * SR):
                    continue
                seg_len = min(w.size, int(rng.uniform(1.2, 3.6) * SR))
                st = rng.randint(0, max(0, w.size - seg_len))
                seg = _cosine_fade(w[st : st + seg_len], fade_ms=20.0)
                if self.training and rng.random() < 0.25:
                    seg = _apply_bandlimit(seg, rng, force_dark=True)
                target_rms = 10.0 ** (rng.uniform(-27.0, -14.0) / 20.0)
                seg = seg * (target_rms / max(_rms(seg), 1e-6))
                end = min(self.n_audio, cursor + seg.size)
                buf[cursor:end] += seg[: end - cursor]
                f0 = cursor // 320
                f1 = min(self.n_frames, (end + 319) // 320)
                speech_active[f0:f1] = 1.0
                cursor = end + int(rng.uniform(0.30, 1.35) * SR)

        if mode in ("music", "speech_music") and self.pool.fsd_music:
            rec = rng.choice(self.pool.fsd_music)
            m = load_wav_16k(rec["path"])
            if m.size >= int(0.5 * SR):
                reps = int(math.ceil(self.n_audio / m.size))
                m = np.tile(m, reps)[: self.n_audio]
                db = rng.uniform(-28.0, -16.0) if mode == "music" else rng.uniform(-36.0, -24.0)
                buf += m * (10.0 ** (db / 20.0) / max(_rms(m), 1e-6))
                music_active[:] = 1.0

        if mode == "env" and (self.pool.fsd_env or self.pool.fsd_speech):
            src_pool = self.pool.fsd_env + self.pool.fsd_speech
            for _ in range(rng.randint(1, 3)):
                rec = rng.choice(src_pool)
                e = load_wav_16k(rec["path"])
                if e.size < int(0.2 * SR):
                    continue
                seg_len = min(e.size, int(rng.uniform(0.8, 3.2) * SR))
                st = rng.randint(0, max(0, e.size - seg_len))
                seg = _cosine_fade(e[st : st + seg_len], fade_ms=20.0)
                seg = seg * (10.0 ** (rng.uniform(-26.0, -14.0) / 20.0) / max(_rms(seg), 1e-6))
                pos = rng.randint(0, max(0, self.n_audio - seg.size))
                buf[pos : pos + seg.size] += seg
                if rec.get("kind") == "speech_neg":
                    speech_active[pos // 320 : min(self.n_frames, (pos + seg.size + 319) // 320)] = 1.0

        return buf, speech_active, music_active

    def _make_spliced_stream(self, rng: random.Random, hard_negative: bool) -> dict[str, torch.Tensor]:
        pause_spliced = (not hard_negative) and bool(self.pool.speech_pool) and (rng.random() < 0.52)
        if hard_negative:
            mode = rng.choices(["speech", "speech_music", "music", "env"], weights=[0.48, 0.16, 0.22, 0.14])[0]
        else:
            mode = "quiet" if pause_spliced else rng.choices(["speech", "speech_music", "quiet", "env"], weights=[0.48, 0.20, 0.20, 0.12])[0]
        wav, speech_active, music_active = self._build_carrier(rng, mode)

        # 9-way frame class labels: 0 = bg_silence_noise_music, 1 = clean_speech, 2..8 = CLASSES[0..6], -100 = ignore
        y_cls = np.where(speech_active > 0.5, 1, 0).astype(np.int64)
        w_cls = np.full(self.n_frames, 1.45 if hard_negative else 1.0, dtype=np.float32)
        w_cls += (speech_active + music_active).clip(0.0, 1.0) * 0.45
        y_frame = np.zeros((self.n_frames, N_CLASSES), dtype=np.float32)
        y_aux = np.zeros((self.n_frames, N_AUX), dtype=np.float32)
        w_frame = np.full((self.n_frames, N_CLASSES), 1.45 if hard_negative else 1.0, dtype=np.float32)
        w_aux = np.full((self.n_frames, N_AUX), 0.5, dtype=np.float32)

        def _mark_cue_span(f0: int, f1: int, cls_idx: int, rec: dict) -> None:
            if f1 <= f0:
                return
            y_cls[f0:f1] = cls_idx + 2  # 2..8 = CLASSES[0..6]
            w_cls[f0:f1] = 2.6
            # Sharpen 64 ms barge-in response: weight first 6 frames (120 ms) 5x and DO NOT mask pre-onset!
            w_cls[f0 : min(f1, f0 + 6)] = 5.0
            if f1 + 2 <= self.n_frames:
                y_cls[f1 : f1 + 2] = np.where(y_cls[f1 : f1 + 2] <= 1, -100, y_cls[f1 : f1 + 2])
            po0, po1 = min(self.n_frames, f1 + 2), min(self.n_frames, f1 + 12)
            if po1 > po0:
                w_cls[po0:po1] = np.where(y_cls[po0:po1] <= 1, np.maximum(w_cls[po0:po1], 2.5), w_cls[po0:po1])
            y_frame[f0:f1, cls_idx] = 1.0
            w_frame[f0:f1, cls_idx] = 3.0
            for ac in rec.get("aux_classes", []):
                y_aux[f0:f1, ac] = 1.0
                w_aux[f0:f1, ac] = 5.0

        if not hard_negative and self.pool.active_classes:
            if pause_spliced:
                cursor = int(rng.uniform(0.05, 0.30) * SR)
                n_events = rng.randint(1, 2)
                for k in range(n_events + 1):
                    if cursor < self.n_audio - int(0.5 * SR):
                        rec_sp = rng.choice(self.pool.speech_pool)
                        w_sp = load_wav_16k(rec_sp["path"])
                        sp_len = min(w_sp.size, int(rng.uniform(1.0, 2.0) * SR), self.n_audio - cursor)
                        if sp_len >= int(0.35 * SR):
                            st = rng.randint(0, max(0, w_sp.size - sp_len))
                            sp_seg = _cosine_fade(w_sp[st : st + sp_len], fade_ms=20.0)
                            if self.training and rng.random() < 0.25:
                                sp_seg = _apply_bandlimit(sp_seg, rng, force_dark=True)
                            sp_seg = sp_seg * ((10.0 ** (rng.uniform(-26.0, -14.0) / 20.0)) / max(_rms(sp_seg), 1e-6))
                            wav[cursor : cursor + sp_seg.size] += sp_seg
                            f0s, f1s = cursor // 320, min(self.n_frames, (cursor + sp_seg.size + 319) // 320)
                            y_cls[f0s:f1s] = 1
                            speech_active[f0s:f1s] = 1.0
                            w_cls[f0s:f1s] = np.maximum(w_cls[f0s:f1s], 1.65)
                            cursor += sp_seg.size + int(rng.uniform(0.15, 0.40) * SR)
                    if k < n_events and cursor < self.n_audio - int(0.45 * SR):
                        cls_idx = rng.choice(self.pool.active_classes)
                        rec = self.pool.sample_pos_for_class(cls_idx, rng)
                        max_d = min(2.0, (self.n_audio - cursor - int(0.20 * SR)) / float(SR))
                        if max_d < 0.25:
                            break
                        seg = _extract_active_segment(rec, rng, max_dur_s=max_d)
                        if self.training and rng.random() < 0.35:
                            seg = _apply_speed_perturb(seg, rng.uniform(0.92, 1.08))
                        if seg.size < int(0.10 * SR) or cursor + seg.size >= self.n_audio:
                            continue
                        seg = seg * ((10.0 ** (rng.uniform(-22.0, -12.0) / 20.0)) / max(_rms(seg), 1e-6))
                        pos = cursor
                        wav[pos : pos + seg.size] += seg
                        _mark_cue_span(max(0, pos // 320), min(self.n_frames, (pos + seg.size) // 320), cls_idx, rec)
                        cursor = pos + seg.size + int(rng.uniform(0.18, 0.45) * SR)
            else:
                n_events = rng.randint(1, 3)
                carrier_rms = max(_rms(wav), 0.03)
                slot_len = (self.n_audio - int(0.4 * SR)) // n_events
                for k in range(n_events):
                    cls_idx = rng.choice(self.pool.active_classes)
                    rec = self.pool.sample_pos_for_class(cls_idx, rng)
                    seg = _extract_active_segment(rec, rng, max_dur_s=min(2.2, slot_len / float(SR) - 0.25))
                    if self.training and rng.random() < 0.35:
                        seg = _apply_speed_perturb(seg, rng.uniform(0.92, 1.08))
                    if seg.size < int(0.10 * SR) or seg.size >= slot_len - int(0.15 * SR):
                        continue
                    s_lo = int(0.20 * SR) + k * slot_len
                    s_hi = max(s_lo, s_lo + slot_len - seg.size - int(0.15 * SR))
                    pos = rng.randint(s_lo, min(s_hi, self.n_audio - seg.size - int(0.10 * SR)))
                    snr_db = rng.uniform(0.0, 12.0) if cls_idx in (1, 5, 6) else rng.uniform(2.0, 15.0)
                    target_rms = min(0.35, carrier_rms * (10.0 ** (snr_db / 20.0)))
                    seg = seg * (target_rms / max(_rms(seg), 1e-6))
                    wav[pos : pos + seg.size] += seg
                    _mark_cue_span(max(0, pos // 320), min(self.n_frames, (pos + seg.size) // 320), cls_idx, rec)

        if self.training:
            rir = self.pool.sample_rir(rng)
            if rir is not None and rng.random() < 0.35:
                wav = _apply_rir(wav, rir, rng)
            if rng.random() < 0.42:
                wav = _apply_tilt_eq(wav, rng)
            if rng.random() < 0.28:
                wav = _apply_bandlimit(wav, rng)
            wav = wav * (10.0 ** (rng.uniform(-18.0, 5.0) / 20.0))

        peak = float(np.max(np.abs(wav)))
        if peak > 0.98:
            wav = wav * (0.95 / peak)

        y_env = np.zeros((self.n_frames, 3), dtype=np.float32)
        y_env[:, 0] = speech_active
        y_env[:, 2] = music_active

        return {
            "wav": torch.from_numpy(wav.astype(np.float32)),
            "mode": torch.tensor(0, dtype=torch.long),
            "has_span_frames": torch.tensor(1, dtype=torch.long),
            "is_hard_label": torch.tensor(1, dtype=torch.long),
            "y_cls": torch.from_numpy(y_cls),
            "w_cls": torch.from_numpy(w_cls),
            "y_frame": torch.from_numpy(y_frame),
            "w_frame": torch.from_numpy(w_frame),
            "y_aux": torch.from_numpy(y_aux),
            "w_aux": torch.from_numpy(w_aux),
            "y_env": torch.from_numpy(y_env),
            "y_clip": torch.zeros(N_CLASSES, dtype=torch.float32),
            "m_clip": torch.zeros(N_CLASSES, dtype=torch.float32),
            "y_aux_clip": torch.zeros(N_AUX, dtype=torch.float32),
            "m_aux_clip": torch.zeros(N_AUX, dtype=torch.float32),
            "vs_target": torch.tensor(-1, dtype=torch.long),
            "valid_frames": torch.tensor(self.n_frames, dtype=torch.long),
            "t_clip_probs": torch.zeros(N_TEACHER_CH, dtype=torch.float32),
            "has_teacher_clip": torch.tensor(0, dtype=torch.long),
            "t_frame_probs": torch.zeros((self.n_frames, N_TEACHER_CH), dtype=torch.float32),
            "has_teacher_frame": torch.tensor(0, dtype=torch.long),
            "t_embed": torch.zeros(TEACHER_EMBED_DIM, dtype=torch.float32),
            "has_teacher_embed": torch.tensor(0, dtype=torch.long),
        }

    def _load_raw_clip_item(self, rng: random.Random) -> dict:
        """Sample raw clips across VocalSound, ALL FSD50K (incl. human_ambig_distill), AND cold-start LibriSpeech/AMI."""
        roll = rng.random()
        if self.pool.vs_clips and roll < 0.28:
            rec = rng.choice(self.pool.vs_clips)
        elif self.pool.fsd_pos and roll < 0.50:
            rec = rng.choice(self.pool.fsd_pos)
        elif self.pool.fsd_human_ambig and roll < 0.64:
            rec = rng.choice(self.pool.fsd_human_ambig)
        elif self.pool.speech_pool and roll < 0.84:
            # Cold-start speech hard negatives starting right at t=0.0s (kills 54% LibriSpeech & 82% AMI FPs!)
            rec = rng.choice(self.pool.speech_pool)
        else:
            neg_pool = self.pool.fsd_music + self.pool.fsd_speech + self.pool.fsd_env
            rec = rng.choice(neg_pool) if neg_pool else rng.choice(self.pool.all_raw_clips)

        wav = load_wav_16k(rec["path"])
        raw_spans = [(float(s[0]), float(s[1])) for s in (rec.get("spans") or [])]
        src = str(rec.get("source", "fsd50k"))
        cid = str(rec.get("id", ""))

        speed_f = 1.0
        if self.training and rng.random() < 0.30:
            speed_f = rng.uniform(0.93, 1.07)
            wav = _apply_speed_perturb(wav, speed_f)
            raw_spans = [(a / speed_f, b / speed_f) for a, b in raw_spans]
        if self.training:
            rir = self.pool.sample_rir(rng)
            if rir is not None and rng.random() < 0.30:
                wav = _apply_rir(wav, rir, rng)
            if rng.random() < 0.40:
                wav = _apply_tilt_eq(wav, rng)
            if src in ("librispeech", "ami") and rng.random() < 0.38:
                # Explicitly train dark/muffled-headset & telephony speech to stay cleanly in class 1 (speech)!
                wav = _apply_bandlimit(wav, rng, force_dark=True)
            elif rng.random() < 0.24:
                wav = _apply_bandlimit(wav, rng)

        crop_st_s = 0.0
        if wav.size > self.n_audio:
            if raw_spans:
                c_samp = int(round(0.5 * (raw_spans[0][0] + raw_spans[0][1]) * SR))
                st = max(0, min(wav.size - self.n_audio, c_samp - self.n_audio // 2))
            elif src in ("librispeech", "ami") and rng.random() < 0.55:
                st = 0  # preserve exact utterance onset from t=0.0s!
            else:
                st = rng.randint(0, wav.size - self.n_audio)
            wav = wav[st : st + self.n_audio]
            crop_st_s = st / float(SR)

        adj_spans: list[tuple[float, float]] = []
        dur_s = wav.size / float(SR)
        for a, b in raw_spans:
            aa = max(0.0, a - crop_st_s)
            bb = min(dur_s, b - crop_st_s)
            if bb - aa >= 0.06:
                adj_spans.append((aa, bb))

        if self.training:
            gain_lo = -16.0 if src in ("librispeech", "ami") else -12.0
            wav = wav * (10.0 ** (rng.uniform(gain_lo, 5.0) / 20.0))
        peak = float(np.max(np.abs(wav)))
        if peak > 0.98:
            wav = wav * (0.95 / peak)

        y_clip = np.zeros(N_CLASSES, dtype=np.float32)
        m_clip = np.ones(N_CLASSES, dtype=np.float32)
        y_aux = np.zeros(N_AUX, dtype=np.float32)
        m_aux = np.zeros(N_AUX, dtype=np.float32)
        vs_target = -1
        is_hard_label = 1

        for c in rec.get("classes", []):
            y_clip[c] = 1.0
        for ac in rec.get("aux_classes", []):
            y_aux[ac] = 1.0

        t_clip = None
        t_embed = None
        t_wins = None
        if self.pool.teacher is not None and cid:
            t_clip, t_embed = self.pool.teacher.get_clip(cid)
            t_wins = self.pool.teacher.get_windows(cid)

        if src == "vocalsound":
            m_clip[6] = 0.0
            vs_target = int(rec["classes"][0])
        elif src == "fsd50k":
            m_aux[:] = 1.0
            if rec.get("kind") == "human_ambig_distill":
                # Pure teacher distillation on Whispering/Singing/Crowd/Chatter/Groan/Yawn (never corrupt hard labels!)
                is_hard_label = 0 if t_clip is not None else 1
                m_clip[:] = 0.0 if is_hard_label == 0 else 1.0
                m_aux[:] = 0.0 if is_hard_label == 0 else 1.0
            elif rec.get("kind") == "vocal_pos":
                # Unmask throat_clearing & sniff ONLY via teacher targets; keep hard-label mask on unlabeled FSD classes
                m_clip[3] = 0.0
                m_clip[5] = 0.0
        elif src in ("librispeech", "ami"):
            # Guard against real unannotated laughter/breaths inside AMI or LibriSpeech using offline teacher!
            if t_clip is not None and float(np.max(t_clip[:7])) >= 0.25:
                is_hard_label = 0
                m_clip[:] = 0.0
            else:
                m_aux[:] = 1.0

        return {
            "wav": wav,
            "y_clip": y_clip,
            "m_clip": m_clip,
            "y_aux": y_aux,
            "m_aux": m_aux,
            "vs_target": vs_target,
            "adj_spans": adj_spans,
            "source": src,
            "kind": str(rec.get("kind", "")),
            "clean_single": bool(rec.get("is_clean_single", False)),
            "is_hard_label": is_hard_label,
            "crop_st_s": crop_st_s,
            "t_clip": t_clip,
            "t_embed": t_embed,
            "t_wins": t_wins,
        }

    def _make_raw_clip(self, rng: random.Random) -> dict[str, torch.Tensor]:
        item = self._load_raw_clip_item(rng)
        wav = item["wav"]
        y_clip, m_clip = item["y_clip"], item["m_clip"]
        y_aux, m_aux = item["y_aux"], item["m_aux"]
        vs_target = item["vs_target"]
        is_hard_label = item["is_hard_label"]
        src = item["source"]
        valid_frames = max(1, min(self.n_frames, int(math.ceil(wav.size / 320.0))))

        y_cls = np.full(self.n_frames, -100, dtype=np.int64)
        w_cls = np.zeros(self.n_frames, dtype=np.float32)
        y_frame = np.zeros((self.n_frames, N_CLASSES), dtype=np.float32)
        w_frame = np.zeros((self.n_frames, N_CLASSES), dtype=np.float32)
        y_aux_f = np.zeros((self.n_frames, N_AUX), dtype=np.float32)
        w_aux_f = np.zeros((self.n_frames, N_AUX), dtype=np.float32)
        y_env = np.zeros((self.n_frames, 3), dtype=np.float32)
        has_span_frames = 0

        t_clip_arr = np.zeros(N_TEACHER_CH, dtype=np.float32)
        has_t_clip = 0
        t_frame_arr = np.zeros((self.n_frames, N_TEACHER_CH), dtype=np.float32)
        has_t_frame = 0
        t_embed_arr = np.zeros(TEACHER_EMBED_DIM, dtype=np.float32)
        has_t_embed = 0

        # Mixup only between hard-labeled non-speech-cold-start items (18%)
        is_mixup = self.training and is_hard_label == 1 and src in ("vocalsound", "fsd50k") and rng.random() < 0.18
        if is_mixup:
            item2 = self._load_raw_clip_item(rng)
            lam = float(np.random.default_rng(rng.randint(0, 2**31 - 1)).beta(0.4, 0.4))
            wav2 = item2["wav"]
            L = max(wav.size, wav2.size)
            a = np.pad(wav, (0, L - wav.size))
            b = np.pad(wav2, (0, L - wav2.size))
            wav = (lam * a + (1.0 - lam) * b).astype(np.float32)
            y_clip = np.maximum(y_clip, item2["y_clip"])
            m_clip = np.minimum(m_clip, item2["m_clip"])
            y_aux = np.maximum(y_aux, item2["y_aux"])
            m_aux = np.minimum(m_aux, item2["m_aux"])
            valid_frames = max(1, min(self.n_frames, int(math.ceil(L / 320.0))))
            vs_target = -1
            if item["t_clip"] is not None and item2["t_clip"] is not None:
                # Multi-label mixup teacher target: noisy-OR soft union
                t_clip_arr = 1.0 - (1.0 - item["t_clip"]) * (1.0 - item2["t_clip"])
                has_t_clip = 1
        else:
            if item["t_clip"] is not None:
                t_clip_arr = item["t_clip"]
                has_t_clip = 1
            if item["t_embed"] is not None:
                t_embed_arr = item["t_embed"]
                has_t_embed = 1
            if item["t_wins"] is not None:
                t_frame_arr = _interpolate_windows_to_50hz(
                    item["t_wins"], item["crop_st_s"], wav.size / float(SR), self.n_frames, valid_frames
                )
                has_t_frame = 1

            is_pos_clip = float(np.sum(y_clip)) > 0.5 or float(np.sum(y_aux)) > 0.5
            if is_hard_label == 1 and not is_pos_clip:
                # Pure clean speech (class 1) or pure music/env negative (class 0) starting right at t=0.0s!
                is_sp = src in ("librispeech", "ami") or item["kind"] == "speech_neg"
                y_cls[:valid_frames] = 1 if is_sp else 0
                w_cls[:valid_frames] = 1.65 if is_sp else 1.40
                if is_sp:
                    # Emphasize cold-start onset frames (0..0.8 s) to eradicate utterance-start laughter FPs!
                    w_cls[: min(valid_frames, 40)] = 2.5
                    y_env[:valid_frames, 0] = 1.0
                elif item["kind"] == "music_neg":
                    y_env[:valid_frames, 2] = 1.0
                w_frame[:valid_frames, :] = 1.40 * m_clip[None, :]
                w_aux_f[:valid_frames, :] = 0.5 * m_aux[None, :]
                has_span_frames = 1
            elif is_hard_label == 1 and item["clean_single"] and item["adj_spans"]:
                y_cls[:valid_frames] = 0
                w_cls[:valid_frames] = 1.0
                pos_c = int(np.where(y_clip > 0.5)[0][0])
                for a_s, b_s in item["adj_spans"]:
                    f0 = max(0, int(round(a_s * 50.0)))
                    f1 = min(valid_frames, max(f0 + 2, int(round(b_s * 50.0))))
                    y_cls[f0:f1] = pos_c + 2
                    w_cls[f0:f1] = 2.6
                    w_cls[f0 : min(f1, f0 + 6)] = 5.0
                    if f1 + 2 <= valid_frames:
                        y_cls[f1 : f1 + 2] = np.where(y_cls[f1 : f1 + 2] <= 1, -100, y_cls[f1 : f1 + 2])
                    po0, po1 = min(valid_frames, f1 + 2), min(valid_frames, f1 + 12)
                    if po1 > po0:
                        w_cls[po0:po1] = np.where(y_cls[po0:po1] <= 1, np.maximum(w_cls[po0:po1], 2.5), w_cls[po0:po1])
                    y_frame[f0:f1, pos_c] = 1.0
                    w_frame[f0:f1, pos_c] = 3.0
                has_span_frames = 1

        if wav.size < self.n_audio:
            pad_n = self.n_audio - wav.size
            pad = _pink_noise(pad_n, rng) * (10.0 ** (rng.uniform(-65.0, -52.0) / 20.0))
            wav = np.concatenate([wav, pad])
        else:
            wav = wav[: self.n_audio]

        return {
            "wav": torch.from_numpy(wav.astype(np.float32)),
            "mode": torch.tensor(1, dtype=torch.long),
            "has_span_frames": torch.tensor(has_span_frames, dtype=torch.long),
            "is_hard_label": torch.tensor(is_hard_label, dtype=torch.long),
            "y_cls": torch.from_numpy(y_cls),
            "w_cls": torch.from_numpy(w_cls),
            "y_frame": torch.from_numpy(y_frame),
            "w_frame": torch.from_numpy(w_frame),
            "y_aux": torch.from_numpy(y_aux_f),
            "w_aux": torch.from_numpy(w_aux_f),
            "y_env": torch.from_numpy(y_env),
            "y_clip": torch.from_numpy(y_clip),
            "m_clip": torch.from_numpy(m_clip),
            "y_aux_clip": torch.from_numpy(y_aux),
            "m_aux_clip": torch.from_numpy(m_aux),
            "vs_target": torch.tensor(vs_target, dtype=torch.long),
            "valid_frames": torch.tensor(valid_frames, dtype=torch.long),
            "t_clip_probs": torch.from_numpy(t_clip_arr),
            "has_teacher_clip": torch.tensor(has_t_clip, dtype=torch.long),
            "t_frame_probs": torch.from_numpy(t_frame_arr),
            "has_teacher_frame": torch.tensor(has_t_frame, dtype=torch.long),
            "t_embed": torch.from_numpy(t_embed_arr),
            "has_teacher_embed": torch.tensor(has_t_embed, dtype=torch.long),
        }

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        seed = self.base_seed + self.epoch * 1_000_003 + idx * 97
        rng = random.Random(seed)
        roll = rng.random()
        if roll < 0.36:
            return self._make_spliced_stream(rng, hard_negative=False)
        if roll < 0.54:
            return self._make_spliced_stream(rng, hard_negative=True)
        return self._make_raw_clip(rng)
