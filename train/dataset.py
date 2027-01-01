"""v0.2.0 Dual-supervision, reverberant-hardened, speech-over-music overlap & 13-ch distillation datasets."""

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
N_TEACHER_CH = 13  # [10 cues, gasp(aux0), speech_present(aux1), whispering(env)]
TEACHER_EMBED_DIM = 768

NOISY_FSD_CO_LABELS: frozenset[str] = frozenset({
    "Speech", "Male_speech_and_man_speaking", "Female_speech_and_woman_speaking",
    "Child_speech_and_kid_speaking", "Conversation", "Chatter", "Crowd",
    "Applause", "Television", "Wind", "Vehicle", "Bird", "Engine",
    "Traffic_noise_and_roadway_noise", "Cheering", "Screaming",
})

SINGING_LABELS: frozenset[str] = frozenset({"Singing", "Female_singing", "Male_singing"})

MUSIC_PRIORITY_LABELS: frozenset[str] = frozenset({
    "Singing", "Female_singing", "Male_singing", "Piano", "Keyboard_(musical)",
    "Guitar", "Acoustic_guitar", "Electric_guitar", "Bass_guitar",
})

DOG_LABELS: frozenset[str] = frozenset({"Bark", "Dog", "Growling"})


def is_clean_single_source_fsd(rec: dict) -> bool:
    """True when an FSD50K clip has a single primary class and no noisy Speech/Crowd/etc. co-labels."""
    cls = rec.get("classes", [])
    if len(cls) != 1:
        return False
    raw = set(rec.get("raw_labels", []))
    if raw & NOISY_FSD_CO_LABELS:
        return False
    c = cls[0]
    if c not in (7, 9) and bool(raw & {"Music", "Singing", "Musical_instrument", "Dog", "Bark", "Siren", "Alarm"}):
        return False
    return True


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
    alpha = rng.uniform(-0.38, 0.38)
    if abs(alpha) < 0.03:
        return x
    y = np.empty_like(x)
    y[0] = x[0]
    y[1:] = x[1:] - alpha * x[:-1]
    return y * (_rms(x) / max(_rms(y), 1e-6))


def _apply_bandlimit(x: np.ndarray, rng: random.Random, force_dark: bool = False) -> np.ndarray:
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


def _apply_rir(x: np.ndarray, rir: np.ndarray, rng: random.Random, force_full_wet: bool = False) -> np.ndarray:
    h = rir[: int(1.5 * SR)]
    wet = signal.fftconvolve(x, h, mode="full")[: x.size].astype(np.float32)
    if force_full_wet or rng.random() < 0.50:
        y = wet
    else:
        mix = rng.uniform(0.45, 0.95)
        y = (1.0 - mix) * x + mix * wet
    return y * (_rms(x) / max(_rms(y), 1e-6))


_PINK_BANK: np.ndarray | None = None


def _pink_noise(n: int, rng: random.Random) -> np.ndarray:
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
        if rec.get("kind") == "music_pos":
            st = rng.randint(0, seg.size - max_n)
            seg = seg[st : st + max_n]
        else:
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
    n_ch = min(N_TEACHER_CH, win_probs.shape[1]) if win_probs.ndim == 2 else N_TEACHER_CH
    out = np.zeros((n_frames, N_TEACHER_CH), dtype=np.float32)
    if win_probs.shape[0] == 0 or valid_frames <= 0:
        return out
    centers = np.arange(win_probs.shape[0], dtype=np.float32) * hop_s + 0.5 * win_s
    t_grid = crop_st_s + (np.arange(valid_frames, dtype=np.float32) + 0.5) * FRAME_HOP_S
    wp = win_probs.astype(np.float32)
    for ch in range(n_ch):
        out[:valid_frames, ch] = np.interp(t_grid, centers, wp[:, ch])
    return out


class TeacherTargetStore:
    """Zero-copy mmap lookup for offline 13-ch CED-Base + Melati-EAT-Large soft targets."""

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
        c = self.cache_dir
        if (c / "clip_probs.npy").is_file() and (c / "clip_ids.json").is_file():
            cids = json.loads((c / "clip_ids.json").read_text())
            self.clip_idx = {str(x): i for i, x in enumerate(cids)}
            self.clip_probs = np.load(c / "clip_probs.npy", mmap_mode="r")
            self.clip_embeds = np.load(c / "clip_embeds.npy", mmap_mode="r")
        if (c / "win_probs.npy").is_file() and (c / "win_ids.json").is_file():
            wids = json.loads((c / "win_ids.json").read_text())
            self.win_idx = {str(x): i for i, x in enumerate(wids)}
            self.win_offsets = np.load(c / "win_offsets.npy", mmap_mode="r")
            self.win_probs = np.load(c / "win_probs.npy", mmap_mode="r")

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
    """Holds commercial-safe manifests across all 10 classes + OpenRIR-CCBY split-disjoint rooms + teachers."""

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
        self.fsd_music_priority: list[dict] = []
        self.fsd_singing: list[dict] = []
        self.fsd_pigu: list[dict] = []
        self.fsd_alert: list[dict] = []
        self.fsd_dog: list[dict] = []
        self.fsd_alarm: list[dict] = []
        self.fsd_crying: list[dict] = []
        self.fsd_speech: list[dict] = []
        self.fsd_env: list[dict] = []
        self.fsd_human_ambig: list[dict] = []
        self.fsd_speech_music: list[dict] = []

        fsd_m = self.data_dir / "fsd50k" / f"manifest_{fsd_split}.json"
        if fsd_m.exists():
            for r in json.loads(fsd_m.read_text()):
                r["source"] = "fsd50k"
                kind = r.get("kind", "")
                raw_set = set(r.get("raw_labels", []))
                cls = r.get("classes", [])
                if kind == "vocal_pos" or (cls and any(c in (0, 1, 2, 3, 4, 5, 6, 8) for c in cls)):
                    self.fsd_pos.append(r)
                    if 8 in cls:
                        self.fsd_crying.append(r)
                elif kind == "music_pos" or (7 in cls and kind != "vocal_pos"):
                    self.fsd_music.append(r)
                    if raw_set & MUSIC_PRIORITY_LABELS:
                        self.fsd_music_priority.append(r)
                    if raw_set & SINGING_LABELS:
                        self.fsd_singing.append(r)
                    elif raw_set & MUSIC_PRIORITY_LABELS:
                        self.fsd_pigu.append(r)
                elif kind == "alert_pos" or (9 in cls and kind != "vocal_pos"):
                    self.fsd_alert.append(r)
                    if raw_set & DOG_LABELS:
                        self.fsd_dog.append(r)
                    else:
                        self.fsd_alarm.append(r)
                elif kind == "speech_music_distill":
                    self.fsd_speech_music.append(r)
                elif kind == "human_ambig_distill":
                    self.fsd_human_ambig.append(r)
                elif kind == "speech_neg" or r.get("is_speech_only"):
                    self.fsd_speech.append(r)
                else:
                    self.fsd_env.append(r)

        self.musan_music: list[dict] = []
        self.musan_vocal: list[dict] = []
        self.musan_instr: list[dict] = []
        mus_m = self.data_dir / "musan_music" / f"manifest_{split}.json"
        if mus_m.exists():
            for r in json.loads(mus_m.read_text()):
                r.setdefault("source", "musan_music")
                r["is_clean_single"] = True
                self.musan_music.append(r)
                if r.get("is_vocal_music"):
                    self.musan_vocal.append(r)
                else:
                    self.musan_instr.append(r)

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
        for r in self.fsd_pos + self.fsd_music + self.fsd_alert:
            clean = is_clean_single_source_fsd(r)
            r["is_clean_single"] = clean
            for c in r.get("classes", []):
                self.fsd_by_class[c].append(r)
                self.pos_by_class[c].append(r)
                if clean:
                    self.fsd_clean_by_class[c].append(r)
        for r in self.musan_music:
            self.pos_by_class[7].append(r)

        self.active_classes = sorted(self.pos_by_class.keys())
        self.music_all_pool: list[dict] = self.musan_music + self.fsd_music
        self.music_high_priority_pool: list[dict] = self.musan_music + self.fsd_music_priority
        self.all_raw_clips: list[dict] = (
            self.vs_clips + self.fsd_pos + self.fsd_music + self.fsd_alert
            + self.musan_music + self.fsd_speech_music + self.fsd_human_ambig
            + self.fsd_speech + self.fsd_env
        )

        # Load strictly split-disjoint OpenRIR-CCBY rooms!
        rir_subdir = {"train": "rirs", "val": "rirs_val", "test": "rirs_test"}.get(split, "rirs")
        rir_dir = self.data_dir / rir_subdir
        self.rirs: list[np.ndarray] = []
        self.rirs_by_room: dict[str, list[np.ndarray]] = defaultdict(list)
        rir_m = rir_dir / "manifest.json"
        if rir_m.exists():
            for idx_r, entry in enumerate(json.loads(rir_m.read_text())):
                try:
                    rp = Path(entry["path"]) if isinstance(entry, dict) and "path" in entry else (
                        rir_dir / str(entry["rel_path"]) if isinstance(entry, dict) else Path(entry)
                    )
                    rm = str(entry.get("room_id", f"room_{idx_r}")) if isinstance(entry, dict) else rp.stem
                    w = load_wav_16k(rp)[: int(1.5 * SR)]
                    self.rirs.append(w)
                    self.rirs_by_room[rm].append(w)
                except Exception:
                    pass
        self.rir_rooms: list[str] = sorted(self.rirs_by_room.keys())

        # Strictly train-only offline 13-ch teacher cache (NEVER val or test!)
        self.teacher: TeacherTargetStore | None = None
        tdir = self.data_dir / "teacher_cache_v02"
        if split == "train" and (tdir / "clip_probs.npy").is_file():
            self.teacher = TeacherTargetStore(tdir)

    def sample_rir(self, rng: random.Random) -> np.ndarray | None:
        if not self.rir_rooms:
            return None
        rm = rng.choice(self.rir_rooms)
        return rng.choice(self.rirs_by_room[rm])

    def sample_music_clip(self, rng: random.Random) -> dict | None:
        roll = rng.random()
        if self.fsd_singing and roll < 0.34:
            return rng.choice(self.fsd_singing)
        if self.musan_vocal and roll < 0.60:
            return rng.choice(self.musan_vocal)
        if self.fsd_pigu and roll < 0.82:
            return rng.choice(self.fsd_pigu)
        if self.musan_instr and roll < 0.93:
            return rng.choice(self.musan_instr)
        if self.music_high_priority_pool and roll < 0.97:
            return rng.choice(self.music_high_priority_pool)
        if self.music_all_pool:
            return rng.choice(self.music_all_pool)
        return None

    def sample_alert_clip(self, rng: random.Random) -> dict | None:
        if self.fsd_dog and self.fsd_alarm:
            return rng.choice(self.fsd_dog) if rng.random() < 0.50 else rng.choice(self.fsd_alarm)
        if self.fsd_alert:
            return rng.choice(self.fsd_alert)
        return None

    def sample_pos_for_class(self, cls_idx: int, rng: random.Random) -> dict:
        if cls_idx == 7:
            rec = self.sample_music_clip(rng)
            if rec is not None:
                return rec
        if cls_idx == 9:
            rec = self.sample_alert_clip(rng)
            if rec is not None:
                return rec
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
    """v0.2.0 unified dataset:
      - 32% spliced vocal-cue dialogue streams (12-way [bg, speech, 10 cues] + speech_present)
      - 18% explicit speech-over-music / speech-over-alert & pure-music/alert overlap streams
      - 14% hard-negative reverberant/telephony speech & room-env streams
      - 36% raw clips with 13-ch offline CED-Base + Melati-EAT-Large distillation & 65% OpenRIR reverb
    """

    def __init__(
        self,
        pool: VocalCuesDataPool,
        n_samples: int = 16000,
        stream_sec: float = 6.0,
        seed: int = 20261230,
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
        buf = np.zeros(self.n_audio, dtype=np.float32)
        speech_active = np.zeros(self.n_frames, dtype=np.float32)
        music_active = np.zeros(self.n_frames, dtype=np.float32)

        # 25% exact digital zero / near-zero carrier so WebRTC DTX / mute-gate silence never corrupts speech onset!
        if not (self.training and rng.random() < 0.25):
            noise_db = rng.uniform(-58.0, -34.0)
            buf += _pink_noise(self.n_audio, rng) * (10.0 ** (noise_db / 20.0))

        if mode in ("speech", "speech_music") and self.pool.speech_pool:
            cursor = int(rng.uniform(0.0, 0.15) * SR) if rng.random() < 0.45 else int(rng.uniform(0.15, 0.85) * SR)
            while cursor < self.n_audio - int(0.4 * SR):
                rec = rng.choice(self.pool.speech_pool)
                w = load_wav_16k(rec["path"])
                if w.size < int(0.4 * SR):
                    continue
                seg_len = min(w.size, int(rng.uniform(1.2, 3.6) * SR))
                st = rng.randint(0, max(0, w.size - seg_len))
                seg = _cosine_fade(w[st : st + seg_len], fade_ms=20.0)
                if self.training and rng.random() < 0.30:
                    seg = _apply_bandlimit(seg, rng, force_dark=True)
                target_rms = 10.0 ** (rng.uniform(-27.0, -14.0) / 20.0)
                seg = seg * (target_rms / max(_rms(seg), 1e-6))
                end = min(self.n_audio, cursor + seg.size)
                buf[cursor:end] += seg[: end - cursor]
                f0 = cursor // 320
                f1 = min(self.n_frames, (end + 319) // 320)
                speech_active[f0:f1] = 1.0
                cursor = end + int(rng.uniform(0.30, 1.35) * SR)

        if mode == "speech_music":
            mrec = self.pool.sample_music_clip(rng)
            if mrec is not None:
                m = load_wav_16k(mrec["path"])
                if m.size >= int(0.5 * SR):
                    reps = int(math.ceil(self.n_audio / m.size))
                    m = np.tile(m, reps)[: self.n_audio]
                    db = rng.uniform(-34.0, -22.0)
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

    def _pack_stream_dict(
        self,
        wav: np.ndarray,
        y_cls: np.ndarray,
        w_cls: np.ndarray,
        y_frame: np.ndarray,
        w_frame: np.ndarray,
        y_aux: np.ndarray,
        w_aux: np.ndarray,
        y_env: np.ndarray,
    ) -> dict[str, torch.Tensor]:
        peak = float(np.max(np.abs(wav)))
        if peak > 0.98:
            wav = wav * (0.95 / peak)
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

    def _make_overlap_stream(self, rng: random.Random) -> dict[str, torch.Tensor]:
        """Dedicated stream for pure music/singing/alert AND speech-over-music/alert (trains speech_present!)."""
        is_music = rng.random() < 0.78
        cls_idx = 7 if is_music else 9
        bg_rec = self.pool.sample_music_clip(rng) if is_music else self.pool.sample_alert_clip(rng)
        if bg_rec is None:
            return self._make_spliced_stream(rng, hard_negative=False)

        if self.training and rng.random() < 0.25:
            wav = np.zeros(self.n_audio, dtype=np.float32)
        else:
            wav = _pink_noise(self.n_audio, rng) * (10.0 ** (rng.uniform(-60.0, -40.0) / 20.0))
        y_cls = np.zeros(self.n_frames, dtype=np.int64)
        w_cls = np.ones(self.n_frames, dtype=np.float32)
        y_frame = np.zeros((self.n_frames, N_CLASSES), dtype=np.float32)
        w_frame = np.ones((self.n_frames, N_CLASSES), dtype=np.float32)
        y_aux = np.zeros((self.n_frames, N_AUX), dtype=np.float32)
        w_aux = np.zeros((self.n_frames, N_AUX), dtype=np.float32)
        w_aux[:, 0] = 0.5
        is_vocal_mus = bool(bg_rec.get("is_vocal_music")) or bool(set(bg_rec.get("raw_labels", [])) & SINGING_LABELS)
        w_aux[:, 1] = 4.6 if is_vocal_mus else 3.4  # Strong speech_present=0 on pure singing/vocal-music/alert!
        y_env = np.zeros((self.n_frames, 3), dtype=np.float32)

        # Place background music/singing (continuous) or alert bursts
        if is_music:
            m = load_wav_16k(bg_rec["path"])
            if m.size < int(0.5 * SR):
                return self._make_spliced_stream(rng, hard_negative=False)
            if self.training and is_vocal_mus and rng.random() < 0.55:
                m = _apply_speed_perturb(m, rng.uniform(0.90, 1.10))
            start_pad = int(rng.uniform(0.0, 0.70) * SR)
            need = self.n_audio - start_pad
            if m.size < need:
                m = np.tile(m, int(math.ceil(need / m.size)))[:need]
            else:
                st = rng.randint(0, m.size - need)
                m = m[st : st + need]
            m = _cosine_fade(m, 25.0)
            bg_rms = 10.0 ** (rng.uniform(-25.0, -14.0) / 20.0)
            m = m * (bg_rms / max(_rms(m), 1e-6))
            wav[start_pad:] += m
            f0 = start_pad // 320
            y_cls[f0:] = cls_idx + 2
            w_cls[f0:] = 3.0 if is_vocal_mus else 2.4
            w_cls[f0 : min(self.n_frames, f0 + 8)] = 6.0  # Fast 64 ms music/singing onset!
            y_frame[f0:, cls_idx] = 1.0
            w_frame[f0:, cls_idx] = 3.8 if is_vocal_mus else 3.0
            y_env[f0:, 2] = 1.0
        else:
            bg_rms = 10.0 ** (rng.uniform(-24.0, -13.0) / 20.0)
            n_bursts = rng.randint(1, 3)
            slot = (self.n_audio - int(0.4 * SR)) // n_bursts
            for k in range(n_bursts):
                rec_a = bg_rec if k == 0 else (self.pool.sample_alert_clip(rng) or bg_rec)
                seg = _extract_active_segment(rec_a, rng, max_dur_s=min(2.2, slot / float(SR) - 0.1))
                if seg.size < int(0.10 * SR):
                    continue
                seg = seg * (bg_rms / max(_rms(seg), 1e-6))
                lo = int(0.15 * SR) + k * slot
                hi = max(lo, min(lo + slot - seg.size, self.n_audio - seg.size - 160))
                pos = rng.randint(lo, hi) if hi > lo else min(lo, self.n_audio - seg.size)
                wav[pos : pos + seg.size] += seg
                f0, f1 = max(0, pos // 320), min(self.n_frames, (pos + seg.size) // 320)
                y_cls[f0:f1] = cls_idx + 2
                w_cls[f0:f1] = 2.6
                w_cls[f0 : min(f1, f0 + 6)] = 5.0
                y_frame[f0:f1, cls_idx] = 1.0
                w_frame[f0:f1, cls_idx] = 3.0

        # 52% of overlap streams overlay REAL HUMAN SPEECH over the music/alert (SNR +2..+14 dB)!
        with_speech = bool(self.pool.speech_pool) and (rng.random() < 0.52)
        if with_speech:
            rec_sp = rng.choice(self.pool.speech_pool)
            w_sp = load_wav_16k(rec_sp["path"])
            if w_sp.size >= int(0.5 * SR):
                seg_len = min(w_sp.size, int(rng.uniform(1.6, 3.6) * SR))
                st = rng.randint(0, max(0, w_sp.size - seg_len))
                sp_seg = _cosine_fade(w_sp[st : st + seg_len], fade_ms=20.0)
                if self.training and rng.random() < 0.25:
                    sp_seg = _apply_bandlimit(sp_seg, rng, force_dark=True)
                snr_db = rng.uniform(2.0, 14.0)
                sp_rms = min(0.38, bg_rms * (10.0 ** (snr_db / 20.0)))
                sp_seg = sp_seg * (sp_rms / max(_rms(sp_seg), 1e-6))
                pos = rng.randint(int(0.4 * SR), max(int(0.4 * SR), self.n_audio - sp_seg.size - int(0.2 * SR)))
                wav[pos : pos + sp_seg.size] += sp_seg
                f0s, f1s = pos // 320, min(self.n_frames, (pos + sp_seg.size + 319) // 320)
                # Explicit multi-label speech_present = 1.0 with 7x onset weight!
                y_aux[f0s:f1s, 1] = 1.0
                w_aux[f0s:f1s, 1] = 5.0
                w_aux[f0s : min(f1s, f0s + 6), 1] = 7.0
                y_env[f0s:f1s, 0] = 1.0
                if snr_db >= 6.0:
                    y_cls[f0s:f1s] = 1  # Speech dominates exclusive softmax
                    w_cls[f0s:f1s] = 2.0
                else:
                    y_cls[f0s:f1s] = -100  # Loud music+speech overlap: rely on multi-label speech_present!

        if self.training:
            rir = self.pool.sample_rir(rng)
            if rir is not None and rng.random() < 0.60:
                wav = _apply_rir(wav, rir, rng)
            if rng.random() < 0.38:
                wav = _apply_tilt_eq(wav, rng)
            if rng.random() < 0.25:
                wav = _apply_bandlimit(wav, rng)
            wav = wav * (10.0 ** (rng.uniform(-16.0, 4.0) / 20.0))

        return self._pack_stream_dict(wav, y_cls, w_cls, y_frame, w_frame, y_aux, w_aux, y_env)

    def _make_spliced_stream(self, rng: random.Random, hard_negative: bool) -> dict[str, torch.Tensor]:
        pause_spliced = (not hard_negative) and bool(self.pool.speech_pool) and (rng.random() < 0.55)
        if hard_negative:
            mode = rng.choices(["speech", "speech_music", "env"], weights=[0.62, 0.20, 0.18])[0]
        else:
            mode = "quiet" if pause_spliced else rng.choices(["speech", "speech_music", "quiet", "env"], weights=[0.50, 0.18, 0.22, 0.10])[0]
        wav, speech_active, music_active = self._build_carrier(rng, mode)

        # 12-way frame labels: 0 = bg_noise, 1 = speech, 2..11 = CLASSES[0..9], -100 = ignore
        y_cls = np.where(speech_active > 0.5, 1, 0).astype(np.int64)
        w_cls = np.full(self.n_frames, 1.55 if hard_negative else 1.0, dtype=np.float32)
        w_cls += speech_active * 0.55
        y_frame = np.zeros((self.n_frames, N_CLASSES), dtype=np.float32)
        y_aux = np.zeros((self.n_frames, N_AUX), dtype=np.float32)
        w_frame = np.full((self.n_frames, N_CLASSES), 1.50 if hard_negative else 1.0, dtype=np.float32)
        w_aux = np.full((self.n_frames, N_AUX), 0.5, dtype=np.float32)
        y_aux[:, 1] = speech_active
        w_aux[:, 1] = np.where(speech_active > 0.5, 3.4, 2.2)
        # Sharp speech-onset ramp & false-cue suppression at every speech start!
        sp_onsets = np.where((speech_active > 0.5) & (np.concatenate([[0.0], speech_active[:-1]]) < 0.5))[0]
        for fo in sp_onsets:
            fe = min(self.n_frames, int(fo) + 8)
            w_aux[int(fo) : fe, 1] = 6.5
            w_cls[int(fo) : fe] = np.maximum(w_cls[int(fo) : fe], 4.2)
            w_frame[int(fo) : fe, :] = np.maximum(w_frame[int(fo) : fe, :], 3.8)

        # Exclude music_singing (7) from short vocal-pause splicer (handled by _make_overlap_stream + raw clips)
        vocal_and_alert_classes = [c for c in self.pool.active_classes if c != 7] or self.pool.active_classes
        cls_w_map = {0: 1.0, 1: 1.20, 2: 1.15, 3: 1.15, 4: 1.40, 5: 1.0, 6: 1.0, 8: 0.35, 9: 1.0}
        vocal_and_alert_weights = [cls_w_map.get(c, 1.0) for c in vocal_and_alert_classes]

        def _mark_cue_span(f0: int, f1: int, cls_idx: int, rec: dict) -> None:
            if f1 <= f0:
                return
            y_cls[f0:f1] = cls_idx + 2
            w_cls[f0:f1] = 2.8
            w_cls[f0 : min(f1, f0 + 6)] = 6.0 if cls_idx in (1, 2, 3, 4, 8) else 5.0
            if f1 + 2 <= self.n_frames:
                y_cls[f1 : f1 + 2] = np.where(y_cls[f1 : f1 + 2] <= 1, -100, y_cls[f1 : f1 + 2])
            po0, po1 = min(self.n_frames, f1 + 2), min(self.n_frames, f1 + 12)
            if po1 > po0:
                w_cls[po0:po1] = np.where(y_cls[po0:po1] <= 1, np.maximum(w_cls[po0:po1], 2.5), w_cls[po0:po1])
            y_frame[f0:f1, cls_idx] = 1.0
            w_frame[f0:f1, cls_idx] = 3.5
            if speech_active[f0:f1].mean() < 0.25:
                y_aux[f0:f1, 1] = 0.0
                w_aux[f0:f1, 1] = 4.2 if cls_idx in (4, 8) else 3.4
            for ac in rec.get("aux_classes", []):
                if ac == 0:  # gasp
                    y_aux[f0:f1, 0] = 1.0
                    w_aux[f0:f1, 0] = 5.0

        if not hard_negative and vocal_and_alert_classes:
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
                            if self.training and rng.random() < 0.30:
                                sp_seg = _apply_bandlimit(sp_seg, rng, force_dark=True)
                            sp_seg = sp_seg * ((10.0 ** (rng.uniform(-26.0, -14.0) / 20.0)) / max(_rms(sp_seg), 1e-6))
                            wav[cursor : cursor + sp_seg.size] += sp_seg
                            f0s, f1s = cursor // 320, min(self.n_frames, (cursor + sp_seg.size + 319) // 320)
                            y_cls[f0s:f1s] = 1
                            speech_active[f0s:f1s] = 1.0
                            y_aux[f0s:f1s, 1] = 1.0
                            w_aux[f0s:f1s, 1] = 3.4
                            w_aux[f0s : min(f1s, f0s + 8), 1] = 6.5
                            w_cls[f0s:f1s] = np.maximum(w_cls[f0s:f1s], 1.85)
                            w_cls[f0s : min(f1s, f0s + 8)] = np.maximum(w_cls[f0s : min(f1s, f0s + 8)], 4.2)
                            w_frame[f0s : min(f1s, f0s + 8), :] = np.maximum(w_frame[f0s : min(f1s, f0s + 8), :], 3.8)
                            cursor += sp_seg.size + int(rng.uniform(0.15, 0.40) * SR)
                    if k < n_events and cursor < self.n_audio - int(0.45 * SR):
                        cls_idx = rng.choices(vocal_and_alert_classes, weights=vocal_and_alert_weights, k=1)[0]
                        rec = self.pool.sample_pos_for_class(cls_idx, rng)
                        max_d = min(2.0, (self.n_audio - cursor - int(0.20 * SR)) / float(SR))
                        if max_d < 0.25:
                            break
                        seg = _extract_active_segment(rec, rng, max_dur_s=max_d)
                        if self.training and (cls_idx == 8 or rng.random() < 0.35):
                            sp_f = rng.uniform(0.80, 1.22) if cls_idx == 8 else rng.uniform(0.92, 1.08)
                            seg = _apply_speed_perturb(seg, sp_f)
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
                    cls_idx = rng.choices(vocal_and_alert_classes, weights=vocal_and_alert_weights, k=1)[0]
                    rec = self.pool.sample_pos_for_class(cls_idx, rng)
                    seg = _extract_active_segment(rec, rng, max_dur_s=min(2.2, slot_len / float(SR) - 0.25))
                    if self.training and (cls_idx == 8 or rng.random() < 0.35):
                        sp_f = rng.uniform(0.80, 1.22) if cls_idx == 8 else rng.uniform(0.92, 1.08)
                        seg = _apply_speed_perturb(seg, sp_f)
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
            # Heavy OpenRIR-CCBY reverb (65%!) on speech streams to eradicate unseen-room false cue drops!
            rir_p = 0.68 if hard_negative else 0.55
            if rir is not None and rng.random() < rir_p:
                wav = _apply_rir(wav, rir, rng)
            if rng.random() < 0.42:
                wav = _apply_tilt_eq(wav, rng)
            if rng.random() < (0.35 if hard_negative else 0.28):
                wav = _apply_bandlimit(wav, rng, force_dark=(hard_negative and rng.random() < 0.6))
            wav = wav * (10.0 ** (rng.uniform(-18.0, 5.0) / 20.0))

        y_env = np.zeros((self.n_frames, 3), dtype=np.float32)
        y_env[:, 0] = speech_active
        y_env[:, 2] = music_active
        return self._pack_stream_dict(wav, y_cls, w_cls, y_frame, w_frame, y_aux, w_aux, y_env)

    def _load_raw_clip_item(self, rng: random.Random) -> dict:
        roll = rng.random()
        if self.pool.vs_clips and roll < 0.26:
            rec = rng.choice(self.pool.vs_clips)
        elif self.pool.fsd_pos and roll < 0.40:
            if self.pool.fsd_crying and rng.random() < 0.08:
                rec = rng.choice(self.pool.fsd_crying)
            else:
                rec = rng.choice(self.pool.fsd_pos)
        elif (self.pool.music_all_pool) and roll < 0.56:
            rec = self.pool.sample_music_clip(rng) or rng.choice(self.pool.all_raw_clips)
        elif self.pool.fsd_alert and roll < 0.63:
            rec = self.pool.sample_alert_clip(rng) or rng.choice(self.pool.fsd_alert)
        elif (self.pool.fsd_speech_music or self.pool.fsd_human_ambig) and roll < 0.71:
            distill_pool = self.pool.fsd_speech_music + self.pool.fsd_human_ambig
            rec = rng.choice(distill_pool)
        elif self.pool.speech_pool and roll < 0.89:
            rec = rng.choice(self.pool.speech_pool)
        else:
            neg_pool = self.pool.fsd_speech + self.pool.fsd_env
            rec = rng.choice(neg_pool) if neg_pool else rng.choice(self.pool.all_raw_clips)

        wav = load_wav_16k(rec["path"])
        raw_spans = [(float(s[0]), float(s[1])) for s in (rec.get("spans") or [])]
        src = str(rec.get("source", "fsd50k"))
        cid = str(rec.get("id", ""))
        kind = str(rec.get("kind", ""))

        is_cry = 8 in rec.get("classes", [])
        if self.training and (is_cry or rng.random() < 0.35):
            speed_f = rng.uniform(0.80, 1.22) if is_cry else rng.uniform(0.92, 1.08)
            wav = _apply_speed_perturb(wav, speed_f)
            raw_spans = [(a / speed_f, b / speed_f) for a, b in raw_spans]
        if self.training:
            rir = self.pool.sample_rir(rng)
            is_sp_src = src in ("librispeech", "ami") or kind == "speech_neg"
            if rir is not None and rng.random() < (0.65 if is_sp_src else 0.48):
                wav = _apply_rir(wav, rir, rng)
            if rng.random() < 0.42:
                wav = _apply_tilt_eq(wav, rng)
            if is_sp_src and rng.random() < 0.40:
                wav = _apply_bandlimit(wav, rng, force_dark=True)
            elif rng.random() < 0.25:
                wav = _apply_bandlimit(wav, rng)
            # Prepend 0.2-0.6 s of exact digital silence or -60 dB room tone on 38% of raw speech clips
            # so streaming onset matches both WebRTC DTX zero-silence AND live room mic noise!
            if is_sp_src and rng.random() < 0.38:
                lead_n = int(rng.uniform(0.20, 0.60) * SR)
                lead = np.zeros(lead_n, dtype=np.float32) if rng.random() < 0.50 else _pink_noise(lead_n, rng) * 1e-3
                wav = np.concatenate([lead, wav])
                raw_spans = [(a + lead_n / float(SR), b + lead_n / float(SR)) for a, b in raw_spans]

        crop_st_s = 0.0
        if wav.size > self.n_audio:
            if raw_spans and kind != "music_pos":
                c_samp = int(round(0.5 * (raw_spans[0][0] + raw_spans[0][1]) * SR))
                st = max(0, min(wav.size - self.n_audio, c_samp - self.n_audio // 2))
            elif src in ("librispeech", "ami") and rng.random() < 0.55:
                st = 0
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
            if c < N_CLASSES:
                y_clip[c] = 1.0
        for ac in rec.get("aux_classes", []):
            if ac == 0:
                y_aux[0] = 1.0

        t_clip = None
        t_embed = None
        t_wins = None
        if self.pool.teacher is not None and cid:
            t_clip, t_embed = self.pool.teacher.get_clip(cid)
            t_wins = self.pool.teacher.get_windows(cid)

        if src == "vocalsound":
            m_clip[6] = 0.0
            m_aux[1] = 1.0  # speech_present = 0
            vs_target = int(rec["classes"][0])
        elif src == "musan_music":
            m_aux[1] = 1.0  # pure music/singing -> speech_present = 0
        elif src == "fsd50k":
            if kind in ("human_ambig_distill", "speech_music_distill"):
                is_hard_label = 0 if t_clip is not None else 1
                m_clip[:] = 0.0 if is_hard_label == 0 else 1.0
                m_aux[:] = 0.0
            elif kind == "vocal_pos":
                m_clip[3] = 0.0
                m_clip[5] = 0.0
                m_aux[0] = 1.0
                if bool(rec.get("is_clean_single", False)):
                    m_aux[1] = 1.0  # clean vocal cue -> speech_present = 0
            elif kind in ("music_pos", "alert_pos"):
                m_aux[0] = 1.0
                m_aux[1] = 1.0  # Speech co-labels already excluded -> speech_present = 0
            elif kind == "speech_neg":
                y_aux[1] = 1.0
                m_aux[:] = 1.0
            else:
                m_aux[:] = 1.0
        elif src in ("librispeech", "ami"):
            y_aux[1] = 1.0
            m_aux[1] = 1.0
            if t_clip is not None and float(np.max(t_clip[:10])) >= 0.28:
                is_hard_label = 0
                m_clip[:] = 0.0
            else:
                m_aux[0] = 1.0

        return {
            "wav": wav,
            "y_clip": y_clip,
            "m_clip": m_clip,
            "y_aux": y_aux,
            "m_aux": m_aux,
            "vs_target": vs_target,
            "adj_spans": adj_spans,
            "source": src,
            "kind": kind,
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
        kind = item["kind"]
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

        is_mixup = self.training and is_hard_label == 1 and src in ("vocalsound", "fsd50k", "musan_music") and rng.random() < 0.16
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
                t_clip_arr = (1.0 - (1.0 - item["t_clip"]) * (1.0 - item2["t_clip"])).astype(np.float32)
                if m_aux[1] > 0.5 and y_aux[1] < 0.5:
                    t_clip_arr[11] = 0.0
                has_t_clip = 1
        else:
            if item["t_clip"] is not None:
                t_clip_arr = item["t_clip"].copy()
                has_t_clip = 1
            if item["t_embed"] is not None:
                t_embed_arr = item["t_embed"]
                has_t_embed = 1
            if item["t_wins"] is not None:
                t_frame_arr = _interpolate_windows_to_50hz(
                    item["t_wins"], item["crop_st_s"], wav.size / float(SR), self.n_frames, valid_frames
                )
                has_t_frame = 1

            # Eliminate CED/EAT speech_present contamination on verified pure non-speech clips
            # (VocalSound sneeze/cough/sigh, FSD50K singing/crying/alert, MUSAN music)!
            is_pure_nonspeech = (m_aux[1] > 0.5) and (y_aux[1] < 0.5)
            if is_pure_nonspeech:
                t_clip_arr[11] = 0.0
                t_frame_arr[:, 11] = 0.0

            is_pos_clip = float(np.sum(y_clip)) > 0.5 or float(y_aux[0]) > 0.5
            if is_hard_label == 1 and not is_pos_clip:
                is_sp = src in ("librispeech", "ami") or kind == "speech_neg"
                if is_sp:
                    n_f = max(1, min(valid_frames, wav.size // 320))
                    f_rms = np.sqrt(np.mean(wav[: n_f * 320].reshape(n_f, 320) ** 2, axis=1) + 1e-10)
                    pk_rms = float(np.max(f_rms)) if f_rms.size else 0.0
                    act = f_rms >= max(0.005, 0.045 * pk_rms)
                    if act.any():
                        first_a = int(np.argmax(act))
                        last_a = int(n_f - 1 - np.argmax(act[::-1]))
                    else:
                        first_a, last_a = 0, n_f - 1
                    y_cls[:valid_frames] = 0
                    w_cls[:valid_frames] = 1.4
                    y_aux_f[:valid_frames, 1] = 0.0
                    w_aux_f[:valid_frames, 1] = 2.0
                    y_cls[first_a : last_a + 1] = 1
                    w_cls[first_a : last_a + 1] = 1.85
                    y_aux_f[first_a : last_a + 1, 1] = 1.0
                    w_aux_f[first_a : last_a + 1, 1] = 3.2
                    y_env[first_a : last_a + 1, 0] = 1.0
                    # Sharp speech-onset ramp + zero false cue blips on first 8 active frames (160 ms)!
                    on_e = min(last_a + 1, first_a + 8)
                    w_cls[first_a:on_e] = 4.5
                    w_aux_f[first_a:on_e, 1] = 6.5
                    w_frame[:valid_frames, :] = 1.40 * m_clip[None, :]
                    w_frame[first_a:on_e, :] = 4.0 * m_clip[None, :]
                else:
                    y_cls[:valid_frames] = 0
                    w_cls[:valid_frames] = 1.40
                    y_aux_f[:valid_frames, 1] = 0.0
                    w_aux_f[:valid_frames, 1] = 2.4
                    w_frame[:valid_frames, :] = 1.40 * m_clip[None, :]
                w_aux_f[:valid_frames, 0] = 0.5 * m_aux[0]
                has_span_frames = 1
            elif is_hard_label == 1 and item["clean_single"] and item["adj_spans"]:
                y_cls[:valid_frames] = 0
                w_cls[:valid_frames] = 1.0
                pos_c = int(np.where(y_clip > 0.5)[0][0])
                for a_s, b_s in item["adj_spans"]:
                    f0 = max(0, int(round(a_s * 50.0)))
                    f1 = min(valid_frames, max(f0 + 2, int(round(b_s * 50.0))))
                    y_cls[f0:f1] = pos_c + 2
                    w_cls[f0:f1] = 2.8
                    w_cls[f0 : min(f1, f0 + 6)] = 6.0 if pos_c in (1, 2, 3, 4, 7, 8) else 5.0
                    if f1 + 2 <= valid_frames:
                        y_cls[f1 : f1 + 2] = np.where(y_cls[f1 : f1 + 2] <= 1, -100, y_cls[f1 : f1 + 2])
                    po0, po1 = min(valid_frames, f1 + 2), min(valid_frames, f1 + 12)
                    if po1 > po0:
                        w_cls[po0:po1] = np.where(y_cls[po0:po1] <= 1, np.maximum(w_cls[po0:po1], 2.5), w_cls[po0:po1])
                    y_frame[f0:f1, pos_c] = 1.0
                    w_frame[f0:f1, pos_c] = 3.5
                if m_aux[1] > 0.5:
                    y_aux_f[:valid_frames, 1] = 0.0
                    w_aux_f[:valid_frames, 1] = 3.6 if pos_c in (4, 7, 8) else 2.8
                has_span_frames = 1
            elif is_hard_label == 1 and is_pure_nonspeech:
                # Even without explicit spans (e.g. MUSAN / FSD50K continuous singing), enforce frame speech_present=0!
                y_aux_f[:valid_frames, 1] = 0.0
                w_aux_f[:valid_frames, 1] = 3.6
                has_span_frames = 1

        if wav.size < self.n_audio:
            pad_n = self.n_audio - wav.size
            if self.training and rng.random() < 0.30:
                pad = np.zeros(pad_n, dtype=np.float32)
            else:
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
        if roll < 0.32:
            return self._make_spliced_stream(rng, hard_negative=False)
        if roll < 0.50:
            return self._make_overlap_stream(rng)
        if roll < 0.64:
            return self._make_spliced_stream(rng, hard_negative=True)
        return self._make_raw_clip(rng)
