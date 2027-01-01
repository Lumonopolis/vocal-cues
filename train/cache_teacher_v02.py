#!/usr/bin/env python3
"""Offline 13-channel AudioSet-527 super-teacher cache for vocal-cues v0.2.0 (TRAIN SPLITS ONLY).

Zero val/test leakage. Commercial-safe permissive open-weight teachers:
  1. mispeech/ced-base (Apache-2.0, 86M, 0.500 mAP): all train clips + 768-dim embeds + 2.0s/0.5s sliding windows.
  2. Scicom-intl/Melati-AudioSet-EAT-Large (MIT, 309M, 0.5152 mAP): 50/50 ensemble blend on FSD50K + AMI train.

13-channel teacher target vector (exact AudioSet-527 ontology indices verified from ced-base id2label):
  0: laughter          = max(16, 17, 18, 19, 20, 21)
  1: sigh              = 26
  2: cough             = 47
  3: throat_clearing   = 48
  4: sneeze            = 49
  5: sniff             = max(50, 46)
  6: breathing         = max(41, 42, 45)
  7: music_singing     = max(137, 138, 27, 28, 32, 33, 34, 35, 140, 141, 142, 143, 152, 153, 154, 216, 217, 219, 254)
  8: crying_sobbing    = max(22, 23, 24)
  9: non_speech_alert  = max(74, 75, 76, 77, 78, 79, 80, 310, 323, 324, 388, 390, 391, 395, 396, 397, 398, 399, 400)
 10: gasp (aux 0)      = 44
 11: speech_present    = max(0, 1, 2, 3)  (aux 1!)
 12: whispering (env)  = 15
"""

from __future__ import annotations

import argparse
from contextlib import nullcontext
import gc
import json
import sys
import time
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
import torch.nn.functional as F
from scipy import signal

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python"))

SR = 16000
N_TEACHER_CH = 13
CED_MODEL_ID = "mispeech/ced-base"
MELATI_MODEL_ID = "Scicom-intl/Melati-AudioSet-EAT-Large"

AUDIOSET_GROUPS_V02: tuple[tuple[int, ...], ...] = (
    (16, 17, 18, 19, 20, 21),
    (26,),
    (47,),
    (48,),
    (49,),
    (50, 46),
    (41, 42, 45),
    (137, 138, 27, 28, 32, 33, 34, 35, 140, 141, 142, 143, 152, 153, 154, 216, 217, 219, 254),
    (22, 23, 24),
    (74, 75, 76, 77, 78, 79, 80, 310, 323, 324, 388, 390, 391, 395, 396, 397, 398, 399, 400),
    (44,),
    (0, 1, 2, 3),
    (15,),
)


def map_audioset527_to_13ch(probs_527: np.ndarray) -> np.ndarray:
    p = np.asarray(probs_527, dtype=np.float32)
    out = np.zeros((p.shape[0], N_TEACHER_CH), dtype=np.float32)
    for ch, idxs in enumerate(AUDIOSET_GROUPS_V02):
        out[:, ch] = np.max(p[:, list(idxs)], axis=1)
    return np.clip(out, 0.0, 1.0)


def _load_wav_16k(path: str | Path, max_sec: float = 12.0) -> np.ndarray:
    w, sr = sf.read(str(path), dtype="float32", always_2d=False)
    if w.ndim > 1:
        w = w.mean(axis=-1)
    if sr != SR:
        g = int(np.gcd(sr, SR))
        w = signal.resample_poly(w, SR // g, sr // g).astype(np.float32)
    w = np.nan_to_num(w, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
    max_n = int(round(max_sec * SR))
    if w.size > max_n:
        w = w[:max_n]
    if w.size < int(0.32 * SR):
        w = np.pad(w, (0, int(0.32 * SR) - w.size))
    return w


def _ced_probs_from_logits(raw_out: torch.Tensor, pooling_mode: str) -> torch.Tensor:
    if pooling_mode in ("mean", "token", "dm"):
        return raw_out.clamp(0.0, 1.0)
    return torch.sigmoid(raw_out)


def resolve_device(device_str: str = "auto") -> torch.device:
    if device_str == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    return torch.device(device_str)


def clear_device_cache(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.empty_cache()
    elif device.type == "mps" and hasattr(torch, "mps") and hasattr(torch.mps, "empty_cache"):
        torch.mps.empty_cache()


def inference_autocast(device: torch.device, amp_mode: str = "auto"):
    if amp_mode == "off" or device.type not in ("cuda", "mps"):
        return nullcontext()
    if amp_mode == "bf16":
        return torch.amp.autocast(device.type, dtype=torch.bfloat16)
    return torch.amp.autocast(device.type, dtype=torch.float16)


@torch.no_grad()
def score_with_ced_base(
    clips: list[dict],
    device: torch.device,
    batch_size: int = 64,
    extract_windows: bool = True,
    amp_mode: str = "auto",
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray], dict[str, np.ndarray]]:
    from transformers import AutoFeatureExtractor, AutoModelForAudioClassification

    t0 = time.perf_counter()
    print(f"[Teacher 1] Loading {CED_MODEL_ID} (Apache-2.0) on {device}...", flush=True)
    fe = AutoFeatureExtractor.from_pretrained(CED_MODEL_ID, trust_remote_code=True)
    model = AutoModelForAudioClassification.from_pretrained(
        CED_MODEL_ID, trust_remote_code=True, low_cpu_mem_usage=True
    ).to(device).eval()
    pooling_mode = str(getattr(model.config, "pooling", "mean"))
    print(f"  CED pooling={pooling_mode!r}, scoring {len(clips)} training clips...", flush=True)

    order = sorted(range(len(clips)), key=lambda i: float(clips[i].get("dur_s", 4.0)))
    clip_probs: dict[str, np.ndarray] = {}
    clip_embeds: dict[str, np.ndarray] = {}
    window_candidates: list[dict] = []

    non_blocking = device.type == "cuda"
    for b0 in range(0, len(order), batch_size):
        idxs = order[b0 : b0 + batch_size]
        wavs = [_load_wav_16k(clips[i]["path"], max_sec=10.0) for i in idxs]
        inp = fe(wavs, sampling_rate=SR, return_tensors="pt")
        iv = inp["input_values"].to(device, non_blocking=non_blocking)
        with inference_autocast(device, amp_mode):
            out = model(iv)
            probs_527 = _ced_probs_from_logits(out.logits.float(), pooling_mode)
            hs = out.hidden_states.float()
            emb = F.normalize(hs.mean(dim=1), dim=-1)
        p13 = map_audioset527_to_13ch(probs_527.cpu().numpy())
        emb_np = emb.cpu().numpy().astype(np.float16)
        for k, i in enumerate(idxs):
            rec = clips[i]
            cid = str(rec["id"])
            clip_probs[cid] = p13[k].astype(np.float16)
            clip_embeds[cid] = emb_np[k]
            if extract_windows:
                dur = float(rec.get("dur_s", 0.0))
                src = rec.get("_src", "")
                kind = rec.get("kind", "")
                if (src == "ami" and dur >= 1.5) or (
                    src == "fsd50k"
                    and dur >= 2.2
                    and (
                        kind in ("vocal_pos", "alert_pos", "speech_music_distill", "human_ambig_distill")
                        or float(p13[k, :10].max()) >= 0.15
                    )
                ):
                    window_candidates.append(rec)
        if (b0 // batch_size) % 150 == 0 and b0 > 0:
            print(f"    CED clip progress: {b0}/{len(order)} ({time.perf_counter()-t0:.1f}s)", flush=True)

    print(f"  CED clip pass done in {time.perf_counter()-t0:.1f}s; sliding-window targets={len(window_candidates)}", flush=True)

    window_probs: dict[str, np.ndarray] = {}
    if extract_windows and window_candidates:
        t1 = time.perf_counter()
        win_n = int(2.0 * SR)
        hop_n = int(0.5 * SR)
        pending_wavs: list[np.ndarray] = []
        pending_keys: list[tuple[str, int, int]] = []

        def _flush_windows() -> None:
            if not pending_wavs:
                return
            inp = fe(pending_wavs, sampling_rate=SR, return_tensors="pt")
            iv = inp["input_values"].to(device, non_blocking=non_blocking)
            with inference_autocast(device, amp_mode):
                out = model(iv)
                p527 = _ced_probs_from_logits(out.logits.float(), pooling_mode)
            p13 = map_audioset527_to_13ch(p527.cpu().numpy()).astype(np.float16)
            for k, (cid, wi, tot_w) in enumerate(pending_keys):
                if cid not in window_probs:
                    window_probs[cid] = np.zeros((tot_w, N_TEACHER_CH), dtype=np.float16)
                window_probs[cid][wi] = p13[k]
            pending_wavs.clear()
            pending_keys.clear()

        for ci_w, rec in enumerate(window_candidates):
            cid = str(rec["id"])
            w = _load_wav_16k(rec["path"], max_sec=12.0)
            n_win = max(1, 1 + max(0, (w.size - win_n) // hop_n))
            for wi in range(n_win):
                s0 = wi * hop_n
                seg = w[s0 : s0 + win_n]
                if seg.size < win_n:
                    seg = np.pad(seg, (0, win_n - seg.size))
                pending_wavs.append(seg)
                pending_keys.append((cid, wi, n_win))
                if len(pending_wavs) >= 96:
                    _flush_windows()
            if (ci_w + 1) % 3000 == 0:
                print(f"    CED window progress: {ci_w+1}/{len(window_candidates)} ({time.perf_counter()-t1:.1f}s)", flush=True)
        _flush_windows()
        print(f"  CED sliding-window pass done: {len(window_probs)} clips in {time.perf_counter()-t1:.1f}s", flush=True)

    del model, fe
    gc.collect()
    clear_device_cache(device)
    return clip_probs, clip_embeds, window_probs


@torch.no_grad()
def score_with_melati_eat_large(
    clips: list[dict],
    device: torch.device,
    batch_size: int = 16,
    amp_mode: str = "auto",
) -> dict[str, np.ndarray]:
    import torchaudio
    import transformers.modeling_utils as _tmu
    from transformers import AutoModel

    if not hasattr(_tmu.PreTrainedModel, "all_tied_weights_keys"):
        _tmu.PreTrainedModel.all_tied_weights_keys = {}

    t0 = time.perf_counter()
    print(f"[Teacher 2] Loading {MELATI_MODEL_ID} (MIT, 0.5152 mAP) on {device} for {len(clips)} clips...", flush=True)
    model = AutoModel.from_pretrained(
        MELATI_MODEL_ID, trust_remote_code=True, low_cpu_mem_usage=True
    ).to(device).eval()

    out_probs: dict[str, np.ndarray] = {}
    non_blocking = device.type == "cuda"

    for b0 in range(0, len(clips), batch_size):
        chunk = clips[b0 : b0 + batch_size]
        fbanks = []
        for rec in chunk:
            w = _load_wav_16k(rec["path"], max_sec=10.24)
            wt = torch.from_numpy(w - float(np.mean(w)))
            fb = torchaudio.compliance.kaldi.fbank(
                wt[None, :],
                htk_compat=True,
                sample_frequency=SR,
                use_energy=False,
                window_type="hanning",
                num_mel_bins=128,
                dither=0.0,
                frame_shift=10,
            )
            if fb.shape[0] < 1024:
                fb = F.pad(fb, (0, 0, 0, 1024 - fb.shape[0]))
            else:
                fb = fb[:1024]
            fb = (fb + 4.268) / (4.569 * 2.0)
            fbanks.append(fb[None, :, :])
        x = torch.stack(fbanks, dim=0).to(device, non_blocking=non_blocking)
        with inference_autocast(device, amp_mode):
            probs_527 = torch.sigmoid(model(x).float())
        p13 = map_audioset527_to_13ch(probs_527.cpu().numpy()).astype(np.float16)
        for k, rec in enumerate(chunk):
            out_probs[str(rec["id"])] = p13[k]
        if (b0 // batch_size) % 100 == 0 and b0 > 0:
            print(f"    Melati-EAT-Large progress: {b0}/{len(clips)} ({time.perf_counter()-t0:.1f}s)", flush=True)

    print(f"  Melati-EAT-Large done: {len(out_probs)} clips in {time.perf_counter()-t0:.1f}s", flush=True)
    del model
    gc.collect()
    clear_device_cache(device)
    return out_probs


def main() -> None:
    ap = argparse.ArgumentParser(description="Offline 13-ch CED-Base + Melati-EAT-Large teacher cache (TRAIN ONLY)")
    ap.add_argument("--data-dir", type=Path, default=Path.home() / ".cache/vocal-cues-v02-data")
    ap.add_argument("--skip-melati", action="store_true")
    ap.add_argument("--melati-hard-only", action="store_true", help="Score hardest FSD vocal/alert/ambig/speech-music clips with Melati")
    ap.add_argument("--batch-ced", type=int, default=64)
    ap.add_argument("--batch-melati", type=int, default=16)
    ap.add_argument("--device", type=str, default="auto")
    ap.add_argument("--amp", type=str, default="fp16", choices=("auto", "fp16", "bf16", "off"))
    args = ap.parse_args()

    cache_dir = args.data_dir / "teacher_cache_v02"
    cache_dir.mkdir(parents=True, exist_ok=True)
    sum_json = cache_dir / "teacher_cache_summary.json"
    if (cache_dir / "clip_probs.npy").is_file() and (cache_dir / "clip_embeds.npy").is_file() and sum_json.is_file():
        print(f"[cached] v0.2 teacher cache already ready at {cache_dir}", flush=True)
        return

    fsd_tr = json.loads((args.data_dir / "fsd50k" / "manifest_train.json").read_text())
    vs_tr = json.loads((args.data_dir / "vocalsound" / "manifest_train.json").read_text())
    ls_tr = json.loads((args.data_dir / "librispeech" / "manifest_train_clean_100.json").read_text())
    ami_tr = json.loads((args.data_dir / "ami" / "manifest_train.json").read_text())
    mus_tr = json.loads((args.data_dir / "musan_music" / "manifest_train.json").read_text())

    for r in fsd_tr:
        r["_src"] = "fsd50k"
    for r in vs_tr:
        r["_src"] = "vocalsound"
    for r in ls_tr:
        r["_src"] = "librispeech"
    for r in ami_tr:
        r["_src"] = "ami"
    for r in mus_tr:
        r["_src"] = "musan_music"

    all_train = fsd_tr + vs_tr + ls_tr + ami_tr + mus_tr
    print(
        f"Caching 13-ch offline teacher targets on TRAIN ONLY: FSD50K={len(fsd_tr)}, VocalSound={len(vs_tr)}, "
        f"LibriSpeech={len(ls_tr)}, AMI={len(ami_tr)}, MUSAN={len(mus_tr)} (total={len(all_train)})",
        flush=True,
    )

    device = resolve_device(args.device)
    t_start = time.perf_counter()

    ced_ckpt = cache_dir / "_ced_stage_cache.npz"
    if ced_ckpt.is_file():
        print(f"  [cached] Reusing CED-Base checkpoint {ced_ckpt}", flush=True)
        z = np.load(ced_ckpt, allow_pickle=False)
        c_ids = json.loads((cache_dir / "_ced_clip_ids.json").read_text())
        ced_probs = {cid: z["probs"][i] for i, cid in enumerate(c_ids)}
        ced_embeds = {cid: z["embeds"][i] for i, cid in enumerate(c_ids)}
        w_ids_c = json.loads((cache_dir / "_ced_win_ids.json").read_text())
        w_off = z["win_offsets"]
        w_all_c = z["win_probs"]
        win_probs = {cid: w_all_c[w_off[i] : w_off[i + 1]] for i, cid in enumerate(w_ids_c)}
        del z
    else:
        ced_probs, ced_embeds, win_probs = score_with_ced_base(
            all_train, device=device, batch_size=args.batch_ced, extract_windows=True, amp_mode=args.amp
        )
        c_ids = sorted(ced_probs.keys())
        w_ids_c = sorted(win_probs.keys())
        w_off = np.zeros(len(w_ids_c) + 1, dtype=np.int64)
        w_chunks = []
        for idx, cid in enumerate(w_ids_c):
            arr = win_probs[cid]
            w_off[idx + 1] = w_off[idx] + arr.shape[0]
            w_chunks.append(arr)
        w_cat = np.concatenate(w_chunks, axis=0) if w_chunks else np.zeros((0, N_TEACHER_CH), dtype=np.float16)
        (cache_dir / "_ced_clip_ids.json").write_text(json.dumps(c_ids))
        (cache_dir / "_ced_win_ids.json").write_text(json.dumps(w_ids_c))
        np.savez(
            ced_ckpt,
            probs=np.stack([ced_probs[c] for c in c_ids], axis=0),
            embeds=np.stack([ced_embeds[c] for c in c_ids], axis=0),
            win_offsets=w_off,
            win_probs=w_cat,
        )
        del w_chunks, w_cat
        gc.collect()

    melati_probs: dict[str, np.ndarray] = {}
    if not args.skip_melati:
        if args.melati_hard_only:
            melati_targets = [
                r for r in fsd_tr
                if r.get("kind") in ("vocal_pos", "alert_pos", "speech_music_distill", "human_ambig_distill")
                or any(lbl in ("Singing", "Female_singing", "Male_singing", "Piano", "Guitar", "Acoustic_guitar", "Electric_guitar") for lbl in r.get("raw_labels", []))
            ] + ami_tr
        else:
            melati_targets = fsd_tr + ami_tr
        melati_probs = score_with_melati_eat_large(
            melati_targets, device=device, batch_size=args.batch_melati, amp_mode=args.amp
        )

    clip_ids = sorted(ced_probs.keys())
    probs_arr = np.zeros((len(clip_ids), N_TEACHER_CH), dtype=np.float16)
    embeds_arr = np.zeros((len(clip_ids), 768), dtype=np.float16)
    n_ens = 0
    for idx, cid in enumerate(clip_ids):
        pc = ced_probs[cid].astype(np.float32)
        if cid in melati_probs:
            pm = melati_probs[cid].astype(np.float32)
            probs_arr[idx] = (0.5 * pc + 0.5 * pm).astype(np.float16)
            n_ens += 1
        else:
            probs_arr[idx] = pc.astype(np.float16)
        embeds_arr[idx] = ced_embeds[cid]

    (cache_dir / "clip_ids.json").write_text(json.dumps(clip_ids))
    np.save(cache_dir / "clip_probs.npy", probs_arr)
    np.save(cache_dir / "clip_embeds.npy", embeds_arr)
    del probs_arr, embeds_arr, ced_probs, ced_embeds, melati_probs
    gc.collect()

    w_ids = sorted(win_probs.keys())
    offsets = np.zeros(len(w_ids) + 1, dtype=np.int64)
    chunks = []
    for idx, cid in enumerate(w_ids):
        arr = win_probs[cid]
        offsets[idx + 1] = offsets[idx] + arr.shape[0]
        chunks.append(arr)
    w_all = np.concatenate(chunks, axis=0) if chunks else np.zeros((0, N_TEACHER_CH), dtype=np.float16)
    (cache_dir / "win_ids.json").write_text(json.dumps(w_ids))
    np.save(cache_dir / "win_offsets.npy", offsets)
    np.save(cache_dir / "win_probs.npy", w_all)
    n_win_total = int(w_all.shape[0])
    del w_all, chunks, win_probs
    gc.collect()

    summary = {
        "n_teacher_ch": N_TEACHER_CH,
        "teachers": [
            {"id": CED_MODEL_ID, "license": "Apache-2.0", "audioset_map": 0.500},
            {"id": MELATI_MODEL_ID, "license": "MIT", "audioset_map": 0.5152, "enabled": not args.skip_melati},
        ],
        "splits_scored": ["fsd50k/train", "vocalsound/train", "librispeech/train_clean_100", "ami/train", "musan_music/train"],
        "val_or_test_touched": False,
        "n_clip_targets": len(clip_ids),
        "n_ensembled_50_50": n_ens,
        "n_sliding_window_clips": len(w_ids),
        "n_sliding_windows_total": n_win_total,
        "elapsed_s": round(time.perf_counter() - t_start, 1),
    }
    sum_json.write_text(json.dumps(summary, indent=2) + "\n")
    print("\n=== v0.2 OFFLINE TEACHER CACHE COMPLETE ===", flush=True)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
