#!/usr/bin/env python3
"""Prepare license-audited, zero-leakage v0.2.0 training & eval data locally (reusing local HF caches).

Sources (100% commercial-safe: CC0-1.0 / CC-BY-3.0 / CC-BY-4.0 / CC-BY-SA-4.0; ZERO NC, ZERO Sampling+):
  1. VocalSound (CC-BY-SA-4.0): official speaker-disjoint tr / val / te splits.
  2. FSD50K (CC0-1.0 + CC-BY-3.0/4.0 ONLY): official uploader-disjoint dev(train/val) + held-out eval (8,403 clips),
     upgraded with clean 10-class labeling (music_singing, crying_sobbing, non_speech_alert) and Speech-co-label hygiene.
  3. LiveKit MUSAN Music (CC-BY-4.0 / PD): strictly split so the exact 50 vocal + 50 instrumental tracks evaluated
     in Gate-0 are held out in test, next 20+30 in val, remaining 68+203 sliced into 6 s training segments.
  4. LibriSpeech (CC-BY-4.0): train_clean_100 (excluding Gate-0 bench speakers) / dev_clean / test_clean.
  5. AMI Meeting Corpus (CC-BY-4.0): ihm train (excluding ami-eval-v1 meetings) / val / test.
  6. OpenRIR-CCBY (CC-BY-4.0): strictly room-disjoint train (66 rooms / 1,052 RIRs), val (15 rooms / 195 RIRs),
     and test (22 rooms / 247 RIRs).
"""

from __future__ import annotations

import argparse
import csv
import gc
import glob
import hashlib
import io
import json
import os
import random
import shutil
import subprocess
import sys
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import soundfile as sf
from scipy import signal

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python"))

from vocal_cues.slicer import segment_active_envelope
from vocal_cues.taxonomy import (
    AUX_TO_IDX,
    CLASS_TO_IDX,
    FSD50K_ALLOWED_LICENSES,
    FSD50K_TO_AUX,
    FSD50K_TO_CLASS,
    VOCALSOUND_TO_CLASS,
)

SR = 16000
SILERO_VAD_TAG = "v6.3"
SILERO_VAD_URL = f"https://github.com/snakers4/silero-vad/raw/{SILERO_VAD_TAG}/src/silero_vad/data/silero_vad.onnx"
SILERO_VAD_SHA256 = "f6f4407b41e05e277e7f5cfd9b9ae957b1dfe763c6076a934734c0b448e09b31"

FSD_SPEECH_LABELS: frozenset[str] = frozenset({
    "Speech",
    "Male_speech_and_man_speaking",
    "Female_speech_and_woman_speaking",
    "Child_speech_and_kid_speaking",
    "Conversation",
    "Chatter",
    "Speech_synthesizer",
})

FSD_HUMAN_AMBIG: frozenset[str] = frozenset({
    "Human_voice",
    "Screaming",
    "Yell",
    "Whispering",
    "Groan",
    "Grunt",
    "Yawn",
    "Snort",
    "Burping_and_eructation",
    "Hiccup",
    "Cheering",
    "Crowd",
    "Chewing_and_mastication",
})

VOCAL_CLASS_IDXS: frozenset[int] = frozenset({0, 1, 2, 3, 4, 5, 6, 8})
BG_DISTRACTOR_IDXS: frozenset[int] = frozenset({7, 9})


def run_cmd(cmd: list[str]) -> None:
    print(f"+ {' '.join(cmd)}", flush=True)
    subprocess.run(cmd, check=True)


def curl_download(url: str, dst: Path) -> Path:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists() and dst.stat().st_size > 1024:
        print(f"  [cached] {dst.name} ({dst.stat().st_size / 1e6:.1f} MB)", flush=True)
        return dst
    tmp = dst.with_suffix(dst.suffix + ".part")
    run_cmd(["curl", "-fSL", "--retry", "4", "--retry-delay", "3", "-o", str(tmp), url])
    tmp.replace(dst)
    print(f"  [downloaded] {dst.name} ({dst.stat().st_size / 1e6:.1f} MB)", flush=True)
    return dst


def resample_to_16k(wav: np.ndarray, sr: int) -> np.ndarray:
    x = np.asarray(wav, dtype=np.float32)
    if x.ndim > 1:
        x = np.mean(x, axis=-1)
    if sr != SR:
        g = int(np.gcd(sr, SR))
        x = signal.resample_poly(x, SR // g, sr // g).astype(np.float32)
    return np.clip(np.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0), -1.0, 1.0)


def _convert_and_slice_worker(task: tuple[str, str, bool]) -> dict | None:
    src_path, dst_path, do_slice = task
    try:
        dst = Path(dst_path)
        if dst.exists() and dst.stat().st_size > 44:
            wav, sr = sf.read(str(dst), dtype="float32", always_2d=False)
            if sr != SR:
                wav = resample_to_16k(wav, sr)
        else:
            wav, sr = sf.read(src_path, dtype="float32", always_2d=False)
            wav = resample_to_16k(wav, sr)
            dst.parent.mkdir(parents=True, exist_ok=True)
            sf.write(str(dst), wav, SR, subtype="PCM_16")
        dur_s = round(wav.size / float(SR), 4)
        spans = []
        if do_slice and wav.size >= int(0.08 * SR):
            for sp in segment_active_envelope(wav, sr=SR):
                spans.append([round(sp.start_s, 4), round(sp.end_s, 4), round(sp.peak_score, 3)])
        return {"path": str(dst), "dur_s": dur_s, "spans": spans}
    except Exception:
        return None


def _decode_and_slice_bytes_worker(task: tuple[bytes, str, bool]) -> dict | None:
    raw_bytes, dst_path, do_slice = task
    try:
        dst = Path(dst_path)
        if dst.exists() and dst.stat().st_size > 44:
            wav, sr = sf.read(str(dst), dtype="float32", always_2d=False)
            if sr != SR:
                wav = resample_to_16k(wav, sr)
        else:
            try:
                wav, sr = sf.read(io.BytesIO(raw_bytes), dtype="float32", always_2d=False)
                wav = resample_to_16k(wav, sr)
            except Exception:
                proc = subprocess.run(
                    ["ffmpeg", "-v", "error", "-nostdin", "-i", "pipe:0", "-ac", "1", "-ar", str(SR), "-f", "f32le", "pipe:1"],
                    input=raw_bytes,
                    capture_output=True,
                    check=True,
                )
                wav = np.frombuffer(proc.stdout, dtype=np.float32).copy()
            dst.parent.mkdir(parents=True, exist_ok=True)
            sf.write(str(dst), wav, SR, subtype="PCM_16")
        dur_s = round(wav.size / float(SR), 4)
        spans = []
        if do_slice and wav.size >= int(0.08 * SR):
            for sp in segment_active_envelope(wav, sr=SR):
                spans.append([round(sp.start_s, 4), round(sp.end_s, 4), round(sp.peak_score, 3)])
        return {"path": str(dst), "dur_s": dur_s, "spans": spans}
    except Exception:
        return None


def prepare_baselines(data_dir: Path) -> None:
    bdir = data_dir / "baselines"
    bdir.mkdir(parents=True, exist_ok=True)
    silero_dst = bdir / "silero_vad.onnx"
    if not silero_dst.is_file():
        local_sil = Path(
            "/Users/yjeon/.gemini/antigravity-cli/brain/59af71c3-1d5e-41e7-8741-e5ae755047f0/scratch/vc_gate0_models/silero_vad_v6.3.onnx"
        )
        if local_sil.is_file():
            shutil.copy(local_sil, silero_dst)
        else:
            curl_download(SILERO_VAD_URL, silero_dst)
    got_sha = hashlib.sha256(silero_dst.read_bytes()).hexdigest()
    if got_sha != SILERO_VAD_SHA256:
        raise ValueError(f"Silero-VAD {SILERO_VAD_TAG} SHA-256 mismatch: {got_sha}")

    z_cache = Path.home() / ".cache" / "vocal-cues" / "zencastr"
    z_base = "https://huggingface.co/zencastr/laughter-detection/resolve/main"
    for rel, out_name in [
        ("eval/ami-eval-v1.clips.tsv", "ami-eval-v1.clips.tsv"),
        ("eval/public-vocalsound.clips.tsv", "public-vocalsound.clips.tsv"),
        ("eval/fsd50k-panel.clips.tsv", "fsd50k-panel.clips.tsv"),
    ]:
        dst = bdir / out_name
        if dst.is_file():
            continue
        local_z = z_cache / out_name
        if local_z.is_file():
            shutil.copy(local_z, dst)
        else:
            curl_download(f"{z_base}/{rel}", dst)


def prepare_openrir_ccby(data_dir: Path) -> dict:
    """Unpack room-disjoint OpenRIR-CCBY train (66 rooms), val (15 rooms), test (22 rooms) from local HF cache."""
    from huggingface_hub import hf_hub_download

    split_dirs = {"train": data_dir / "rirs", "val": data_dir / "rirs_val", "test": data_dir / "rirs_test"}
    if all((d / "manifest.json").is_file() for d in split_dirs.values()):
        counts = {s: len(json.loads((d / "manifest.json").read_text())) for s, d in split_dirs.items()}
        print(f"  [cached] OpenRIR-CCBY manifests ready: {counts}", flush=True)
        return counts

    hub_dir = Path.home() / ".cache/huggingface/hub/datasets--Lumonopolis--openrir-ccby"
    rooms_by_split: dict[str, set[str]] = {}
    counts: dict[str, int] = {}

    for sp, out_dir in split_dirs.items():
        out_dir.mkdir(parents=True, exist_ok=True)
        pqs = sorted(hub_dir.rglob(f"{sp}*.parquet")) if hub_dir.exists() else []
        if pqs:
            pq_path = pqs[0]
        else:
            pq_path = Path(
                hf_hub_download("Lumonopolis/openrir-ccby", filename=f"data/{sp}-00000-of-00001.parquet", repo_type="dataset")
            )
        tbl = pq.read_table(pq_path, columns=["id", "room_id", "rt60_s", "audio"])
        manifest = []
        rooms = set()
        for i in range(tbl.num_rows):
            rid = str(tbl["id"][i].as_py())
            rm = str(tbl["room_id"][i].as_py())
            rt60 = float(tbl["rt60_s"][i].as_py() or 0.0)
            aud = tbl["audio"][i].as_py()
            raw_b = aud.get("bytes") if isinstance(aud, dict) else aud
            w, sr = sf.read(io.BytesIO(raw_b), dtype="float32", always_2d=False)
            w = resample_to_16k(w, sr)
            if w.size < 64 or not np.all(np.isfinite(w)):
                continue
            pk = int(np.argmax(np.abs(w)))
            w = w[max(0, pk - 16) : max(0, pk - 16) + int(1.5 * SR)]
            nrm = float(np.sqrt(np.sum(w * w)))
            if nrm < 1e-8:
                continue
            rel = f"{i:04d}_{rid}.wav".replace("/", "_")
            dst = out_dir / rel
            sf.write(str(dst), (w / nrm).astype(np.float32), SR, subtype="FLOAT")
            rooms.add(rm)
            manifest.append({"id": rid, "room_id": rm, "rt60_s": round(rt60, 4), "rel_path": rel, "path": str(dst)})
        (out_dir / "manifest.json").write_text(json.dumps(manifest))
        rooms_by_split[sp] = rooms
        counts[sp] = len(manifest)
        print(f"  OpenRIR-CCBY {sp}: {len(manifest)} RIRs across {len(rooms)} rooms", flush=True)

    assert not (rooms_by_split["train"] & rooms_by_split["val"]), "OpenRIR room leakage train/val!"
    assert not (rooms_by_split["train"] & rooms_by_split["test"]), "OpenRIR room leakage train/test!"
    assert not (rooms_by_split["val"] & rooms_by_split["test"]), "OpenRIR room leakage val/test!"
    return counts


def prepare_musan_music(data_dir: Path) -> dict:
    """Split cached livekit/musan-music with exact Gate-0 test holdout (first 50 vocal + 50 instr -> test)."""
    mdir = data_dir / "musan_music"
    if all((mdir / f"manifest_{s}.json").is_file() for s in ("train", "val", "test")):
        counts = {s: len(json.loads((mdir / f"manifest_{s}.json").read_text())) for s in ("train", "val", "test")}
        print(f"  [cached] MUSAN music manifests ready: {counts}", flush=True)
        return counts

    wav_dir = mdir / "wav16k"
    wav_dir.mkdir(parents=True, exist_ok=True)
    m_files = sorted(
        glob.glob(str(Path.home() / ".cache/huggingface/hub/datasets--livekit--musan-music/snapshots/*/*/*.parquet"))
    ) + sorted(
        glob.glob(str(Path.home() / ".cache/huggingface/hub/datasets--livekit--musan-music/snapshots/*/*.parquet"))
    )
    if not m_files:
        raise FileNotFoundError("livekit/musan-music parquet cache not found")

    voc_idx = 0
    ins_idx = 0
    manifests: dict[str, list[dict]] = {"train": [], "val": [], "test": []}
    seg_n = 6 * SR

    for mf in m_files:
        tbl = pq.read_table(mf, columns=["audio", "vocals"])
        for i in range(tbl.num_rows):
            v_str = str(tbl["vocals"][i].as_py()).strip().upper()
            is_voc = v_str in ("Y", "YES", "TRUE", "1")
            if is_voc:
                rank = voc_idx
                voc_idx += 1
                sp = "test" if rank < 50 else ("val" if rank < 70 else "train")
            else:
                rank = ins_idx
                ins_idx += 1
                sp = "test" if rank < 50 else ("val" if rank < 80 else "train")

            aud = tbl["audio"][i].as_py()
            raw_b = aud.get("bytes") if isinstance(aud, dict) else aud
            try:
                w, sr = sf.read(io.BytesIO(raw_b), dtype="float32", always_2d=False)
                w = resample_to_16k(w, sr)
            except Exception:
                continue
            if w.size < int(1.5 * SR):
                continue

            sub_tag = "vocal" if is_voc else "instr"
            if sp == "test":
                seg = w[:seg_n]
                dst = wav_dir / "test" / f"musan_{sub_tag}_{rank:03d}.wav"
                dst.parent.mkdir(parents=True, exist_ok=True)
                sf.write(str(dst), seg, SR, subtype="PCM_16")
                manifests["test"].append({
                    "id": dst.stem,
                    "path": str(dst),
                    "dur_s": round(seg.size / float(SR), 4),
                    "classes": [CLASS_TO_IDX["music_singing"]],
                    "aux_classes": [],
                    "is_vocal_music": is_voc,
                    "kind": "music_pos",
                    "source": "musan_music",
                    "split": "test",
                })
            else:
                max_segs = 8 if sp == "train" else 4
                n_avail = max(1, w.size // seg_n)
                step = max(1, n_avail // max_segs)
                picked = 0
                for si in range(0, n_avail, step):
                    if picked >= max_segs:
                        break
                    s0 = si * seg_n
                    seg = w[s0 : s0 + seg_n]
                    if seg.size < int(2.0 * SR):
                        continue
                    rms = float(np.sqrt(np.mean(seg * seg) + 1e-10))
                    if rms < 0.008:
                        continue
                    dst = wav_dir / sp / f"musan_{sub_tag}_{rank:03d}_s{picked:02d}.wav"
                    dst.parent.mkdir(parents=True, exist_ok=True)
                    sf.write(str(dst), seg, SR, subtype="PCM_16")
                    manifests[sp].append({
                        "id": dst.stem,
                        "path": str(dst),
                        "dur_s": round(seg.size / float(SR), 4),
                        "classes": [CLASS_TO_IDX["music_singing"]],
                        "aux_classes": [],
                        "is_vocal_music": is_voc,
                        "kind": "music_pos",
                        "source": "musan_music",
                        "split": sp,
                        "spans": [[0.0, round(seg.size / float(SR), 4), 1.0]],
                    })
                    picked += 1

    counts = {}
    for sp, recs in manifests.items():
        (mdir / f"manifest_{sp}.json").write_text(json.dumps(recs))
        counts[sp] = len(recs)
        print(f"  MUSAN music {sp}: {len(recs)} clips", flush=True)
    return counts


def prepare_vocalsound(data_dir: Path, workers: int) -> dict:
    vs_dir = data_dir / "vocalsound"
    if all((vs_dir / f"manifest_{s}.json").is_file() for s in ("train", "val", "test")):
        counts = {s: len(json.loads((vs_dir / f"manifest_{s}.json").read_text())) for s in ("train", "val", "test")}
        print(f"  [cached] VocalSound manifests ready: {counts}", flush=True)
        return counts
    raw_dir = vs_dir / "raw"
    wav_dir = vs_dir / "wav16k"
    raw_dir.mkdir(parents=True, exist_ok=True)
    wav_dir.mkdir(parents=True, exist_ok=True)

    vs_zip = curl_download(
        "https://huggingface.co/datasets/YuxinXie/VocalSound/resolve/main/vs_release_44k.zip",
        raw_dir / "vs_release_44k.zip",
    )
    marker = raw_dir / ".extracted"
    if not marker.exists():
        run_cmd(["unzip", "-q", "-o", str(vs_zip), "-d", str(raw_dir)])
        marker.touch()

    cached_pq = Path.home() / ".cache/vocal-cues/vocalsound_eval/test.parquet"
    test_pq = cached_pq if cached_pq.is_file() else curl_download(
        "https://huggingface.co/datasets/lmms-lab-audio/vocalsound/resolve/main/data/test-00000-of-00001.parquet",
        raw_dir / "vocalsound_test.parquet",
    )
    age_by_spk: dict[str, str] = {}
    tbl = pq.read_table(test_pq, columns=["spk_id", "age_group"])
    for i in range(tbl.num_rows):
        spk = str(tbl.column("spk_id")[i].as_py()).strip()
        ag = str(tbl.column("age_group")[i].as_py()).strip()
        if spk:
            age_by_spk[spk] = ag

    all_jsons = [p for p in raw_dir.rglob("*.json") if not p.name.startswith("._") and "__MACOSX" not in p.parts]

    def _find_json(cands: list[str]) -> Path | None:
        by_n = {p.name.lower(): p for p in all_jsons}
        for c in cands:
            if c.lower() in by_n:
                return by_n[c.lower()]
        return None

    tr_json = _find_json(["tr.json", "tr_rev.json", "train.json"])
    va_json = _find_json(["val.json", "val_rev.json", "va.json"])
    te_json = _find_json(["te.json", "te_rev.json", "test.json"])

    wav_lookup: dict[str, Path] = {}
    for p in raw_dir.rglob("*.wav"):
        if p.name.startswith("._") or "__MACOSX" in p.parts:
            continue
        if p.name not in wav_lookup or "16k" in str(p):
            wav_lookup[p.name] = p

    mid_to_cls: dict[str, str] = {}
    for csv_p in raw_dir.rglob("*class_labels*.csv"):
        if csv_p.name.startswith("._") or "__MACOSX" in csv_p.parts:
            continue
        with open(csv_p, encoding="utf-8", errors="ignore") as f:
            for row in csv.DictReader(f):
                mid = (row.get("mid") or "").strip()
                dn = (row.get("display_name") or "").strip().lower()
                if mid and dn in VOCALSOUND_TO_CLASS:
                    mid_to_cls[mid] = VOCALSOUND_TO_CLASS[dn]

    def _parse_split(jpath: Path | None, split_name: str) -> list[dict]:
        if jpath is None:
            return []
        obj = json.loads(jpath.read_text())
        entries = obj["data"] if isinstance(obj, dict) and "data" in obj else obj
        recs = []
        for e in entries:
            bn = Path(str(e.get("wav") or e.get("audio") or "")).name
            src = wav_lookup.get(bn)
            if src is None:
                continue
            raw_lbl = str(e.get("labels") or e.get("label") or "").strip()
            cls_name = mid_to_cls.get(raw_lbl)
            if cls_name is None:
                stem_parts = Path(bn).stem.split("_")
                cand = "_".join(stem_parts[2:]).lower() if len(stem_parts) >= 3 else raw_lbl.lower()
                cls_name = VOCALSOUND_TO_CLASS.get(cand) or VOCALSOUND_TO_CLASS.get(raw_lbl.lower())
            if cls_name is None:
                continue
            spk = Path(bn).stem.split("_")[0]
            gender = "female" if spk.startswith("f") else ("male" if spk.startswith("m") else "unknown")
            recs.append({
                "id": Path(bn).stem,
                "src": str(src),
                "dst": str(wav_dir / split_name / bn),
                "label": cls_name,
                "class_idx": CLASS_TO_IDX[cls_name],
                "speaker": spk,
                "gender": gender,
                "age_group": age_by_spk.get(spk, "unknown"),
                "split": split_name,
            })
        return recs

    splits = {
        "train": _parse_split(tr_json, "train"),
        "val": _parse_split(va_json, "val"),
        "test": _parse_split(te_json, "test"),
    }
    spk_tr = {r["speaker"] for r in splits["train"]}
    spk_va = {r["speaker"] for r in splits["val"]}
    spk_te = {r["speaker"] for r in splits["test"]}
    assert not (spk_tr & spk_te) and not (spk_va & spk_te) and not (spk_tr & spk_va)
    print(f"VocalSound speaker-disjoint verified: tr={len(splits['train'])} val={len(splits['val'])} te={len(splits['test'])}", flush=True)

    out_manifests = {}
    for sname, recs in splits.items():
        tasks = [(r["src"], r["dst"], True) for r in recs]
        with ProcessPoolExecutor(max_workers=workers) as ex:
            results = list(ex.map(_convert_and_slice_worker, tasks, chunksize=32))
        kept = []
        for r, res in zip(recs, results):
            if res is None:
                continue
            rc = {k: v for k, v in r.items() if k not in ("src", "dst")}
            rc.update(res)
            kept.append(rc)
        out_manifests[sname] = kept
        (vs_dir / f"manifest_{sname}.json").write_text(json.dumps(kept))
        print(f"  VocalSound {sname}: {len(kept)} clips ready", flush=True)

    shutil.rmtree(raw_dir, ignore_errors=True)
    return {k: len(v) for k, v in out_manifests.items()}


def prepare_fsd50k(data_dir: Path, workers: int) -> dict:
    from huggingface_hub import snapshot_download

    fdir = data_dir / "fsd50k"
    if all((fdir / f"manifest_{s}.json").is_file() for s in ("train", "val", "eval")):
        counts = {s: len(json.loads((fdir / f"manifest_{s}.json").read_text())) for s in ("train", "val", "eval")}
        print(f"  [cached] FSD50K manifests ready: {counts}", flush=True)
        return counts

    wav_dir = fdir / "wav16k"
    wav_dir.mkdir(parents=True, exist_ok=True)
    meta_cache = Path.home() / ".cache/vocal-cues/fsd50k_meta"
    dev_meta_p = next(meta_cache.rglob("dev_clips_info_FSD50K.json"), None)
    eval_meta_p = next(meta_cache.rglob("eval_clips_info_FSD50K.json"), None)
    dev_csv_p = next(meta_cache.rglob("dev.csv"), None)
    eval_csv_p = next(meta_cache.rglob("eval.csv"), None)
    if not all([dev_meta_p, eval_meta_p, dev_csv_p, eval_csv_p]):
        raise FileNotFoundError("Expected FSD50K Zenodo metadata in ~/.cache/vocal-cues/fsd50k_meta")

    dev_meta = json.loads(dev_meta_p.read_text())
    eval_meta = json.loads(eval_meta_p.read_text())
    dev_allowed = {str(cid) for cid, info in dev_meta.items() if info.get("license", "") in FSD50K_ALLOWED_LICENSES}
    eval_allowed = {str(cid) for cid, info in eval_meta.items() if info.get("license", "") in FSD50K_ALLOWED_LICENSES}

    audit_out = {
        "kept_dev": len(dev_allowed),
        "dropped_dev": len(dev_meta) - len(dev_allowed),
        "kept_eval": len(eval_allowed),
        "dropped_eval": len(eval_meta) - len(eval_allowed),
        "allowed_whitelist": sorted(FSD50K_ALLOWED_LICENSES),
    }
    (fdir / "license_audit.json").write_text(json.dumps(audit_out, indent=2))
    print(f"FSD50K strict CC0/CC-BY filter: {audit_out}", flush=True)

    def _classify_fsd(raw_set: set[str], sp: str) -> tuple[list[int], list[int], str]:
        all_prim = sorted({CLASS_TO_IDX[FSD50K_TO_CLASS[l]] for l in raw_set if l in FSD50K_TO_CLASS})
        vocal_prim = [c for c in all_prim if c in VOCAL_CLASS_IDXS]
        bg_prim = [c for c in all_prim if c in BG_DISTRACTOR_IDXS]
        aux = sorted({AUX_TO_IDX[FSD50K_TO_AUX[l]] for l in raw_set if l in FSD50K_TO_AUX})
        has_speech = bool(raw_set & FSD_SPEECH_LABELS)

        if vocal_prim or aux:
            prim = sorted(set(vocal_prim) | (set(bg_prim) if not has_speech else set()))
            return prim, aux, "vocal_pos"
        if bg_prim and not has_speech:
            kind = "music_pos" if 7 in bg_prim else "alert_pos"
            return bg_prim, [], kind
        if bg_prim and has_speech:
            return [], [], "speech_music_distill"
        if raw_set & FSD_HUMAN_AMBIG:
            return [], [], "human_ambig_distill"
        if has_speech:
            return [], [], "speech_neg"
        return [], [], "env_neg"

    dev_by_fid: dict[str, dict] = {}
    kind_counts = {"train": Counter(), "val": Counter()}
    with open(dev_csv_p) as f:
        for row in csv.DictReader(f):
            fid = str(row["fname"]).strip()
            if fid not in dev_allowed:
                continue
            sp = row["split"].strip()
            if sp not in ("train", "val"):
                continue
            raw_set = {x.strip() for x in row["labels"].split(",") if x.strip()}
            prim, aux, kind = _classify_fsd(raw_set, sp)
            if sp == "val" and kind in ("human_ambig_distill", "speech_music_distill"):
                continue
            kind_counts[sp][kind] += 1
            dev_by_fid[fid] = {
                "id": f"fsd_{fid}",
                "fname": fid,
                "dst": str(wav_dir / f"dev_{sp}" / f"{fid}.wav"),
                "classes": prim,
                "aux_classes": aux,
                "raw_labels": sorted(raw_set),
                "license": dev_meta[fid]["license"],
                "kind": kind,
                "split": sp,
            }
    print(f"FSD50K dev/train kinds: {dict(kind_counts['train'])}", flush=True)
    print(f"FSD50K dev/val kinds:   {dict(kind_counts['val'])}", flush=True)

    eval_by_fid: dict[str, dict] = {}
    nsv_labels = {
        "Sigh", "Cough", "Sneeze", "Breathing", "Pant", "Wheeze", "Gasp",
        "Crying_and_sobbing", "Groan", "Grunt", "Screaming", "Yell", "Whispering",
        "Snort", "Yawn", "Cheering", "Applause",
    }
    with open(eval_csv_p) as f:
        for row in csv.DictReader(f):
            fid = str(row["fname"]).strip()
            if fid not in eval_allowed:
                continue
            raw_set = {x.strip() for x in row["labels"].split(",") if x.strip()}
            prim, aux, kind = _classify_fsd(raw_set, "eval")
            is_nsv = (0 not in prim) and bool(raw_set & nsv_labels)
            eval_by_fid[fid] = {
                "id": f"fsd_{fid}",
                "fname": fid,
                "dst": str(wav_dir / "eval" / f"{fid}.wav"),
                "classes": prim,
                "aux_classes": aux,
                "raw_labels": sorted(raw_set),
                "is_nsv": is_nsv,
                "is_music": (7 in prim) and not (raw_set & FSD_SPEECH_LABELS),
                "is_speech_only": ("Speech" in raw_set) and (not prim) and (not aux) and (not is_nsv),
                "license": eval_meta[fid]["license"],
                "kind": kind,
                "split": "eval",
            }
    print(f"FSD50K eval commercial-safe target: {len(eval_by_fid)}", flush=True)

    # Pull full philgzl/fsd50k into HF cache (reuses already-cached 12 eval shards!)
    hf_dir = Path(snapshot_download("philgzl/fsd50k", repo_type="dataset", max_workers=8))
    out_lists: dict[str, list[dict]] = {"train": [], "val": [], "eval": []}
    for split_prefix, lookup in [("dev-", dev_by_fid), ("eval-", eval_by_fid)]:
        shards = sorted((hf_dir / "data").glob(f"{split_prefix}*.parquet"))
        print(f"Decoding FSD50K {split_prefix}* across {len(shards)} parquet shards...", flush=True)
        for sh in shards:
            tbl = pq.read_table(sh, columns=["name", "audio"])
            tasks = []
            matched_recs = []
            for idx in range(tbl.num_rows):
                nm = str(tbl.column("name")[idx].as_py())
                fid = Path(nm).stem.split("_")[0]
                rec = lookup.get(fid)
                if rec is None:
                    continue
                ac = tbl.column("audio")[idx].as_py()
                raw_b = ac.get("bytes") if isinstance(ac, dict) else ac
                if not raw_b:
                    continue
                do_slice = rec["kind"] in ("vocal_pos", "alert_pos", "music_pos")
                tasks.append((raw_b, rec["dst"], do_slice))
                matched_recs.append(rec)
            if not tasks:
                continue
            with ProcessPoolExecutor(max_workers=workers) as ex:
                results = list(ex.map(_decode_and_slice_bytes_worker, tasks, chunksize=24))
            for rec, res in zip(matched_recs, results):
                if res is None:
                    continue
                rc = {k: v for k, v in rec.items() if k != "dst"}
                rc.update(res)
                out_lists[rec["split"]].append(rc)
            del tbl, tasks, matched_recs, results
            gc.collect()

    out_counts = {}
    for sp_name in ("train", "val", "eval"):
        (fdir / f"manifest_{sp_name}.json").write_text(json.dumps(out_lists[sp_name]))
        out_counts[sp_name] = len(out_lists[sp_name])
        print(f"  FSD50K {sp_name}: {len(out_lists[sp_name])} 16kHz commercial-safe clips ready", flush=True)
    return out_counts


def prepare_librispeech(data_dir: Path) -> dict:
    from huggingface_hub import HfApi, hf_hub_download

    ldir = data_dir / "librispeech"
    if all((ldir / f"manifest_{s}.json").is_file() for s in ("train_clean_100", "dev_clean", "test_clean")):
        counts = {s: len(json.loads((ldir / f"manifest_{s}.json").read_text())) for s in ("train_clean_100", "dev_clean", "test_clean")}
        print(f"  [cached] LibriSpeech manifests ready: {counts}", flush=True)
        return counts

    # Exclude the 80 speakers used by bench_gate0_rivals.py from train_clean_100 for 100% speaker disjointness!
    excl_spks: set[str] = set()
    edge_idx = Path.home() / ".cache/edge-diar-stage1/librispeech_speakers_index.json"
    if edge_idx.is_file():
        d = json.loads(edge_idx.read_text())
        excl_spks = set(sorted(d.keys())[-80:])
        print(f"LibriSpeech Gate-0 speaker exclusion guard: {len(excl_spks)} speakers excluded from train", flush=True)

    wav_dir = ldir / "flac16k"
    wav_dir.mkdir(parents=True, exist_ok=True)
    api = HfApi()
    repo_files = api.list_repo_files("openslr/librispeech_asr", repo_type="dataset")
    split_specs = [
        ("dev_clean", "all/validation.clean/", 2, 1600),
        ("test_clean", "all/test.clean/", 2, 1600),
        ("train_clean_100", "all/train.clean.100/", 6, 7500),
    ]
    counts = {}
    for split_name, prefix, max_shards, cap in split_specs:
        shards = sorted([f for f in repo_files if f.startswith(prefix) and f.endswith(".parquet")])[:max_shards]
        recs = []
        for sh in shards:
            if len(recs) >= cap:
                break
            lpq = hf_hub_download("openslr/librispeech_asr", filename=sh, repo_type="dataset")
            tbl = pq.read_table(lpq)
            cols = set(tbl.column_names)
            for idx in range(tbl.num_rows):
                if len(recs) >= cap:
                    break
                uid = str(tbl.column("id")[idx].as_py()) if "id" in cols else f"ls_{split_name}_{len(recs):05d}"
                spk = str(tbl.column("speaker_id")[idx].as_py()) if "speaker_id" in cols else uid.split("-")[0]
                if split_name == "train_clean_100" and spk in excl_spks:
                    continue
                ac = tbl.column("audio")[idx].as_py()
                raw_b = ac.get("bytes") if isinstance(ac, dict) else ac
                if not raw_b:
                    continue
                out_p = wav_dir / split_name / f"{uid}.flac"
                out_p.parent.mkdir(parents=True, exist_ok=True)
                out_p.write_bytes(raw_b)
                try:
                    info = sf.info(str(out_p))
                    if info.samplerate != SR or info.duration < 1.2:
                        out_p.unlink(missing_ok=True)
                        continue
                    recs.append({
                        "id": uid,
                        "path": str(out_p),
                        "dur_s": round(float(info.duration), 4),
                        "speaker": spk,
                        "split": split_name,
                    })
                except Exception:
                    out_p.unlink(missing_ok=True)
        (ldir / f"manifest_{split_name}.json").write_text(json.dumps(recs))
        counts[split_name] = len(recs)
        print(f"  LibriSpeech {split_name}: {len(recs)} clips", flush=True)
    return counts


def prepare_ami(data_dir: Path) -> dict:
    from huggingface_hub import HfApi, hf_hub_download

    adir = data_dir / "ami"
    if all((adir / f"manifest_{s}.json").is_file() for s in ("train", "val", "test")):
        counts = {s: len(json.loads((adir / f"manifest_{s}.json").read_text())) for s in ("train", "val", "test")}
        print(f"  [cached] AMI manifests ready: {counts}", flush=True)
        return counts

    wav_dir = adir / "wav16k"
    wav_dir.mkdir(parents=True, exist_ok=True)
    eval_meetings: set[str] = set()
    ami_tsv = data_dir / "baselines" / "ami-eval-v1.clips.tsv"
    if ami_tsv.exists():
        with open(ami_tsv) as f:
            for row in csv.DictReader(f, delimiter="\t"):
                rec = (row.get("rec") or "").strip()
                if rec:
                    eval_meetings.add(rec)

    api = HfApi()
    repo_files = api.list_repo_files("edinburghcstr/ami", repo_type="dataset")
    ihm_parquets = [f for f in repo_files if f.startswith("ihm/") and f.endswith(".parquet")]
    by_split = defaultdict(list)
    for f in sorted(ihm_parquets):
        name = Path(f).name
        if name.startswith("train"):
            by_split["train"].append(f)
        elif name.startswith("validation"):
            by_split["val"].append(f)
        elif name.startswith("test"):
            by_split["test"].append(f)

    shard_caps = {"train": (4, 4500), "val": (1, 1000), "test": (2, 1500)}
    counts = {}
    for sp, (max_shards, max_clips) in shard_caps.items():
        recs = []
        for pq_rel in by_split[sp][:max_shards]:
            if len(recs) >= max_clips:
                break
            local_pq = hf_hub_download("edinburghcstr/ami", filename=pq_rel, repo_type="dataset")
            tbl = pq.read_table(local_pq)
            cols = set(tbl.column_names)
            for idx in range(tbl.num_rows):
                if len(recs) >= max_clips:
                    break
                mid = str(tbl.column("meeting_id")[idx].as_py()) if "meeting_id" in cols else ""
                if sp == "train" and mid in eval_meetings:
                    continue
                txt = str(tbl.column("text")[idx].as_py()).lower() if "text" in cols else ""
                if len(txt.split()) < 4 or "laugh" in txt or "cough" in txt or "sigh" in txt:
                    continue
                ac = tbl.column("audio")[idx].as_py()
                try:
                    raw_b = ac.get("bytes") if isinstance(ac, dict) else ac
                    wav, sr = sf.read(io.BytesIO(raw_b), dtype="float32", always_2d=False)
                    wav = resample_to_16k(wav, sr)
                    dur = wav.size / float(SR)
                    if dur < 1.5 or dur > 15.0:
                        continue
                    out_p = wav_dir / sp / f"ami_{sp}_{len(recs):05d}.wav"
                    out_p.parent.mkdir(parents=True, exist_ok=True)
                    sf.write(str(out_p), wav, SR, subtype="PCM_16")
                    recs.append({
                        "id": out_p.stem,
                        "path": str(out_p),
                        "dur_s": round(dur, 4),
                        "meeting_id": mid,
                        "split": sp,
                    })
                except Exception:
                    continue
        (adir / f"manifest_{sp}.json").write_text(json.dumps(recs))
        counts[sp] = len(recs)
        print(f"  AMI ihm {sp}: {len(recs)} clips", flush=True)
    return counts


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", type=Path, default=Path.home() / ".cache/vocal-cues-v02-data")
    ap.add_argument("--workers", type=int, default=min(8, os.cpu_count() or 4))
    args = ap.parse_args()

    args.data_dir.mkdir(parents=True, exist_ok=True)
    prepare_baselines(args.data_dir)
    summary = {
        "openrir_ccby": prepare_openrir_ccby(args.data_dir),
        "musan_music": prepare_musan_music(args.data_dir),
        "librispeech": prepare_librispeech(args.data_dir),
        "ami": prepare_ami(args.data_dir),
        "vocalsound": prepare_vocalsound(args.data_dir, args.workers),
        "fsd50k": prepare_fsd50k(args.data_dir, args.workers),
    }
    (args.data_dir / "prep_summary.json").write_text(json.dumps(summary, indent=2))
    print("\n=== v0.2 DATA PREP COMPLETE ===", flush=True)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
