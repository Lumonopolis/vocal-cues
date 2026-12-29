#!/usr/bin/env python3
"""Prepare license-audited training & zero-leakage evaluation data on a Colab VM.

Data provenance (all commercial-safe / attributed, zero SEP-28k, zero FSD50K NC/Sampling+):
  1. VocalSound (CC-BY-SA-4.0) from HF mirror YuxinXie/VocalSound + lmms-lab-audio/vocalsound
     - Official speaker-disjoint tr / val / te splits (asserts zero speaker overlap).
  2. FSD50K (Zenodo 4060432) filtered strictly to CC0-1.0 + CC-BY-3.0/4.0 ONLY
     - Official uploader-disjoint dev(train) / dev(val) + strictly held-out eval (8,403 clips).
  3. LibriSpeech (CC-BY-4.0) from OpenSLR: train-clean-100 / dev-clean / test-clean.
  4. AMI Meeting Corpus (CC-BY-4.0) from edinburghcstr/ami (ihm), strictly excluding
     every meeting ID appearing in zencastr/laughter-detection ami-eval-v1.clips.tsv.
  5. Verified CC-BY-4.0 real room IRs for acoustic augmentation:
     - IEEE ACE Challenge (Zenodo 6257551, CC-BY-4.0)
     - Arni Variable Acoustics (Zenodo 6985104, CC-BY-4.0)
     - dEchorate (Zenodo 6576203, CC-BY-4.0)
     - Motus (Zenodo 4923187, CC-BY-4.0)
     (MIT IR Survey strictly excluded — no primary-source redistribution license.)
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import os
import random
import shutil
import subprocess
import sys
import tarfile
import zipfile
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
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


def run_cmd(cmd: list[str], cwd: Path | None = None) -> None:
    print(f"+ {' '.join(cmd)}", flush=True)
    subprocess.run(cmd, cwd=str(cwd) if cwd else None, check=True)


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


SILERO_VAD_TAG = "v6.3"
SILERO_VAD_URL = f"https://github.com/snakers4/silero-vad/raw/{SILERO_VAD_TAG}/src/silero_vad/data/silero_vad.onnx"
SILERO_VAD_SHA256 = "f6f4407b41e05e277e7f5cfd9b9ae957b1dfe763c6076a934734c0b448e09b31"


def prepare_baselines(data_dir: Path) -> None:
    """Download pinned Silero-VAD v6.3 ONNX (SHA-256 verified) + Zencastr/laughter-detection model & eval TSVs."""
    bdir = data_dir / "baselines"
    bdir.mkdir(parents=True, exist_ok=True)
    silero_dst = bdir / "silero_vad.onnx"
    curl_download(SILERO_VAD_URL, silero_dst)
    got_sha = hashlib.sha256(silero_dst.read_bytes()).hexdigest()
    if got_sha != SILERO_VAD_SHA256:
        raise ValueError(f"Silero-VAD {SILERO_VAD_TAG} SHA-256 mismatch: got {got_sha}, expected {SILERO_VAD_SHA256}")
    z_base = "https://huggingface.co/zencastr/laughter-detection/resolve/main"
    for rel, out_name in [
        ("model_fp16.onnx", "zencastr_model_fp16.onnx"),
        ("eval/MANIFEST.json", "zencastr_MANIFEST.json"),
        ("eval/public-vocalsound.clips.tsv", "public-vocalsound.clips.tsv"),
        ("eval/ami-eval-v1.clips.tsv", "ami-eval-v1.clips.tsv"),
        ("eval/fsd50k-panel.clips.tsv", "fsd50k-panel.clips.tsv"),
    ]:
        curl_download(f"{z_base}/{rel}", bdir / out_name)


def prepare_vocalsound(data_dir: Path, workers: int) -> dict:
    """Download VocalSound (CC-BY-SA-4.0), convert to 16 kHz, pre-slice, assert speaker disjointness."""
    vs_dir = data_dir / "vocalsound"
    if all((vs_dir / f"manifest_{s}.json").exists() for s in ("train", "val", "test")):
        counts = {s: len(json.loads((vs_dir / f"manifest_{s}.json").read_text())) for s in ("train", "val", "test")}
        print(f"  [cached] VocalSound manifests ready: {counts}", flush=True)
        return counts
    raw_dir = vs_dir / "raw"
    wav_dir = vs_dir / "wav16k"
    raw_dir.mkdir(parents=True, exist_ok=True)
    wav_dir.mkdir(parents=True, exist_ok=True)

    # Download official 44k zip (contains audio_16k or audio_44k + official datafiles tr/val/te)
    vs_zip = curl_download(
        "https://huggingface.co/datasets/YuxinXie/VocalSound/resolve/main/vs_release_44k.zip",
        raw_dir / "vs_release_44k.zip",
    )
    marker = raw_dir / ".extracted"
    if not marker.exists():
        run_cmd(["unzip", "-q", "-o", str(vs_zip), "-d", str(raw_dir)])
        marker.touch()

    # Also download lmms-lab-audio/vocalsound test.parquet for exact age_group metadata on test
    test_pq = curl_download(
        "https://huggingface.co/datasets/lmms-lab-audio/vocalsound/resolve/main/data/test-00000-of-00001.parquet",
        raw_dir / "vocalsound_test.parquet",
    )
    import pyarrow.parquet as pq

    age_by_spk: dict[str, str] = {}
    tbl = pq.read_table(test_pq, columns=["spk_id", "age_group"])
    for i in range(tbl.num_rows):
        spk = str(tbl.column("spk_id")[i].as_py()).strip()
        ag = str(tbl.column("age_group")[i].as_py()).strip()
        if spk:
            age_by_spk[spk] = ag

    # Locate official split manifests (ignore macOS __MACOSX / ._* AppleDouble resource forks!)
    all_jsons = [
        p for p in raw_dir.rglob("*.json")
        if not p.name.startswith("._") and "__MACOSX" not in p.parts
    ]
    print(f"VocalSound JSONs found: {[p.name for p in all_jsons]}", flush=True)

    def _find_json(candidates: list[str]) -> Path | None:
        by_name = {p.name.lower(): p for p in all_jsons}
        for c in candidates:
            if c.lower() in by_name:
                return by_name[c.lower()]
        return None

    tr_json = _find_json(["tr.json", "tr_rev.json", "train.json"])
    va_json = _find_json(["val.json", "val_rev.json", "va.json"])
    te_json = _find_json(["te.json", "te_rev.json", "test.json"])

    # Build lookup of extracted wav files by basename (ignore AppleDouble ._* forks!)
    wav_lookup: dict[str, Path] = {}
    for p in raw_dir.rglob("*.wav"):
        if p.name.startswith("._") or "__MACOSX" in p.parts:
            continue
        if p.name not in wav_lookup or "16k" in str(p):
            wav_lookup[p.name] = p
    print(f"VocalSound raw wav files indexed: {len(wav_lookup)}", flush=True)

    # Parse class_labels_indices_vs.csv if present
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
            wav_ref = str(e.get("wav") or e.get("audio") or "")
            bn = Path(wav_ref).name
            src = wav_lookup.get(bn)
            if src is None:
                continue
            raw_lbl = str(e.get("labels") or e.get("label") or "").strip()
            cls_name = mid_to_cls.get(raw_lbl)
            if cls_name is None:
                # Fallback: infer from filename suffix e.g. f0004_0_cough.wav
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

    # Verify strict speaker disjointness across tr / val / test!
    spk_tr = {r["speaker"] for r in splits["train"]}
    spk_va = {r["speaker"] for r in splits["val"]}
    spk_te = {r["speaker"] for r in splits["test"]}
    assert not (spk_tr & spk_te), f"LEAKAGE: {len(spk_tr & spk_te)} speakers in both train and test!"
    assert not (spk_va & spk_te), f"LEAKAGE: {len(spk_va & spk_te)} speakers in both val and test!"
    assert not (spk_tr & spk_va), f"LEAKAGE: {len(spk_tr & spk_va)} speakers in both train and val!"
    print(
        f"VocalSound speaker-disjoint verified: train={len(splits['train'])} ({len(spk_tr)} spk), "
        f"val={len(splits['val'])} ({len(spk_va)} spk), test={len(splits['test'])} ({len(spk_te)} spk)",
        flush=True,
    )

    # Convert & pre-slice in parallel
    out_manifests = {}
    for sname, recs in splits.items():
        tasks = [(r["src"], r["dst"], True) for r in recs]
        with ProcessPoolExecutor(max_workers=workers) as ex:
            results = list(ex.map(_convert_and_slice_worker, tasks, chunksize=32))
        kept = []
        for r, res in zip(recs, results):
            if res is None:
                continue
            r_clean = {k: v for k, v in r.items() if k not in ("src", "dst")}
            r_clean.update(res)
            kept.append(r_clean)
        out_manifests[sname] = kept
        (vs_dir / f"manifest_{sname}.json").write_text(json.dumps(kept))
        print(f"  VocalSound {sname}: {len(kept)} clips ready", flush=True)

    # Free 4.8 GB zip + raw 44k wavs to save Colab disk space
    shutil.rmtree(raw_dir, ignore_errors=True)
    return {k: len(v) for k, v in out_manifests.items()}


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
                    input=raw_bytes, capture_output=True, check=True,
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


def prepare_fsd50k(data_dir: Path, workers: int) -> dict:
    """Download official Zenodo metadata for STRICT CC0/CC-BY filter, then pull audio fast via HF mirror philgzl/fsd50k."""
    import pyarrow.parquet as pq
    from huggingface_hub import snapshot_download

    fdir = data_dir / "fsd50k"
    if all((fdir / f"manifest_{s}.json").exists() for s in ("train", "val", "eval")):
        counts = {s: len(json.loads((fdir / f"manifest_{s}.json").read_text())) for s in ("train", "val", "eval")}
        print(f"  [cached] FSD50K manifests ready: {counts}", flush=True)
        return counts

    raw_dir = fdir / "raw"
    wav_dir = fdir / "wav16k"
    raw_dir.mkdir(parents=True, exist_ok=True)
    wav_dir.mkdir(parents=True, exist_ok=True)

    # Remove any partial slow Zenodo .part files from earlier run
    for pf in raw_dir.glob("*.part"):
        pf.unlink(missing_ok=True)

    base = "https://zenodo.org/api/records/4060432/files"
    for name in ["FSD50K.ground_truth.zip", "FSD50K.metadata.zip"]:
        p = curl_download(f"{base}/{name}/content", raw_dir / name)
        run_cmd(["unzip", "-q", "-o", str(p), "-d", str(raw_dir)])

    # License audit FIRST using official Zenodo per-clip metadata!
    dev_meta = json.loads((raw_dir / "FSD50K.metadata" / "dev_clips_info_FSD50K.json").read_text())
    eval_meta = json.loads((raw_dir / "FSD50K.metadata" / "eval_clips_info_FSD50K.json").read_text())

    audit = {"dev": Counter(), "eval": Counter(), "kept_dev": 0, "dropped_dev": 0, "kept_eval": 0, "dropped_eval": 0}
    dev_allowed: set[str] = set()
    for cid, info in dev_meta.items():
        lic = info.get("license", "")
        audit["dev"][lic] += 1
        if lic in FSD50K_ALLOWED_LICENSES:
            dev_allowed.add(str(cid))
            audit["kept_dev"] += 1
        else:
            audit["dropped_dev"] += 1

    eval_allowed: set[str] = set()
    for cid, info in eval_meta.items():
        lic = info.get("license", "")
        audit["eval"][lic] += 1
        if lic in FSD50K_ALLOWED_LICENSES:
            eval_allowed.add(str(cid))
            audit["kept_eval"] += 1
        else:
            audit["dropped_eval"] += 1

    print(
        f"FSD50K strict license filter: dev kept={audit['kept_dev']} dropped={audit['dropped_dev']}; "
        f"eval kept={audit['kept_eval']} dropped={audit['dropped_eval']}",
        flush=True,
    )
    audit_out = {
        "dev_licenses": dict(audit["dev"]),
        "eval_licenses": dict(audit["eval"]),
        "kept_dev": audit["kept_dev"],
        "dropped_dev": audit["dropped_dev"],
        "kept_eval": audit["kept_eval"],
        "dropped_eval": audit["dropped_eval"],
        "allowed_whitelist": sorted(FSD50K_ALLOWED_LICENSES),
    }
    (fdir / "license_audit.json").write_text(json.dumps(audit_out, indent=2))

    def _parse_labels(lbl_str: str) -> tuple[list[int], list[int], set[str]]:
        raw_set = {x.strip() for x in lbl_str.split(",") if x.strip()}
        prim = sorted({CLASS_TO_IDX[FSD50K_TO_CLASS[l]] for l in raw_set if l in FSD50K_TO_CLASS})
        aux = sorted({AUX_TO_IDX[FSD50K_TO_AUX[l]] for l in raw_set if l in FSD50K_TO_AUX})
        return prim, aux, raw_set

    # Pre-select exact commercial-safe dev(train/val) and ALL commercial-safe eval IDs BEFORE decoding audio
    rng = random.Random(20261228)
    dev_pos = {"train": [], "val": []}
    dev_neg_buckets = {"train": defaultdict(list), "val": defaultdict(list)}
    with open(raw_dir / "FSD50K.ground_truth" / "dev.csv") as f:
        for row in csv.DictReader(f):
            fid = str(row["fname"]).strip()
            if fid not in dev_allowed:
                continue
            sp = row["split"].strip()
            if sp not in ("train", "val"):
                continue
            prim, aux, raw_set = _parse_labels(row["labels"])
            rec = {
                "id": f"fsd_{fid}",
                "fname": fid,
                "dst": str(wav_dir / f"dev_{sp}" / f"{fid}.wav"),
                "classes": prim,
                "aux_classes": aux,
                "raw_labels": sorted(raw_set),
                "license": dev_meta[fid]["license"],
                "split": sp,
            }
            if prim or aux:
                rec["kind"] = "vocal_pos"
                dev_pos[sp].append(rec)
            else:
                human_ambig = {
                    "Human_voice", "Screaming", "Yell", "Whispering", "Groan", "Grunt",
                    "Yawn", "Snort", "Burping_and_eructation", "Hiccup", "Cheering",
                    "Chatter", "Crowd", "Singing", "Chewing_and_mastication",
                }
                if raw_set & human_ambig:
                    if sp == "train":
                        # Iter-4: keep ALL human_ambig clips in train for offline AudioSet teacher distillation!
                        rec["kind"] = "human_ambig_distill"
                        dev_neg_buckets[sp]["human_ambig"].append(rec)
                    continue
                if "Music" in raw_set:
                    rec["kind"] = "music_neg"
                    dev_neg_buckets[sp]["music"].append(rec)
                elif "Speech" in raw_set:
                    rec["kind"] = "speech_neg"
                    dev_neg_buckets[sp]["speech"].append(rec)
                elif "Applause" in raw_set:
                    rec["kind"] = "applause_neg"
                    dev_neg_buckets[sp]["applause"].append(rec)
                else:
                    rec["kind"] = "env_neg"
                    dev_neg_buckets[sp]["env"].append(rec)

    # Iter-4: keep ALL ~31k commercial-safe dev/train clips for offline super-teacher distillation;
    # keep dev/val identical to Iter-3 so validation comparisons remain strictly apples-to-apples!
    caps = {
        "train": {"music": 99999, "speech": 99999, "applause": 99999, "env": 99999, "human_ambig": 99999},
        "val": {"music": 450, "speech": 220, "applause": 80, "env": 500, "human_ambig": 0},
    }
    dev_by_fid: dict[str, dict] = {}
    for sp in ("train", "val"):
        sel = list(dev_pos[sp])
        for bname, limit in caps[sp].items():
            pool = dev_neg_buckets[sp][bname]
            rng.shuffle(pool)
            sel.extend(pool[:limit])
        for r in sel:
            dev_by_fid[r["fname"]] = r
        print(f"FSD50K dev/{sp} selected: vocal_pos={len(dev_pos[sp])}, total={len(sel)}", flush=True)

    eval_by_fid: dict[str, dict] = {}
    with open(raw_dir / "FSD50K.ground_truth" / "eval.csv") as f:
        for row in csv.DictReader(f):
            fid = str(row["fname"]).strip()
            if fid not in eval_allowed:
                continue
            prim, aux, raw_set = _parse_labels(row["labels"])
            nsv_labels = {
                "Sigh", "Cough", "Sneeze", "Breathing", "Pant", "Wheeze", "Gasp",
                "Crying_and_sobbing", "Groan", "Grunt", "Screaming", "Yell", "Whispering",
                "Snort", "Yawn", "Cheering", "Applause",
            }
            is_nsv = (0 not in prim) and bool(raw_set & nsv_labels)
            eval_by_fid[fid] = {
                "id": f"fsd_{fid}",
                "fname": fid,
                "dst": str(wav_dir / "eval" / f"{fid}.wav"),
                "classes": prim,
                "aux_classes": aux,
                "raw_labels": sorted(raw_set),
                "is_nsv": is_nsv,
                "is_music": ("Music" in raw_set) and (not prim) and (not aux) and ("Speech" not in raw_set),
                "is_speech_only": ("Speech" in raw_set) and (not prim) and (not aux) and (not is_nsv),
                "license": eval_meta[fid]["license"],
                "kind": "vocal_pos" if (prim or aux) else ("music_neg" if "Music" in raw_set else "other"),
                "split": "eval",
            }
    print(f"FSD50K eval commercial-safe target: {len(eval_by_fid)}", flush=True)

    # Pull full FSD50K parquet mirror (2.98 GB total) at full HF CDN speed!
    hf_dir = Path(
        snapshot_download(
            "philgzl/fsd50k",
            repo_type="dataset",
            local_dir=str(raw_dir / "hf_fsd50k"),
            max_workers=8,
        )
    )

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
                tasks.append((raw_b, rec["dst"], bool(rec["classes"] or rec["aux_classes"])))
                matched_recs.append(rec)
            if not tasks:
                continue
            with ProcessPoolExecutor(max_workers=workers) as ex:
                results = list(ex.map(_decode_and_slice_bytes_worker, tasks, chunksize=16))
            for rec, res in zip(matched_recs, results):
                if res is None:
                    continue
                rc = {k: v for k, v in rec.items() if k != "dst"}
                rc.update(res)
                out_lists[rec["split"]].append(rc)
            del tbl, tasks, matched_recs, results
            import gc as _gc
            _gc.collect()

    out_counts = {}
    for sp_name in ("train", "val", "eval"):
        (fdir / f"manifest_{sp_name}.json").write_text(json.dumps(out_lists[sp_name]))
        out_counts[sp_name] = len(out_lists[sp_name])
        print(f"  FSD50K {sp_name}: {len(out_lists[sp_name])} 16kHz commercial-safe clips ready", flush=True)

    shutil.rmtree(raw_dir, ignore_errors=True)
    return out_counts


def prepare_librispeech(data_dir: Path) -> dict:
    """Pull LibriSpeech CC-BY-4.0 (train.clean.100, validation.clean, test.clean) fast from HF Parquet."""
    import pyarrow.parquet as pq
    from huggingface_hub import HfApi, hf_hub_download

    ldir = data_dir / "librispeech"
    if all((ldir / f"manifest_{s}.json").exists() for s in ("train_clean_100", "dev_clean", "test_clean")):
        counts = {s: len(json.loads((ldir / f"manifest_{s}.json").read_text())) for s in ("train_clean_100", "dev_clean", "test_clean")}
        print(f"  [cached] LibriSpeech manifests ready: {counts}", flush=True)
        return counts

    wav_dir = ldir / "flac16k"
    wav_dir.mkdir(parents=True, exist_ok=True)
    for pf in ldir.glob("*.part"):
        pf.unlink(missing_ok=True)

    api = HfApi()
    repo_files = api.list_repo_files("openslr/librispeech_asr", repo_type="dataset")
    split_specs = [
        ("dev_clean", "all/validation.clean/", 2, 2703),
        ("test_clean", "all/test.clean/", 2, 2620),
        ("train_clean_100", "all/train.clean.100/", 4, 6500),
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
                ac = tbl.column("audio")[idx].as_py()
                raw_b = ac.get("bytes") if isinstance(ac, dict) else ac
                if not raw_b:
                    continue
                uid = str(tbl.column("id")[idx].as_py()) if "id" in cols else f"ls_{split_name}_{len(recs):05d}"
                spk = str(tbl.column("speaker_id")[idx].as_py()) if "speaker_id" in cols else uid.split("-")[0]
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
            Path(lpq).unlink(missing_ok=True)
        (ldir / f"manifest_{split_name}.json").write_text(json.dumps(recs))
        counts[split_name] = len(recs)
        print(f"  LibriSpeech {split_name}: {len(recs)} clips ({sum(r['dur_s'] for r in recs)/3600:.2f} h)", flush=True)
    return counts


def prepare_ami(data_dir: Path) -> dict:
    """Pull AMI ihm conversational speech segments from HF parquet, excluding ami-eval-v1 meetings."""
    import pyarrow.parquet as pq
    from huggingface_hub import HfApi, hf_hub_download

    adir = data_dir / "ami"
    wav_dir = adir / "wav16k"
    wav_dir.mkdir(parents=True, exist_ok=True)

    # Read ami-eval-v1 test meeting IDs to guarantee ZERO leakage into AMI train!
    eval_meetings: set[str] = set()
    ami_tsv = data_dir / "baselines" / "ami-eval-v1.clips.tsv"
    if ami_tsv.exists():
        with open(ami_tsv) as f:
            for row in csv.DictReader(f, delimiter="\t"):
                rec = (row.get("rec") or "").strip()
                if rec:
                    eval_meetings.add(rec)
    print(f"AMI eval meeting exclusion guard: {len(eval_meetings)} meetings", flush=True)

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

    # Cap shards so download stays fast (~2-3 min on Colab) while capturing rich meeting speech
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
                # Skip empty/tiny fillers or explicit vocalization transcripts for clean speech negatives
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
            Path(local_pq).unlink(missing_ok=True)
        (adir / f"manifest_{sp}.json").write_text(json.dumps(recs))
        counts[sp] = len(recs)
        print(f"  AMI ihm {sp}: {len(recs)} segments ({sum(r['dur_s'] for r in recs)/60:.1f} min)", flush=True)
    return counts


def _save_rir_16k(w: np.ndarray, sr: int, dst: Path) -> bool:
    w = resample_to_16k(w, sr)
    if w.size < 64 or not np.all(np.isfinite(w)):
        return False
    pk = int(np.argmax(np.abs(w)))
    w = w[pk : pk + int(0.8 * SR)]
    nrm = float(np.sqrt(np.sum(w * w)))
    if nrm < 1e-8:
        return False
    sf.write(str(dst), (w / nrm).astype(np.float32), SR, subtype="FLOAT")
    return True


def prepare_rirs(data_dir: Path) -> int:
    """Download or unpack primary-source-verified CC-BY-4.0 real room IRs (OK5 + TU Ilmenau + Motus + ACE)."""
    rdir = data_dir / "rirs"
    rdir.mkdir(parents=True, exist_ok=True)
    if (rdir / "manifest.json").exists():
        return len(json.loads((rdir / "manifest.json").read_text()))

    out: list[str] = []
    sources: dict[str, int] = {}

    # 1. IEEE ACE Challenge Single RIRs (Zenodo 6257551, CC-BY-4.0, 417 MB -> 14 measured rooms)
    ace_dir = rdir / "ace_tmp"
    ace_dir.mkdir(exist_ok=True)
    ace_tbz = rdir / "ACE_Corpus_RIRN_Single.tbz2"
    try:
        run_cmd([
            "curl", "-fSL", "--retry", "3", "--max-time", "180", "-o", str(ace_tbz),
            "https://zenodo.org/api/records/6257551/files/ACE_Corpus_RIRN_Single.tbz2/content",
        ])
        run_cmd(["tar", "-xjf", str(ace_tbz), "-C", str(ace_dir)])
        ace_tbz.unlink(missing_ok=True)
        n_ace = 0
        for wp in sorted(ace_dir.rglob("*RIR*.wav")):
            if "noise" in wp.name.lower():
                continue
            w, sr = sf.read(str(wp), dtype="float32", always_2d=False)
            dst = rdir / f"ace_rir_{n_ace:03d}.wav"
            if _save_rir_16k(w, sr, dst):
                out.append(str(dst))
                n_ace += 1
        sources["ACE_CCBY4"] = n_ace
    except Exception as exc:
        print(f"  [warn] ACE RIR download failed: {exc}", flush=True)
    finally:
        ace_tbz.unlink(missing_ok=True)
        shutil.rmtree(ace_dir, ignore_errors=True)

    # 2. Motus best_of.zip (Zenodo 4923187, CC-BY-4.0, 461 MB -> 24 omni W-channel RIRs across 6 absorption states)
    motus_dir = rdir / "motus_tmp"
    motus_dir.mkdir(exist_ok=True)
    motus_zip = rdir / "motus_best_of.zip"
    try:
        run_cmd([
            "curl", "-fSL", "--retry", "3", "--max-time", "180", "-o", str(motus_zip),
            "https://zenodo.org/api/records/4923187/files/best_of.zip/content",
        ])
        run_cmd(["unzip", "-q", "-o", str(motus_zip), "-d", str(motus_dir)])
        motus_zip.unlink(missing_ok=True)
        m_wavs = sorted(wp for wp in motus_dir.rglob("*.wav") if "sh_rir" in str(wp).lower())
        n_motus = 0
        for wp in m_wavs:
            w, sr = sf.read(str(wp), dtype="float32", always_2d=False)
            if w.ndim > 1:
                w = w[:, 0]
            dst = rdir / f"motus_rir_{n_motus:03d}.wav"
            if _save_rir_16k(w, sr, dst):
                out.append(str(dst))
                n_motus += 1
        sources["Motus_CCBY4"] = n_motus
    except Exception as exc:
        print(f"  [warn] Motus RIR download failed: {exc}", flush=True)
    finally:
        motus_zip.unlink(missing_ok=True)
        shutil.rmtree(motus_dir, ignore_errors=True)

    # 3. OK5 Workspaces (Zenodo 18622201, CC-BY-4.0 SOFA, 541 MB -> 24 real workplace rooms / 67 omni RIRs)
    ok5_dir = rdir / "ok5_tmp"
    ok5_dir.mkdir(exist_ok=True)
    ok5_zip = rdir / "ok5_measurements.zip"
    try:
        import h5py
        run_cmd([
            "curl", "-fSL", "--retry", "3", "--max-time", "240", "-o", str(ok5_zip),
            "https://zenodo.org/api/records/18622201/files/measurements.zip/content",
        ])
        run_cmd(["unzip", "-q", "-o", str(ok5_zip), "-d", str(ok5_dir)])
        ok5_zip.unlink(missing_ok=True)
        n_ok5 = 0
        for sp in sorted(ok5_dir.rglob("*.sofa")):
            if "__macosx" in str(sp).lower() or sp.name.startswith("._"):
                continue
            with h5py.File(sp, "r") as hf:
                ir = np.asarray(hf["Data.IR"][:], dtype=np.float32)
                sr = int(np.asarray(hf["Data.SamplingRate"][:]).squeeze())
            for m_idx in range(ir.shape[0]):
                dst = rdir / f"ok5_rir_{n_ok5:03d}.wav"
                if _save_rir_16k(ir[m_idx, 0, :], sr, dst):
                    out.append(str(dst))
                    n_ok5 += 1
        sources["OK5_CCBY4"] = n_ok5
    except Exception as exc:
        print(f"  [warn] OK5 RIR download failed: {exc}", flush=True)
    finally:
        ok5_zip.unlink(missing_ok=True)
        shutil.rmtree(ok5_dir, ignore_errors=True)

    # 4. TU Ilmenau SRIR (Zenodo 6541444, CC-BY-4.0, 996 MB -> 15 real rooms / 42 SDM center-omni RIRs)
    tu_dir = rdir / "tuil_tmp"
    tu_dir.mkdir(exist_ok=True)
    tu_zip = rdir / "tuil_srir.zip"
    try:
        import scipy.io as sio
        run_cmd([
            "curl", "-fSL", "--retry", "3", "--max-time", "300", "-o", str(tu_zip),
            "https://zenodo.org/api/records/6541444/files/srir_dataset_tu_ilmenau_v1.0.zip/content",
        ])
        run_cmd(["unzip", "-q", "-o", str(tu_zip), "-d", str(tu_dir)])
        tu_zip.unlink(missing_ok=True)
        n_tu = 0
        for mp in sorted(tu_dir.rglob("*.mat")):
            rec = sio.loadmat(mp)["recordings"][0, 0]
            sr = int(np.asarray(rec["fs"]).squeeze())
            ir = np.asarray(rec["ir"], dtype=np.float32)
            w = ir[:, 6] if (ir.ndim == 2 and ir.shape[1] == 7) else (ir[6, :] if (ir.ndim == 2 and ir.shape[0] == 7) else ir.reshape(-1))
            dst = rdir / f"tuil_rir_{n_tu:03d}.wav"
            if _save_rir_16k(w, sr, dst):
                out.append(str(dst))
                n_tu += 1
        sources["TU_Ilmenau_CCBY4"] = n_tu
    except Exception as exc:
        print(f"  [warn] TU Ilmenau RIR download skipped: {exc}", flush=True)
    finally:
        tu_zip.unlink(missing_ok=True)
        shutil.rmtree(tu_dir, ignore_errors=True)

    if len(out) < 14:
        raise RuntimeError(f"Expected >=14 verified CC-BY-4.0 real room RIRs, got {len(out)} ({sources})")

    (rdir / "manifest.json").write_text(json.dumps(out))
    (rdir / "provenance.json").write_text(json.dumps({"license": "CC-BY-4.0", "counts": sources, "total": len(out)}, indent=2))
    print(f"  Verified CC-BY-4.0 RIRs ready: {len(out)} rooms ({sources})", flush=True)
    return len(out)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", type=Path, default=Path("/content/vc_data"))
    ap.add_argument("--workers", type=int, default=min(4, os.cpu_count() or 2))
    args = ap.parse_args()

    args.data_dir.mkdir(parents=True, exist_ok=True)
    prepare_baselines(args.data_dir)
    summary = {
        "vocalsound": prepare_vocalsound(args.data_dir, args.workers),
        "fsd50k": prepare_fsd50k(args.data_dir, args.workers),
        "librispeech": prepare_librispeech(args.data_dir),
        "ami": prepare_ami(args.data_dir),
        "n_rirs": prepare_rirs(args.data_dir),
    }
    (args.data_dir / "prep_summary.json").write_text(json.dumps(summary, indent=2))
    print("\n=== DATA PREP COMPLETE ===", flush=True)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
