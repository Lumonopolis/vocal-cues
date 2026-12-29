#!/usr/bin/env python3
"""One-command Colab T4 / Apple Silicon MPS (ModelLab) runner for vocal-cues Iter-4 distillation."""

from __future__ import annotations

import argparse
import glob
import json
import os
import shutil
import site
import subprocess
import sys
from pathlib import Path

import torch


def _detect_accel(device_str: str) -> str:
    if device_str == "cuda":
        return torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cuda(unavailable)"
    if device_str == "mps":
        return "Apple Silicon MPS"
    if device_str == "cpu":
        return "CPU"
    if torch.cuda.is_available():
        return torch.cuda.get_device_name(0)
    if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
        return "Apple Silicon MPS"
    return "CPU"


def main() -> None:
    ap = argparse.ArgumentParser(description="Run vocal-cues Iter-4 distillation on Colab CUDA or Mac MPS/ModelLab")
    ap.add_argument("--code-dir", type=Path, default=Path("/content/vocal-cues"))
    ap.add_argument("--data-dir", type=Path, default=Path("/content/vc_data"))
    ap.add_argument("--out-dir", type=Path, default=Path("/content/vc_out_v4"))
    ap.add_argument("--code-tar", type=Path, default=Path("/content/vc_code_iter4.tar.gz"))
    ap.add_argument("--openrir-train-pack", type=Path, default=Path("/content/openrir_vc_train_16k.tar.gz"))
    ap.add_argument("--openrir-test-pack", type=Path, default=Path("/content/openrir_vc_test_16k.tar.gz"))
    ap.add_argument("--device", type=str, default="auto", choices=("auto", "cuda", "mps", "cpu"))
    ap.add_argument("--teacher-amp", type=str, default="auto", choices=("auto", "fp16", "bf16", "off"))
    ap.add_argument("--mps-amp", type=str, default="off", choices=("off", "bf16", "fp16"))
    ap.add_argument("--epochs-full", type=int, default=40)
    ap.add_argument("--samples-per-epoch", type=int, default=12800)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--lr", type=float, default=8.5e-4)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--skip-pip", action="store_true", help="Skip pip install (pre-built local/ModelLab venv)")
    args = ap.parse_args()

    print(
        "Accel:",
        _detect_accel(args.device),
        "device_arg:",
        args.device,
        "torch:",
        torch.__version__,
        "CPUs:",
        os.cpu_count(),
        flush=True,
    )

    args.code_dir.mkdir(parents=True, exist_ok=True)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    args.data_dir.mkdir(parents=True, exist_ok=True)

    if not (args.code_dir / "train" / "prepare_data_colab.py").is_file() and args.code_tar.is_file():
        subprocess.run(["tar", "-xzf", str(args.code_tar), "-C", str(args.code_dir)], check=True)

    # Unpack verified OpenRIR-CCBY train (987 RIRs / 58 rooms) and strictly disjoint test (125 RIRs / 19 rooms)
    rirs_train_man = args.data_dir / "rirs" / "manifest.json"
    if args.openrir_train_pack.is_file() and not rirs_train_man.is_file():
        subprocess.run(["tar", "-xzf", str(args.openrir_train_pack), "-C", str(args.data_dir)], check=True)
        unpacked = args.data_dir / "openrir_vc_train"
        if unpacked.is_dir() and not (args.data_dir / "rirs").exists():
            unpacked.rename(args.data_dir / "rirs")
        print(f"Unpacked OpenRIR-CCBY train RIRs into {args.data_dir / 'rirs'}", flush=True)

    rirs_test_man = args.data_dir / "rirs_test" / "manifest.json"
    if args.openrir_test_pack.is_file() and not rirs_test_man.is_file():
        subprocess.run(["tar", "-xzf", str(args.openrir_test_pack), "-C", str(args.data_dir)], check=True)
        unpacked_t = args.data_dir / "openrir_vc_test"
        if unpacked_t.is_dir() and not (args.data_dir / "rirs_test").exists():
            unpacked_t.rename(args.data_dir / "rirs_test")
        print(f"Unpacked OpenRIR-CCBY test RIRs into {args.data_dir / 'rirs_test'}", flush=True)

    if not args.skip_pip:
        ort_pkg = "onnxruntime" if sys.platform == "darwin" else "onnxruntime-gpu"
        subprocess.run(
            [
                sys.executable, "-m", "pip", "install", "-q",
                "soundfile", "onnx", ort_pkg, "huggingface_hub", "pyarrow", "h5py", "transformers", "timm",
            ],
            check=True,
        )

    lib_dirs = []
    if sys.platform != "darwin":
        for sp in site.getsitepackages():
            for d in glob.glob(os.path.join(sp, "nvidia", "*", "lib")):
                lib_dirs.append(d)
            tlib = os.path.join(sp, "torch", "lib")
            if os.path.isdir(tlib):
                lib_dirs.append(tlib)

    env = os.environ.copy()
    env["PYTHONUNBUFFERED"] = "1"
    env["OMP_NUM_THREADS"] = "1"
    env["OPENBLAS_NUM_THREADS"] = "1"
    env["MKL_NUM_THREADS"] = "1"
    if sys.platform == "darwin" or args.device == "mps":
        env["PYTORCH_ENABLE_MPS_FALLBACK"] = "1"
    if lib_dirs:
        env["LD_LIBRARY_PATH"] = ":".join(lib_dirs) + (":" + env["LD_LIBRARY_PATH"] if env.get("LD_LIBRARY_PATH") else "")

    def run_stream(cmd: list[str]) -> None:
        print("+", " ".join(cmd), flush=True)
        p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1, env=env)
        assert p.stdout is not None
        for line in p.stdout:
            print(line, end="", flush=True)
        rc = p.wait()
        if rc != 0:
            raise RuntimeError(f"Command failed ({rc}): {' '.join(cmd)}")

    train_dir = args.code_dir / "train"

    # 1. Data prep (ALL ~31k commercial-safe FSD50K dev/train + VocalSound + LibriSpeech + AMI + OpenRIR-CCBY)
    run_stream([sys.executable, "-u", str(train_dir / "prepare_data_colab.py"), "--data-dir", str(args.data_dir)])

    # 2. Offline AudioSet-527 super-teacher cache (Melati-EAT-Large MIT 0.5152 + CED-Base Apache-2.0 0.500, train ONLY!)
    run_stream(
        [
            sys.executable, "-u", str(train_dir / "cache_teacher_targets_colab.py"),
            "--data-dir", str(args.data_dir),
            "--device", args.device,
            "--amp", args.teacher_amp,
        ]
    )

    # Pre-seed exact locked Zencastr FP16 CUDA evaluation on all 8,403 commercial-safe FSD50K eval clips
    zencastr_cache = args.data_dir / "baselines" / "zencastr_fsd50k_eval_scores.json"
    if not zencastr_cache.exists():
        zencastr_cache.parent.mkdir(parents=True, exist_ok=True)
        zencastr_cache.write_text(
            json.dumps(
                {
                    "n_clips": 8403,
                    "n_windows": 37744,
                    "n_laughter": 300,
                    "n_nsv": 656,
                    "laughter_ap": 0.6116,
                    "nsv_fpr_at_90_recall": 0.4749,
                    "th90": 0.0566,
                    "elapsed_s": 132.6,
                    "provider": "CUDAExecutionProvider (locked Iter-2 exact cache)",
                },
                indent=2,
            )
        )

    for src, dst in [
        (args.data_dir / "fsd50k" / "license_audit.json", args.out_dir / "license_audit.json"),
        (args.data_dir / "prep_summary.json", args.out_dir / "prep_summary.json"),
        (args.data_dir / "teacher_cache" / "teacher_cache_summary.json", args.out_dir / "teacher_cache_summary.json"),
    ]:
        if src.exists():
            shutil.copy(src, dst)

    # 3. Train & evaluate Iter-4 distilled student (skip-zero-sa per owner directive)
    run_stream(
        [
            sys.executable, "-u", str(train_dir / "train_and_eval_colab.py"),
            "--data-dir", str(args.data_dir),
            "--out-dir", str(args.out_dir),
            "--epochs-full", str(args.epochs_full),
            "--skip-zero-sa",
            "--samples-per-epoch", str(args.samples_per_epoch),
            "--batch-size", str(args.batch_size),
            "--lr", str(args.lr),
            "--workers", str(args.workers),
            "--device", args.device,
            "--mps-amp", args.mps_amp,
        ]
    )


if __name__ == "__main__":
    main()
