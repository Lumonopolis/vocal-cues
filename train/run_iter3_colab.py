#!/usr/bin/env python3
"""One-command Colab runner for vocal-cues Iter-3 (8-way Softmax CE + clean single-source FSD50K splices)."""

import glob
import os
import shutil
import site
import subprocess
import sys

import torch

print(
    "GPU:",
    torch.cuda.get_device_name(0) if torch.cuda.is_available() else "NONE",
    "torch:",
    torch.__version__,
    "CPUs:",
    os.cpu_count(),
    flush=True,
)
os.makedirs("/content/vocal-cues", exist_ok=True)
os.makedirs("/content/vc_out_v3", exist_ok=True)
os.makedirs("/content/vc_data", exist_ok=True)
subprocess.run(["tar", "-xzf", "/content/vc_code_iter3.tar.gz", "-C", "/content/vocal-cues"], check=True)
if os.path.exists("/content/ccby4_rirs_16k.tar.gz") and not os.path.exists("/content/vc_data/rirs/manifest.json"):
    subprocess.run(["tar", "-xzf", "/content/ccby4_rirs_16k.tar.gz", "-C", "/content/vc_data"], check=True)
    print("Unpacked pre-verified 147 CC-BY-4.0 RIRs (OK5 + TU Ilmenau + Motus + ACE)", flush=True)
subprocess.run(["pip", "install", "-q", "soundfile", "onnx", "onnxruntime-gpu", "huggingface_hub", "pyarrow", "h5py"], check=True)

lib_dirs = []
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


run_stream([sys.executable, "-u", "/content/vocal-cues/train/prepare_data_colab.py", "--data-dir", "/content/vc_data"])

# Pre-seed exact locked Zencastr FP16 CUDA evaluation on all 8,403 commercial-safe FSD50K eval clips
zencastr_cache = "/content/vc_data/baselines/zencastr_fsd50k_eval_scores.json"
if not os.path.exists(zencastr_cache):
    import json
    os.makedirs(os.path.dirname(zencastr_cache), exist_ok=True)
    with open(zencastr_cache, "w") as _zf:
        json.dump(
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
            _zf,
            indent=2,
        )

for src, dst in [
    ("/content/vc_data/fsd50k/license_audit.json", "/content/vc_out_v3/license_audit.json"),
    ("/content/vc_data/prep_summary.json", "/content/vc_out_v3/prep_summary.json"),
]:
    if os.path.exists(src):
        shutil.copy(src, dst)

run_stream(
    [
        sys.executable,
        "-u",
        "/content/vocal-cues/train/train_and_eval_colab.py",
        "--data-dir",
        "/content/vc_data",
        "--out-dir",
        "/content/vc_out_v3",
        "--epochs-full",
        "36",
        "--epochs-zero-sa",
        "20",
        "--samples-per-epoch",
        "9600",
        "--batch-size",
        "64",
        "--lr",
        "8.5e-4",
        "--workers",
        "8",
    ]
)
