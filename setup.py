"""Build vocal_cues._native CPython C-API extension from freestanding C99 vocal_cues.c."""

from __future__ import annotations

import os
import platform
import shlex
from pathlib import Path

from setuptools import Extension, setup


def _arch_cflags() -> list[str]:
    override = os.environ.get("VC_ARCH_FLAGS")
    if override:
        return shlex.split(override)
    sys_name = platform.system()
    mach = platform.machine().lower()
    if sys_name == "Windows":
        if "mingw" in os.environ.get("CC", "").lower() or "clang" in os.environ.get("CC", "").lower():
            return ["-O3", "-std=c99", "-Wall", "-Wextra"]
        return ["/O2", "/std:c11"]

    flags = ["-O3", "-std=c99", "-Wall", "-Wextra", "-fvisibility=hidden"]
    if sys_name == "Darwin":
        archflags = os.environ.get("ARCHFLAGS", "")
        arches = []
        toks = shlex.split(archflags)
        for i, tok in enumerate(toks):
            if tok == "-arch" and i + 1 < len(toks):
                arches.append(toks[i + 1])
        if len(arches) == 1:
            if arches[0] == "arm64":
                flags.append("-mcpu=apple-m1")
            elif arches[0] == "x86_64":
                flags.extend(["-mavx2", "-mfma", "-mf16c"])
        elif not arches:
            if mach in {"arm64", "aarch64"}:
                flags.append("-mcpu=apple-m1")
            elif mach in {"x86_64", "amd64"}:
                flags.extend(["-mavx2", "-mfma", "-mf16c"])
        return flags

    # Linux/BSD: portable baseline by default for redistributable wheels; opt into host SIMD via VC_NATIVE_CPU=1.
    opt_native = os.environ.get("VC_NATIVE_CPU", "").strip().lower() in {"1", "true", "yes"}
    if opt_native:
        cpuinfo = Path("/proc/cpuinfo").read_text(errors="ignore") if Path("/proc/cpuinfo").is_file() else ""
        if mach in {"arm64", "aarch64"} and "asimddp" in cpuinfo and "fphp" in cpuinfo:
            flags.append("-march=armv8.2-a+fp16+dotprod")
        elif mach in {"x86_64", "amd64"} and "avx2" in cpuinfo and "fma" in cpuinfo and "f16c" in cpuinfo:
            flags.extend(["-mavx2", "-mfma", "-mf16c"])
    elif mach in {"arm64", "aarch64"}:
        flags.append("-march=armv8-a")
    return flags


ext_modules = [
    Extension(
        name="vocal_cues._native",
        sources=["native/_vocal_cues_py.c", "native/vocal_cues.c"],
        depends=["native/vocal_cues.h"],
        include_dirs=["native"],
        extra_compile_args=_arch_cflags(),
        extra_link_args=["-Wl,-x"] if platform.system() == "Darwin" else [],
        libraries=[] if platform.system() in {"Darwin", "Windows"} else ["m"],
    )
]

setup(ext_modules=ext_modules)
