#!/usr/bin/env bash
set -euo pipefail

DIR="$(cd "$(dirname "$0")" && pwd)"
OUT="$DIR/build"
mkdir -p "$OUT"

UNAME_S="$(uname -s)"
UNAME_M="$(uname -m)"

# 1. Native shared library (C-ABI; override CPU flags via VC_ARCH_FLAGS)
NATIVE_CFLAGS=(-O3 -std=c99 -Wall -Wextra -fPIC -fvisibility=hidden)
if [[ -n "${VC_ARCH_FLAGS:-}" ]]; then
  # shellcheck disable=SC2206
  NATIVE_CFLAGS+=(${VC_ARCH_FLAGS})
elif [[ "$UNAME_M" == "arm64" || "$UNAME_M" == "aarch64" ]]; then
  if [[ "$UNAME_S" == "Darwin" ]]; then
    NATIVE_CFLAGS+=(-mcpu=native)
  elif [[ -r /proc/cpuinfo ]] && grep -q "asimddp" /proc/cpuinfo && grep -q "fphp" /proc/cpuinfo; then
    NATIVE_CFLAGS+=(-march=armv8.2-a+fp16+dotprod)
  else
    NATIVE_CFLAGS+=(-march=armv8-a)
  fi
elif [[ "$UNAME_M" == "x86_64" ]]; then
  if [[ -r /proc/cpuinfo ]] && grep -q "avx2" /proc/cpuinfo && grep -q "fma" /proc/cpuinfo && grep -q "f16c" /proc/cpuinfo; then
    NATIVE_CFLAGS+=(-mavx2 -mfma -mf16c)
  elif [[ "$UNAME_S" == "Darwin" ]]; then
    NATIVE_CFLAGS+=(-mavx2 -mfma -mf16c)
  fi
fi

if [[ "$UNAME_S" == "Darwin" ]]; then
  LIB_OUT="$OUT/libvocal_cues.dylib"
  clang "${NATIVE_CFLAGS[@]}" -dynamiclib -install_name "@rpath/libvocal_cues.dylib" \
    "$DIR/vocal_cues.c" -o "$LIB_OUT"
else
  LIB_OUT="$OUT/libvocal_cues.so"
  cc "${NATIVE_CFLAGS[@]}" -shared "$DIR/vocal_cues.c" -lm -o "$LIB_OUT"
fi
echo "Built native: $LIB_OUT ($(wc -c < "$LIB_OUT" | tr -d ' ') bytes)"

# 2. Freestanding zero-dep WASM-SIMD128 kernel (for AudioWorkletProcessor / browser / edge)
WASM_CLANG="${WASM_CLANG:-}"
if [[ -z "$WASM_CLANG" ]]; then
  for cand in /opt/homebrew/opt/llvm/bin/clang /usr/local/opt/llvm/bin/clang "$(command -v clang || true)"; do
    if [[ -n "$cand" && -x "$cand" ]] && "$cand" --target=wasm32 -msimd128 -x c -c /dev/null -o /dev/null 2>/dev/null; then
      WASM_CLANG="$cand"
      break
    fi
  done
fi
if [[ -n "$WASM_CLANG" && -x "$WASM_CLANG" ]] && "$WASM_CLANG" --target=wasm32 -msimd128 -x c -c /dev/null -o /dev/null 2>/dev/null; then
  WASM_OUT="$OUT/vocal_cues_kernel.wasm"
  WASM_BIN_DIR="$(dirname "$WASM_CLANG")"
  PATH="$WASM_BIN_DIR:/opt/homebrew/bin:$PATH" \
  "$WASM_CLANG" \
    --target=wasm32 \
    -msimd128 \
    -O3 \
    -fno-unroll-loops \
    -std=c99 \
    -Wall -Wextra \
    -nostdlib \
    -fno-builtin \
    -fvisibility=hidden \
    -ffunction-sections -fdata-sections \
    -Wl,--no-entry \
    -Wl,--export-dynamic \
    -Wl,--gc-sections \
    -Wl,--strip-all \
    -Wl,-z,stack-size=65536 \
    -Wl,--initial-memory=327680 \
    "$DIR/vocal_cues.c" -o "$WASM_OUT"
  WASM_BYTES="$(wc -c < "$WASM_OUT" | tr -d ' ')"
  mkdir -p "$DIR/../packages/vocal-cues-web/wasm" "$DIR/../packages/vocal-cues-edge/wasm"
  cp "$WASM_OUT" "$DIR/../packages/vocal-cues-web/wasm/vocal_cues_kernel.wasm"
  cp "$WASM_OUT" "$DIR/../packages/vocal-cues-edge/wasm/vocal_cues_kernel.wasm"
  echo "Built WASM-SIMD128: $WASM_OUT ($WASM_BYTES bytes / $(awk "BEGIN{printf \"%.2f\", $WASM_BYTES/1024}") KiB)"
else
  echo "WARN: LLVM clang with wasm32-simd128 support not found; skipped WASM build."
fi
