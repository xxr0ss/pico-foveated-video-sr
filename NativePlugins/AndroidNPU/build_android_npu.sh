#!/usr/bin/env bash
set -euo pipefail

NDK_ROOT="${ANDROID_NDK_ROOT:-${ANDROID_NDK_HOME:-}}"
API_LEVEL="${API_LEVEL:-31}"

if [[ -z "${NDK_ROOT}" || ! -d "${NDK_ROOT}" ]]; then
  echo "Error: Set ANDROID_NDK_ROOT or ANDROID_NDK_HOME to your Android NDK directory." >&2
  exit 1
fi

HOST_OS="$(uname -s | tr '[:upper:]' '[:lower:]')"
case "${HOST_OS}" in
  linux*)  HOST_TAG="linux-x86_64" ;;
  darwin*) HOST_TAG="darwin-x86_64" ;;
  *)       echo "Unsupported host OS: ${HOST_OS}" >&2; exit 1 ;;
esac

CLANG="${NDK_ROOT}/toolchains/llvm/prebuilt/${HOST_TAG}/bin/aarch64-linux-android${API_LEVEL}-clang"
if [[ ! -x "${CLANG}" ]]; then
  echo "Error: NDK clang not found at ${CLANG}" >&2
  exit 1
fi

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
SRC="${SCRIPT_DIR}/pico_npu_fast.c"
OUT_SO="${1:-${REPO_ROOT}/Assets/Plugins/Android/libs/arm64-v8a/libPicoNpuFast.so}"

mkdir -p "$(dirname "${OUT_SO}")"
"${CLANG}" -O3 -fPIC -shared -march=armv8-a+simd -Wall "${SRC}" -lm -o "${OUT_SO}"
echo "Built: ${OUT_SO}"
