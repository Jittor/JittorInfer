#!/usr/bin/env bash
set -euo pipefail

FORCH_ROOT="$(realpath "$(dirname "$0")/..")"

ARCH="${ARCH:-ascend950}"
FRONTEND="${FRONTEND:-ascendc}"
BUILD_DIR="${BUILD_DIR:-${FORCH_ROOT}/build}"
NPROC="${NPROC:-$(nproc)}"
DO_INSTALL=0
CLEAN_CACHE=0

usage() {
  cat <<EOF
Usage: bash script/build-kernels.sh [options]

Build (and optionally install) custom NPU operator packages under forch/kernels/<arch>/<frontend>/.

Options:
  --arch <name>       Target NPU architecture directory (default: ascend950)
  --frontend <name>   Kernel frontend directory (default: ascendc)
  --build-dir <dir>   Forch CMake build directory (default: <forch>/build; parent repo uses ../build/forch)
  --install           Install the built custom OPP .run package into CANN
  --clean-cache       Purge GE compiled kernel cache for this vendor's custom ops
  -h, --help          Show this help message

Environment:
  NPROC               Parallel build jobs (default: \$(nproc))
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --arch)
      ARCH="$2"
      shift 2
      ;;
    --frontend)
      FRONTEND="$2"
      shift 2
      ;;
    --build-dir)
      BUILD_DIR="$2"
      shift 2
      ;;
    --install)
      DO_INSTALL=1
      shift
      ;;
    --clean-cache)
      CLEAN_CACHE=1
      shift
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      echo "Unknown option: $1" >&2
      usage >&2
      exit 1
      ;;
  esac
done

KERNEL_SRC="${FORCH_ROOT}/kernels/${ARCH}/${FRONTEND}"
KERNEL_BUILD="$(realpath -m "${BUILD_DIR}/kernels/${ARCH}/${FRONTEND}")"

if [[ ! -x "${KERNEL_SRC}/build.sh" ]]; then
  echo "ERROR: Build script not found or not executable: ${KERNEL_SRC}/build.sh" >&2
  exit 1
fi

BUILD_DIR="${KERNEL_BUILD}" NPROC="${NPROC}" bash "${KERNEL_SRC}/build.sh"

if [[ "${DO_INSTALL}" -eq 1 ]]; then
  RUN_PKG="$(find "${KERNEL_BUILD}" -maxdepth 1 -name 'custom_opp_*.run' | head -n 1)"
  if [[ -z "${RUN_PKG}" ]]; then
    echo "ERROR: No custom_opp_*.run package found in ${KERNEL_BUILD}" >&2
    exit 1
  fi
  echo "Installing custom OPP package: ${RUN_PKG}"
  bash "${RUN_PKG}"
fi

if [[ "${CLEAN_CACHE}" -eq 1 ]]; then
  CACHE_ROOT="${HOME}/atc_data/kernel_cache"
  if [[ -d "${CACHE_ROOT}" ]]; then
    echo "Purging GE custom kernel cache under ${CACHE_ROOT}..."
    for host_cpp in "${KERNEL_SRC}"/op_host/*.cpp; do
      [[ -e "${host_cpp}" ]] || continue
      op_stem="$(basename "${host_cpp}" .cpp | tr -d '_')"
      find "${CACHE_ROOT}" -maxdepth 2 -type f -iname "te_*${op_stem}*" -delete
    done
  fi
fi
