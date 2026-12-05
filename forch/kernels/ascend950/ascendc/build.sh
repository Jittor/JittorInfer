#!/usr/bin/env bash
set -euo pipefail

if [ -z "${BASE_LIBS_PATH:-}" ]; then
    if [ -z "${ASCEND_HOME_PATH:-}" ]; then
        if [ -z "${ASCEND_AICPU_PATH:-}" ]; then
            echo "ERROR: ASCEND_HOME_PATH is not set. Source your CANN environment first." >&2
            exit 1
        else
            export ASCEND_HOME_PATH="$ASCEND_AICPU_PATH"
        fi
    fi
else
    export ASCEND_HOME_PATH="$BASE_LIBS_PATH"
fi

script_path="$(realpath "$(dirname "$0")")"
default_build_dir="$(realpath -m "${script_path}/../../../build/kernels/ascend950/ascendc")"
BUILD_DIR="${BUILD_DIR:-${default_build_dir}}"
NPROC="${NPROC:-$(nproc)}"

echo "using ASCEND_HOME_PATH: ${ASCEND_HOME_PATH}"
echo "using BUILD_DIR:        ${BUILD_DIR}"

rm -rf "${BUILD_DIR}"
mkdir -p "${BUILD_DIR}"

# Run from BUILD_DIR so CANN's generated kernel_meta/ stays out of the source tree.
cd "${BUILD_DIR}"

cmake -S "${script_path}" -B "${BUILD_DIR}" \
    -DCMAKE_BUILD_TYPE=Release \
    -DENABLE_SOURCE_PACKAGE=True \
    -DENABLE_BINARY_PACKAGE=True \
    -DASCEND_COMPUTE_UNIT=ascend950 \
    -DENABLE_TEST=False \
    -Dvendor_name=jittor950 \
    -DASCEND_CANN_PACKAGE_PATH="${ASCEND_HOME_PATH}" \
    -DASCEND_PYTHON_EXECUTABLE=python3 \
    -DCMAKE_INSTALL_PREFIX="${BUILD_DIR}" \
    -DENABLE_CROSS_COMPILE=False \
    -DASCEND_PACK_SHARED_LIBRARY=False

cmake --build "${BUILD_DIR}" --target binary package -j"${NPROC}"
