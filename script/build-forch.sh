#!/usr/bin/env bash
set -eou pipefail

cd "$(dirname "$0")"/..

BUILD_DIR=${BUILD_DIR:-build}
FORCH_BUILD_DIR=${BUILD_DIR}/forch
FORCH_ES_ROOT=${BUILD_DIR}/es
FORCH_ES_BUILD_DIR=${BUILD_DIR}/es-build
CMAKE_BUILD_TYPE=${CMAKE_BUILD_TYPE:-Debug}
NPROC=${NPROC:-$(nproc)}

# An explicit prefix reuses bindings generated with the same CANN toolkit.
if [ ! -f ${FORCH_ES_ROOT}/installed ]; then
  cmake -S forch/cmake/es -B ${FORCH_ES_BUILD_DIR} \
    -DCMAKE_BUILD_TYPE=${CMAKE_BUILD_TYPE}
  cmake --build ${FORCH_ES_BUILD_DIR} --target build_es_all -j${NPROC}
  cmake --install ${FORCH_ES_BUILD_DIR} --prefix ${FORCH_ES_ROOT}
  touch ${FORCH_ES_ROOT}/installed
fi

# Pass the prefix on every configure, including builds with an existing cache.
cmake -S forch -B ${FORCH_BUILD_DIR} \
  -DCMAKE_BUILD_TYPE=${CMAKE_BUILD_TYPE} \
  -DFORCH_ES_ROOT=${FORCH_ES_ROOT}

cmake --build ${FORCH_BUILD_DIR} -j${NPROC}
cmake --install ${FORCH_BUILD_DIR} --prefix ${FORCH_BUILD_DIR}/install
