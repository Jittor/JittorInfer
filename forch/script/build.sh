#!/usr/bin/env bash
set -euo pipefail

cmake -S . -B build -DCMAKE_BUILD_TYPE=Debug \
  -DFORCH_ES_ROOT="${FORCH_ES_ROOT:-$PWD/build/es}"

cmake --build build -j
