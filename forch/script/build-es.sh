#!/usr/bin/env bash
set -euo pipefail

if (( $# > 1 )); then
  echo "Usage: $0 [install-prefix]" >&2
  exit 2
fi

repo_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
build_dir=${FORCH_ES_BUILD_DIR:-"$repo_dir/build/es-build"}
prefix=${1:-"$repo_dir/build/es"}

cmake -S "$repo_dir/cmake/es" -B "$build_dir" -DCMAKE_BUILD_TYPE=Release
cmake --build "$build_dir" --target build_es_all -j
cmake --install "$build_dir" --prefix "$prefix"
