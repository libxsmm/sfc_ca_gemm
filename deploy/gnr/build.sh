#!/bin/bash
# Build the patched LIBXSMM (aecc19604 + libxsmm_sfc_amx.patch) and sfc_ca_gemm with icx/icpx.
# Usage: deploy/gnr/build.sh           (from anywhere; works on the login node, no AMX needed to build)
# Env:   LIBXSMM_REPO   (default https://github.com/libxsmm/libxsmm.git)
#        LIBXSMM_COMMIT (default aecc19604, the commit the patch is made against)
#        ONEAPI_VARS    (default /opt/intel/oneapi/setvars.sh)
#        JOBS           (default 32)
set -eo pipefail
ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
cd "$ROOT"
LIBXSMM_REPO=${LIBXSMM_REPO:-https://github.com/libxsmm/libxsmm.git}
LIBXSMM_COMMIT=${LIBXSMM_COMMIT:-aecc19604}
ONEAPI_VARS=${ONEAPI_VARS:-/opt/intel/oneapi/setvars.sh}
JOBS=${JOBS:-32}
PATCH="$ROOT/libxsmm_sfc_amx.patch"

# shellcheck disable=SC1090
source "$ONEAPI_VARS" --force > /dev/null 2>&1
command -v icx > /dev/null || { echo "icx not found (ONEAPI_VARS=$ONEAPI_VARS)"; exit 1; }

if [[ ! -d libxsmm/.git ]]; then
  echo "== cloning LIBXSMM from $LIBXSMM_REPO"
  git clone -q "$LIBXSMM_REPO" libxsmm
fi
cd libxsmm
if git apply --reverse --check "$PATCH" 2> /dev/null; then
  echo "== libxsmm_sfc_amx.patch already applied ($(git log -1 --format=%h))"
else
  if ! git diff --quiet; then
    echo "libxsmm/ has local changes that are not libxsmm_sfc_amx.patch; clean it (git -C libxsmm checkout .) or remove it"
    exit 1
  fi
  git checkout -q "$LIBXSMM_COMMIT" 2> /dev/null || { git fetch -q origin && git checkout -q "$LIBXSMM_COMMIT"; }
  git apply "$PATCH"
  echo "== applied libxsmm_sfc_amx.patch on $(git log -1 --format='%h %s')"
fi
echo "== building LIBXSMM (log: libxsmm_build.log)"
# The harmless "150000<=: syntax error" line in the log comes from the LIBXSMM makefile, not from the build.
make CC=icx CXX=icpx FC= -j"$JOBS" > "$ROOT/libxsmm_build.log" 2>&1 || { tail -20 "$ROOT/libxsmm_build.log"; exit 1; }
cd "$ROOT"
echo "== building sfc_ca_gemm"
SFC_CA_GEMM_COMPILER=icx make -B sfc_ca_gemm > sfc_ca_gemm_build.log 2>&1 || { grep -E "error" sfc_ca_gemm_build.log | head; exit 1; }
echo "== building brgemm_stream (BRGEMM microbenchmark)"
icpx -qopenmp -xgraniterapids -O2 -std=c++17 -Ilibxsmm/include brgemm_stream.cpp -Llibxsmm/lib -Wl,-rpath,./libxsmm/lib -lxsmm -lpthread -ldl -o brgemm_stream
echo "== done: run from $ROOT (the binaries find libxsmm via the relative rpath ./libxsmm/lib)"
