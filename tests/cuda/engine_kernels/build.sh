#!/bin/sh
# Compile-only check: the ROCm engine's device kernels as CUDA (sm_120) translation units under the
# HIP->CUDA shim, then link them with link_check.cu (references every launcher in kernels.hpp that
# has a CUDA implementation) to find undefined ones. No GPU is used.
#   build.sh [tu ...]      default: all TUs; output in tests/cuda/engine_kernels/out/
#   env: PTXAS=0 skips -Xcuda-ptxas -v (only front end + PTX), JOBS=n
set -e
here=$(cd "$(dirname "$0")" && pwd)
root=$(cd "$here/../../.." && pwd)
as_user() { if [ "$(id -un)" = user ]; then "$@"; else runuser -u user -- "$@"; fi; }
mkdir -p "$here/out"; chmod 777 "$here/out"
TUS=${*:-"core gemm gdn attention moe draft ops_qwen4 ops_flashnext smem_probe link_check"}
as_user podman run --rm --name cuda-agent-g0-build -v "$root":/src:Z \
  -v /usr/local/cuda-13.3:/usr/local/cuda-13.3:ro -w /src/tests/cuda/engine_kernels \
  -e TUS="$TUS" -e PTXAS="${PTXAS:-1}" -e JOBS="${JOBS:-6}" \
  localhost/gufo-fork-build:rust sh -c '
  set -e
  S=/src/src; C=$S/families/qwen/qwen4exp_engine/cuda
  CUDA=/usr/local/cuda-13.3
  FLAGS="-x cuda --cuda-gpu-arch=sm_120 --cuda-path=$CUDA -Wno-unknown-cuda-version -std=c++20 -O3 -ffp-contract=off \
    -fvisibility=hidden -Wno-unused-value -Wno-unused-command-line-argument -Wno-deprecated-declarations \
    -I$S/runtime/cuda_compat -I$C/compat -I/src/include -I/src -I$CUDA/include/cccl -I$C -DGUFO_CUDA_ENGINE=1"
  [ "$PTXAS" = 1 ] && FLAGS="$FLAGS -Xcuda-ptxas -v"
  cd /src/tests/cuda/engine_kernels/out
  rc=0
  for tu in $TUS; do
    src=$C/engine_kernels_$tu.cu; [ $tu = link_check ] && src=/src/tests/cuda/engine_kernels/link_check.cu
    ( clang++-22 $FLAGS -c $src -o $tu.o > $tu.log 2>&1 && echo "OK   $tu" || echo "FAIL $tu" ) &
    while [ $(jobs -p | wc -l) -ge $JOBS ]; do sleep 1; done
  done
  wait
  objs=""; for tu in $TUS; do [ -f $tu.o ] && objs="$objs $tu.o"; done
  echo "objects:$objs"
  for tu in $TUS; do [ -f $tu.o ] && llvm-nm-22 -C --defined-only $tu.o > nm_$tu.txt 2>/dev/null || true; done
  if [ -f link_check.o ]; then
    clang++-22 $objs -o link_check --cuda-path=$CUDA -L$CUDA/lib64 -lcudart_static -ldl -lpthread -lrt > link.log 2>&1 && echo "LINK OK" || { echo "LINK FAIL (see out/link.log)"; }
  fi
'
