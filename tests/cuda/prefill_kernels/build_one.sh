#!/bin/sh
# Compile one engine TU of the harness build with ptxas -v (resource usage), no GPU: build_one.sh TU [native=1|0] [extra clang flags]
# Output: out/one/TU.<mma>.log and .o
set -e
here=$(cd "$(dirname "$0")" && pwd); root=$(cd "$here/../../.." && pwd)
tu=$1; mma=${2:-1}; shift; shift || true
as_user() { if [ "$(id -un)" = user ]; then "$@"; else runuser -u user -- "$@"; fi; }
mkdir -p "$here/out/one"; chmod 777 "$here/out/one"
as_user podman run --rm --name cuda-agent-pa-build1 -v "$root":/src:Z -v "$here":/p:Z -v /usr/local/cuda-13.3:/usr/local/cuda-13.3:ro \
  -w /p localhost/gufo-fork-build:rust sh -c "
  S=/src/src; C=\$S/families/qwen/qwen4exp_engine/cuda; CUDA=/usr/local/cuda-13.3
  clang++-22 -x cuda --cuda-gpu-arch=sm_120 --cuda-path=\$CUDA -Wno-unknown-cuda-version -std=c++20 -O3 -ffp-contract=off \
    -fvisibility=hidden -Wno-unused-value -Wno-unused-command-line-argument -Wno-deprecated-declarations \
    -I\$S/runtime/cuda_compat -I\$C/compat -I/src/include -I/src -I\$CUDA/include/cccl -I\$C -DGUFO_CUDA_ENGINE=1 \
    -DGUFO_CUDA_NATIVE_MMA=$mma -Xcuda-ptxas -v $* -c \$C/engine_kernels_$tu.cu -o out/one/$tu.$mma.o > out/one/$tu.$mma.log 2>&1; echo done"
