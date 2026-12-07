#!/bin/sh
# Builds the Qwen4 prefill-kernel harness against the engine CUDA kernels twice (emulated gfx11 WMMA = oracle, and
# native mma.sync), runs both on the RTX GPU and compares outputs. Needs the RTX GPU, podman, the build image.
#   run.sh [--regen] [--native-only] [bench args: --cases a,b --tokens N --iters N]
# env: NATIVE=0 builds the "native" binary with the emulation too (sanity), JOBS=n.
set -e
here=$(cd "$(dirname "$0")" && pwd)
root=$(cd "$here/../../.." && pwd)
as_user() { if [ "$(id -un)" = user ]; then "$@"; else runuser -u user -- "$@"; fi; }
REGEN=0; NATIVE_ONLY=0; ARGS=""
for a in "$@"; do case "$a" in --regen) REGEN=1;; --native-only) NATIVE_ONLY=1;; *) ARGS="$ARGS $a";; esac; done
mkdir -p "$here/out"; chmod 777 "$here/out"
free=$(nvidia-smi --query-gpu=memory.used,memory.total --format=csv,noheader,nounits | head -1)
echo "GPU memory used/total MiB: $free"
as_user podman run --rm --name cuda-agent-pa-build -v "$root":/src:Z -v "$here":/p:Z \
  -v /usr/local/cuda-13.3:/usr/local/cuda-13.3:ro -e JOBS="${JOBS:-6}" -e NATIVE_ONLY=$NATIVE_ONLY \
  -w /p localhost/gufo-fork-build:rust sh -c '
  set -e
  S=/src/src; C=$S/families/qwen/qwen4exp_engine/cuda; CUDA=/usr/local/cuda-13.3
  BASE="-x cuda --cuda-gpu-arch=sm_120 --cuda-path=$CUDA -Wno-unknown-cuda-version -std=c++20 -O3 -ffp-contract=off \
    -fvisibility=hidden -Wno-unused-value -Wno-unused-command-line-argument -Wno-deprecated-declarations \
    -I$S/runtime/cuda_compat -I$C/compat -I/src/include -I/src -I$CUDA/include/cccl -I$C -DGUFO_CUDA_ENGINE=1"
  build() { v=$1; mma=$2; mkdir -p /p/out/$v
    for tu in core gemm gdn attention moe draft; do
      ( [ /p/out/$v/$tu.o -nt $C/engine_kernels_$tu.cu ] && [ -z "$FORCE" ] && \
          [ -z "$(find /src/src/families/qwen /src/include -newer /p/out/$v/$tu.o \( -name "*.cpp" -o -name "*.hpp" -o -name "*.h" -o -name "*.cu" \) 2>/dev/null | head -1)" ] ) || \
        { clang++-22 $BASE -DGUFO_CUDA_NATIVE_MMA=$mma -c $C/engine_kernels_$tu.cu -o /p/out/$v/$tu.o > /p/out/$v/$tu.log 2>&1 || { echo "FAIL $v $tu (out/$v/$tu.log)"; tail -30 /p/out/$v/$tu.log; exit 1; }; } &
      while [ $(jobs -p | wc -l) -ge ${JOBS:-6} ]; do sleep 1; done
    done
    wait
    clang++-22 $BASE -DGUFO_CUDA_NATIVE_MMA=$mma -c /p/bench.cu -o /p/out/$v/bench.o > /p/out/$v/bench.log 2>&1 || { echo "FAIL $v bench"; tail -30 /p/out/$v/bench.log; exit 1; }
    clang++-22 /p/out/$v/*.o -o /p/out/bench_$v --cuda-path=$CUDA -L$CUDA/lib64 -lcudart_static -ldl -lpthread -lrt > /p/out/$v/link.log 2>&1 || { echo "LINK FAIL $v"; tail -30 /p/out/$v/link.log; exit 1; }
    echo "built $v"; }
  [ "$NATIVE_ONLY" = 1 ] || build emul 0 &
  build native 1
  wait'
RUN="as_user podman run --rm --name cuda-agent-pa-run --device /dev/nvidia0 --device /dev/nvidiactl \
  --device /dev/nvidia-uvm --device /dev/nvidia-uvm-tools \
  -v /usr/lib/x86_64-linux-gnu/libcuda.so.615.71.09:/usr/lib/x86_64-linux-gnu/libcuda.so.1:ro \
  -v $here:/p:Z -w /p localhost/gufo-fork-build:rust"
if [ "$NATIVE_ONLY" = 0 ] && { [ "$REGEN" = 1 ] || [ ! -d "$here/out/ref" ] || [ -n "$ARGS" ]; }; then
  mkdir -p "$here/out/ref"; chmod 777 "$here/out/ref"
  echo "== emulated (oracle) =="
  $RUN ./out/bench_emul --dump out/ref $ARGS || true
fi
echo "== native, compared with the oracle =="
$RUN ./out/bench_native --ref out/ref $ARGS
