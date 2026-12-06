#!/bin/sh
# Builds and runs the CUDA quantized-tier decode test (needs the RTX GPU, podman, build image).
# Run as root or as user; podman is invoked as user. Exit code is the test's. `run.sh --bench` only times.
set -e
here=$(cd "$(dirname "$0")" && pwd)
root=$(cd "$here/../../.." && pwd)
as_user() { if [ "$(id -un)" = user ]; then "$@"; else runuser -u user -- "$@"; fi; }
tier=/src/src/families/qwen/qwen4exp_mmq
cd "$here"
as_user podman run --rm --name cuda-agent-b-build -v "$here":/p:Z \
  -v /usr/local/cuda-13.3:/usr/local/cuda-13.3:ro -v "$root":/src:ro,Z -w /p localhost/gufo-fork-build:rust sh -c "
  set -e
  FLAGS='-x cuda --cuda-gpu-arch=sm_120 --cuda-path=/usr/local/cuda-13.3 -Wno-unknown-cuda-version -std=c++20 -O3 -ffp-contract=off -fvisibility=hidden -Wno-unused-value -Wno-unused-command-line-argument -I/src/src/runtime/cuda_compat -I/src/include -I$tier -I$tier/cuda -I/src'
  clang++-22 \$FLAGS -c $tier/cuda/qwen4exp_mmq_cuda.cu -o qwen4exp_mmq_cuda.o
  clang++-22 \$FLAGS -c mmq_decode_test.cu -o mmq_decode_test.o
  clang++-22 qwen4exp_mmq_cuda.o mmq_decode_test.o -o mmq_decode_test --cuda-path=/usr/local/cuda-13.3 \
    -L/usr/local/cuda-13.3/lib64 -lcudart_static -ldl -lpthread -lrt"
as_user podman run --rm --name cuda-agent-b-run --device /dev/nvidia0 --device /dev/nvidiactl \
  --device /dev/nvidia-uvm --device /dev/nvidia-uvm-tools \
  -v /usr/lib/x86_64-linux-gnu/libcuda.so.615.71.09:/usr/lib/x86_64-linux-gnu/libcuda.so.1:ro \
  -v "$here":/p:Z -w /p localhost/gufo-fork-build:rust ./mmq_decode_test "$@"
