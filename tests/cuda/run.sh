#!/bin/sh
# Builds and runs the CUDA WMMA emulation test (needs the RTX GPU, podman, build image).
# Run as root or as user; podman is invoked as user. Exit code is the test's.
set -e
here=$(cd "$(dirname "$0")" && pwd)
root=$(cd "$here/../.." && pwd)
as_user() { if [ "$(id -un)" = user ]; then "$@"; else runuser -u user -- "$@"; fi; }
cd "$here"
as_user podman run --rm --name cuda-agent-a-build -v "$here":/p:Z \
  -v /usr/local/cuda-13.3:/usr/local/cuda-13.3:ro -v "$root":/src:ro,Z -w /p localhost/gufo-fork-build:rust \
  clang++-22 -x cuda --cuda-gpu-arch=sm_120 --cuda-path=/usr/local/cuda-13.3 -Wno-unknown-cuda-version \
  -std=c++20 -O2 -ffp-contract=off -I/src/src/runtime/cuda_compat -I/src/include \
  wmma_emulation_test.cu -o wmma_emulation_test -L/usr/local/cuda-13.3/lib64 -lcudart_static -ldl -lpthread -lrt
as_user podman run --rm --name cuda-agent-a-run --device /dev/nvidia0 --device /dev/nvidiactl \
  --device /dev/nvidia-uvm --device /dev/nvidia-uvm-tools \
  -v /usr/lib/x86_64-linux-gnu/libcuda.so.615.71.09:/usr/lib/x86_64-linux-gnu/libcuda.so.1:ro \
  -v "$here":/p:Z -w /p localhost/gufo-fork-build:rust ./wmma_emulation_test
