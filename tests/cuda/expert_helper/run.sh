#!/bin/sh
# Builds libgufo_cuda.so (plugin + expert helper + CUDA quantized tier) with clang-CUDA in the build image and runs the
# expert helper GPU test (tests/runtime/cuda/cuda_expert_helper_test.cpp). Needs the RTX GPU and podman.
# Run as root or as user; podman runs as user. Exit code is the test's (77 = no device). Extra args go to the test.
# GUFO_CUDA_HELPER_GRAPHS=1 in the environment runs the helper with CUDA graphs.
set -e
here=$(cd "$(dirname "$0")" && pwd)
root=$(cd "$here/../../.." && pwd)
out=${OUT_DIR:-$root/build/cuda-c}
as_user() { if [ "$(id -un)" = user ]; then "$@"; else runuser -u user -- "$@"; fi; }
mkdir -p "$out"; chown user:user "$out" 2>/dev/null || true
tier=/src/src/families/qwen/qwen4exp_mmq
as_user podman run --rm --name cuda-agent-c-build -v "$out":/o:Z \
  -v /usr/local/cuda-13.3:/usr/local/cuda-13.3:ro -v "$root":/src:ro,Z -w /o localhost/gufo-fork-build:rust sh -c "
  set -e
  CU='-x cuda --cuda-gpu-arch=sm_120 --cuda-path=/usr/local/cuda-13.3 -Wno-unknown-cuda-version -std=c++20 -O3 -ffp-contract=off -fPIC -fvisibility=hidden -Wno-unused-value -Wno-unused-command-line-argument -I/src/src/runtime/cuda_compat -I/src/include -I$tier -I$tier/cuda -I/src'
  clang++-22 \$CU -c /src/src/families/qwen/qwen4exp_mmq/cuda/qwen4exp_mmq_cuda.cu -o mmq.o &
  clang++-22 \$CU -c /src/src/runtime/cuda/plugin/plugin.cu -o plugin.o &
  clang++-22 \$CU -c /src/src/runtime/cuda/plugin/expert_helper.cu -o expert_helper.o &
  wait
  clang++-22 -shared mmq.o plugin.o expert_helper.o -o libgufo_cuda.so --cuda-path=/usr/local/cuda-13.3 \
    -L/usr/local/cuda-13.3/lib64 -lcudart_static -ldl -lpthread -lrt -Wl,--exclude-libs,ALL -Wl,--version-script=/src/src/runtime/cuda/plugin/plugin.map
  clang++-22 -std=c++20 -O2 -I/src -I/src/include /src/tests/runtime/cuda/cuda_expert_helper_test.cpp -o cuda_expert_helper_test -ldl -lpthread
  nm -D --defined-only libgufo_cuda.so | grep -v ' [wWvV] ' | grep -c gufo_cuda_plugin_entry_v1 | sed 's/^/exported entry symbols: /'
  echo \"all defined dynamic symbols:\"; nm -D --defined-only libgufo_cuda.so | grep -E ' [TDBR] ' | sed 's/^/  /'"
as_user podman run --rm --name cuda-agent-c-run --device /dev/nvidia0 --device /dev/nvidiactl \
  --device /dev/nvidia-uvm --device /dev/nvidia-uvm-tools \
  -v /usr/lib/x86_64-linux-gnu/libcuda.so.615.71.09:/usr/lib/x86_64-linux-gnu/libcuda.so.1:ro \
  -e GUFO_CUDA_HELPER_GRAPHS -e VERBOSE -e PERTURB -e PLUGIN_PATH=/o/libgufo_cuda.so \
  -v "$out":/o:Z -w /o localhost/gufo-fork-build:rust ./cuda_expert_helper_test "$@"
