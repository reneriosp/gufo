#!/bin/sh
# Configure (once) and build/run the scheduler unit test in build/schedtest (HIP toolchain, no GPU needed to run).
set -e
cd /home/user/gufo-paged
RUN="podman run --rm -v /home/user/gufo-paged:/src:Z -v /home/user/gufo-fork/rocwmma:/usr/include/rocwmma:ro,Z -w /src gufo-fork-build"
if [ ! -f build/schedtest/build.ninja ]; then
  $RUN sh -c 'export CC=gcc-16 CXX=g++-16; cmake -S . -B build/schedtest -G Ninja -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTING=ON \
    -DCMAKE_HIP_COMPILER=/usr/bin/clang++-22 -DCMAKE_PREFIX_PATH=/usr -DGUFO_ENABLE_NPU=ON -DGUFO_XRT_INCLUDE_DIR=/usr/include
    cmake -S . -B build/schedtest -DCMAKE_EXE_LINKER_FLAGS=-fuse-ld=lld-22'
fi
$RUN sh -c 'export CC=gcc-16 CXX=g++-16; cmake --build build/schedtest --parallel 12 --target text_generation_scheduler_test && ./build/schedtest/text_generation_scheduler_test; echo test_exit=$?'
