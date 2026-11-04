#!/bin/sh
# Configure (once) and build the paged-KV tree in build/paged.
set -e
cd /home/user/gufo-paged
RUN="podman run --rm -v /home/user/gufo-paged:/src:Z -v /home/user/gufo-fork/rocwmma:/usr/include/rocwmma:ro,Z -w /src gufo-fork-build"
if [ ! -f build/paged/build.ninja ]; then
  $RUN sh -c 'export CC=gcc-16 CXX=g++-16; cmake -S . -B build/paged -G Ninja -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_HIP_COMPILER=/usr/bin/clang++-22 -DCMAKE_PREFIX_PATH=/usr -DGUFO_ENABLE_NPU=ON \
    -DGUFO_XRT_INCLUDE_DIR=/usr/include
    # gcc-16 rejects -fuse-ld=lld-22 in its compiler test, so add it afterwards
    cmake -S . -B build/paged -DCMAKE_EXE_LINKER_FLAGS=-fuse-ld=lld-22'
fi
$RUN sh -c 'export CC=gcc-16 CXX=g++-16; cmake --build build/paged --parallel 12 --target gufo'
