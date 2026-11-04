#!/bin/sh
# Configure (once) and build/run the CPU cache tests in build/cachetest.
set -e
cd /home/user/gufo-paged
RUN="podman run --rm -v /home/user/gufo-paged:/src:Z -v /home/user/gufo-fork/rocwmma:/usr/include/rocwmma:ro,Z -w /src gufo-fork-build"
if [ ! -f build/cachetest/build.ninja ]; then
  $RUN sh -c 'export CC=gcc-16 CXX=g++-16; cmake -S . -B build/cachetest -G Ninja -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTING=ON \
    -DCMAKE_HIP_COMPILER=/usr/bin/clang++-22 -DCMAKE_PREFIX_PATH=/usr
    cmake -S . -B build/cachetest -DCMAKE_EXE_LINKER_FLAGS='
fi
$RUN sh -c 'export CC=gcc-16 CXX=g++-16; cmake --build build/cachetest --parallel 12 --target cache_disk_publication_test cache_disk_test cache_streaming_test cache_tiered_test cache_disk_faults && cd build/cachetest && ctest -R "^cache_" --output-on-failure'
