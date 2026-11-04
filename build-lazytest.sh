#!/bin/sh
# Build and run the LazyBuffer GPU tests in build/schedtest (HIP toolchain). Needs the GPU, so keep other GPU jobs off.
set -e
cd /home/user/gufo-paged
RUN="podman run --rm --device /dev/kfd --device /dev/dri --group-add keep-groups -v /home/user/gufo-paged:/src:Z -v /home/user/gufo-fork/rocwmma:/usr/include/rocwmma:ro,Z -w /src gufo-fork-build"
$RUN sh -c 'export CC=gcc-16 CXX=g++-16; cmake --build build/schedtest --parallel 12 --target lazy_buffer_test && cd build/schedtest && ctest -R "^lazy_buffer" --output-on-failure'
