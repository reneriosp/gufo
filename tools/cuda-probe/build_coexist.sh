#!/bin/sh
# usage: build_coexist.sh  (as user; builds coexist probe in the build image)
set -e
runuser -u user -- podman run --rm -v ./:/p:Z -v /usr/local/cuda-13.3:/usr/local/cuda-13.3:ro -w /p localhost/gufo-fork-build:rust sh -c '
clang++-22 -x hip --offload-arch=gfx1201 -O2 -c coexist_amd.hip.cpp -o amd.o &&
clang++-22 -x cuda --cuda-gpu-arch=sm_120 --cuda-path=/usr/local/cuda-13.3 -Wno-unknown-cuda-version -std=c++20 -O2 -c coexist_main.cu -o cu.o &&
clang++-22 amd.o cu.o -o coexist -L/usr/local/cuda-13.3/lib64 -lcudart_static -L/opt/rocm/lib -lamdhip64 -ldl -lpthread -lrt -Wl,-rpath,/opt/rocm/lib'
