// SPDX-License-Identifier: MIT
// CUDA (sm_120) build of the qwen4exp quantized tier: the decode (vector) paths only.
// One translation unit that includes the tier's sources the way the HIP adapter links them.
// Compile with: clang++ -x cuda --cuda-gpu-arch=sm_120 -I src/runtime/cuda_compat -I include
//   -I src/families/qwen/qwen4exp_mmq -fvisibility=hidden (see tests/cuda/mmq/run.sh).
// See VENDOR.md, "CUDA build".
#include <hip/hip_runtime.h>  // the CUDA shim; defines GUFO_CUDA

#include "qwen4exp_mmq_cuda.h"  // renames symbols and the namespace; default-visibility declarations

#include "../qwen4exp_ggml_stubs.hip.cpp"
#include "../quantize.hip.cpp"
#include "../mmvq.hip.cpp"
#include "../moe_wave32.hip.cpp"
#include "../qwen4exp_mmq.hip.cpp"
