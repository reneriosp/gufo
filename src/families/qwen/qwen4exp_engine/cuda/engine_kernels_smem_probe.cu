// SPDX-License-Identifier: MIT
// Compile-only probe of the >48 KiB shared-memory mechanism (GUFO_SHARED_ARRAY / GUFO_DYN_SMEM):
// one kernel with 80 KiB and one with 40 KiB of "static" LDS, launched through hipLaunchKernelGGL.
#include "engine_cuda_prelude.h"

#include "src/families/qwen/hip_common/gufo_portable.hpp"

namespace {
template <int N>
__global__ void ProbeKernel(float* out) {
  GUFO_SHARED_ARRAY(float, buf, N);
  for (int i = threadIdx.x; i < N; i += blockDim.x) buf[i] = static_cast<float>(i);
  __syncthreads();
  static_assert(sizeof(buf) == N * sizeof(float));
  if (threadIdx.x == 0) out[blockIdx.x] = buf[N - 1 - blockIdx.x];
}
}  // namespace

void gufo_smem_probe_launch(float* out, void* stream) {
  constexpr int kBig = 20480;    // 80 KiB: dynamic
  constexpr int kSmall = 10240;  // 40 KiB: static
  hipLaunchKernelGGL((ProbeKernel<kBig>), dim3(4), dim3(256), GUFO_DYN_SMEM(kBig * sizeof(float)),
                     static_cast<hipStream_t>(stream), out);
  hipLaunchKernelGGL((ProbeKernel<kSmall>), dim3(4), dim3(256), GUFO_DYN_SMEM(kSmall * sizeof(float)),
                     static_cast<hipStream_t>(stream), out);
}
