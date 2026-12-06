// SPDX-License-Identifier: MIT
// Link check for the CUDA engine-kernel objects: provides the few host-side symbols that other
// libraries define in the real build and the ROCm-only wave64 unit, then links everything.
// Undefined references from the engine-kernel objects show up in out/link.log.
#include "engine_cuda_prelude.h"

#include <cstddef>

#include "src/families/qwen/qwen4exp_engine/rocm/kernels.hpp"

namespace gufo::core {
// Defined in gufo_core in the real build (host-only).
std::size_t QuantizedRowBytes(GgmlType, std::size_t) noexcept { return 0; }
}  // namespace gufo::core

namespace gufo::models::qwen4exp::rocm {
// w8a8_wave64.hip is ROCm-only (gfx11 wave64 WMMA); the CUDA W8A8Gemm never selects it.
hipError_t PrepareW8A8GemmWave64() { return hipErrorNotSupported; }
void W8A8GemmWave64(const void*, const void*, float*, std::size_t, std::size_t, std::size_t,
                    hipStream_t) {}
}  // namespace gufo::models::qwen4exp::rocm

extern void gufo_smem_probe_launch(float*, void*);
int main() { return 0; }
