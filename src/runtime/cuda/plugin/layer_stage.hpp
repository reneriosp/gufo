// CUDA layer stage (Track L): layers [a,b) of a qwen4exp model on an RTX 50 series card, built from the device kernels
// of the ROCm engine. ABI: include/gufo/cuda_layer_stage_abi.h. Plugin-internal entry used by plugin.cu.
#pragma once

#include <string>

#include "gufo/cuda_layer_stage_abi.h"

namespace gufo::cuda::plugin_internal {

// Creates the stage described by `config` (config->out_ops receives the operations table). On failure returns a status
// and fills `error`; never throws.
gufo_cuda_status CreateLayerStage(const void* config, void** out_stage, std::string* error);

// Fills a gufo_cuda_stage_memory_plan for `config` from the allocation code itself; touches no device.
gufo_cuda_status PlanLayerStage(const void* config, void* out_plan, std::string* error);

}  // namespace gufo::cuda::plugin_internal
