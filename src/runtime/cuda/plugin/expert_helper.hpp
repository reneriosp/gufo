// Plugin-internal: the CUDA expert helper (helper-device role of the expert split, decode route).
// Protocol: docs/internal/expert-mailbox-protocol.md. Not exported; plugin.cu wires it into gufo_cuda_plugin_v1.
#pragma once

#include <string>

#include "gufo/cuda_plugin_abi.h"

namespace gufo::cuda::plugin_internal {

// Implements gufo_cuda_plugin_v1::create_expert_helper. Never throws. On failure *error says why.
gufo_cuda_status CreateExpertHelper(const gufo_cuda_expert_helper_config* config, gufo_cuda_expert_helper** out_helper,
                                    const gufo_cuda_expert_helper_ops** out_ops, std::string* error);

}  // namespace gufo::cuda::plugin_internal
