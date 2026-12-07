// Layer budget calculator for a GPU that holds a contiguous range of layers (the CUDA layer stage, or any stage whose
// memory must be planned before anything is allocated). Pure host code, no GPU access: the caller passes the free
// VRAM it measured. All sizes are bytes; all sums saturate instead of overflowing.
#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace gufo::cuda {

enum class LayerKind : uint8_t {
  kLinear,     // recurrent / linear-attention layer: state per session (conv + recurrent), no KV cache
  kAttention,  // full attention layer: also a KV cache that grows with the context
};

// Which range to compute.
enum class RangeMode : uint8_t {
  kAuto,       // largest range counted back from the end of the model: [a, layer_count) with the smallest a that fits
  kFromStart,  // largest range starting at `first`: [first, b)
  kFixed,      // exactly [first, last): only checks that it fits
};

struct BudgetInput {
  // Free VRAM on the device right now (cudaMemGetInfo), before the plugin allocates anything of its own.
  uint64_t free_vram_bytes = 0;
  // Kept free for the driver, other processes, fragmentation and the display/compositor. Never planned into.
  uint64_t margin_bytes = 1ull << 30;
  // 0 = off. Otherwise the stage's device memory is two regions (weights + scratch; session state + KV), each one cudaMalloc
  // the driver rounds up to this many bytes, and the total counts the rounded sizes.
  uint64_t alloc_granularity = 0;
  // CUDA context, cuBLAS-free kernels' modules, cudart pools, graph memory: a one-time cost per process on this device.
  uint64_t context_overhead_bytes = 600ull << 20;
  // Per layer, size of its weights as uploaded (all experts, norms, projections).
  std::vector<uint64_t> layer_weight_bytes;
  // Per layer, its kind. Must have the same length as layer_weight_bytes.
  std::vector<LayerKind> layer_kind;
  // Per layer, per session: state that exists regardless of context length (GDN conv + recurrent state, and the
  // rollback copies for speculative decoding if the caller wants them counted). Empty = zero for all layers.
  std::vector<uint64_t> layer_state_bytes_per_session;
  // KV bytes for ONE token in ONE attention layer (K and V, all KV heads, in the stored precision).
  uint64_t kv_bytes_per_token_per_attention_layer = 0;
  // Longest context any session may reach on this device; KV is reserved for it up front, per session.
  uint64_t max_context_tokens = 0;
  // Sessions decoding at once; each has its own state and its own KV.
  uint32_t sessions = 1;
  // Activation scratch, staging buffers, logits-free working memory of the stage (largest pass size dependent).
  uint64_t scratch_bytes = 0;

  RangeMode mode = RangeMode::kAuto;
  uint32_t first = 0;  // kFromStart, kFixed: first layer
  uint32_t last = 0;   // kFixed: one past the last layer
};

struct BudgetBreakdown {
  uint64_t weights = 0;           // sum of layer_weight_bytes over the range
  uint64_t session_state = 0;     // sessions x sum of per-layer state
  uint64_t kv_cache = 0;          // sessions x max_context_tokens x kv_per_token x attention layers in the range
  uint64_t scratch = 0;
  uint64_t context_overhead = 0;
  uint64_t margin = 0;
  uint64_t rounding = 0;          // what alloc_granularity adds to the two regions
  uint64_t total = 0;             // everything above; must be <= free_vram_bytes
  uint32_t attention_layers = 0;
};

struct BudgetResult {
  bool ok = false;
  uint32_t first = 0;             // the range is [first, last); empty (first == last) when !ok
  uint32_t last = 0;
  uint32_t layer_count() const { return last - first; }
  BudgetBreakdown bytes;
  uint64_t headroom_bytes = 0;    // free_vram_bytes - bytes.total when ok
  std::string reason;             // why nothing fits (or why the input is invalid); empty when ok
};

// Computes the range. Costs are non-negative, so a range that fits stays fitting when shortened; the answer is the
// longest fitting range for the mode. A request with zero layers fitting returns ok == false with a reason that names
// the first term that makes it impossible. Invalid input (mismatched vector lengths, bad range) also returns
// ok == false with a reason.
BudgetResult ComputeLayerBudget(const BudgetInput& input);

// Cost of exactly [first, last) with the input's fixed terms; ignores `mode`. Exposed for tests and planners.
BudgetBreakdown CostOfRange(const BudgetInput& input, uint32_t first, uint32_t last);

}  // namespace gufo::cuda
