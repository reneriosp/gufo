#include "src/runtime/cuda/budget.hpp"

#include <limits>

namespace gufo::cuda {
namespace {

constexpr uint64_t kMax = std::numeric_limits<uint64_t>::max();

uint64_t SatAdd(uint64_t a, uint64_t b) { return a > kMax - b ? kMax : a + b; }
uint64_t SatMul(uint64_t a, uint64_t b) { return (a != 0 && b > kMax / a) ? kMax : a * b; }

std::string Mib(uint64_t bytes) { return std::to_string(bytes >> 20) + " MiB"; }

uint64_t StateOf(const BudgetInput& in, uint32_t layer) {
  return layer < in.layer_state_bytes_per_session.size() ? in.layer_state_bytes_per_session[layer] : 0;
}

BudgetResult Fail(const BudgetInput& in, uint32_t first, std::string reason) {
  BudgetResult r;
  r.ok = false;
  r.first = r.last = first;
  r.bytes = CostOfRange(in, first, first);
  r.reason = std::move(reason);
  return r;
}

}  // namespace

BudgetBreakdown CostOfRange(const BudgetInput& in, uint32_t first, uint32_t last) {
  BudgetBreakdown b;
  const uint32_t n = static_cast<uint32_t>(in.layer_weight_bytes.size());
  if (last > n) last = n;
  uint64_t state = 0;
  for (uint32_t i = first; i < last; ++i) {
    b.weights = SatAdd(b.weights, in.layer_weight_bytes[i]);
    state = SatAdd(state, StateOf(in, i));
    if (i < in.layer_kind.size() && in.layer_kind[i] == LayerKind::kAttention) ++b.attention_layers;
  }
  b.session_state = SatMul(state, in.sessions);
  b.kv_cache = SatMul(SatMul(SatMul(in.kv_bytes_per_token_per_attention_layer, in.max_context_tokens), b.attention_layers),
                      in.sessions);
  b.scratch = in.scratch_bytes;
  b.context_overhead = in.context_overhead_bytes;
  b.margin = in.margin_bytes;
  if (in.alloc_granularity != 0) {
    const auto round_up = [&](uint64_t v) {
      const uint64_t g = in.alloc_granularity;
      return v > kMax - g ? kMax : (v + g - 1) / g * g;
    };
    const uint64_t region_a = SatAdd(b.weights, b.scratch);
    const uint64_t region_b = SatAdd(b.session_state, b.kv_cache);
    b.rounding = (round_up(region_a) - region_a) + (round_up(region_b) - region_b);
  }
  b.total = SatAdd(SatAdd(SatAdd(SatAdd(b.weights, b.session_state), SatAdd(b.kv_cache, b.scratch)),
                          SatAdd(b.context_overhead, b.margin)),
                   b.rounding);
  return b;
}

BudgetResult ComputeLayerBudget(const BudgetInput& in) {
  const uint32_t n = static_cast<uint32_t>(in.layer_weight_bytes.size());
  if (in.layer_kind.size() != n) return Fail(in, 0, "invalid input: layer_kind has " + std::to_string(in.layer_kind.size()) + " entries, layer_weight_bytes has " + std::to_string(n));
  if (!in.layer_state_bytes_per_session.empty() && in.layer_state_bytes_per_session.size() != n)
    return Fail(in, 0, "invalid input: layer_state_bytes_per_session must be empty or have one entry per layer");
  if (n == 0) return Fail(in, 0, "invalid input: the model has no layers");
  if (in.sessions == 0) return Fail(in, 0, "invalid input: sessions must be at least 1");

  // Fixed terms alone must fit, otherwise no layer can.
  const uint64_t fixed = SatAdd(SatAdd(in.margin_bytes, in.context_overhead_bytes), in.scratch_bytes);
  uint32_t lo = 0, hi = n;  // candidate start and end; narrowed by mode
  switch (in.mode) {
    case RangeMode::kAuto: break;
    case RangeMode::kFromStart:
      if (in.first >= n) return Fail(in, 0, "invalid request: first layer " + std::to_string(in.first) + " is past the last layer " + std::to_string(n - 1));
      lo = in.first;
      break;
    case RangeMode::kFixed:
      if (in.first >= in.last || in.last > n)
        return Fail(in, 0, "invalid request: range [" + std::to_string(in.first) + ", " + std::to_string(in.last) + ") is empty or outside 0.." + std::to_string(n));
      lo = in.first;
      hi = in.last;
      break;
  }
  if (fixed > in.free_vram_bytes)
    return Fail(in, lo, "nothing fits: margin (" + Mib(in.margin_bytes) + ") + context overhead (" + Mib(in.context_overhead_bytes) +
                            ") + scratch (" + Mib(in.scratch_bytes) + ") = " + Mib(fixed) + " already exceeds the free VRAM (" +
                            Mib(in.free_vram_bytes) + ")");

  auto fits = [&](uint32_t a, uint32_t b) { return CostOfRange(in, a, b).total <= in.free_vram_bytes; };

  uint32_t first = lo, last = lo;
  bool found = false;
  switch (in.mode) {
    case RangeMode::kFixed:
      if (fits(lo, hi)) { first = lo; last = hi; found = true; }
      break;
    case RangeMode::kFromStart:
      for (uint32_t b = n; b > lo; --b)
        if (fits(lo, b)) { first = lo; last = b; found = true; break; }
      break;
    case RangeMode::kAuto:
      for (uint32_t a = 0; a < n; ++a)
        if (fits(a, n)) { first = a; last = n; found = true; break; }
      break;
  }
  if (!found) {
    // Report the cost of the smallest candidate (one layer, or the requested range) so the user sees what is missing.
    uint32_t a = lo, b = lo + 1;
    if (in.mode == RangeMode::kFixed) b = hi;
    if (in.mode == RangeMode::kAuto) { a = n - 1; b = n; }
    const BudgetBreakdown c = CostOfRange(in, a, b);
    std::string why = in.mode == RangeMode::kFixed ? "requested range [" + std::to_string(a) + ", " + std::to_string(b) + ")"
                                                   : "even one layer (" + std::to_string(a) + ")";
    return Fail(in, lo, "nothing fits: " + why + " needs " + Mib(c.total) + " (weights " + Mib(c.weights) + ", session state " +
                            Mib(c.session_state) + ", KV " + Mib(c.kv_cache) + ", scratch " + Mib(c.scratch) + ", context " +
                            Mib(c.context_overhead) + ", margin " + Mib(c.margin) + ") but only " + Mib(in.free_vram_bytes) +
                            " is free");
  }
  BudgetResult r;
  r.ok = true;
  r.first = first;
  r.last = last;
  r.bytes = CostOfRange(in, first, last);
  r.headroom_bytes = in.free_vram_bytes - r.bytes.total;
  return r;
}

}  // namespace gufo::cuda
