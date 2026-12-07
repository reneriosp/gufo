#include <string>

#include "check.hpp"
#include "src/runtime/cuda/budget.hpp"

using namespace gufo::cuda;
constexpr uint64_t MiB = 1ull << 20, GiB = 1ull << 30;

// 8 layers, every 4th (index 3, 7) attention. 100 MiB of weights each, 10 MiB state per session on linear layers.
static BudgetInput Model() {
  BudgetInput in;
  for (int i = 0; i < 8; ++i) {
    in.layer_weight_bytes.push_back(100 * MiB);
    const bool attn = i % 4 == 3;
    in.layer_kind.push_back(attn ? LayerKind::kAttention : LayerKind::kLinear);
    in.layer_state_bytes_per_session.push_back(attn ? 0 : 10 * MiB);
  }
  in.margin_bytes = 0;
  in.context_overhead_bytes = 0;
  in.max_context_tokens = 0;
  return in;
}

int main() {
  // fits exactly: 8 x 100 MiB + 6 x 10 MiB state = 860 MiB
  {
    BudgetInput in = Model();
    in.free_vram_bytes = 860 * MiB;
    BudgetResult r = ComputeLayerBudget(in);
    CHECK(r.ok); CHECK(r.first == 0 && r.last == 8); CHECK(r.bytes.total == 860 * MiB); CHECK(r.headroom_bytes == 0);
    in.free_vram_bytes = 860 * MiB - 1;  // one byte short: drops layer 0 (linear: 110 MiB)
    r = ComputeLayerBudget(in);
    CHECK(r.ok); CHECK(r.first == 1 && r.last == 8); CHECK(r.bytes.weights == 700 * MiB); CHECK(r.bytes.session_state == 50 * MiB);
  }
  // margin and context overhead come off the top
  {
    BudgetInput in = Model();
    in.free_vram_bytes = 860 * MiB;
    in.margin_bytes = 1 * GiB;  // default-like
    BudgetResult r = ComputeLayerBudget(in);
    CHECK(!r.ok); CHECK(!r.reason.empty()); CHECK(r.layer_count() == 0);
    in.free_vram_bytes = 1 * GiB + 860 * MiB;
    in.context_overhead_bytes = 600 * MiB;
    r = ComputeLayerBudget(in);  // 1 GiB + 600 MiB taken: 1284 MiB... 1884 - 1624 = 260 MiB for layers: layer 7 (100) + 6 (110) = 210
    CHECK(r.ok); CHECK(r.first == 6 && r.last == 8); CHECK(r.bytes.margin == 1 * GiB); CHECK(r.bytes.context_overhead == 600 * MiB);
  }
  // long context shrinks the layer count: 1 MiB KV per token per attention layer x 64 tokens = 64 MiB per attention layer
  {
    BudgetInput in = Model();
    in.free_vram_bytes = 860 * MiB + 2 * 64 * MiB;
    in.kv_bytes_per_token_per_attention_layer = 1 * MiB;
    in.max_context_tokens = 64;
    BudgetResult r = ComputeLayerBudget(in);
    CHECK(r.ok); CHECK(r.first == 0); CHECK(r.bytes.kv_cache == 128 * MiB); CHECK(r.bytes.attention_layers == 2);
    in.max_context_tokens = 640;  // 640 MiB per attention layer
    r = ComputeLayerBudget(in);
    CHECK(r.ok); CHECK(r.first > 0); CHECK(r.layer_count() < 8);
    CHECK(r.bytes.total <= in.free_vram_bytes);
  }
  // sessions multiply state (and KV)
  {
    BudgetInput in = Model();
    in.free_vram_bytes = 10000 * MiB;
    in.sessions = 1;
    BudgetResult a = ComputeLayerBudget(in);
    in.sessions = 4;
    BudgetResult b = ComputeLayerBudget(in);
    CHECK(a.ok && b.ok);
    CHECK(b.bytes.session_state == 4 * a.bytes.session_state);
    in.kv_bytes_per_token_per_attention_layer = MiB; in.max_context_tokens = 10; in.sessions = 3;
    CHECK(CostOfRange(in, 0, 8).kv_cache == 3 * 2 * 10 * MiB);
  }
  // attention layers cost KV, linear ones do not: a range of only linear layers has no KV
  {
    BudgetInput in = Model();
    in.kv_bytes_per_token_per_attention_layer = MiB; in.max_context_tokens = 100;
    CHECK(CostOfRange(in, 0, 3).kv_cache == 0);
    CHECK(CostOfRange(in, 0, 4).kv_cache == 100 * MiB);
    CHECK(CostOfRange(in, 3, 8).attention_layers == 2);
  }
  // from-start mode and fixed mode
  {
    BudgetInput in = Model();
    in.free_vram_bytes = 330 * MiB;  // layers 2,3,4 = 110+100+110 = 320 MiB
    in.mode = RangeMode::kFromStart; in.first = 2;
    BudgetResult r = ComputeLayerBudget(in);
    CHECK(r.ok); CHECK(r.first == 2 && r.last == 5);
    in.mode = RangeMode::kFixed; in.first = 2; in.last = 5;
    r = ComputeLayerBudget(in);
    CHECK(r.ok); CHECK(r.first == 2 && r.last == 5);
    in.last = 6;  // + 110 MiB: no longer fits, fixed does not shrink
    r = ComputeLayerBudget(in);
    CHECK(!r.ok); CHECK(r.reason.find("requested range") != std::string::npos);
  }
  // impossible budgets give a reason
  {
    BudgetInput in = Model();
    in.free_vram_bytes = 50 * MiB;
    BudgetResult r = ComputeLayerBudget(in);
    CHECK(!r.ok); CHECK(r.reason.find("nothing fits") != std::string::npos); CHECK(r.layer_count() == 0);
    in.free_vram_bytes = 2 * GiB;
    in.scratch_bytes = 3 * GiB;  // fixed terms alone exceed the free memory
    r = ComputeLayerBudget(in);
    CHECK(!r.ok); CHECK(r.reason.find("exceeds the free VRAM") != std::string::npos);
    in = Model();  // mismatched vectors
    in.layer_kind.pop_back();
    r = ComputeLayerBudget(in);
    CHECK(!r.ok); CHECK(r.reason.find("invalid input") != std::string::npos);
    in = Model(); in.sessions = 0;
    CHECK(!ComputeLayerBudget(in).ok);
  }
  // defaults are 1 GiB margin and 600 MiB overhead; huge numbers saturate instead of wrapping
  {
    BudgetInput d;
    CHECK(d.margin_bytes == 1 * GiB); CHECK(d.context_overhead_bytes == 600 * MiB);
    BudgetInput in = Model();
    in.free_vram_bytes = 100 * GiB;
    in.kv_bytes_per_token_per_attention_layer = ~0ull / 2; in.max_context_tokens = ~0ull / 2;
    BudgetResult r = ComputeLayerBudget(in);
    CHECK(r.layer_count() == 4 || !r.ok || r.bytes.total <= in.free_vram_bytes);
    CHECK(CostOfRange(in, 0, 8).total == ~0ull);
  }
  // allocation granularity: the two regions (weights + scratch, state) are each rounded up to it
  {
    BudgetInput in = Model();
    in.alloc_granularity = 2 * MiB;
    in.scratch_bytes = 1 * MiB + 1;
    in.layer_weight_bytes[0] = 100 * MiB + 1;  // weights + scratch = 800 MiB + 2 + ... rounds up to 802 MiB
    in.free_vram_bytes = 2000 * MiB;
    BudgetResult r = ComputeLayerBudget(in);
    CHECK(r.ok);
    const uint64_t a = r.bytes.weights + r.bytes.scratch, b = r.bytes.session_state + r.bytes.kv_cache;
    CHECK(r.bytes.rounding == ((a + 2 * MiB - 1) / (2 * MiB) * (2 * MiB) - a) + ((b + 2 * MiB - 1) / (2 * MiB) * (2 * MiB) - b));
    CHECK(r.bytes.total == a + b + r.bytes.rounding);
    CHECK((r.bytes.total % (2 * MiB)) == 0);
    // one byte short of the rounded total drops a layer
    in.free_vram_bytes = r.bytes.total - 1;
    BudgetResult shorter = ComputeLayerBudget(in);
    CHECK(shorter.ok && shorter.layer_count() < r.layer_count());
  }
  return Finish("budget_test");
}
