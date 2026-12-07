// GPU test of the wide (prefill) route of the CUDA layer stage (forward_wide in include/gufo/cuda_layer_stage_abi.h).
// Two stages with the same random weights of the real Qwen4-35B-A3B shapes (a GDN layer [2,3) and an attention layer [3,4);
// indexer budget 2048 so the sparse route is exercised) run the same rows: A through forward() in slices of 8 (the decode
// route), B through forward_wide() in chunks, with a tail below 96 rows, one registered and one unregistered buffer, in place
// and not. The two routes use different kernels (wide F16/W8A8 tiles vs the 8-row vector tier), so the outputs agree to
// quantization noise, not bitwise: the test checks a relative RMS error and, after the wide chunks, that the carried state
// (GDN recurrence and conv history, K/V, indexer ring and pooled blocks, position) lets the 8-row route continue: the next 24
// rows through forward() on both stages must agree as well. Error paths: n above the maximum, wrong positions, speculative flag.
// Exit 77 (ctest SKIP) without an NVIDIA device.
#include <unistd.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include "check.hpp"
#include "gufo/cuda_layer_stage_abi.h"
#include "src/runtime/cuda/plugin_loader.hpp"

using namespace gufo::cuda;

namespace {

constexpr uint32_t kF32 = 0, kF16 = 1, kQ5_1 = 7, kQ8_0 = 8, kQ4_K = 12, kQ5_K = 13, kBF16 = 30;
constexpr uint32_t kHcDim = 8192;

uint64_t Bytes(uint32_t type, uint64_t cols, uint64_t rows, uint64_t experts) {
  switch (type) {
    case kF32: return cols * rows * experts * 4;
    case kF16: case kBF16: return cols * rows * experts * 2;
    case kQ8_0: return cols / 32 * 34 * rows * experts;
    case kQ5_1: return cols / 32 * 24 * rows * experts;
    case kQ4_K: return cols / 256 * 144 * rows * experts;
    case kQ5_K: return cols / 256 * 176 * rows * experts;
    default: return 0;
  }
}

struct Rng {
  uint64_t s = 0x9E3779B97F4A7C15ULL;
  uint64_t Next() {
    s ^= s << 13;
    s ^= s >> 7;
    s ^= s << 17;
    return s;
  }
  float Uniform() { return static_cast<float>(Next() >> 40) / static_cast<float>(1 << 24) * 2.0F - 1.0F; }  // [-1, 1)
};

uint16_t Half(float f) {  // round-to-nearest F16 (normal range is enough here)
  uint32_t x;
  std::memcpy(&x, &f, 4);
  const uint32_t sign = (x >> 16) & 0x8000;
  int exp = static_cast<int>((x >> 23) & 0xFF) - 127 + 15;
  uint32_t man = x & 0x7FFFFF;
  if (exp <= 0) return static_cast<uint16_t>(sign);
  if (exp >= 31) return static_cast<uint16_t>(sign | 0x7BFF);
  return static_cast<uint16_t>(sign | (exp << 10) | (man >> 13));
}

uint16_t Bf16(float f) {
  uint32_t x;
  std::memcpy(&x, &f, 4);
  return static_cast<uint16_t>(x >> 16);
}

// Weights with small, finite values: quantized blocks get F16 scales around `scale`, random payload bits.
struct Weights {
  std::vector<void*> blocks;
  Rng rng;
  ~Weights() {
    for (void* p : blocks) std::free(p);
  }
  gufo_cuda_stage_tensor T(uint32_t type, uint32_t cols, uint32_t rows, uint32_t experts, float scale, float offset = 0.0F) {
    gufo_cuda_stage_tensor t{};
    t.type = type;
    t.cols = cols;
    t.rows = rows;
    t.experts = experts;
    t.bytes = Bytes(type, cols, rows, experts);
    auto* d = static_cast<uint8_t*>(std::malloc(t.bytes));
    blocks.push_back(d);
    t.data = d;
    const uint64_t n = uint64_t{cols} * rows * experts;
    switch (type) {
      case kF32:
        for (uint64_t i = 0; i < n; ++i) reinterpret_cast<float*>(d)[i] = offset + scale * rng.Uniform();
        break;
      case kF16:
        for (uint64_t i = 0; i < n; ++i) reinterpret_cast<uint16_t*>(d)[i] = Half(offset + scale * rng.Uniform());
        break;
      case kBF16:
        for (uint64_t i = 0; i < n; ++i) reinterpret_cast<uint16_t*>(d)[i] = Bf16(offset + scale * rng.Uniform());
        break;
      default: {
        // block layouts: Q8_0 {d, qs[32]}, Q5_1 {d, m, qh[4], qs[16]}, Q4_K {d, dmin, scales[12], qs[128]},
        // Q5_K {d, dmin, scales[12], qh[32], qs[128]}
        const uint64_t block = type == kQ8_0 ? 34 : type == kQ5_1 ? 24 : type == kQ4_K ? 144 : 176;
        const uint64_t count = t.bytes / block;
        for (uint64_t b = 0; b < count; ++b) {
          uint8_t* p = d + b * block;
          for (uint64_t i = 0; i < block; i += 8) {
            const uint64_t r = rng.Next();
            std::memcpy(p + i, &r, std::min<uint64_t>(8, block - i));
          }
          const uint16_t h = Half(scale * (0.5F + 0.5F * (rng.Uniform() + 1.0F) * 0.5F));
          std::memcpy(p, &h, 2);
          if (type == kQ5_1 || type == kQ4_K || type == kQ5_K) {
            const uint16_t m = Half(scale * 0.25F * rng.Uniform());
            std::memcpy(p + 2, &m, 2);
          }
        }
      }
    }
    return t;
  }
};

void FillLayer(Weights& z, gufo_cuda_stage_layer* l, bool linear) {
  *l = {};
  l->linear = linear;
  for (auto* m : {&l->hc_attn, &l->hc_ffn}) {
    m->norm = z.T(kF32, kHcDim, 1, 1, 0.1F, 1.0F);
    m->down = z.T(kQ8_0, kHcDim, 256, 1, 0.0004F);
    m->up = z.T(kQ8_0, 256, kHcDim, 1, 0.0004F);
    m->inject = z.T(kF32, kHcDim, 4, 1, 0.02F);
  }
  if (linear) {
    l->ssm_in = z.T(kQ8_0, 2048, 12288, 1, 0.0004F);
    l->ssm_conv1d = z.T(kF32, 8192, 4, 1, 0.3F);
    l->ssm_alpha_beta = z.T(kF16, 2048, 64, 1, 0.05F);
    l->ssm_dt = z.T(kF32, 32, 1, 1, 0.2F, 0.5F);
    l->ssm_a = z.T(kF32, 32, 1, 1, 0.5F, -1.0F);
    l->ssm_norm = z.T(kF32, 128, 1, 1, 0.1F, 1.0F);
    l->ssm_out = z.T(kQ8_0, 4096, 2048, 1, 0.0004F);
  } else {
    l->attn_qkv = z.T(kQ8_0, 2048, 9216, 1, 0.0004F);
    l->attn_out = z.T(kQ8_0, 4096, 2048, 1, 0.0004F);
    l->attn_q_norm = z.T(kF32, 256, 1, 1, 0.1F, 1.0F);
    l->attn_k_norm = z.T(kF32, 256, 1, 1, 0.1F, 1.0F);
    l->indexer_q = z.T(kBF16, 2048, 512, 1, 0.05F);
    l->indexer_k = z.T(kBF16, 2048, 128, 1, 0.05F);
    l->indexer_q_norm = z.T(kF32, 128, 1, 1, 0.1F, 1.0F);
    l->indexer_k_norm = z.T(kF32, 128, 1, 1, 0.1F, 1.0F);
  }
  l->router = z.T(kF16, 2048, 257, 1, 0.08F);
  l->ffn_gate_exps = z.T(kQ4_K, 2048, 512, 256, 0.00002F);
  l->ffn_up_exps = z.T(kQ4_K, 2048, 512, 256, 0.00002F);
  l->ffn_down_exps = z.T(kQ5_K, 512, 2048, 256, 0.00002F);
  l->shexp_gate = z.T(kQ8_0, 2048, 512, 1, 0.0004F);
  l->shexp_up = z.T(kQ8_0, 2048, 512, 1, 0.0004F);
  l->shexp_down = z.T(kQ8_0, 512, 2048, 1, 0.0004F);
}

gufo_cuda_stage_config Config(const gufo_cuda_stage_layer* layer, uint32_t a, uint32_t b, const gufo_cuda_stage_ops** ops,
                              int32_t device, uint32_t wide_rows) {
  gufo_cuda_stage_config c{};
  c.size = sizeof(c);
  c.device_index = device;
  c.first_layer = a;
  c.end_layer = b;
  c.num_layers = 40;
  c.hidden = 2048;
  c.hc_count = 4;
  c.hc_low_rank = 256;
  c.full_attention_interval = 4;
  c.num_heads = 16;
  c.num_kv_heads = 2;
  c.head_dim = 256;
  c.rotary_dim = 64;
  c.rope_theta = 1e7F;
  c.rms_eps = 1e-6F;
  c.indexer_heads = 4;
  c.indexer_head_dim = 128;
  c.indexer_top_k = 2048;
  c.compress_ratio = 4;
  c.ssm_conv_kernel = 4;
  c.ssm_head_dim = 128;
  c.ssm_num_k_heads = 16;
  c.ssm_num_v_heads = 32;
  c.num_experts = 256;
  c.num_experts_used = 8;
  c.expert_ff = 512;
  c.shared_expert_ff = 512;
  c.ple_layer = 1;
  c.max_rows = 8;
  c.max_context = 4096;
  c.sessions = 1;
  c.layer = layer;
  c.out_ops = ops;
  c.max_wide_rows = wide_rows;
  return c;
}

double RmsRel(const float* got, const float* ref, size_t n, double* max_abs, bool* finite) {
  double d = 0, r = 0;
  *max_abs = 0;
  for (size_t i = 0; i < n; ++i) {
    if (!std::isfinite(got[i])) *finite = false;
    const double e = static_cast<double>(got[i]) - ref[i];
    d += e * e;
    r += static_cast<double>(ref[i]) * ref[i];
    *max_abs = std::max(*max_abs, std::fabs(e));
  }
  return r > 0 ? std::sqrt(d / r) : (d > 0 ? INFINITY : 0.0);
}

}  // namespace

int main() {
  if (::access("/dev/nvidia0", R_OK | W_OK) != 0) {
    std::printf("cuda_layer_stage_wide_test: SKIP (no /dev/nvidia0)\n");
    return 77;
  }
  std::string err;
  LoadedPlugin p;
  if (!LoadPluginFromPath(std::getenv("GUFO_CUDA_PLUGIN") != nullptr ? std::getenv("GUFO_CUDA_PLUGIN") : PLUGIN_PATH, nullptr, false, &p, &err)) {
    if (err.find("no_driver") != std::string::npos || err.find("no_device") != std::string::npos) {
      std::printf("cuda_layer_stage_wide_test: SKIP (%s)\n", err.c_str());
      return 77;
    }
    std::fprintf(stderr, "load failed: %s\n", err.c_str());
    return 1;
  }
  const gufo_cuda_plugin_v1* api = p.api;
  CHECK(api->create_layer_stage != nullptr);
  int32_t device = 0;
  if (const char* spec = std::getenv("GUFO_CUDA_DEVICE"); spec && *spec)
    CHECK(api->select_device_by_uuid_or_pci(spec, &device) == GUFO_CUDA_OK);

  Weights wt;
  // Layers [first, end): default [2,4) = a GDN layer and an attention layer (GUFO_TEST_RANGE=a:b for another range).
  uint32_t first = 2, end = 4;
  if (const char* r = std::getenv("GUFO_TEST_RANGE"); r != nullptr) std::sscanf(r, "%u:%u", &first, &end);
  std::vector<gufo_cuda_stage_layer> layers(end - first);
  for (uint32_t il = first; il < end; ++il) FillLayer(wt, &layers[il - first], (il + 1) % 4 != 0);
  constexpr uint32_t kWide = 512;
  const gufo_cuda_stage_ops *ops_a = nullptr, *ops_b = nullptr;
  void *stage_a_v = nullptr, *stage_b_v = nullptr;

  // A stage without a wide route refuses forward_wide.
  gufo_cuda_stage_config ca = Config(layers.data(), first, end, &ops_a, device, 0);
  CHECK(api->create_layer_stage(&ca, &stage_a_v) == GUFO_CUDA_OK);
  auto* stage_a = static_cast<gufo_cuda_stage*>(stage_a_v);
  CHECK(ops_a->size >= offsetof(gufo_cuda_stage_ops, max_wide_rows) + sizeof(ops_a->max_wide_rows));
  CHECK(ops_a->max_wide_rows(stage_a) == 0);
  gufo_cuda_stage_config cb = Config(layers.data(), first, end, &ops_b, device, kWide);
  CHECK(api->create_layer_stage(&cb, &stage_b_v) == GUFO_CUDA_OK);
  auto* stage_b = static_cast<gufo_cuda_stage*>(stage_b_v);
  CHECK(ops_b->max_wide_rows(stage_b) == kWide);
  gufo_cuda_stage_session *sa = nullptr, *sb = nullptr;
  CHECK(ops_a->create_session(stage_a, 4096, &sa) == GUFO_CUDA_OK);
  CHECK(ops_b->create_session(stage_b, 4096, &sb) == GUFO_CUDA_OK);

  // Registered host buffer for the wide stage's input/output; the other buffers stay unregistered.
  const size_t cap_rows = 4096 + 64;
  std::vector<float> reg_storage(cap_rows * kHcDim + 4096);
  float* reg = reinterpret_cast<float*>((reinterpret_cast<uintptr_t>(reg_storage.data()) + 4095) & ~uintptr_t{4095});
  CHECK(ops_b->register_host_buffer(stage_b, reg, cap_rows * kHcDim * sizeof(float) - 4096) == GUFO_CUDA_OK);

  Rng rng;
  rng.s = 12345;
  std::vector<float> input(size_t{3000} * kHcDim);
  for (float& x : input) x = 0.7F * rng.Uniform();
  std::vector<float> out_a(input.size()), out_b(input.size());

  uint32_t positions[kWide];
  const auto set_positions = [&](uint32_t start, uint32_t n) {
    for (uint32_t i = 0; i < n; ++i) positions[i] = start + i;
  };
  if (const char* sub = std::getenv("GUFO_TEST_SUB"); sub != nullptr) {
    // Debug aid: the sub-layer buffers of layer `sub` for the first 8 rows, decode route vs wide route (fresh sessions).
    const uint32_t layer = static_cast<uint32_t>(std::atoi(sub));
    std::vector<float> da(size_t{10} * 8 * kHcDim), db(size_t{10} * 8 * kHcDim);
    CHECK(ops_a->set_debug_sublayer(stage_a, layer, da.data()) == GUFO_CUDA_OK);
    CHECK(ops_b->set_debug_sublayer(stage_b, layer, db.data()) == GUFO_CUDA_OK);
    set_positions(0, 8);
    CHECK(ops_a->forward(stage_a, sa, 8, positions, input.data(), out_a.data(), 0) == GUFO_CUDA_OK);
    set_positions(0, 96);
    CHECK(ops_b->forward_wide(stage_b, sb, 96, positions, input.data(), out_b.data(), 0) == GUFO_CUDA_OK);
    static const char* const names[7] = {"mixer-in", "block-out", "res-after-combine", "ffn-mixer", "moe-out", "ids", "router"};
    static const uint32_t width[7] = {2048, 2048, 8192, 2048, 2048, 8, 257};
    for (int slot = 0; slot < 7; ++slot) {
      double d = 0, r = 0;
      uint32_t diff = 0;
      for (uint32_t row = 0; row < 8; ++row) {
        const float* a = da.data() + (size_t{static_cast<unsigned>(slot)} * 8 + row) * kHcDim;
        const float* b = db.data() + (size_t{static_cast<unsigned>(slot)} * 8 + row) * kHcDim;
        if (slot == 5) {
          for (uint32_t i = 0; i < 8; ++i) diff += std::memcmp(a + i, b + i, 4) != 0;
          continue;
        }
        for (uint32_t i = 0; i < width[slot]; ++i) {
          d += (static_cast<double>(a[i]) - b[i]) * (static_cast<double>(a[i]) - b[i]);
          r += static_cast<double>(a[i]) * a[i];
        }
      }
      if (slot == 5) std::printf("sub %-18s expert ids differing: %u of 64\n", names[slot], diff);
      else std::printf("sub %-18s rms_rel %.3e\n", names[slot], r > 0 ? std::sqrt(d / r) : 0.0);
    }
    return 0;
  }
  // Wide chunks: 512 x 5 = 2560 (the 5th chunk crosses the 2048 budget: sparse selection, pooling of the backlog), then 100
  // (wide), then 40 (a tail below 96 rows: the 8-row route). Total 2700.
  const uint32_t chunks[] = {512, 512, 512, 512, 512, 100, 40};
  uint32_t start = 0;
  int failures = 0;
  bool finite = true;
  for (uint32_t ci = 0; ci < sizeof(chunks) / sizeof(chunks[0]); ++ci) {
    const uint32_t n = chunks[ci];
    // reference: the decode route in slices of 8
    for (uint32_t off = 0; off < n; off += 8) {
      const uint32_t m = std::min(8U, n - off);
      set_positions(start + off, m);
      CHECK(ops_a->forward(stage_a, sa, m, positions, input.data() + size_t{start + off} * kHcDim,
                           out_a.data() + size_t{start + off} * kHcDim, 0) == GUFO_CUDA_OK);
    }
    // wide route; even chunks through the registered buffer in place, odd ones unregistered, separate in and out
    set_positions(start, n);
    const float* in = input.data() + size_t{start} * kHcDim;
    float* out = out_b.data() + size_t{start} * kHcDim;
    gufo_cuda_status st;
    if (ci % 2 == 0) {
      std::memcpy(reg, in, size_t{n} * kHcDim * 4);
      st = ops_b->forward_wide(stage_b, sb, n, positions, reg, reg, 0);
      if (st == GUFO_CUDA_OK) std::memcpy(out, reg, size_t{n} * kHcDim * 4);
    } else {
      st = ops_b->forward_wide(stage_b, sb, n, positions, in, out, 0);
    }
    if (st != GUFO_CUDA_OK) std::fprintf(stderr, "forward_wide failed: %s\n", ops_b->last_error(stage_b));
    CHECK(st == GUFO_CUDA_OK);
    double max_abs = 0;
    const double rms = RmsRel(out, out_a.data() + size_t{start} * kHcDim, size_t{n} * kHcDim, &max_abs, &finite);
    std::printf("chunk %u (rows %u at %u): rms_rel %.3e max_abs %.3e\n", ci, n, start, rms, max_abs);
    if (!(rms < 0.08)) {
      std::fprintf(stderr, "chunk %u: rms_rel %.3e too large\n", ci, rms);
      ++failures;
    }
    start += n;
  }
  CHECK(finite);
  uint32_t pa = 0, pb = 0;
  CHECK(ops_a->session_position(stage_a, sa, &pa) == GUFO_CUDA_OK && ops_b->session_position(stage_b, sb, &pb) == GUFO_CUDA_OK);
  CHECK(pa == start && pb == start);

  // State hand-off: the next 24 rows (decode route on both stages) must still agree.
  {
    std::vector<float> next(size_t{24} * kHcDim);
    for (float& x : next) x = 0.7F * rng.Uniform();
    std::vector<float> ra(next.size()), rb(next.size());
    for (uint32_t off = 0; off < 24; off += 8) {
      set_positions(start + off, 8);
      CHECK(ops_a->forward(stage_a, sa, 8, positions, next.data() + size_t{off} * kHcDim, ra.data() + size_t{off} * kHcDim, 0) ==
            GUFO_CUDA_OK);
      CHECK(ops_b->forward(stage_b, sb, 8, positions, next.data() + size_t{off} * kHcDim, rb.data() + size_t{off} * kHcDim, 0) ==
            GUFO_CUDA_OK);
    }
    double max_abs = 0;
    const double rms = RmsRel(rb.data(), ra.data(), ra.size(), &max_abs, &finite);
    std::printf("continuation after the wide chunks: rms_rel %.3e max_abs %.3e\n", rms, max_abs);
    CHECK(finite);
    if (!(rms < 0.08)) {
      std::fprintf(stderr, "continuation rms_rel %.3e too large\n", rms);
      ++failures;
    }
  }

  // Error paths.
  {
    gufo_cuda_stage_session *s2 = nullptr;
    CHECK(ops_b->reset_session(stage_b, sb) == GUFO_CUDA_OK);
    set_positions(0, 128);
    CHECK(ops_b->forward_wide(stage_b, sb, kWide + 4, positions, input.data(), out_b.data(), 0) == GUFO_CUDA_UNSUPPORTED_SHAPE);
    positions[5] = 77;
    CHECK(ops_b->forward_wide(stage_b, sb, 128, positions, input.data(), out_b.data(), 0) == GUFO_CUDA_INVALID_ARGUMENT);
    set_positions(0, 128);
    CHECK(ops_b->forward_wide(stage_b, sb, 128, positions, input.data(), out_b.data(), GUFO_CUDA_STAGE_FORWARD_SPECULATIVE) ==
          GUFO_CUDA_INVALID_ARGUMENT);
    CHECK(ops_b->forward_wide(stage_b, sb, 128, positions, nullptr, out_b.data(), 0) == GUFO_CUDA_INVALID_ARGUMENT);
    CHECK(ops_a->forward_wide(stage_a, sa, 128, positions, input.data(), out_b.data(), 0) == GUFO_CUDA_UNSUPPORTED_SHAPE);
    // a good call still works afterwards
    CHECK(ops_b->forward_wide(stage_b, sb, 128, positions, input.data(), out_b.data(), 0) == GUFO_CUDA_OK);
    (void)s2;
  }

  ops_b->unregister_host_buffer(stage_b, reg);
  ops_a->destroy_session(stage_a, sa);
  ops_b->destroy_session(stage_b, sb);
  ops_a->destroy(stage_a);
  ops_b->destroy(stage_b);
  if (failures != 0) return 1;
  std::printf("cuda_layer_stage_wide_test: OK\n");
  return 0;
}
