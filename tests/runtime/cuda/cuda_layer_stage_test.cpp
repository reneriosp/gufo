// GPU test of the CUDA layer stage plugin entry (include/gufo/cuda_layer_stage_abi.h) with synthetic, all-zero weights of
// the real Qwen4-35B-A3B shapes: creation errors (geometry, formats, sizes, budget), session lifecycle, position
// checks, rollback bookkeeping, and the plumbing of both layer kinds (a GDN layer [2,3) and an attention layer [3,4)).
// With zero weights every block outputs zero, so the stage must return its input residual unchanged. The numerical
// validation against the ROCm executor is the observer run (src/families/qwen/qwen4exp_engine/rocm/stage_observer.hpp).
// Exit 77 (ctest SKIP) without an NVIDIA device.
#include <unistd.h>

#include <cmath>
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

struct Zero {
  std::vector<void*> blocks;
  ~Zero() {
    for (void* p : blocks) std::free(p);
  }
  gufo_cuda_stage_tensor T(uint32_t type, uint32_t cols, uint32_t rows, uint32_t experts = 1) {
    gufo_cuda_stage_tensor t{};
    t.type = type;
    t.cols = cols;
    t.rows = rows;
    t.experts = experts;
    t.bytes = Bytes(type, cols, rows, experts);
    t.data = std::calloc(1, t.bytes);  // zero pages
    blocks.push_back(const_cast<void*>(t.data));
    return t;
  }
};

void FillLayer(Zero& z, gufo_cuda_stage_layer* l, bool linear) {
  *l = {};
  l->linear = linear;
  for (auto* m : {&l->hc_attn, &l->hc_ffn}) {
    m->norm = z.T(kF32, 8192, 1);
    m->down = z.T(kQ8_0, 8192, 256);
    m->up = z.T(kQ8_0, 256, 8192);
    m->inject = z.T(kF32, 8192, 4);
  }
  if (linear) {
    l->ssm_in = z.T(kQ8_0, 2048, 12288);
    l->ssm_conv1d = z.T(kF32, 8192, 4);
    l->ssm_alpha_beta = z.T(kF16, 2048, 64);
    l->ssm_dt = z.T(kF32, 32, 1);
    l->ssm_a = z.T(kF32, 32, 1);
    l->ssm_norm = z.T(kF32, 128, 1);
    l->ssm_out = z.T(kQ8_0, 4096, 2048);
  } else {
    l->attn_qkv = z.T(kQ8_0, 2048, 9216);
    l->attn_out = z.T(kQ8_0, 4096, 2048);
    l->attn_q_norm = z.T(kF32, 256, 1);
    l->attn_k_norm = z.T(kF32, 256, 1);
    l->indexer_q = z.T(kBF16, 2048, 512);
    l->indexer_k = z.T(kBF16, 2048, 128);
    l->indexer_q_norm = z.T(kF32, 128, 1);
    l->indexer_k_norm = z.T(kF32, 128, 1);
  }
  l->router = z.T(kF16, 2048, 257);
  l->ffn_gate_exps = z.T(kQ4_K, 2048, 512, 256);
  l->ffn_up_exps = z.T(kQ4_K, 2048, 512, 256);
  l->ffn_down_exps = z.T(kQ5_K, 512, 2048, 256);
  l->shexp_gate = z.T(kQ8_0, 2048, 512);
  l->shexp_up = z.T(kQ8_0, 2048, 512);
  l->shexp_down = z.T(kQ8_0, 512, 2048);
}

gufo_cuda_stage_config Config(const gufo_cuda_stage_layer* layer, uint32_t a, uint32_t b, const gufo_cuda_stage_ops** ops,
                              int32_t device) {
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
  return c;
}

}  // namespace

int main() {
  if (::access("/dev/nvidia0", R_OK | W_OK) != 0) {
    std::printf("cuda_layer_stage_test: SKIP (no /dev/nvidia0)\n");
    return 77;
  }
  std::string err;
  LoadedPlugin p;
  if (!LoadPluginFromPath(PLUGIN_PATH, nullptr, false, &p, &err)) {
    if (err.find("no_driver") != std::string::npos || err.find("no_device") != std::string::npos) {
      std::printf("cuda_layer_stage_test: SKIP (%s)\n", err.c_str());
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

  Zero z;
  gufo_cuda_stage_layer gdn{}, attn{};
  FillLayer(z, &gdn, true);   // layer 2 (GDN)
  FillLayer(z, &attn, false); // layer 3 (full attention)
  const gufo_cuda_stage_ops* ops = nullptr;
  void* stage_v = nullptr;

  // ---- creation errors, each with a message that names the cause ----
  {
    gufo_cuda_stage_config c = Config(&gdn, 2, 3, &ops, device);
    c.hidden = 2560;
    CHECK(api->create_layer_stage(&c, &stage_v) == GUFO_CUDA_UNSUPPORTED_SHAPE && stage_v == nullptr);
    CHECK(std::string(api->get_last_error()).find("geometry") != std::string::npos);
  }
  {
    gufo_cuda_stage_config c = Config(&gdn, 1, 2, &ops, device);  // a < 2: PLE injection would be needed
    CHECK(api->create_layer_stage(&c, &stage_v) == GUFO_CUDA_INVALID_ARGUMENT);
    CHECK(std::string(api->get_last_error()).find("first") != std::string::npos);
  }
  {
    gufo_cuda_stage_config c = Config(&attn, 2, 3, &ops, device);  // layer 2 is a GDN layer
    CHECK(api->create_layer_stage(&c, &stage_v) == GUFO_CUDA_INVALID_ARGUMENT);
    CHECK(std::string(api->get_last_error()).find("kind") != std::string::npos);
  }
  {
    gufo_cuda_stage_layer bad = gdn;
    bad.ffn_down_exps.type = 14;  // Q6_K: the host must re-encode it
    gufo_cuda_stage_config c = Config(&bad, 2, 3, &ops, device);
    CHECK(api->create_layer_stage(&c, &stage_v) == GUFO_CUDA_UNSUPPORTED_SHAPE);
    CHECK(std::string(api->get_last_error()).find("Q6_K") != std::string::npos);
  }
  {
    gufo_cuda_stage_layer bad = gdn;
    bad.ssm_out.bytes -= 34;
    gufo_cuda_stage_config c = Config(&bad, 2, 3, &ops, device);
    CHECK(api->create_layer_stage(&c, &stage_v) == GUFO_CUDA_INVALID_ARGUMENT);
    CHECK(std::string(api->get_last_error()).find("ssm_out") != std::string::npos);
  }
  {
    gufo_cuda_stage_layer bad = gdn;
    bad.router.data = nullptr;
    gufo_cuda_stage_config c = Config(&bad, 2, 3, &ops, device);
    CHECK(api->create_layer_stage(&c, &stage_v) == GUFO_CUDA_INVALID_ARGUMENT);
  }
  {
    gufo_cuda_stage_config c = Config(&gdn, 2, 3, &ops, device);
    c.weight_budget_bytes = 1 << 20;
    CHECK(api->create_layer_stage(&c, &stage_v) == GUFO_CUDA_OUT_OF_MEMORY);
    CHECK(std::string(api->get_last_error()).find("budget") != std::string::npos);
  }

  // ---- layers [2,4): a GDN layer then a full attention layer ----
  gufo_cuda_stage_layer both[2] = {gdn, attn};
  gufo_cuda_stage_config c = Config(both, 2, 4, &ops, device);
  gufo_cuda_status st = api->create_layer_stage(&c, &stage_v);
  auto* stage = static_cast<gufo_cuda_stage*>(stage_v);
  CHECK_MSG(st == GUFO_CUDA_OK && stage_v != nullptr && ops != nullptr, api->get_last_error());
  if (st != GUFO_CUDA_OK) return Finish("cuda_layer_stage_test");
  CHECK(ops->size >= sizeof(gufo_cuda_stage_ops) && ops->forward && ops->rollback && ops->create_session);
  CHECK(ops->resident_bytes(stage) > (uint64_t{1} << 28));

  gufo_cuda_stage_session* sess = nullptr;
  CHECK(ops->create_session(stage, 99999999, &sess) == GUFO_CUDA_INVALID_ARGUMENT);
  CHECK(ops->create_session(stage, 4096, &sess) == GUFO_CUDA_OK && sess != nullptr);
  gufo_cuda_stage_session* second = nullptr;
  CHECK(ops->create_session(stage, 4096, &second) == GUFO_CUDA_UNSUPPORTED_SHAPE);  // one session in v1

  const uint32_t dim = 8192;
  std::vector<float> in(size_t{8} * dim), out(size_t{8} * dim, -1.0F);
  for (size_t i = 0; i < in.size(); ++i) in[i] = std::sin(0.001F * static_cast<float>(i)) * 3.0F;
  uint32_t pos[8] = {0, 1, 2, 3, 4, 5, 6, 7};

  // wrong arguments
  CHECK(ops->forward(stage, sess, 0, pos, in.data(), out.data(), 0) == GUFO_CUDA_UNSUPPORTED_SHAPE);
  CHECK(ops->forward(stage, sess, 9, pos, in.data(), out.data(), 0) == GUFO_CUDA_UNSUPPORTED_SHAPE);
  uint32_t skewed[2] = {0, 5};
  CHECK(ops->forward(stage, sess, 2, skewed, in.data(), out.data(), 0) == GUFO_CUDA_INVALID_ARGUMENT);
  CHECK(std::string(ops->last_error(stage)).find("positions") != std::string::npos);
  uint32_t late[1] = {3};
  CHECK(ops->forward(stage, sess, 1, late, in.data(), out.data(), 0) == GUFO_CUDA_INVALID_ARGUMENT);
  CHECK(ops->forward(stage, sess, 1, pos, nullptr, out.data(), 0) == GUFO_CUDA_INVALID_ARGUMENT);
  CHECK(ops->rollback(stage, sess, 1) == GUFO_CUDA_INVALID_ARGUMENT);  // nothing speculative pending

  // zero weights: the residual comes back unchanged, rows 1, 3 (verification) and 8
  const auto same = [&](uint32_t n) {
    for (size_t i = 0; i < size_t{n} * dim; ++i)
      if (!(out[i] == in[i])) return false;
    return true;
  };
  CHECK(ops->forward(stage, sess, 1, pos, in.data(), out.data(), 0) == GUFO_CUDA_OK);
  CHECK(same(1));
  uint32_t position = 99;
  CHECK(ops->session_position(stage, sess, &position) == GUFO_CUDA_OK && position == 1);
  uint32_t p1[3] = {1, 2, 3};
  std::fill(out.begin(), out.end(), -1.0F);
  CHECK(ops->forward(stage, sess, 3, p1, in.data(), out.data(), GUFO_CUDA_STAGE_FORWARD_SPECULATIVE) == GUFO_CUDA_OK);
  CHECK(same(3));
  CHECK(ops->rollback(stage, sess, 2) == GUFO_CUDA_OK);
  CHECK(ops->session_position(stage, sess, &position) == GUFO_CUDA_OK && position == 3);
  CHECK(ops->rollback(stage, sess, 1) == GUFO_CUDA_INVALID_ARGUMENT);  // already settled
  uint32_t p3[8] = {3, 4, 5, 6, 7, 8, 9, 10};
  std::fill(out.begin(), out.end(), -1.0F);
  CHECK(ops->forward(stage, sess, 8, p3, in.data(), out.data(), GUFO_CUDA_STAGE_FORWARD_SPECULATIVE) == GUFO_CUDA_OK);
  CHECK(same(8));
  CHECK(ops->rollback(stage, sess, 8) == GUFO_CUDA_OK);  // keep everything: no-op
  CHECK(ops->session_position(stage, sess, &position) == GUFO_CUDA_OK && position == 11);

  // reset and run again from 0
  CHECK(ops->reset_session(stage, sess) == GUFO_CUDA_OK);
  CHECK(ops->session_position(stage, sess, &position) == GUFO_CUDA_OK && position == 0);
  std::fill(out.begin(), out.end(), -1.0F);
  CHECK(ops->forward(stage, sess, 2, pos, in.data(), out.data(), 0) == GUFO_CUDA_OK);
  CHECK(same(2));

  gufo_cuda_stage_stats stats{};
  stats.size = sizeof(stats);
  CHECK(ops->get_stats(stage, &stats) == GUFO_CUDA_OK);
  CHECK(stats.forwards == 4 && stats.timed_forwards[1] == 1 && stats.timed_forwards[3] == 1 && stats.gpu_us_total[1] > 0.0);
  std::printf("zero-weight stage [2,4): n=1 forward %.0f us GPU time, resident %.2f GiB\n",
              stats.gpu_us_total[1] / static_cast<double>(stats.timed_forwards[1]),
              static_cast<double>(stats.resident_bytes) / (1024.0 * 1024.0 * 1024.0));

  ops->destroy_session(stage, sess);
  ops->destroy(stage);
  UnloadPlugin(&p);
  return Finish("cuda_layer_stage_test");
}
