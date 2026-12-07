#include "src/families/qwen/qwen4exp_engine/rocm/stage_observer.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdarg>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <vector>

#include "src/families/qwen/qwen4exp_engine/rocm/executor.hpp"

// Only the plugin's plain C ABI and the loader cross into this file; no CUDA header is included on the ROCm side.
#if defined(GUFO_HAVE_CUDA_PLUGIN) && GUFO_HAVE_CUDA_PLUGIN
#include "gufo/cuda_layer_stage_abi.h"
#include "gufo/cuda_plugin_abi.h"
#include "src/runtime/cuda/plugin_loader.hpp"
#endif

namespace gufo::models::qwen4exp::rocm {

#if defined(GUFO_HAVE_CUDA_PLUGIN) && GUFO_HAVE_CUDA_PLUGIN

namespace {

constexpr std::uint32_t kStageRows = 8;

const char* StatusName(gufo_cuda_status s) {
  switch (s) {
    case GUFO_CUDA_OK: return "ok";
    case GUFO_CUDA_NO_DRIVER: return "no driver";
    case GUFO_CUDA_DRIVER_MISMATCH: return "driver mismatch";
    case GUFO_CUDA_NO_DEVICE: return "no device";
    case GUFO_CUDA_OUT_OF_MEMORY: return "out of memory";
    case GUFO_CUDA_DEVICE_LOST: return "device lost";
    case GUFO_CUDA_UNSUPPORTED_SHAPE: return "unsupported shape";
    case GUFO_CUDA_TIMEOUT: return "timeout";
    case GUFO_CUDA_INVALID_ARGUMENT: return "invalid argument";
    case GUFO_CUDA_INTERNAL: return "internal error";
  }
  return "unknown status";
}

std::uint64_t EncodedBytes(core::GgmlType type, std::uint64_t cols,
                           std::uint64_t rows, std::uint64_t experts) {
  std::uint64_t block = 0;
  std::uint64_t bytes = 0;
  switch (type) {
    case core::GgmlType::kF32: block = 1; bytes = 4; break;
    case core::GgmlType::kF16: block = 1; bytes = 2; break;
    case core::GgmlType::kBF16: block = 1; bytes = 2; break;
    case core::GgmlType::kQ8_0: block = 32; bytes = 34; break;
    case core::GgmlType::kQ5_1: block = 32; bytes = 24; break;
    case core::GgmlType::kQ4_K: block = 256; bytes = 144; break;
    case core::GgmlType::kQ5_K: block = 256; bytes = 176; break;
    default: return 0;
  }
  return cols % block != 0 ? 0 : cols / block * bytes * rows * experts;
}

void Say(const char* fmt, ...) __attribute__((format(printf, 1, 2)));
void Say(const char* fmt, ...) {
  std::fputs("[cuda-stage] ", stderr);
  va_list ap;
  va_start(ap, fmt);
  std::vfprintf(stderr, fmt, ap);
  va_end(ap);
  std::fputc('\n', stderr);
}

double Median(std::vector<double> v) {
  if (v.empty())
    return 0.0;
  std::nth_element(v.begin(), v.begin() + static_cast<std::ptrdiff_t>(v.size() / 2), v.end());
  return v[v.size() / 2];
}

}  // namespace

struct StageObserver::Impl {
  const gufo_cuda_plugin_v1* api{nullptr};
  gufo_cuda_stage* stage{nullptr};
  const gufo_cuda_stage_ops* ops{nullptr};
  gufo_cuda_stage_session* sess{nullptr};
  std::uint32_t wide{0};  ///< widest chunk of forward_wide (0 = none)
  std::uint32_t first{0}, end{0}, hc_dim{0};
  std::uint32_t log_every{32};
  std::uint32_t kv_dim{0}, idx_dim{0}, ratio{0}, conv_elems{0}, state_elems{0};
  // Pinned capture buffers (grown on demand) and the stage's output.
  // Decode-sized passes (up to 8 rows) replay from graphs that hold these addresses: they never move. Larger (prefill)
  // passes are eager and use the growable pair.
  float* small_in{nullptr};
  float* small_out{nullptr};
  float* in{nullptr};
  float* out{nullptr};
  std::size_t cap_rows{0};
  float* In(std::uint32_t n) const { return n <= kStageRows ? small_in : in; }
  float* Out(std::uint32_t n) const { return n <= kStageRows ? small_out : out; }
  std::vector<float> stage_out;
  hipEvent_t ev_a{nullptr}, ev_b{nullptr};
  bool ev_ok{false};
  // The observed session.
  const Session* bound{nullptr};
  std::uint32_t shadow_pos{0};
  bool desync{false};
  bool disabled{false};
  // The pass in flight.
  bool in_pass{false};
  bool got_in{false}, got_out{false};
  std::uint32_t start{0}, n{0}, first_valid{0};
  bool spec{false}, prefill{false};
  // Statistics.
  std::uint64_t pass_no{0}, rollbacks{0}, desyncs{0}, nonfinite{0}, resyncs{0};
  std::uint64_t spec_passes{0}, prefill_passes{0};
  std::vector<double> decode_rms, prefill_rms;
  double max_abs_decode{0}, max_abs_prefill{0};
  double rocm_us_n1{0};
  std::uint64_t rocm_n1{0};
  double rocm_us_spec{0};
  std::uint64_t rocm_spec{0};
  double worst_rms{0};
  std::chrono::steady_clock::time_point t_begin;
  double pass_us_n1{0};
  std::uint64_t pass_n1{0};
  // GUFO_CUDA_STAGE_PER_LAYER: residual rows after every layer, from both sides.
  bool per_layer{false};
  static constexpr std::size_t kDebugRows = 64;
  float* dbg_rocm{nullptr};  // pinned [layers][kDebugRows][hc_dim]
  std::vector<float> dbg_stage;  // [layers][kStageRows][hc_dim]
  bool dbg_pass{false};
  bool teacher{false};
  bool eager{false};
  bool resync_every{false};  // GUFO_CUDA_STAGE_RESYNC=1: take over the executor's state before every pass
  std::uint32_t last_start{0};
  std::vector<float> teach;  // [layers][kStageRows][hc_dim] reference residual after each layer
  std::vector<std::vector<double>> layer_hist;  // per layer, per observed decode-sized pass: local rms_rel
  int sub_layer{-1};
  float* sub_rocm{nullptr};  // pinned [10][kDebugRows][hc_dim]
  std::vector<float> sub_stage;  // [10][kStageRows][hc_dim]
  bool sub_pass{false};

  ~Impl() {
    PrintSummary("end");
    if (stage != nullptr && ops != nullptr) {
      if (sess != nullptr && ops->destroy_session != nullptr)
        ops->destroy_session(stage, sess);
      ops->destroy(stage);
    }
    if (small_in != nullptr) (void)hipHostFree(small_in);
    if (small_out != nullptr) (void)hipHostFree(small_out);
    if (dbg_rocm != nullptr) (void)hipHostFree(dbg_rocm);
    if (sub_rocm != nullptr) (void)hipHostFree(sub_rocm);
    if (in != nullptr) (void)hipHostFree(in);
    if (out != nullptr) (void)hipHostFree(out);
    if (ev_a != nullptr) (void)hipEventDestroy(ev_a);
    if (ev_b != nullptr) (void)hipEventDestroy(ev_b);
  }

  void PrintSummary(const char* why) {
    if (pass_no == 0)
      return;
    gufo_cuda_stage_stats stats{};
    stats.size = sizeof(stats);
    const bool have_stats = stage != nullptr && ops != nullptr && ops->get_stats != nullptr &&
                            ops->get_stats(stage, &stats) == GUFO_CUDA_OK;
    Say("summary (%s) layers %u-%u: %llu passes (%zu decode-sized, %zu prefill slices-of, %llu speculative), "
        "%llu rollbacks, %llu desyncs, %llu state imports, %llu non-finite",
        why, first, end, static_cast<unsigned long long>(pass_no), decode_rms.size(), prefill_rms.size(),
        static_cast<unsigned long long>(spec_passes), static_cast<unsigned long long>(rollbacks),
        static_cast<unsigned long long>(desyncs), static_cast<unsigned long long>(resyncs), static_cast<unsigned long long>(nonfinite));
    if (!decode_rms.empty())
      Say("  decode-sized passes: rms_rel median=%.3e max=%.3e, max_abs max=%.3e", Median(decode_rms),
          *std::max_element(decode_rms.begin(), decode_rms.end()), max_abs_decode);
    if (!prefill_rms.empty())
      Say("  prefill passes:      rms_rel median=%.3e max=%.3e, max_abs max=%.3e", Median(prefill_rms),
          *std::max_element(prefill_rms.begin(), prefill_rms.end()), max_abs_prefill);
    if (!layer_hist.empty() && !layer_hist[0].empty()) {
      std::string line;
      char buf[96];
      for (std::uint32_t il = 0; il < end - first; ++il) {
        auto v = layer_hist[il];
        std::sort(v.begin(), v.end());
        std::snprintf(buf, sizeof buf, " %u:%.1e/%.1e/%.1e", first + il, v[v.size() / 2], v[v.size() * 9 / 10], v.back());
        line += buf;
      }
      Say("  per-layer %s rms_rel median/p90/max over %zu decode-sized passes:%s", teacher ? "LOCAL (teacher-forced)" : "cumulative",
          layer_hist[0].size(), line.c_str());
    }
    const double layers = static_cast<double>(end - first);
    if (have_stats && stats.timed_forwards[1] != 0) {
      const double per_forward = stats.gpu_us_total[1] / static_cast<double>(stats.timed_forwards[1]);
      Say("  CUDA stage n=1: %.1f us per forward = %.1f us per layer (%llu forwards timed)", per_forward,
          per_forward / layers, static_cast<unsigned long long>(stats.timed_forwards[1]));
    }
    if (pass_n1 != 0)
      Say("  ROCm whole pass n=1 (%s, 40 trunk layers + head, host time from launch to sync): %.0f us = %.1f us per trunk layer (%llu passes)",
          eager ? "eager" : "graph replay", pass_us_n1 / static_cast<double>(pass_n1),
          pass_us_n1 / static_cast<double>(pass_n1) / 40.0, static_cast<unsigned long long>(pass_n1));
    if (rocm_n1 != 0)
      Say("  ROCm eager n=1: %.1f us per layer range = %.1f us per layer (%llu passes timed)",
          rocm_us_n1 / static_cast<double>(rocm_n1), rocm_us_n1 / static_cast<double>(rocm_n1) / layers,
          static_cast<unsigned long long>(rocm_n1));
    if (rocm_spec != 0)
      Say("  ROCm eager speculative (2-8 rows): %.1f us per layer (%llu passes timed)",
          rocm_us_spec / static_cast<double>(rocm_spec) / layers, static_cast<unsigned long long>(rocm_spec));
    for (std::uint32_t r = 2; have_stats && r <= 8; ++r)
      if (stats.timed_forwards[r] != 0)
        Say("  CUDA stage n=%u: %.1f us per layer (%llu forwards timed)", r,
            stats.gpu_us_total[r] / static_cast<double>(stats.timed_forwards[r]) / layers,
            static_cast<unsigned long long>(stats.timed_forwards[r]));
  }

  bool Fail(const char* what, gufo_cuda_status st) {
    const char* detail = ops != nullptr && ops->last_error != nullptr ? ops->last_error(stage) : "";
    Say("%s failed: %s: %s -- the observer is switched off", what, StatusName(st), detail);
    disabled = true;
    return false;
  }

  bool EnsureCapacity(std::size_t rows) {
    if (stage_out.size() < rows * hc_dim)
      stage_out.assign(std::max<std::size_t>(rows, kStageRows) * hc_dim, 0.0F);
    if (small_in == nullptr) {
      const std::size_t bytes = std::size_t{kStageRows} * hc_dim * sizeof(float);
      if (hipHostMalloc(reinterpret_cast<void**>(&small_in), bytes, 0) != hipSuccess ||
          hipHostMalloc(reinterpret_cast<void**>(&small_out), bytes, 0) != hipSuccess) {
        Say("cannot allocate pinned host memory -- the observer is switched off");
        disabled = true;
        return false;
      }
    }
    if (rows <= std::max<std::size_t>(cap_rows, kStageRows))
      return true;
    if (in != nullptr) (void)hipHostFree(in);
    if (out != nullptr) (void)hipHostFree(out);
    in = out = nullptr;
    cap_rows = 0;
    const std::size_t bytes = rows * hc_dim * sizeof(float);
    if (hipHostMalloc(reinterpret_cast<void**>(&in), bytes, 0) != hipSuccess ||
        hipHostMalloc(reinterpret_cast<void**>(&out), bytes, 0) != hipSuccess) {
      Say("cannot allocate %zu bytes of pinned host memory for %zu rows -- the observer is switched off", bytes, rows);
      disabled = true;
      return false;
    }
    cap_rows = rows;
    return true;
  }

  void Resync(const char* why) {
    desync = true;
    ++desyncs;
    Say("shadow session desynchronised (%s); it takes over the session state again at the next pass", why);
  }
};

StageObserver::StageObserver(std::unique_ptr<Impl> impl) : impl_(std::move(impl)) {
  first_ = impl_->first;
  end_ = impl_->end;
}

StageObserver::~StageObserver() = default;

std::unique_ptr<StageObserver> StageObserver::MaybeCreate(const DeviceModel& model, std::uint32_t layer_begin,
                                                          std::uint32_t layer_end, std::uint32_t max_context) {
  const char* spec = std::getenv("GUFO_CUDA_STAGE_OBSERVE");
  if (spec == nullptr || spec[0] == '\0')
    return nullptr;
  const Config& c = model.config();
  unsigned a = 0, b = 0;
  if (std::sscanf(spec, "%u:%u", &a, &b) != 2 || a < 2 || a >= b || b > c.num_layers) {
    Say("GUFO_CUDA_STAGE_OBSERVE=%s is not a:b with 2 <= a < b <= %u -- ignored", spec, c.num_layers);
    return nullptr;
  }
  if (layer_begin != 0 || layer_end != c.num_layers) {
    Say("the executor holds only layers [%u,%u): observation needs the whole trunk -- ignored", layer_begin, layer_end);
    return nullptr;
  }
  if (model.abliteration() != nullptr) {
    Say("an abliteration adapter is loaded (not mirrored by the stage) -- ignored");
    return nullptr;
  }
  if (c.rope_scaling.Enabled()) {
    Say("YaRN scaling is configured (not mirrored by the stage) -- ignored");
    return nullptr;
  }
  std::string load_error;
  const gufo_cuda_plugin_v1* api = gufo::cuda::LoadPlugin(&load_error);
  if (api == nullptr || api->create_layer_stage == nullptr) {
    Say("cannot load the CUDA plugin: %s -- ignored", api == nullptr ? load_error.c_str() : "built without the layer stage");
    return nullptr;
  }
  std::int32_t index = 0;
  if (const char* dev = std::getenv("GUFO_CUDA_DEVICE"); dev != nullptr && dev[0] != '\0') {
    if (const auto st = api->select_device_by_uuid_or_pci(dev, &index); st != GUFO_CUDA_OK) {
      Say("GUFO_CUDA_DEVICE=%s names no CUDA device: %s -- ignored", dev, api->get_last_error());
      return nullptr;
    }
  }

  // The weights as this executor keeps them on its device, copied to host memory for the plugin (which reads them
  // only during create).
  const auto t0 = std::chrono::steady_clock::now();
  std::vector<std::vector<std::uint8_t>> blobs;
  std::vector<gufo_cuda_stage_layer> layer(b - a);
  std::uint64_t copied = 0;
  bool ok = true;
  std::string why;
  const auto fetch = [&](const DeviceTensor& t, gufo_cuda_stage_tensor* out, const char* name, std::uint32_t il) {
    *out = {};
    if (t.empty() || !ok)
      return;
    if (t.format_state != nullptr) {
      ok = false;
      why = "layer " + std::to_string(il) + " " + name + " is stored in a weight-source format";
      return;
    }
    const std::uint64_t bytes = EncodedBytes(t.type, t.cols, t.rows, t.experts);
    if (bytes == 0) {
      ok = false;
      why = "layer " + std::to_string(il) + " " + name + " has format " + std::to_string(static_cast<unsigned>(t.type)) +
            " which the stage does not run";
      return;
    }
    blobs.emplace_back(bytes);
    if (hipMemcpy(blobs.back().data(), t.data, bytes, hipMemcpyDeviceToHost) != hipSuccess) {
      ok = false;
      why = std::string("device-to-host copy of layer ") + std::to_string(il) + " " + name + " failed";
      return;
    }
    copied += bytes;
    out->data = blobs.back().data();
    out->type = static_cast<std::uint32_t>(t.type);
    out->cols = t.cols;
    out->rows = t.rows;
    out->experts = t.experts;
    out->bytes = bytes;
  };
  for (std::uint32_t il = a; il < b && ok; ++il) {
    const DeviceLayer& l = model.layers()[il];
    gufo_cuda_stage_layer& h = layer[il - a];
    h = {};
    h.linear = l.linear ? 1U : 0U;
    fetch(l.hc_attn.norm, &h.hc_attn.norm, "hc_attn.norm", il);
    fetch(l.hc_attn.down, &h.hc_attn.down, "hc_attn.down", il);
    fetch(l.hc_attn.up, &h.hc_attn.up, "hc_attn.up", il);
    fetch(l.hc_attn.inject, &h.hc_attn.inject, "hc_attn.inject", il);
    fetch(l.hc_ffn.norm, &h.hc_ffn.norm, "hc_ffn.norm", il);
    fetch(l.hc_ffn.down, &h.hc_ffn.down, "hc_ffn.down", il);
    fetch(l.hc_ffn.up, &h.hc_ffn.up, "hc_ffn.up", il);
    fetch(l.hc_ffn.inject, &h.hc_ffn.inject, "hc_ffn.inject", il);
    if (l.linear) {
      fetch(l.ssm_in, &h.ssm_in, "ssm_in", il);
      fetch(l.ssm_conv1d, &h.ssm_conv1d, "ssm_conv1d", il);
      fetch(l.ssm_alpha_beta, &h.ssm_alpha_beta, "ssm_alpha_beta", il);
      fetch(l.ssm_dt, &h.ssm_dt, "ssm_dt", il);
      fetch(l.ssm_a, &h.ssm_a, "ssm_a", il);
      fetch(l.ssm_norm, &h.ssm_norm, "ssm_norm", il);
      fetch(l.ssm_out, &h.ssm_out, "ssm_out", il);
    } else {
      fetch(l.attn_qkv, &h.attn_qkv, "attn_qkv", il);
      fetch(l.attn_out, &h.attn_out, "attn_out", il);
      fetch(l.attn_q_norm, &h.attn_q_norm, "attn_q_norm", il);
      fetch(l.attn_k_norm, &h.attn_k_norm, "attn_k_norm", il);
      fetch(l.indexer_q, &h.indexer_q, "indexer_q", il);
      fetch(l.indexer_k, &h.indexer_k, "indexer_k", il);
      fetch(l.indexer_q_norm, &h.indexer_q_norm, "indexer_q_norm", il);
      fetch(l.indexer_k_norm, &h.indexer_k_norm, "indexer_k_norm", il);
    }
    fetch(l.router, &h.router, "router", il);
    fetch(l.ffn_gate_exps, &h.ffn_gate_exps, "ffn_gate_exps", il);
    fetch(l.ffn_up_exps, &h.ffn_up_exps, "ffn_up_exps", il);
    fetch(l.ffn_down_exps, &h.ffn_down_exps, "ffn_down_exps", il);
    fetch(l.shexp_gate, &h.shexp_gate, "shexp_gate", il);
    fetch(l.shexp_up, &h.shexp_up, "shexp_up", il);
    fetch(l.shexp_down, &h.shexp_down, "shexp_down", il);
  }
  if (!ok) {
    Say("cannot mirror the weights: %s -- ignored", why.c_str());
    return nullptr;
  }

  gufo_cuda_stage_config cfg{};
  cfg.size = sizeof(cfg);
  cfg.device_index = index;
  cfg.first_layer = a;
  cfg.end_layer = b;
  cfg.num_layers = c.num_layers;
  cfg.hidden = c.hidden_size;
  cfg.hc_count = c.hc_count;
  cfg.hc_low_rank = c.hc_low_rank;
  cfg.full_attention_interval = c.full_attention_interval;
  cfg.num_heads = c.num_heads;
  cfg.num_kv_heads = c.num_kv_heads;
  cfg.head_dim = c.head_dim;
  cfg.rotary_dim = c.rotary_dim;
  cfg.rope_theta = c.rope_theta;
  cfg.rms_eps = c.rms_eps;
  cfg.indexer_heads = c.indexer_heads;
  cfg.indexer_head_dim = c.indexer_head_dim;
  cfg.indexer_top_k = c.indexer_top_k;
  cfg.compress_ratio = c.compress_ratio;
  cfg.ssm_conv_kernel = c.ssm_conv_kernel;
  cfg.ssm_head_dim = c.ssm_head_dim;
  cfg.ssm_num_k_heads = c.ssm_num_k_heads;
  cfg.ssm_num_v_heads = c.ssm_num_v_heads;
  cfg.num_experts = c.num_experts;
  cfg.num_experts_used = c.num_experts_used;
  cfg.expert_ff = c.expert_ff;
  cfg.shared_expert_ff = c.shared_expert_ff;
  cfg.ple_layer = c.ple_layer;
  cfg.max_rows = kStageRows;
  cfg.max_context = max_context;
  cfg.sessions = 1;
  cfg.layer = layer.data();
  // GUFO_CUDA_STAGE_OBSERVE_WIDE=rows (default 1024, 0 = off): prompt chunks run through the wide route.
  std::uint32_t wide_rows = 1024;
  if (const char* v = std::getenv("GUFO_CUDA_STAGE_OBSERVE_WIDE"); v != nullptr && v[0] != '\0')
    wide_rows = static_cast<std::uint32_t>(std::max(0, std::atoi(v)));
  if (wide_rows != 0)
    wide_rows = std::min<std::uint32_t>(16384, std::max<std::uint32_t>(96, wide_rows) / 4 * 4);
  cfg.max_wide_rows = wide_rows;
  const gufo_cuda_stage_ops* ops = nullptr;
  cfg.out_ops = &ops;
  void* stage = nullptr;
  if (const auto st = api->create_layer_stage(&cfg, &stage); st != GUFO_CUDA_OK || stage == nullptr || ops == nullptr) {
    Say("cannot create the CUDA layer stage: %s: %s -- ignored", StatusName(st), api->get_last_error());
    return nullptr;
  }
  blobs.clear();
  blobs.shrink_to_fit();

  auto impl = std::make_unique<Impl>();
  impl->api = api;
  impl->stage = static_cast<gufo_cuda_stage*>(stage);
  impl->ops = ops;
  impl->first = a;
  impl->end = b;
  impl->hc_dim = c.HcDim();
  if (ops->size >= offsetof(gufo_cuda_stage_ops, max_wide_rows) + sizeof(ops->max_wide_rows) && ops->max_wide_rows != nullptr)
    impl->wide = ops->max_wide_rows(impl->stage);
  impl->kv_dim = c.AttentionKvDim();
  impl->idx_dim = c.indexer_head_dim;
  impl->ratio = c.compress_ratio;
  impl->conv_elems = (c.ssm_conv_kernel - 1) * c.SsmConvChannels();
  impl->state_elems = c.ssm_num_v_heads * c.ssm_head_dim * c.ssm_head_dim;
  if (const char* every = std::getenv("GUFO_CUDA_STAGE_LOG_EVERY"); every != nullptr && std::atoi(every) > 0)
    impl->log_every = static_cast<std::uint32_t>(std::atoi(every));
  impl->ev_ok = hipEventCreate(&impl->ev_a) == hipSuccess && hipEventCreate(&impl->ev_b) == hipSuccess;
  if (!impl->EnsureCapacity(kStageRows))
    return nullptr;
  const char* teacher_env = std::getenv("GUFO_CUDA_STAGE_TEACHER");
  const bool want_teacher = teacher_env != nullptr && std::atoi(teacher_env) != 0;
  if (const char* pl = std::getenv("GUFO_CUDA_STAGE_PER_LAYER");
      want_teacher || (pl != nullptr && std::atoi(pl) != 0)) {
    const std::size_t layers = b - a;
    impl->dbg_stage.assign(layers * kStageRows * impl->hc_dim, 0.0F);
    impl->layer_hist.assign(layers, {});
    if (want_teacher) {
      impl->teach.assign(layers * kStageRows * impl->hc_dim, 0.0F);
      impl->teacher = true;
    }
    if (hipHostMalloc(reinterpret_cast<void**>(&impl->dbg_rocm), layers * Impl::kDebugRows * impl->hc_dim * sizeof(float), 0) !=
            hipSuccess ||
        ops->set_debug_layers == nullptr || ops->set_debug_layers(impl->stage, impl->dbg_stage.data()) != GUFO_CUDA_OK) {
      Say("per-layer comparison is not available -- off");
    } else {
      impl->per_layer = true;
    }
  }
  if (const auto st = ops->create_session(impl->stage, max_context, &impl->sess); st != GUFO_CUDA_OK) {
    impl->Fail("create_session", st);
    return nullptr;
  }
  const double secs =
      std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  Say("observing layers [%u,%u) on CUDA device %d: %.2f GiB of weights mirrored in %.1f s, stage holds %.2f GiB, "
      "log every %u passes",
      a, b, index, static_cast<double>(copied) / (1024.0 * 1024.0 * 1024.0), secs,
      static_cast<double>(ops->resident_bytes(impl->stage)) / (1024.0 * 1024.0 * 1024.0), impl->log_every);
  if (const char* sl = std::getenv("GUFO_CUDA_STAGE_SUBLAYER"); sl != nullptr && sl[0] != '\0') {
    const int layer = std::atoi(sl);
    impl->sub_stage.assign(std::size_t{10} * kStageRows * impl->hc_dim, 0.0F);
    if (layer < static_cast<int>(a) || layer >= static_cast<int>(b) ||
        hipHostMalloc(reinterpret_cast<void**>(&impl->sub_rocm), std::size_t{10} * Impl::kDebugRows * impl->hc_dim * sizeof(float), 0) !=
            hipSuccess ||
        ops->set_debug_sublayer == nullptr || ops->set_debug_sublayer(impl->stage, static_cast<std::uint32_t>(layer), impl->sub_stage.data()) != GUFO_CUDA_OK) {
      Say("sub-layer comparison is not available -- off");
    } else {
      impl->sub_layer = layer;
    }
  }
  if (const char* rs = std::getenv("GUFO_CUDA_STAGE_RESYNC"); rs != nullptr && std::atoi(rs) != 0)
    impl->resync_every = true;
  const bool per_layer = impl->per_layer;
  const int sub_layer = impl->sub_layer;
  const char* eager_env = std::getenv("GUFO_CUDA_STAGE_EAGER");
  const bool eager = per_layer || sub_layer >= 0 || (eager_env != nullptr && std::atoi(eager_env) != 0);
  impl->eager = eager;
  auto observer = std::unique_ptr<StageObserver>(new StageObserver(std::move(impl)));
  observer->per_layer_ = per_layer;
  observer->sub_layer_ = sub_layer;
  observer->eager_ = eager;
  return observer;
}

bool StageObserver::Begin(const Session& session, std::uint32_t start_pos, std::uint32_t n, bool speculative,
                          bool prefill) {
  Impl& s = *impl_;
  observing_ = false;
  needs_resync_ = false;
  if (s.disabled || s.in_pass)
    return false;  // switched off, or a pass nested in another (a layer hook): not observed
  if (speculative && n > kStageRows) {
    // Wide verification: the shadow cannot keep rollback rows for it; it takes the session over again afterwards.
    if (!s.desync)
      s.Resync("a speculative pass of more than 8 rows");
    return false;
  }
  if (s.bound != &session) {
    s.bound = &session;
    s.desync = false;
    if (start_pos == 0) {
      if (s.ops->reset_session(s.stage, s.sess) != GUFO_CUDA_OK) {
        s.Fail("reset_session", GUFO_CUDA_INTERNAL);
        return false;
      }
      s.shadow_pos = 0;
    } else {
      needs_resync_ = true;
    }
  } else if (start_pos == 0) {
    if (s.shadow_pos != 0)
      s.PrintSummary("sequence end");
    if (s.shadow_pos != 0 || s.desync) {
      if (s.ops->reset_session(s.stage, s.sess) != GUFO_CUDA_OK) {
        s.Fail("reset_session", GUFO_CUDA_INTERNAL);
        return false;
      }
      s.shadow_pos = 0;
      s.desync = false;
    }
  } else if (s.desync || start_pos != s.shadow_pos) {
    needs_resync_ = true;
  } else if (s.resync_every) {
    needs_resync_ = true;
  }
  // Rows below this are unchanged on both sides since the last import (a mismatch or desync: import everything).
  resync_from_ = (s.desync || start_pos != s.shadow_pos) ? 0 : std::min(s.last_start, start_pos);
  s.last_start = start_pos;
  if (!s.EnsureCapacity(n))
    return false;
  s.in_pass = true;
  s.dbg_pass = s.per_layer && n <= Impl::kDebugRows;
  s.sub_pass = s.sub_layer >= 0 && n <= Impl::kDebugRows;
  s.got_in = s.got_out = false;
  s.start = start_pos;
  s.n = n;
  s.spec = speculative;
  s.prefill = prefill;
  s.first_valid = 0;
  s.t_begin = std::chrono::steady_clock::now();
  observing_ = true;
  (void)prefill;
  return true;
}

void StageObserver::Disable(const std::string& why) {
  Impl& s = *impl_;
  Say("%s -- the observer is switched off", why.c_str());
  s.disabled = true;
  observing_ = false;
  needs_resync_ = false;
}

void StageObserver::Import(const State& st) {
  Impl& s = *impl_;
  if (s.disabled)
    return;
  const auto t0 = std::chrono::steady_clock::now();
  const std::uint32_t n_layers = s.end - s.first;
  if (st.layers.size() != n_layers) {
    Disable("state import: layer count mismatch");
    return;
  }
  // hipMemcpy on the null stream waits for the executor's (blocking) stream.
  const auto get = [&](void* dst, const void* src, std::size_t bytes) {
    return bytes == 0 || hipMemcpy(dst, src, bytes, hipMemcpyDeviceToHost) == hipSuccess;
  };
  std::vector<std::uint8_t> host;
  const std::uint32_t first_raw = std::min(st.position, st.blocks * s.ratio);
  const std::uint32_t raw_rows = st.position - first_raw;
  std::uint64_t bytes_total = 0;
  for (std::uint32_t i = 0; i < n_layers; ++i) {
    const std::uint32_t il = s.first + i;
    const LayerState& l = st.layers[i];
    const auto put = [&](std::uint32_t kind, std::uint32_t first, std::uint32_t rows, const void* data, std::size_t bytes) {
      bytes_total += bytes;
      if (const auto status = s.ops->import_state(s.stage, s.sess, il, kind, first, rows, data); status != GUFO_CUDA_OK) {
        s.Fail("import_state", status);
        return false;
      }
      return true;
    };
    if (l.state != nullptr) {
      host.resize(std::size_t{std::max(s.conv_elems, s.state_elems)} * 4);
      if (!get(host.data(), l.conv, std::size_t{s.conv_elems} * 4) ||
          !put(GUFO_CUDA_STAGE_STATE_GDN_CONV, 0, 1, host.data(), std::size_t{s.conv_elems} * 4) ||
          !get(host.data(), l.state, std::size_t{s.state_elems} * 4) ||
          !put(GUFO_CUDA_STAGE_STATE_GDN_STATE, 0, 1, host.data(), std::size_t{s.state_elems} * 4)) {
        if (!s.disabled)
          s.Fail("state copy", GUFO_CUDA_INTERNAL);
        return;
      }
      continue;
    }
    // Attention layer: K/V rows, the raw indexer keys not yet pooled, the pooled block keys.
    const std::uint32_t kv_rows = st.position - st.first_position;
    const std::size_t kv_bytes = std::size_t{kv_rows} * s.kv_dim * 2;
    host.resize(std::max<std::size_t>({kv_bytes, std::size_t{raw_rows} * s.idx_dim * 4, std::size_t{st.blocks} * s.idx_dim * 2, 16}));
    for (const auto [kind, ptr] : {std::pair{GUFO_CUDA_STAGE_STATE_KV_K, l.k}, std::pair{GUFO_CUDA_STAGE_STATE_KV_V, l.v}}) {
      if (!get(host.data(), static_cast<const std::uint8_t*>(ptr) + std::size_t{st.first_position} * s.kv_dim * 2, kv_bytes) ||
          !put(kind, st.first_position, kv_rows, host.data(), kv_bytes)) {
        if (!s.disabled)
          s.Fail("state copy", GUFO_CUDA_INTERNAL);
        return;
      }
    }
    if (raw_rows != 0) {
      // The executor's ring is indexed by position % its capacity; hand the stage logical rows.
      std::vector<float> ring(std::size_t{st.index_capacity} * s.idx_dim);
      std::vector<float> rows(std::size_t{raw_rows} * s.idx_dim);
      if (!get(ring.data(), l.index_k, ring.size() * 4)) {
        s.Fail("state copy", GUFO_CUDA_INTERNAL);
        return;
      }
      for (std::uint32_t r = 0; r < raw_rows; ++r)
        std::memcpy(rows.data() + std::size_t{r} * s.idx_dim, ring.data() + std::size_t{(first_raw + r) % st.index_capacity} * s.idx_dim,
                    std::size_t{s.idx_dim} * 4);
      if (!put(GUFO_CUDA_STAGE_STATE_INDEX_KEYS, first_raw, raw_rows, rows.data(), rows.size() * 4))
        return;
    }
    if (st.blocks > st.first_block) {
      const std::uint32_t rows = st.blocks - st.first_block;
      const std::size_t bytes = std::size_t{rows} * s.idx_dim * 2;
      if (!get(host.data(), static_cast<const std::uint8_t*>(l.block_k) + std::size_t{st.first_block} * s.idx_dim * 2, bytes) ||
          !put(GUFO_CUDA_STAGE_STATE_BLOCK_KEYS, st.first_block, rows, host.data(), bytes)) {
        if (!s.disabled)
          s.Fail("state copy", GUFO_CUDA_INTERNAL);
        return;
      }
    }
  }
  if (const auto status = s.ops->set_position(s.stage, s.sess, st.position, st.blocks); status != GUFO_CUDA_OK) {
    s.Fail("set_position", status);
    return;
  }
  s.shadow_pos = st.position;
  s.desync = false;
  needs_resync_ = false;
  const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
  if (s.resyncs++ < 8 || ms > 1000.0)
    Say("state of the session imported at position %u (%u pooled blocks): %.1f MiB in %.0f ms", st.position, st.blocks,
        static_cast<double>(bytes_total) / (1024.0 * 1024.0), ms);
}

void StageObserver::CaptureIn(const float* res, std::uint32_t n, hipStream_t stream) {
  Impl& s = *impl_;
  if (!observing_ || hipMemcpyAsync(s.In(n), res, std::size_t{n} * s.hc_dim * sizeof(float), hipMemcpyDeviceToHost, stream) != hipSuccess) {
    if (observing_)
      s.Fail("residual capture (in)", GUFO_CUDA_INTERNAL);
    return;
  }
  if (s.ev_ok && eager_)
    (void)hipEventRecord(s.ev_a, stream);
  s.got_in = true;
}

void StageObserver::CaptureLayer(std::uint32_t il, const float* res, std::uint32_t n, hipStream_t stream) {
  Impl& s = *impl_;
  if (!observing_ || !s.dbg_pass || il < s.first || il >= s.end)
    return;
  float* dst = s.dbg_rocm + std::size_t{il - s.first} * Impl::kDebugRows * s.hc_dim;
  if (hipMemcpyAsync(dst, res, std::size_t{n} * s.hc_dim * sizeof(float), hipMemcpyDeviceToHost, stream) != hipSuccess)
    s.dbg_pass = false;
}

void StageObserver::CaptureSub(std::uint32_t slot, const float* src, std::uint32_t n, std::uint32_t width, hipStream_t stream) {
  Impl& s = *impl_;
  if (!observing_ || !s.sub_pass)
    return;
  float* dst = s.sub_rocm + std::size_t{slot} * Impl::kDebugRows * s.hc_dim;
  if (hipMemcpy2DAsync(dst, std::size_t{s.hc_dim} * sizeof(float), src, std::size_t{width} * sizeof(float),
                       std::size_t{width} * sizeof(float), n, hipMemcpyDeviceToHost, stream) != hipSuccess)
    s.sub_pass = false;
}

void StageObserver::CaptureSubFlat(std::uint32_t slot, const float* src, std::size_t floats, hipStream_t stream) {
  Impl& s = *impl_;
  if (!observing_ || !s.sub_pass)
    return;
  float* dst = s.sub_rocm + std::size_t{slot} * Impl::kDebugRows * s.hc_dim;
  floats = std::min<std::size_t>(floats, std::size_t{kStageRows} * s.hc_dim);
  if (hipMemcpyAsync(dst, src, floats * sizeof(float), hipMemcpyDeviceToHost, stream) != hipSuccess)
    s.sub_pass = false;
}

void StageObserver::CaptureOut(const float* res, std::uint32_t n, hipStream_t stream, std::uint32_t first_row) {
  Impl& s = *impl_;
  if (!observing_)
    return;
  if (s.ev_ok && eager_)
    (void)hipEventRecord(s.ev_b, stream);
  if (hipMemcpyAsync(s.Out(n), res, std::size_t{n} * s.hc_dim * sizeof(float), hipMemcpyDeviceToHost, stream) != hipSuccess) {
    s.Fail("residual capture (out)", GUFO_CUDA_INTERNAL);
    return;
  }
  s.first_valid = first_row;
  s.got_out = true;
}

void StageObserver::Abort() noexcept {
  needs_resync_ = false;
  Impl& s = *impl_;
  if (s.in_pass && !s.desync)
    s.Resync("the observed pass failed or was cancelled");
  s.in_pass = false;
  observing_ = false;
}

void StageObserver::End(const Session& session) {
  Impl& s = *impl_;
  observing_ = false;
  if (!s.in_pass)
    return;
  s.in_pass = false;
  // (A pass replayed from a graph does not run the capture hooks again: the copies are recorded in the graph.)
  if (s.bound != &session || (eager_ && (!s.got_in || !s.got_out))) {
    if (!s.disabled)
      s.Resync("the pass did not reach both capture points");
    return;
  }
  const std::size_t dim = s.hc_dim;
  if (!s.prefill && s.n == 1) {
    s.pass_us_n1 += std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - s.t_begin).count();
    ++s.pass_n1;
  }
  float ms = 0.0F;
  const bool timed = s.ev_ok && eager_ && hipEventElapsedTime(&ms, s.ev_a, s.ev_b) == hipSuccess;
  // The stage consumes the rows in slices of at most eight; state advances sequentially.
  // A prompt chunk takes the plugin's wide route (the ROCm prefill route's counterpart) unless a per-layer / sub-layer /
  // teacher comparison is on (those buffers hold eight rows).
  const bool use_wide = s.wide != 0 && s.prefill && !s.spec && s.n >= 96 && !s.dbg_pass && !s.sub_pass && !s.teacher;
  std::vector<std::uint32_t> positions(std::max<std::uint32_t>(kStageRows, s.wide));
  std::vector<double> layer_d, layer_r;
  if (s.dbg_pass) {
    layer_d.assign(s.end - s.first, 0.0);
    layer_r.assign(s.end - s.first, 0.0);
  }
  for (std::uint32_t off = 0, step = 0; off < s.n; off += step) {
    const std::uint32_t k = std::min(use_wide ? s.wide : kStageRows, s.n - off);
    step = k;
    for (std::uint32_t i = 0; i < k; ++i)
      positions[i] = s.start + off + i;
    const std::uint32_t flags = s.spec ? GUFO_CUDA_STAGE_FORWARD_SPECULATIVE : 0U;
    if (s.teacher) {
      if (s.dbg_pass) {
        for (std::uint32_t il = 0; il + 1 < s.end - s.first; ++il)
          std::memcpy(s.teach.data() + std::size_t{il} * kStageRows * dim, s.dbg_rocm + (std::size_t{il} * Impl::kDebugRows + off) * dim,
                      std::size_t{k} * dim * sizeof(float));
      }
      (void)s.ops->set_teacher_layers(s.stage, s.dbg_pass ? s.teach.data() : nullptr);
    }
    if (const auto st = use_wide ? s.ops->forward_wide(s.stage, s.sess, k, positions.data(), s.In(s.n) + off * dim,
                                                       s.stage_out.data() + off * dim, 0U)
                                 : s.ops->forward(s.stage, s.sess, k, positions.data(), s.In(s.n) + off * dim,
                                                  s.stage_out.data() + off * dim, flags);
        st != GUFO_CUDA_OK) {
      s.Fail(use_wide ? "forward_wide" : "forward", st);
      return;
    }
    if (s.sub_pass) {
      static const char* const kNames[5] = {"mixer-in", "block-out", "res-after-combine", "ffn-mixer", "moe-out"};
      static const std::uint32_t kWidth[5] = {2048, 2048, 8192, 2048, 2048};
      std::string line;
      for (int slot = 0; slot < 5; ++slot) {
        double d2 = 0.0, r2 = 0.0, mx = 0.0;
        for (std::uint32_t r = 0; r < k; ++r) {
          const float* ref = s.sub_rocm + (std::size_t{static_cast<unsigned>(slot)} * Impl::kDebugRows + off + r) * dim;
          const float* got = s.sub_stage.data() + (std::size_t{static_cast<unsigned>(slot)} * kStageRows + r) * dim;
          for (std::uint32_t i = 0; i < kWidth[slot]; ++i) {
            const double d = static_cast<double>(got[i]) - static_cast<double>(ref[i]);
            d2 += d * d;
            r2 += static_cast<double>(ref[i]) * static_cast<double>(ref[i]);
            mx = std::max(mx, std::fabs(d));
          }
        }
        char buf[96];
        std::snprintf(buf, sizeof buf, " %s=%.2e(max %.1e)", kNames[slot], r2 > 0 ? std::sqrt(d2 / r2) : 0.0, mx);
        line += buf;
      }
      {
        // Routing: the selected expert ids (as sets per row) and the router logits.
        std::uint32_t id_diff = 0;
        double logit_d = 0.0, logit_r = 0.0, gap = 1e30;
        std::string detail;
        for (std::uint32_t r = 0; r < k; ++r) {
          const auto* a_ids = reinterpret_cast<const std::int32_t*>(s.sub_rocm + (std::size_t{5} * Impl::kDebugRows + off + r) * dim);
          const auto* b_ids = reinterpret_cast<const std::int32_t*>(s.sub_stage.data() + (std::size_t{5} * kStageRows + r) * dim);
          const float* a_l = s.sub_rocm + (std::size_t{6} * Impl::kDebugRows + off + r) * dim;
          const float* b_l = s.sub_stage.data() + (std::size_t{6} * kStageRows + r) * dim;
          for (std::uint32_t i = 0; i < 8; ++i) {
            bool found = false;
            for (std::uint32_t j = 0; j < 8; ++j)
              found = found || a_ids[i] == b_ids[j];
            if (!found) {
              ++id_diff;
              char buf[64];
              std::snprintf(buf, sizeof buf, " row%u rocm-id %d (logit %.6f) missing", r, a_ids[i], a_l[a_ids[i]]);
              detail += buf;
            }
          }
          for (std::uint32_t i = 0; i < 257; ++i) {
            const double d = static_cast<double>(a_l[i]) - static_cast<double>(b_l[i]);
            logit_d += d * d;
            logit_r += static_cast<double>(a_l[i]) * static_cast<double>(a_l[i]);
          }
          // gap between the 8th and 9th largest ROCm logit among the 256 experts
          std::vector<float> sorted(a_l, a_l + 256);
          std::nth_element(sorted.begin(), sorted.begin() + 8, sorted.end(), std::greater<float>());
          const float ninth = sorted[8];
          const float eighth = *std::max_element(sorted.begin(), sorted.begin() + 8) < 0 ? 0.0F : *std::min_element(sorted.begin(), sorted.begin() + 8);
          gap = std::min(gap, static_cast<double>(eighth) - static_cast<double>(ninth));
        }
        if (off == 0) {
          // Per (token, slot) differences of the expert intermediates (the first slice only; slots hold up to 8 rows).
          std::string e;
          const std::size_t slot_floats = std::size_t{kStageRows} * dim;
          const float* r_gate = s.sub_rocm + std::size_t{7} * Impl::kDebugRows * dim;
          const float* r_down = s.sub_rocm + std::size_t{8} * Impl::kDebugRows * dim;
          const float* r_sh = s.sub_rocm + std::size_t{9} * Impl::kDebugRows * dim;
          const float* b_gate = s.sub_stage.data() + std::size_t{7} * slot_floats;
          const float* b_down = s.sub_stage.data() + std::size_t{8} * slot_floats;
          const float* b_sh = s.sub_stage.data() + std::size_t{9} * slot_floats;
          const auto rel = [](const float* a, const float* b, std::size_t n) {
            double d2 = 0, r2 = 0;
            for (std::size_t i = 0; i < n; ++i) {
              const double d = static_cast<double>(a[i]) - static_cast<double>(b[i]);
              d2 += d * d;
              r2 += static_cast<double>(a[i]) * static_cast<double>(a[i]);
            }
            return r2 > 0 ? std::sqrt(d2 / r2) : 0.0;
          };
          char buf[96];
          std::snprintf(buf, sizeof buf, " shared=%.1e", rel(r_sh, b_sh, std::size_t{k} * 2048));
          e += buf;
          for (std::uint32_t r = 0; r < k && r < 4; ++r) {
            const auto* a_ids = reinterpret_cast<const std::int32_t*>(s.sub_rocm + (std::size_t{5} * Impl::kDebugRows + r) * dim);
            for (std::uint32_t j = 0; j < 8; ++j) {
              const double g = rel(r_gate + (std::size_t{r} * 8 + j) * 512, b_gate + (std::size_t{r} * 8 + j) * 512, 512);
              const double dn = rel(r_down + (std::size_t{r} * 8 + j) * 2048, b_down + (std::size_t{r} * 8 + j) * 2048, 2048);
              if (g > 1e-5 || dn > 1e-5) {
                std::snprintf(buf, sizeof buf, " [row%u slot%u expert%d gate=%.1e down=%.1e]", r, j, a_ids[j], g, dn);
                e += buf;
              }
            }
          }
          Say("pass %llu layer %d experts:%s", static_cast<unsigned long long>(s.pass_no + 1), s.sub_layer, e.c_str());
        }
        if (id_diff != 0 || s.pass_no < 8)
          Say("pass %llu layer %d routing: %u expert ids differ, logits rms_rel %.2e, gap 8th-9th (rocm) %.2e%s",
              static_cast<unsigned long long>(s.pass_no + 1), s.sub_layer, id_diff, logit_r > 0 ? std::sqrt(logit_d / logit_r) : 0.0,
              gap, detail.c_str());
      }
      if (s.pass_no < 8 || s.pass_no % s.log_every == 0)
        Say("pass %llu layer %d rows %u+%u sub-layer rms_rel:%s", static_cast<unsigned long long>(s.pass_no + 1), s.sub_layer,
            off, k, line.c_str());
    }
    if (s.dbg_pass) {
      for (std::uint32_t il = 0; il < s.end - s.first; ++il) {
        const float* ref = s.dbg_rocm + (std::size_t{il} * Impl::kDebugRows + off) * dim;
        const float* got = s.dbg_stage.data() + std::size_t{il} * kStageRows * dim;
        for (std::size_t i = 0; i < std::size_t{k} * dim; ++i) {
          const double d = static_cast<double>(got[i]) - static_cast<double>(ref[i]);
          layer_d[il] += d * d;
          layer_r[il] += static_cast<double>(ref[i]) * static_cast<double>(ref[i]);
        }
      }
    }
  }
  s.shadow_pos = s.start + s.n;
  // Compare rows [first_valid, n).
  double max_abs = 0.0, sum_d = 0.0, sum_r = 0.0, worst_row_rms = -1.0;
  std::uint32_t worst_row = 0;
  bool finite = true;
  for (std::uint32_t r = s.first_valid; r < s.n; ++r) {
    double rd = 0.0, rr = 0.0;
    const float* ref = s.Out(s.n) + r * dim;
    const float* got = s.stage_out.data() + r * dim;
    for (std::size_t i = 0; i < dim; ++i) {
      const double d = static_cast<double>(got[i]) - static_cast<double>(ref[i]);
      if (!std::isfinite(d))
        finite = false;
      max_abs = std::max(max_abs, std::fabs(d));
      rd += d * d;
      rr += static_cast<double>(ref[i]) * static_cast<double>(ref[i]);
    }
    sum_d += rd;
    sum_r += rr;
    const double row_rms = rr > 0 ? std::sqrt(rd / rr) : (rd > 0 ? INFINITY : 0.0);
    if (row_rms > worst_row_rms) {
      worst_row_rms = row_rms;
      worst_row = r;
    }
  }
  const double rms_rel = sum_r > 0 ? std::sqrt(sum_d / sum_r) : (sum_d > 0 ? INFINITY : 0.0);
  ++s.pass_no;
  if (!finite)
    ++s.nonfinite;
  const bool decode_sized = !s.prefill;
  if (s.spec)
    ++s.spec_passes;
  if (decode_sized) {
    s.decode_rms.push_back(rms_rel);
    s.max_abs_decode = std::max(s.max_abs_decode, max_abs);
  } else {
    ++s.prefill_passes;
    s.prefill_rms.push_back(rms_rel);
    s.max_abs_prefill = std::max(s.max_abs_prefill, max_abs);
  }
  if (timed && !s.prefill && s.n == 1) {
    s.rocm_us_n1 += static_cast<double>(ms) * 1000.0;
    ++s.rocm_n1;
  } else if (timed && s.spec) {
    s.rocm_us_spec += static_cast<double>(ms) * 1000.0;
    ++s.rocm_spec;
  }
  const bool loud = !finite || rms_rel > 1e-2;
  if (s.dbg_pass && !s.prefill)
    for (std::uint32_t il = 0; il < s.end - s.first; ++il)
      s.layer_hist[il].push_back(layer_r[il] > 0 ? std::sqrt(layer_d[il] / layer_r[il]) : 0.0);
  if (s.dbg_pass && (s.pass_no <= 6 || s.pass_no % s.log_every == 0 || loud)) {
    std::string line;
    char buf[64];
    for (std::uint32_t il = 0; il < s.end - s.first; ++il) {
      std::snprintf(buf, sizeof buf, " %u:%.1e", s.first + il, layer_r[il] > 0 ? std::sqrt(layer_d[il] / layer_r[il]) : 0.0);
      line += buf;
    }
    Say("pass %llu per-layer rms_rel (rows %u):%s", static_cast<unsigned long long>(s.pass_no), s.n, line.c_str());
  }
  if (s.pass_no <= 3 || s.pass_no % s.log_every == 0 || loud)
    Say("pass %llu rows %u (start %u%s%s) layers %u-%u: max_abs=%.3e rms_rel=%.3e worst_row=%u (%.3e)%s",
        static_cast<unsigned long long>(s.pass_no), s.n, s.start, s.spec ? ", verify" : "", s.prefill ? ", prefill" : "",
        s.first, s.end, max_abs, rms_rel, worst_row, worst_row_rms, finite ? "" : " NON-FINITE");
}

void StageObserver::Rollback(const Session& session, std::uint32_t keep) {
  Impl& s = *impl_;
  if (s.disabled || s.desync || s.bound != &session)
    return;
  if (s.sub_layer >= 0)
    Say("(rollback keep=%u after pass %llu)", keep, static_cast<unsigned long long>(s.pass_no));
  if (const auto st = s.ops->rollback(s.stage, s.sess, keep); st != GUFO_CUDA_OK) {
    s.Fail("rollback", st);
    return;
  }
  ++s.rollbacks;
  std::uint32_t pos = 0;
  if (s.ops->session_position(s.stage, s.sess, &pos) == GUFO_CUDA_OK)
    s.shadow_pos = pos;
}

void StageObserver::Forget(const Session* session) {
  Impl& s = *impl_;
  if (s.bound != session)
    return;
  s.PrintSummary("session end");
  s.bound = nullptr;
  s.shadow_pos = 0;
  s.desync = false;
  s.in_pass = false;
}

#else  // built without CUDA support: the observer never exists

struct StageObserver::Impl {};
StageObserver::StageObserver(std::unique_ptr<Impl> impl) : impl_(std::move(impl)) {}
StageObserver::~StageObserver() = default;
std::unique_ptr<StageObserver> StageObserver::MaybeCreate(const DeviceModel&, std::uint32_t, std::uint32_t, std::uint32_t) {
  if (const char* spec = std::getenv("GUFO_CUDA_STAGE_OBSERVE"); spec != nullptr && spec[0] != '\0')
    std::fputs("[cuda-stage] GUFO_CUDA_STAGE_OBSERVE ignored: this build has no CUDA support\n", stderr);
  return nullptr;
}
bool StageObserver::Begin(const Session&, std::uint32_t, std::uint32_t, bool, bool) { return false; }
void StageObserver::CaptureIn(const float*, std::uint32_t, hipStream_t) {}
void StageObserver::CaptureOut(const float*, std::uint32_t, hipStream_t, std::uint32_t) {}
void StageObserver::CaptureLayer(std::uint32_t, const float*, std::uint32_t, hipStream_t) {}
void StageObserver::CaptureSubFlat(std::uint32_t, const float*, std::size_t, hipStream_t) {}
void StageObserver::CaptureSub(std::uint32_t, const float*, std::uint32_t, std::uint32_t, hipStream_t) {}
void StageObserver::End(const Session&) {}
void StageObserver::Abort() noexcept {}
void StageObserver::Import(const State&) {}
void StageObserver::Disable(const std::string&) {}
void StageObserver::Rollback(const Session&, std::uint32_t) {}
void StageObserver::Forget(const Session*) {}

#endif

}  // namespace gufo::models::qwen4exp::rocm
