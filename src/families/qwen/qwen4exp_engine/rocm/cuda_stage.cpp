#include "src/families/qwen/qwen4exp_engine/rocm/cuda_stage.hpp"

#include <algorithm>
#include <bit>
#include <chrono>
#include <cstdarg>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#if defined(GUFO_HAVE_CUDA_PLUGIN) && GUFO_HAVE_CUDA_PLUGIN
#include "gufo/cuda_layer_stage_abi.h"
#include "gufo/cuda_plugin_abi.h"
#include "src/families/qwen/qwen4exp_engine/rocm/device_model.hpp"
#include "src/families/qwen/qwen4exp_engine/rocm/kernels.hpp"
#include "src/runtime/cuda/budget.hpp"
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

std::uint64_t EnvMiB(const char* name, std::uint64_t fallback) {
  const char* v = std::getenv(name);
  return v != nullptr && v[0] != '\0' ? static_cast<std::uint64_t>(std::atoll(v)) : fallback;
}

/// Bytes a tensor takes once uploaded: the ROCm upload re-encodes Q6_K and
/// IQ4_NL to Q8_0 (the stage then holds that Q8_0), everything else as is.
std::uint64_t UploadedBytes(const TensorRef& t) {
  if (t.empty())
    return 0;
  const std::uint64_t raw = t.SizeBytes();
  switch (t.type) {
    case core::GgmlType::kQ6_K: return raw / 210 * 272;
    case core::GgmlType::kIQ4_NL: return raw / 18 * 34;
    default: return raw;
  }
}

/// Bytes of the stage's region that one layer's weights take, exactly as the plugin lays them out: every tensor is
/// followed by `tail` zero bytes and starts on `align`. Sizes are those of the tensors the stage is given (the ROCm
/// upload's re-encodings, UploadedBytes; the fused projections and expanded tables from the model's geometry).
std::uint64_t PlannedLayerBytes(const Config& c, const LayerWeights& l, bool linear,
                                const gufo_cuda_stage_memory_plan& mp) {
  std::uint64_t bytes = 0;
  const auto tensor = [&](std::uint64_t size) {
    bytes += (size + mp.weight_tail + mp.weight_align - 1) / mp.weight_align * mp.weight_align;
  };
  const std::uint64_t hc_dim = c.HcDim();
  const auto q8 = [](std::uint64_t cols, std::uint64_t rows) { return cols / 32 * 34 * rows; };
  for (int m = 0; m < 2; ++m) {
    tensor(hc_dim * 4);                     // norm F32
    tensor(q8(hc_dim, c.hc_low_rank));      // down Q8_0
    tensor(q8(c.hc_low_rank, hc_dim));      // up Q8_0
    tensor(std::uint64_t{c.hc_count} * hc_dim * 4);  // inject F32 [hc][hc_dim]
  }
  if (linear) {
    tensor(UploadedBytes(l.ssm_qkv) + UploadedBytes(l.ssm_gate));  // ssm_in (fused)
    tensor(std::uint64_t{c.ssm_conv_kernel} * c.SsmConvChannels() * 4);
    tensor(std::uint64_t{2} * c.ssm_num_v_heads * c.hidden_size * 2);  // alpha+beta F16
    tensor(std::uint64_t{c.ssm_num_v_heads} * 4);                      // dt
    tensor(std::uint64_t{c.ssm_num_v_heads} * 4);                      // a
    tensor(std::uint64_t{c.ssm_head_dim} * 4);                         // norm
    tensor(UploadedBytes(l.ssm_out));
  } else {
    tensor(UploadedBytes(l.attn_q) + UploadedBytes(l.attn_k) + UploadedBytes(l.attn_v));  // attn_qkv (fused)
    tensor(UploadedBytes(l.attn_out));
    tensor(std::uint64_t{c.head_dim} * 4);  // q_norm
    tensor(std::uint64_t{c.head_dim} * 4);  // k_norm
    tensor(UploadedBytes(l.indexer_q));
    tensor(UploadedBytes(l.indexer_k));
    tensor(std::uint64_t{c.indexer_head_dim} * 4);
    tensor(std::uint64_t{c.indexer_head_dim} * 4);
  }
  tensor(std::uint64_t{c.num_experts + 1} * c.hidden_size * 2);  // router F16
  tensor(UploadedBytes(l.ffn_gate_exps));
  tensor(UploadedBytes(l.ffn_up_exps));
  tensor(UploadedBytes(l.ffn_down_exps));
  tensor(UploadedBytes(l.shexp_gate));
  tensor(UploadedBytes(l.shexp_up));
  tensor(UploadedBytes(l.shexp_down));
  return bytes;
}

/// The model geometry part of the plugin's stage config (shared by the plan query and Create).
void FillGeometry(gufo_cuda_stage_config* cfg, const Config& c, std::uint32_t max_context, std::uint32_t wide_rows) {
  cfg->size = sizeof(*cfg);
  cfg->num_layers = c.num_layers;
  cfg->hidden = c.hidden_size;
  cfg->hc_count = c.hc_count;
  cfg->hc_low_rank = c.hc_low_rank;
  cfg->full_attention_interval = c.full_attention_interval;
  cfg->num_heads = c.num_heads;
  cfg->num_kv_heads = c.num_kv_heads;
  cfg->head_dim = c.head_dim;
  cfg->rotary_dim = c.rotary_dim;
  cfg->rope_theta = c.rope_theta;
  cfg->rms_eps = c.rms_eps;
  cfg->indexer_heads = c.indexer_heads;
  cfg->indexer_head_dim = c.indexer_head_dim;
  cfg->indexer_top_k = c.indexer_top_k;
  cfg->compress_ratio = c.compress_ratio;
  cfg->ssm_conv_kernel = c.ssm_conv_kernel;
  cfg->ssm_head_dim = c.ssm_head_dim;
  cfg->ssm_num_k_heads = c.ssm_num_k_heads;
  cfg->ssm_num_v_heads = c.ssm_num_v_heads;
  cfg->num_experts = c.num_experts;
  cfg->num_experts_used = c.num_experts_used;
  cfg->expert_ff = c.expert_ff;
  cfg->shared_expert_ff = c.shared_expert_ff;
  cfg->ple_layer = c.ple_layer;
  cfg->max_rows = kStageRows;
  cfg->max_context = max_context;
  cfg->sessions = 1;
  cfg->max_wide_rows = wide_rows;
}

}  // namespace

struct CudaLayerStage::Impl {
  const gufo_cuda_plugin_v1* api{nullptr};
  gufo_cuda_stage* stage{nullptr};
  const gufo_cuda_stage_ops* ops{nullptr};
  gufo_cuda_stage_session* sess{nullptr};
  std::uint32_t first{0}, end{0}, hc_dim{0};
  std::mutex mutex;
  const void* bound{nullptr};
  std::vector<std::uint32_t> positions;
  bool spec_pending{false};
  std::uint32_t spec_rows{0};
  // Statistics.
  std::uint64_t calls{0}, rows{0}, rollbacks{0}, resets{0};
  std::uint32_t wide{0};
  std::uint64_t wide_calls{0}, wide_rows_done{0};
  double wide_wall_us{0};
  double wall_us[9]{};
  std::uint64_t wall_n[9]{};
  std::uint32_t log_every{0};
  std::uint64_t pending_log{0};
  std::chrono::steady_clock::time_point started{std::chrono::steady_clock::now()};
  std::uint32_t position{0};  ///< mirror of the stage session's position
  bool sticky_error{false};

  ~Impl() {
    Summary("end");
    if (stage != nullptr && ops != nullptr) {
      if (sess != nullptr && ops->destroy_session != nullptr)
        ops->destroy_session(stage, sess);
      ops->destroy(stage);
    }
  }

  void Summary(const char* why) {
    if (calls == 0)
      return;
    std::string line;
    char buf[160];
    for (std::uint32_t r = 1; r <= kStageRows; ++r) {
      if (wall_n[r] == 0)
        continue;
      std::snprintf(buf, sizeof buf, " n=%u: %.0f us (%llu)", r, wall_us[r] / static_cast<double>(wall_n[r]),
                    static_cast<unsigned long long>(wall_n[r]));
      line += buf;
    }
    gufo_cuda_stage_stats stats{};
    stats.size = sizeof(stats);
    std::string gpu;
    if (stage != nullptr && ops != nullptr && ops->get_stats != nullptr &&
        ops->get_stats(stage, &stats) == GUFO_CUDA_OK) {
      for (std::uint32_t r = 1; r <= kStageRows; ++r) {
        if (stats.timed_forwards[r] == 0)
          continue;
        std::snprintf(buf, sizeof buf, " n=%u: %.0f us", r, stats.gpu_us_total[r] / static_cast<double>(stats.timed_forwards[r]));
        gpu += buf;
      }
    }
    if (wide_calls != 0) {
      char wbuf[256];
      std::snprintf(wbuf, sizeof wbuf, " wide: %llu calls, %llu rows, mean %.1f ms per call (%.1f us per row);",
                    static_cast<unsigned long long>(wide_calls), static_cast<unsigned long long>(wide_rows_done),
                    wide_wall_us / static_cast<double>(wide_calls) / 1000.0,
                    wide_wall_us / static_cast<double>(std::max<std::uint64_t>(wide_rows_done, 1)));
      line += wbuf;
    }
    Say("summary (%s) layers %u-%u: %llu forward calls, %llu rows, %llu rollbacks, %llu resets; mean wall time per call "
        "(host in -> host out, incl. the two copies):%s; mean GPU time (first to last kernel):%s",
        why, first, end - 1, static_cast<unsigned long long>(calls), static_cast<unsigned long long>(rows),
        static_cast<unsigned long long>(rollbacks), static_cast<unsigned long long>(resets), line.c_str(), gpu.c_str());
  }

  bool Fail(const char* what, gufo_cuda_status st, std::string* error) {
    const char* detail = ops != nullptr && ops->last_error != nullptr ? ops->last_error(stage) : "";
    std::string msg = std::string("CUDA layer stage (layers ") + std::to_string(first) + "-" + std::to_string(end - 1) + ") " +
                      what + " failed: " + StatusName(st) + ": " + (detail != nullptr ? detail : "");
    if (st == GUFO_CUDA_DEVICE_LOST) {
      sticky_error = true;
      msg += " (the CUDA device is lost; restart the server)";
      std::fprintf(stderr, "event=cuda_device_lost stage=layers %u-%u\n", first, end - 1);
    }
    if (error != nullptr)
      *error = msg;
    Say("%s", msg.c_str());
    return false;
  }
};

CudaLayerStage::CudaLayerStage(std::unique_ptr<Impl> impl) : impl_(std::move(impl)) {
  first_ = impl_->first;
  end_ = impl_->end;
}

CudaLayerStage::~CudaLayerStage() = default;

std::uint64_t CudaLayerStage::resident_bytes() const {
  return impl_->ops->resident_bytes(impl_->stage);
}

bool CudaLayerStage::MakePlan(const ModelWeights& w, std::uint32_t max_context, std::uint32_t sessions, const char* spec,
                              Plan* plan, std::string* error) {
  const auto fail = [&](std::string message) {
    if (error != nullptr)
      *error = std::move(message);
    return false;
  };
  const Config& c = w.config;
  std::string load_error;
  const gufo_cuda_plugin_v1* api = gufo::cuda::LoadPlugin(&load_error);
  if (api == nullptr)
    return fail("GUFO_CUDA_STAGE: " + load_error);
  if (api->create_layer_stage == nullptr)
    return fail("GUFO_CUDA_STAGE: the CUDA plugin was built without the layer stage");
  const auto plugin_error = [&](const std::string& what, gufo_cuda_status st) {
    const char* detail = api->get_last_error != nullptr ? api->get_last_error() : "";
    return fail("GUFO_CUDA_STAGE: " + what + ": " + StatusName(st) + ": " + (detail != nullptr ? detail : ""));
  };
  const std::uint32_t lowest = std::max<std::uint32_t>(2, c.ple_layer >= 0 ? static_cast<std::uint32_t>(c.ple_layer) + 1 : 1);
  std::int32_t index = 0;
  if (const char* dev = std::getenv("GUFO_CUDA_DEVICE"); dev != nullptr && dev[0] != '\0') {
    if (const auto st = api->select_device_by_uuid_or_pci(dev, &index); st != GUFO_CUDA_OK)
      return plugin_error(std::string("GUFO_CUDA_DEVICE=") + dev + " names no CUDA device", st);
  }
  gufo_cuda_device_info info{};
  info.size = sizeof(info);
  if (const auto st = api->get_device_info(index, &info); st != GUFO_CUDA_OK)
    return plugin_error("cannot query the CUDA device", st);
  std::uint64_t free_bytes = info.free_bytes;
  if (api->query_memory != nullptr) {
    std::uint64_t f = 0, t = 0;
    if (api->query_memory(index, &f, &t) == GUFO_CUDA_OK && f != 0)
      free_bytes = f;
  }
  if (c.num_layers < lowest + 1)
    return fail("GUFO_CUDA_STAGE: the model has too few layers");
  if (c.rope_scaling.Enabled())
    return fail("GUFO_CUDA_STAGE: YaRN scaling is configured, which the stage does not mirror");

  // Exact plan: the plugin reports the sizes of everything that does not depend on the layer range from the very code that
  // allocates (a dry run, no device memory), the weights are laid out by PlannedLayerBytes, every region is rounded to the
  // driver's granularity. The free memory above was read with the context and all kernel modules already loaded. The only
  // headroom is GUFO_CUDA_STAGE_RESERVE_MIB (default 0).
  (void)sessions;  // the stage serves one session
  std::uint32_t wide_rows = 1024;
  if (const char* v = std::getenv("GUFO_CUDA_STAGE_WIDE_ROWS"); v != nullptr && v[0] != '\0')
    wide_rows = static_cast<std::uint32_t>(std::max(0, std::atoi(v)));
  if (wide_rows != 0)
    wide_rows = std::min<std::uint32_t>(16384, std::max<std::uint32_t>(96, wide_rows) / 4 * 4);
  if (api->plan_layer_stage == nullptr)
    return fail("GUFO_CUDA_STAGE: the CUDA plugin cannot plan memory (rebuild it from this source)");
  gufo_cuda_stage_config probe{};
  FillGeometry(&probe, c, max_context, wide_rows);
  gufo_cuda_stage_memory_plan mp{};
  mp.size = sizeof(mp);
  if (const auto st = api->plan_layer_stage(&probe, &mp); st != GUFO_CUDA_OK)
    return plugin_error("cannot plan the stage's memory", st);
  gufo::cuda::BudgetInput in;
  in.free_vram_bytes = free_bytes;
  in.margin_bytes = EnvMiB("GUFO_CUDA_STAGE_RESERVE_MIB", 0) << 20;
  in.alloc_granularity = mp.alloc_granularity;
  in.context_overhead_bytes = (mp.mmq_pool_bytes + mp.alloc_granularity - 1) / mp.alloc_granularity * mp.alloc_granularity;
  const std::uint64_t wide_scratch = mp.wide_scratch_bytes;
  in.scratch_bytes = mp.scratch_bytes + wide_scratch;
  in.sessions = 1;
  in.max_context_tokens = max_context;
  in.kv_bytes_per_token_per_attention_layer = 0;  // the session sizes below include K and V
  const std::uint64_t linear_state = mp.session_linear_bytes;
  const std::uint64_t attention_state = mp.session_attention_bytes;
  const bool automatic = spec == nullptr || spec[0] == '\0' || std::strcmp(spec, "auto") == 0;
  // Auto counts back from the last layer, which stays on the back executor (b < L).
  for (std::uint32_t il = 0; il < (automatic ? c.num_layers - 1 : c.num_layers); ++il) {
    in.layer_weight_bytes.push_back(PlannedLayerBytes(c, w.layers[il], c.IsLinearLayer(il), mp));
    in.layer_kind.push_back(c.IsLinearLayer(il) ? gufo::cuda::LayerKind::kLinear : gufo::cuda::LayerKind::kAttention);
    in.layer_state_bytes_per_session.push_back(c.IsLinearLayer(il) ? linear_state : attention_state);
  }
  gufo::cuda::BudgetResult r;
  if (automatic) {
    // Counted back from the last layer; the first layer of the stage is at least `lowest`.
    in.mode = gufo::cuda::RangeMode::kAuto;
    r = gufo::cuda::ComputeLayerBudget(in);
    if (r.ok && r.first < lowest) {
      in.mode = gufo::cuda::RangeMode::kFixed;
      in.first = lowest;
      in.last = c.num_layers - 1;
      r = gufo::cuda::ComputeLayerBudget(in);
    }
  } else {
    unsigned a = 0, b = 0;
    if (std::sscanf(spec, "%u:%u", &a, &b) != 2 || a >= b)
      return fail(std::string("GUFO_CUDA_STAGE=") + spec + " is not auto or a:b");
    in.mode = gufo::cuda::RangeMode::kFixed;
    in.first = a;
    in.last = b;
    r = gufo::cuda::ComputeLayerBudget(in);
    if (!r.ok)
      return fail("GUFO_CUDA_STAGE=" + std::string(spec) + " does not fit the card: " + r.reason);
    r.first = a;
    r.last = b;
  }
  if (!r.ok)
    return fail("GUFO_CUDA_STAGE: " + r.reason);
  if (r.first < lowest || r.last >= c.num_layers || r.first >= r.last)
    return fail("GUFO_CUDA_STAGE: the range [" + std::to_string(r.first) + "," + std::to_string(r.last) +
                ") must satisfy " + std::to_string(lowest) + " <= a < b < " + std::to_string(c.num_layers));
  plan->first = r.first;
  plan->end = r.last;
  plan->device_index = index;
  plan->card = info.name;
  plan->free_bytes = free_bytes;
  const auto cost = gufo::cuda::CostOfRange(in, plan->first, plan->end);
  plan->weights = cost.weights;
  plan->state = cost.session_state + cost.kv_cache;
  plan->scratch = cost.scratch + cost.context_overhead;
  plan->reserve = cost.margin;
  plan->planned_total = cost.total;
  plan->wide_rows = wide_rows;
  plan->wide_scratch = wide_scratch;
  return true;
}

std::unique_ptr<CudaLayerStage> CudaLayerStage::Create(const DeviceModel& model, const Plan& plan,
                                                       std::uint32_t max_context, std::string* error) {
  const auto fail = [&](std::string message) -> std::unique_ptr<CudaLayerStage> {
    if (error != nullptr)
      *error = std::move(message);
    return nullptr;
  };
  const Config& c = model.config();
  std::string load_error;
  const gufo_cuda_plugin_v1* api = gufo::cuda::LoadPlugin(&load_error);
  if (api == nullptr || api->create_layer_stage == nullptr)
    return fail("GUFO_CUDA_STAGE: " + (api == nullptr ? load_error : std::string("plugin without layer stage")));
  const std::uint32_t a = plan.first;
  const std::uint32_t b = plan.end;
  const std::uint32_t a_first = a, b_end = b;
  std::vector<std::vector<std::uint8_t>> blobs;
  std::vector<gufo_cuda_stage_layer> layer(b - a);
  std::uint64_t copied = 0;
  bool ok = true;
  std::string why;
  const auto t0 = std::chrono::steady_clock::now();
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
  if (!ok)
    return fail("GUFO_CUDA_STAGE: cannot read back the layers' weights: " + why);

  gufo_cuda_stage_config cfg{};
  FillGeometry(&cfg, c, max_context, plan.wide_rows);
  cfg.device_index = plan.device_index;
  cfg.first_layer = a_first;
  cfg.end_layer = b_end;
  cfg.layer = layer.data();
  cfg.planned_bytes = plan.planned_total - plan.reserve;
  const gufo_cuda_stage_ops* ops = nullptr;
  cfg.out_ops = &ops;
  void* stage = nullptr;
  if (const auto st = api->create_layer_stage(&cfg, &stage); st != GUFO_CUDA_OK || stage == nullptr || ops == nullptr) {
    return fail(std::string("GUFO_CUDA_STAGE: cannot create the stage on the CUDA device: ") + StatusName(st) + ": " +
                api->get_last_error());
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
  if (const char* every = std::getenv("GUFO_CUDA_STAGE_LOG_EVERY"); every != nullptr && std::atoi(every) > 0)
    impl->log_every = static_cast<std::uint32_t>(std::atoi(every));
  if (const auto st = ops->create_session(impl->stage, max_context, &impl->sess); st != GUFO_CUDA_OK) {
    std::string message;
    impl->Fail("create_session", st, &message);
    return fail(message);
  }
  const double secs = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  gufo_cuda_stage_stats stats{};
  stats.size = sizeof(stats);
  (void)ops->get_stats(impl->stage, &stats);
  Say("layers [%u,%u) read back %.2f GiB in %.1f s; the stage holds %.2f GiB (weights and scratch) plus %.2f GiB of state "
      "for %u tokens",
      a, b, static_cast<double>(copied) / (1 << 30), secs, static_cast<double>(ops->resident_bytes(impl->stage)) / (1 << 30),
      static_cast<double>(stats.session_bytes) / (1 << 30), max_context);
  std::uint32_t wide = 0;
  if (ops->size >= offsetof(gufo_cuda_stage_ops, max_wide_rows) + sizeof(ops->max_wide_rows) && ops->max_wide_rows != nullptr &&
      ops->forward_wide != nullptr)
    wide = ops->max_wide_rows(impl->stage);
  impl->wide = wide;
  if (wide != 0)
    Say("wide route: up to %u rows per call, %.0f MiB scratch (%.0f MiB planned)", wide,
        static_cast<double>(stats.wide_scratch_bytes) / (1 << 20), static_cast<double>(plan.wide_scratch) / (1 << 20));
  auto result = std::unique_ptr<CudaLayerStage>(new CudaLayerStage(std::move(impl)));
  result->card_ = plan.card;
  result->wide_rows_ = wide;
  return result;
}

bool CudaLayerStage::Bind(const void* session, std::string* error) {
  std::lock_guard lock(impl_->mutex);
  if (impl_->bound != nullptr && impl_->bound != session) {
    if (error != nullptr)
      *error = "the CUDA layer stage serves one session (GUFO_CUDA_STAGE): start the server with one session";
    return false;
  }
  impl_->bound = session;
  return true;
}

void CudaLayerStage::Forget(const void* session) {
  std::lock_guard lock(impl_->mutex);
  if (impl_->bound == session)
    impl_->bound = nullptr;
}

void CudaLayerStage::Reset(const void* session) {
  std::lock_guard lock(impl_->mutex);
  Impl& s = *impl_;
  if (s.bound != session || s.sticky_error)
    return;
  if (s.position != 0 || s.spec_pending) {
    if (s.ops->reset_session(s.stage, s.sess) != GUFO_CUDA_OK) {
      std::string message;
      s.Fail("reset_session", GUFO_CUDA_INTERNAL, &message);
      return;
    }
    ++s.resets;
  }
  s.position = 0;
  s.spec_pending = false;
}

bool CudaLayerStage::ForwardOverlapped(const void* session, std::uint32_t start, std::uint32_t n, float* rows,
                                       const float* next_rows, std::uint32_t next_n,
                                       const std::uint32_t* next_ready, std::uint32_t slot,
                                       std::string* error) {
  {
    std::lock_guard lock(impl_->mutex);
    Impl& s = *impl_;
    static const bool enabled = [] {
      const char* v = std::getenv("GUFO_CUDA_STAGE_COPY_OVERLAP");
      return v == nullptr || std::atoi(v) != 0;
    }();
    if (enabled && s.bound == session && !s.sticky_error && start == s.position && n > kStageRows && n <= s.wide &&
        s.ops->size >= offsetof(gufo_cuda_stage_ops, wide_flush) + sizeof(s.ops->wide_flush) &&
        s.ops->forward_wide_overlap != nullptr) {
      s.positions.resize(n);
      for (std::uint32_t i = 0; i < n; ++i)
        s.positions[i] = start + i;
      const auto t0 = std::chrono::steady_clock::now();
      const auto st = s.ops->forward_wide_overlap(s.stage, s.sess, n, s.positions.data(), rows, rows, next_rows, next_n, next_ready, slot);
      if (st != GUFO_CUDA_OK)
        return s.Fail("forward_wide_overlap", st, error);
      ++s.wide_calls;
      s.wide_rows_done += n;
      s.wide_wall_us += std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count();
      s.position = start + n;
      s.spec_pending = false;
      s.spec_rows = 0;
      return true;
    }
  }
  return Forward(session, start, n, false, rows, error);
}

bool CudaLayerStage::WaitOutput(std::uint32_t slot) {
  const auto* ops = impl_->ops;
  if (ops->size < offsetof(gufo_cuda_stage_ops, wide_flush) + sizeof(ops->wide_flush) || ops->wide_wait == nullptr)
    return true;
  return ops->wide_wait(impl_->stage, slot) == GUFO_CUDA_OK;
}

void CudaLayerStage::Flush() {
  std::lock_guard lock(impl_->mutex);
  const auto* ops = impl_->ops;
  if (ops->size >= offsetof(gufo_cuda_stage_ops, wide_flush) + sizeof(ops->wide_flush) && ops->wide_flush != nullptr)
    ops->wide_flush(impl_->stage);
}

bool CudaLayerStage::Forward(const void* session, std::uint32_t start, std::uint32_t n, bool speculative, float* rows,
                             std::string* error) {
  std::lock_guard lock(impl_->mutex);
  Impl& s = *impl_;
  if (s.bound != session) {
    if (error != nullptr)
      *error = "the CUDA layer stage is bound to another session";
    return false;
  }
  if (s.sticky_error) {
    if (error != nullptr)
      *error = "the CUDA layer stage is dead (the CUDA device was lost); restart the server";
    return false;
  }
  if (start == 0 && s.position != 0) {
    // A fresh sequence on the session (the executor reset its own state).
    if (s.ops->reset_session(s.stage, s.sess) != GUFO_CUDA_OK)
      return s.Fail("reset_session", GUFO_CUDA_INTERNAL, error);
    ++s.resets;
    s.position = 0;
  }
  if (start != s.position) {
    if (error != nullptr)
      *error = "the CUDA layer stage is at position " + std::to_string(s.position) + " but the pass starts at " +
               std::to_string(start) + " (the stage keeps state for the live frontier only; no prefix reuse, snapshot restore or rewind)";
    return false;
  }
  if (speculative && n > kStageRows) {
    if (error != nullptr)
      *error = "the CUDA layer stage cannot verify more than 8 rows at once";
    return false;
  }
  const std::size_t stride = s.hc_dim;
  if (!speculative && n > kStageRows && s.wide != 0) {
    // A prompt chunk: the plugin's wide route in slices of at most `wide` rows (it runs a tail below 96 rows through the
    // 8-row route itself). Residual rows are in place in the pinned hand-over buffer.
    for (std::uint32_t done = 0; done < n;) {
      const std::uint32_t m = std::min(s.wide, n - done);
      s.positions.resize(m);
      for (std::uint32_t i = 0; i < m; ++i)
        s.positions[i] = start + done + i;
      float* chunk = rows + static_cast<std::size_t>(done) * stride;
      const auto t0 = std::chrono::steady_clock::now();
      const auto st = s.ops->forward_wide(s.stage, s.sess, m, s.positions.data(), chunk, chunk, 0U);
      const double us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count();
      if (st != GUFO_CUDA_OK) {
        s.position = start + done;
        return s.Fail("forward_wide", st, error);
      }
      ++s.wide_calls;
      s.wide_rows_done += m;
      s.wide_wall_us += us;
      done += m;
      s.position = start + done;
    }
    s.spec_pending = false;
    s.spec_rows = 0;
    return true;
  }
  for (std::uint32_t done = 0; done < n;) {
    const std::uint32_t m = std::min(kStageRows, n - done);
    s.positions.resize(m);
    for (std::uint32_t i = 0; i < m; ++i)
      s.positions[i] = start + done + i;
    const auto t0 = std::chrono::steady_clock::now();
    float* chunk = rows + static_cast<std::size_t>(done) * stride;
    const auto st = s.ops->forward(s.stage, s.sess, m, s.positions.data(), chunk, chunk,
                                   speculative ? GUFO_CUDA_STAGE_FORWARD_SPECULATIVE : 0U);
    const double us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count();
    if (st != GUFO_CUDA_OK) {
      s.position = start + done;  // the stage may or may not have advanced: the next pass will say so
      return s.Fail("forward", st, error);
    }
    s.wall_us[m] += us;
    ++s.wall_n[m];
    ++s.calls;
    s.rows += m;
    done += m;
    s.position = start + done;
  }
  s.spec_pending = speculative;
  s.spec_rows = speculative ? n : 0;
  if (s.log_every != 0 && ++s.pending_log >= s.log_every) {
    s.pending_log = 0;
    s.Summary("periodic");
  }
  return true;
}

bool CudaLayerStage::RegisterHostBuffer(void* ptr, std::size_t bytes, std::string* error) {
  std::lock_guard lock(impl_->mutex);
  Impl& s = *impl_;
  if (s.wide == 0 || s.ops->register_host_buffer == nullptr)
    return true;  // nothing to speed up
  const auto st = s.ops->register_host_buffer(s.stage, ptr, bytes);
  if (st != GUFO_CUDA_OK) {
    // Not fatal: the plugin stages unregistered buffers through its own pinned memory (one more copy).
    Say("cannot pin a hand-over buffer for the card (%s); wide chunks will be staged", s.ops->last_error(s.stage));
    if (error != nullptr)
      error->clear();
  }
  return true;
}

bool CudaLayerStage::Rollback(const void* session, std::uint32_t keep, std::string* error) {
  std::lock_guard lock(impl_->mutex);
  Impl& s = *impl_;
  if (s.bound != session || !s.spec_pending || keep == 0 || keep > s.spec_rows) {
    if (error != nullptr)
      *error = "CUDA layer stage: rollback outside the pending speculative batch";
    return false;
  }
  s.spec_pending = false;
  if (keep == s.spec_rows)
    return true;
  if (const auto st = s.ops->rollback(s.stage, s.sess, keep); st != GUFO_CUDA_OK)
    return s.Fail("rollback", st, error);
  s.position -= s.spec_rows - keep;
  ++s.rollbacks;
  return true;
}

#else  // built without CUDA support

struct CudaLayerStage::Impl {};

CudaLayerStage::CudaLayerStage(std::unique_ptr<Impl> impl) : impl_(std::move(impl)) {}
CudaLayerStage::~CudaLayerStage() = default;
std::uint64_t CudaLayerStage::resident_bytes() const { return 0; }

bool CudaLayerStage::MakePlan(const ModelWeights&, std::uint32_t, std::uint32_t, const char*, Plan*, std::string* error) {
  if (error != nullptr)
    *error = "GUFO_CUDA_STAGE: this build has no CUDA support (configure with -DGUFO_ENABLE_CUDA=ON)";
  return false;
}
std::unique_ptr<CudaLayerStage> CudaLayerStage::Create(const DeviceModel&, const Plan&, std::uint32_t, std::string* error) {
  if (error != nullptr)
    *error = "GUFO_CUDA_STAGE: this build has no CUDA support (configure with -DGUFO_ENABLE_CUDA=ON)";
  return nullptr;
}
bool CudaLayerStage::Bind(const void*, std::string*) { return false; }
void CudaLayerStage::Forget(const void*) {}
void CudaLayerStage::Reset(const void*) {}
bool CudaLayerStage::Forward(const void*, std::uint32_t, std::uint32_t, bool, float*, std::string*) { return false; }
bool CudaLayerStage::Rollback(const void*, std::uint32_t, std::string*) { return false; }
bool CudaLayerStage::RegisterHostBuffer(void*, std::size_t, std::string*) { return true; }
bool CudaLayerStage::ForwardOverlapped(const void*, std::uint32_t, std::uint32_t, float*, const float*, std::uint32_t,
                                       const std::uint32_t*, std::uint32_t, std::string*) {
  return false;
}
bool CudaLayerStage::WaitOutput(std::uint32_t) { return true; }
void CudaLayerStage::Flush() {}

#endif

}  // namespace gufo::models::qwen4exp::rocm
