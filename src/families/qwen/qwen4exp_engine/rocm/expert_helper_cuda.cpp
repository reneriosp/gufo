#include "src/families/qwen/qwen4exp_engine/rocm/expert_helper_cuda.hpp"

#include <cstdio>
#include <cstdlib>
#include <string>
#include <utility>
#include <vector>

#include "src/families/qwen/qwen4exp_engine/rocm/expert_exchange.hpp"
#include "src/families/qwen/qwen4exp_engine/rocm/expert_mailbox.hpp"
#include "src/families/qwen/qwen4exp_engine/rocm/expert_mailbox_layout.hpp"
#include "src/families/qwen/qwen4exp_engine/rocm/expert_plan.hpp"

// Only the plugin's plain C ABI and the loader cross into this file; no CUDA
// header is ever included on the ROCm side.
#if defined(GUFO_HAVE_CUDA_PLUGIN) && GUFO_HAVE_CUDA_PLUGIN
#include "gufo/cuda_plugin_abi.h"
#include "src/runtime/cuda/memory_plan.hpp"
#include "src/runtime/cuda/plugin_loader.hpp"
#endif

namespace gufo::models::qwen4exp::rocm {

#if defined(GUFO_HAVE_CUDA_PLUGIN) && GUFO_HAVE_CUDA_PLUGIN
namespace {

bool Fail(std::string* error_msg, const std::string& what) {
  if (error_msg != nullptr)
    *error_msg = "expert split (CUDA): " + what;
  return false;
}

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

/// The helper-device role over the plugin's expert helper. Owns what the
/// plugin was given pointers to (layer descriptors, hot ids); the mailbox is
/// owned by the ComposedExpertHelper this is a part of and is destroyed after
/// this object (the plugin's cudaHostUnregister comes first).
class CudaExpertHelperDevice final : public IExpertHelperDevice {
public:
  struct Parts {
    const gufo_cuda_plugin_v1* api{nullptr};
    gufo_cuda_expert_helper* helper{nullptr};
    const gufo_cuda_expert_helper_ops* ops{nullptr};
    ExpertMailbox* mailbox{nullptr};
    int device_index{-1};
    double share{0};
    std::uint32_t layers{0};
    std::uint32_t experts{0};
    std::vector<gufo_cuda_expert_layer_desc> layer_desc;
    std::vector<std::int32_t> hot_ids;    // [layers][hot]
    std::vector<std::int32_t> hot_flags;  // [layers][experts]: local index or -1
  };

  explicit CudaExpertHelperDevice(Parts parts) : p_(std::move(parts)) {
    logged_.assign(std::size_t{p_.layers} * p_.experts, 0);
    if (const char* path = std::getenv("GUFO_EXPERT_DECODE_STATS");
        path != nullptr && path[0] != '\0')
      decode_stats_path_ = path;
  }
  ~CudaExpertHelperDevice() override {
    // The plugin drains its stream and cudaHostUnregisters the mailbox here;
    // only afterwards may the mailbox be unregistered from HIP and unmapped.
    if (p_.helper != nullptr && p_.ops != nullptr && p_.ops->destroy != nullptr)
      p_.ops->destroy(p_.helper);
  }
  CudaExpertHelperDevice(const CudaExpertHelperDevice&) = delete;
  CudaExpertHelperDevice& operator=(const CudaExpertHelperDevice&) = delete;

  [[nodiscard]] int device() const noexcept override { return p_.device_index; }
  [[nodiscard]] std::uint32_t hot_per_layer() const noexcept override {
    return p_.ops->hot_per_layer(p_.helper);
  }
  [[nodiscard]] std::size_t resident_bytes() const noexcept override {
    return static_cast<std::size_t>(p_.ops->resident_bytes(p_.helper));
  }
  [[nodiscard]] std::uint64_t launches() const noexcept override {
    return p_.ops->launches(p_.helper);
  }
  [[nodiscard]] double expected_share() const noexcept override {
    return p_.share;
  }

  // The wide mailbox exists already (the exchange enables first).
  bool EnableWide(std::uint32_t rows, std::string* error_msg) override {
    if (rows == 0 || wide_)
      return true;
    wide_ = true;
    return Check(p_.ops->enable_wide(p_.helper, rows, p_.mailbox->wide_host(),
                                     p_.mailbox->wide_size()),
                 "enable_wide", error_msg);
  }
  bool LaunchWide(std::uint32_t layer, std::uint32_t n,
                  std::string* error_msg) override {
    return Check(p_.ops->launch_wide(p_.helper, layer, n), "launch_wide",
                 error_msg);
  }
  int Rebalance(std::span<const double>, std::uint32_t, std::uint32_t,
                std::string* error_msg) override {
    Fail(error_msg,
         "re-ranking the hot experts is not supported by the CUDA expert "
         "helper in this version");
    return -1;
  }

  bool Launch(std::uint32_t n, std::uint32_t lo, std::uint32_t hi,
              std::string* error_msg) override {
    return Check(p_.ops->launch(p_.helper, n, lo, hi), "launch", error_msg);
  }
  bool Synchronize(std::string* error_msg) override {
    return Check(p_.ops->synchronize(p_.helper), "synchronize", error_msg);
  }
  bool CheckFault(std::string* error_msg) override {
    // Both sides are drained: make every answer count equal its request count
    // so a pass that ended early leaves nothing pending.
    const std::uint32_t stuck = p_.mailbox->ResolveFault();
    if (stuck != 0 && stuck != IExpertHelperExchange::kAbandoned)
      return Fail(error_msg, "layer " + std::to_string(stuck - 1) +
                                 " timed out waiting for the other device");
    return true;
  }
  void Abandon() override {
    // Protocol section 8: fault word = kAbandoned, drain the helper stream,
    // then resolve (counters equalized, fault cleared, no error).
    p_.mailbox->MarkAbandoned();
    std::string ignored;
    (void)Synchronize(&ignored);
    (void)CheckFault(&ignored);
  }

  void NotePass() override {
    if (p_.ops->note_pass != nullptr)
      p_.ops->note_pass(p_.helper);
    if (++passes_ % 256 != 0)
      return;
    const volatile std::uint32_t* picks = p_.mailbox->picks();
    std::uint64_t hot = 0;
    std::uint64_t all = 0;
    for (std::size_t i = 0; i < logged_.size(); ++i) {
      const std::uint32_t now = picks[i];
      const std::uint32_t delta = now - logged_[i];
      logged_[i] = now;
      all += delta;
      if (p_.hot_flags[i] >= 0)
        hot += delta;
    }
    if (all > 0)
      std::fprintf(stderr,
                   "[expert-split] %llu passes: hot experts took %.1f%% of %llu "
                   "decode picks (CUDA helper)\n",
                   static_cast<unsigned long long>(passes_),
                   100.0 * static_cast<double>(hot) / static_cast<double>(all),
                   static_cast<unsigned long long>(all));
    if (!decode_stats_path_.empty()) {
      if (std::FILE* f = std::fopen(decode_stats_path_.c_str(), "w")) {
        std::fprintf(f, "%u %u\n", p_.layers, p_.experts);
        for (std::size_t i = 0; i < logged_.size(); ++i)
          std::fprintf(f, "%u%c", static_cast<unsigned>(picks[i]),
                       (i + 1) % p_.experts == 0 ? '\n' : ' ');
        std::fclose(f);
      }
    }
  }

private:
  bool Check(gufo_cuda_status status, const char* what, std::string* error_msg) {
    if (status == GUFO_CUDA_OK)
      return true;
    const char* detail = p_.ops->last_error != nullptr ? p_.ops->last_error(p_.helper) : "";
    std::string msg = std::string(what) + " failed: " + StatusName(status) + ": " +
                      (detail != nullptr ? detail : "");
    if (status == GUFO_CUDA_DEVICE_LOST)
      msg += " (the CUDA device is lost; restart the server)";
    return Fail(error_msg, msg);
  }

  Parts p_;
  bool wide_{false};
  std::uint64_t passes_{0};
  std::vector<std::uint32_t> logged_;
  std::string decode_stats_path_;
};

}  // namespace

namespace {

// The card the helper goes on, with its free memory.
bool PickDevice(const gufo_cuda_plugin_v1** api_out, std::int32_t* index_out,
                gufo_cuda_device_info* info, std::uint64_t* free_out,
                std::string* error_msg) {
  std::string load_error;
  const gufo_cuda_plugin_v1* api = gufo::cuda::LoadPlugin(&load_error);
  if (api == nullptr)
    return Fail(error_msg, load_error);
  if (api->create_expert_helper == nullptr)
    return Fail(error_msg, "the CUDA plugin was built without the expert helper");
  const auto plugin_error = [&](const char* what, gufo_cuda_status st) {
    const char* detail = api->get_last_error != nullptr ? api->get_last_error() : "";
    Fail(error_msg, std::string(what) + ": " + StatusName(st) + ": " +
                        (detail != nullptr ? detail : ""));
  };

  // Which card.
  std::int32_t index = 0;
  if (const char* spec = std::getenv("GUFO_CUDA_DEVICE");
      spec != nullptr && spec[0] != '\0') {
    if (const auto st = api->select_device_by_uuid_or_pci(spec, &index);
        st != GUFO_CUDA_OK) {
      plugin_error((std::string("GUFO_CUDA_DEVICE=") + spec + " names no CUDA device").c_str(), st);
      return false;
    }
  }
  info->size = sizeof(*info);
  if (const auto st = api->get_device_info(index, info); st != GUFO_CUDA_OK) {
    plugin_error("cannot query the CUDA device", st);
    return false;
  }
  std::uint64_t free_bytes = info->free_bytes;
  if (api->query_memory != nullptr) {
    std::uint64_t f = 0, t = 0;
    if (api->query_memory(index, &f, &t) == GUFO_CUDA_OK && f != 0)
      free_bytes = f;
  }

  *api_out = api;
  *index_out = index;
  *free_out = free_bytes;
  return true;
}

// Options with the helper's own memory added to the reserve.
ExpertHelper::Options PlannedOptions(const Config& c, const ExpertHelper::Options& options) {
  // Hot sets from the byte budget (no HIP device involved). The helper's own memory is computed exactly (fixed buffers,
  // the quantized tier's scratch block, the driver's 2 MiB granule on its two regions, 256-byte alignment of the three
  // tensors per layer); only the user's reserve (default 0) is headroom.
  const std::uint64_t fixed_bytes = gufo::cuda::ExpertHelperFixedBytes(
      c.num_layers, c.num_experts, c.num_experts_used, c.hidden_size, c.expert_ff);
  const std::uint64_t own_bytes =
      fixed_bytes + gufo::cuda::AlignUp(gufo::cuda::kHelperMmqPoolBytes, gufo::cuda::kAllocGranule) +
      2 * gufo::cuda::kAllocGranule + std::uint64_t{3} * gufo::cuda::kRegionAlign * c.num_layers;
  ExpertHelper::Options planned_options = options;
  planned_options.reserve_bytes = options.reserve_bytes + own_bytes;
  return planned_options;
}

}  // namespace

bool PlanCudaExpertHelper(const ModelWeights& weights,
                          const ExpertHelper::Options& options, bool free_main,
                          ExpertPlan* plan, std::string* error_msg) {
  const gufo_cuda_plugin_v1* api = nullptr;
  std::int32_t index = 0;
  gufo_cuda_device_info info{};
  std::uint64_t free_bytes = 0;
  return PickDevice(&api, &index, &info, &free_bytes, error_msg) &&
         ExpertHelper::MakePlanForBudget(weights, PlannedOptions(weights.config, options),
                                         free_main, free_bytes, plan, error_msg);
}

std::unique_ptr<IExpertHelper> CreateCudaExpertHelper(
    const ModelWeights& weights, const ExpertHelper::Options& options,
    std::string* error_msg, std::string* device_name,
    const ExpertPlan* given, const ExpertPlan* drops) {
  const Config& c = weights.config;
  const gufo_cuda_plugin_v1* api = nullptr;
  std::int32_t index = 0;
  gufo_cuda_device_info info{};
  std::uint64_t free_bytes = 0;
  if (!PickDevice(&api, &index, &info, &free_bytes, error_msg))
    return nullptr;
  const auto plugin_error = [&](const char* what, gufo_cuda_status st) {
    const char* detail = api->get_last_error != nullptr ? api->get_last_error() : "";
    Fail(error_msg, std::string(what) + ": " + StatusName(st) + ": " +
                        (detail != nullptr ? detail : ""));
  };
  const ExpertHelper::Options planned_options = PlannedOptions(c, options);
  const std::uint64_t fixed_bytes = gufo::cuda::ExpertHelperFixedBytes(
      c.num_layers, c.num_experts, c.num_experts_used, c.hidden_size, c.expert_ff);
  ExpertPlan plan;
  if (given != nullptr)
    plan = *given;
  else if (!ExpertHelper::MakePlanForBudget(weights, planned_options, /*free_main=*/false,
                                            free_bytes, &plan, error_msg))
    return nullptr;
  const std::uint32_t layers = c.num_layers;
  const std::uint32_t experts = c.num_experts;
  const std::uint32_t hot = plan.hot;

  CudaExpertHelperDevice::Parts parts;
  parts.api = api;
  parts.device_index = index;
  parts.share = plan.share;
  parts.layers = layers;
  parts.experts = experts;
  parts.layer_desc.assign(layers, gufo_cuda_expert_layer_desc{});
  parts.hot_ids.assign(std::size_t{layers} * hot, -1);
  parts.hot_flags.assign(std::size_t{layers} * experts, -1);
  std::vector<bool> wide_ok(layers, false);
  for (std::uint32_t l = 0; l < layers; ++l) {
    if (!plan.served[l])
      continue;
    const LayerWeights& W = weights.layers[l];
    if (W.ffn_gate_exps.data == nullptr || W.ffn_up_exps.data == nullptr ||
        W.ffn_down_exps.data == nullptr) {
      Fail(error_msg, "layer " + std::to_string(l) + ": routed expert tensors have no host data");
      return nullptr;
    }
    gufo_cuda_expert_layer_desc& d = parts.layer_desc[l];
    d.has_experts = 1;
    d.gate_type = static_cast<std::uint32_t>(W.ffn_gate_exps.type);
    d.up_type = static_cast<std::uint32_t>(W.ffn_up_exps.type);
    d.down_type = static_cast<std::uint32_t>(W.ffn_down_exps.type);
    d.gate = W.ffn_gate_exps.data;
    d.up = W.ffn_up_exps.data;
    d.down = W.ffn_down_exps.data;
    d.gate_expert_bytes = W.ffn_gate_exps.RowBytes() * W.ffn_gate_exps.rows;
    d.up_expert_bytes = W.ffn_up_exps.RowBytes() * W.ffn_up_exps.rows;
    d.down_expert_bytes = W.ffn_down_exps.RowBytes() * W.ffn_down_exps.rows;
    wide_ok[l] = W.ffn_gate_exps.type == core::GgmlType::kQ4_K;
    // The list's index is the local index (the exchange numbers them the
    // same way: hot_ids[l][j] is the expert whose local index is j).
    for (std::uint32_t e = 0; e < experts; ++e) {
      const std::int32_t j = plan.local[l][e];
      if (j >= 0) {
        parts.hot_ids[std::size_t{l} * hot + static_cast<std::size_t>(j)] =
            static_cast<std::int32_t>(e);
        parts.hot_flags[std::size_t{l} * experts + e] = j;
      }
    }
  }

  // Shared mailbox (both runtimes register the same pages) and the
  // main-device exchange over it. Declared in teardown-reverse order.
  std::unique_ptr<ExpertMailbox> mailbox = ExpertMailbox::Create(
      ExpertMailboxLayout::Compute(layers, experts, c.num_experts_used,
                                   c.hidden_size, IExpertHelperExchange::kMaxRows),
      ExpertMailbox::Mode::kShared, error_msg);
  if (!mailbox)
    return nullptr;
  int main_device = -1;
  if (hipGetDevice(&main_device) != hipSuccess) {
    Fail(error_msg, "no current HIP device");
    return nullptr;
  }
  ExpertExchangeConfig xc;
  xc.main_device = main_device;
  xc.layers = layers;
  xc.experts = experts;
  xc.used = c.num_experts_used;
  xc.hidden = c.hidden_size;
  xc.hot = hot;
  xc.served = plan.served;
  xc.wide_ok = wide_ok;
  xc.local = plan.local;
  xc.freed = plan.freed;
  if (drops != nullptr)
    xc.main_drops = drops->local;
  xc.helper_khz = 0;  // same tick rate as the main device; each side times itself out
  std::unique_ptr<ExpertExchange> exchange =
      ExpertExchange::Create(*mailbox, xc, error_msg);
  if (!exchange)
    return nullptr;

  std::uint64_t timeout_ms = 4000;
  if (const char* v = std::getenv("GUFO_EXPERT_TIMEOUT_MS");
      v != nullptr && std::atoll(v) > 0)
    timeout_ms = static_cast<std::uint64_t>(std::atoll(v));

  gufo_cuda_expert_helper_config cfg{};
  cfg.size = sizeof(cfg);
  cfg.device_index = index;
  cfg.layers = layers;
  cfg.experts = experts;
  cfg.used = c.num_experts_used;
  cfg.hidden = c.hidden_size;
  cfg.expert_ff = c.expert_ff;
  cfg.max_rows = IExpertHelperExchange::kMaxRows;
  cfg.hot_per_layer = hot;
  cfg.layer = parts.layer_desc.data();
  cfg.hot_ids = parts.hot_ids.data();
  cfg.mailbox = mailbox->host();
  cfg.mailbox_bytes = mailbox->size();
  cfg.timeout_ns = timeout_ms * 1000000ULL;
  // The count was sized to the budget unless the user fixed it.
  cfg.weight_budget_bytes =
      options.hot_per_layer == 0 && free_bytes > planned_options.reserve_bytes
          ? free_bytes - planned_options.reserve_bytes + 2 * gufo::cuda::kAllocGranule
          : 0;
  {
    // What this plan says the helper takes, exactly (see ExpertHelperTotalBytes); the plugin compares it with its measurement.
    std::uint64_t hot_weights = 0;
    for (std::uint32_t l = 0; l < layers; ++l) {
      if (!plan.served[l])
        continue;
      std::uint64_t nhot = 0;
      for (std::uint32_t e = 0; e < experts; ++e)
        nhot += plan.local[l][e] >= 0 ? 1 : 0;
      const gufo_cuda_expert_layer_desc& d = parts.layer_desc[l];
      hot_weights += gufo::cuda::RegionBuffer(nhot * d.gate_expert_bytes) + gufo::cuda::RegionBuffer(nhot * d.up_expert_bytes) +
                     gufo::cuda::RegionBuffer(nhot * d.down_expert_bytes);
    }
    cfg.planned_bytes = gufo::cuda::ExpertHelperTotalBytes(fixed_bytes, hot_weights);
  }
  gufo_cuda_expert_helper* helper = nullptr;
  const gufo_cuda_expert_helper_ops* ops = nullptr;
  if (const auto st = api->create_expert_helper(&cfg, &helper, &ops);
      st != GUFO_CUDA_OK || helper == nullptr || ops == nullptr) {
    plugin_error("cannot create the helper on the CUDA device",
                 st != GUFO_CUDA_OK ? st : GUFO_CUDA_INTERNAL);
    return nullptr;
  }
  parts.helper = helper;
  parts.ops = ops;
  parts.mailbox = mailbox.get();
  if (device_name != nullptr)
    *device_name = info.name;
  return std::make_unique<ComposedExpertHelper>(
      std::move(mailbox), std::move(exchange),
      std::make_unique<CudaExpertHelperDevice>(std::move(parts)));
}

#else  // built without CUDA support

bool PlanCudaExpertHelper(const ModelWeights&, const ExpertHelper::Options&, bool,
                          ExpertPlan*, std::string* error_msg) {
  if (error_msg != nullptr)
    *error_msg =
        "expert split (CUDA): this build has no CUDA support (configure with "
        "-DGUFO_ENABLE_CUDA=ON)";
  return false;
}

std::unique_ptr<IExpertHelper> CreateCudaExpertHelper(
    const ModelWeights&, const ExpertHelper::Options&, std::string* error_msg,
    std::string*, const ExpertPlan*, const ExpertPlan*) {
  if (error_msg != nullptr)
    *error_msg =
        "expert split (CUDA): this build has no CUDA support (configure with "
        "-DGUFO_ENABLE_CUDA=ON)";
  return nullptr;
}

#endif

}  // namespace gufo::models::qwen4exp::rocm
