#include "src/families/qwen/qwen4exp_engine/rocm/expert_helper.hpp"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <numeric>
#include <sstream>
#include <utility>

#include "qwen4exp_mmq.h"
#include "src/families/qwen/qwen4exp_engine/rocm/expert_helper_kernels.hpp"
#include "src/families/qwen/qwen4exp_engine/rocm/kernels.hpp"

namespace gufo::models::qwen4exp::rocm {
namespace {

bool Fail(std::string* error_msg, const std::string& what, hipError_t err) {
  if (error_msg != nullptr)
    *error_msg = "expert helper: " + what + ": " + hipGetErrorString(err);
  return false;
}

bool Fail(std::string* error_msg, const std::string& what) {
  if (error_msg != nullptr)
    *error_msg = "expert helper: " + what;
  return false;
}

class DeviceScope {
public:
  explicit DeviceScope(int device) {
    if (hipGetDevice(&previous_) == hipSuccess && previous_ != device &&
        hipSetDevice(device) == hipSuccess)
      restore_ = true;
  }
  ~DeviceScope() {
    if (restore_)
      (void)hipSetDevice(previous_);
  }
  DeviceScope(const DeviceScope&) = delete;
  DeviceScope& operator=(const DeviceScope&) = delete;

private:
  int previous_{-1};
  bool restore_{false};
};

constexpr std::size_t kLine = 64;

std::size_t RoundUp(std::size_t v, std::size_t to) {
  return (v + to - 1) / to * to;
}

/// Bytes of one expert's matrix in `t`.
std::size_t SlabBytes(const DeviceTensor& t) {
  TensorRef ref;
  ref.type = t.type;
  ref.cols = t.cols;
  return ref.RowBytes() * t.rows;
}

}  // namespace

std::unique_ptr<ExpertHelper> ExpertHelper::Create(const DeviceModel& model,
                                                   const Options& options,
                                                   std::string* error_msg,
                                                   const ModelWeights* host,
                                                   const ExpertPlan* plan) {
  std::unique_ptr<ExpertHelper> h(new ExpertHelper());
  const Config& c = model.config();
  const auto& layers = model.layers();
  if (hipGetDevice(&h->main_device_) != hipSuccess)
    return nullptr;
  int count = 0;
  if (hipGetDeviceCount(&count) != hipSuccess || options.device < 0 ||
      options.device >= count || options.device == h->main_device_) {
    Fail(error_msg, "GUFO_EXPERT_DEVICE must name a second HIP device");
    return nullptr;
  }
  h->device_ = options.device;
  h->layers_ = c.num_layers;
  h->experts_ = c.num_experts;
  h->used_ = c.num_experts_used;
  h->hidden_ = c.hidden_size;
  h->ff_ = c.expert_ff;
  if ((plan == nullptr && layers.size() < c.num_layers) ||
      (plan != nullptr &&
       (host == nullptr || host->layers.size() < c.num_layers)) ||
      h->experts_ == 0 || h->used_ > 32) {
    Fail(error_msg, "unsupported model shape");
    return nullptr;
  }
  // What each layer's routed experts look like, from the main device's
  // tensors or, when the plan left some out of the upload, from the file.
  struct Info {
    bool present{false};
    core::GgmlType gate{}, up{}, down{};
    std::uint32_t gate_rows{0}, down_rows{0}, experts{0};
    std::size_t slab[3]{0, 0, 0};
    const DeviceTensor* dev[3]{nullptr, nullptr, nullptr};
    const TensorRef* ref[3]{nullptr, nullptr, nullptr};
  };
  std::vector<Info> info(h->layers_);
  for (std::uint32_t l = 0; l < h->layers_; ++l) {
    Info& I = info[l];
    if (plan != nullptr) {
      const LayerWeights& W = host->layers[l];
      I.ref[0] = &W.ffn_gate_exps;
      I.ref[1] = &W.ffn_up_exps;
      I.ref[2] = &W.ffn_down_exps;
      I.present = !W.ffn_gate_exps.empty() && !W.ffn_up_exps.empty() &&
                  !W.ffn_down_exps.empty();
      I.gate = W.ffn_gate_exps.type;
      I.up = W.ffn_up_exps.type;
      I.down = W.ffn_down_exps.type;
      I.gate_rows = static_cast<std::uint32_t>(W.ffn_gate_exps.rows);
      I.down_rows = static_cast<std::uint32_t>(W.ffn_down_exps.rows);
      I.experts = static_cast<std::uint32_t>(W.ffn_gate_exps.experts);
      for (int t = 0; t < 3; ++t)
        I.slab[t] = I.ref[t]->RowBytes() * I.ref[t]->rows;
    } else {
      const DeviceLayer& L = layers[l];
      I.dev[0] = &L.ffn_gate_exps;
      I.dev[1] = &L.ffn_up_exps;
      I.dev[2] = &L.ffn_down_exps;
      I.present = !L.ffn_gate_exps.empty() && !L.ffn_up_exps.empty() &&
                  !L.ffn_down_exps.empty();
      I.gate = L.ffn_gate_exps.type;
      I.up = L.ffn_up_exps.type;
      I.down = L.ffn_down_exps.type;
      I.gate_rows = L.ffn_gate_exps.rows;
      I.down_rows = L.ffn_down_exps.rows;
      I.experts = L.ffn_gate_exps.experts;
      for (int t = 0; t < 3; ++t)
        I.slab[t] = SlabBytes(*I.dev[t]);
    }
  }
  // Which layers have routed experts the kernels can read, and what one
  // expert costs across all of them.
  h->served_.assign(h->layers_, false);
  h->wide_ok_.assign(h->layers_, false);
  std::size_t per_expert_all = 0;
  for (std::uint32_t l = 0; l < h->layers_; ++l) {
    const Info& I = info[l];
    const bool types_ok =
        (I.gate == core::GgmlType::kQ4_K || I.gate == core::GgmlType::kQ5_K) &&
        I.up == I.gate &&
        (I.down == core::GgmlType::kQ5_1 || I.down == core::GgmlType::kQ8_0);
    if (I.present && types_ok && I.experts == h->experts_ &&
        I.gate_rows == h->ff_ && I.down_rows == h->hidden_) {
      h->served_[l] = true;
      h->wide_ok_[l] = I.gate == core::GgmlType::kQ4_K;
      per_expert_all += I.slab[0] + I.slab[1] + I.slab[2];
    }
  }
  if (per_expert_all == 0) {
    Fail(error_msg,
         "no layer has routed experts in a supported format (the helper serves "
         "Q4_K/Q5_K gate and up with Q5_1/Q8_0 down; Qwen4-35B-A3B's "
         "Q5_K/Q6_K down experts are not served, and one card holds that "
         "model anyway)");
    return nullptr;
  }

  DeviceScope helper_scope(h->device_);
  if (qwen4exp_mmq_init(h->device_) != 0) {
    Fail(error_msg, "quantized GEMM initialization failed on the helper");
    return nullptr;
  }
  std::size_t free_bytes = 0;
  std::size_t total_bytes = 0;
  if (hipMemGetInfo(&free_bytes, &total_bytes) != hipSuccess) {
    Fail(error_msg, "cannot query the helper's memory");
    return nullptr;
  }
  std::uint32_t hot = plan != nullptr ? plan->hot : options.hot_per_layer;
  if (hot == 0) {
    const std::size_t budget = free_bytes > options.reserve_bytes
                                   ? free_bytes - options.reserve_bytes
                                   : 0;
    hot = static_cast<std::uint32_t>(
        std::min<std::size_t>(h->experts_, budget / per_expert_all));
  }
  hot = std::min(hot, h->experts_);
  if (hot == 0) {
    Fail(error_msg, "no expert fits the helper's memory");
    return nullptr;
  }
  h->hot_ = hot;

  // Rank each layer's experts by the histogram.
  std::vector<std::uint64_t> histogram;
  if (plan == nullptr && !options.hot_file.empty()) {
    std::ifstream in(options.hot_file);
    std::uint32_t file_layers = 0;
    std::uint32_t file_experts = 0;
    if (!(in >> file_layers >> file_experts) || file_layers < h->layers_ ||
        file_experts != h->experts_) {
      Fail(error_msg, "cannot use the routing histogram " + options.hot_file);
      return nullptr;
    }
    histogram.resize(std::size_t{file_layers} * file_experts);
    for (auto& v : histogram)
      if (!(in >> v)) {
        Fail(error_msg, "short routing histogram " + options.hot_file);
        return nullptr;
      }
  }
  std::vector<std::int32_t> map(std::size_t{h->layers_} * h->experts_, -1);
  std::vector<std::vector<std::uint32_t>> hot_sets(h->layers_);
  double covered = 0;
  double total_picks = 0;
  for (std::uint32_t l = 0; l < h->layers_; ++l) {
    std::vector<std::uint32_t> order(h->experts_);
    std::iota(order.begin(), order.end(), 0U);
    if (!histogram.empty()) {
      const auto* row = histogram.data() + std::size_t{l} * h->experts_;
      std::stable_sort(
          order.begin(), order.end(),
          [&](std::uint32_t a, std::uint32_t b) { return row[a] > row[b]; });
      for (std::uint32_t e = 0; e < h->experts_; ++e) {
        total_picks += static_cast<double>(row[e]);
        if (std::find(order.begin(), order.begin() + hot, e) !=
            order.begin() + hot)
          covered += static_cast<double>(row[e]);
      }
    }
    if (plan != nullptr) {
      // The plan fixed the sets (the upload already left them out).
      order.clear();
      for (std::uint32_t e = 0; e < h->experts_; ++e)
        if (h->served_[l] && plan->local[l][e] >= 0)
          order.push_back(e);
      order.resize(h->served_[l] ? hot : 0);
    } else {
      order.resize(hot);
      std::sort(order.begin(), order.end());
    }
    for (std::uint32_t j = 0; j < order.size(); ++j)
      map[std::size_t{l} * h->experts_ + order[j]] =
          static_cast<std::int32_t>(j);
    hot_sets[l] = std::move(order);
  }
  h->share_ = plan != nullptr ? plan->share
                              : (total_picks > 0 ? covered / total_picks : 0.0);

  // Pinned memory shared by both devices: counters, then per-layer mailboxes.
  const std::size_t in_bytes =
      RoundUp(std::size_t{kMaxRows} * (h->hidden_ + 2 * h->used_) * 4, kLine);
  const std::size_t out_bytes =
      RoundUp(std::size_t{kMaxRows} * h->hidden_ * 4, kLine);
  h->flags_offset_ = 0;
  h->fault_offset_ = RoundUp(std::size_t{h->layers_} * 2 * kLine, kLine);
  h->picks_offset_ = h->fault_offset_ + kLine;
  h->waited_offset_ =
      h->picks_offset_ +
      RoundUp(std::size_t{h->layers_} * h->experts_ * sizeof(std::uint32_t),
              kLine);
  h->wide_waited_offset_ = h->waited_offset_ + kLine;
  h->mailbox_offset_ = h->wide_waited_offset_ + kLine;
  h->mailbox_stride_ = in_bytes;
  h->out_offset_ = h->mailbox_offset_ + std::size_t{h->layers_} * in_bytes;
  const std::size_t pinned_bytes =
      h->out_offset_ + std::size_t{h->layers_} * out_bytes;
  void* pinned = nullptr;
  if (const auto err = hipHostMalloc(
          &pinned, pinned_bytes,
          hipHostMallocPortable | hipHostMallocMapped | hipHostMallocCoherent);
      err != hipSuccess) {
    Fail(error_msg, "pinned exchange memory", err);
    return nullptr;
  }
  h->pinned_ = static_cast<char*>(pinned);
  std::memset(h->pinned_, 0, pinned_bytes);
  if (const auto err = hipHostGetDevicePointer(
          reinterpret_cast<void**>(&h->pinned_helper_), h->pinned_, 0);
      err != hipSuccess) {
    Fail(error_msg, "mapped exchange memory (helper)", err);
    return nullptr;
  }
  {
    DeviceScope main_scope(h->main_device_);
    if (const auto err = hipHostGetDevicePointer(
            reinterpret_cast<void**>(&h->pinned_main_), h->pinned_, 0);
        err != hipSuccess) {
      Fail(error_msg, "mapped exchange memory (main)", err);
      return nullptr;
    }
    const std::size_t map_bytes = map.size() * sizeof(std::int32_t);
    if (const auto err =
            hipMalloc(reinterpret_cast<void**>(&h->map_main_), map_bytes);
        err != hipSuccess) {
      Fail(error_msg, "main expert map", err);
      return nullptr;
    }
    if (const auto err = hipMemcpy(h->map_main_, map.data(), map_bytes,
                                   hipMemcpyHostToDevice);
        err != hipSuccess) {
      Fail(error_msg, "main expert map upload", err);
      return nullptr;
    }
    if (hipMalloc(reinterpret_cast<void**>(&h->arrived_main_), 64) !=
            hipSuccess ||
        hipMemset(h->arrived_main_, 0, 64) != hipSuccess) {
      Fail(error_msg, "main arrival counter");
      return nullptr;
    }
    // The main device's numbering: the experts it keeps, in order, in a layer
    // whose upload left the hot ones out; the expert's own id elsewhere.
    std::vector<std::int32_t> cold(map.size());
    for (std::uint32_t l = 0; l < h->layers_; ++l) {
      std::int32_t next = 0;
      for (std::uint32_t e = 0; e < h->experts_; ++e) {
        const bool freed = plan != nullptr && plan->Freed(l);
        const bool is_hot = map[std::size_t{l} * h->experts_ + e] >= 0;
        cold[std::size_t{l} * h->experts_ + e] =
            freed ? (is_hot ? -1 : next++) : static_cast<std::int32_t>(e);
      }
      if (plan != nullptr && plan->Freed(l) && !h->served_[l]) {
        Fail(error_msg, "a freed layer cannot be served by the helper");
        return nullptr;
      }
    }
    const std::size_t cold_bytes = cold.size() * sizeof(std::int32_t);
    if (hipMalloc(reinterpret_cast<void**>(&h->cold_main_), cold_bytes) !=
            hipSuccess ||
        hipMemcpy(h->cold_main_, cold.data(), cold_bytes,
                  hipMemcpyHostToDevice) != hipSuccess) {
      Fail(error_msg, "main cold-expert map");
      return nullptr;
    }
  }
  {
    const std::size_t map_bytes = map.size() * sizeof(std::int32_t);
    if (hipMalloc(reinterpret_cast<void**>(&h->map_helper_), map_bytes) !=
            hipSuccess ||
        hipMemcpy(h->map_helper_, map.data(), map_bytes,
                  hipMemcpyHostToDevice) != hipSuccess) {
      Fail(error_msg, "helper expert map");
      return nullptr;
    }
  }
  const auto alloc = [&](void** p, std::size_t bytes, const char* what) {
    if (const auto err = hipMalloc(p, bytes); err != hipSuccess)
      return Fail(error_msg, what, err);
    h->allocations_.push_back(*p);
    return true;
  };
  const std::size_t rows_used = std::size_t{kMaxRows} * h->used_;
  if (!alloc(reinterpret_cast<void**>(&h->x_),
             std::size_t{kMaxRows} * h->hidden_ * 4, "helper rows") ||
      !alloc(reinterpret_cast<void**>(&h->w_), rows_used * 4,
             "helper weights") ||
      !alloc(reinterpret_cast<void**>(&h->gate_e_), rows_used * h->ff_ * 4,
             "helper gate output") ||
      !alloc(reinterpret_cast<void**>(&h->down_e_), rows_used * h->hidden_ * 4,
             "helper down output") ||
      !alloc(reinterpret_cast<void**>(&h->ids_hot_), rows_used * 4,
             "helper ids") ||
      !alloc(reinterpret_cast<void**>(&h->arrived_), 64, "helper counter"))
    return nullptr;
  if (hipMemset(h->arrived_, 0, 64) != hipSuccess ||
      hipStreamCreateWithFlags(&h->stream_, hipStreamNonBlocking) !=
          hipSuccess) {
    Fail(error_msg, "helper stream");
    return nullptr;
  }
  int khz_main = 0;
  int khz_helper = 0;
  if (hipDeviceGetAttribute(&khz_helper, hipDeviceAttributeWallClockRate,
                            h->device_) != hipSuccess ||
      hipDeviceGetAttribute(&khz_main, hipDeviceAttributeWallClockRate,
                            h->main_device_) != hipSuccess ||
      khz_main <= 0 || khz_helper <= 0) {
    khz_main = khz_helper = 100000;
  }
  // The timeout is in each device's own wall-clock ticks.
  // GUFO_EXPERT_TIMEOUT_MS: how long a spin may wait for the other device.
  std::uint64_t timeout_ms = 4000;
  if (const char* v = std::getenv("GUFO_EXPERT_TIMEOUT_MS");
      v != nullptr && std::atoll(v) > 0)
    timeout_ms = static_cast<std::uint64_t>(std::atoll(v));
  h->timeout_ticks_ = timeout_ms * std::min(khz_main, khz_helper);
  h->ticks_per_us_ = khz_main / 1000.0;

  // Copy the hot experts: from the main device's tensors, through a pinned
  // staging buffer (a direct copy between the two cards faults).
  void* staging = nullptr;
  std::size_t staging_bytes = 0;
  for (std::uint32_t l = 0; l < h->layers_; ++l)
    if (h->served_[l])
      staging_bytes = std::max<std::size_t>(
          {staging_bytes, hot * info[l].slab[0], hot * info[l].slab[2]});
  if (hipHostMalloc(&staging, staging_bytes, hipHostMallocPortable) !=
      hipSuccess) {
    Fail(error_msg, "staging memory");
    return nullptr;
  }
  struct StagingFree {
    void* p;
    ~StagingFree() { (void)hipHostFree(p); }
  } staging_free{staging};
  if (const char* path = std::getenv("GUFO_EXPERT_DECODE_STATS");
      path != nullptr && path[0] != '\0')
    h->decode_stats_path_ = path;
  h->logged_.assign(std::size_t{h->layers_} * h->experts_, 0);
  h->hot_flags_ = std::move(map);
  // Re-ranking starts from the calibration histogram (scaled to a modest
  // weight per layer so a few hundred real passes outvote it).
  h->scores_.assign(std::size_t{h->layers_} * h->experts_, 0.0);
  if (!histogram.empty()) {
    for (std::uint32_t l = 0; l < h->layers_; ++l) {
      double total = 0;
      const auto* row = histogram.data() + std::size_t{l} * h->experts_;
      for (std::uint32_t e = 0; e < h->experts_; ++e)
        total += static_cast<double>(row[e]);
      if (total > 0)
        for (std::uint32_t e = 0; e < h->experts_; ++e)
          h->scores_[std::size_t{l} * h->experts_ + e] =
              static_cast<double>(row[e]) / total * 50000.0;
    }
  }
  if (const char* v = std::getenv("GUFO_EXPERT_ADAPT");
      v != nullptr && plan == nullptr)
    h->adapt_ = std::atoi(v) != 0;
  {
    std::size_t biggest = 0;
    for (std::uint32_t l = 0; l < h->layers_; ++l)
      if (h->served_[l])
        biggest = std::max({biggest, info[l].slab[0], info[l].slab[2]});
    if (hipHostMalloc(&h->swap_staging_, biggest, hipHostMallocPortable) !=
        hipSuccess) {
      Fail(error_msg, "swap staging memory");
      return nullptr;
    }
  }
  h->layer_.resize(h->layers_);
  for (std::uint32_t l = 0; l < h->layers_; ++l) {
    if (!h->served_[l])
      continue;
    const Info& I = info[l];
    Layer& dst = h->layer_[l];
    dst.gate_type = static_cast<int>(I.gate);
    dst.down_type = static_cast<int>(I.down);
    void** const outs[3] = {&dst.gate, &dst.up, &dst.down};
    for (int t = 0; t < 3; ++t) {
      const std::size_t slab = I.slab[t];
      dst.slab[t] = slab;
      dst.source[t] = plan == nullptr ? I.dev[t]->data : nullptr;
      if (!alloc(outs[t], hot * slab, "hot expert weights"))
        return nullptr;
      if (plan != nullptr) {
        // From the mapped model file: no copy of these experts on the main
        // device exists.
        for (std::uint32_t j = 0; j < hot; ++j)
          std::memcpy(static_cast<char*>(staging) + j * slab,
                      I.ref[t]->Expert(hot_sets[l][j]), slab);
      } else {
        DeviceScope main_scope(h->main_device_);
        for (std::uint32_t j = 0; j < hot; ++j) {
          const auto* from =
              static_cast<const char*>(I.dev[t]->data) + slab * hot_sets[l][j];
          if (const auto err = hipMemcpy(static_cast<char*>(staging) + j * slab,
                                         from, slab, hipMemcpyDeviceToHost);
              err != hipSuccess) {
            Fail(error_msg, "hot expert read", err);
            return nullptr;
          }
        }
      }
      if (const auto err =
              hipMemcpy(*outs[t], staging, hot * slab, hipMemcpyHostToDevice);
          err != hipSuccess) {
        Fail(error_msg, "hot expert upload", err);
        return nullptr;
      }
      h->bytes_ += hot * slab;
    }
  }
  // Grow the quantized GEMM arenas now: capture cannot allocate. A request
  // with every slot inactive touches the same shapes as a real one.
  {
    std::vector<std::int32_t> none(rows_used, -1);
    std::int32_t* ids = h->ids_hot_;
    if (hipMemcpy(ids, none.data(), rows_used * 4, hipMemcpyHostToDevice) !=
        hipSuccess) {
      Fail(error_msg, "helper warm-up");
      return nullptr;
    }
    std::uint32_t first = 0;
    while (first < h->layers_ && !h->served_[first])
      ++first;
    std::uint32_t first_wide = 0;
    while (first_wide < h->layers_ && !h->wide_ok_[first_wide])
      ++first_wide;
    for (std::uint32_t n = 1; n <= kMaxRows; ++n) {
      if (n > kNarrowRows && first_wide == h->layers_)
        break;
      const Layer& w = h->layer_[n > kNarrowRows ? first_wide : first];
      if (qwen4exp_mmq_moe_gated_vec(
              w.gate_type, w.gate, w.up, h->x_, ids, h->gate_e_,
              static_cast<int>(h->ff_), static_cast<int>(h->hidden_),
              static_cast<int>(n), static_cast<int>(std::max(hot, h->used_)),
              static_cast<int>(h->used_), h->stream_) != 0 ||
          qwen4exp_mmq_moe_vec(w.down_type, w.down, h->gate_e_, ids, h->down_e_,
                          static_cast<int>(h->hidden_),
                          static_cast<int>(h->ff_),
                          static_cast<int>(n * h->used_),
                          static_cast<int>(std::max(hot, h->used_)), 1,
                          h->stream_, nullptr, nullptr) != 0) {
        Fail(error_msg, "helper warm-up kernels failed");
        return nullptr;
      }
    }
    if (hipStreamSynchronize(h->stream_) != hipSuccess) {
      Fail(error_msg, "helper warm-up sync");
      return nullptr;
    }
  }
  return h;
}

ExpertHelper::~ExpertHelper() {
  {
    DeviceScope scope(device_);
    if (stream_ != nullptr)
      (void)hipStreamSynchronize(stream_);
    for (auto& [key, exec] : graphs_)
      (void)hipGraphExecDestroy(exec);
    for (void* p : allocations_)
      (void)hipFree(p);
    if (map_helper_ != nullptr)
      (void)hipFree(map_helper_);
    if (stream_ != nullptr)
      (void)hipStreamDestroy(stream_);
  }
  if (map_main_ != nullptr) {
    DeviceScope scope(main_device_);
    (void)hipFree(map_main_);
    if (arrived_main_ != nullptr)
      (void)hipFree(arrived_main_);
    if (cold_main_ != nullptr)
      (void)hipFree(cold_main_);
  }
  if (pinned_ != nullptr)
    (void)hipHostFree(pinned_);
  if (swap_staging_ != nullptr)
    (void)hipHostFree(swap_staging_);
}

void ExpertHelper::Post(std::uint32_t layer, const float* x,
                        const std::int32_t* ids, const float* weights,
                        std::int32_t* ids_cold, std::uint32_t n,
                        hipStream_t stream) const {
  auto* counters = reinterpret_cast<std::uint32_t*>(
      pinned_main_ + flags_offset_ + std::size_t{layer} * 2 * kLine);
  auto* mailbox = reinterpret_cast<float*>(
      pinned_main_ + mailbox_offset_ + std::size_t{layer} * mailbox_stride_);
  expert_helper::PostKernelLaunch(
      x, ids, weights, map_main_ + std::size_t{layer} * experts_,
      cold_main_ + std::size_t{layer} * experts_, ids_cold, mailbox, counters,
      reinterpret_cast<std::uint32_t*>(pinned_main_ + picks_offset_) +
          std::size_t{layer} * experts_,
      arrived_main_, n, hidden_, used_, stream);
}

void ExpertHelper::WaitAdd(std::uint32_t layer, float* out, std::uint32_t n,
                           hipStream_t stream) const {
  auto* counters = reinterpret_cast<std::uint32_t*>(
      pinned_main_ + flags_offset_ + std::size_t{layer} * 2 * kLine);
  const std::size_t out_stride =
      RoundUp(std::size_t{kMaxRows} * hidden_ * 4, kLine);
  const auto* partial = reinterpret_cast<const float*>(
      pinned_main_ + out_offset_ + std::size_t{layer} * out_stride);
  auto* fault = reinterpret_cast<std::uint32_t*>(pinned_main_ + fault_offset_);
  expert_helper::WaitAddKernelLaunch(
      out, partial, counters,
      reinterpret_cast<const std::uint32_t*>(
          reinterpret_cast<const char*>(counters) + kLine),
      fault,
      reinterpret_cast<unsigned long long*>(pinned_main_ + waited_offset_),
      layer, n, hidden_, timeout_ticks_, stream);
}

bool ExpertHelper::Body(std::uint32_t n, std::uint32_t lo, std::uint32_t hi,
                        std::string* error_msg) {
  const std::size_t out_stride =
      RoundUp(std::size_t{kMaxRows} * hidden_ * 4, kLine);
  auto* fault =
      reinterpret_cast<std::uint32_t*>(pinned_helper_ + fault_offset_);
  for (std::uint32_t l = lo; l < hi; ++l) {
    if (!Serves(l, n))
      continue;
    auto* counters = reinterpret_cast<std::uint32_t*>(
        pinned_helper_ + flags_offset_ + std::size_t{l} * 2 * kLine);
    auto* answers = reinterpret_cast<std::uint32_t*>(
        reinterpret_cast<char*>(counters) + kLine);
    const auto* mailbox = reinterpret_cast<const float*>(
        pinned_helper_ + mailbox_offset_ + std::size_t{l} * mailbox_stride_);
    auto* partial = reinterpret_cast<float*>(pinned_helper_ + out_offset_ +
                                             std::size_t{l} * out_stride);
    expert_helper::BeginKernelLaunch(mailbox, counters, answers, fault,
                                     map_helper_ + std::size_t{l} * experts_,
                                     x_, ids_hot_, w_, l, n, hidden_, used_,
                                     experts_, timeout_ticks_, stream_);
    const Layer& w = layer_[l];
    if (qwen4exp_mmq_moe_gated_vec(w.gate_type, w.gate, w.up, x_, ids_hot_, gate_e_,
                              static_cast<int>(ff_), static_cast<int>(hidden_),
                              static_cast<int>(n),
                              static_cast<int>(std::max(hot_, used_)),
                              static_cast<int>(used_), stream_) != 0 ||
        qwen4exp_mmq_moe_vec(w.down_type, w.down, gate_e_, ids_hot_, down_e_,
                        static_cast<int>(hidden_), static_cast<int>(ff_),
                        static_cast<int>(n * used_),
                        static_cast<int>(std::max(hot_, used_)), 1, stream_,
                        nullptr, nullptr) != 0)
      return Fail(error_msg, "expert kernels failed");
    expert_helper::FinishKernelLaunch(down_e_, w_, ids_hot_, partial, answers,
                                      arrived_, n, hidden_, used_, stream_);
  }
  return true;
}

bool ExpertHelper::Launch(std::uint32_t n, std::uint32_t lo, std::uint32_t hi,
                          std::string* error_msg) {
  if (n == 0 || n > kMaxRows || hi > layers_ || lo >= hi)
    return Fail(error_msg, "pass shape outside the helper's limits");
  // GUFO_EXPERT_DEBUG_DROP=N: the Nth launch is skipped, so the main
  // device's wait times out (tests the recovery).
  static const unsigned drop = [] {
    const char* v = std::getenv("GUFO_EXPERT_DEBUG_DROP");
    return v != nullptr ? static_cast<unsigned>(std::atoi(v)) : 0U;
  }();
  static unsigned launches = 0;
  if (drop != 0 && ++launches == drop)
    return true;
  static const bool trace = std::getenv("GUFO_EXPERT_TRACE") != nullptr;
  if (trace) {
    std::fprintf(stderr,
                 "[expert-trace] launch n=%u layers [%u,%u) #%llu counters", n,
                 lo, hi, static_cast<unsigned long long>(launched_ + 1));
    for (std::uint32_t l = 0; l < layers_; ++l) {
      const auto* c = reinterpret_cast<const volatile std::uint32_t*>(
          pinned_ + flags_offset_ + std::size_t{l} * 2 * kLine);
      std::fprintf(stderr, " L%u:%u/%u", l, c[0], c[kLine / 4]);
    }
    std::fprintf(stderr, "\n");
  }
  DeviceScope scope(device_);
  const auto key = std::make_tuple(n, lo, hi);
  auto it = graphs_.find(key);
  if (it == graphs_.end()) {
    hipGraph_t captured = nullptr;
    if (const auto err =
            hipStreamBeginCapture(stream_, hipStreamCaptureModeThreadLocal);
        err != hipSuccess)
      return Fail(error_msg, "capture", err);
    const bool ok = Body(n, lo, hi, error_msg);
    const auto end = hipStreamEndCapture(stream_, &captured);
    if (!ok || end != hipSuccess) {
      if (captured != nullptr)
        (void)hipGraphDestroy(captured);
      return ok ? Fail(error_msg, "capture end", end) : false;
    }
    hipGraphExec_t exec = nullptr;
    const auto inst = hipGraphInstantiate(&exec, captured, nullptr, nullptr, 0);
    (void)hipGraphDestroy(captured);
    if (inst != hipSuccess)
      return Fail(error_msg, "graph instantiate", inst);
    it = graphs_.emplace(key, exec).first;
  }
  if (const auto err = hipGraphLaunch(it->second, stream_); err != hipSuccess)
    return Fail(error_msg, "graph launch", err);
  ++launched_;
  return true;
}

bool ExpertHelper::Synchronize(std::string* error_msg) {
  DeviceScope scope(device_);
  if (const auto err = hipStreamSynchronize(stream_); err != hipSuccess)
    return Fail(error_msg, "stream", err);
  return true;
}

void ExpertHelper::NotePass() {
  if (++passes_ % 256 != 0)
    return;
  const auto* picks =
      reinterpret_cast<const volatile std::uint32_t*>(pinned_ + picks_offset_);
  std::uint64_t hot = 0;
  std::uint64_t all = 0;
  for (std::size_t i = 0; i < logged_.size(); ++i) {
    const std::uint32_t now = picks[i];
    const std::uint32_t delta = now - logged_[i];
    logged_[i] = now;
    scores_[i] = scores_[i] * 0.95 + static_cast<double>(delta);
    all += delta;
    if (hot_flags_[i] >= 0)
      hot += delta;
  }
  const std::uint64_t waited = *reinterpret_cast<const volatile std::uint64_t*>(
      pinned_ + waited_offset_);
  const double wait_us =
      static_cast<double>(waited - waited_logged_) / ticks_per_us_ / 256.0;
  waited_logged_ = waited;
  if (all > 0)
    std::fprintf(stderr,
                 "[expert-split] %llu passes: hot experts took %.1f%% of %llu "
                 "decode picks; the main device waited %.0f us per pass for "
                 "the helper\n",
                 static_cast<unsigned long long>(passes_),
                 100.0 * static_cast<double>(hot) / static_cast<double>(all),
                 static_cast<unsigned long long>(all), wait_us);
  if (!decode_stats_path_.empty()) {
    if (std::FILE* f = std::fopen(decode_stats_path_.c_str(), "w")) {
      std::fprintf(f, "%u %u\n", layers_, experts_);
      for (std::size_t i = 0; i < logged_.size(); ++i)
        std::fprintf(f, "%u%c", static_cast<unsigned>(picks[i]),
                     (i + 1) % experts_ == 0 ? '\n' : ' ');
      std::fclose(f);
    }
  }
  if (adapt_) {
    // Re-rank by the decayed picks, a few layers at a time (each swap copies
    // about 3 MB), here between two passes.
    std::string error;
    const auto begun = std::chrono::steady_clock::now();
    const int swapped = Rebalance(scores_, 12, 40, &error);
    if (swapped < 0)
      std::fprintf(stderr, "[expert-split] re-ranking failed: %s\n",
                   error.c_str());
    else if (swapped > 0)
      std::fprintf(stderr,
                   "[expert-split] re-ranked: %d experts swapped in %.0f ms\n",
                   swapped,
                   std::chrono::duration<double, std::milli>(
                       std::chrono::steady_clock::now() - begun)
                       .count());
  }
}

int ExpertHelper::Rebalance(std::span<const double> scores,
                            std::uint32_t max_layers, std::uint32_t max_swaps,
                            std::string* error_msg) {
  if (scores.size() != std::size_t{layers_} * experts_) {
    Fail(error_msg, "rebalance: wrong score table size");
    return -1;
  }
  for (const Layer& w : layer_)
    if (w.source[0] == nullptr && w.gate != nullptr) {
      Fail(error_msg,
           "rebalance: the main device holds no copy of the experts");
      return -1;
    }
  struct Plan {
    std::uint32_t layer;
    double gain;
    std::vector<std::pair<std::uint32_t, std::uint32_t>> swaps;  // out, in
  };
  std::vector<Plan> plans;
  for (std::uint32_t l = 0; l < layers_; ++l) {
    if (!served_[l])
      continue;
    const double* row = scores.data() + std::size_t{l} * experts_;
    const auto* local = hot_flags_.data() + std::size_t{l} * experts_;
    double total = 0;
    std::vector<std::uint32_t> in;
    std::vector<std::uint32_t> out;
    for (std::uint32_t e = 0; e < experts_; ++e) {
      total += row[e];
      (local[e] >= 0 ? out : in).push_back(e);
    }
    if (total <= 0)
      continue;
    // Best outsiders first; weakest members first.
    std::sort(in.begin(), in.end(),
              [&](auto a, auto b) { return row[a] > row[b]; });
    std::sort(out.begin(), out.end(),
              [&](auto a, auto b) { return row[a] < row[b]; });
    Plan plan{l, 0.0, {}};
    for (std::size_t i = 0;
         i < in.size() && i < out.size() && plan.swaps.size() < max_swaps;
         ++i) {
      // A swap must clearly pay: the newcomer beats the member by 10%.
      if (row[in[i]] <= row[out[i]] * 1.1 + 1e-9)
        break;
      plan.gain += (row[in[i]] - row[out[i]]) / total;
      plan.swaps.emplace_back(out[i], in[i]);
    }
    if (plan.gain >= 0.005)
      plans.push_back(std::move(plan));
  }
  std::sort(plans.begin(), plans.end(),
            [](const Plan& a, const Plan& b) { return a.gain > b.gain; });
  if (plans.size() > max_layers)
    plans.resize(max_layers);
  int swapped = 0;
  for (const Plan& plan : plans) {
    const Layer& w = layer_[plan.layer];
    auto* local = hot_flags_.data() + std::size_t{plan.layer} * experts_;
    for (const auto& [gone, came] : plan.swaps) {
      const std::int32_t j = local[gone];
      void* const dst[3] = {w.gate, w.up, w.down};
      for (int t = 0; t < 3; ++t) {
        {
          DeviceScope main_scope(main_device_);
          if (const auto err = hipMemcpy(
                  swap_staging_,
                  static_cast<const char*>(w.source[t]) + w.slab[t] * came,
                  w.slab[t], hipMemcpyDeviceToHost);
              err != hipSuccess) {
            Fail(error_msg, "rebalance read", err);
            return -1;
          }
        }
        DeviceScope helper_scope(device_);
        if (const auto err =
                hipMemcpy(static_cast<char*>(dst[t]) + w.slab[t] * j,
                          swap_staging_, w.slab[t], hipMemcpyHostToDevice);
            err != hipSuccess) {
          Fail(error_msg, "rebalance write", err);
          return -1;
        }
      }
      local[gone] = -1;
      local[came] = j;
      ++swapped;
    }
    const std::size_t row_bytes = experts_ * sizeof(std::int32_t);
    {
      DeviceScope main_scope(main_device_);
      if (const auto err =
              hipMemcpy(map_main_ + std::size_t{plan.layer} * experts_, local,
                        row_bytes, hipMemcpyHostToDevice);
          err != hipSuccess) {
        Fail(error_msg, "rebalance map (main)", err);
        return -1;
      }
    }
    DeviceScope helper_scope(device_);
    if (const auto err =
            hipMemcpy(map_helper_ + std::size_t{plan.layer} * experts_, local,
                      row_bytes, hipMemcpyHostToDevice);
        err != hipSuccess) {
      Fail(error_msg, "rebalance map (helper)", err);
      return -1;
    }
  }
  return swapped;
}

bool ExpertHelper::MakePlan(const ModelWeights& weights, const Options& options,
                            bool free_main, ExpertPlan* plan,
                            std::string* error_msg) {
  const Config& c = weights.config;
  int main_device = -1;
  int count = 0;
  if (hipGetDevice(&main_device) != hipSuccess ||
      hipGetDeviceCount(&count) != hipSuccess || options.device < 0 ||
      options.device >= count || options.device == main_device)
    return Fail(error_msg, "GUFO_EXPERT_DEVICE must name a second HIP device");
  if (weights.layers.size() < c.num_layers || c.num_experts == 0)
    return Fail(error_msg, "unsupported model shape");
  plan->experts = c.num_experts;
  plan->served.assign(c.num_layers, false);
  plan->freed.assign(c.num_layers, false);
  plan->local.assign(c.num_layers,
                     std::vector<std::int32_t>(c.num_experts, -1));
  std::size_t per_expert_all = 0;
  for (std::uint32_t l = 0; l < c.num_layers; ++l) {
    const LayerWeights& W = weights.layers[l];
    const bool present = !W.ffn_gate_exps.empty() && !W.ffn_up_exps.empty() &&
                         !W.ffn_down_exps.empty();
    const auto g = W.ffn_gate_exps.type;
    const auto d = W.ffn_down_exps.type;
    const bool types_ok =
        (g == core::GgmlType::kQ4_K || g == core::GgmlType::kQ5_K) &&
        W.ffn_up_exps.type == g &&
        (d == core::GgmlType::kQ5_1 || d == core::GgmlType::kQ8_0);
    if (present && types_ok && W.ffn_gate_exps.experts == c.num_experts &&
        W.ffn_gate_exps.rows == c.expert_ff &&
        W.ffn_down_exps.rows == c.hidden_size) {
      plan->served[l] = true;
      // Freed only where every pass can be served: gate/up Q4_K (the batched
      // decode route) and the types the wide route reads.
      plan->freed[l] = free_main && g == core::GgmlType::kQ4_K;
      per_expert_all +=
          (W.ffn_gate_exps.RowBytes() * W.ffn_gate_exps.rows) * 2 +
          W.ffn_down_exps.RowBytes() * W.ffn_down_exps.rows;
    }
  }
  if (per_expert_all == 0)
    return Fail(
        error_msg,
        "no layer has routed experts in a supported format (the helper serves "
        "Q4_K/Q5_K gate and up with Q5_1/Q8_0 down; Qwen4-35B-A3B's "
        "Q5_K/Q6_K down experts are not served, and one card holds that "
        "model anyway)");
  std::size_t free_bytes = 0;
  std::size_t total_bytes = 0;
  {
    DeviceScope scope(options.device);
    if (hipMemGetInfo(&free_bytes, &total_bytes) != hipSuccess)
      return Fail(error_msg, "cannot query the helper's memory");
  }
  std::uint32_t hot = options.hot_per_layer;
  if (hot == 0) {
    const std::size_t budget = free_bytes > options.reserve_bytes
                                   ? free_bytes - options.reserve_bytes
                                   : 0;
    hot = static_cast<std::uint32_t>(
        std::min<std::size_t>(c.num_experts, budget / per_expert_all));
  }
  hot = std::min(hot, c.num_experts);
  if (hot == 0)
    return Fail(error_msg, "no expert fits the helper's memory");
  plan->hot = hot;
  std::vector<std::uint64_t> histogram;
  if (!options.hot_file.empty()) {
    std::ifstream in(options.hot_file);
    std::uint32_t file_layers = 0;
    std::uint32_t file_experts = 0;
    if (!(in >> file_layers >> file_experts) || file_layers < c.num_layers ||
        file_experts != c.num_experts)
      return Fail(error_msg,
                  "cannot use the routing histogram " + options.hot_file);
    histogram.resize(std::size_t{file_layers} * file_experts);
    for (auto& v : histogram)
      if (!(in >> v))
        return Fail(error_msg, "short routing histogram " + options.hot_file);
  }
  double covered = 0;
  double total_picks = 0;
  for (std::uint32_t l = 0; l < c.num_layers; ++l) {
    if (!plan->served[l])
      continue;
    std::vector<std::uint32_t> order(c.num_experts);
    std::iota(order.begin(), order.end(), 0U);
    if (!histogram.empty()) {
      const auto* row = histogram.data() + std::size_t{l} * c.num_experts;
      std::stable_sort(
          order.begin(), order.end(),
          [&](std::uint32_t a, std::uint32_t b) { return row[a] > row[b]; });
      for (std::uint32_t e = 0; e < c.num_experts; ++e) {
        total_picks += static_cast<double>(row[e]);
        if (std::find(order.begin(), order.begin() + hot, e) !=
            order.begin() + hot)
          covered += static_cast<double>(row[e]);
      }
    }
    order.resize(hot);
    std::sort(order.begin(), order.end());
    for (std::uint32_t j = 0; j < hot; ++j)
      plan->local[l][order[j]] = static_cast<std::int32_t>(j);
  }
  plan->share = total_picks > 0 ? covered / total_picks : 0.0;
  return true;
}

bool ExpertHelper::EnableWide(std::uint32_t rows, std::string* error_msg) {
  if (rows == 0 || wide_cap_ != 0)
    return true;
  DeviceScope scope(device_);
  const std::size_t slots = std::size_t{rows} * used_;
  const std::size_t in_bytes =
      RoundUp(std::size_t{rows} * hidden_ * sizeof(__half) + slots * 8, kLine);
  const std::size_t out_bytes = std::size_t{rows} * hidden_ * sizeof(float);
  wide_tile_cap_ = slots / 128 + hot_ + 8;
  void* pinned = nullptr;
  if (const auto err = hipHostMalloc(
          &pinned,
          in_bytes + out_bytes + RoundUp(hot_ * sizeof(std::uint32_t), kLine) +
              4 * wide_tile_cap_ * sizeof(std::int32_t),
          hipHostMallocPortable | hipHostMallocMapped | hipHostMallocCoherent);
      err != hipSuccess)
    return Fail(error_msg, "wide exchange memory", err);
  wide_in_ = static_cast<char*>(pinned);
  wide_out_ = reinterpret_cast<float*>(wide_in_ + in_bytes);
  wide_counts_ =
      reinterpret_cast<std::uint32_t*>(wide_in_ + in_bytes + out_bytes);
  wide_tiles_host_ = reinterpret_cast<std::int32_t*>(
      wide_in_ + in_bytes + out_bytes +
      RoundUp(hot_ * sizeof(std::uint32_t), kLine));
  std::memset(wide_in_, 0, in_bytes);
  if (hipHostGetDevicePointer(reinterpret_cast<void**>(&wide_in_helper_),
                              wide_in_, 0) != hipSuccess)
    return Fail(error_msg, "wide mapped memory (helper)");
  {
    DeviceScope main_scope(main_device_);
    if (hipHostGetDevicePointer(reinterpret_cast<void**>(&wide_in_main_),
                                wide_in_, 0) != hipSuccess ||
        hipHostGetDevicePointer(reinterpret_cast<void**>(&wide_out_main_),
                                wide_out_, 0) != hipSuccess ||
        hipHostGetDevicePointer(reinterpret_cast<void**>(&wide_counts_main_),
                                wide_counts_, 0) != hipSuccess)
      return Fail(error_msg, "wide mapped memory (main)");
  }
  const auto alloc = [&](void** p, std::size_t bytes, const char* what) {
    if (const auto err = hipMalloc(p, bytes); err != hipSuccess)
      return Fail(error_msg, what, err);
    allocations_.push_back(*p);
    return true;
  };
  const std::size_t compact = RoutedCompactRows(slots, hot_);
  if (!alloc(reinterpret_cast<void**>(&wx_),
             std::size_t{rows} * hidden_ * sizeof(__half), "wide rows") ||
      !alloc(reinterpret_cast<void**>(&ww_), slots * 4, "wide weights") ||
      !alloc(reinterpret_cast<void**>(&wids_), slots * 4, "wide ids") ||
      !alloc(reinterpret_cast<void**>(&wcounts_), hot_ * 4, "wide counts") ||
      !alloc(reinterpret_cast<void**>(&wbounds_), (hot_ + 1) * 4,
             "wide bounds") ||
      !alloc(reinterpret_cast<void**>(&wcursors_), hot_ * 4, "wide cursors") ||
      !alloc(reinterpret_cast<void**>(&wrows_token_), compact * 4,
             "wide row map") ||
      !alloc(reinterpret_cast<void**>(&wrows_slot_), compact * 4,
             "wide slot map") ||
      !alloc(reinterpret_cast<void**>(&wtiles_),
             4 * wide_tile_cap_ * sizeof(std::int32_t), "wide tiles") ||
      !alloc(reinterpret_cast<void**>(&wup_), slots * ff_ * sizeof(__half),
             "wide up rows") ||
      !alloc(reinterpret_cast<void**>(&wdown_),
             slots * hidden_ * sizeof(__half), "wide down rows") ||
      !alloc(reinterpret_cast<void**>(&wpartial_), out_bytes,
             "wide partial sums") ||
      !alloc(reinterpret_cast<void**>(&wzeros_), out_bytes, "wide zeros") ||
      !alloc(reinterpret_cast<void**>(&wzero_gate_), 64, "wide zero gate"))
    return false;
  if (hipMemset(wzeros_, 0, out_bytes) != hipSuccess ||
      hipMemset(wzero_gate_, 0, 64) != hipSuccess ||
      hipMemset(wdown_, 0, slots * hidden_ * sizeof(__half)) != hipSuccess ||
      hipMemset(wup_, 0, slots * ff_ * sizeof(__half)) != hipSuccess)
    return Fail(error_msg, "wide scratch clear");
  wide_cap_ = rows;
  return true;
}

void ExpertHelper::PostWide(std::uint32_t layer, const __half* x_half,
                            std::int32_t* ids, float* weights, std::uint32_t n,
                            hipStream_t stream) {
  // The previous layer's tile map was built from these counts long ago.
  std::memset(wide_counts_, 0, hot_ * sizeof(std::uint32_t));
  auto* counters = reinterpret_cast<std::uint32_t*>(
      pinned_main_ + flags_offset_ + std::size_t{layer} * 2 * kLine);
  expert_helper::PostWideLaunch(
      x_half, ids, weights, map_main_ + std::size_t{layer} * experts_,
      cold_main_ + std::size_t{layer} * experts_, wide_counts_main_,
      wide_in_main_, counters,
      reinterpret_cast<std::uint32_t*>(pinned_main_ + picks_offset_) +
          std::size_t{layer} * experts_,
      arrived_main_, n, hidden_, used_, stream);
}

bool ExpertHelper::LaunchWide(std::uint32_t layer, std::uint32_t n,
                              std::string* error_msg) {
  DeviceScope scope(device_);
  const std::size_t slots = std::size_t{n} * used_;
  // Tile map: 128-row tiles over each local expert's rows.
  std::int32_t* tiles_host =
      wide_tiles_host_ + std::size_t{wide_ring_++ % 4} * wide_tile_cap_;
  std::int32_t* tiles_dev =
      wtiles_ + std::size_t{(wide_ring_ - 1) % 4} * wide_tile_cap_;
  std::uint32_t n_tiles = 0;
  for (std::uint32_t j = 0; j < hot_; ++j) {
    const std::uint32_t count =
        reinterpret_cast<const volatile std::uint32_t*>(wide_counts_)[j];
    for (std::uint32_t t = 0; t < (count + 127) / 128; ++t)
      tiles_host[n_tiles++] = static_cast<std::int32_t>(j | (t << 16));
  }
  if (n_tiles > wide_tile_cap_)
    return Fail(error_msg, "wide tile map overflow");
  if (std::getenv("GUFO_EXPERT_TRACE") != nullptr) {
    std::uint64_t total = 0;
    for (std::uint32_t j = 0; j < hot_; ++j)
      total += reinterpret_cast<const volatile std::uint32_t*>(wide_counts_)[j];
    std::fprintf(
        stderr,
        "[expert-trace] wide layer %u n=%u hot picks %llu of %u tiles %u\n",
        layer, n, static_cast<unsigned long long>(total), n * used_, n_tiles);
  }
  const Layer& w = layer_[layer];
  auto* counters = reinterpret_cast<std::uint32_t*>(
      pinned_helper_ + flags_offset_ + std::size_t{layer} * 2 * kLine);
  auto* answers = reinterpret_cast<std::uint32_t*>(
      reinterpret_cast<char*>(counters) + kLine);
  auto* fault =
      reinterpret_cast<std::uint32_t*>(pinned_helper_ + fault_offset_);
  if (n_tiles != 0 &&
      hipMemcpyAsync(tiles_dev, tiles_host, n_tiles * sizeof(std::int32_t),
                     hipMemcpyHostToDevice, stream_) != hipSuccess)
    return Fail(error_msg, "wide tile upload");
  expert_helper::WaitOnlyLaunch(counters, answers, fault, nullptr, layer, true,
                                timeout_ticks_, stream_);
  if (++wide_calls_ % 480 == 0) {
    const auto waited_now = *reinterpret_cast<const volatile std::uint64_t*>(
        pinned_ + wide_waited_offset_);
    std::fprintf(stderr,
                 "[expert-split] %llu wide layers so far (last n=%u): the main "
                 "device waited %.1f ms per layer for the helper\n",
                 static_cast<unsigned long long>(wide_calls_), n,
                 static_cast<double>(waited_now - wide_waited_logged_) /
                     ticks_per_us_ / 1000.0 / 480.0);
    wide_waited_logged_ = waited_now;
  }
  expert_helper::LoadWideLaunch(
      wide_in_helper_, map_helper_ + std::size_t{layer} * experts_, fault, wx_,
      wids_, ww_, n, hidden_, used_, experts_, stream_);
  if (n_tiles != 0) {
    if (hipMemsetAsync(wcounts_, 0, hot_ * 4, stream_) != hipSuccess)
      return Fail(error_msg, "wide counts clear");
    ExpertCounts(wids_, wcounts_, n, hot_, used_, stream_);
    RoutedCompact(wids_, wcounts_, wbounds_, wcursors_, wrows_token_,
                  wrows_slot_, n, used_, hot_, stream_);
    const WeightType gate_type =
        w.gate_type == static_cast<int>(core::GgmlType::kQ5_K)
            ? WeightType::kQ5_K
            : WeightType::kQ4_K;
    const WeightType down_type =
        w.down_type == static_cast<int>(core::GgmlType::kQ8_0)
            ? WeightType::kQ8_0
            : WeightType::kQ5_1;
    if (!RoutedGatedF16Gemm(w.gate, w.up, gate_type, wx_, tiles_dev, n_tiles,
                            wbounds_, wrows_token_, wrows_slot_, wup_, ff_,
                            hidden_, stream_) ||
        !RoutedF16Gemm(w.down, down_type, wup_, tiles_dev, n_tiles, 128,
                       wbounds_, wrows_slot_, wrows_slot_, nullptr, nullptr,
                       wdown_, hidden_, ff_, stream_))
      return Fail(error_msg, "wide expert GEMM failed");
  }
  (void)slots;
  MoeEpilogueVec4F16(wdown_, ww_, wzeros_, wzero_gate_, 0, wpartial_, n, used_,
                     hidden_, stream_);
  if (hipMemcpyAsync(wide_out_, wpartial_,
                     std::size_t{n} * hidden_ * sizeof(float),
                     hipMemcpyDeviceToHost, stream_) != hipSuccess)
    return Fail(error_msg, "wide partial download");
  expert_helper::AnswerLaunch(answers, stream_);
  ++launched_;
  return true;
}

void ExpertHelper::WaitAddWide(std::uint32_t layer, float* out, std::uint32_t n,
                               hipStream_t stream) const {
  auto* counters = reinterpret_cast<std::uint32_t*>(
      pinned_main_ + flags_offset_ + std::size_t{layer} * 2 * kLine);
  auto* fault = reinterpret_cast<std::uint32_t*>(pinned_main_ + fault_offset_);
  expert_helper::WaitOnlyLaunch(
      counters,
      reinterpret_cast<const std::uint32_t*>(
          reinterpret_cast<const char*>(counters) + kLine),
      fault,
      reinterpret_cast<unsigned long long*>(pinned_main_ + wide_waited_offset_),
      layer, false, timeout_ticks_, stream);
  expert_helper::AddPartialLaunch(out, wide_out_main_, fault,
                                  std::size_t{n} * hidden_, stream);
}

void ExpertHelper::Abandon() {
  auto* fault =
      reinterpret_cast<volatile std::uint32_t*>(pinned_ + fault_offset_);
  *fault = kAbandoned;
  std::string ignored;
  (void)Synchronize(&ignored);
  (void)CheckFault(&ignored);
}

bool ExpertHelper::CheckFault(std::string* error_msg) {
  // Both sides are drained: make every answer count equal its request count,
  // so a pass that ended early leaves nothing pending.
  auto* fault =
      reinterpret_cast<volatile std::uint32_t*>(pinned_ + fault_offset_);
  bool clean = true;
  for (std::uint32_t l = 0; l < layers_; ++l) {
    auto* requests = reinterpret_cast<volatile std::uint32_t*>(
        pinned_ + flags_offset_ + std::size_t{l} * 2 * kLine);
    auto* answers = reinterpret_cast<volatile std::uint32_t*>(
        pinned_ + flags_offset_ + std::size_t{l} * 2 * kLine + kLine);
    if (*requests != *answers) {
      *answers = *requests;
      clean = false;
    }
  }
  const std::uint32_t stuck = *fault;
  *fault = 0;
  if (stuck != 0 && stuck != kAbandoned)
    return Fail(error_msg, "layer " + std::to_string(stuck - 1) +
                               " timed out waiting for the other device");
  (void)clean;
  return true;
}

}  // namespace gufo::models::qwen4exp::rocm
