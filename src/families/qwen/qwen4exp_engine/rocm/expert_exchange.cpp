#include "src/families/qwen/qwen4exp_engine/rocm/expert_exchange.hpp"

#include <algorithm>
#include <cstdlib>

#include "src/families/qwen/qwen4exp_engine/rocm/expert_helper_kernels.hpp"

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

constexpr std::size_t kLine = kMailboxLine;

}  // namespace

std::vector<std::int32_t> ExpertExchange::LocalFromHotIds(
    std::span<const std::int32_t> hot_ids, std::uint32_t experts) {
  std::vector<std::int32_t> local(experts, -1);
  for (std::size_t j = 0; j < hot_ids.size(); ++j)
    if (hot_ids[j] >= 0 && static_cast<std::uint32_t>(hot_ids[j]) < experts)
      local[static_cast<std::size_t>(hot_ids[j])] = static_cast<std::int32_t>(j);
  return local;
}

std::unique_ptr<ExpertExchange> ExpertExchange::Create(
    ExpertMailbox& mailbox, const ExpertExchangeConfig& config,
    std::string* error_msg) {
  std::unique_ptr<ExpertExchange> x(new ExpertExchange());
  x->mailbox_ = &mailbox;
  x->main_device_ = config.main_device;
  x->layers_ = config.layers;
  x->experts_ = config.experts;
  x->used_ = config.used;
  x->hidden_ = config.hidden;
  x->hot_ = config.hot;
  x->served_ = config.served;
  x->wide_ok_ = config.wide_ok;
  x->served_.resize(config.layers, false);
  x->wide_ok_.resize(config.layers, false);
  if (config.local.size() != config.layers) {
    Fail(error_msg, "exchange: wrong expert map size");
    return nullptr;
  }
  for (const auto& row : config.local)
    if (row.size() != config.experts) {
      Fail(error_msg, "exchange: wrong expert map size");
      return nullptr;
    }
  // The timeout is in each device's own wall-clock ticks.
  int khz_main = 0;
  int khz_helper = config.helper_khz;
  if (hipDeviceGetAttribute(&khz_main, hipDeviceAttributeWallClockRate,
                            config.main_device) != hipSuccess ||
      khz_helper < 0 || khz_main <= 0 || (config.helper_khz != 0 && khz_helper <= 0)) {
    khz_main = khz_helper = 100000;
  } else if (khz_helper == 0) {
    khz_helper = khz_main;
  }
  // GUFO_EXPERT_TIMEOUT_MS: how long a spin may wait for the other device.
  std::uint64_t timeout_ms = 4000;
  if (config.timeout_ms != 0)
    timeout_ms = config.timeout_ms;
  else if (const char* v = std::getenv("GUFO_EXPERT_TIMEOUT_MS");
           v != nullptr && std::atoll(v) > 0)
    timeout_ms = static_cast<std::uint64_t>(std::atoll(v));
  x->timeout_ticks_ = timeout_ms * std::min(khz_main, khz_helper);
  x->ticks_per_us_ = khz_main / 1000.0;

  DeviceScope main_scope(config.main_device);
  x->pinned_main_ = static_cast<char*>(
      mailbox.DevicePointer(config.main_device, mailbox.host()));
  if (x->pinned_main_ == nullptr) {
    Fail(error_msg, "mapped exchange memory (main)");
    return nullptr;
  }
  std::vector<std::int32_t> map;
  map.reserve(std::size_t{config.layers} * config.experts);
  for (const auto& row : config.local)
    map.insert(map.end(), row.begin(), row.end());
  const std::size_t map_bytes = map.size() * sizeof(std::int32_t);
  if (const auto err =
          hipMalloc(reinterpret_cast<void**>(&x->map_main_), map_bytes);
      err != hipSuccess) {
    Fail(error_msg, "main expert map", err);
    return nullptr;
  }
  if (const auto err = hipMemcpy(x->map_main_, map.data(), map_bytes,
                                 hipMemcpyHostToDevice);
      err != hipSuccess) {
    Fail(error_msg, "main expert map upload", err);
    return nullptr;
  }
  if (hipMalloc(reinterpret_cast<void**>(&x->arrived_main_), 64) !=
          hipSuccess ||
      hipMemset(x->arrived_main_, 0, 64) != hipSuccess) {
    Fail(error_msg, "main arrival counter");
    return nullptr;
  }
  // The main device's numbering: the experts it keeps, in order, in a layer
  // whose upload left the hot ones out; the expert's own id elsewhere.
  std::vector<std::int32_t> cold(map.size());
  for (std::uint32_t l = 0; l < config.layers; ++l) {
    std::int32_t next = 0;
    for (std::uint32_t e = 0; e < config.experts; ++e) {
      const bool freed = l < config.freed.size() && config.freed[l];
      const bool is_hot = config.main_drops.empty()
                              ? map[std::size_t{l} * config.experts + e] >= 0
                              : config.main_drops[l][e] >= 0;
      cold[std::size_t{l} * config.experts + e] =
          freed ? (is_hot ? -1 : next++) : static_cast<std::int32_t>(e);
    }
    if (l < config.freed.size() && config.freed[l] && !x->served_[l]) {
      Fail(error_msg, "a freed layer cannot be served by the helper");
      return nullptr;
    }
  }
  const std::size_t cold_bytes = cold.size() * sizeof(std::int32_t);
  if (hipMalloc(reinterpret_cast<void**>(&x->cold_main_), cold_bytes) !=
          hipSuccess ||
      hipMemcpy(x->cold_main_, cold.data(), cold_bytes,
                hipMemcpyHostToDevice) != hipSuccess) {
    Fail(error_msg, "main cold-expert map");
    return nullptr;
  }
  return x;
}

ExpertExchange::~ExpertExchange() {
  if (map_main_ != nullptr) {
    DeviceScope scope(main_device_);
    (void)hipFree(map_main_);
    if (arrived_main_ != nullptr)
      (void)hipFree(arrived_main_);
    if (cold_main_ != nullptr)
      (void)hipFree(cold_main_);
  }
}

bool ExpertExchange::EnableWide(std::uint32_t rows, std::string* error_msg) {
  if (rows == 0 || wide_cap_ != 0)
    return true;
  if (!mailbox_->EnableWide(rows, hot_, error_msg))
    return false;
  const ExpertWideLayout& wl = mailbox_->wide_layout();
  wide_in_main_ = static_cast<char*>(
      mailbox_->DevicePointer(main_device_, mailbox_->wide_host()));
  wide_out_main_ = static_cast<float*>(
      mailbox_->DevicePointer(main_device_, mailbox_->wide_out()));
  wide_counts_main_ = static_cast<std::uint32_t*>(mailbox_->DevicePointer(
      main_device_, mailbox_->wide_host() + wl.counts_offset));
  if (wide_in_main_ == nullptr || wide_out_main_ == nullptr ||
      wide_counts_main_ == nullptr)
    return Fail(error_msg, "wide mapped memory (main)");
  wide_cap_ = rows;
  return true;
}

bool ExpertExchange::SetLayerMap(std::uint32_t layer, const std::int32_t* row,
                                 std::string* error_msg) {
  DeviceScope main_scope(main_device_);
  if (const auto err =
          hipMemcpy(map_main_ + std::size_t{layer} * experts_, row,
                    experts_ * sizeof(std::int32_t), hipMemcpyHostToDevice);
      err != hipSuccess)
    return Fail(error_msg, "rebalance map (main)", err);
  return true;
}

void ExpertExchange::Post(std::uint32_t layer, const float* x,
                          const std::int32_t* ids, const float* weights,
                          std::int32_t* ids_cold, std::uint32_t n,
                          hipStream_t stream) const {
  const auto& lay = mailbox_->layout();
  auto* counters =
      reinterpret_cast<std::uint32_t*>(pinned_main_ + lay.RequestsOffset(layer));
  auto* mailbox = reinterpret_cast<float*>(pinned_main_ + lay.RowsOffset(layer));
  expert_helper::PostKernelLaunch(
      x, ids, weights, map_main_ + std::size_t{layer} * experts_,
      cold_main_ + std::size_t{layer} * experts_, ids_cold, mailbox, counters,
      reinterpret_cast<std::uint32_t*>(pinned_main_ + lay.picks_offset) +
          std::size_t{layer} * experts_,
      arrived_main_, n, hidden_, used_, stream);
}

void ExpertExchange::WaitAdd(std::uint32_t layer, float* out, std::uint32_t n,
                             hipStream_t stream) const {
  const auto& lay = mailbox_->layout();
  auto* counters =
      reinterpret_cast<std::uint32_t*>(pinned_main_ + lay.RequestsOffset(layer));
  const auto* partial =
      reinterpret_cast<const float*>(pinned_main_ + lay.PartialOffset(layer));
  auto* fault = reinterpret_cast<std::uint32_t*>(pinned_main_ + lay.fault_offset);
  expert_helper::WaitAddKernelLaunch(
      out, partial, counters,
      reinterpret_cast<const std::uint32_t*>(
          reinterpret_cast<const char*>(counters) + kLine),
      fault,
      reinterpret_cast<unsigned long long*>(pinned_main_ + lay.waited_offset),
      layer, n, hidden_, timeout_ticks_, stream);
}

void ExpertExchange::PostWide(std::uint32_t layer, const __half* x_half,
                              std::int32_t* ids, float* weights,
                              std::uint32_t n, hipStream_t stream) {
  // The previous layer's tile map was built from these counts long ago.
  mailbox_->ClearWideCounts(hot_);
  const auto& lay = mailbox_->layout();
  auto* counters =
      reinterpret_cast<std::uint32_t*>(pinned_main_ + lay.RequestsOffset(layer));
  expert_helper::PostWideLaunch(
      x_half, ids, weights, map_main_ + std::size_t{layer} * experts_,
      cold_main_ + std::size_t{layer} * experts_, wide_counts_main_,
      wide_in_main_, counters,
      reinterpret_cast<std::uint32_t*>(pinned_main_ + lay.picks_offset) +
          std::size_t{layer} * experts_,
      arrived_main_, n, hidden_, used_, stream);
}

void ExpertExchange::WaitAddWide(std::uint32_t layer, float* out,
                                 std::uint32_t n, hipStream_t stream) const {
  const auto& lay = mailbox_->layout();
  auto* counters =
      reinterpret_cast<std::uint32_t*>(pinned_main_ + lay.RequestsOffset(layer));
  auto* fault = reinterpret_cast<std::uint32_t*>(pinned_main_ + lay.fault_offset);
  expert_helper::WaitOnlyLaunch(
      counters,
      reinterpret_cast<const std::uint32_t*>(
          reinterpret_cast<const char*>(counters) + kLine),
      fault,
      reinterpret_cast<unsigned long long*>(pinned_main_ + lay.wide_waited_offset),
      layer, false, timeout_ticks_, stream);
  expert_helper::AddPartialLaunch(out, wide_out_main_, fault,
                                  std::size_t{n} * hidden_, stream);
}

}  // namespace gufo::models::qwen4exp::rocm
