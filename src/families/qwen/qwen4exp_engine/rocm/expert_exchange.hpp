#ifndef GUFO_FAMILIES_QWEN_QWEN4EXP_ENGINE_ROCM_EXPERT_EXCHANGE_HPP_
#define GUFO_FAMILIES_QWEN_QWEN4EXP_ENGINE_ROCM_EXPERT_EXCHANGE_HPP_

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <string>
#include <vector>

#include "src/families/qwen/qwen4exp_engine/rocm/expert_helper_interface.hpp"
#include "src/families/qwen/qwen4exp_engine/rocm/expert_mailbox.hpp"

namespace gufo::models::qwen4exp::rocm {

/// What the main-device exchange needs to know; independent of any helper
/// device, model weights or ExpertPlan.
struct ExpertExchangeConfig {
  /// Main device ordinal (hip numbering); the exchange tables live there.
  int main_device{-1};
  std::uint32_t layers{0};
  std::uint32_t experts{0};
  std::uint32_t used{0};
  std::uint32_t hidden{0};
  /// Hot experts per layer (size of the wide counts array).
  std::uint32_t hot{0};
  /// Per layer: the helper serves routed experts there / also more than
  /// kNarrowRows rows (Q4_K gate/up). Size `layers`.
  std::vector<bool> served;
  std::vector<bool> wide_ok;
  /// Per layer: the main device's upload left the hot experts out (its expert
  /// tensors hold only the cold ones, renumbered in order). Empty = none.
  std::vector<bool> freed;
  /// Per layer, size `experts`: expert -> local index on the helper or -1.
  /// (`LocalFromHotIds` builds one row from a list of hot expert ids.)
  std::vector<std::vector<std::int32_t>> local;
  /// The experts the main device left out of the freed layers (>= 0 = left
  /// out); empty = `local`. In a chain the last helper renumbers for all of
  /// them: it gets the union of the hot sets here.
  std::vector<std::vector<std::int32_t>> main_drops;
  /// Wall-clock rates (kHz) used for the spin timeout: the helper device's
  /// (0: same as main) ; < 0 = unknown, then both fall back to 100000.
  int helper_khz{0};
  /// Spin timeout in ms; 0 = GUFO_EXPERT_TIMEOUT_MS or 4000.
  std::uint64_t timeout_ms{0};
};

/// Expert split, main-device role over a shared mailbox: Post / WaitAdd and the
/// wide equivalents, plus the device-side tables they use on the main device
/// (expert -> local map, cold numbering, arrival counter). Knows nothing about
/// the helper device or its vendor.
class ExpertExchange final : public IExpertHelperExchange {
public:
  /// `mailbox` must outlive the exchange.
  static std::unique_ptr<ExpertExchange> Create(ExpertMailbox& mailbox,
                                                const ExpertExchangeConfig& config,
                                                std::string* error_msg);
  /// One layer's expert -> local map from the hot expert ids (index in the list
  /// = local index).
  static std::vector<std::int32_t> LocalFromHotIds(
      std::span<const std::int32_t> hot_ids, std::uint32_t experts);
  ~ExpertExchange() override;
  ExpertExchange(const ExpertExchange&) = delete;
  ExpertExchange& operator=(const ExpertExchange&) = delete;

  [[nodiscard]] bool Serves(std::uint32_t layer,
                            std::uint32_t rows) const noexcept override {
    return layer < served_.size() && served_[layer] &&
           (rows <= kNarrowRows || wide_ok_[layer]);
  }
  void Post(std::uint32_t layer, const float* x, const std::int32_t* ids,
            const float* weights, std::int32_t* ids_cold, std::uint32_t n,
            hipStream_t stream) const override;
  void WaitAdd(std::uint32_t layer, float* out, std::uint32_t n,
               hipStream_t stream) const override;
  [[nodiscard]] std::uint32_t wide_rows() const noexcept override {
    return wide_cap_;
  }
  [[nodiscard]] bool ServesWide(std::uint32_t layer) const noexcept override {
    return wide_cap_ != 0 && layer < served_.size() && served_[layer];
  }
  void PostWide(std::uint32_t layer, const __half* x_half, std::int32_t* ids,
                float* weights, std::uint32_t n, hipStream_t stream) override;
  void WaitAddWide(std::uint32_t layer, float* out, std::uint32_t n,
                   hipStream_t stream) const override;

  /// Allocates the wide mailbox (if not yet) and maps it for the main device;
  /// afterwards wide_rows() == rows. No-op when rows == 0 or already enabled.
  bool EnableWide(std::uint32_t rows, std::string* error_msg);
  /// Replaces one layer's expert -> local row (Rebalance). Main device
  /// tables only; the helper updates its own copy.
  bool SetLayerMap(std::uint32_t layer, const std::int32_t* row,
                   std::string* error_msg);

  [[nodiscard]] ExpertMailbox& mailbox() const noexcept { return *mailbox_; }
  [[nodiscard]] int main_device() const noexcept { return main_device_; }
  [[nodiscard]] std::uint64_t timeout_ticks() const noexcept { return timeout_ticks_; }
  [[nodiscard]] double ticks_per_us() const noexcept { return ticks_per_us_; }
  [[nodiscard]] bool served(std::uint32_t layer) const noexcept {
    return layer < served_.size() && served_[layer];
  }

private:
  ExpertExchange() = default;

  ExpertMailbox* mailbox_{nullptr};
  int main_device_{-1};
  std::uint32_t layers_{0};
  std::uint32_t experts_{0};
  std::uint32_t used_{0};
  std::uint32_t hidden_{0};
  std::uint32_t hot_{0};
  std::vector<bool> served_;
  std::vector<bool> wide_ok_;
  std::uint64_t timeout_ticks_{0};
  double ticks_per_us_{100.0};
  char* pinned_main_{nullptr};  // device view of the mailbox on the main device
  std::int32_t* map_main_{nullptr};   // expert -> local index, per layer
  std::int32_t* cold_main_{nullptr};  // expert -> index in the main tensors
  std::uint32_t* arrived_main_{nullptr};
  std::uint32_t wide_cap_{0};
  char* wide_in_main_{nullptr};
  float* wide_out_main_{nullptr};
  std::uint32_t* wide_counts_main_{nullptr};
};

/// An `IExpertHelper` made of a helper device (any vendor) and the main-device
/// exchange over the shared mailbox. Forwards every method; owns the three
/// parts (destroyed device, exchange, mailbox in that order).
class ComposedExpertHelper final : public IExpertHelper {
public:
  ComposedExpertHelper(std::unique_ptr<ExpertMailbox> mailbox,
                       std::unique_ptr<ExpertExchange> exchange,
                       std::unique_ptr<IExpertHelperDevice> device)
      : mailbox_(std::move(mailbox)),
        exchange_(std::move(exchange)),
        device_(std::move(device)) {}
  ~ComposedExpertHelper() override = default;

  [[nodiscard]] int device() const noexcept override { return device_->device(); }
  [[nodiscard]] std::uint32_t hot_per_layer() const noexcept override {
    return device_->hot_per_layer();
  }
  [[nodiscard]] std::size_t resident_bytes() const noexcept override {
    return device_->resident_bytes();
  }
  [[nodiscard]] std::uint64_t launches() const noexcept override {
    return device_->launches();
  }
  [[nodiscard]] double expected_share() const noexcept override {
    return device_->expected_share();
  }
  /// Exchange first (allocates and maps the wide mailbox), then the device.
  bool EnableWide(std::uint32_t rows, std::string* error_msg) override {
    return exchange_->EnableWide(rows, error_msg) &&
           device_->EnableWide(rows, error_msg);
  }
  bool Launch(std::uint32_t n, std::uint32_t lo, std::uint32_t hi,
              std::string* error_msg) override {
    return device_->Launch(n, lo, hi, error_msg);
  }
  bool LaunchWide(std::uint32_t layer, std::uint32_t n,
                  std::string* error_msg) override {
    return device_->LaunchWide(layer, n, error_msg);
  }
  bool CheckFault(std::string* error_msg) override {
    return device_->CheckFault(error_msg);
  }
  void Abandon() override { device_->Abandon(); }
  bool Synchronize(std::string* error_msg) override {
    return device_->Synchronize(error_msg);
  }
  void NotePass() override { device_->NotePass(); }
  int Rebalance(std::span<const double> scores, std::uint32_t max_layers,
                std::uint32_t max_swaps, std::string* error_msg) override {
    return device_->Rebalance(scores, max_layers, max_swaps, error_msg);
  }

  [[nodiscard]] bool Serves(std::uint32_t layer,
                            std::uint32_t rows) const noexcept override {
    return exchange_->Serves(layer, rows);
  }
  void Post(std::uint32_t layer, const float* x, const std::int32_t* ids,
            const float* weights, std::int32_t* ids_cold, std::uint32_t n,
            hipStream_t stream) const override {
    exchange_->Post(layer, x, ids, weights, ids_cold, n, stream);
  }
  void WaitAdd(std::uint32_t layer, float* out, std::uint32_t n,
               hipStream_t stream) const override {
    exchange_->WaitAdd(layer, out, n, stream);
  }
  [[nodiscard]] std::uint32_t wide_rows() const noexcept override {
    return exchange_->wide_rows();
  }
  [[nodiscard]] bool ServesWide(std::uint32_t layer) const noexcept override {
    return exchange_->ServesWide(layer);
  }
  void PostWide(std::uint32_t layer, const __half* x_half, std::int32_t* ids,
                float* weights, std::uint32_t n, hipStream_t stream) override {
    exchange_->PostWide(layer, x_half, ids, weights, n, stream);
  }
  void WaitAddWide(std::uint32_t layer, float* out, std::uint32_t n,
                   hipStream_t stream) const override {
    exchange_->WaitAddWide(layer, out, n, stream);
  }

  [[nodiscard]] ExpertMailbox& mailbox() const noexcept { return *mailbox_; }
  [[nodiscard]] ExpertExchange& exchange() const noexcept { return *exchange_; }

private:
  // Declared in teardown-reverse order: device first, then exchange, mailbox.
  std::unique_ptr<ExpertMailbox> mailbox_;
  std::unique_ptr<ExpertExchange> exchange_;
  std::unique_ptr<IExpertHelperDevice> device_;
};

}  // namespace gufo::models::qwen4exp::rocm

#endif  // GUFO_FAMILIES_QWEN_QWEN4EXP_ENGINE_ROCM_EXPERT_EXCHANGE_HPP_
