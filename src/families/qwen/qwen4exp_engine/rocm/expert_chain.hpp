#ifndef GUFO_FAMILIES_QWEN_QWEN4EXP_ENGINE_ROCM_EXPERT_CHAIN_HPP_
#define GUFO_FAMILIES_QWEN_QWEN4EXP_ENGINE_ROCM_EXPERT_CHAIN_HPP_

#include <algorithm>
#include <cstdint>
#include <memory>
#include <span>
#include <string>
#include <utility>
#include <vector>

#include "src/families/qwen/qwen4exp_engine/rocm/expert_helper_interface.hpp"

namespace gufo::models::qwen4exp::rocm {

/// Several expert helpers behind one `IExpertHelper`. Each helper holds a
/// DISJOINT set of routed experts per layer (the planner's `skip_per_layer`
/// makes helper k take the next-ranked experts after helpers 0..k-1), and has
/// its own mailbox, exchange and fault word.
///
/// Post chains: helper 0 reads the original routing `ids`, every later helper
/// reads the `ids_cold` the previous one wrote (so it only sees experts that
/// earlier helpers did not take); the last write is what the main device
/// uses. The chained Post is in place on `ids_cold`: the post kernel reads and
/// writes element i from one thread only, so ids == ids_cold is safe. All
/// helpers' Posts are enqueued before any WaitAdd, so the helpers work
/// concurrently with each other and with the main device. WaitAdd then adds
/// each serving helper's partial sum into `out` in chain order (0, 1, ...):
/// the float sum order differs from a single helper's, so results are not
/// bit-identical to a single-helper run.
///
/// The wide (prefill) route chains the same way: each PostWide masks its
/// experts out of `ids` in place. Rebalance is not supported.
class ChainedExpertHelper final : public IExpertHelper {
public:
  /// `helpers` in chain order (at least two); destroyed in reverse order.
  explicit ChainedExpertHelper(
      std::vector<std::unique_ptr<IExpertHelper>> helpers)
      : helpers_(std::move(helpers)) {}
  ~ChainedExpertHelper() override {
    while (!helpers_.empty())
      helpers_.pop_back();
  }

  [[nodiscard]] std::size_t size() const noexcept { return helpers_.size(); }
  [[nodiscard]] const IExpertHelper& at(std::size_t i) const {
    return *helpers_[i];
  }

  [[nodiscard]] int device() const noexcept override {
    return helpers_.front()->device();
  }
  [[nodiscard]] std::uint32_t hot_per_layer() const noexcept override {
    std::uint32_t sum = 0;
    for (const auto& h : helpers_)
      sum += h->hot_per_layer();
    return sum;
  }
  [[nodiscard]] std::size_t resident_bytes() const noexcept override {
    std::size_t sum = 0;
    for (const auto& h : helpers_)
      sum += h->resident_bytes();
    return sum;
  }
  [[nodiscard]] std::uint64_t launches() const noexcept override {
    std::uint64_t sum = 0;
    for (const auto& h : helpers_)
      sum += h->launches();
    return sum;
  }
  [[nodiscard]] double expected_share() const noexcept override {
    double sum = 0;  // disjoint sets: the shares add
    for (const auto& h : helpers_)
      sum += h->expected_share();
    return sum;
  }

  bool EnableWide(std::uint32_t rows, std::string* error_msg) override {
    for (auto& h : helpers_)
      if (!h->EnableWide(rows, error_msg))
        return false;
    return true;
  }
  /// Launches every helper's side of the pass. If one fails, the ones already
  /// launched would wait for posts that never come: abandon them all.
  bool Launch(std::uint32_t n, std::uint32_t lo, std::uint32_t hi,
              std::string* error_msg) override {
    for (std::size_t k = 0; k < helpers_.size(); ++k)
      if (!helpers_[k]->Launch(n, lo, hi, error_msg)) {
        for (std::size_t j = 0; j <= k; ++j)
          helpers_[j]->Abandon();
        return false;
      }
    return true;
  }
  bool LaunchWide(std::uint32_t layer, std::uint32_t n,
                  std::string* error_msg) override {
    for (auto& h : helpers_)
      if (h->ServesWide(layer) && !h->LaunchWide(layer, n, error_msg)) {
        for (auto& other : helpers_)
          other->Abandon();
        return false;
      }
    return true;
  }
  /// Every helper is checked (and resynchronized) even after a failure; the
  /// first error message is reported.
  bool CheckFault(std::string* error_msg) override {
    bool ok = true;
    for (auto& h : helpers_) {
      std::string e;
      if (!h->CheckFault(&e) && ok) {
        ok = false;
        if (error_msg != nullptr)
          *error_msg = e;
      }
    }
    return ok;
  }
  void Abandon() override {
    for (auto& h : helpers_)
      h->Abandon();
  }
  bool Synchronize(std::string* error_msg) override {
    bool ok = true;
    for (auto& h : helpers_) {
      std::string e;
      if (!h->Synchronize(&e) && ok) {
        ok = false;
        if (error_msg != nullptr)
          *error_msg = e;
      }
    }
    return ok;
  }
  void NotePass() override {
    for (auto& h : helpers_)
      h->NotePass();
  }
  int Rebalance(std::span<const double>, std::uint32_t, std::uint32_t,
                std::string* error_msg) override {
    Fail(error_msg, "Rebalance is not supported with chained expert helpers");
    return -1;
  }

  [[nodiscard]] bool Serves(std::uint32_t layer,
                            std::uint32_t rows) const noexcept override {
    for (const auto& h : helpers_)
      if (h->Serves(layer, rows))
        return true;
    return false;
  }
  void Post(std::uint32_t layer, const float* x, const std::int32_t* ids,
            const float* weights, std::int32_t* ids_cold, std::uint32_t n,
            hipStream_t stream) const override {
    const std::int32_t* in = ids;
    for (const auto& h : helpers_)
      if (h->Serves(layer, n)) {
        h->Post(layer, x, in, weights, ids_cold, n, stream);
        in = ids_cold;  // the next helper sees what this one left
      }
  }
  void WaitAdd(std::uint32_t layer, float* out, std::uint32_t n,
               hipStream_t stream) const override {
    for (const auto& h : helpers_)
      if (h->Serves(layer, n))
        h->WaitAdd(layer, out, n, stream);
  }
  [[nodiscard]] std::uint32_t wide_rows() const noexcept override {
    std::uint32_t rows = helpers_.front()->wide_rows();
    for (const auto& h : helpers_)
      rows = std::min(rows, h->wide_rows());
    return rows;
  }
  [[nodiscard]] bool ServesWide(std::uint32_t layer) const noexcept override {
    for (const auto& h : helpers_)
      if (h->ServesWide(layer))
        return true;
    return false;
  }
  void PostWide(std::uint32_t layer, const __half* x_half, std::int32_t* ids,
                float* weights, std::uint32_t n, hipStream_t stream) override {
    for (auto& h : helpers_)
      if (h->ServesWide(layer))
        h->PostWide(layer, x_half, ids, weights, n, stream);
  }
  void WaitAddWide(std::uint32_t layer, float* out, std::uint32_t n,
                   hipStream_t stream) const override {
    for (const auto& h : helpers_)
      if (h->ServesWide(layer))
        h->WaitAddWide(layer, out, n, stream);
  }

private:
  static bool Fail(std::string* error_msg, const char* what) {
    if (error_msg != nullptr)
      *error_msg = std::string("expert helper: ") + what;
    return false;
  }

  std::vector<std::unique_ptr<IExpertHelper>> helpers_;
};

}  // namespace gufo::models::qwen4exp::rocm

#endif  // GUFO_FAMILIES_QWEN_QWEN4EXP_ENGINE_ROCM_EXPERT_CHAIN_HPP_
