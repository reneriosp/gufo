#ifndef GUFO_FAMILIES_QWEN_QWEN4EXP_ENGINE_ROCM_EXPERT_MAILBOX_HPP_
#define GUFO_FAMILIES_QWEN_QWEN4EXP_ENGINE_ROCM_EXPERT_MAILBOX_HPP_

#include <hip/hip_runtime.h>

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <memory>
#include <string>

#include "src/families/qwen/qwen4exp_engine/rocm/expert_mailbox_layout.hpp"

namespace gufo::models::qwen4exp::rocm {

/// Owner of the pinned host memory shared by the main device and the helper
/// device of the expert split (protocol: docs/internal/expert-mailbox-protocol.md).
///
/// Two allocation modes:
///  - kHipPinned: hipHostMalloc(Portable|Mapped|Coherent), exactly what the
///    ROCm-only expert split has always used.
///  - kShared: page-aligned mmap(MAP_SHARED|MAP_ANONYMOUS), zeroed by the
///    kernel and registered with hipHostRegister(Mapped|Portable). `host()` /
///    `size()` (and `wide_host()` / `wide_size()`) are the raw pages a plugin
///    can cudaHostRegister too.
/// Teardown order for kShared: the other runtime unregisters first (a CUDA
/// plugin cudaHostUnregister), then Release()/the destructor hipHostUnregister
/// and munmap. Never free the pages while any device may still touch them.
class ExpertMailbox {
public:
  enum class Mode { kHipPinned, kShared };

  static std::unique_ptr<ExpertMailbox> Create(const ExpertMailboxLayout& layout,
                                               Mode mode,
                                               std::string* error_msg);
  ~ExpertMailbox();
  ExpertMailbox(const ExpertMailbox&) = delete;
  ExpertMailbox& operator=(const ExpertMailbox&) = delete;

  /// Frees (kHipPinned) or unregisters+unmaps (kShared) everything. Idempotent.
  void Release();

  /// Allocates the wide mailbox for passes of up to `rows` rows with `hot`
  /// local experts per layer. Idempotent (a second call is a no-op).
  bool EnableWide(std::uint32_t rows, std::uint32_t hot, std::string* error_msg);

  [[nodiscard]] Mode mode() const noexcept { return mode_; }
  [[nodiscard]] const ExpertMailboxLayout& layout() const noexcept { return layout_; }
  [[nodiscard]] char* host() const noexcept { return host_; }
  [[nodiscard]] std::size_t size() const noexcept { return size_; }
  [[nodiscard]] bool wide_enabled() const noexcept { return wide_host_ != nullptr; }
  [[nodiscard]] const ExpertWideLayout& wide_layout() const noexcept { return wide_layout_; }
  [[nodiscard]] char* wide_host() const noexcept { return wide_host_; }
  [[nodiscard]] std::size_t wide_size() const noexcept { return wide_size_; }

  /// Device view of host memory inside this mailbox for `device` (hip numbering).
  /// nullptr on failure.
  [[nodiscard]] void* DevicePointer(int device, const void* host_ptr) const;

  // ---- Host-side views (volatile words; the devices write them) ----
  [[nodiscard]] volatile std::uint32_t* requests(std::uint32_t layer) const {
    return reinterpret_cast<volatile std::uint32_t*>(
        host_ + layout_.RequestsOffset(layer));
  }
  [[nodiscard]] volatile std::uint32_t* answers(std::uint32_t layer) const {
    return reinterpret_cast<volatile std::uint32_t*>(
        host_ + layout_.AnswersOffset(layer));
  }
  [[nodiscard]] volatile std::uint32_t* fault() const {
    return reinterpret_cast<volatile std::uint32_t*>(host_ + layout_.fault_offset);
  }
  [[nodiscard]] const volatile std::uint32_t* picks() const {
    return reinterpret_cast<const volatile std::uint32_t*>(host_ + layout_.picks_offset);
  }
  [[nodiscard]] const volatile std::uint64_t* waited() const {
    return reinterpret_cast<const volatile std::uint64_t*>(host_ + layout_.waited_offset);
  }
  [[nodiscard]] const volatile std::uint64_t* wide_waited() const {
    return reinterpret_cast<const volatile std::uint64_t*>(host_ + layout_.wide_waited_offset);
  }
  [[nodiscard]] volatile std::uint32_t* wide_counts() const {
    return reinterpret_cast<volatile std::uint32_t*>(wide_host_ + wide_layout_.counts_offset);
  }
  /// Zeroes the first `hot` wide pick counts (main side, before each wide post).
  void ClearWideCounts(std::uint32_t hot) const {
    std::memset(wide_host_ + wide_layout_.counts_offset, 0,
                hot * sizeof(std::uint32_t));
  }
  [[nodiscard]] float* wide_out() const {
    return reinterpret_cast<float*>(wide_host_ + wide_layout_.out_offset);
  }
  [[nodiscard]] std::int32_t* wide_tiles() const {
    return reinterpret_cast<std::int32_t*>(wide_host_ + wide_layout_.tiles_offset);
  }

  // ---- Host-side protocol actions (both devices drained / idle) ----
  /// Sets the fault word to kAbandoned: every pending and future wait of the
  /// pass ends at once (not an error). Follow with a drain and ResolveFault().
  void MarkAbandoned() const { *fault() = kMailboxAbandoned; }
  /// After both devices drained: makes every layer's answers == requests,
  /// reads and clears the fault word, returns what it held (0 = none,
  /// kMailboxAbandoned = abandoned, else timed-out layer + 1).
  std::uint32_t ResolveFault() const;

private:
  ExpertMailbox() = default;
  static bool Alloc(Mode mode, std::size_t bytes, char** host,
                    std::size_t* mapped, std::string* error_msg,
                    const char* what);
  static void Free(Mode mode, char** host, std::size_t* mapped);

  Mode mode_{Mode::kHipPinned};
  ExpertMailboxLayout layout_{};
  char* host_{nullptr};
  std::size_t size_{0};
  ExpertWideLayout wide_layout_{};
  char* wide_host_{nullptr};
  std::size_t wide_size_{0};
};

}  // namespace gufo::models::qwen4exp::rocm

#endif  // GUFO_FAMILIES_QWEN_QWEN4EXP_ENGINE_ROCM_EXPERT_MAILBOX_HPP_
