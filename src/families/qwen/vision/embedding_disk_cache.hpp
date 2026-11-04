#ifndef GUFO_MODELS_QWEN_VISION_EMBEDDING_DISK_CACHE_HPP_
#define GUFO_MODELS_QWEN_VISION_EMBEDDING_DISK_CACHE_HPP_

#include <array>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <mutex>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace gufo::models::qwen::vision {

/// Restart-safe tier below the encoder's host-RAM embedding cache. One file
/// per encoded image, named by the hash of the projector identity and the
/// image fingerprint, so a different mmproj can never reuse an entry. Each
/// file carries a header (format version, projector identity, key, shape) and
/// a SHA-256 of the payload; anything that does not verify is treated as a
/// miss and removed. Writes go through a temporary file and an atomic rename,
/// so a crash or a concurrent server never exposes a partial entry. The
/// directory is bounded: after each store the least recently used files
/// (modification time, refreshed on every hit) are removed until the total is
/// within the budget. Failures never fail an encode; they only cost the reuse.
class EmbeddingDiskCache {
public:
  using Key = std::array<std::uint8_t, 32>;

  struct Stats {
    std::size_t hits{0};
    std::size_t misses{0};
    std::size_t stores{0};
    std::size_t evictions{0};
    std::size_t rejected{
        0};  ///< Files that failed verification and were removed.
    std::size_t write_errors{0};
  };

  /// `encoder_identity` is the hex fingerprint of the projector weights.
  EmbeddingDiskCache(std::filesystem::path directory, std::size_t budget_bytes,
                     std::string_view encoder_identity, std::uint32_t width);

  /// True and fills `rows` and `data` when a verified entry exists.
  [[nodiscard]] bool Load(const Key& key, std::uint32_t& rows,
                          std::vector<float>& data);
  /// Best effort. Skipped when the entry alone exceeds the budget.
  void Store(const Key& key, std::uint32_t rows, std::span<const float> data);
  [[nodiscard]] Stats GetStats() const;
  [[nodiscard]] const std::filesystem::path& directory() const noexcept {
    return directory_;
  }

private:
  [[nodiscard]] std::filesystem::path PathFor(const Key& key) const;
  void Prune(const std::filesystem::path& keep);

  std::filesystem::path directory_;
  std::size_t budget_bytes_;
  std::array<std::uint8_t, 32> identity_digest_{};
  std::uint32_t width_;
  mutable std::mutex mutex_;
  Stats stats_;
};

}  // namespace gufo::models::qwen::vision

#endif  // GUFO_MODELS_QWEN_VISION_EMBEDDING_DISK_CACHE_HPP_
