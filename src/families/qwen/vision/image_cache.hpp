#ifndef GUFO_MODELS_QWEN_VISION_IMAGE_CACHE_HPP_
#define GUFO_MODELS_QWEN_VISION_IMAGE_CACHE_HPP_

#include <array>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <list>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

#include "src/families/qwen/text/chat_template.hpp"
#include "src/formats/image/image.hpp"

namespace gufo::models::qwen::vision {

inline constexpr std::string_view kImagePreprocessingVersion =
    "qwen38-image-bicubic-rgb8-bf16-v1";

/// Backend-owned CPU preprocessing reuse, independent of continuation state.
/// Only the encoded bytes and the image detail affect the RGB pixels. The
/// encoder identity still participates in each prompt's continuation identity.
/// The budget counts retained RGB and encoded vector capacity; entry metadata
/// is bounded too because every resized image contains at least 65536 pixels.
/// Eviction drops cache ownership; in-flight prompts keep their immutable
/// pixels alive.
class ImageCache {
public:
  // 128 MiB held only about 13 full-size screenshots, so a longer image
  // conversation re-decoded its oldest images on every request.
  static constexpr std::size_t kDefaultCapacityBytes = 512 * 1024 * 1024;
  explicit ImageCache(std::size_t capacity_bytes = kDefaultCapacityBytes)
      : capacity_bytes_(capacity_bytes) {}

  struct Stats {
    std::size_t entries{0};
    std::size_t pixel_bytes{0};
    std::size_t encoded_bytes{0};
    std::size_t hits{0};
    std::size_t misses{0};
    std::size_t evictions{0};
  };

  /// The resized pixels are a pure function of the original bytes, the
  /// preprocessing version and the final grid size (the detail setting acts
  /// only through that size). So a digest of the bytes plus the grid stands in
  /// for the pixels without decoding the image, and two details that resize
  /// to the same grid share one identity.
  using SourceDigest = std::array<std::uint8_t, 32>;
  struct SourceInfo {
    std::uint32_t width{0};  ///< resized pixel grid
    std::uint32_t height{0};
  };
  struct SourceKey {
    SourceDigest content;  ///< original bytes only
    SourceDigest lookup;   ///< content + detail + preprocessing: keys Known()
  };
  [[nodiscard]] static SourceKey Key(
      const std::shared_ptr<const std::vector<std::uint8_t>>& encoded,
      tokenization::ChatMessage::ImageDetail detail);
  /// Identity of the resized pixels: content, grid size and preprocessing.
  [[nodiscard]] static SourceDigest Identity(const SourceDigest& content,
                                             SourceInfo grid);
  /// Sources that decoded successfully in this process, with their resized
  /// size. A request containing one needs neither its pixels nor a decode to
  /// place and identify it. Small (a digest and two integers per source) and
  /// bounded; forgetting a source only costs one decode.
  [[nodiscard]] std::optional<SourceInfo> Known(
      const SourceDigest& digest) const;
  void NoteKnown(const SourceDigest& digest, SourceInfo info);

  [[nodiscard]] std::shared_ptr<const core::Image> Get(
      const std::shared_ptr<const std::vector<std::uint8_t>>& encoded,
      tokenization::ChatMessage::ImageDetail detail);
  [[nodiscard]] Stats GetStats() const;

private:
  struct Entry {
    std::size_t key;
    tokenization::ChatMessage::ImageDetail detail;
    // Exact comparison makes lookup-hash collisions harmless. Including these
    // bytes in the budget bounds reuse even for poorly compressible uploads.
    std::shared_ptr<const std::vector<std::uint8_t>> encoded;
    std::shared_ptr<const core::Image> image;
  };

  const std::size_t capacity_bytes_;
  static constexpr std::size_t kMaxKnownSources = 16384;
  mutable std::mutex mutex_;
  std::list<Entry> entries_;  // Most recently used first.
  Stats stats_;
  std::unordered_map<std::string, SourceInfo> known_;
  std::deque<std::string> known_order_;  // Oldest first.
};

}  // namespace gufo::models::qwen::vision
#endif
