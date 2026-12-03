#ifndef GUFO_MODELS_QWEN_VISION_PROMPT_HPP_
#define GUFO_MODELS_QWEN_VISION_PROMPT_HPP_

#include <array>
#include <atomic>
#include <cstdint>
#include <memory>
#include <mutex>
#include <span>
#include <string>
#include <vector>

#include "src/families/qwen/text/chat_template.hpp"
#include "src/formats/image/image.hpp"

namespace gufo::models::qwen::vision {

class ImageCache;

inline constexpr std::uint32_t kImageToken = 248056;
inline constexpr std::uint32_t kPatchSize = 16;
inline constexpr std::uint32_t kMergeSize = 2;

struct ImageGrid {
  std::uint32_t offset{0};  ///< physical first image-pad token
  std::uint32_t height{0};  ///< merged language-token grid, not ViT patches
  std::uint32_t width{0};
  bool operator==(const ImageGrid&) const = default;
};

/// Compact request-owned position state, sufficient to restore RoPE without
/// retaining pixels or encoder scratch in a continuation snapshot.
struct RopeLayout {
  std::vector<ImageGrid> images;
  [[nodiscard]] std::array<std::int32_t, 3> Position(
      std::uint32_t physical) const;
  [[nodiscard]] std::int32_t Delta() const;
  [[nodiscard]] std::uint32_t PrefixLength() const;
  /// Images contributing at least one embedding to the computed prefix.
  [[nodiscard]] RopeLayout Prefix(std::uint32_t token_count) const;
  void Validate(std::uint32_t max_context) const;
  bool operator==(const RopeLayout&) const = default;
};

/// The resized RGB8 pixels of one image, produced on first use. An image the
/// server has already decoded is placed and identified from its source digest
/// alone; its pixels are decoded only if the encoder really needs them.
class LazyPixels {
public:
  explicit LazyPixels(std::shared_ptr<const core::Image> ready)
      : ready_(true), value_(std::move(ready)) {}
  LazyPixels(std::shared_ptr<const std::vector<std::uint8_t>> encoded,
             tokenization::ChatMessage::ImageDetail detail)
      : encoded_(std::move(encoded)), detail_(detail) {}
  [[nodiscard]] const core::Image& Get();
  /// True once the pixels exist (always for an image decoded by Prepare).
  [[nodiscard]] bool Ready() const noexcept { return ready_.load(); }

private:
  std::once_flag once_;
  std::atomic<bool> ready_{false};
  std::shared_ptr<const core::Image> value_;
  std::shared_ptr<const std::vector<std::uint8_t>> encoded_;
  tokenization::ChatMessage::ImageDetail detail_{};
};

struct PreparedImage {
  /// Immutable resized RGB8, decoded on first use. Temporal repetition happens
  /// on GPU; continuation snapshots do not retain pixels.
  std::shared_ptr<LazyPixels> lazy;
  std::uint32_t width{0};  ///< resized pixel grid (multiples of 32)
  std::uint32_t height{0};
  /// Digest of the original bytes, detail and preprocessing version.
  std::array<std::uint8_t, 32> source_digest{};
  ImageGrid grid;
  std::array<std::uint8_t, 32> prefix_identity{};
  [[nodiscard]] const core::Image& Pixels() const { return lazy->Get(); }
};

struct Prompt {
  std::vector<tokenization::TokenId> tokens;
  /// Frontier unchanged when an interrupted assistant is followed by a user.
  std::size_t stable_prefix_tokens{0};
  RopeLayout rope;
  std::vector<PreparedImage> images;
  /// SHA-256 covers each image's source digest (original bytes, detail and
  /// preprocessing version), grid placement, and the model-specific encoder
  /// identity. Tokens remain a separate key.
  std::vector<std::uint8_t> cache_identity;
  [[nodiscard]] std::span<const std::uint8_t> IdentityForPrefix(
      std::size_t token_count) const;
};

/// `kLow` limits both sides of the resized image to 512 pixels, which is at
/// most 16 x 16 merged tokens, unless the model's minimum size is larger. It
/// never exceeds the `kAuto` size. `kAuto` uses the model's full range.
[[nodiscard]] core::Image ResizeImage(
    const core::Image& image, tokenization::ChatMessage::ImageDetail detail);
[[nodiscard]] Prompt Prepare(
    const tokenization::QwenTokenizer& tokenizer,
    std::span<const tokenization::ChatMessage> messages,
    std::span<const tokenization::ChatTool> tools,
    const tokenization::ChatTemplateOptions& options,
    std::string_view encoder_identity, std::uint32_t max_context,
    ImageCache* image_cache = nullptr);

}  // namespace gufo::models::qwen::vision
#endif
