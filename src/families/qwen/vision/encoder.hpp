#ifndef GUFO_MODELS_QWEN_VISION_ENCODER_HPP_
#define GUFO_MODELS_QWEN_VISION_ENCODER_HPP_

#include <array>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <memory>
#include <span>
#include <string>
#include <vector>

#include "src/formats/image/image.hpp"

namespace gufo::models::qwen::vision {

/// Shared Qwen3.8 ViT operator graph. Each model supplies and validates its
/// own projector/output width; language-model state never lives here.
class Encoder {
public:
  class Embedding {
  public:
    ~Embedding();
    Embedding(const Embedding&) = delete;
    Embedding& operator=(const Embedding&) = delete;
    [[nodiscard]] const float* data() const noexcept { return data_; }
    [[nodiscard]] std::uint32_t rows() const noexcept { return rows_; }
    [[nodiscard]] std::uint32_t width() const noexcept { return width_; }

  private:
    friend class Encoder;
    Embedding() = default;
    float* data_{nullptr};
    std::uint32_t rows_{0};
    std::uint32_t width_{0};
  };

  using Observer =
      std::function<void(std::string_view, std::span<const float>)>;
  using CancellationCheck = std::function<bool()>;
  Encoder(const std::filesystem::path& path, std::uint32_t output_width);
  /// An explicit sidecar is required to exist. Otherwise discover the canonical
  /// sidecar beside the target or its quantization subdirectory.
  [[nodiscard]] static std::shared_ptr<Encoder> Open(
      const std::filesystem::path& target, const std::filesystem::path& sidecar,
      std::uint32_t output_width);
  ~Encoder();
  Encoder(const Encoder&) = delete;
  Encoder& operator=(const Encoder&) = delete;
  [[nodiscard]] const std::string& identity() const;
  [[nodiscard]] std::size_t ResidentBytes() const noexcept;
  /// Upload the weights now instead of in the first Encode. Repeated calls
  /// keep the existing upload.
  void Upload();
  /// Serialized by the owning model scheduler. Pixel grid is already resized.
  /// Uploads the weights if Upload has not; scratch is bounded by image
  /// dimensions.
  [[nodiscard]] std::shared_ptr<const Embedding> Encode(
      const core::Image& image, const Observer& observer = {},
      const CancellationCheck& is_cancelled = {});

  /// An image whose pixels are produced only if the result is not already
  /// cached. With `keyed`, `key` identifies the resized pixels by their source
  /// (a digest of the original bytes and the preprocessing version) so both
  /// cache tiers can answer without decoding the image. Otherwise the cache
  /// key is a hash of the pixels, as for the overload above.
  struct LazyImage {
    std::uint32_t width{0};  ///< resized grid, multiples of 32
    std::uint32_t height{0};
    bool keyed{false};
    std::array<std::uint8_t, 32> key{};
    std::function<const core::Image&()> pixels;
  };
  [[nodiscard]] std::shared_ptr<const Embedding> Encode(
      const LazyImage& image, const Observer& observer = {},
      const CancellationCheck& is_cancelled = {});

private:
  /// Encode on the encoder's own device (GUFO_VISION_DEVICE, else the
  /// caller's). The result's buffer is on that device.
  [[nodiscard]] std::shared_ptr<const Embedding> EncodeOnDevice(
      const LazyImage& image, const Observer& observer,
      const CancellationCheck& is_cancelled);

  struct Impl;
  std::unique_ptr<Impl> impl_;
};

/// Hash the sidecar and upload its weights while the model loads, before the
/// runner claims state capacity and the RAM cache is sized. Otherwise the first
/// image request hashes the whole sidecar in its queue time and uploads the
/// weights in its prefill, after admission and the cache were sized without
/// them. Logs `event=vision_prepared`; a null encoder is a no-op.
void PrepareForServing(const std::shared_ptr<Encoder>& encoder);

}  // namespace gufo::models::qwen::vision
#endif
