#ifndef GUFO_MODELS_QWEN38_FLASH_NEXT_ABLITERATION_HPP_
#define GUFO_MODELS_QWEN38_FLASH_NEXT_ABLITERATION_HPP_

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <optional>
#include <span>
#include <string>
#include <vector>

#include "src/models/qwen38_flash_next/weights.hpp"

namespace gufo::models::qwen38_flash_next {

/// An abliteration LoRA applied at run time without touching the quantized
/// weights. The adapter is rank 1 and every `lora_b` is the same unit vector
/// `r`, so for each adapted weight W the textbook update
/// `y += scale * b (a . x)` with `a = -(r^T W)` equals removing `r` from the
/// output: `y -= scale * r (r . y)`. The engine therefore projects `r` out of
/// each adapted block output instead of running a dot product per site, which
/// would need every site's input in F32 (the fast paths keep F16 or Q8 rows).
///
/// LoadAbliteration refuses an adapter for which that equivalence does not
/// hold (anything but rank 1, differing or non-unit `lora_b`, a `lora_a` that
/// is not -(r^T W) of the model's weight on the sampled sites, a site this
/// engine does not apply), so a general LoRA never loads as a projection.
struct Abliteration {
  /// The unit vector, `hidden_size` floats.
  std::vector<float> direction;
  /// alpha / rank of the adapter times the caller's multiplier. 1 removes the
  /// direction completely.
  float scale{1.0F};
  /// Per layer (0/1): the mixer output (`ssm_out` or `attn_output`) and the
  /// FFN output (shared expert and routed experts together) are adapted.
  std::vector<std::uint8_t> mixer_layers;
  std::vector<std::uint8_t> ffn_layers;
  /// The token embedding rows and the PLE value projection are adapted.
  bool embedding{false};
  bool ple_value{false};
  /// SHA-256 of the adapter file (hex): part of the cache identity.
  std::string fingerprint;
  /// One line for the server log.
  std::string summary;
};

/// Result of comparing a `lora_a` with its expected `-(r^T W)`.
struct ProjectionMatch {
  double cosine{0.0};
  double norm_ratio{0.0};  ///< |lora_a| / |expected|
  [[nodiscard]] bool Ok() const noexcept {
    return cosine >= 0.999 && norm_ratio >= 0.97 && norm_ratio <= 1.03;
  }
};
[[nodiscard]] ProjectionMatch ComparePositionally(
    std::span<const float> lora_a, std::span<const float> expected) noexcept;

/// `out[j] = sum_i r[i] * W[i][j]` over the rows of `weight` (an expert of a
/// stacked tensor when `expert` > 0), dequantized row by row. False for a
/// storage type the dequantizer does not know.
[[nodiscard]] bool RowSum(const TensorRef& weight, std::uint64_t expert,
                          std::span<const float> r, std::vector<float>* out);

/// Opens `path` and validates it against `weights` (see Abliteration).
/// `scale_multiplier` scales the removal (1 = complete).
[[nodiscard]] std::optional<Abliteration> LoadAbliteration(
    const std::filesystem::path& path, const ModelWeights& weights,
    float scale_multiplier, std::string* error);

}  // namespace gufo::models::qwen38_flash_next

#endif  // GUFO_MODELS_QWEN38_FLASH_NEXT_ABLITERATION_HPP_
