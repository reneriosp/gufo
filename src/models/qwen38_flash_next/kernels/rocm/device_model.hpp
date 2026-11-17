#ifndef GUFO_MODELS_QWEN38_FLASH_NEXT_KERNELS_ROCM_DEVICE_MODEL_HPP_
#define GUFO_MODELS_QWEN38_FLASH_NEXT_KERNELS_ROCM_DEVICE_MODEL_HPP_

#include <cstddef>
#include <cstdint>
#include <gufo/ext/gguf_reader.hpp>
#include <memory>
#include <span>
#include <string>
#include <vector>

#include "src/models/qwen38_flash_next/abliteration.hpp"
#include "src/models/qwen38_flash_next/kernels/rocm/expert_plan.hpp"
#include "src/models/qwen38_flash_next/kernels/rocm/npu_gemm.hpp"
#include "src/models/qwen38_flash_next/weights.hpp"

namespace gufo::models::qwen38_flash_next::rocm {

/// One weight resident in device memory, still in its GGUF encoding.
struct DeviceTensor {
  void* data{nullptr};
  core::GgmlType type{core::GgmlType::kF32};
  std::uint32_t cols{0};
  std::uint32_t rows{0};
  std::uint32_t experts{1};

  [[nodiscard]] bool empty() const noexcept { return data == nullptr; }
  [[nodiscard]] const float* f32() const noexcept {
    return static_cast<const float*>(data);
  }
};

struct DeviceMixer {
  DeviceTensor norm;
  DeviceTensor down;
  DeviceTensor up;
  DeviceTensor inject;
};

struct DeviceLayer {
  bool linear{false};
  /// The routed expert tensors hold only the experts the expert helper does
  /// not (ExpertPlan::freed), renumbered: every pass must go through the
  /// helper.
  bool cold_only{false};
  DeviceMixer hc_attn;
  DeviceMixer hc_ffn;

  DeviceTensor ssm_qkv, ssm_gate, ssm_conv1d, ssm_dt, ssm_a, ssm_norm, ssm_out;
  /// qkv and gate rows stacked ([hidden -> conv channels + value dim]) when
  /// both are Q8_0; then ssm_qkv/ssm_gate are empty.
  DeviceTensor ssm_in;
  /// alpha and beta rows stacked: [hidden -> 2 * v_heads] F16.
  DeviceTensor ssm_alpha_beta;
  DeviceTensor attn_q, attn_k, attn_v, attn_out, attn_q_norm, attn_k_norm,
      indexer_q, indexer_k, indexer_q_norm, indexer_k_norm;
  /// [q|gate ; k ; v] rows stacked when all are Q8_0; then attn_q/k/v are
  /// empty.
  DeviceTensor attn_qkv;
  DeviceTensor ple_key, ple_value, ple_norm_key, ple_norm_query, ple_norm_conv,
      ple_conv1d;
  /// Router rows followed by the shared-expert gate row:
  /// [hidden -> num_experts + 1] F16.
  DeviceTensor router;
  DeviceTensor ffn_gate_exps, ffn_up_exps, ffn_down_exps, shexp_gate, shexp_up,
      shexp_down;
  DeviceTensor nextn_enorm, nextn_hnorm, nextn_fc_embedding, nextn_fc_hidden;
  DeviceMixer nextn_head;
  /// NPU weight buffer ids (ported from the fork); empty when the NPU is off.
  std::vector<int> npu_z, npu_shexp, npu_ssm_all, npu_qkv_all;
};

/// How Upload stores a hyper-connection inject projection read in `disk`
/// format. The binder accepts F32, Q8_0 and BF16 rows, and each reaches the
/// device as F32 rows for the fused inject kernels, which compute a prompt
/// row the same way at any pass width. A separate 16-bit projection would
/// take the library GEMM, whose sums depend on the pass width, and on the
/// wide HC route it shares the half staging buffer with the mixed row.
enum class HcInjectUpload { kCopy, kExpandQ8_0, kWidenBF16 };

[[nodiscard]] constexpr HcInjectUpload HcInjectUploadFor(
    core::GgmlType disk) noexcept {
  switch (disk) {
    case core::GgmlType::kQ8_0:
      return HcInjectUpload::kExpandQ8_0;
    case core::GgmlType::kBF16:
      return HcInjectUpload::kWidenBF16;
    default:
      return HcInjectUpload::kCopy;
  }
}

/// Widens `count` BF16 values to F32 exactly: a BF16 value is the upper half
/// of an F32.
void WidenBF16(const std::uint16_t* src, float* dst,
               std::size_t count) noexcept;

/// The part of the model one device holds when the layers are split across
/// two GPUs: layers [first, end), the token embedding, the output head and
/// the MTP block. A whole model is the default.
struct DeviceSlice {
  std::uint32_t first{0};
  std::uint32_t end{0xFFFFFFFFU};
  bool embedding{true};
  bool head{true};
  bool mtp{true};
  int device{-1};  ///< HIP device to allocate on; -1: the current one
};

/// The trunk (and optionally the MTP draft block) uploaded to the GPU. The
/// n-gram table is never uploaded: it is read from disk per token.
class DeviceModel {
public:
  ~DeviceModel();
  DeviceModel(const DeviceModel&) = delete;
  DeviceModel& operator=(const DeviceModel&) = delete;

  /// Streams tensors from the same open files used to bind their metadata.
  [[nodiscard]] static std::unique_ptr<DeviceModel> Upload(
      const ModelWeights& weights, const core::GgufReader& reader,
      const MtpWeights* mtp, const core::GgufReader* mtp_reader,
      std::string* error_msg = nullptr, const DeviceSlice& slice = {},
      const ExpertPlan* expert_plan = nullptr);

  const Config& config() const noexcept { return config_; }
  const DeviceSlice& slice() const noexcept { return slice_; }
  const DeviceTensor& token_embd() const noexcept { return token_embd_; }
  const DeviceTensor& output() const noexcept { return output_; }
  /// The leading output() rows the MTP draft head scores (see
  /// draft_vocab.hpp): a Q4_K copy of a Q8_0 head, else those rows in
  /// place; empty when the draft projects the full vocabulary.
  const DeviceTensor& draft_output() const noexcept { return draft_output_; }
  /// Special tokens above the prefix: the first rows of each session's
  /// draft table.
  std::span<const std::int32_t> draft_specials() const noexcept {
    return draft_specials_;
  }
  /// Bytes of one output() row.
  std::size_t output_row_bytes() const noexcept {
    return output_.rows == 0 ? 0 : output_bytes_ / output_.rows;
  }
  /// Drafts score output() rows [0, prefix_rows) plus a per-session table
  /// that starts with `specials`. The rows of a Q8_0 head are requantized
  /// to Q4_K once, here; the table keeps the head's format. Draft proposals
  /// only steer speculation: the target still verifies every token, so greedy
  /// text is unchanged. Sampled text can differ: a smaller head changes
  /// acceptance, and so the later random draws.
  [[nodiscard]] bool SetDraftVocab(std::uint32_t prefix_rows,
                                   std::vector<std::int32_t> specials,
                                   std::string* error_msg);
  /// The abliteration adapter's direction on the device and where it applies
  /// (see abliteration.hpp); empty when no adapter is loaded.
  struct DeviceAbliteration {
    const float* direction{nullptr};
    float scale{1.0F};
    std::vector<std::uint8_t> mixer_layers, ffn_layers;
    bool embedding{false};
    bool ple_value{false};
  };
  [[nodiscard]] bool SetAbliteration(const Abliteration& adapter,
                                     std::string* error_msg);
  /// Null when no adapter is loaded.
  const DeviceAbliteration* abliteration() const noexcept {
    return abliteration_.direction != nullptr ? &abliteration_ : nullptr;
  }
  const DeviceMixer& hc_head() const noexcept { return hc_head_; }
  const std::vector<DeviceLayer>& layers() const noexcept { return layers_; }
  /// The NPU GEMM engine, or null when the NPU is not in use.
  NpuGemm* npu() const noexcept { return npu_.get(); }
  /// Instruction program and padded token count of an NPU group of `rows`
  /// rows (see the fork's docs); -1 when only full groups are served.
  int NpuProgramFor(std::uint32_t rows,
                    std::uint32_t* run_tokens) const noexcept;
  [[nodiscard]] bool has_mtp() const noexcept { return has_mtp_; }
  const DeviceLayer& mtp() const noexcept { return mtp_; }
  [[nodiscard]] std::size_t resident_bytes() const noexcept { return bytes_; }
  /// Widest K among the BF16/F16 matrices (activation staging for hipBLAS).
  [[nodiscard]] std::size_t max_half_cols() const noexcept {
    return max_half_cols_;
  }
  /// Widest K among the Q8_0 matrices (decode activation quantization).
  [[nodiscard]] std::size_t max_q8_cols() const noexcept {
    return max_q8_cols_;
  }

private:
  friend struct DeviceModelTestAccess;  // synthetic models in GPU tests
  DeviceModel() = default;

  Config config_;
  DeviceSlice slice_;
  DeviceTensor token_embd_;
  DeviceTensor output_;
  std::size_t output_bytes_{0};
  DeviceTensor draft_output_;
  std::vector<std::int32_t> draft_specials_;
  DeviceMixer hc_head_;
  std::vector<DeviceLayer> layers_;
  std::unique_ptr<NpuGemm> npu_;
  int npu_m_program_[9]{-1, -1, -1, -1, -1, -1, -1, -1, 0};
  bool npu_m_runtime_{false};
  DeviceLayer mtp_;
  bool has_mtp_{false};
  DeviceAbliteration abliteration_;
  std::vector<void*> allocations_;
  std::size_t bytes_{0};
  std::size_t max_half_cols_{1};
  std::size_t max_q8_cols_{32};
};

}  // namespace gufo::models::qwen38_flash_next::rocm

#endif  // GUFO_MODELS_QWEN38_FLASH_NEXT_KERNELS_ROCM_DEVICE_MODEL_HPP_
