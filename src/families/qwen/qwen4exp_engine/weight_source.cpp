#include "src/families/qwen/qwen4exp_engine/weight_source.hpp"

#include <cstdlib>
#include <filesystem>
#include <optional>
#include <utility>

#include "src/families/qwen/qwen4exp_model/config.hpp"
#include "src/families/qwen/qwen4exp_model/model_traits.hpp"
#include "src/families/qwen/qwen4exp_model/ngram.hpp"
#include "src/families/qwen/qwen4exp_model/rope_scaling.hpp"
#include "src/families/qwen/qwen4exp_model/weights.hpp"
#include "src/families/qwen/text/tokenizer.hpp"

namespace gufo::ext::qwen::qwen4exp {
namespace {

/// The default source: a GGUF trunk (all its shards) and the optional MTP
/// sidecar, bound from their headers and uploaded from their mappings.
class GgufWeightSource final : public WeightSource {
public:
  explicit GgufWeightSource(std::string fallback_name)
      : fallback_name_(std::move(fallback_name)) {}

  [[nodiscard]] bool Probe(const std::string& model_path) const override {
    std::error_code ec;
    return std::filesystem::is_regular_file(model_path, ec);
  }

  bool Open(const std::string& model_path, const std::string& mtp_path,
            std::string* error) override {
    reader_ = core::GgufReader::OpenFile(model_path, error);
    if (!reader_)
      return false;
    if (!mtp_path.empty()) {
      mtp_reader_ = core::GgufReader::OpenFile(mtp_path, error);
      if (!mtp_reader_)
        return false;
    }
    // --engram / GUFO_ENGRAM: the n-gram table of Qwen4 from another GGUF
    // (the files of unsloth's engram/ folder, llama.cpp's --ple). The table
    // is only ever read from disk, so a larger or smaller one costs no memory.
    if (const char* engram = std::getenv("GUFO_ENGRAM");
        engram != nullptr && engram[0] != '\0') {
      engram_reader_ = core::GgufReader::OpenFile(engram, error);
      if (!engram_reader_)
        return false;
    }
    return true;
  }

  bool BindTrunk(ModelWeights* weights, std::string* error) override {
    auto bound = ModelWeights::Bind(*reader_, error);
    if (!bound)
      return false;
    *weights = std::move(*bound);
    if (engram_reader_ != nullptr && weights->config.ple_layer >= 0)
      return UseEngramOverride(weights, error);
    return true;
  }

  bool BindMtp(const Config& trunk, MtpWeights* mtp,
               std::string* error) override {
    if (!mtp_reader_)
      return false;
    auto bound = MtpWeights::Bind(*mtp_reader_, trunk, error);
    if (!bound)
      return false;
    *mtp = std::move(*bound);
    return true;
  }

  std::unique_ptr<tokenization::QwenTokenizer> Tokenizer(
      const Config& config, std::string* error) override {
    (void)config;
    return tokenization::QwenTokenizer::CreateFromGguf(*reader_, error);
  }

  std::unique_ptr<NgramTable> Ngram(const ModelWeights& weights,
                                    std::string* error) override {
    const auto& t = weights.ple_table;
    const auto regions = engram_reader_ != nullptr
                             ? engram_reader_->GetMappedRegions()
                             : reader_->GetMappedRegions();
    return NgramTable::Open(regions[t.shard].file_descriptor, t.file_offset,
                            t.rows, weights.config.ple_head_dim, t.type, error);
  }

  [[nodiscard]] std::span<const core::GgufMappedRegion> Regions(
      bool mtp) const override {
    if (mtp)
      return mtp_reader_ ? mtp_reader_->GetMappedRegions()
                         : std::span<const core::GgufMappedRegion>{};
    return reader_->GetMappedRegions();
  }

  [[nodiscard]] std::string ModelName() const override {
    return std::string(
        reader_->GetMetadataString("general.name").value_or(fallback_name_));
  }

private:
  /// Points the n-gram table at the override file after checking that it is
  /// the same table: 128-wide rows covering every hashed head range.
  bool UseEngramOverride(ModelWeights* weights, std::string* error) {
    const auto fail = [&](const std::string& message) {
      if (error != nullptr)
        *error = "--engram: " + message;
      return false;
    };
    const auto* info =
        engram_reader_->FindTensor("per_layer_token_embd.weight");
    if (info == nullptr || info->dimensions.size() != 2)
      return fail("no per_layer_token_embd.weight in the file");
    const auto& config = weights->config;
    if (info->dimensions[0] != config.ple_head_dim ||
        info->dimensions[1] < config.ple_rows) {
      return fail("table is " + std::to_string(info->dimensions[0]) + " x " +
                  std::to_string(info->dimensions[1]) + ", the model needs " +
                  std::to_string(config.ple_head_dim) + " x at least " +
                  std::to_string(config.ple_rows));
    }
    const auto regions = engram_reader_->GetMappedRegions();
    if (regions.size() != 1)
      return fail("expected a single-file table, not a split set");
    const auto type = info->type;
    if (type != core::GgmlType::kBF16 && type != core::GgmlType::kQ8_0 &&
        type != core::GgmlType::kIQ4_NL) {
      return fail("table type " + std::string(core::ToString(type)) +
                  " is not read (BF16, Q8_0 and IQ4_NL are)");
    }
    TensorRef t;
    t.data = info->data;
    t.type = type;
    t.cols = info->dimensions[0];
    t.rows = info->dimensions[1];
    t.shard = 0;
    t.file_offset = static_cast<std::uint64_t>(
        static_cast<const std::uint8_t*>(info->data) -
        static_cast<const std::uint8_t*>(regions[0].data));
    t.name = info->name;
    weights->ple_table = t;
    return true;
  }

  std::string fallback_name_;
  std::unique_ptr<core::GgufReader> reader_;
  std::unique_ptr<core::GgufReader> mtp_reader_;
  std::unique_ptr<core::GgufReader> engram_reader_;
};

}  // namespace

std::unique_ptr<WeightSource> CreateGgufWeightSource(
    std::string fallback_name) {
  return std::make_unique<GgufWeightSource>(std::move(fallback_name));
}

}  // namespace gufo::ext::qwen::qwen4exp
