#include "src/models/qwen38_flash_next/abliteration.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <memory>
#include <sstream>
#include <string_view>

#include "src/platform/crypto/sha256.hpp"
#include "src/formats/gguf/cpp/gguf_reader.hpp"
#include "src/runtime/quant/ggml_dequant.hpp"

namespace gufo::models::qwen38_flash_next {
namespace {

using core::GgmlType;

constexpr std::string_view kASuffix = ".weight.lora_a";
constexpr std::string_view kBSuffix = ".weight.lora_b";

struct Fail {
  std::string* error;
  bool operator()(const std::string& message) const {
    if (error != nullptr)
      *error = "abliteration adapter: " + message;
    return false;
  }
};

/// "blk.12.ssm_out.weight.lora_a" -> layer 12, site "ssm_out".
struct SiteName {
  bool is_a{false};
  bool block{false};
  std::uint32_t layer{0};
  std::string site;
};

std::optional<SiteName> ParseName(std::string_view name) {
  SiteName parsed;
  if (name.ends_with(kASuffix)) {
    parsed.is_a = true;
    name.remove_suffix(kASuffix.size());
  } else if (name.ends_with(kBSuffix)) {
    name.remove_suffix(kBSuffix.size());
  } else {
    return std::nullopt;
  }
  if (name.starts_with("blk.")) {
    name.remove_prefix(4);
    std::uint32_t layer = 0;
    std::size_t digits = 0;
    while (digits < name.size() && name[digits] >= '0' && name[digits] <= '9') {
      layer = layer * 10 + static_cast<std::uint32_t>(name[digits] - '0');
      ++digits;
    }
    if (digits == 0 || digits >= name.size() || name[digits] != '.')
      return std::nullopt;
    parsed.block = true;
    parsed.layer = layer;
    name.remove_prefix(digits + 1);
  }
  parsed.site = std::string(name);
  return parsed;
}

const float* F32Data(const core::GgufTensorInfo& t) {
  return static_cast<const float*>(t.data);
}

double Dot(std::span<const float> a, std::span<const float> b) {
  double sum = 0.0;
  for (std::size_t i = 0; i < a.size(); ++i)
    sum += static_cast<double>(a[i]) * static_cast<double>(b[i]);
  return sum;
}

}  // namespace

ProjectionMatch ComparePositionally(std::span<const float> lora_a,
                                    std::span<const float> expected) noexcept {
  ProjectionMatch match;
  if (lora_a.size() != expected.size() || lora_a.empty())
    return match;
  const double dot = Dot(lora_a, expected);
  const double na = std::sqrt(Dot(lora_a, lora_a));
  const double ne = std::sqrt(Dot(expected, expected));
  if (na == 0.0 || ne == 0.0)
    return match;
  match.cosine = dot / (na * ne);
  match.norm_ratio = na / ne;
  return match;
}

bool RowSum(const TensorRef& weight, std::uint64_t expert,
            std::span<const float> r, std::vector<float>* out) {
  if (weight.empty() || expert >= weight.experts || r.size() != weight.rows)
    return false;
  std::vector<float> row(weight.cols);
  std::vector<double> sum(weight.cols, 0.0);
  const std::uint8_t* base = weight.Expert(expert);
  const std::size_t row_bytes = weight.RowBytes();
  for (std::uint64_t i = 0; i < weight.rows; ++i) {
    if (!quant::DequantizeRow(weight.type, base + i * row_bytes, row.data(),
                              weight.cols))
      return false;
    const double ri = r[i];
    for (std::uint64_t j = 0; j < weight.cols; ++j)
      sum[j] += ri * static_cast<double>(row[j]);
  }
  out->assign(sum.begin(), sum.end());
  for (auto& v : *out)
    v = static_cast<float>(v);
  return true;
}

std::optional<Abliteration> LoadAbliteration(const std::filesystem::path& path,
                                             const ModelWeights& weights,
                                             float scale_multiplier,
                                             std::string* error) {
  const Fail fail{error};
  std::string open_error;
  auto reader = core::GgufReader::OpenFile(path, &open_error);
  if (!reader) {
    fail("cannot open " + path.string() + ": " + open_error);
    return std::nullopt;
  }
  const Config& c = weights.config;
  const auto type = reader->GetMetadataString("general.type");
  const auto kind = reader->GetMetadataString("adapter.type");
  if (!type || *type != "adapter" || !kind || *kind != "lora") {
    fail("not a LoRA adapter (general.type / adapter.type)");
    return std::nullopt;
  }
  const float alpha = reader->GetMetadataFloat32("adapter.lora_alpha").value_or(0.0F);

  // ---- pass 1: shapes, one direction, coverage ---------------------------
  std::vector<float> r;  // the first lora_b, then unit-checked
  Abliteration out;
  out.mixer_layers.assign(c.num_layers, 0);
  out.ffn_layers.assign(c.num_layers, 0);
  std::vector<std::uint8_t> shexp(c.num_layers, 0), exps(c.num_layers, 0);
  std::uint64_t sites = 0;
  std::uint32_t rank = 0;
  const auto layer_ok = [&](std::uint32_t layer) { return layer < c.num_layers; };

  const auto check_b = [&](const core::GgufTensorInfo& t, std::string_view name,
                           std::uint64_t experts) -> bool {
    // dims (rank, hidden[, experts])
    if (t.type != GgmlType::kF32 || t.dimensions.size() < 2)
      return fail(std::string(name) + " must be an F32 matrix");
    if (t.dimensions[1] != c.hidden_size)
      return fail(std::string(name) + " does not write the hidden size");
    const std::uint64_t e = t.dimensions.size() > 2 ? t.dimensions[2] : 1;
    if (e != experts)
      return fail(std::string(name) + " has the wrong expert count");
    if (t.dimensions[0] != 1)
      return fail(std::string(name) + " is not rank 1");
    rank = 1;
    const float* data = F32Data(t);
    for (std::uint64_t k = 0; k < e; ++k) {
      std::span<const float> b(data + k * c.hidden_size, c.hidden_size);
      if (r.empty()) {
        r.assign(b.begin(), b.end());
        const double norm = std::sqrt(Dot(r, r));
        if (std::abs(norm - 1.0) > 1e-3)
          return fail("the direction is not a unit vector (norm " +
                      std::to_string(norm) + ")");
        continue;
      }
      const double dot = Dot(r, b);
      const double nb = std::sqrt(Dot(b, b));
      if (std::abs(nb - 1.0) > 1e-3 || dot / nb < 0.9999)
        return fail(std::string(name) +
                    " is not the adapter's one direction (differing lora_b "
                    "needs a general LoRA, which this engine does not apply)");
    }
    return true;
  };

  for (const auto& t : reader->GetTensors()) {
    const auto parsed = ParseName(t.name);
    if (!parsed)
      return fail("unexpected tensor " + std::string(t.name)), std::nullopt;
    ++sites;
    if (!parsed->is_a) {
      // lora_b: shape and direction (a is checked against it below).
      if (parsed->block ? false : parsed->site != "token_embd")
        return fail("unsupported site " + std::string(t.name)), std::nullopt;
      std::uint64_t experts = 1;
      if (parsed->block && parsed->site == "ffn_down_exps")
        experts = c.num_experts;
      if (!check_b(t, t.name, experts))
        return std::nullopt;
      continue;
    }
    if (t.type != GgmlType::kF32)
      return fail(std::string(t.name) + " must be F32"), std::nullopt;
    if (!parsed->block) {
      if (parsed->site != "token_embd")
        return fail("unsupported site " + std::string(t.name)), std::nullopt;
      if (t.dimensions.size() != 2 || t.dimensions[0] != 1 ||
          t.dimensions[1] != weights.token_embd.rows)
        return fail("token_embd lora_a does not match the vocabulary"),
               std::nullopt;
      out.embedding = true;
      continue;
    }
    if (!layer_ok(parsed->layer))
      return fail(std::string(t.name) + " is outside the model's layers"),
             std::nullopt;
    const auto& l = weights.layers[parsed->layer];
    const TensorRef* w = nullptr;
    std::uint64_t experts = 1;
    if (parsed->site == "ssm_out" && l.linear) {
      w = &l.ssm_out;
      out.mixer_layers[parsed->layer] = 1;
    } else if (parsed->site == "attn_output" && !l.linear) {
      w = &l.attn_out;
      out.mixer_layers[parsed->layer] = 1;
    } else if (parsed->site == "ffn_down_shexp") {
      w = &l.shexp_down;
      shexp[parsed->layer] = 1;
    } else if (parsed->site == "ffn_down_exps") {
      w = &l.ffn_down_exps;
      experts = c.num_experts;
      exps[parsed->layer] = 1;
    } else if (parsed->site == "ple_value" && c.IsPleLayer(parsed->layer)) {
      w = &l.ple_value;
      out.ple_value = true;
    } else {
      return fail("unsupported site " + std::string(t.name)), std::nullopt;
    }
    if (w->empty() || t.dimensions.size() < 2 || t.dimensions[0] != w->cols ||
        t.dimensions[1] != 1 ||
        (experts > 1 && (t.dimensions.size() != 3 || t.dimensions[2] != experts)))
      return fail(std::string(t.name) + " does not match the weight's input"),
             std::nullopt;
  }
  if (r.empty() || rank != 1)
    return fail("no rank-1 lora_b found"), std::nullopt;
  // Projecting a block output is exact only where the adapter changes the
  // whole block output: a mixer needs its one output weight, an FFN both the
  // shared and the routed down projections.
  std::uint32_t mixers = 0, ffns = 0;
  for (std::uint32_t i = 0; i < c.num_layers; ++i) {
    if (shexp[i] != exps[i])
      return fail("layer " + std::to_string(i) +
                  " adapts only part of its FFN output"),
             std::nullopt;
    out.ffn_layers[i] = shexp[i];
    mixers += out.mixer_layers[i];
    ffns += out.ffn_layers[i];
  }
  if (mixers + ffns == 0 && !out.embedding && !out.ple_value)
    return fail("the adapter has no supported site"), std::nullopt;

  // ---- pass 2: lora_a must be -(r^T W) on samples of every site type -----
  std::uint32_t checked = 0;
  const auto verify = [&](const std::string& name, const TensorRef& w,
                          std::uint64_t expert) -> bool {
    const auto* a = reader->FindTensor(name);
    if (a == nullptr)
      return fail("missing " + name);
    std::vector<float> rw;
    if (!RowSum(w, expert, r, &rw))
      return fail("cannot read weight for " + name);
    for (auto& v : rw)
      v = -v;
    const auto match = ComparePositionally(
        std::span<const float>(F32Data(*a) + expert * w.cols, w.cols), rw);
    if (!match.Ok()) {
      std::ostringstream message;
      message << name << " is not -(r^T W) of this model's weight (cosine "
              << match.cosine << ", norm ratio " << match.norm_ratio
              << "): the adapter was made for another model or is not a pure "
                 "projection";
      return fail(message.str());
    }
    ++checked;
    return true;
  };
  const auto sample_layers = [&](auto&& wanted) {
    std::vector<std::uint32_t> picks;
    for (std::uint32_t i = 0; i < c.num_layers; ++i)
      if (wanted(i)) {
        picks.push_back(i);
        break;
      }
    for (std::uint32_t i = c.num_layers; i-- > 0;)
      if (wanted(i)) {
        if (picks.empty() || picks.back() != i)
          picks.push_back(i);
        break;
      }
    return picks;
  };
  const auto site = [](std::uint32_t layer, const char* site, const char* ab) {
    return "blk." + std::to_string(layer) + "." + site + ".weight.lora_" + ab;
  };
  for (const auto i : sample_layers([&](std::uint32_t k) {
         return out.mixer_layers[k] && weights.layers[k].linear;
       }))
    if (!verify(site(i, "ssm_out", "a"), weights.layers[i].ssm_out, 0))
      return std::nullopt;
  for (const auto i : sample_layers([&](std::uint32_t k) {
         return out.mixer_layers[k] && !weights.layers[k].linear;
       }))
    if (!verify(site(i, "attn_output", "a"), weights.layers[i].attn_out, 0))
      return std::nullopt;
  for (const auto i : sample_layers([&](std::uint32_t k) { return out.ffn_layers[k]; })) {
    if (!verify(site(i, "ffn_down_shexp", "a"), weights.layers[i].shexp_down, 0))
      return std::nullopt;
    for (const std::uint64_t e : {std::uint64_t{0},
                                  std::uint64_t{c.num_experts / 2},
                                  std::uint64_t{c.num_experts - 1}})
      if (!verify(site(i, "ffn_down_exps", "a"), weights.layers[i].ffn_down_exps,
                  e))
        return std::nullopt;
  }
  if (out.ple_value)
    if (!verify(site(static_cast<std::uint32_t>(c.ple_layer), "ple_value", "a"),
                weights.layers[static_cast<std::uint32_t>(c.ple_layer)].ple_value,
                0))
      return std::nullopt;
  if (out.embedding) {
    const auto* a = reader->FindTensor("token_embd.weight.lora_a");
    const TensorRef& e = weights.token_embd;
    std::vector<float> row(e.cols), got, want;
    const std::uint64_t picks = std::min<std::uint64_t>(512, e.rows);
    for (std::uint64_t k = 0; k < picks; ++k) {
      const std::uint64_t t = k * (e.rows / picks);
      if (!quant::DequantizeRow(e.type, e.Expert(0) + t * e.RowBytes(),
                                row.data(), e.cols))
        return fail("cannot read token_embd"), std::nullopt;
      want.push_back(static_cast<float>(-Dot(row, r)));
      got.push_back(F32Data(*a)[t]);
    }
    const auto match = ComparePositionally(got, want);
    if (!match.Ok()) {
      std::ostringstream message;
      message << "token_embd.weight.lora_a is not -(E r) of this model's "
                 "embedding (cosine "
              << match.cosine << ", norm ratio " << match.norm_ratio << ")";
      return fail(message.str()), std::nullopt;
    }
    ++checked;
  }

  out.direction = std::move(r);
  const float base = alpha != 0.0F ? alpha / static_cast<float>(rank) : 1.0F;
  out.scale = base * scale_multiplier;
  out.fingerprint = crypto::Sha256FileHex(path);
  std::ostringstream summary;
  summary << "sites=" << sites / 2 << " mixer_layers=" << mixers
          << " ffn_layers=" << ffns << " embedding=" << out.embedding
          << " ple_value=" << out.ple_value << " scale=" << out.scale
          << " verified=" << checked << " sha256=" << out.fingerprint;
  out.summary = summary.str();
  return out;
}

}  // namespace gufo::models::qwen38_flash_next
