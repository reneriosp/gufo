// The abliteration adapter is applied as a projection of one direction out of
// each adapted block output (src/families/qwen/qwen4exp_engine/abliteration.hpp).
// These checks cover the arithmetic that equivalence rests on, on small
// synthetic matrices: no model weights or GPU needed.
#include "src/models/qwen38_flash_next/traits.hpp"
#include "src/families/qwen/qwen4exp_engine/abliteration.hpp"

#include <cmath>
#include <cstdint>
#include <iostream>
#include <random>
#include <span>
#include <stdexcept>
#include <vector>

#include "src/families/qwen/qwen4exp_engine/continuation_identity.hpp"

namespace qfn = gufo::models::qwen4exp;

namespace {

void Require(bool condition, const char* message) {
  if (!condition)
    throw std::runtime_error(message);
}

qfn::TensorRef F32Matrix(const std::vector<float>& data, std::uint64_t cols,
                         std::uint64_t rows) {
  qfn::TensorRef t;
  t.data = data.data();
  t.type = gufo::core::GgmlType::kF32;
  t.cols = cols;
  t.rows = rows;
  return t;
}

void Comparison() {
  const std::vector<float> a{1.0F, -2.0F, 3.0F, 0.5F};
  Require(qfn::ComparePositionally(a, a).Ok(), "identical vectors match");
  std::vector<float> negated = a;
  for (auto& v : negated)
    v = -v;
  Require(!qfn::ComparePositionally(a, negated).Ok(), "opposite vectors differ");
  std::vector<float> scaled = a;
  for (auto& v : scaled)
    v *= 1.5F;
  const auto match = qfn::ComparePositionally(scaled, a);
  Require(match.cosine > 0.9999 && std::abs(match.norm_ratio - 1.5) < 1e-6,
          "a rescaled vector has cosine 1 and the ratio");
  Require(!match.Ok(), "a rescaled vector is not a projection of this weight");
  Require(!qfn::ComparePositionally(a, std::vector<float>{1.0F}).Ok(),
          "mismatched sizes never match");
  Require(!qfn::ComparePositionally(std::vector<float>(4, 0.0F), a).Ok(),
          "a zero vector never matches");
}

void RowSum() {
  // W is 3 rows (outputs) x 4 columns (inputs); r weights the rows.
  const std::vector<float> w{1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12};
  const auto tensor = F32Matrix(w, 4, 3);
  std::vector<float> got;
  const std::vector<float> r{0.6F, 0.8F, 0.0F};
  Require(qfn::RowSum(tensor, 0, r, &got), "row sum succeeds");
  Require(got.size() == 4, "one value per input column");
  for (int j = 0; j < 4; ++j)
    Require(std::abs(got[j] - (0.6F * w[j] + 0.8F * w[4 + j])) < 1e-5F,
            "r^T W matches the hand sum");
  Require(!qfn::RowSum(tensor, 1, r, &got), "an expert past the tensor fails");
  Require(!qfn::RowSum(tensor, 0, std::vector<float>{1.0F}, &got),
          "r must have one value per output row");
}

// The claim the engine relies on: with a = -(r^T W) and b = r, the textbook
// update y = W x + b (a . x) equals removing r from y = W x.
void LoraEqualsProjection() {
  std::mt19937 rng(7);
  std::normal_distribution<float> normal(0.0F, 1.0F);
  constexpr std::uint64_t kIn = 37, kOut = 16;
  std::vector<float> w(kIn * kOut), x(kIn), r(kOut);
  for (auto& v : w)
    v = normal(rng);
  for (auto& v : x)
    v = normal(rng);
  double norm = 0.0;
  for (auto& v : r) {
    v = normal(rng);
    norm += static_cast<double>(v) * v;
  }
  for (auto& v : r)
    v = static_cast<float>(v / std::sqrt(norm));
  std::vector<float> a;
  Require(qfn::RowSum(F32Matrix(w, kIn, kOut), 0, r, &a), "row sum");
  for (auto& v : a)
    v = -v;
  std::vector<double> y(kOut, 0.0);
  for (std::uint64_t i = 0; i < kOut; ++i)
    for (std::uint64_t j = 0; j < kIn; ++j)
      y[i] += static_cast<double>(w[i * kIn + j]) * x[j];
  double ax = 0.0, ry = 0.0;
  for (std::uint64_t j = 0; j < kIn; ++j)
    ax += static_cast<double>(a[j]) * x[j];
  for (std::uint64_t i = 0; i < kOut; ++i)
    ry += static_cast<double>(r[i]) * y[i];
  for (std::uint64_t i = 0; i < kOut; ++i) {
    const double lora = y[i] + static_cast<double>(r[i]) * ax;
    const double projected = y[i] - static_cast<double>(r[i]) * ry;
    Require(std::abs(lora - projected) < 1e-4, "LoRA update equals projection");
  }
  // The projected output has no component along r.
  double left = 0.0;
  for (std::uint64_t i = 0; i < kOut; ++i)
    left += static_cast<double>(r[i]) *
            (y[i] - static_cast<double>(r[i]) * ry);
  Require(std::abs(left) < 1e-4, "no component along r remains");
}

void CacheIdentity() {
  const std::string artifact(64, 'a'), draft(64, 'b');
  const auto plain = qfn::Qwen4expCompatibilityIdentity(
      gufo::models::qwen38_flash_next::Traits(), artifact, draft, true, 4096, 4, 1, "absolute-v1");
  const auto with = qfn::Qwen4expCompatibilityIdentity(
      gufo::models::qwen38_flash_next::Traits(), artifact, draft, true, 4096, 4, 1, "absolute-v1",
      gufo::ext::kGgufIdentityScheme, gufo::ext::kGgufIdentityScheme,
      "abliterate-v1:" + std::string(64, 'c') + ":scale=1.000000");
  const auto other = qfn::Qwen4expCompatibilityIdentity(
      gufo::models::qwen38_flash_next::Traits(), artifact, draft, true, 4096, 4, 1, "absolute-v1",
      gufo::ext::kGgufIdentityScheme, gufo::ext::kGgufIdentityScheme,
      "abliterate-v1:" + std::string(64, 'd') + ":scale=1.000000");
  const std::string p(plain.begin(), plain.end()), w(with.begin(), with.end());
  Require(p.find("adapters=none\n") != std::string::npos,
          "no adapter keeps the old identity text");
  Require(w.find("adapters=abliterate-v1:") != std::string::npos,
          "an adapter appears in the identity");
  Require(plain != with && with != other,
          "another adapter, or none, never shares a cache identity");
}

}  // namespace

int main() {
  try {
    Comparison();
    RowSum();
    LoraEqualsProjection();
    CacheIdentity();
  } catch (const std::exception& e) {
    std::cerr << "abliteration_test failed: " << e.what() << '\n';
    return 1;
  }
  std::cout << "abliteration tests passed\n";
  return 0;
}
