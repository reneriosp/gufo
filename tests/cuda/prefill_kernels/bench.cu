// SPDX-License-Identifier: MIT
// Micro-benchmark + correctness harness for the Qwen4-35B-A3B prefill kernels on NVIDIA (sm_120).
// It launches the REAL engine launchers (rocm/kernels.hpp) at prefill shapes with random inputs in
// the engine's formats, times them with cudaEvents, and either dumps the outputs (--dump DIR) or
// compares them with a reference dump (--ref DIR). run.sh builds the engine kernels twice
// (GUFO_CUDA_NATIVE_MMA=0: emulated gfx11 WMMA = oracle; =1: native mma.sync) and compares them.
//   bench [--cases a,b] [--tokens N] [--iters N] [--dump DIR | --ref DIR]
#include "engine_cuda_prelude.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <string>
#include <vector>

#include "src/families/qwen/qwen4exp_engine/rocm/kernels.hpp"

namespace gufo::core {
std::size_t QuantizedRowBytes(GgmlType, std::size_t) noexcept { return 0; }
}  // namespace gufo::core
namespace gufo::models::qwen4exp::rocm {
hipError_t PrepareW8A8GemmWave64() { return hipErrorNotSupported; }
void W8A8GemmWave64(const void*, const void*, float*, std::size_t, std::size_t, std::size_t,
                    hipStream_t) {}
}  // namespace gufo::models::qwen4exp::rocm

using namespace gufo::models::qwen4exp::rocm;

#define CK(x)                                                                          \
  do {                                                                                 \
    cudaError_t e_ = (x);                                                              \
    if (e_ != cudaSuccess) {                                                           \
      std::fprintf(stderr, "CUDA error %s at %s:%d: %s\n", #x, __FILE__, __LINE__,     \
                   cudaGetErrorString(e_));                                            \
      std::exit(2);                                                                    \
    }                                                                                  \
  } while (0)

namespace {

uint64_t g_rng = 0x9E3779B97F4A7C15ull;
uint32_t Rand() {
  g_rng ^= g_rng << 13;
  g_rng ^= g_rng >> 7;
  g_rng ^= g_rng << 17;
  return static_cast<uint32_t>(g_rng >> 16);
}
float Uni() { return (Rand() & 0xFFFFFF) / 8388608.0f - 1.0f; }  // [-1, 1)

uint16_t F2H(float f) { return __half_as_ushort(__float2half(f)); }
float H2F(uint16_t h) { return __half2float(__ushort_as_half(h)); }

bool g_track = true;
std::vector<void*> g_allocs;  // freed after every case (the card is shared; stay small)
void* Dev(size_t bytes) {
  void* p = nullptr;
  CK(cudaMalloc(&p, bytes));
  CK(cudaMemset(p, 0, bytes));
  if (g_track) g_allocs.push_back(p);
  return p;
}
template <typename T>
T* DevCopy(const std::vector<T>& v) {
  T* p = static_cast<T*>(Dev(v.size() * sizeof(T)));
  CK(cudaMemcpy(p, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice));
  return p;
}

// ---- random weights in the engine's formats -------------------------------------------------
std::vector<uint8_t> Q8Weights(size_t rows, size_t k, float scale = 0.004f) {
  const size_t nb = k / 32;
  std::vector<uint8_t> w(rows * nb * 34);
  for (size_t b = 0; b < rows * nb; ++b) {
    uint8_t* p = &w[b * 34];
    const uint16_t d = F2H(scale * (0.5f + 0.5f * (Uni() + 1)));
    std::memcpy(p, &d, 2);
    for (int i = 0; i < 32; ++i) p[2 + i] = static_cast<uint8_t>(static_cast<int8_t>((Rand() % 255) - 127));
  }
  return w;
}
std::vector<uint8_t> F16Weights(size_t rows, size_t k, float scale = 0.05f) {
  std::vector<uint16_t> w(rows * k);
  for (auto& x : w) x = F2H(scale * Uni());
  std::vector<uint8_t> out(w.size() * 2);
  std::memcpy(out.data(), w.data(), out.size());
  return out;
}
// Q4_K (144 B) / Q5_K (176 B) superblocks with plausible headers.
std::vector<uint8_t> KQuantWeights(size_t rows, size_t k, bool q5) {
  const size_t bb = q5 ? 176 : 144, nsb = k / 256;
  std::vector<uint8_t> w(rows * nsb * bb);
  for (size_t b = 0; b < rows * nsb; ++b) {
    uint8_t* p = &w[b * bb];
    for (size_t i = 0; i < bb; ++i) p[i] = static_cast<uint8_t>(Rand());
    const uint16_t d = F2H(0.002f * (0.5f + 0.5f * (Uni() + 1)));
    const uint16_t dm = F2H(0.002f * (0.5f + 0.5f * (Uni() + 1)));
    std::memcpy(p, &d, 2);
    std::memcpy(p + 2, &dm, 2);
  }
  return w;
}
std::vector<uint8_t> Q51Weights(size_t rows, size_t k) {
  const size_t nb = k / 32;
  std::vector<uint8_t> w(rows * nb * 24);
  for (size_t b = 0; b < rows * nb; ++b) {
    uint8_t* p = &w[b * 24];
    for (int i = 0; i < 24; ++i) p[i] = static_cast<uint8_t>(Rand());
    const uint16_t d = F2H(0.004f * (0.5f + 0.5f * (Uni() + 1)));
    const uint16_t m = F2H(-0.03f * (0.5f + 0.5f * (Uni() + 1)));
    std::memcpy(p, &d, 2);
    std::memcpy(p + 2, &m, 2);
  }
  return w;
}
std::vector<uint16_t> F16Rows(size_t rows, size_t k, float scale = 1.0f) {
  std::vector<uint16_t> x(rows * k);
  for (auto& v : x) v = F2H(scale * Uni());
  return x;
}
std::vector<float> F32Rows(size_t n, float scale = 1.0f) {
  std::vector<float> x(n);
  for (auto& v : x) v = scale * Uni();
  return x;
}

struct Result {
  std::string name;
  std::vector<float> out;  // concatenated outputs
  double flops = 0, bytes = 0;
  double ms = 0;
};

struct Case {
  const char* name;
  std::function<void()> setup;
  std::function<bool(hipStream_t)> run;
  std::function<std::vector<float>()> fetch;
  std::function<void()> clear;  // zero the outputs
  double flops, bytes;
};

std::vector<float> FetchF32(const void* d, size_t n) {
  std::vector<float> h(n);
  CK(cudaMemcpy(h.data(), d, n * 4, cudaMemcpyDeviceToHost));
  return h;
}
std::vector<float> FetchF16(const void* d, size_t n) {
  std::vector<uint16_t> h(n);
  CK(cudaMemcpy(h.data(), d, n * 2, cudaMemcpyDeviceToHost));
  std::vector<float> f(n);
  for (size_t i = 0; i < n; ++i) f[i] = H2F(h[i]);
  return f;
}

size_t T = 4096;  // prefill tokens
constexpr size_t kHidden = 2048;

std::vector<Case> g_cases;

// ---------------------------------------------------------------------------------------------
// Dense Q8_0 -> F16 GEMM family
// ---------------------------------------------------------------------------------------------
// Shared device buffers of the dense cases; nulled (and freed) after every case.
void *x2048, *x4096, *w_ssm, *w_att, *w_ssmout, *w_shexp;
float* y;
float *conv_w, *history, *qkvz, *convolved;
float *query, *gate, *qg, *kg;
__half *keys, *values;
uint32_t* pos;
void ResetShared() {
  for (void* p : g_allocs) CK(cudaFree(p));
  g_allocs.clear();
  x2048 = x4096 = w_ssm = w_att = w_ssmout = w_shexp = nullptr;
  y = conv_w = history = qkvz = convolved = query = gate = qg = kg = nullptr;
  keys = values = nullptr;
  pos = nullptr;
}

void AddDense() {  g_cases.push_back(
      {"ssm_in",  // DenseF16SsmGemm 12288 x 2048, conv channels 8192
       [] {
         x2048 = DevCopy(F16Rows(T, 2048));
         w_ssm = DevCopy(Q8Weights(12288, 2048));
         conv_w = DevCopy(F32Rows(8192 * 4, 0.5f));
         history = static_cast<float*>(Dev(8192 * 4 * 4));
         qkvz = static_cast<float*>(Dev(T * 12288 * 4));
         convolved = static_cast<float*>(Dev(T * 8192 * 4));
       },
       [](hipStream_t s) {
         return DenseF16SsmGemm(w_ssm, static_cast<const __half*>(x2048), conv_w, history, qkvz,
                                convolved, T, 12288, 2048, 8192, 4, s);
       },
       [] {
         auto a = FetchF32(qkvz, T * 12288), b = FetchF32(convolved, T * 8192);
         a.insert(a.end(), b.begin(), b.end());
         return a;
       },
       [] {
         CK(cudaMemset(qkvz, 0, T * 12288 * 4));
         CK(cudaMemset(convolved, 0, T * 8192 * 4));
       },
       2.0 * 12288 * 2048 * T, 12288.0 * 2048 * 34 / 32 + T * 2048 * 2.0 + T * 12288 * 4.0});
  g_cases.push_back(
      {"attn_qkv",  // AttentionF16Gemm: (2*16+4)*256 = 9216 rows x 2048
       [] {
         x2048 = x2048 ? x2048 : DevCopy(F16Rows(T, 2048));
         w_att = DevCopy(Q8Weights(9216, 2048));
         qg = DevCopy(F32Rows(256, 0.5f));
         kg = DevCopy(F32Rows(256, 0.5f));
         for (float* p : {qg, kg}) {
           auto v = F32Rows(256, 0.1f);
           for (auto& x : v) x += 1.0f;
           CK(cudaMemcpy(p, v.data(), 1024, cudaMemcpyHostToDevice));
         }
         query = static_cast<float*>(Dev(T * 4096 * 4));
         gate = static_cast<float*>(Dev(T * 4096 * 4));
         keys = static_cast<__half*>(Dev(T * 512 * 2));
         values = static_cast<__half*>(Dev(T * 512 * 2));
         pos = static_cast<uint32_t*>(Dev(4));
       },
       [](hipStream_t s) {
         return AttentionF16Gemm(w_att, static_cast<const __half*>(x2048), qg, kg, query, gate, keys,
                                 values, T, pos, 1.0e6f, 1e-6f, 16, 2048, s);
       },
       [] {
         auto a = FetchF32(query, T * 4096), b = FetchF32(gate, T * 4096);
         auto c = FetchF16(keys, T * 512), d = FetchF16(values, T * 512);
         a.insert(a.end(), b.begin(), b.end());
         a.insert(a.end(), c.begin(), c.end());
         a.insert(a.end(), d.begin(), d.end());
         return a;
       },
       [] {
         CK(cudaMemset(query, 0, T * 4096 * 4));
         CK(cudaMemset(gate, 0, T * 4096 * 4));
         CK(cudaMemset(keys, 0, T * 512 * 2));
         CK(cudaMemset(values, 0, T * 512 * 2));
       },
       2.0 * 9216 * 2048 * T, 9216.0 * 2048 * 34 / 32 + T * 2048 * 2.0 + T * 8192 * 4.0});
  g_cases.push_back(
      {"ssm_out_f16",  // DenseF16Gemm 2048 x 4096 (Q8_0 weights, F16 activations)
       [] {
         x4096 = DevCopy(F16Rows(T, 4096));
         w_ssmout = DevCopy(Q8Weights(2048, 4096));
         y = static_cast<float*>(Dev(T * 2048 * 4));
       },
       [](hipStream_t s) {
         return DenseF16Gemm(w_ssmout, static_cast<const __half*>(x4096), y, T, 2048, 4096, s);
       },
       [] { return FetchF32(y, T * 2048); }, [] { CK(cudaMemset(y, 0, T * 2048 * 4)); },
       2.0 * 2048 * 4096 * T, 2048.0 * 4096 * 34 / 32 + T * 4096 * 2.0 + T * 2048 * 4.0});
  g_cases.push_back(
      {"ssm_out_strided",  // strided F16 input (padded rows), 2048 x 4096
       [] {
         x4096 = x4096 ? x4096 : DevCopy(F16Rows(T, 4096));
         w_ssmout = w_ssmout ? w_ssmout : DevCopy(Q8Weights(2048, 4096));
         y = y ? y : static_cast<float*>(Dev(T * 2048 * 4));
       },
       [](hipStream_t s) {
         // rows are 4096 wide in memory: the strided path with stride = 4096 + 0 is the same
         // layout; use a 4096 + 64 stride buffer to exercise the stride.
         static void* xs = nullptr;
         if (!xs) xs = DevCopy(F16Rows(T, 4096 + 64));
         return DenseF16Gemm(w_ssmout, static_cast<const __half*>(xs), y, T, 2048, 4096, s, 4096 + 64);
       },
       [] { return FetchF32(y, T * 2048); }, [] { CK(cudaMemset(y, 0, T * 2048 * 4)); },
       2.0 * 2048 * 4096 * T, 0});
  g_cases.push_back(
      {"dense_wide",  // a wide dense projection, e.g. shared expert / generic: 4096 x 2048
       [] {
         x2048 = x2048 ? x2048 : DevCopy(F16Rows(T, 2048));
         w_shexp = DevCopy(Q8Weights(4096, 2048));
         y = static_cast<float*>(Dev(T * 4096 * 4));
       },
       [](hipStream_t s) {
         return DenseF16Gemm(w_shexp, static_cast<const __half*>(x2048), y, T, 4096, 2048, s);
       },
       [] { return FetchF32(y, T * 4096); }, [] { CK(cudaMemset(y, 0, T * 4096 * 4)); },
       2.0 * 4096 * 2048 * T, 0});
  g_cases.push_back(
      {"dense_narrow",  // DenseF16Gemm m <= 512 (e.g. 512 x 2048)
       [] {
         x2048 = x2048 ? x2048 : DevCopy(F16Rows(T, 2048));
         w_shexp = DevCopy(Q8Weights(512, 2048));
         y = static_cast<float*>(Dev(T * 512 * 4));
       },
       [](hipStream_t s) {
         return DenseF16Gemm(w_shexp, static_cast<const __half*>(x2048), y, T, 512, 2048, s);
       },
       [] { return FetchF32(y, T * 512); }, [] { CK(cudaMemset(y, 0, T * 512 * 4)); },
       2.0 * 512 * 2048 * T, 0});
  g_cases.push_back(
      {"router_f16",  // UnquantizedF16Gemm (F16 weights, two K16 chains): router 256 x 2048
       [] {
         x2048 = x2048 ? x2048 : DevCopy(F16Rows(T, 2048));
         w_shexp = DevCopy(F16Weights(256, 2048));
         y = static_cast<float*>(Dev(T * 256 * 4));
       },
       [](hipStream_t s) {
         return UnquantizedF16Gemm(w_shexp, static_cast<const __half*>(x2048), y, T, 256, 2048, s);
       },
       [] { return FetchF32(y, T * 256); }, [] { CK(cudaMemset(y, 0, T * 256 * 4)); },
       2.0 * 256 * 2048 * T, 0});
  g_cases.push_back(
      {"f16w_wide",  // UnquantizedF16Gemm with 4096 F16 rows: tile-structure probe (no Q8 decode)
       [] {
         x2048 = x2048 ? x2048 : DevCopy(F16Rows(T, 2048));
         w_shexp = DevCopy(F16Weights(4096, 2048));
         y = static_cast<float*>(Dev(T * 4096 * 4));
       },
       [](hipStream_t s) {
         return UnquantizedF16Gemm(w_shexp, static_cast<const __half*>(x2048), y, T, 4096, 2048, s);
       },
       [] { return FetchF32(y, T * 4096); }, [] { CK(cudaMemset(y, 0, T * 4096 * 4)); },
       2.0 * 4096 * 2048 * T, 0});
  g_cases.push_back(
      {"hc_mix",  // HcMixF16Gemm: up [4*2048 = 8192 rows, rank 256]
       [] {
         static void* low = DevCopy(F16Rows(T, 256));
         static void* xn = DevCopy(F16Rows(T, 8192, 0.5f));
         w_shexp = DevCopy(Q8Weights(8192, 256));
         y = static_cast<float*>(Dev(T * 2048 * 4));
         (void)low;
         (void)xn;
       },
       [](hipStream_t s) {
         static void* low = DevCopy(F16Rows(T, 256));
         static void* xn = DevCopy(F16Rows(T, 8192, 0.5f));
         static void* mh = Dev(T * 2048 * 2);
         return HcMixF16Gemm(w_shexp, static_cast<const __half*>(low), static_cast<const __half*>(xn),
                             nullptr, y, static_cast<__half*>(mh), nullptr, nullptr, T, 2048, 256, s);
       },
       [] { return FetchF32(y, T * 2048); }, [] { CK(cudaMemset(y, 0, T * 2048 * 4)); },
       2.0 * 8192 * 256 * T, 0});
}

// ---------------------------------------------------------------------------------------------
// W8A8 int8
// ---------------------------------------------------------------------------------------------
void AddW8A8() {
  static void *xt2048, *xt4096, *xt8192, *w;
  static __half* yh;
  auto tiled = [](size_t k) {
    auto xf = DevCopy(F32Rows(T * k, 1.0f));
    void* t = Dev(Q8TiledBytes(T, k));
    QuantizeQ8Tiled(xf, t, T, k, nullptr);
    CK(cudaDeviceSynchronize());
    return t;
  };
  g_cases.push_back(
      {"w8a8_ssm_out",  // W8A8Gemm 2048 x 4096
       [=] {
         xt4096 = tiled(4096);
         w = DevCopy(Q8Weights(2048, 4096));
         y = static_cast<float*>(Dev(T * 2048 * 4));
       },
       [](hipStream_t s) { return W8A8Gemm(w, xt4096, y, T, 2048, 4096, s); },
       [] { return FetchF32(y, T * 2048); }, [] { CK(cudaMemset(y, 0, T * 2048 * 4)); },
       2.0 * 2048 * 4096 * T, 0});
  g_cases.push_back(
      {"w8a8_wide",  // W8A8Gemm 4096 x 2048
       [=] {
         xt2048 = tiled(2048);
         w = DevCopy(Q8Weights(4096, 2048));
         y = static_cast<float*>(Dev(T * 4096 * 4));
       },
       [](hipStream_t s) { return W8A8Gemm(w, xt2048, y, T, 4096, 2048, s); },
       [] { return FetchF32(y, T * 4096); }, [] { CK(cudaMemset(y, 0, T * 4096 * 4)); },
       2.0 * 4096 * 2048 * T, 0});
  g_cases.push_back(
      {"w8a8_narrow",  // m <= 512 path: 256 x 8192 (W8A8Gemm, 64-row tiles)
       [=] {
         xt8192 = tiled(8192);
         w = DevCopy(Q8Weights(256, 8192));
         y = static_cast<float*>(Dev(T * 256 * 4));
       },
       [](hipStream_t s) { return W8A8Gemm(w, xt8192, y, T, 256, 8192, s); },
       [] { return FetchF32(y, T * 256); }, [] { CK(cudaMemset(y, 0, T * 256 * 4)); },
       2.0 * 256 * 8192 * T, 0});
  g_cases.push_back(
      {"hc_down",  // HcDownF16Gemm [256, 8192] -> F16
       [=] {
         xt8192 = tiled(8192);
         w = DevCopy(Q8Weights(256, 8192));
         yh = static_cast<__half*>(Dev(T * 256 * 2));
       },
       [](hipStream_t s) { return HcDownF16Gemm(w, xt8192, yh, T, 256, 8192, s); },
       [] { return FetchF16(yh, T * 256); }, [] { CK(cudaMemset(yh, 0, T * 256 * 2)); },
       2.0 * 256 * 8192 * T, 0});
}

// ---------------------------------------------------------------------------------------------
// Routed experts: 256 experts, 8 used, ff 512, hidden 2048
// ---------------------------------------------------------------------------------------------
struct Routing {
  int32_t *ids, *counts_i, *pad_bounds, *cursors, *rows_token, *rows_slot, *tiles;
  uint32_t* counts;
  uint32_t n_tiles = 0;
  size_t rows = 0;
};
Routing g_route;
void BuildRouting() {
  if (g_route.ids) return;
  g_track = false;  // survives across cases
  const uint32_t E = 256, K = 8;
  std::vector<int32_t> ids(T * K);
  for (size_t t = 0; t < T; ++t) {
    int32_t chosen[8];
    for (uint32_t s = 0; s < K; ++s) {
      for (;;) {
        // skewed popularity so tile maps are uneven like real routing
        int32_t e = static_cast<int32_t>((Rand() % E + Rand() % E) / 2);
        bool dup = false;
        for (uint32_t q = 0; q < s; ++q) dup |= chosen[q] == e;
        if (!dup) {
          chosen[s] = e;
          break;
        }
      }
      ids[t * K + s] = chosen[s];
    }
  }
  g_route.ids = DevCopy(ids);
  g_route.counts = static_cast<uint32_t*>(Dev(E * 4));
  g_route.pad_bounds = static_cast<int32_t*>(Dev((E + 1) * 4));
  g_route.cursors = static_cast<int32_t*>(Dev(E * 4));
  const size_t rows = RoutedCompactRows(T * K, E);
  g_route.rows = rows;
  g_route.rows_token = static_cast<int32_t*>(Dev(rows * 4));
  g_route.rows_slot = static_cast<int32_t*>(Dev(rows * 4));
  ExpertCounts(g_route.ids, g_route.counts, T, E, K, nullptr);
  RoutedCompact(g_route.ids, g_route.counts, g_route.pad_bounds, g_route.cursors, g_route.rows_token,
                g_route.rows_slot, T, K, E, nullptr);
  CK(cudaDeviceSynchronize());
  // Within-bucket order comes from atomics: make it deterministic for the A/B comparison by sorting
  // each bucket's rows on the host and writing them back.
  std::vector<int32_t> pb(E + 1), rt(rows), rs(rows);
  CK(cudaMemcpy(pb.data(), g_route.pad_bounds, (E + 1) * 4, cudaMemcpyDeviceToHost));
  CK(cudaMemcpy(rt.data(), g_route.rows_token, rows * 4, cudaMemcpyDeviceToHost));
  CK(cudaMemcpy(rs.data(), g_route.rows_slot, rows * 4, cudaMemcpyDeviceToHost));
  std::vector<int32_t> tiles;
  for (uint32_t e = 0; e < E; ++e) {
    std::vector<std::pair<int32_t, int32_t>> b;
    for (int32_t r = pb[e]; r < pb[e + 1]; ++r) b.push_back({rs[r], rt[r]});
    std::sort(b.begin(), b.end(), [](auto& a, auto& c) {
      // padding (-1) goes last
      const bool ap = a.first < 0, cp = c.first < 0;
      if (ap != cp) return cp;
      return a.first < c.first;
    });
    for (size_t i = 0; i < b.size(); ++i) {
      rs[pb[e] + i] = b[i].first;
      rt[pb[e] + i] = b[i].second;
    }
    const int rows_e = pb[e + 1] - pb[e];
    for (int t0 = 0; t0 * 128 < rows_e; ++t0) tiles.push_back(static_cast<int32_t>(e | (t0 << 16)));
  }
  CK(cudaMemcpy(g_route.rows_token, rt.data(), rows * 4, cudaMemcpyHostToDevice));
  CK(cudaMemcpy(g_route.rows_slot, rs.data(), rows * 4, cudaMemcpyHostToDevice));
  g_route.tiles = DevCopy(tiles);
  g_route.n_tiles = static_cast<uint32_t>(tiles.size());
  g_track = true;
  std::fprintf(stderr, "routing: %zu slots, %u wide tiles, %d padded rows\n", T * K, g_route.n_tiles,
               pb[E]);
}

void AddRouted() {
  static void *w_gate, *w_up, *w_down, *x, *up_half, *down_e;
  static double pair_flops = 0, down_flops = 0;
  for (bool q5 : {false, true}) {
    // gate/up: Q4_K or Q5_K, hidden 2048 -> ff 512
    g_cases.push_back(
        {q5 ? "routed_pair_q5k" : "routed_pair_q4k",
         [q5] {
           BuildRouting();
           x = DevCopy(F16Rows(T, 2048));
           w_gate = DevCopy(KQuantWeights(256ull * 512, 2048, q5));
           w_up = DevCopy(KQuantWeights(256ull * 512, 2048, q5));
           up_half = Dev(g_route.rows * 512 * 2);
           int32_t pb[257];
           CK(cudaMemcpy(pb, g_route.pad_bounds, 257 * 4, cudaMemcpyDeviceToHost));
           pair_flops = 2.0 * 2 * 512 * 2048 * pb[256];  // gate + up over all padded rows
         },
         [q5](hipStream_t s) {
           return RoutedGatedF16Gemm(w_gate, w_up, q5 ? WeightType::kQ5_K : WeightType::kQ4_K,
                                     static_cast<const __half*>(x), g_route.tiles, g_route.n_tiles,
                                     g_route.pad_bounds, g_route.rows_token, g_route.rows_slot,
                                     static_cast<__half*>(up_half), 512, 2048, s);
         },
         [] {
           // compare only the slots rows actually written (rows_slot >= 0 maps to row index slot)
           return FetchF16(up_half, T * 8 * 512);
         },
         [] { CK(cudaMemset(up_half, 0, g_route.rows * 512 * 2)); }, 0, 0});
  }
  // kind 2 (Q5_1 down) is Flash-Next only and its 24-byte blocks need 16-byte loads at 8-byte
  // alignment (misaligned on NVIDIA); Qwen4 never uses it, so it is not benchmarked.
  for (int kind = 0; kind < 3; ++kind) {
    const WeightType wt = kind == 0 ? WeightType::kQ5_K : kind == 1 ? WeightType::kQ8_0 : WeightType::kQ5_1;
    const char* nm = kind == 0 ? "routed_down_q5k" : kind == 1 ? "routed_down_q8" : "routed_down_q51";
    g_cases.push_back(
        {nm,
         [kind] {
           BuildRouting();
           // down: ff 512 -> hidden 2048; activations = the pair kernel's rows [slots][512]
           up_half = DevCopy(F16Rows(T * 8, 512, 0.5f));
           w_down = DevCopy(kind == 0   ? KQuantWeights(256ull * 2048, 512, true)
                            : kind == 1 ? Q8Weights(256ull * 2048, 512)
                                        : Q51Weights(256ull * 2048, 512));
           down_e = Dev(T * 8 * 2048 * 2);
         },
         [wt](hipStream_t s) {
           return RoutedF16Gemm(w_down, wt, static_cast<const __half*>(up_half), g_route.tiles,
                                g_route.n_tiles, 128, g_route.pad_bounds, g_route.rows_slot,
                                g_route.rows_slot, nullptr, nullptr, static_cast<__half*>(down_e),
                                2048, 512, s);
         },
         [] { return FetchF16(down_e, T * 8 * 2048); },
         [] { CK(cudaMemset(down_e, 0, T * 8 * 2048 * 2)); }, 2.0 * 2048 * 512 * T * 8, 0});
  }
  (void)down_flops;
}

// ---------------------------------------------------------------------------------------------
// Causal attention 4096 tokens, 16 q heads x 2 kv heads x 256, ratio 8
// ---------------------------------------------------------------------------------------------
void AddAttention() {
  static float *q, *gate, *out;
  static __half *kc, *vc;
  g_cases.push_back(
      {"causal_attn",
       [] {
         q = DevCopy(F32Rows(T * 4096, 0.5f));
         gate = DevCopy(F32Rows(T * 4096, 2.0f));
         auto k = F16Rows(T, 512, 1.0f), v = F16Rows(T, 512, 1.0f);
         kc = static_cast<__half*>(Dev(T * 512 * 2));
         vc = static_cast<__half*>(Dev(T * 512 * 2));
         CK(cudaMemcpy(kc, k.data(), k.size() * 2, cudaMemcpyHostToDevice));
         CK(cudaMemcpy(vc, v.data(), v.size() * 2, cudaMemcpyHostToDevice));
         out = static_cast<float*>(Dev(T * 4096 * 4));
       },
       [](hipStream_t s) {
         return WmmaCausalAttention(q, gate, kc, vc, nullptr, 0, out, T, 0, 16, 2, 256, 4, s);
       },
       [] { return FetchF32(out, T * 4096); }, [] { CK(cudaMemset(out, 0, T * 4096 * 4)); },
       // QK^T + PV, causal half: 2 * 2 * heads * d * T*T/2
       2.0 * 2 * 16 * 256 * double(T) * T / 2, 0});
}


// ---------------------------------------------------------------------------------------------
// GDN prefill recurrence (no tensor cores): 16 k heads, 32 v heads, d = 128, 4096 tokens
// ---------------------------------------------------------------------------------------------
void AddGdn() {
  static float *conv, *cstate, *ab, *av, *dtv, *z, *normw, *state, *gout;
  g_cases.push_back(
      {"gdn_prefill",
       [] {
         conv = DevCopy(F32Rows((T + 4) * 8192, 0.5f));
         cstate = static_cast<float*>(Dev(4 * 8192 * 4));
         ab = DevCopy(F32Rows(T * 64, 0.5f));
         { auto v = F32Rows(32, 0.5f); for (auto& x : v) x = -0.6f - std::fabs(x); av = DevCopy(v); }
         dtv = DevCopy(F32Rows(32, 0.5f));
         z = DevCopy(F32Rows(T * 12288, 1.0f));  // stride 12288: z starts at the qkv width
         normw = DevCopy(F32Rows(128, 0.5f));
         state = static_cast<float*>(Dev(32 * 128 * 128 * 4));
         gout = static_cast<float*>(Dev(T * 4096 * 4));
       },
       [](hipStream_t s) {
         CK(cudaMemsetAsync(state, 0, 32 * 128 * 128 * 4, s));
         return GatedDeltaNet(conv, 8192, z, 12288, ab, nullptr, av, dtv, normw, cstate, conv, nullptr,
                              nullptr, nullptr, state, gout, nullptr, RollbackRows{}, RollbackRows{}, T,
                              16, 32, 128, 4, true, true, 1e-6f, s, nullptr, GdnCheckpoint{}, 0, nullptr,
                              nullptr, nullptr, GdnAlphaBeta{}, GdnPending{});
       },
       [] { return FetchF32(gout, T * 4096); }, [] { CK(cudaMemset(gout, 0, T * 4096 * 4)); }, 0, 0});
}


// Small helper kernels of the prefill path (no tensor cores): their share of the stage time.
void AddHelpers() {
  static float *xf, *yf;
  static void *tiled, *half_out;
  g_cases.push_back(
      {"quantize_q8t_2048",
       [] {
         xf = DevCopy(F32Rows(T * 2048, 1.0f));
         tiled = Dev(Q8TiledBytes(T, 2048));
       },
       [](hipStream_t s) {
         QuantizeQ8Tiled(xf, tiled, T, 2048, s);
         return true;
       },
       [] { return std::vector<float>(1, 0.0f); }, [] {}, 0, double(T) * 2048 * 5});
  g_cases.push_back(
      {"narrow_acts_2048",
       [] {
         xf = DevCopy(F32Rows(T * 2048, 1.0f));
         half_out = Dev(T * 2048 * 2);
       },
       [](hipStream_t s) {
         NarrowActivations(xf, half_out, false, T * 2048, s);
         return true;
       },
       [] { return FetchF16(half_out, T * 2048); }, [] { CK(cudaMemset(half_out, 0, T * 2048 * 2)); }, 0,
       double(T) * 2048 * 6});
  g_cases.push_back(
      {"routed_compact",
       [] { BuildRouting(); },
       [](hipStream_t s) {
         ExpertCounts(g_route.ids, g_route.counts, T, 256, 8, s);
         RoutedCompact(g_route.ids, g_route.counts, g_route.pad_bounds, g_route.cursors,
                       g_route.rows_token, g_route.rows_slot, T, 8, 256, s);
         return true;
       },
       [] { return std::vector<float>(1, 0.0f); }, [] {}, 0, 0});
  (void)yf;
}

// Sparse window: the second half of a 4096-token prefill (queries 2048..4095, 4-token selection
// blocks, ~512 selected blocks per query plus the causal tail), union masks of four queries per tile.
void AddAttentionSparse() {
  static float *q, *gate, *out;
  static __half *kc, *vc;
  static uint32_t* mask;
  g_cases.push_back(
      {"causal_attn_sparse",
       [] {
         q = DevCopy(F32Rows(T * 4096, 0.5f));
         gate = DevCopy(F32Rows(T * 4096, 2.0f));
         auto k = F16Rows(T, 512, 1.0f), v = F16Rows(T, 512, 1.0f);
         kc = static_cast<__half*>(Dev(T * 512 * 2));
         vc = static_cast<__half*>(Dev(T * 512 * 2));
         CK(cudaMemcpy(kc, k.data(), k.size() * 2, cudaMemcpyHostToDevice));
         CK(cudaMemcpy(vc, v.data(), v.size() * 2, cudaMemcpyHostToDevice));
         out = static_cast<float*>(Dev(T * 4096 * 4));
         const size_t n = T / 2, words = (T / 4 + 31) / 32;
         std::vector<uint32_t> m(n * words, 0);
         for (size_t r = 0; r < n; ++r) {
           const size_t blocks_before = (T / 2 + r) / 4;  // blocks fully before the query's own
           for (size_t b = 0; b < blocks_before; ++b)
             if (Rand() % blocks_before < 512) m[r * words + b / 32] |= 1u << (b % 32);
         }
         mask = DevCopy(m);
       },
       [](hipStream_t s) {
         const size_t half = T / 2;
         return WmmaCausalAttention(q + half * 4096, gate + half * 4096, kc, vc, mask, (T / 4 + 31) / 32,
                                    out + half * 4096, half, half, 16, 2, 256, 4, s);
       },
       [] { return FetchF32(out + (T / 2) * 4096, (T / 2) * 4096); },
       [] { CK(cudaMemset(out, 0, T * 4096 * 4)); },
       // ~ (512 selected + tail) blocks * 4 keys per query
       4.0 * 16 * 256 * double(T / 2) * 2200.0, 0});
}

}  // namespace

int main(int argc, char** argv) {
  std::string only, dump, ref;
  int iters = 10;
  for (int i = 1; i < argc; ++i) {
    std::string a = argv[i];
    if (a == "--cases" && i + 1 < argc) only = argv[++i];
    else if (a == "--tokens" && i + 1 < argc) T = std::strtoul(argv[++i], nullptr, 10);
    else if (a == "--iters" && i + 1 < argc) iters = std::atoi(argv[++i]);
    else if (a == "--dump" && i + 1 < argc) dump = argv[++i];
    else if (a == "--ref" && i + 1 < argc) ref = argv[++i];
  }
  size_t free_b = 0, total_b = 0;
  CK(cudaMemGetInfo(&free_b, &total_b));
  std::printf("GPU free %.2f GiB of %.2f GiB; native mma %s; tokens %zu\n", free_b / 1073741824.0,
              total_b / 1073741824.0,
#if GUFO_CUDA_NATIVE_MMA
              "ON",
#else
              "OFF (emulated oracle)",
#endif
              T);
  AddDense();
  AddW8A8();
  AddRouted();
  AddAttention();
  AddAttentionSparse();
  AddHelpers();
  AddGdn();
  cudaStream_t stream;
  CK(cudaStreamCreate(&stream));
  cudaEvent_t e0, e1;
  CK(cudaEventCreate(&e0));
  CK(cudaEventCreate(&e1));
  int bad = 0;
  std::printf("%-18s %9s %9s %10s   %s\n", "case", "ms(min)", "TFLOPs", "GB/s", "check");
  for (auto& c : g_cases) {
    if (!only.empty() && ("," + only + ",").find("," + std::string(c.name) + ",") == std::string::npos)
      continue;
    // Each case sets up and releases its own memory by leaking (cards have room); reseed per case so
    // inputs are identical in both builds regardless of which cases ran.
    g_rng = 0x9E3779B97F4A7C15ull ^ (std::hash<std::string>{}(c.name));
    c.setup();
    CK(cudaDeviceSynchronize());
    c.clear();
    if (!c.run(stream)) {
      std::printf("%-18s launcher refused\n", c.name);
      ++bad;
      continue;
    }
    CK(cudaStreamSynchronize(stream));
    CK(cudaGetLastError());
    std::vector<float> out = c.fetch();
    for (int i = 0; i < 2; ++i) c.run(stream);
    // Per-iteration events: the card is shared with other jobs, so report the minimum.
    float ms = 1e30f;
    for (int i = 0; i < iters; ++i) {
      CK(cudaEventRecord(e0, stream));
      c.run(stream);
      CK(cudaEventRecord(e1, stream));
      CK(cudaEventSynchronize(e1));
      float one = 0;
      CK(cudaEventElapsedTime(&one, e0, e1));
      ms = std::min(ms, one);
    }
    double flops = c.flops;
    if (flops == 0 && std::string(c.name).rfind("routed_pair", 0) == 0) {
      int32_t pb[257];
      CK(cudaMemcpy(pb, g_route.pad_bounds, 257 * 4, cudaMemcpyDeviceToHost));
      flops = 2.0 * 2 * 512 * 2048 * pb[256];
    }
    char check[256] = "";
    const std::string path_tail = std::string("/") + c.name + ".bin";
    if (!dump.empty()) {
      FILE* f = std::fopen((dump + path_tail).c_str(), "wb");
      std::fwrite(out.data(), 4, out.size(), f);
      std::fclose(f);
      std::snprintf(check, sizeof check, "dumped %zu values", out.size());
    } else if (!ref.empty()) {
      FILE* f = std::fopen((ref + path_tail).c_str(), "rb");
      if (!f) {
        std::snprintf(check, sizeof check, "no reference");
      } else {
        std::vector<float> r(out.size());
        const size_t n = std::fread(r.data(), 4, r.size(), f);
        std::fclose(f);
        double se = 0, sr = 0, maxabs = 0, maxref = 0;
        size_t diff = 0, nan = 0;
        for (size_t i = 0; i < n; ++i) {
          if (std::isnan(out[i])) ++nan;
          const double d = double(out[i]) - r[i];
          se += d * d;
          sr += double(r[i]) * r[i];
          maxabs = std::max(maxabs, std::fabs(d));
          maxref = std::max(maxref, double(std::fabs(r[i])));
          diff += out[i] != r[i];
        }
        const double rms = std::sqrt(se / std::max(sr, 1e-30));
        if (n != out.size()) std::snprintf(check, sizeof check, "SIZE MISMATCH");
        else if (diff == 0) std::snprintf(check, sizeof check, "BIT-EXACT (%zu values)", n);
        else std::snprintf(check, sizeof check, "rel rms %.2e  max|d| %.2e (max|ref| %.2e) %zu differ %zu nan", rms,
                           maxabs, maxref, diff, nan);
      }
    }
    std::printf("%-18s %9.3f %9.1f %10.1f   %s\n", c.name, ms, flops / (ms * 1e-3) / 1e12,
                c.bytes / (ms * 1e-3) / 1e9, check);
    std::fflush(stdout);
    ResetShared();
  }
  return bad ? 1 : 0;
}
