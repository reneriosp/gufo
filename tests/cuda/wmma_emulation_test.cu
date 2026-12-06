// Self-checking test of the CUDA backend of include/gufo/ext/hip_wmma.hpp against a CPU model of
// the gfx11 WMMA lane rules. Exit code 0 = all variants match.
#include <hip/hip_runtime.h>
#include "gufo/ext/hip_wmma.hpp"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <vector>
#include <random>

namespace w = gufo::ext::wmma;

typedef _Float16 v16h __attribute__((ext_vector_type(16)));
typedef short v16s __attribute__((ext_vector_type(16)));
typedef int v4i __attribute__((ext_vector_type(4)));
typedef float v8f __attribute__((ext_vector_type(8)));
typedef int v8i __attribute__((ext_vector_type(8)));

enum Variant { kF16, kBf16, kF16Dup, kBf16Dup, kIu8, kIu8Clamp, kIu8Dup, kIu8DupClamp };

#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { \
  std::printf("CUDA error %s at %s:%d\n", cudaGetErrorString(e_), __FILE__, __LINE__); std::exit(2);} } while (0)

// One 32-thread block per trial. a, b: 32 lanes x 32 bytes; c, d: 32 lanes x 8 words.
template <int V>
__global__ void Tile(const unsigned* a, const unsigned* b, const unsigned* c, unsigned* d) {
  const int l = threadIdx.x;
  if constexpr (V <= kBf16Dup) {
    v16h af, bf;
    v16s as, bs;
    unsigned wa[8], wb[8];
    for (int i = 0; i < 8; ++i) { wa[i] = a[blockIdx.x * 256 + l * 8 + i]; wb[i] = b[blockIdx.x * 256 + l * 8 + i]; }
    af = __builtin_bit_cast(v16h, wa); bf = __builtin_bit_cast(v16h, wb);
    as = __builtin_bit_cast(v16s, wa); bs = __builtin_bit_cast(v16s, wb);
    v8f acc;
    for (int i = 0; i < 8; ++i) acc[i] = __uint_as_float(c[blockIdx.x * 256 + l * 8 + i]);
    v8f r;
    if constexpr (V == kF16) r = w::F16(af, bf, acc);
    else if constexpr (V == kBf16) r = w::Bf16(as, bs, acc);
    else if constexpr (V == kF16Dup) r = w::F16Dup(af, bf, acc);
    else r = w::Bf16Dup(as, bs, acc);
    for (int i = 0; i < 8; ++i) d[blockIdx.x * 256 + l * 8 + i] = __float_as_uint(r[i]);
  } else {
    v4i ai, bi;
    for (int i = 0; i < 4; ++i) { ai[i] = a[blockIdx.x * 256 + l * 8 + i]; bi[i] = b[blockIdx.x * 256 + l * 8 + i]; }
    v8i acc;
    for (int i = 0; i < 8; ++i) acc[i] = c[blockIdx.x * 256 + l * 8 + i];
    v8i r;
    if constexpr (V == kIu8) r = w::Iu8<false>(ai, bi, acc);
    else if constexpr (V == kIu8Clamp) r = w::Iu8<true>(ai, bi, acc);
    else if constexpr (V == kIu8Dup) r = w::Iu8Dup<false>(ai, bi, acc);
    else r = w::Iu8Dup<true>(ai, bi, acc);
    for (int i = 0; i < 8; ++i) d[blockIdx.x * 256 + l * 8 + i] = static_cast<unsigned>(r[i]);
  }
}

static unsigned short F2H(float f) {  // exact for multiples of 1/16 in range
  _Float16 h = static_cast<_Float16>(f);
  unsigned short u; std::memcpy(&u, &h, 2); return u;
}
static float H2F(unsigned short u) { _Float16 h; std::memcpy(&h, &u, 2); return static_cast<float>(h); }
static unsigned short F2B(float f) {  // truncation, inputs are exactly representable
  unsigned u; std::memcpy(&u, &f, 4); return static_cast<unsigned short>(u >> 16);
}
static float B2F(unsigned short u) { unsigned x = static_cast<unsigned>(u) << 16; float f; std::memcpy(&f, &x, 4); return f; }

struct Result { long bad = 0, total = 0; double max_err = 0; };

template <int V>
static Result Run(int trials, bool exact_inputs, std::mt19937& rng, bool extreme) {
  constexpr bool kInt = V >= kIu8;
  constexpr bool kDup = V == kF16Dup || V == kBf16Dup || V == kIu8Dup || V == kIu8DupClamp;
  constexpr bool kBf = V == kBf16 || V == kBf16Dup;
  constexpr bool kClamp = V == kIu8Clamp || V == kIu8DupClamp;
  const size_t words = static_cast<size_t>(trials) * 256;
  std::vector<unsigned> a(words), b(words), c(words), d(words);
  std::uniform_int_distribution<int> q(-64, 64), s8(-128, 127), pick(0, 3);
  std::uniform_real_distribution<float> uf(-2.f, 2.f);
  auto rnd16 = [&]() -> unsigned short {
    float f = exact_inputs ? q(rng) / 16.f : uf(rng);
    if (kBf) { return F2B(exact_inputs ? f : B2F(F2B(f))); }
    return F2H(f);
  };
  auto rnd8 = [&]() -> int {
    if (extreme) { int e[4] = {-128, 127, -128, 127}; int v = pick(rng); return v < 3 ? e[v] : s8(rng); }
    return s8(rng);
  };
  for (int t = 0; t < trials; ++t) {
    for (int l = 0; l < 32; ++l) {
      for (int k = 0; k < 16; ++k) {
        size_t base = static_cast<size_t>(t) * 256 + l * 8;
        if (!kInt) {
          unsigned short ha = rnd16(), hb = rnd16();
          unsigned short* pa = reinterpret_cast<unsigned short*>(&a[base]);
          unsigned short* pb = reinterpret_cast<unsigned short*>(&b[base]);
          pa[k] = ha; pb[k] = hb;
        } else if (k < 16) {
          signed char* pa = reinterpret_cast<signed char*>(&a[base]);
          signed char* pb = reinterpret_cast<signed char*>(&b[base]);
          pa[k] = static_cast<signed char>(rnd8()); pb[k] = static_cast<signed char>(rnd8());
        }
      }
      for (int i = 0; i < 8; ++i) {
        size_t idx = static_cast<size_t>(t) * 256 + l * 8 + i;
        if (!kInt) {
          float f = exact_inputs ? q(rng) / 16.f : uf(rng);
          std::memcpy(&c[idx], &f, 4);
        } else if (kClamp || extreme) {
          int e[5] = {2147483647 - 5, -2147483647 - 1 + 5, 2147483647, 0, 100000};
          c[idx] = static_cast<unsigned>(e[pick(rng) + (rng() & 1)]);
        } else {
          c[idx] = static_cast<unsigned>(static_cast<int>(rng()));
        }
      }
    }
    if (kDup)  // identical data in both half-waves
      for (int l = 16; l < 32; ++l)
        for (int i = 0; i < 8; ++i) {
          a[static_cast<size_t>(t) * 256 + l * 8 + i] = a[static_cast<size_t>(t) * 256 + (l - 16) * 8 + i];
          b[static_cast<size_t>(t) * 256 + l * 8 + i] = b[static_cast<size_t>(t) * 256 + (l - 16) * 8 + i];
        }
  }
  unsigned *da, *db, *dc, *dd;
  CK(cudaMalloc(&da, words * 4)); CK(cudaMalloc(&db, words * 4)); CK(cudaMalloc(&dc, words * 4)); CK(cudaMalloc(&dd, words * 4));
  CK(cudaMemcpy(da, a.data(), words * 4, cudaMemcpyHostToDevice));
  CK(cudaMemcpy(db, b.data(), words * 4, cudaMemcpyHostToDevice));
  CK(cudaMemcpy(dc, c.data(), words * 4, cudaMemcpyHostToDevice));
  Tile<V><<<trials, 32>>>(da, db, dc, dd);
  CK(cudaGetLastError());
  CK(cudaMemcpy(d.data(), dd, words * 4, cudaMemcpyDeviceToHost));
  cudaFree(da); cudaFree(db); cudaFree(dc); cudaFree(dd);

  Result res;
  for (int t = 0; t < trials; ++t) {
    const size_t T = static_cast<size_t>(t) * 256;
    for (int m = 0; m < 16; ++m)
      for (int n = 0; n < 16; ++n) {
        const int a_lane = kDup ? m : ((m & 1) ? m + 16 : m);  // gfx11: row m read from this lane
        const int b_lane = n;                                   // column n from lane n
        const int out_lane = (m & 1) * 16 + n, out_i = m / 2;  // D[m][n] at lane, element
        const unsigned got = d[T + out_lane * 8 + out_i];
        const unsigned cin = c[T + out_lane * 8 + out_i];
        ++res.total;
        if (!kInt) {
          double sum = 0;
          for (int k = 0; k < 16; ++k) {
            const unsigned short* pa = reinterpret_cast<const unsigned short*>(&a[T + a_lane * 8]);
            const unsigned short* pb = reinterpret_cast<const unsigned short*>(&b[T + b_lane * 8]);
            sum += static_cast<double>(kBf ? B2F(pa[k]) : H2F(pa[k])) * (kBf ? B2F(pb[k]) : H2F(pb[k]));
          }
          float cf; std::memcpy(&cf, &cin, 4);
          sum += cf;
          float gf; std::memcpy(&gf, &got, 4);
          const double err = std::fabs(static_cast<double>(gf) - sum);
          const double tol = exact_inputs ? 0.0 : 1e-5 * (1.0 + std::fabs(sum)) + 1e-5;
          if (std::isnan(gf) || err > tol) { if (++res.bad <= 3) std::printf("  mismatch t=%d m=%d n=%d got %.9g want %.9g\n", t, m, n, gf, sum); }
          if (err > res.max_err) res.max_err = err;
        } else {
          long long sum = 0;
          for (int k = 0; k < 16; ++k) {
            const signed char* pa = reinterpret_cast<const signed char*>(&a[T + a_lane * 8]);
            const signed char* pb = reinterpret_cast<const signed char*>(&b[T + b_lane * 8]);
            sum += static_cast<long long>(pa[k]) * pb[k];
          }
          const long long total = sum + static_cast<int>(cin);
          int want;
          if (kClamp) want = static_cast<int>(total > 2147483647LL ? 2147483647LL : total < -2147483648LL ? -2147483648LL : total);
          else want = static_cast<int>(static_cast<unsigned>(total));
          if (static_cast<int>(got) != want) { if (++res.bad <= 3) std::printf("  mismatch t=%d m=%d n=%d got %d want %d\n", t, m, n, static_cast<int>(got), want); }
        }
      }
  }
  return res;
}

int main() {
  int devices = 0;
  CK(cudaGetDeviceCount(&devices));
  if (devices == 0) { std::printf("no CUDA device\n"); return 2; }
  std::mt19937 rng(12345);
  const char* names[] = {"F16", "Bf16", "F16Dup", "Bf16Dup", "Iu8<false>", "Iu8<true>", "Iu8Dup<false>", "Iu8Dup<true>"};
  long failures = 0;
  auto report = [&](int v, const char* mode, const Result& r) {
    std::printf("%-14s %-22s %7ld values  %s (bad %ld, max abs err %.3g)\n", names[v], mode, r.total,
                r.bad == 0 ? "PASS" : "FAIL", r.bad, r.max_err);
    failures += r.bad;
  };
  constexpr int N = 256;
  report(kF16, "exact", Run<kF16>(N, true, rng, false));
  report(kF16, "random floats", Run<kF16>(N, false, rng, false));
  report(kBf16, "exact", Run<kBf16>(N, true, rng, false));
  report(kBf16, "random floats", Run<kBf16>(N, false, rng, false));
  report(kF16Dup, "exact", Run<kF16Dup>(N, true, rng, false));
  report(kBf16Dup, "exact", Run<kBf16Dup>(N, true, rng, false));
  report(kIu8, "random", Run<kIu8>(N, true, rng, false));
  report(kIu8, "extreme", Run<kIu8>(N, true, rng, true));
  report(kIu8Clamp, "extreme+near-limit C", Run<kIu8Clamp>(N, true, rng, true));
  report(kIu8Dup, "random", Run<kIu8Dup>(N, true, rng, false));
  report(kIu8Dup, "extreme", Run<kIu8Dup>(N, true, rng, true));
  report(kIu8DupClamp, "extreme+near-limit C", Run<kIu8DupClamp>(N, true, rng, true));
  std::printf(failures == 0 ? "ALL PASS\n" : "FAILED (%ld bad values)\n", failures);
  return failures == 0 ? 0 : 1;
}
