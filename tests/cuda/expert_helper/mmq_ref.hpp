// SPDX-License-Identifier: MIT
// Host-only reference for the Q8_1 decode GEMVs, copied from tests/cuda/mmq/mmq_decode_test.cu (same arithmetic: activations
// quantized to Q8_1 exactly as quantize_q8_1 does, integer dot per block, double accumulation). No CUDA needed.
#pragma once
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>

namespace ref {

constexpr int kQ4K = 12, kQ5K = 13, kQ6K = 14, kQ8_0 = 8, kQ5_1 = 7;

inline uint32_t& RngState() { static uint32_t s = 0x9E3779B9u; return s; }
inline uint32_t Rnd() { uint32_t& g = RngState(); g ^= g << 13; g ^= g >> 17; g ^= g << 5; return g; }
inline float Uni(float lo, float hi) { return lo + (hi - lo) * (Rnd() & 0xFFFFFF) / 16777216.0f; }

inline uint16_t H(float f) { const _Float16 h = static_cast<_Float16>(f); uint16_t u; std::memcpy(&u, &h, 2); return u; }
inline float F(uint16_t u) { _Float16 h; std::memcpy(&h, &u, 2); return static_cast<float>(h); }

struct Fmt {
  int type;
  int qk;     // elements per block
  int bytes;  // bytes per block
};
Fmt FmtOf(int type) {
  switch (type) {
    case kQ4K: return {kQ4K, 256, 144};
    case kQ5K: return {kQ5K, 256, 176};
    case kQ6K: return {kQ6K, 256, 210};
    case kQ8_0: return {kQ8_0, 32, 34};
    default: return {kQ5_1, 32, 24};
  }
}

// Random blocks in the GGUF layout with finite, small scales.
inline float g_wscale = 1.0f;  // scales the block scales (keeps the synthetic activations in fp16 range)
std::vector<uint8_t> RandomWeights(int type, size_t blocks) {
  const Fmt f = FmtOf(type);
  std::vector<uint8_t> w(blocks * f.bytes);
  for (auto& b : w) b = static_cast<uint8_t>(Rnd() >> 7);
  for (size_t i = 0; i < blocks; ++i) {
    uint8_t* b = w.data() + i * f.bytes;
    auto put = [&](int off, float v) {
      const uint16_t h = H(v * g_wscale);
      std::memcpy(b + off, &h, 2);
    };
    if (type == kQ8_0) {
      put(0, Uni(0.002f, 0.02f));
      for (int j = 0; j < 32; ++j)
        if (static_cast<int8_t>(b[2 + j]) == -128) b[2 + j] = 0x81;
    } else if (type == kQ5_1) {
      put(0, Uni(0.002f, 0.02f));
      put(2, Uni(-0.1f, 0.1f));
    } else if (type == kQ6K) {
      put(208, Uni(0.001f, 0.01f));
    } else {
      put(0, Uni(0.0005f, 0.005f));
      put(2, Uni(0.0005f, 0.005f));
    }
  }
  return w;
}

struct Q81 {
  uint16_t d, s;
  int8_t q[32];
};

// quantize_q8_1 on the host (same float operations as the kernel).
void QuantizeRow(const float* x, int K, int padded, std::vector<Q81>* out) {
  out->assign(padded / 32, Q81{});
  for (int b = 0; b < padded / 32; ++b) {
    float amax = 0;
    float v[32];
    for (int j = 0; j < 32; ++j) {
      v[j] = b * 32 + j < K ? x[b * 32 + j] : 0.0f;
      amax = std::max(amax, std::fabs(v[j]));
    }
    const float d = amax / 127.0f;
    int sum = 0;
    Q81& o = (*out)[b];
    for (int j = 0; j < 32; ++j) {
      const int8_t q = amax == 0.0f ? 0 : static_cast<int8_t>(std::roundf(v[j] / d));
      o.q[j] = q;
      sum += q;
    }
    o.d = H(d);
    o.s = H(d * sum);
  }
}

void GetScaleMin(int j, const uint8_t* q, int* d, int* m) {
  if (j < 4) {
    *d = q[j] & 63;
    *m = q[j + 4] & 63;
  } else {
    *d = (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4);
    *m = (q[j + 4] >> 4) | ((q[j] >> 6) << 4);
  }
}

// Contribution of one weight block against the matching Q8_1 block(s).
double BlockDot(int type, const uint8_t* b, const Q81* y, double* abs_sum) {
  double r = 0;
  *abs_sum = 0;
  if (type == kQ8_0) {
    int isum = 0;
    for (int j = 0; j < 32; ++j) isum += static_cast<int8_t>(b[2 + j]) * y[0].q[j];
    uint16_t dh;
    std::memcpy(&dh, b, 2);
    r = static_cast<double>(F(dh)) * F(y[0].d) * isum;
    for (int j = 0; j < 32; ++j)
      *abs_sum += std::fabs(static_cast<double>(F(dh)) * static_cast<int8_t>(b[2 + j]) * F(y[0].d) * y[0].q[j]);
  } else if (type == kQ5_1) {
    uint16_t dh, mh;
    std::memcpy(&dh, b, 2);
    std::memcpy(&mh, b + 2, 2);
    uint32_t qh;
    std::memcpy(&qh, b + 4, 4);
    int isum = 0;
    for (int j = 0; j < 16; ++j) {
      const int x0 = (b[8 + j] & 0xF) | (((qh >> j) << 4) & 0x10);
      const int x1 = (b[8 + j] >> 4) | ((qh >> (j + 12)) & 0x10);
      isum += x0 * y[0].q[j] + x1 * y[0].q[j + 16];
    }
    r = static_cast<double>(F(dh)) * F(y[0].d) * isum + static_cast<double>(F(mh)) * F(y[0].s);
    double a = 0;
    for (int j = 0; j < 32; ++j) a += std::fabs(static_cast<double>(y[0].q[j]));
    *abs_sum = (std::fabs(static_cast<double>(F(dh)) * F(y[0].d)) * 31.0 * a) +
               std::fabs(static_cast<double>(F(mh)) * F(y[0].d)) * a;
  } else if (type == kQ4K || type == kQ5K) {
    uint16_t dh, mh;
    std::memcpy(&dh, b, 2);
    std::memcpy(&mh, b + 2, 2);
    const uint8_t* sc = b + 4;
    const uint8_t* qh = type == kQ5K ? b + 16 : nullptr;
    const uint8_t* qs = type == kQ5K ? b + 48 : b + 16;
    double sd = 0, sm = 0, sa = 0;
    for (int s = 0; s < 8; ++s) {
      int dsc, msc;
      GetScaleMin(s, sc, &dsc, &msc);
      int isum = 0;
      double a = 0;
      for (int l = 0; l < 32; ++l) {
        int q = (s & 1) ? (qs[32 * (s / 2) + l] >> 4) : (qs[32 * (s / 2) + l] & 0xF);
        if (qh) q += ((qh[l] >> s) & 1) << 4;
        isum += q * y[s].q[l];
        a += std::fabs(static_cast<double>(y[s].q[l]));
      }
      sd += static_cast<double>(F(y[s].d)) * dsc * isum;
      sm += static_cast<double>(msc) * F(y[s].s);
      sa += (std::fabs(static_cast<double>(F(y[s].d))) * (type == kQ5K ? 31 : 15) * dsc +
             std::fabs(static_cast<double>(F(y[s].d))) * msc) * a;
    }
    r = F(dh) * sd - F(mh) * sm;
    *abs_sum = std::fabs(static_cast<double>(F(dh))) * sa + std::fabs(static_cast<double>(F(mh))) * sa;
  } else {  // Q6_K
    const uint8_t* ql = b;
    const uint8_t* qh = b + 128;
    const int8_t* sc = reinterpret_cast<const int8_t*>(b + 192);
    uint16_t dh;
    std::memcpy(&dh, b + 208, 2);
    double acc = 0, aa = 0;
    for (int n = 0; n < 2; ++n) {
      for (int l = 0; l < 32; ++l) {
        const int is = l / 16;
        const int qv[4] = {
            ((ql[64 * n + l] & 0xF) | (((qh[32 * n + l] >> 0) & 3) << 4)) - 32,
            ((ql[64 * n + l + 32] & 0xF) | (((qh[32 * n + l] >> 2) & 3) << 4)) - 32,
            ((ql[64 * n + l] >> 4) | (((qh[32 * n + l] >> 4) & 3) << 4)) - 32,
            ((ql[64 * n + l + 32] >> 4) | (((qh[32 * n + l] >> 6) & 3) << 4)) - 32};
        for (int w = 0; w < 4; ++w) {
          const int e = 128 * n + 32 * w + l;
          const double t = static_cast<double>(sc[8 * n + is + 2 * w]) * qv[w] * F(y[e / 32].d) * y[e / 32].q[e % 32];
          acc += t;
          aa += std::fabs(t);
        }
      }
    }
    r = F(dh) * acc;
    *abs_sum = std::fabs(static_cast<double>(F(dh))) * aa;
  }
  return r;
}

// One output: sum over K of weight row (blocks at w) against the quantized input row.
double RowDot(int type, const uint8_t* w, int K, const std::vector<Q81>& y, double* abs_sum) {
  const Fmt f = FmtOf(type);
  double acc = 0, aa = 0;
  for (int b = 0; b < K / f.qk; ++b) {
    double a;
    acc += BlockDot(type, w + static_cast<size_t>(b) * f.bytes, y.data() + b * (f.qk / 32), &a);
    aa += a;
  }
  *abs_sum = aa;
  return acc;
}


inline int Padded(int K) { return (K + 511) / 512 * 512; }

}  // namespace ref
