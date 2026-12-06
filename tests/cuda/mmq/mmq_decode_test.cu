// SPDX-License-Identifier: MIT
// Self-checking GPU test of the CUDA build of the qwen4exp quantized tier (decode paths).
// Random GGUF-layout weights, random activations; the CPU reference quantizes activations to Q8_1
// exactly as quantize_q8_1 does (bit-exact check), takes the integer dot per block, and accumulates in
// double. Build/run: tests/cuda/mmq/run.sh (needs the RTX GPU, podman, the build image).
#include <hip/hip_runtime.h>  // CUDA shim

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include "qwen4exp_mmq_cuda.h"

namespace {

constexpr int kQ4K = 12, kQ5K = 13, kQ6K = 14, kQ8_0 = 8, kQ5_1 = 7;

#define CK(x)                                                                         \
  do {                                                                                \
    hipError_t e_ = (x);                                                              \
    if (e_ != hipSuccess) {                                                           \
      std::fprintf(stderr, "CUDA error %s at %s:%d: %s\n", #x, __FILE__, __LINE__,   \
                   hipGetErrorString(e_));                                            \
      std::exit(2);                                                                   \
    }                                                                                 \
  } while (0)

int g_failures = 0;
void Report(const std::string& name, bool ok, const std::string& detail) {
  std::printf("%-58s %s  %s\n", name.c_str(), ok ? "PASS" : "FAIL", detail.c_str());
  if (!ok) ++g_failures;
}

uint32_t g_rng = 0x9E3779B9u;
uint32_t Rnd() {
  g_rng ^= g_rng << 13;
  g_rng ^= g_rng >> 17;
  g_rng ^= g_rng << 5;
  return g_rng;
}
float Uni(float lo, float hi) { return lo + (hi - lo) * (Rnd() & 0xFFFFFF) / 16777216.0f; }

uint16_t H(float f) {
  const __half h = __float2half_rn(f);
  uint16_t u;
  std::memcpy(&u, &h, 2);
  return u;
}
float F(uint16_t u) {
  __half h;
  std::memcpy(&h, &u, 2);
  return __half2float(h);
}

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
std::vector<uint8_t> RandomWeights(int type, size_t blocks) {
  const Fmt f = FmtOf(type);
  std::vector<uint8_t> w(blocks * f.bytes);
  for (auto& b : w) b = static_cast<uint8_t>(Rnd() >> 7);
  for (size_t i = 0; i < blocks; ++i) {
    uint8_t* b = w.data() + i * f.bytes;
    auto put = [&](int off, float v) {
      const uint16_t h = H(v);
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

template <typename T>
T* ToDevice(const std::vector<T>& v) {
  T* d = nullptr;
  CK(hipMalloc(reinterpret_cast<void**>(&d), v.size() * sizeof(T) + 256));
  CK(hipMemcpy(d, v.data(), v.size() * sizeof(T), hipMemcpyHostToDevice));
  return d;
}
template <typename T>
std::vector<T> FromDevice(const T* d, size_t n) {
  std::vector<T> v(n);
  CK(hipMemcpy(v.data(), d, n * sizeof(T), hipMemcpyDeviceToHost));
  return v;
}

const int kPad = 512;
int Padded(int K) { return (K + kPad - 1) / kPad * kPad; }

struct Err {
  double max_norm = 0;  // max |got-ref| / tolerance scale
  double max_rel = 0;   // max |got-ref| / rms(ref)
  bool ok = true;
};
// tolerance per element: 1e-3 * max(|ref|, rms) (and 1e-3 * conditioning sum when given)
void Compare(const std::vector<float>& got, const std::vector<double>& ref, const std::vector<double>* cond, Err* e) {
  double rms = 0;
  for (double r : ref) rms += r * r;
  rms = std::sqrt(rms / std::max<size_t>(1, ref.size()));
  for (size_t i = 0; i < got.size(); ++i) {
    const double diff = std::fabs(got[i] - ref[i]);
    double tol = 1e-3 * std::max(std::fabs(ref[i]), rms);
    if (cond) tol = std::max(tol, 1e-4 * (*cond)[i]);
    if (!std::isfinite(got[i])) {
      e->ok = false;
      e->max_norm = 1e30;
      continue;
    }
    e->max_norm = std::max(e->max_norm, diff / tol);
    e->max_rel = std::max(e->max_rel, diff / std::max(rms, 1e-30));
    if (diff > tol) e->ok = false;
  }
}

std::string Fmt2(const Err& e) {
  char buf[128];
  std::snprintf(buf, sizeof buf, "max|err|/rms=%.2e (tol-ratio %.3f)", e.max_rel, e.max_norm);
  return buf;
}

// Picks nused distinct experts per token; ~1/8 of the slots are inactive (-1) when `holes`.
std::vector<int32_t> MakeIds(int tokens, int nused, int E, bool holes) {
  std::vector<int32_t> ids(static_cast<size_t>(tokens) * nused);
  for (int t = 0; t < tokens; ++t) {
    std::vector<int> pool(E);
    for (int i = 0; i < E; ++i) pool[i] = i;
    for (int u = 0; u < nused; ++u) {
      const int pick = u + Rnd() % (E - u);
      std::swap(pool[u], pool[pick]);
      ids[static_cast<size_t>(t) * nused + u] = pool[u];
      if (holes && Rnd() % 8 == 0) ids[static_cast<size_t>(t) * nused + u] = -1;
    }
  }
  return ids;
}

struct Weights {
  std::vector<uint8_t> host;
  void* dev = nullptr;
  size_t row_bytes = 0, expert_bytes = 0;
};
Weights MakeExperts(int type, int E, int M, int K) {
  Weights w;
  const Fmt f = FmtOf(type);
  w.row_bytes = static_cast<size_t>(K / f.qk) * f.bytes;
  w.expert_bytes = w.row_bytes * M;
  w.host = RandomWeights(type, static_cast<size_t>(E) * M * (K / f.qk));
  w.dev = ToDevice(w.host);
  return w;
}

std::vector<float> RandomX(int rows, int K) {
  std::vector<float> x(static_cast<size_t>(rows) * K);
  for (auto& v : x) v = Uni(-1.5f, 1.5f) * (Rnd() % 16 == 0 ? 4.0f : 1.0f);
  return x;
}

// Quantize rows on the host, check the device quantizer bit-exactly (once per call), return the rows.
std::vector<std::vector<Q81>> HostQuant(const std::vector<float>& x, int rows, int K) {
  std::vector<std::vector<Q81>> q(rows);
  for (int r = 0; r < rows; ++r) QuantizeRow(x.data() + static_cast<size_t>(r) * K, K, Padded(K), &q[r]);
  return q;
}

void TestQuantize(int N, int K) {
  const auto x = RandomX(N, K);
  const auto q = HostQuant(x, N, K);
  float* dx = ToDevice(x);
  const size_t bytes = qwen4exp_mmq_q8_1_bytes(N, K);
  void* dq = nullptr;
  CK(hipMalloc(&dq, bytes));
  CK(hipMemset(dq, 0x55, bytes));
  const int rc = qwen4exp_mmq_quantize_q8_1(dx, dq, N, K, nullptr);
  CK(hipDeviceSynchronize());
  const auto got = FromDevice(static_cast<const uint8_t*>(dq), bytes);
  size_t bad = 0;
  const size_t blocks = Padded(K) / 32;
  for (int r = 0; r < N; ++r)
    for (size_t b = 0; b < blocks; ++b)
      if (std::memcmp(got.data() + (r * blocks + b) * 36, &q[r][b], 36) != 0) ++bad;
  Report("quantize_q8_1 bit-exact N=" + std::to_string(N) + " K=" + std::to_string(K),
         rc == 0 && bad == 0 && bytes == N * blocks * 36, "bad blocks=" + std::to_string(bad));
  hipFree(dx);
  hipFree(dq);
}

// Routed vector projection (optionally with the paired second weight set).
void TestMoeVec(int type, int E, int M, int K, int tokens, int nused, bool holes, bool paired,
                const char* tag) {
  const Weights w = MakeExperts(type, E, M, K);
  const Weights w2 = paired ? MakeExperts(type, E, M, K) : Weights{};
  const auto x = RandomX(tokens, K);
  const auto xq = HostQuant(x, tokens, K);
  const auto ids = MakeIds(tokens, nused, E, holes);
  float* dx = ToDevice(x);
  int32_t* dids = ToDevice(ids);
  const size_t n = static_cast<size_t>(tokens) * nused * M;
  float *dout = nullptr, *dout2 = nullptr;
  CK(hipMalloc(&dout, n * 4));
  CK(hipMemset(dout, 0xFF, n * 4));  // NaN poison
  if (paired) {
    CK(hipMalloc(&dout2, n * 4));
    CK(hipMemset(dout2, 0xFF, n * 4));
  }
  const int rc = qwen4exp_mmq_moe_vec(type, w.dev, dx, dids, dout, M, K, tokens, E, nused, nullptr,
                                      paired ? w2.dev : nullptr, dout2);
  CK(hipDeviceSynchronize());
  const auto got = FromDevice(dout, n);
  const auto got2 = paired ? FromDevice(dout2, n) : std::vector<float>();
  std::vector<double> ref(n), ref2(n), cond(n), cond2(n);
  for (int t = 0; t < tokens; ++t)
    for (int u = 0; u < nused; ++u) {
      const int e = ids[static_cast<size_t>(t) * nused + u];
      for (int r = 0; r < M; ++r) {
        const size_t o = (static_cast<size_t>(t) * nused + u) * M + r;
        if (e < 0) {
          ref[o] = ref2[o] = cond[o] = cond2[o] = 0;
          continue;
        }
        const size_t off = e * w.expert_bytes + static_cast<size_t>(r) * w.row_bytes;
        ref[o] = RowDot(type, w.host.data() + off, K, xq[t], &cond[o]);
        if (paired) ref2[o] = RowDot(type, w2.host.data() + off, K, xq[t], &cond2[o]);
      }
    }
  Err e;
  Compare(got, ref, &cond, &e);
  if (paired) Compare(got2, ref2, &cond2, &e);
  Report(std::string("moe_vec ") + tag + " T=" + std::to_string(tokens) + " used=" + std::to_string(nused) +
             (holes ? " holes" : ""),
         rc == 0 && e.ok, "rc=" + std::to_string(rc) + " " + Fmt2(e));
  hipFree(w.dev); if (paired) hipFree(w2.dev);
  hipFree(dx); hipFree(dids); hipFree(dout); if (dout2) hipFree(dout2);
}

// Gate/up SwiGLU: out = silu(gate . x) * (up . x).
void TestGated(int type, int E, int M, int K, int tokens, int nused, bool preq, const char* tag) {
  const Weights g = MakeExperts(type, E, M, K), u = MakeExperts(type, E, M, K);
  const auto x = RandomX(tokens, K);
  const auto xq = HostQuant(x, tokens, K);
  const auto ids = MakeIds(tokens, nused, E, true);
  float* dx = ToDevice(x);
  int32_t* dids = ToDevice(ids);
  void* dq = nullptr;
  CK(hipMalloc(&dq, qwen4exp_mmq_q8_1_bytes(tokens, K)));
  const size_t n = static_cast<size_t>(tokens) * nused * M;
  float* dout = nullptr;
  CK(hipMalloc(&dout, n * 4));
  CK(hipMemset(dout, 0xFF, n * 4));
  int rc;
  if (preq) {
    rc = qwen4exp_mmq_quantize_q8_1(dx, dq, tokens, K, nullptr);
    if (rc == 0)
      rc = qwen4exp_mmq_moe_gated_vec_preq(type, g.dev, u.dev, dq, dids, dout, M, K, tokens, E, nused, nullptr);
  } else {
    rc = qwen4exp_mmq_moe_gated_vec(type, g.dev, u.dev, dx, dids, dout, M, K, tokens, E, nused, nullptr);
  }
  CK(hipDeviceSynchronize());
  const auto got = FromDevice(dout, n);
  std::vector<double> ref(n);
  for (int t = 0; t < tokens; ++t)
    for (int s = 0; s < nused; ++s) {
      const int e = ids[static_cast<size_t>(t) * nused + s];
      for (int r = 0; r < M; ++r) {
        const size_t o = (static_cast<size_t>(t) * nused + s) * M + r;
        if (e < 0) { ref[o] = 0; continue; }
        const size_t off = e * g.expert_bytes + static_cast<size_t>(r) * g.row_bytes;
        double ca, cb;
        const double gv = RowDot(type, g.host.data() + off, K, xq[t], &ca);
        const double uv = RowDot(type, u.host.data() + off, K, xq[t], &cb);
        ref[o] = gv / (1.0 + std::exp(-gv)) * uv;
      }
    }
  Err e;
  Compare(got, ref, nullptr, &e);
  Report(std::string("moe_gated_vec") + (preq ? "_preq " : " ") + tag + " T=" + std::to_string(tokens) +
             " used=" + std::to_string(nused),
         rc == 0 && e.ok, "rc=" + std::to_string(rc) + " " + Fmt2(e));
  hipFree(g.dev); hipFree(u.dev); hipFree(dx); hipFree(dids); hipFree(dq); hipFree(dout);
}

// Dense Q8_0 / Q4_K / Q6_K projection of N pre-quantized rows; optional gate (Q8_0 only): out = (W.x) * silu(Wg.x).
void TestDense(int type, int M, int K, int N, bool gate, const char* tag) {
  const Weights w = MakeExperts(type, 1, M, K);
  const Weights wg = gate ? MakeExperts(type, 1, M, K) : Weights{};
  const auto x = RandomX(N, K);
  const auto xq = HostQuant(x, N, K);
  float* dx = ToDevice(x);
  void* dq = nullptr;
  CK(hipMalloc(&dq, qwen4exp_mmq_q8_1_bytes(N, K)));
  float* dout = nullptr;
  CK(hipMalloc(&dout, static_cast<size_t>(N) * M * 4));
  CK(hipMemset(dout, 0xFF, static_cast<size_t>(N) * M * 4));
  int rc = qwen4exp_mmq_quantize_q8_1(dx, dq, N, K, nullptr);
  if (rc == 0) {
    if (type == kQ8_0) rc = qwen4exp_mmq_q8_0_dense_vec_preq(w.dev, gate ? wg.dev : nullptr, dq, dout, M, N, K, nullptr);
    else if (type == kQ4K) rc = qwen4exp_mmq_q4_K_dense_vec_preq(w.dev, dq, dout, M, N, K, nullptr);
    else rc = qwen4exp_mmq_q6_K_dense_vec_preq(w.dev, dq, dout, M, N, K, nullptr);
  }
  CK(hipDeviceSynchronize());
  const auto got = FromDevice(dout, static_cast<size_t>(N) * M);
  std::vector<double> ref(got.size()), cond(got.size());
  for (int t = 0; t < N; ++t)
    for (int r = 0; r < M; ++r) {
      double ca, cb;
      double v = RowDot(type, w.host.data() + static_cast<size_t>(r) * w.row_bytes, K, xq[t], &ca);
      cond[static_cast<size_t>(t) * M + r] = ca;
      if (gate) {
        const double gv = RowDot(type, wg.host.data() + static_cast<size_t>(r) * w.row_bytes, K, xq[t], &cb);
        v *= gv / (1.0 + std::exp(-gv));
        cond[static_cast<size_t>(t) * M + r] = 0;
      }
      ref[static_cast<size_t>(t) * M + r] = v;
    }
  Err e;
  Compare(got, ref, gate ? nullptr : &cond, &e);
  Report(std::string("dense_vec_preq ") + tag + " N=" + std::to_string(N) + " M=" + std::to_string(M) +
             " K=" + std::to_string(K) + (gate ? " gated" : ""),
         rc == 0 && e.ok, "rc=" + std::to_string(rc) + " " + Fmt2(e));
  hipFree(w.dev); if (gate) hipFree(wg.dev); hipFree(dx); hipFree(dq); hipFree(dout);
}

void TestErrors() {
  const int E = 8, M = 64;
  const Weights w = MakeExperts(kQ4K, E, M, 512);
  const Weights w8 = MakeExperts(kQ8_0, E, M, 640);
  float* dx = nullptr;
  CK(hipMalloc(&dx, 64 * 1024 * 4));
  CK(hipMemset(dx, 0, 64 * 1024 * 4));
  std::vector<int32_t> ids(64 * 8, 0);
  int32_t* dids = ToDevice(ids);
  float* dout = nullptr;
  CK(hipMalloc(&dout, 1 << 22));
  void* dq = nullptr;
  CK(hipMalloc(&dq, 1 << 22));
  auto check = [&](const char* name, int rc) { Report(std::string("error path: ") + name, rc != 0, "rc=" + std::to_string(rc)); };
  std::fprintf(stderr, "--- expected error messages follow ---\n");
  check("unsupported weight type (Q6_K moe_vec)", qwen4exp_mmq_moe_vec(kQ6K, w.dev, dx, dids, dout, M, 512, 1, E, 4, nullptr, nullptr, nullptr));
  check("K not a whole Q4_K block", qwen4exp_mmq_moe_vec(kQ4K, w.dev, dx, dids, dout, M, 640, 1, E, 4, nullptr, nullptr, nullptr));
  check("null weights", qwen4exp_mmq_moe_vec(kQ8_0, nullptr, dx, dids, dout, M, 640, 1, E, 4, nullptr, nullptr, nullptr));
  check("n_expert_used > n_experts", qwen4exp_mmq_moe_vec(kQ8_0, w8.dev, dx, dids, dout, M, 640, 1, E, 9, nullptr, nullptr, nullptr));
  check("zero tokens", qwen4exp_mmq_moe_vec(kQ8_0, w8.dev, dx, dids, dout, M, 640, 0, E, 4, nullptr, nullptr, nullptr));
  check("W_b without out_b", qwen4exp_mmq_moe_vec(kQ8_0, w8.dev, dx, dids, dout, M, 640, 1, E, 4, nullptr, w8.dev, nullptr));
  check("gated Q8_0 with 9 tokens (over the format's row limit)", qwen4exp_mmq_moe_gated_vec(kQ8_0, w8.dev, w8.dev, dx, dids, dout, M, 640, 9, E, 4, nullptr));
  check("gated with unsupported type Q5_1", qwen4exp_mmq_moe_gated_vec(kQ5_1, w8.dev, w8.dev, dx, dids, dout, M, 640, 1, E, 4, nullptr));
  check("gated Q4_K with 65 tokens", qwen4exp_mmq_moe_gated_vec(kQ4K, w.dev, w.dev, dx, dids, dout, M, 512, 65, E, 4, nullptr));
  check("q4_K dense with 9 rows", qwen4exp_mmq_q4_K_dense_vec_preq(w.dev, dq, dout, M, 9, 512, nullptr));
  check("q6_K dense K not multiple of 256", qwen4exp_mmq_q6_K_dense_vec_preq(w.dev, dq, dout, M, 1, 640, nullptr));
  check("q8_0 dense K not multiple of 32", qwen4exp_mmq_q8_0_dense_vec_preq(w8.dev, nullptr, dq, dout, M, 1, 100, nullptr));
  check("q8_0 dense 40 rows on a small projection", qwen4exp_mmq_q8_0_dense_vec_preq(w8.dev, nullptr, dq, dout, M, 40, 640, nullptr));
  check("quantize with K not multiple of 32", qwen4exp_mmq_quantize_q8_1(dx, dq, 1, 100, nullptr));
  check("matrix-tile q8_0_dense (not enabled on CUDA)", qwen4exp_mmq_q8_0_dense(w8.dev, dx, dout, M, 1, 640, nullptr));
  check("matrix-tile q4_K_moe_raw (not enabled on CUDA)", qwen4exp_mmq_q4_K_moe_raw(w.dev, dx, dids, dout, M, 512, 1, E, 4, nullptr));
  std::fprintf(stderr, "--- end of expected error messages ---\n");
  CK(hipDeviceSynchronize());
  Report("no sticky CUDA error after the error paths", hipGetLastError() == hipSuccess, "");
  hipFree(w.dev); hipFree(w8.dev); hipFree(dx); hipFree(dids); hipFree(dout); hipFree(dq);
}

// ---------------------------------------------------------------------------------------------
// Timing: decode GEMV on Flash-Next expert shapes (512 experts, full model-size buffers). The
// 8 experts of a call rotate through 64 disjoint sets so the weights come from DRAM, not L2.
// ---------------------------------------------------------------------------------------------
void Bench() {
  const int E = 512, nused = 8, iters = 1000;
  struct Case { const char* name; int type; int M, K; bool gated; double bytes; };
  const Case cases[] = {
      {"gate+up Q4_K 2560->640 x8 (SwiGLU, preq)", kQ4K, 640, 2560, true, 2.0 * 8 * 640 * 2560 / 256 * 144},
      {"down    Q5_1  640->2560 x8", kQ5_1, 2560, 640, false, 8.0 * 2560 * 640 / 32 * 24},
      {"down    Q8_0  640->2560 x8", kQ8_0, 2560, 640, false, 8.0 * 2560 * 640 / 32 * 34},
      {"gate+up Q8_0 2560->640 x8 (SwiGLU, preq)", kQ8_0, 640, 2560, true, 2.0 * 8 * 640 * 2560 / 32 * 34},
  };
  hipEvent_t a, b;
  CK(hipEventCreate(&a));
  CK(hipEventCreate(&b));
  for (const Case& c : cases) {
    const Fmt f = FmtOf(c.type);
    const size_t wbytes = static_cast<size_t>(E) * c.M * (c.K / f.qk) * f.bytes;
    void *w1 = nullptr, *w2 = nullptr;
    CK(hipMalloc(&w1, wbytes));
    CK(hipMemset(w1, 0x11, wbytes));
    if (c.gated) { CK(hipMalloc(&w2, wbytes)); CK(hipMemset(w2, 0x11, wbytes)); }
    // sane scales: overwrite d fields cheaply by filling with a half pattern is not needed for timing.
    std::vector<int32_t> ids(64 * nused);
    for (int s = 0; s < 64; ++s)
      for (int u = 0; u < nused; ++u) ids[s * nused + u] = s * nused + u;
    int32_t* dids = ToDevice(ids);
    const auto x = RandomX(1, c.K);
    float* dx = ToDevice(x);
    void* dq = nullptr;
    CK(hipMalloc(&dq, qwen4exp_mmq_q8_1_bytes(1, c.K)));
    CK(qwen4exp_mmq_quantize_q8_1(dx, dq, 1, c.K, nullptr) == 0 ? hipSuccess : hipErrorUnknown);
    float* dout = nullptr;
    CK(hipMalloc(&dout, static_cast<size_t>(nused) * std::max(c.M, 2560) * 4));
    auto run = [&](int i) {
      const int32_t* id = dids + (i % 64) * nused;
      int rc;
      if (c.gated) rc = qwen4exp_mmq_moe_gated_vec_preq(c.type, w1, w2, dq, id, dout, c.M, c.K, 1, E, nused, nullptr);
      else rc = qwen4exp_mmq_moe_vec(c.type, w1, dx, id, dout, c.M, c.K, 1, E, nused, nullptr, nullptr, nullptr);
      if (rc) { std::fprintf(stderr, "bench launch failed rc=%d\n", rc); std::exit(2); }
    };
    for (int i = 0; i < 200; ++i) run(i);  // warm
    CK(hipDeviceSynchronize());
    CK(hipEventRecord(a, nullptr));
    for (int i = 0; i < iters; ++i) run(i);
    CK(hipEventRecord(b, nullptr));
    CK(hipEventSynchronize(b));
    float ms = 0;
    CK(hipEventElapsedTime(&ms, a, b));
    const double us = ms * 1000.0 / iters;
    const double bound = c.bytes / 896e9 * 1e6;
    std::printf("BENCH %-44s %7.2f us/call   weights %6.2f MB   896 GB/s bound %6.2f us   (%.0f%% of bound)\n",
                c.name, us, c.bytes / 1e6, bound, 100.0 * bound / us);
    hipFree(w1); if (w2) hipFree(w2); hipFree(dids); hipFree(dx); hipFree(dq); hipFree(dout);
  }
}

}  // namespace

int main(int argc, char** argv) {
  const bool bench_only = argc > 1 && std::string(argv[1]) == "--bench";
  int rc = qwen4exp_mmq_init(0);
  if (rc != 0) { std::fprintf(stderr, "qwen4exp_mmq_init failed: %d\n", rc); return 2; }
  CK(hipSetDevice(0));
  hipDeviceProp_t p;
  CK(hipGetDeviceProperties(&p, 0));
  std::printf("device: %s (%s), %d SMs\n", p.name, p.gcnArchName, p.multiProcessorCount);
  if (!bench_only) {
    TestQuantize(1, 2560);
    TestQuantize(5, 640);
    TestQuantize(8, 2048);
    // Flash-Next shapes: hidden 2560, expert ff 640; Qwen4: hidden 2048, ff 512. 64 experts stand in for 512/256.
    const int ft[] = {1, 2, 3, 4, 5, 6, 7, 8};
    for (int t : ft) {
      TestMoeVec(kQ4K, 64, 640, 2560, t, 8, t % 2 == 0, false, "Q4_K gate 2560->640");
      TestMoeVec(kQ5K, 64, 640, 2560, t, 10, t % 2 == 1, false, "Q5_K 2560->640");
      TestMoeVec(kQ8_0, 64, 640, 2560, t, 8, t % 2 == 0, false, "Q8_0 2560->640");
      TestMoeVec(kQ5_1, 64, 640, 2560, t, 8, t % 2 == 1, false, "Q5_1 2560->640");
    }
    for (int t : {1, 2, 4, 8}) {
      TestMoeVec(kQ4K, 64, 640, 2560, t, 8, true, true, "Q4_K paired gate/up");
      TestMoeVec(kQ4K, 32, 512, 2048, t, 8, false, false, "Q4_K Qwen4 2048->512");
    }
    // down projection views (slot rows, one expert each); 640 (Flash-Next) and 512 (Qwen4)
    for (int t : {1, 2, 5, 8}) {
      TestMoeVec(kQ5_1, 64, 2560, 640, t * 8, 1, true, false, "Q5_1 down 640->2560 slots");
      TestMoeVec(kQ8_0, 64, 2560, 640, t * 8, 1, false, false, "Q8_0 down 640->2560 slots");
    }
    TestMoeVec(kQ5_1, 64, 2560, 640, 8, 1, false, false, "Q5_1 down (8 slots, one token)");
    TestMoeVec(kQ5K, 32, 2048, 512, 16, 1, true, false, "Q5_K down 512->2048 slots");
    TestMoeVec(kQ8_0, 32, 2048, 512, 8, 1, false, false, "Q8_0 down 512->2048 slots");
    // Down view used as a plain per-token projection (expert list per token).
    TestMoeVec(kQ8_0, 64, 2560, 640, 3, 8, false, false, "Q8_0 640->2560 per token");
    // gated SwiGLU
    for (int t : {1, 2, 3, 4, 6, 8}) {
      TestGated(kQ4K, 64, 640, 2560, t, 8, false, "Q4_K");
      TestGated(kQ4K, 64, 640, 2560, t, 8, true, "Q4_K");
    }
    TestGated(kQ4K, 32, 512, 2048, 1, 8, true, "Q4_K Qwen4");
    for (int t : {9, 16, 33}) TestGated(kQ4K, 64, 640, 2560, t, 8, true, "Q4_K batched");
    for (int t : {1, 3, 8}) {
      TestGated(kQ5K, 64, 640, 2560, t, 8, false, "Q5_K");
      TestGated(kQ8_0, 64, 640, 2560, t, 8, true, "Q8_0");
    }
    // dense
    for (int n = 1; n <= 8; ++n) {
      TestDense(kQ8_0, 1024, 2560, n, false, "Q8_0");
      TestDense(kQ4K, 1024, 2560, n, false, "Q4_K");
      TestDense(kQ6K, 1024, 2560, n, false, "Q6_K");
    }
    for (int n : {1, 3, 8}) TestDense(kQ8_0, 640, 2048, n, true, "Q8_0");
    for (int n : {1, 2, 4, 8}) TestDense(kQ8_0, 320, 10240, n, false, "Q8_0 HC down");
    for (int n : {1, 8}) TestDense(kQ8_0, 256, 8192, n, false, "Q8_0 HC down (Qwen4)");
    // Beyond the decode rows (larger counts may fail; informational but checked).
    for (int n : {12, 24, 40}) TestDense(kQ8_0, 1024, 2560, n, false, "Q8_0 wide (WMMA emulation)");
    TestErrors();
    std::printf("%s (%d failures)\n", g_failures ? "FAILED" : "ALL PASS", g_failures);
  }
  Bench();
  return g_failures ? 1 : 0;
}
