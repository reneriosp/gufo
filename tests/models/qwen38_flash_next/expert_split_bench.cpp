// Prototype timing of an expert split for ONE Flash-Next MoE layer in an
// 8-row verification pass: all routed experts on one GPU, against the hot
// experts on the R9700 and the rest on the iGPU, concurrently, with the
// exchange of the hidden rows. Weights are random bytes (timing only).
//
// expert_split_bench [hot experts per layer = 117] [passes = 200]
#include <hip/hip_runtime.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <mutex>
#include <random>
#include <thread>
#include <vector>

#include "qwen4exp_mmq.h"

namespace {
constexpr int kExperts = 512, kUsed = 10, kHidden = 2560, kFf = 640, kRows = 8;
#define CK(x) do { auto e = (x); if (e != hipSuccess) { std::printf("%s: %s\n", #x, hipGetErrorString(e)); std::exit(1);} } while (0)

struct Dev {
  int id{};
  hipStream_t stream{};
  void *gate{}, *up{}, *down{};
  int experts{};
  float *x{}, *gout{}, *dout{};
  int32_t* ids{};
  void Init(int device, int n_experts, int max_slots) {
    id = device;
    experts = n_experts;
    CK(hipSetDevice(id));
    if (qwen4exp_mmq_init(id) != 0) { std::printf("mmq init failed\n"); std::exit(1); }
    CK(hipStreamCreate(&stream));
    const std::size_t g = std::size_t{n_experts} * kFf * (kHidden / 256) * 144 + 4096;
    const std::size_t d = std::size_t{n_experts} * kHidden * (kFf / 32) * 24 + 4096;
    CK(hipMalloc(&gate, g)); CK(hipMalloc(&up, g)); CK(hipMalloc(&down, d));
    // Random weights with sane half scales keep the kernels away from NaN paths.
    std::vector<std::uint8_t> chunk(1 << 20);
    std::mt19937 rng(7 + device);
    for (auto& b : chunk) b = static_cast<std::uint8_t>(rng());
    for (void* p : {gate, up, down}) {
      const std::size_t bytes = (p == down) ? d : g;
      for (std::size_t off = 0; off < bytes; off += chunk.size())
        CK(hipMemcpy(static_cast<char*>(p) + off, chunk.data(), std::min(chunk.size(), bytes - off), hipMemcpyHostToDevice));
    }
    CK(hipMalloc(&x, kRows * kHidden * 4));
    CK(hipMalloc(&gout, std::size_t{max_slots} * kFf * 4));
    CK(hipMalloc(&dout, std::size_t{max_slots} * kHidden * 4));
    CK(hipMalloc(&ids, 4 * max_slots));
    std::vector<float> xs(kRows * kHidden);
    for (auto& v : xs) v = 0.01f * (static_cast<int>(rng() % 200) - 100);
    CK(hipMemcpy(x, xs.data(), xs.size() * 4, hipMemcpyHostToDevice));
  }
  // The routed experts of `tokens` rows with `used` picks each (ids on the device).
  void Layer(int tokens, int used) const {
    if (qwen4exp_mmq_moe_gated_vec(static_cast<int>(12) /*Q4_K*/, gate, up, x, ids, gout, kFf, kHidden, tokens, experts, used, stream) != 0 ||
        qwen4exp_mmq_moe_vec(static_cast<int>(7) /*Q5_1*/, down, gout, ids, dout, kHidden, kFf, tokens * used, experts, 1, stream) != 0) {
      std::printf("kernel call failed\n"); std::exit(1);
    }
  }
};

struct Pass { std::vector<int> all, hot, cold; };
}  // namespace

int main(int argc, char** argv) {
  const int hot_n = argc > 1 ? std::atoi(argv[1]) : 117;
  const int passes = argc > 2 ? std::atoi(argv[2]) : 200;
  // Rank-power-law routing fitted so the top 117 of 512 experts take 64% of the picks.
  double lo = 0.0, hi = 3.0, a = 1.0;
  for (int it = 0; it < 60; ++it) {
    a = 0.5 * (lo + hi);
    double top = 0, all = 0;
    for (int r = 0; r < kExperts; ++r) { const double p = std::pow(r + 1.0, -a); all += p; if (r < 117) top += p; }
    (top / all < 0.64 ? lo : hi) = a;
  }
  std::vector<double> w(kExperts);
  for (int r = 0; r < kExperts; ++r) w[r] = std::pow(r + 1.0, -a);
  std::mt19937 rng(3);
  std::discrete_distribution<int> dist(w.begin(), w.end());
  std::vector<Pass> sets(256);
  double hot_share = 0; long picks = 0;
  for (auto& s : sets) {
    for (int t = 0; t < kRows; ++t) {
      std::vector<int> mine;
      while (static_cast<int>(mine.size()) < kUsed) {
        const int e = dist(rng);
        if (std::find(mine.begin(), mine.end(), e) == mine.end()) mine.push_back(e);
      }
      for (int e : mine) { s.all.push_back(e); (e < hot_n ? s.hot : s.cold).push_back(e); }
    }
    hot_share += s.hot.size(); picks += s.all.size();
  }
  std::printf("power-law exponent %.3f; hot %d experts take %.0f%% of picks\n", a, hot_n, 100.0 * hot_share / picks);
  Dev igpu, r9700;
  int count = 0; CK(hipGetDeviceCount(&count));
  if (count < 2) { std::printf("needs two devices\n"); return 1; }
  igpu.Init(0, kExperts, 128);          // HIP device 0 = whichever is first visible
  r9700.Init(1, hot_n, 128);
  hipDeviceProp_t p0, p1; CK(hipGetDeviceProperties(&p0, 0)); CK(hipGetDeviceProperties(&p1, 1));
  std::printf("device 0 %s, device 1 %s\n", p0.gcnArchName, p1.gcnArchName);

  const auto time_loop = [&](const char* name, auto&& body) {
    for (int i = 0; i < 20; ++i) body(i);              // warm up
    const auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < passes; ++i) body(i);
    const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count() / passes;
    std::printf("%-58s %.3f ms per layer-pass (x48 = %.1f ms)\n", name, ms, ms * 48);
    return ms;
  };
  // Experiments are run on each device alone, then together.
  const auto upload_ids = [&](Dev& d, const std::vector<int>& v) {
    CK(hipSetDevice(d.id));
    CK(hipMemcpyAsync(d.ids, v.data(), v.size() * 4, hipMemcpyHostToDevice, d.stream));
  };
  for (Dev* d : {&igpu, &r9700}) {
    CK(hipSetDevice(d->id));
    time_loop(d->id == 0 ? "device 0, all 80 picks of 8 rows (no split)" : "device 1, all 80 picks of 8 rows (no split)", [&](int i) {
      if (d->experts < kExperts) {   // the small tensor: fold ids into range
        std::vector<int> v = sets[i % 256].all; for (auto& e : v) e %= d->experts; upload_ids(*d, v);
      } else upload_ids(*d, sets[i % 256].all);
      d->Layer(kRows, kUsed);
      CK(hipStreamSynchronize(d->stream));
    });
  }
  // Cold on device 0, hot on device 1, one after the other and together.
  const auto cold_call = [&](int i) {
    const auto& v = sets[i % 256].cold;
    if (v.empty()) return;
    upload_ids(igpu, v);
    const int used = static_cast<int>(v.size());
    igpu.Layer(1, used > 32 ? 32 : used);
  };
  const auto hot_call = [&](int i) {
    const auto& v = sets[i % 256].hot;
    if (v.empty()) return;
    upload_ids(r9700, v);
    const int used = static_cast<int>(v.size());
    r9700.Layer(2, used / 2 > 32 ? 32 : std::max(1, used / 2));
  };
  time_loop("device 0 only: the cold picks", [&](int i) { cold_call(i); CK(hipSetDevice(0)); CK(hipStreamSynchronize(igpu.stream)); });
  time_loop("device 1 only: the hot picks", [&](int i) { hot_call(i); CK(hipSetDevice(1)); CK(hipStreamSynchronize(r9700.stream)); });
  // Hidden rows through pinned memory, as the exchange would do.
  float *pin_in = nullptr, *pin_out = nullptr, *dev_in = nullptr;
  CK(hipHostMalloc(&pin_in, kRows * kHidden * 4, hipHostMallocPortable)); CK(hipHostMalloc(&pin_out, kRows * kHidden * 4, hipHostMallocPortable));
  CK(hipSetDevice(1)); CK(hipMalloc(&dev_in, kRows * kHidden * 4));
  std::mutex m; std::condition_variable cv; int go = -1, done0 = -1, done1 = -1; bool stop = false;
  const auto worker = [&](int which) {
    int seen = -1;
    while (true) {
      { std::unique_lock lk(m); cv.wait(lk, [&] { return stop || go > seen; }); if (stop) return; seen = go; }
      if (which == 0) { CK(hipSetDevice(0)); cold_call(seen); CK(hipStreamSynchronize(igpu.stream)); }
      else {
        CK(hipSetDevice(1));
        CK(hipMemcpyAsync(dev_in, pin_in, kRows * kHidden * 4, hipMemcpyHostToDevice, r9700.stream));   // rows in
        hot_call(seen);
        CK(hipMemcpyAsync(pin_out, r9700.dout, kRows * kHidden * 4, hipMemcpyDeviceToHost, r9700.stream)); // partial sums out
        CK(hipStreamSynchronize(r9700.stream));
      }
      { std::lock_guard lk(m); (which == 0 ? done0 : done1) = seen; } cv.notify_all();
    }
  };
  std::thread t0(worker, 0), t1(worker, 1);
  const auto together = [&](int i) {
    { std::lock_guard lk(m); go = i; } cv.notify_all();
    std::unique_lock lk(m); cv.wait(lk, [&] { return done0 >= i && done1 >= i; });
  };
  time_loop("both together (threads), with the rows exchanged", [&](int i) { together(i + 1000000 * 0); });
  { std::lock_guard lk(m); stop = true; } cv.notify_all(); t0.join(); t1.join();
  return 0;
}
