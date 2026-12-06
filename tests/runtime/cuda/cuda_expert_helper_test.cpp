// SPDX-License-Identifier: MIT
// GPU test of the CUDA expert helper (plugin create_expert_helper), host-only C++: the test dlopens libgufo_cuda.so, plays
// the MAIN device from the CPU against the mailbox protocol (docs/internal/expert-mailbox-protocol.md) and compares the
// helper's partial sums with a CPU reference (Q8_1 activations, integer block dots, double accumulation).
// Build/run: tests/cuda/expert_helper/run.sh. Exit 77 = no usable NVIDIA device. Env: PLUGIN_PATH (default ./libgufo_cuda.so).
#include <dlfcn.h>
#include <sys/mman.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <future>
#include <string>
#include <thread>
#include <vector>

#include "gufo/cuda_plugin_abi.h"
#include "src/families/qwen/qwen4exp_engine/rocm/expert_mailbox_layout.hpp"
#include "tests/cuda/expert_helper/mmq_ref.hpp"

using Layout = gufo::models::qwen4exp::rocm::ExpertMailboxLayout;
using Clock = std::chrono::steady_clock;

namespace {

int g_failures = 0;
void Report(const std::string& name, bool ok, const std::string& detail = "") {
  std::printf("%-64s %s  %s\n", name.c_str(), ok ? "PASS" : "FAIL", detail.c_str());
  std::fflush(stdout);
  if (!ok) ++g_failures;
}

// ---- problem ---------------------------------------------------------------------------------------------------
constexpr uint32_t L = 6, E = 64, U = 8, H = 2560, FF = 640, HOT = 16;

struct Tensor {
  std::vector<uint8_t> bytes;
  size_t row_bytes = 0, expert_bytes = 0;
};
Tensor MakeTensor(int type, uint32_t rows, uint32_t cols, float scale) {
  ref::g_wscale = scale;
  const ref::Fmt f = ref::FmtOf(type);
  Tensor t;
  t.row_bytes = size_t{cols / f.qk} * f.bytes;
  t.expert_bytes = t.row_bytes * rows;
  t.bytes = ref::RandomWeights(type, size_t{E} * rows * (cols / f.qk));
  return t;
}

struct LayerData {
  bool has = true;
  int gate_type = ref::kQ4K, down_type = ref::kQ5_1;
  Tensor gate, up, down;
  std::vector<int32_t> hot;      // [HOT] global ids
  std::vector<int32_t> local;    // [E] -> local or -1
  bool Served(uint32_t n) const { return has && (n <= 8 || gate_type == ref::kQ4K); }
};

// ---- plugin ----------------------------------------------------------------------------------------------------
struct Plugin {
  void* lib = nullptr;
  const gufo_cuda_plugin_v1* api = nullptr;
};

// ---- main-device role ------------------------------------------------------------------------------------------
struct Mailbox {
  Layout lay;
  char* base = nullptr;
  size_t bytes = 0;
  explicit Mailbox() {
    lay = Layout::Compute(L, E, U, H);
    bytes = (lay.total_bytes + 4095) / 4096 * 4096;
    void* p = mmap(nullptr, bytes, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_ANONYMOUS, -1, 0);
    if (p == MAP_FAILED) {
      std::perror("mmap");
      std::exit(2);
    }
    base = static_cast<char*>(p);
  }
  ~Mailbox() { munmap(base, bytes); }
  uint32_t* Requests(uint32_t l) const { return reinterpret_cast<uint32_t*>(base + lay.RequestsOffset(l)); }
  uint32_t* Answers(uint32_t l) const { return reinterpret_cast<uint32_t*>(base + lay.AnswersOffset(l)); }
  uint32_t* Fault() const { return reinterpret_cast<uint32_t*>(base + lay.fault_offset); }
  float* Rows(uint32_t l) const { return reinterpret_cast<float*>(base + lay.RowsOffset(l)); }
  const float* Partial(uint32_t l) const { return reinterpret_cast<const float*>(base + lay.PartialOffset(l)); }
  void Reset() {
    std::memset(base, 0, bytes);
  }
  // ExpertMailbox::ResolveFault: with both devices drained, equalise counters, read and clear the fault word.
  uint32_t ResolveFault() const {
    for (uint32_t l = 0; l < L; ++l)
      if (*Requests(l) != *Answers(l)) *Answers(l) = *Requests(l);
    const uint32_t stuck = *Fault();
    *Fault() = 0;
    return stuck;
  }
};

uint32_t LoadAcq(const uint32_t* p) { return __atomic_load_n(p, __ATOMIC_ACQUIRE); }

struct Inputs {
  uint32_t n;
  std::vector<float> x;       // [n][H]
  std::vector<int32_t> ids;   // [n][U]
  std::vector<float> w;       // [n][U]
};

enum class Pick { kRandom, kAllHot, kNoneHot, kHoles };

Inputs MakeInputs(uint32_t n, const LayerData& ld, Pick mode) {
  Inputs in;
  in.n = n;
  in.x.resize(size_t{n} * H);
  for (auto& v : in.x) v = ref::Uni(-1.5f, 1.5f) * (ref::Rnd() % 16 == 0 ? 4.0f : 1.0f);
  in.ids.resize(size_t{n} * U);
  in.w.resize(size_t{n} * U);
  std::vector<int> hot_ids(ld.hot.begin(), ld.hot.end());
  std::vector<int> cold;
  for (uint32_t e = 0; e < E; ++e)
    if (ld.local[e] < 0) cold.push_back(static_cast<int>(e));
  std::vector<int> all(E);
  for (uint32_t e = 0; e < E; ++e) all[e] = static_cast<int>(e);
  for (uint32_t t = 0; t < n; ++t) {
    const std::vector<int>& pool0 = mode == Pick::kAllHot ? hot_ids : mode == Pick::kNoneHot ? cold : all;
    std::vector<int> pool = pool0;
    for (uint32_t s = 0; s < U; ++s) {
      const uint32_t pick = s + ref::Rnd() % (pool.size() - s);
      std::swap(pool[s], pool[pick]);
      int32_t e = pool[s];
      if (mode == Pick::kHoles && ref::Rnd() % 6 == 0) e = -1;
      in.ids[size_t{t} * U + s] = e;
      in.w[size_t{t} * U + s] = ref::Uni(0.05f, 0.6f);
    }
  }
  return in;
}

// CPU reference of the helper's partial sums for one layer.
float g_perturb = 0.0f;
std::vector<double> Reference(const LayerData& ld, const Inputs& in) {
  const uint32_t n = in.n;
  std::vector<double> out(size_t{n} * H, 0.0);
  std::vector<std::vector<ref::Q81>> xq(n);
  for (uint32_t t = 0; t < n; ++t) ref::QuantizeRow(in.x.data() + size_t{t} * H, H, ref::Padded(H), &xq[t]);
  struct Job {
    uint32_t t, s;
    std::vector<double> y;
  };
  std::vector<Job> jobs;
  for (uint32_t t = 0; t < n; ++t)
    for (uint32_t s = 0; s < U; ++s) {
      const int32_t e = in.ids[size_t{t} * U + s];
      if (e >= 0 && ld.local[e] >= 0) jobs.push_back({t, s, {}});
    }
  auto work = [&](size_t j0, size_t j1) {
    for (size_t j = j0; j < j1; ++j) {
      Job& job = jobs[j];
      const int32_t e = in.ids[size_t{job.t} * U + job.s];
      std::vector<float> mid(FF);
      for (uint32_t r = 0; r < FF; ++r) {
        const size_t off = size_t{static_cast<uint32_t>(e)} * ld.gate.expert_bytes + size_t{r} * ld.gate.row_bytes;
        double ca, cb;
        const double g = ref::RowDot(ld.gate_type, ld.gate.bytes.data() + off, H, xq[job.t], &ca);
        const double u = ref::RowDot(ld.gate_type, ld.up.bytes.data() + off, H, xq[job.t], &cb);
        mid[r] = static_cast<float>(g / (1.0 + std::exp(-g)) * u);
        if (g_perturb != 0.0f) mid[r] *= 1.0f + g_perturb * ((r * 2654435761u >> 13) % 2 ? 1 : -1);
      }
      std::vector<ref::Q81> mq;
      ref::QuantizeRow(mid.data(), FF, ref::Padded(FF), &mq);
      job.y.resize(H);
      for (uint32_t c = 0; c < H; ++c) {
        const size_t off = size_t{static_cast<uint32_t>(e)} * ld.down.expert_bytes + size_t{c} * ld.down.row_bytes;
        double ca;
        job.y[c] = ref::RowDot(ld.down_type, ld.down.bytes.data() + off, FF, mq, &ca);
      }
    }
  };
  const size_t threads = std::min<size_t>(std::max(1u, std::thread::hardware_concurrency()), jobs.size());
  std::vector<std::future<void>> fs;
  for (size_t k = 0; k < threads; ++k) fs.push_back(std::async(std::launch::async, work, jobs.size() * k / threads, jobs.size() * (k + 1) / threads));
  for (auto& f : fs) f.get();
  for (const Job& job : jobs) {  // slot order within a row (jobs are generated t-major, s ascending)
    const double w = in.w[size_t{job.t} * U + job.s];
    for (uint32_t c = 0; c < H; ++c) out[size_t{job.t} * H + c] += w * job.y[c];
  }
  return out;
}

struct CompareResult {
  bool ok;
  double rel;      // RMS(err) / RMS(ref): the pass criterion (<= 3e-3)
  double max_rel;  // max|err| / RMS(ref): reported only (one Q8_1 rounding flip of the intermediate moves it by ~1e-3)
};
CompareResult Compare(const float* got, const std::vector<double>& want) {
  double rms = 0, err2 = 0, worst = 0;
  bool finite = true;
  for (size_t i = 0; i < want.size(); ++i) {
    rms += want[i] * want[i];
    if (!std::isfinite(got[i])) { finite = false; continue; }
    const double d = got[i] - want[i];
    err2 += d * d;
    worst = std::max(worst, std::fabs(d));
  }
  const double n = static_cast<double>(std::max<size_t>(1, want.size()));
  rms = std::sqrt(rms / n);
  const double e = std::sqrt(err2 / n);
  if (rms == 0) return {finite && worst == 0.0, worst, worst};
  return {finite && e <= 3e-3 * rms, e / rms, worst / rms};
}

// Posts one layer's rows as the main device does and waits for the answer. Returns round-trip microseconds, or -1 on timeout.
double PostAndWait(const Mailbox& mb, uint32_t l, const Inputs& in, double timeout_s = 20.0) {
  float* rows = mb.Rows(l);
  std::memcpy(rows, in.x.data(), in.x.size() * 4);
  int32_t* ids = reinterpret_cast<int32_t*>(rows + size_t{in.n} * H);
  std::memcpy(ids, in.ids.data(), in.ids.size() * 4);
  float* w = reinterpret_cast<float*>(ids + size_t{in.n} * U);
  std::memcpy(w, in.w.data(), in.w.size() * 4);
  const auto t0 = Clock::now();
  const uint32_t target = __atomic_add_fetch(mb.Requests(l), 1U, __ATOMIC_RELEASE);  // Post: release fetch_add(1)
  while (static_cast<int32_t>(LoadAcq(mb.Answers(l)) - target) < 0) {
    if (std::chrono::duration<double>(Clock::now() - t0).count() > timeout_s) return -1;
  }
  return std::chrono::duration<double, std::micro>(Clock::now() - t0).count();
}

std::vector<double> g_latency_us;

}  // namespace

int main(int argc, char** argv) {
  const char* path = std::getenv("PLUGIN_PATH") ? std::getenv("PLUGIN_PATH") : "./libgufo_cuda.so";
  Plugin pl;
  pl.lib = dlopen(path, RTLD_NOW | RTLD_LOCAL);
  if (!pl.lib) {
    std::printf("cannot load %s: %s\n", path, dlerror());
    return 2;
  }
  auto entry = reinterpret_cast<gufo_cuda_plugin_entry_v1_fn>(dlsym(pl.lib, GUFO_CUDA_PLUGIN_ENTRY_SYMBOL));
  if (!entry) return 2;
  pl.api = entry();
  gufo_cuda_host_services host{};
  host.size = sizeof host;
  host.abi_version = GUFO_CUDA_PLUGIN_ABI_VERSION;
  host.log = [](int, const char* m) { std::printf("[plugin] %s\n", m); };
  if (pl.api->init(&host) != GUFO_CUDA_OK) {
    std::printf("SKIP: %s\n", pl.api->get_last_error());
    return 77;
  }
  if (!pl.api->create_expert_helper) {
    Report("create_expert_helper present", false);
    return 1;
  }

  // ---- synthetic model: 6 layers; layer 2 has no experts, layer 4 uses a Q8_0 down, layer 5 is Q5_K (narrow only) ----
  std::printf("building %u layers x %u experts (hidden %u, ff %u, hot %u) ...\n", L, E, H, FF, HOT);
  std::vector<LayerData> ld(L);
  for (uint32_t l = 0; l < L; ++l) {
    LayerData& d = ld[l];
    if (l == 2) d.has = false;
    if (l == 4) d.down_type = ref::kQ8_0;
    if (l == 5) { d.gate_type = ref::kQ5K; d.down_type = ref::kQ8_0; }
    if (d.has) {
      d.gate = MakeTensor(d.gate_type, FF, H, 0.12f);
      d.up = MakeTensor(d.gate_type, FF, H, 0.12f);
      d.down = MakeTensor(d.down_type, H, FF, 0.5f);
    }
    std::vector<int32_t> pool(E);
    for (uint32_t e = 0; e < E; ++e) pool[e] = static_cast<int32_t>(e);
    for (uint32_t j = 0; j < HOT; ++j) std::swap(pool[j], pool[j + ref::Rnd() % (E - j)]);
    d.hot.assign(pool.begin(), pool.begin() + HOT);
    d.hot[HOT - 1] = -1;  // an unused slot: skipped by the plugin
    d.local.assign(E, -1);
    int32_t k = 0;
    for (uint32_t j = 0; j < HOT; ++j)
      if (d.hot[j] >= 0) d.local[d.hot[j]] = k++;
  }
  std::vector<gufo_cuda_expert_layer_desc> desc(L);
  std::vector<int32_t> hot_ids;
  for (uint32_t l = 0; l < L; ++l) {
    const LayerData& d = ld[l];
    gufo_cuda_expert_layer_desc& x = desc[l];
    std::memset(&x, 0, sizeof x);
    x.has_experts = d.has;
    if (d.has) {
      x.gate_type = x.up_type = d.gate_type;
      x.down_type = d.down_type;
      x.gate = d.gate.bytes.data();
      x.up = d.up.bytes.data();
      x.down = d.down.bytes.data();
      x.gate_expert_bytes = x.up_expert_bytes = d.gate.expert_bytes;
      x.down_expert_bytes = d.down.expert_bytes;
    }
    hot_ids.insert(hot_ids.end(), d.hot.begin(), d.hot.end());
  }

  Mailbox mb;
  gufo_cuda_expert_helper_config cfg{};
  cfg.size = sizeof cfg;
  cfg.device_index = 0;
  cfg.layers = L; cfg.experts = E; cfg.used = U; cfg.hidden = H; cfg.expert_ff = FF;
  cfg.max_rows = 64;
  cfg.hot_per_layer = HOT;
  cfg.layer = desc.data();
  cfg.hot_ids = hot_ids.data();
  cfg.mailbox = mb.base;
  cfg.mailbox_bytes = mb.bytes;
  cfg.timeout_ns = 200ull * 1000 * 1000;  // 200 ms
  cfg.weight_budget_bytes = 0;

  uint64_t expected_bytes = 0;
  for (uint32_t l = 0; l < L; ++l)
    if (ld[l].has) expected_bytes += 15ull * (2 * ld[l].gate.expert_bytes + ld[l].down.expert_bytes);

  // ---- negative creation cases ----
  {
    gufo_cuda_expert_helper* h = nullptr;
    const gufo_cuda_expert_helper_ops* ops = nullptr;
    gufo_cuda_expert_helper_config bad = cfg;
    bad.weight_budget_bytes = expected_bytes - 1;
    Report("create: too small weight budget -> OUT_OF_MEMORY",
           pl.api->create_expert_helper(&bad, &h, &ops) == GUFO_CUDA_OUT_OF_MEMORY && h == nullptr, pl.api->get_last_error());
    bad = cfg;
    bad.mailbox_bytes = 4096;
    Report("create: mailbox too small -> INVALID_ARGUMENT", pl.api->create_expert_helper(&bad, &h, &ops) == GUFO_CUDA_INVALID_ARGUMENT);
    bad = cfg;
    std::vector<int32_t> dup = hot_ids;
    dup[1] = dup[0];
    bad.hot_ids = dup.data();
    Report("create: duplicate hot id -> INVALID_ARGUMENT", pl.api->create_expert_helper(&bad, &h, &ops) == GUFO_CUDA_INVALID_ARGUMENT);
  }

  gufo_cuda_expert_helper* h = nullptr;
  const gufo_cuda_expert_helper_ops* ops = nullptr;
  const auto t_create = Clock::now();
  gufo_cuda_status st = pl.api->create_expert_helper(&cfg, &h, &ops);
  if (st != GUFO_CUDA_OK) {
    Report("create_expert_helper", false, pl.api->get_last_error());
    return 1;
  }
  Report("create_expert_helper", true,
         "upload+warmup " + std::to_string(std::chrono::duration<double>(Clock::now() - t_create).count()) + " s");
  Report("hot_per_layer / resident_bytes", ops->hot_per_layer(h) == HOT && ops->resident_bytes(h) == expected_bytes,
         "hot=" + std::to_string(ops->hot_per_layer(h)) + " resident=" + std::to_string(ops->resident_bytes(h)) +
             " expected=" + std::to_string(expected_bytes));
  Report("wide route unsupported", ops->enable_wide(h, 1024) == GUFO_CUDA_UNSUPPORTED_SHAPE &&
                                       ops->launch_wide(h, 0, 4) == GUFO_CUDA_UNSUPPORTED_SHAPE);
  Report("launch n=65 / n=0 rejected", ops->launch(h, 65, 0, L) == GUFO_CUDA_UNSUPPORTED_SHAPE &&
                                           ops->launch(h, 0, 0, L) == GUFO_CUDA_UNSUPPORTED_SHAPE);

  const auto served = [&](uint32_t l, uint32_t n) { return ld[l].Served(n); };

  // One full pass over layers [lo,hi): launch first, then play the main device layer by layer.
  auto run_pass = [&](uint32_t n, uint32_t lo, uint32_t hi, Pick mode, const char* tag, bool record) {
    std::vector<Inputs> inputs(L);
    std::vector<std::vector<double>> want(L);
    std::vector<std::future<void>> refs;
    for (uint32_t l = lo; l < hi; ++l) {
      if (!served(l, n)) continue;
      inputs[l] = MakeInputs(n, ld[l], mode);
      want[l] = Reference(ld[l], inputs[l]);
      if (std::getenv("PERTURB")) {
        g_perturb = 1e-6f;
        const auto alt = Reference(ld[l], inputs[l]);
        g_perturb = 0;
        std::vector<float> a(alt.begin(), alt.end());
        std::printf("    layer %u ref sensitivity to 1e-6 perturbation of mid: %.2e\n", l, Compare(a.data(), want[l]).rel);
      }
    }
    const uint64_t before = ops->launches(h);
    const gufo_cuda_status ls = ops->launch(h, n, lo, hi);
    bool ok = ls == GUFO_CUDA_OK && ops->launches(h) == before + 1;
    double worst = 0;
    std::string detail;
    bool timed_out = false;
    for (uint32_t l = lo; l < hi && !timed_out && ls == GUFO_CUDA_OK; ++l) {
      if (!served(l, n)) continue;
      const uint32_t req0 = *mb.Requests(l), ans0 = *mb.Answers(l);
      const double us = PostAndWait(mb, l, inputs[l]);
      if (us < 0) { ok = false; timed_out = true; detail += " layer " + std::to_string(l) + " no answer"; break; }
      if (record) g_latency_us.push_back(us);
      const CompareResult c = Compare(mb.Partial(l), want[l]);
      worst = std::max(worst, c.rel);
      if (!c.ok) { ok = false; detail += " layer " + std::to_string(l) + " mismatch"; }
      if (std::getenv("VERBOSE")) std::printf("    layer %u rel err %.2e (max %.2e)\n", l, c.rel, c.max_rel);
      if (*mb.Requests(l) != req0 + 1 || *mb.Answers(l) != ans0 + 1) { ok = false; detail += " counters"; }
    }
    const gufo_cuda_status ss = ops->synchronize(h);
    ok = ok && ss == GUFO_CUDA_OK && *mb.Fault() == 0;
    char buf[160];
    std::snprintf(buf, sizeof buf, "rms err/rms=%.2e%s", worst, detail.c_str());
    Report(std::string("pass ") + tag + " n=" + std::to_string(n) + " layers [" + std::to_string(lo) + "," + std::to_string(hi) + ")", ok, buf);
    if (!ok && ls != GUFO_CUDA_OK) std::printf("  launch error: %s\n", ops->last_error(h));
  };

  // 1. Row counts, all layers in one Launch (layer 2 has no experts; layer 5 (Q5_K) is skipped above 8 rows).
  for (uint32_t n : {1u, 2u, 5u, 8u}) run_pass(n, 0, L, Pick::kRandom, "random", false);
  // 2. Routing variants.
  run_pass(3, 0, L, Pick::kAllHot, "all-hot", false);
  run_pass(3, 0, L, Pick::kNoneHot, "none-hot (ignored)", false);
  run_pass(4, 0, L, Pick::kHoles, "ids=-1 holes", false);
  // 3. Sub-ranges.
  run_pass(2, 1, 4, Pick::kRandom, "range", false);
  run_pass(1, 4, 5, Pick::kRandom, "single layer", false);
  // 4. More rows than the narrow limit: only the Q4_K layers are served.
  run_pass(16, 0, L, Pick::kRandom, "wide-rows", false);
  run_pass(33, 0, L, Pick::kAllHot, "wide-rows all-hot", false);

  // 5. Repeated passes: counters stay monotonic, outputs stay right (3 input sets, 50 passes, all verified).
  {
    const uint32_t n = 2;
    std::vector<std::vector<Inputs>> sets(3, std::vector<Inputs>(L));
    std::vector<std::vector<std::vector<double>>> want(3, std::vector<std::vector<double>>(L));
    for (int k = 0; k < 3; ++k)
      for (uint32_t l = 0; l < L; ++l)
        if (served(l, n)) {
          sets[k][l] = MakeInputs(n, ld[l], Pick::kRandom);
          want[k][l] = Reference(ld[l], sets[k][l]);
        }
    bool ok = true;
    double worst = 0;
    uint32_t last_req[L], last_ans[L];
    for (uint32_t l = 0; l < L; ++l) { last_req[l] = *mb.Requests(l); last_ans[l] = *mb.Answers(l); }
    for (int pass = 0; pass < 50 && ok; ++pass) {
      if (ops->launch(h, n, 0, L) != GUFO_CUDA_OK) { ok = false; break; }
      for (uint32_t l = 0; l < L; ++l) {
        if (!served(l, n)) continue;
        const double us = PostAndWait(mb, l, sets[pass % 3][l]);
        if (us < 0) { ok = false; break; }
        g_latency_us.push_back(us);
        const CompareResult c = Compare(mb.Partial(l), want[pass % 3][l]);
        worst = std::max(worst, c.rel);
        ok = ok && c.ok;
        ok = ok && *mb.Requests(l) == last_req[l] + 1 && *mb.Answers(l) == last_ans[l] + 1;
        last_req[l] = *mb.Requests(l);
        last_ans[l] = *mb.Answers(l);
      }
      ok = ok && ops->synchronize(h) == GUFO_CUDA_OK;
      ops->note_pass(h);
    }
    char buf[96];
    std::snprintf(buf, sizeof buf, "rms err/rms=%.2e", worst);
    Report("50 consecutive passes, counters monotonic, all verified", ok && *mb.Fault() == 0, buf);
  }

  // 6. Timeout: the main side never posts. The helper must fault after timeout_ns, still raise every answer, and a later
  //    pass must work once the host resolves the fault (ExpertMailbox::ResolveFault).
  {
    const auto t0 = Clock::now();
    bool ok = ops->launch(h, 1, 0, L) == GUFO_CUDA_OK && ops->synchronize(h) == GUFO_CUDA_OK;
    const double ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
    const uint32_t fault = *mb.Fault();
    bool answers_raised = true;
    for (uint32_t l = 0; l < L; ++l)
      if (served(l, 1) && static_cast<int32_t>(*mb.Answers(l) - *mb.Requests(l)) != 1) answers_raised = false;
    char buf[160];
    std::snprintf(buf, sizeof buf, "took %.0f ms (timeout 200), fault word %u, answers raised %d", ms, fault, answers_raised);
    Report("timeout: pass never posted ends in a fault, answers still raised",
           ok && ms >= 180 && ms < 1500 && fault == 1 && answers_raised, buf);
    const uint32_t stuck = mb.ResolveFault();
    bool resolved = stuck == 1 && *mb.Fault() == 0;
    for (uint32_t l = 0; l < L; ++l) resolved = resolved && *mb.Requests(l) == *mb.Answers(l);
    Report("timeout: host resolve (counters equalised, fault cleared)", resolved);
    run_pass(2, 0, L, Pick::kRandom, "after timeout", false);
  }
  // 7. Abandon: host writes kAbandoned, a launched pass finishes at once without waiting for the timeout.
  {
    *mb.Fault() = gufo::models::qwen4exp::rocm::kMailboxAbandoned;
    const auto t0 = Clock::now();
    bool ok = ops->launch(h, 4, 0, L) == GUFO_CUDA_OK && ops->synchronize(h) == GUFO_CUDA_OK;
    const double ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
    const uint32_t stuck = mb.ResolveFault();
    char buf[96];
    std::snprintf(buf, sizeof buf, "took %.0f ms", ms);
    Report("abandon: launched pass drains immediately", ok && ms < 150 && stuck == gufo::models::qwen4exp::rocm::kMailboxAbandoned, buf);
    run_pass(2, 0, L, Pick::kRandom, "after abandon", false);
  }

  // 8. Latency: n=1 passes, per-layer round trip (CPU-played main device; includes helper wake-up, x load, quantize, gate/up, down, finish).
  {
    const Inputs in = MakeInputs(1, ld[0], Pick::kRandom);
    std::vector<double> lat;
    for (int pass = 0; pass < 60; ++pass) {
      if (ops->launch(h, 1, 0, L) != GUFO_CUDA_OK) break;
      for (uint32_t l = 0; l < L; ++l)
        if (served(l, 1)) {
          Inputs mine = in;
          const double us = PostAndWait(mb, l, mine);
          if (us > 0 && pass >= 5) lat.push_back(us);
        }
      ops->synchronize(h);
    }
    std::sort(lat.begin(), lat.end());
    if (!lat.empty())
      std::printf("LATENCY n=1 per-layer round trip (us): median %.0f  p10 %.0f  p90 %.0f  min %.0f  (%zu samples)\n",
                  lat[lat.size() / 2], lat[lat.size() / 10], lat[lat.size() * 9 / 10], lat.front(), lat.size());
    Report("latency measured", !lat.empty());
  }

  // 9. Destroy, then a second helper on the same mailbox works (registration was released by destroy).
  ops->destroy(h);
  mb.Reset();
  h = nullptr;
  st = pl.api->create_expert_helper(&cfg, &h, &ops);
  Report("destroy unregisters the mailbox (re-create on the same pages)", st == GUFO_CUDA_OK, st == GUFO_CUDA_OK ? "" : pl.api->get_last_error());
  if (st == GUFO_CUDA_OK) {
    run_pass(1, 0, L, Pick::kRandom, "re-created helper", false);
    ops->destroy(h);
  }
  pl.api->shutdown();
  std::printf("%s (%d failure(s))\n", g_failures == 0 ? "ALL PASS" : "FAILED", g_failures);
  (void)argc; (void)argv;
  return g_failures == 0 ? 0 : 1;
}
