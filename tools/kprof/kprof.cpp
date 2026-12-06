// LD_PRELOAD kernel timer: wraps hipLaunchKernel with a pair of HIP events and
// prints, every few seconds, the kernels that took the most GPU time, grouped
// by kernel name and grid. Catches every launch made with <<<>>> or
// hipLaunchKernelGGL without touching the engine. Use with GUFO_NO_GRAPHS=1
// (events inside a graph capture do not time anything) and read shares and
// per-launch times: the event pairs add a little to every launch.
//
//   g++ -O2 -shared -fPIC -D__HIP_PLATFORM_AMD__ -I/usr/include kprof.cpp -o libkprof.so -lamdhip64 -ldl
//   LD_PRELOAD=libkprof.so GUFO_NO_GRAPHS=1 gufo bench ...
// KPROF_SECONDS sets the print interval (default 6); KPROF_TOP the rows (40).
#include <cxxabi.h>
#include <dlfcn.h>
#include <hip/hip_runtime_api.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <deque>
#include <map>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

extern "C" void kprof_print_api();
extern "C" void kprof_mark(const char* tag, double extra);
extern "C" void kprof_dump_timeline();
namespace {
struct Pending {
  hipEvent_t begin, end;
  int key;
};
struct Stat {
  unsigned long long calls = 0;
  double ms = 0;
};
std::mutex mu;
std::deque<Pending> pending;
std::vector<hipEvent_t> pool;
std::map<std::string, int> ids;
std::vector<std::string> names;
std::vector<Stat> stats;
std::unordered_map<const void*, std::string> demangled;
double total_ms = 0;
double host_launch_us = 0;
unsigned long long host_launches = 0;

hipEvent_t Acquire() {
  if (!pool.empty()) {
    auto e = pool.back();
    pool.pop_back();
    return e;
  }
  hipEvent_t e = nullptr;
  hipEventCreate(&e);
  return e;
}
int Intern(const std::string& k) {
  auto [it, ins] = ids.emplace(k, static_cast<int>(names.size()));
  if (ins) {
    names.push_back(k);
    stats.emplace_back();
  }
  return it->second;
}
std::string NameOf(const void* f, hipStream_t s) {
  auto it = demangled.find(f);
  if (it != demangled.end())
    return it->second;
  const char* raw = hipKernelNameRefByPtr(f, s);
  std::string out = raw ? raw : "?";
  int st = 0;
  char* d = abi::__cxa_demangle(raw ? raw : "", nullptr, nullptr, &st);
  if (d && st == 0)
    out = d;
  free(d);
  if (out.size() > 150)
    out = out.substr(0, 150) + "...";
  demangled[f] = out;
  return out;
}
void Drain() {  // mu held
  while (!pending.empty()) {
    auto& p = pending.front();
    if (hipEventQuery(p.end) != hipSuccess)
      break;
    float ms = 0;
    if (hipEventElapsedTime(&ms, p.begin, p.end) == hipSuccess) {
      stats[p.key].calls++;
      stats[p.key].ms += ms;
      total_ms += ms;
    }
    pool.push_back(p.begin);
    pool.push_back(p.end);
    pending.pop_front();
  }
}
void Print() {  // mu held
  { mu.unlock(); kprof_print_api(); kprof_dump_timeline(); mu.lock(); }
  std::vector<int> order(stats.size());
  for (size_t i = 0; i < order.size(); ++i)
    order[i] = static_cast<int>(i);
  std::sort(order.begin(), order.end(),
            [](int a, int b) { return stats[a].ms > stats[b].ms; });
  const char* top = std::getenv("KPROF_TOP");
  const int n = top ? std::atoi(top) : 40;
  std::fprintf(stderr, "[kprof] kernel time in window: %.1f ms; hipGraphLaunch host time %.1f us avg over %llu launches\n", total_ms, host_launches ? host_launch_us / host_launches : 0.0, host_launches);
  host_launch_us = 0; host_launches = 0;
  for (int i = 0; i < n && i < static_cast<int>(order.size()); ++i) {
    const auto& s = stats[order[i]];
    if (s.calls == 0)
      break;
    std::fprintf(stderr, "[kprof] %5.1f%% %9.1f ms %7llu calls %8.1f us  %s\n",
                 100.0 * s.ms / total_ms, s.ms, s.calls,
                 1000.0 * s.ms / static_cast<double>(s.calls),
                 names[order[i]].c_str());
  }
  for (auto& s : stats)
    s = Stat{};
  total_ms = 0;
}
void Reporter() {
  const char* sec = std::getenv("KPROF_SECONDS");
  const int period = sec ? std::atoi(sec) : 6;
  for (;;) {
    std::this_thread::sleep_for(std::chrono::seconds(period));
    std::lock_guard lock(mu);
    Drain();
    if (total_ms > 0 || std::getenv("KPROF_NOEVENTS"))
      Print();
  }
}
}  // namespace

extern "C" hipError_t hipLaunchKernel(const void* f, dim3 grid, dim3 block,
                                      void** args, size_t shmem,
                                      hipStream_t stream) {
  using Fn = hipError_t (*)(const void*, dim3, dim3, void**, size_t,
                            hipStream_t);
  static Fn real = reinterpret_cast<Fn>(dlsym(RTLD_NEXT, "hipLaunchKernel"));
  static std::once_flag started;
  std::call_once(started, [] { std::thread(Reporter).detach(); });
  static const bool noev = std::getenv("KPROF_NOEVENTS") != nullptr;
  // KPROF_SKIP=substr[@gridx],substr...: do not launch matching kernels (also
  // while a graph is captured), to measure what a kernel family really costs.
  static const std::vector<std::string> skips = [] {
    std::vector<std::string> v;
    if (const char* e = std::getenv("KPROF_SKIP")) {
      std::string s(e), cur;
      for (char c : s + ",") {
        if (c == ',') { if (!cur.empty()) v.push_back(cur); cur.clear(); }
        else cur += c;
      }
    }
    return v;
  }();
  if (!skips.empty()) {
    std::string n;
    { std::lock_guard lock(mu); n = NameOf(f, stream); }
    for (const auto& k : skips) {
      auto at = k.find('@');
      if (n.find(k.substr(0, at)) == std::string::npos) continue;
      if (at != std::string::npos && grid.x != std::stoul(k.substr(at + 1))) continue;
      return hipSuccess;
    }
  }
  // KPROF_DUP=substr[@gridx],...: launch matching (idempotent) kernels twice;
  // the tg drop is their true marginal cost, with valid data.
  static const std::vector<std::string> dups = [] {
    std::vector<std::string> v;
    if (const char* e = std::getenv("KPROF_DUP")) {
      std::string cur;
      for (char c : std::string(e) + ",") {
        if (c == ',') { if (!cur.empty()) v.push_back(cur); cur.clear(); }
        else cur += c;
      }
    }
    return v;
  }();
  if (!dups.empty()) {
    std::string n;
    { std::lock_guard lock(mu); n = NameOf(f, stream); }
    for (const auto& k : dups) {
      auto at = k.find('@');
      if (n.find(k.substr(0, at)) == std::string::npos) continue;
      if (at != std::string::npos && grid.x != std::stoul(k.substr(at + 1))) continue;
      real(f, grid, block, args, shmem, stream);
      break;
    }
  }
  if (noev) {
    kprof_mark("hipLaunchKernel(eager)", 0);
    return real(f, grid, block, args, shmem, stream);
  }
  hipStreamCaptureStatus cap = hipStreamCaptureStatusNone;
  hipStreamIsCapturing(stream, &cap);
  if (cap != hipStreamCaptureStatusNone)
    return real(f, grid, block, args, shmem, stream);
  hipEvent_t b, e;
  int key;
  {
    std::lock_guard lock(mu);
    b = Acquire();
    e = Acquire();
    char dims[96];
    std::snprintf(dims, sizeof dims, "  grid=%ux%ux%u block=%u", grid.x, grid.y,
                  grid.z, block.x);
    key = Intern(NameOf(f, stream) + dims);
    if (pending.size() > 200000)
      Drain();
  }
  kprof_mark("hipLaunchKernel(eager)", 0);
  hipEventRecord(b, stream);
  hipError_t r = real(f, grid, block, args, shmem, stream);
  hipEventRecord(e, stream);
  std::lock_guard lock(mu);
  pending.push_back({b, e, key});
  return r;
}

extern "C" hipError_t hipGraphLaunch(hipGraphExec_t exec, hipStream_t stream) {
  using Fn = hipError_t (*)(hipGraphExec_t, hipStream_t);
  static Fn real = reinterpret_cast<Fn>(dlsym(RTLD_NEXT, "hipGraphLaunch"));
  static std::once_flag started;
  std::call_once(started, [] { std::thread(Reporter).detach(); });
  static const bool noev = std::getenv("KPROF_NOEVENTS") != nullptr;
  if (noev) {
    kprof_mark("hipGraphLaunch", 0);
    return real(exec, stream);
  }
  hipEvent_t b, e;
  int key;
  {
    std::lock_guard lock(mu);
    b = Acquire();
    e = Acquire();
    char name[64];
    std::snprintf(name, sizeof name, "[graph %p]", static_cast<void*>(exec));
    key = Intern(name);
  }
  kprof_mark("hipGraphLaunch", 0);
  const auto t0 = std::chrono::steady_clock::now();
  hipEventRecord(b, stream);
  hipError_t r = real(exec, stream);
  hipEventRecord(e, stream);
  const double host_us =
      std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count();
  std::lock_guard lock(mu);
  pending.push_back({b, e, key});
  host_launch_us += host_us;
  host_launches++;
  return r;
}

// Host-side time in the synchronising / copying calls, reported with the table.
namespace {
struct ApiStat { double us = 0; unsigned long long n = 0; };
std::map<std::string, ApiStat> api;
struct ApiTimer {
  const char* name; std::chrono::steady_clock::time_point t0 = std::chrono::steady_clock::now();
  explicit ApiTimer(const char* n) : name(n) {}
  ~ApiTimer() {
    const double us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count();
    std::lock_guard lock(mu);
    auto& a = api[name]; a.us += us; a.n++;
  }
};
}
#define WRAP(RET, NAME, PARAMS, ARGS)                                         \
  extern "C" RET NAME PARAMS {                                                \
    using Fn = RET(*) PARAMS;                                                 \
    static Fn real = reinterpret_cast<Fn>(dlsym(RTLD_NEXT, #NAME));           \
    ApiTimer t(#NAME);                                                        \
    kprof_mark(#NAME " begin", 0);                                            \
    auto r_ = real ARGS;                                                      \
    kprof_mark(#NAME " end", 0);                                              \
    return r_;                                                                \
  }
WRAP(hipError_t, hipStreamSynchronize, (hipStream_t s), (s))
WRAP(hipError_t, hipDeviceSynchronize, (), ())
WRAP(hipError_t, hipEventSynchronize, (hipEvent_t e), (e))
WRAP(hipError_t, hipMemcpy, (void* d, const void* s, size_t n, hipMemcpyKind k), (d, s, n, k))
WRAP(hipError_t, hipMemcpyAsync, (void* d, const void* s, size_t n, hipMemcpyKind k, hipStream_t st), (d, s, n, k, st))
WRAP(hipError_t, hipMemcpyWithStream, (void* d, const void* s, size_t n, hipMemcpyKind k, hipStream_t st), (d, s, n, k, st))
WRAP(hipError_t, hipMemsetAsync, (void* d, int v, size_t n, hipStream_t st), (d, v, n, st))
WRAP(hipError_t, hipStreamWaitEvent, (hipStream_t s, hipEvent_t e, unsigned f), (s, e, f))
extern "C" void kprof_print_api() {
  std::lock_guard lock(mu);
  for (auto& [k, a] : api)
    if (a.n) std::fprintf(stderr, "[kprof-api] %-24s %8llu calls %10.1f ms total %8.1f us avg\n", k.c_str(), a.n, a.us / 1000, a.us / a.n);
  api.clear();
}

namespace {
struct Mark { double t_us; const char* tag; double extra; };
std::vector<Mark> ring(4096);
std::atomic<unsigned long> ring_n{0};
const auto t_origin = std::chrono::steady_clock::now();
}
extern "C" void kprof_mark(const char* tag, double extra) {
  const double t = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t_origin).count();
  ring[ring_n.fetch_add(1) % ring.size()] = {t, tag, extra};
}
extern "C" void kprof_dump_timeline() {
  if (!std::getenv("KPROF_TIMELINE")) return;
  const unsigned long n = ring_n.load();
  const unsigned long count = std::min<unsigned long>(n, 90);
  std::fprintf(stderr, "[kprof-timeline] last %lu marks (us since previous)\n", count);
  double prev = 0;
  for (unsigned long i = n - count; i < n; ++i) {
    const auto& m = ring[i % ring.size()];
    std::fprintf(stderr, "[kprof-timeline] +%8.1f %-28s %.1f\n", prev ? m.t_us - prev : 0.0, m.tag, m.extra);
    prev = m.t_us;
  }
}

// KPROF_ALLOC=1: log every allocation of 256 KiB or more, with its kind.
static bool AllocLog() { static const bool on = std::getenv("KPROF_ALLOC") != nullptr; return on; }
extern "C" hipError_t hipHostMalloc(void** p, size_t n, unsigned flags) {
  using Fn = hipError_t (*)(void**, size_t, unsigned);
  static Fn real = reinterpret_cast<Fn>(dlsym(RTLD_NEXT, "hipHostMalloc"));
  if (AllocLog() && n >= (256u << 10)) std::fprintf(stderr, "[kprof-alloc] hipHostMalloc %zu KiB flags=0x%x\n", n >> 10, flags);
  return real(p, n, flags);
}
extern "C" hipError_t hipMalloc(void** p, size_t n) {
  using Fn = hipError_t (*)(void**, size_t);
  static Fn real = reinterpret_cast<Fn>(dlsym(RTLD_NEXT, "hipMalloc"));
  if (AllocLog() && n >= (256u << 10)) std::fprintf(stderr, "[kprof-alloc] hipMalloc %zu KiB\n", n >> 10);
  return real(p, n);
}
extern "C" hipError_t hipMallocManaged(void** p, size_t n, unsigned flags) {
  using Fn = hipError_t (*)(void**, size_t, unsigned);
  static Fn real = reinterpret_cast<Fn>(dlsym(RTLD_NEXT, "hipMallocManaged"));
  if (AllocLog() && n >= (256u << 10)) std::fprintf(stderr, "[kprof-alloc] hipMallocManaged %zu KiB\n", n >> 10);
  return real(p, n, flags);
}
extern "C" hipError_t hipExtMallocWithFlags(void** p, size_t n, unsigned flags) {
  using Fn = hipError_t (*)(void**, size_t, unsigned);
  static Fn real = reinterpret_cast<Fn>(dlsym(RTLD_NEXT, "hipExtMallocWithFlags"));
  if (AllocLog() && n >= (256u << 10)) std::fprintf(stderr, "[kprof-alloc] hipExtMallocWithFlags %zu KiB flags=0x%x\n", n >> 10, flags);
  return real(p, n, flags);
}
extern "C" hipError_t hipHostRegister(void* p, size_t n, unsigned flags) {
  using Fn = hipError_t (*)(void*, size_t, unsigned);
  static Fn real = reinterpret_cast<Fn>(dlsym(RTLD_NEXT, "hipHostRegister"));
  if (AllocLog() && n >= (256u << 10)) std::fprintf(stderr, "[kprof-alloc] hipHostRegister %zu KiB flags=0x%x\n", n >> 10, flags);
  return real(p, n, flags);
}
