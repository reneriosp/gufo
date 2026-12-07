// CUDA expert helper: the helper-device role of the expert split (Flash-Next hot experts on an RTX 50 series card).
// Mirrors src/families/qwen/qwen4exp_engine/rocm/expert_helper{.cpp,.hip.cpp} and expert_helper_kernels.hpp, coded
// against docs/internal/expert-mailbox-protocol.md. Decode route only (rows 1..64); wide route and rebalance are
// UNSUPPORTED_SHAPE. Compiled into libgufo_cuda.so with the HIP->CUDA shim (src/runtime/cuda_compat) because the
// quantized GEMV tier (qwen4exp_mmq_cuda_*) is the shared HIP source. Nothing here is exported or throws.
#include <hip/hip_runtime.h>  // the CUDA shim (also pulls in cuda_runtime.h)

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <map>
#include <string>
#include <tuple>
#include <vector>

#include "gufo/cuda_plugin_abi.h"
#include "qwen4exp_mmq_cuda.h"
#include "src/families/qwen/qwen4exp_engine/rocm/kernels.hpp"
#include "src/families/qwen/qwen4exp_engine/rocm/expert_mailbox_layout.hpp"
#include "src/runtime/cuda/memory_plan.hpp"
#include "src/runtime/cuda/plugin/expert_helper.hpp"
#include "src/runtime/cuda/plugin/plugin_util.hpp"

namespace layout_ns = gufo::models::qwen4exp::rocm;
namespace gui = gufo::cuda;
namespace rk = gufo::models::qwen4exp::rocm;

namespace gufo::cuda::plugin_internal {
namespace {

constexpr uint32_t kThreads = 256;
constexpr uint32_t kExchangeBlocks = 8;
constexpr uint32_t kMaxRows = 64;
constexpr uint32_t kNarrowRows = 8;  // IExpertHelperExchange::kNarrowRows: above it only Q4_K gate/up layers are served
constexpr size_t kLine = layout_ns::kMailboxLine;
constexpr int kQ4K = 12, kQ5K = 13, kQ8_0 = 8, kQ5_1 = 7;

// ------------------------------------------------------------------------------------------------ device code

__device__ __forceinline__ uint32_t LoadAcquire(const uint32_t* p) {
  return __hip_atomic_load(p, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM);
}
__device__ __forceinline__ void AddRelease(uint32_t* p) {
  __hip_atomic_fetch_add(p, 1U, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
}
// Payload loads from the mailbox bypass the L1 (the lines of an earlier pass must never be served).
__device__ __forceinline__ float LoadMailboxF(const float* p) { return __ldcv(p); }
__device__ __forceinline__ int32_t LoadMailboxI(const int32_t* p) { return __ldcv(p); }

// Records the first layer whose wait timed out.
__device__ __forceinline__ void RaiseFault(uint32_t* fault, uint32_t layer) {
  uint32_t expected = 0;
  __hip_atomic_compare_exchange_strong(fault, &expected, layer + 1, __ATOMIC_RELAXED, __ATOMIC_RELAXED,
                                       __HIP_MEMORY_SCOPE_SYSTEM);
}

// Spins until ready() or the timeout (globaltimer ns); false on a timeout, or at once when an earlier wait in this
// pass already timed out (fault word set).
template <typename Ready>
__device__ bool Spin(Ready ready, const uint32_t* fault, uint64_t timeout_ticks) {
  const uint64_t start = wall_clock64();
  while (!ready()) {
    if (wall_clock64() - start > timeout_ticks ||
        __hip_atomic_load(fault, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM) != 0)
      return false;
    __nanosleep(40);
  }
  return true;
}

// Waits for a request, then loads rows, routing (ids mapped to local hot indices, -1 if not held) and weights.
__global__ void BeginKernel(const float* mailbox, const uint32_t* requests, const uint32_t* answers, uint32_t* fault,
                            const int32_t* map, float* x, int32_t* ids_hot, float* weights, uint32_t layer, uint32_t n,
                            uint32_t hidden, uint32_t used, uint32_t experts, uint64_t timeout_ticks) {
  __shared__ bool ok;
  if (threadIdx.x == 0) {
    const uint32_t target = LoadAcquire(answers) + 1;
    ok = Spin([&] { return static_cast<int32_t>(LoadAcquire(requests) - target) >= 0; }, fault, timeout_ticks);
    if (!ok) RaiseFault(fault, layer);
  }
  __syncthreads();
  const uint32_t t0 = blockIdx.x * blockDim.x + threadIdx.x;
  const uint32_t stride = gridDim.x * blockDim.x;
  const float* mx = mailbox;
  const auto* mids = reinterpret_cast<const int32_t*>(mx + size_t{n} * hidden);
  const auto* mw = reinterpret_cast<const float*>(mids + size_t{n} * used);
  for (uint32_t i = t0; i < n * hidden; i += stride) x[i] = ok ? LoadMailboxF(mx + i) : 0.0F;
  for (uint32_t i = t0; i < n * used; i += stride) {
    int32_t local = -1;
    if (ok) {
      const int32_t e = LoadMailboxI(mids + i);
      if (e >= 0 && static_cast<uint32_t>(e) < experts) local = map[e];
    }
    ids_hot[i] = local;
    weights[i] = ok ? LoadMailboxF(mw + i) : 0.0F;
  }
}

// partial[t] = sum over slots (order 0..used-1, fp32) of weight * expert row; the last block raises `answers`.
__global__ void FinishKernel(const float* expert_out, const float* weights, const int32_t* ids_hot, float* partial,
                             uint32_t* answers, uint32_t* arrived, uint32_t n, uint32_t hidden, uint32_t used) {
  const uint32_t total = n * hidden;
  for (uint32_t i = blockIdx.x * blockDim.x + threadIdx.x; i < total; i += gridDim.x * blockDim.x) {
    const uint32_t t = i / hidden;
    const uint32_t c = i % hidden;
    float acc = 0.0F;
    for (uint32_t s = 0; s < used; ++s)
      if (ids_hot[t * used + s] >= 0) acc += weights[t * used + s] * expert_out[(size_t{t} * used + s) * hidden + c];
    partial[i] = acc;
  }
  __threadfence_system();
  __syncthreads();
  if (threadIdx.x == 0) {
    const uint32_t before = atomicAdd(arrived, 1U);
    if (before == gridDim.x - 1) {
      *arrived = 0;
      __threadfence();
      AddRelease(answers);
    }
  }
}

// ---- wide (prefill) route: F16 rows, one layer per launch_wide -------------------------------------

__global__ void WaitRequestKernel(const uint32_t* requests, const uint32_t* answers, uint32_t* fault, uint32_t layer,
                                  uint64_t timeout_ticks) {
  const uint32_t target = LoadAcquire(answers) + 1;
  if (!Spin([&] { return static_cast<int32_t>(LoadAcquire(requests) - target) >= 0; }, fault, timeout_ticks))
    RaiseFault(fault, layer);
}

// Rows and routing from the wide mailbox: ids become local hot indices (-1 if not held); zeros after a fault.
__global__ void LoadWideKernel(const void* mailbox, const int32_t* map, const uint32_t* fault, __half* x_half,
                               int32_t* ids_hot, float* weights, uint32_t n, uint32_t hidden, uint32_t used,
                               uint32_t experts) {
  const bool ok = __hip_atomic_load(fault, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM) == 0;
  const size_t x_bytes = size_t{n} * hidden * 2;
  const auto* mx = static_cast<const uint4*>(mailbox);
  const auto* mids = reinterpret_cast<const int32_t*>(static_cast<const char*>(mailbox) + x_bytes);
  const auto* mw = reinterpret_cast<const float*>(mids + size_t{n} * used);
  const size_t t0 = size_t{blockIdx.x} * blockDim.x + threadIdx.x;
  const size_t stride = size_t{gridDim.x} * blockDim.x;
  auto* dst = reinterpret_cast<uint4*>(x_half);
  for (size_t i = t0; i < x_bytes / sizeof(uint4); i += stride) dst[i] = ok ? __ldcv(mx + i) : make_uint4(0, 0, 0, 0);
  for (size_t i = t0; i < size_t{n} * used; i += stride) {
    int32_t local = -1;
    if (ok) {
      const int32_t e = LoadMailboxI(mids + i);
      if (e >= 0 && static_cast<uint32_t>(e) < experts) local = map[e];
    }
    ids_hot[i] = local;
    weights[i] = ok && local >= 0 ? LoadMailboxF(mw + i) : 0.0F;
  }
}

// After the DMA copies of the mailbox: the same mapping as LoadWideKernel, in place on the card.
__global__ void MapWideKernel(const int32_t* map, const uint32_t* fault, int32_t* ids, float* weights, uint32_t count,
                              uint32_t experts) {
  const bool ok = __hip_atomic_load(fault, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM) == 0;
  for (uint32_t i = blockIdx.x * blockDim.x + threadIdx.x; i < count; i += gridDim.x * blockDim.x) {
    const int32_t e = ids[i];
    const int32_t local = ok && e >= 0 && static_cast<uint32_t>(e) < experts ? map[e] : -1;
    ids[i] = local;
    if (local < 0) weights[i] = 0.0F;
  }
}

__global__ void AnswerKernel(uint32_t* answers) {
  __threadfence_system();
  AddRelease(answers);
}

// ------------------------------------------------------------------------------------------------ host code

struct TypeInfo {
  uint32_t qk;
  uint32_t bytes;
};
bool InfoOf(uint32_t type, TypeInfo* out) {
  switch (type) {
    case kQ4K: *out = {256, 144}; return true;
    case kQ5K: *out = {256, 176}; return true;
    case kQ8_0: *out = {32, 34}; return true;
    case kQ5_1: *out = {32, 24}; return true;
    default: return false;
  }
}

gufo_cuda_status StatusOf(cudaError_t e) {
  switch (e) {
    case cudaSuccess: return GUFO_CUDA_OK;
    case cudaErrorMemoryAllocation: return GUFO_CUDA_OUT_OF_MEMORY;
    case cudaErrorECCUncorrectable:
    case cudaErrorHardwareStackError:
    case cudaErrorIllegalInstruction:
    case cudaErrorMisalignedAddress:
    case cudaErrorIllegalAddress:
    case cudaErrorLaunchFailure:
    case cudaErrorUnknown:
      return GUFO_CUDA_DEVICE_LOST;
    case cudaErrorLaunchTimeout: return GUFO_CUDA_TIMEOUT;
    case cudaErrorInvalidValue: return GUFO_CUDA_INVALID_ARGUMENT;
    case cudaErrorNoKernelImageForDevice: return GUFO_CUDA_UNSUPPORTED_SHAPE;
    default: return GUFO_CUDA_INTERNAL;
  }
}

struct DeviceScope {
  int previous = -1;
  bool restore = false;
  cudaError_t status = cudaSuccess;
  explicit DeviceScope(int device) {
    if (cudaGetDevice(&previous) == cudaSuccess) restore = previous != device;
    status = cudaSetDevice(device);
  }
  ~DeviceScope() {
    if (restore) (void)cudaSetDevice(previous);
  }
  DeviceScope(const DeviceScope&) = delete;
  DeviceScope& operator=(const DeviceScope&) = delete;
};

struct LayerData {
  bool served = false;    // has experts in a format the kernels read
  bool wide_ok = false;   // Q4_K gate/up: the only layers that take more than kNarrowRows rows
  uint32_t gate_type = 0, down_type = 0;
  uint32_t nhot = 0;      // hot experts actually present (hot_ids >= 0)
  void* w[3] = {nullptr, nullptr, nullptr};  // gate, up, down: [nhot][slab] on the device
  size_t slab[3] = {0, 0, 0};
};

}  // namespace
}  // namespace gufo::cuda::plugin_internal

using gufo::cuda::plugin_internal::LayerData;

struct gufo_cuda_expert_helper {
  int device = 0;
  uint32_t layers = 0, experts = 0, used = 0, hidden = 0, ff = 0, hot = 0;
  uint64_t timeout_ticks = 4000000000ULL;
  layout_ns::ExpertMailboxLayout lay;
  void* mailbox_host = nullptr;
  bool registered = false;
  char* mailbox_dev = nullptr;
  std::vector<LayerData> layer;
  int32_t* map_dev = nullptr;  // [layers][experts] -> local hot index or -1
  float *x = nullptr, *w = nullptr, *gate_e = nullptr, *down_e = nullptr;
  int32_t* ids_hot = nullptr;
  uint32_t* arrived = nullptr;
  std::vector<void*> allocations;
  cudaStream_t stream = nullptr;
  bool use_graphs = false;
  std::map<std::tuple<uint32_t, uint32_t, uint32_t>, cudaGraphExec_t> graphs;
  uint64_t bytes = 0;
  char* arena = nullptr;  // ONE device region: fixed buffers, then the hot experts
  size_t arena_size = 0, arena_used = 0;
  uint64_t free_at_start = 0;
  uint64_t launched = 0;
  uint64_t passes = 0;
  bool poisoned = false;
  std::string error;

  gufo_cuda_status Fail(gufo_cuda_status s, const std::string& what) {
    error = what;
    return s;
  }
  gufo_cuda_status FailCuda(cudaError_t e, const char* what) {
    const gufo_cuda_status s = gufo::cuda::plugin_internal::StatusOf(e);
    if (s == GUFO_CUDA_DEVICE_LOST) poisoned = true;
    return Fail(s, std::string(what) + ": " + cudaGetErrorName(e) + " (" + cudaGetErrorString(e) + ")");
  }

  // Wide route (EnableWide).
  uint32_t wide_rows = 0;
  uint32_t wide_ring = 0;
  size_t wide_tile_cap = 0;
  void* wide_host = nullptr;
  bool wide_registered = false;
  const char* wide_in = nullptr;          // device view of the wide mailbox
  layout_ns::ExpertWideLayout wide_lay;
  __half *wx = nullptr, *wup = nullptr, *wdown = nullptr;
  float *ww = nullptr, *wpartial = nullptr, *wzeros = nullptr, *wzero_gate = nullptr;
  int32_t *wids = nullptr, *wbounds = nullptr, *wcursors = nullptr, *wrows_token = nullptr, *wrows_slot = nullptr,
          *wtiles = nullptr;
  uint32_t* wcounts = nullptr;
  gufo_cuda_status EnableWide(uint32_t rows, void* mailbox, uint64_t mailbox_bytes);
  gufo_cuda_status LaunchWide(uint32_t layer, uint32_t n);

  bool Serves(uint32_t l, uint32_t n) const {
    return l < layers && layer[l].served && (n <= gufo::cuda::plugin_internal::kNarrowRows || layer[l].wide_ok);
  }

  // Enqueues one pass over layers [lo,hi) on the helper stream.
  gufo_cuda_status Body(uint32_t n, uint32_t lo, uint32_t hi);
  gufo_cuda_status Launch(uint32_t n, uint32_t lo, uint32_t hi);
  gufo_cuda_status Sync();
  void Destroy();
};

gufo_cuda_status gufo_cuda_expert_helper::Body(uint32_t n, uint32_t lo, uint32_t hi) {
  using namespace gufo::cuda::plugin_internal;
  auto* base = mailbox_dev;
  auto* fault = reinterpret_cast<uint32_t*>(base + lay.fault_offset);
  const int ids_n = static_cast<int>(std::max(hot, used));
  for (uint32_t l = lo; l < hi; ++l) {
    if (!Serves(l, n)) continue;
    auto* requests = reinterpret_cast<uint32_t*>(base + lay.RequestsOffset(l));
    auto* answers = reinterpret_cast<uint32_t*>(base + lay.AnswersOffset(l));
    const auto* rows = reinterpret_cast<const float*>(base + lay.RowsOffset(l));
    auto* partial = reinterpret_cast<float*>(base + lay.PartialOffset(l));
    BeginKernel<<<kExchangeBlocks, kThreads, 0, stream>>>(rows, requests, answers, fault,
                                                          map_dev + size_t{l} * experts, x, ids_hot, w, l, n, hidden,
                                                          used, experts, timeout_ticks);
    const LayerData& d = layer[l];
    if (d.nhot != 0) {
      if (qwen4exp_mmq_moe_gated_vec(static_cast<int>(d.gate_type), d.w[0], d.w[1], x, ids_hot, gate_e,
                                     static_cast<int>(ff), static_cast<int>(hidden), static_cast<int>(n), ids_n,
                                     static_cast<int>(used), stream) != 0 ||
          qwen4exp_mmq_moe_vec(static_cast<int>(d.down_type), d.w[2], gate_e, ids_hot, down_e,
                               static_cast<int>(hidden), static_cast<int>(ff), static_cast<int>(n * used), ids_n, 1,
                               stream, nullptr, nullptr) != 0)
        return Fail(GUFO_CUDA_INTERNAL, "expert GEMV kernels failed at layer " + std::to_string(l));
    }
    FinishKernel<<<kExchangeBlocks, kThreads, 0, stream>>>(down_e, w, ids_hot, partial, answers, arrived, n, hidden,
                                                           used);
  }
  const cudaError_t e = cudaGetLastError();
  if (e != cudaSuccess) return FailCuda(e, "helper kernel launch");
  return GUFO_CUDA_OK;
}

gufo_cuda_status gufo_cuda_expert_helper::Launch(uint32_t n, uint32_t lo, uint32_t hi) {
  using namespace gufo::cuda::plugin_internal;
  if (poisoned) return Fail(GUFO_CUDA_DEVICE_LOST, "helper poisoned by an earlier CUDA failure: " + error);
  if (n == 0 || n > kMaxRows || hi > layers || lo >= hi)
    return Fail(GUFO_CUDA_UNSUPPORTED_SHAPE, "pass shape (n=" + std::to_string(n) + ", layers [" + std::to_string(lo) +
                                                 "," + std::to_string(hi) + ")) outside the helper's limits");
  gufo::cuda::plugin_internal::DeviceScope scope(device);
  if (scope.status != cudaSuccess) return FailCuda(scope.status, "cudaSetDevice");
  if (!use_graphs) {
    if (const auto s = Body(n, lo, hi); s != GUFO_CUDA_OK) return s;
    ++launched;
    return GUFO_CUDA_OK;
  }
  const auto key = std::make_tuple(n, lo, hi);
  auto it = graphs.find(key);
  if (it == graphs.end()) {
    cudaGraph_t captured = nullptr;
    if (const auto e = cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal); e != cudaSuccess)
      return FailCuda(e, "cudaStreamBeginCapture");
    const gufo_cuda_status body = Body(n, lo, hi);
    const cudaError_t end = cudaStreamEndCapture(stream, &captured);
    if (body != GUFO_CUDA_OK || end != cudaSuccess) {
      if (captured != nullptr) (void)cudaGraphDestroy(captured);
      return body != GUFO_CUDA_OK ? body : FailCuda(end, "cudaStreamEndCapture");
    }
    cudaGraphExec_t exec = nullptr;
    const cudaError_t inst = cudaGraphInstantiate(&exec, captured, 0);
    (void)cudaGraphDestroy(captured);
    if (inst != cudaSuccess) return FailCuda(inst, "cudaGraphInstantiate");
    it = graphs.emplace(key, exec).first;
  }
  if (const auto e = cudaGraphLaunch(it->second, stream); e != cudaSuccess) return FailCuda(e, "cudaGraphLaunch");
  ++launched;
  return GUFO_CUDA_OK;
}

gufo_cuda_status gufo_cuda_expert_helper::EnableWide(uint32_t rows, void* mailbox, uint64_t mailbox_bytes) {
  if (wide_rows != 0) return Fail(GUFO_CUDA_INVALID_ARGUMENT, "enable_wide called twice");
  wide_lay = layout_ns::ExpertWideLayout::Compute(rows, used, hidden, hot);
  if (rows == 0 || mailbox == nullptr || mailbox_bytes < wide_lay.total_bytes)
    return Fail(GUFO_CUDA_INVALID_ARGUMENT, "enable_wide: no rows or a wide mailbox that is too small");
  gufo::cuda::plugin_internal::DeviceScope scope(device);
  if (scope.status != cudaSuccess) return FailCuda(scope.status, "cudaSetDevice");
  cudaError_t e = cudaHostRegister(mailbox, mailbox_bytes, cudaHostRegisterMapped | cudaHostRegisterPortable);
  if (e != cudaSuccess) return FailCuda(e, "cudaHostRegister(wide mailbox)");
  wide_host = mailbox;
  wide_registered = true;
  void* dev = nullptr;
  if ((e = cudaHostGetDevicePointer(&dev, mailbox, 0)) != cudaSuccess) return FailCuda(e, "wide mailbox device pointer");
  wide_in = static_cast<const char*>(dev);
  const size_t slots = size_t{rows} * used;
  const size_t bytes_wanted = gui::ExpertHelperWideBytes(rows, used, hidden, ff, hot);
  char* region = nullptr;
  if ((e = cudaMalloc(reinterpret_cast<void**>(&region), bytes_wanted)) != cudaSuccess)
    return FailCuda(e, "wide scratch (one region)");
  allocations.push_back(region);
  if ((e = cudaMemset(region, 0, bytes_wanted)) != cudaSuccess) return FailCuda(e, "wide scratch clear");
  size_t at = 0;
  const auto take = [&](auto*& p, size_t bytes_of) {
    p = reinterpret_cast<std::remove_reference_t<decltype(p)>>(region + at);
    at += gui::RegionBuffer(bytes_of);
  };
  const size_t compact = slots + size_t{16} * hot;
  if (rk::RoutedCompactRows(slots, hot) > compact) return Fail(GUFO_CUDA_INTERNAL, "wide row map bound is too small");
  wide_tile_cap = wide_lay.tile_cap;
  take(wx, size_t{rows} * hidden * 2);
  take(ww, slots * 4);
  take(wids, slots * 4);
  take(wcounts, size_t{hot} * 4);
  take(wcursors, size_t{hot} * 4);
  take(wbounds, size_t{hot + 1} * 4);
  take(wrows_token, compact * 4);
  take(wrows_slot, compact * 4);
  take(wtiles, 4 * wide_tile_cap * 4);
  take(wup, slots * ff * 2);
  take(wdown, slots * hidden * 2);
  take(wpartial, size_t{rows} * hidden * 4);
  take(wzeros, size_t{rows} * hidden * 4);
  take(wzero_gate, 64);
  if (at > bytes_wanted)
    return Fail(GUFO_CUDA_INTERNAL, "wide scratch accounting: carved " + std::to_string(at) + " of " + std::to_string(bytes_wanted));
  wide_rows = rows;
  std::fprintf(stderr, "[cuda-plugin] expert helper wide route: %u rows, %.1f MiB scratch\n", rows,
               static_cast<double>(bytes_wanted) / (1 << 20));
  return GUFO_CUDA_OK;
}

gufo_cuda_status gufo_cuda_expert_helper::LaunchWide(uint32_t l, uint32_t n) {
  using namespace gufo::cuda::plugin_internal;
  if (poisoned) return Fail(GUFO_CUDA_DEVICE_LOST, "helper poisoned by an earlier CUDA failure: " + error);
  if (wide_rows == 0 || n == 0 || n > wide_rows || l >= layers || !layer[l].served)
    return Fail(GUFO_CUDA_UNSUPPORTED_SHAPE, "wide pass shape (layer " + std::to_string(l) + ", n=" + std::to_string(n) + ")");
  gufo::cuda::plugin_internal::DeviceScope scope(device);
  if (scope.status != cudaSuccess) return FailCuda(scope.status, "cudaSetDevice");
  const LayerData& d = layer[l];
  // Tile map: 128-row tiles over each local expert's rows, from the counts the main device gathered.
  const auto* counts_host = reinterpret_cast<const uint32_t*>(static_cast<const char*>(wide_host) + wide_lay.counts_offset);
  auto* tiles_host = reinterpret_cast<int32_t*>(static_cast<char*>(wide_host) + wide_lay.tiles_offset) +
                     size_t{wide_ring % 4} * wide_tile_cap;
  int32_t* tiles_dev = wtiles + size_t{wide_ring % 4} * wide_tile_cap;
  ++wide_ring;
  uint32_t n_tiles = 0;
  for (uint32_t j = 0; j < hot; ++j)
    for (uint32_t t = 0; t < (counts_host[j] + 127) / 128; ++t) {
      if (n_tiles >= wide_tile_cap) return Fail(GUFO_CUDA_INTERNAL, "wide tile map overflow");
      tiles_host[n_tiles++] = static_cast<int32_t>(j | (t << 16));
    }
  auto* requests = reinterpret_cast<uint32_t*>(mailbox_dev + lay.RequestsOffset(l));
  auto* answers = reinterpret_cast<uint32_t*>(mailbox_dev + lay.AnswersOffset(l));
  auto* fault = reinterpret_cast<uint32_t*>(mailbox_dev + lay.fault_offset);
  cudaError_t e;
  if (n_tiles != 0 &&
      (e = cudaMemcpyAsync(tiles_dev, tiles_host, size_t{n_tiles} * 4, cudaMemcpyHostToDevice, stream)) != cudaSuccess)
    return FailCuda(e, "wide tile upload");
  WaitRequestKernel<<<1, 1, 0, stream>>>(requests, answers, fault, l, timeout_ticks);
  const uint32_t blocks = static_cast<uint32_t>(
      std::min<size_t>(1024, std::max<size_t>(1, (size_t{n} * hidden / 8 + kThreads - 1) / kThreads)));
  // Rows and routing by the copy engine (kernel loads of host memory are slow over PCIe); GUFO_CUDA_HELPER_DMA=0 is the
  // kernel-load path.
  static const bool dma = [] {
    const char* v = std::getenv("GUFO_CUDA_HELPER_DMA");
    return v == nullptr || std::atoi(v) != 0;
  }();
  if (dma) {
    const char* h = static_cast<const char*>(wide_host);
    const size_t x_bytes = size_t{n} * hidden * 2;
    const size_t slot_bytes = size_t{n} * used * 4;
    if ((e = cudaMemcpyAsync(wx, h, x_bytes, cudaMemcpyHostToDevice, stream)) != cudaSuccess ||
        (e = cudaMemcpyAsync(wids, h + x_bytes, slot_bytes, cudaMemcpyHostToDevice, stream)) != cudaSuccess ||
        (e = cudaMemcpyAsync(ww, h + x_bytes + slot_bytes, slot_bytes, cudaMemcpyHostToDevice, stream)) != cudaSuccess)
      return FailCuda(e, "wide input copy");
    MapWideKernel<<<(n * used + kThreads - 1) / kThreads, kThreads, 0, stream>>>(map_dev + size_t{l} * experts, fault, wids, ww,
                                                                                 n * used, experts);
  } else {
    LoadWideKernel<<<blocks, kThreads, 0, stream>>>(wide_in, map_dev + size_t{l} * experts, fault, wx, wids, ww, n, hidden,
                                                    used, experts);
  }
  if (n_tiles != 0) {
    if ((e = cudaMemsetAsync(wcounts, 0, size_t{hot} * 4, stream)) != cudaSuccess) return FailCuda(e, "wide counts clear");
    rk::ExpertCounts(wids, wcounts, n, hot, used, stream);
    rk::RoutedCompact(wids, wcounts, wbounds, wcursors, wrows_token, wrows_slot, n, used, hot, stream);
    const auto gate_type = d.gate_type == kQ5K ? rk::WeightType::kQ5_K : rk::WeightType::kQ4_K;
    const auto down_type = d.down_type == kQ8_0 ? rk::WeightType::kQ8_0 : rk::WeightType::kQ5_1;
    if (!rk::RoutedGatedF16Gemm(d.w[0], d.w[1], gate_type, wx, tiles_dev, n_tiles, wbounds, wrows_token, wrows_slot, wup,
                                ff, hidden, stream) ||
        !rk::RoutedF16Gemm(d.w[2], down_type, wup, tiles_dev, n_tiles, 128, wbounds, wrows_slot, wrows_slot, nullptr,
                           nullptr, wdown, hidden, ff, stream))
      return Fail(GUFO_CUDA_INTERNAL, "wide expert GEMM failed");
  }
  rk::MoeEpilogueVec4F16(wdown, ww, wzeros, wzero_gate, 0, wpartial, n, used, hidden, stream);
  void* out_host = static_cast<char*>(wide_host) + wide_lay.out_offset;
  if ((e = cudaMemcpyAsync(out_host, wpartial, size_t{n} * hidden * 4, cudaMemcpyDeviceToHost, stream)) != cudaSuccess)
    return FailCuda(e, "wide partial download");
  AnswerKernel<<<1, 1, 0, stream>>>(answers);
  if ((e = cudaGetLastError()) != cudaSuccess) return FailCuda(e, "wide launch");
  ++launched;
  return GUFO_CUDA_OK;
}

gufo_cuda_status gufo_cuda_expert_helper::Sync() {
  if (poisoned) return Fail(GUFO_CUDA_DEVICE_LOST, "helper poisoned by an earlier CUDA failure: " + error);
  gufo::cuda::plugin_internal::DeviceScope scope(device);
  if (scope.status != cudaSuccess) return FailCuda(scope.status, "cudaSetDevice");
  if (const auto e = cudaStreamSynchronize(stream); e != cudaSuccess) return FailCuda(e, "cudaStreamSynchronize");
  return GUFO_CUDA_OK;
}

void gufo_cuda_expert_helper::Destroy() {
  gufo::cuda::plugin_internal::DeviceScope scope(device);
  if (stream != nullptr) {
    (void)cudaStreamSynchronize(stream);  // bounded: a waiting kernel ends at its timeout
    qwen4exp_mmq_release_stream(stream);
  }
  for (auto& g : graphs) (void)cudaGraphExecDestroy(g.second);
  graphs.clear();
  if (registered) (void)cudaHostUnregister(mailbox_host);  // before the host unregisters it from HIP
  registered = false;
  if (wide_registered) (void)cudaHostUnregister(wide_host);
  wide_registered = false;
  for (void* p : allocations) (void)cudaFree(p);
  allocations.clear();
  map_dev = nullptr;  // inside the region freed above
  if (stream != nullptr) (void)cudaStreamDestroy(stream);
  stream = nullptr;
}

namespace gufo::cuda::plugin_internal {
namespace {

using Helper = gufo_cuda_expert_helper;

void OpDestroy(Helper* h) {
  if (h == nullptr) return;
  try {
    h->Destroy();
  } catch (...) {
  }
  delete h;
}
uint32_t OpHot(const Helper* h) { return h->hot; }
uint64_t OpResident(const Helper* h) { return h->bytes; }
uint64_t OpLaunches(const Helper* h) { return h->launched; }
gufo_cuda_status OpLaunch(Helper* h, uint32_t n, uint32_t lo, uint32_t hi) {
  try {
    return h->Launch(n, lo, hi);
  } catch (const std::exception& ex) {
    return h->Fail(GUFO_CUDA_INTERNAL, std::string("exception in expert helper: ") + ex.what());
  } catch (...) {
    return h->Fail(GUFO_CUDA_INTERNAL, "unknown exception in expert helper");
  }
}
gufo_cuda_status OpSync(Helper* h) {
  try {
    return h->Sync();
  } catch (...) {
    return h->Fail(GUFO_CUDA_INTERNAL, "exception in expert helper");
  }
}
void OpNotePass(Helper* h) { ++h->passes; }
gufo_cuda_status OpEnableWide(Helper* h, uint32_t rows, void* mailbox, uint64_t bytes) {
  try {
    return h->EnableWide(rows, mailbox, bytes);
  } catch (...) {
    return h->Fail(GUFO_CUDA_INTERNAL, "exception in expert helper");
  }
}
gufo_cuda_status OpLaunchWide(Helper* h, uint32_t layer, uint32_t n) {
  try {
    return h->LaunchWide(layer, n);
  } catch (...) {
    return h->Fail(GUFO_CUDA_INTERNAL, "exception in expert helper");
  }
}
const char* OpLastError(const Helper* h) { return h->error.c_str(); }

const gufo_cuda_expert_helper_ops kOps = {
    /*size*/ sizeof(gufo_cuda_expert_helper_ops),
    /*destroy*/ &OpDestroy,
    /*hot_per_layer*/ &OpHot,
    /*resident_bytes*/ &OpResident,
    /*launches*/ &OpLaunches,
    /*launch*/ &OpLaunch,
    /*synchronize*/ &OpSync,
    /*note_pass*/ &OpNotePass,
    /*enable_wide*/ &OpEnableWide,
    /*launch_wide*/ &OpLaunchWide,
    /*last_error*/ &OpLastError,
    /*reserved*/ {nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr},
};

// Builds the helper; on failure returns a status and leaves the partial object to the caller to destroy.
gufo_cuda_status Build(Helper* h, const gufo_cuda_expert_helper_config* c) {
  h->device = c->device_index;
  h->layers = c->layers;
  h->experts = c->experts;
  h->used = c->used;
  h->hidden = c->hidden;
  h->ff = c->expert_ff;
  h->hot = c->hot_per_layer;
  h->timeout_ticks = c->timeout_ns != 0 ? c->timeout_ns : 4000000000ULL;  // globaltimer counts ns
  if (const char* g = std::getenv("GUFO_CUDA_HELPER_GRAPHS")) h->use_graphs = std::atoi(g) != 0;

  if (c->layers == 0 || c->experts == 0 || c->used == 0 || c->used > 32 || c->hidden == 0 || c->expert_ff == 0 ||
      c->hot_per_layer == 0 || c->layer == nullptr || c->hot_ids == nullptr || c->mailbox == nullptr)
    return h->Fail(GUFO_CUDA_INVALID_ARGUMENT, "expert helper config: missing or zero field");
  if (c->max_rows == 0 || c->max_rows > kMaxRows)
    return h->Fail(GUFO_CUDA_INVALID_ARGUMENT, "expert helper config: max_rows must be 1..64");
  h->hot = std::min(h->hot, h->experts);
  h->lay = layout_ns::ExpertMailboxLayout::Compute(c->layers, c->experts, c->used, c->hidden, kMaxRows);
  if (c->mailbox_bytes < h->lay.total_bytes)
    return h->Fail(GUFO_CUDA_INVALID_ARGUMENT, "mailbox too small: " + std::to_string(c->mailbox_bytes) + " < " +
                                                   std::to_string(h->lay.total_bytes));
  if (reinterpret_cast<uintptr_t>(c->mailbox) % kLine != 0)
    return h->Fail(GUFO_CUDA_INVALID_ARGUMENT, "mailbox is not 64-byte aligned");

  // Which layers can be served, their slab sizes and hot sets; also the memory they need.
  std::vector<std::vector<int32_t>> hot_sets(c->layers);
  std::vector<int32_t> map(size_t{c->layers} * c->experts, -1);
  h->layer.assign(c->layers, LayerData{});
  uint64_t need = 0;
  uint32_t any = 0;
  for (uint32_t l = 0; l < c->layers; ++l) {
    const gufo_cuda_expert_layer_desc& d = c->layer[l];
    LayerData& L = h->layer[l];
    TypeInfo gi{}, di{};
    if (!d.has_experts || d.gate == nullptr || d.up == nullptr || d.down == nullptr) continue;
    if (!(d.gate_type == kQ4K || d.gate_type == kQ5K) || d.up_type != d.gate_type ||
        !(d.down_type == kQ5_1 || d.down_type == kQ8_0) || !InfoOf(d.gate_type, &gi) || !InfoOf(d.down_type, &di))
      continue;  // like ROCm: the main device keeps these layers
    if (c->hidden % gi.qk != 0 || c->expert_ff % di.qk != 0) continue;
    const uint64_t gate_bytes = uint64_t{c->hidden / gi.qk} * gi.bytes * c->expert_ff;
    const uint64_t down_bytes = uint64_t{c->expert_ff / di.qk} * di.bytes * c->hidden;
    if (d.gate_expert_bytes != gate_bytes || d.up_expert_bytes != gate_bytes || d.down_expert_bytes != down_bytes)
      return h->Fail(GUFO_CUDA_INVALID_ARGUMENT, "layer " + std::to_string(l) + ": expert byte sizes do not match the shape");
    L.served = true;
    L.wide_ok = d.gate_type == kQ4K;
    L.gate_type = d.gate_type;
    L.down_type = d.down_type;
    L.slab[0] = L.slab[1] = gate_bytes;
    L.slab[2] = down_bytes;
    for (uint32_t j = 0; j < c->hot_per_layer; ++j) {
      const int32_t e = c->hot_ids[size_t{l} * c->hot_per_layer + j];
      if (e < 0) continue;
      if (static_cast<uint32_t>(e) >= c->experts)
        return h->Fail(GUFO_CUDA_INVALID_ARGUMENT, "layer " + std::to_string(l) + ": hot expert id out of range");
      if (map[size_t{l} * c->experts + e] >= 0)
        return h->Fail(GUFO_CUDA_INVALID_ARGUMENT, "layer " + std::to_string(l) + ": duplicate hot expert id " + std::to_string(e));
      map[size_t{l} * c->experts + e] = static_cast<int32_t>(hot_sets[l].size());  // compact local index
      hot_sets[l].push_back(e);
    }
    L.nhot = static_cast<uint32_t>(hot_sets[l].size());
    need += 2 * gui::RegionBuffer(uint64_t{L.nhot} * gate_bytes) + gui::RegionBuffer(uint64_t{L.nhot} * down_bytes);
    ++any;
  }
  if (any == 0)
    return h->Fail(GUFO_CUDA_UNSUPPORTED_SHAPE, "no layer has routed experts in a supported format (Q4_K/Q5_K gate+up with Q5_1/Q8_0 down)");
  if (c->weight_budget_bytes != 0 && need > c->weight_budget_bytes)
    return h->Fail(GUFO_CUDA_OUT_OF_MEMORY, "hot experts need " + std::to_string(need) + " bytes, budget is " +
                                                std::to_string(c->weight_budget_bytes));

  DeviceScope scope(h->device);
  if (scope.status != cudaSuccess) return h->FailCuda(scope.status, "cudaSetDevice");
  // Exact plan: one region = fixed buffers + hot experts (each buffer 256-aligned), one block for the quantized tier.
  const uint64_t fixed = gui::ExpertHelperFixedBytes(c->layers, c->experts, c->used, c->hidden, c->expert_ff);
  h->arena_size = static_cast<size_t>(fixed + need);
  const uint64_t planned_total = gui::ExpertHelperTotalBytes(fixed, need);
  {
    size_t free_b = 0, total_b = 0;
    if (cudaMemGetInfo(&free_b, &total_b) != cudaSuccess) return h->Fail(GUFO_CUDA_INTERNAL, "cudaMemGetInfo failed");
    h->free_at_start = free_b;
    if (planned_total > free_b)
      return h->Fail(GUFO_CUDA_OUT_OF_MEMORY, "expert helper: hot experts + buffers need " + std::to_string(planned_total >> 20) +
                                                  " MiB, the device has " + std::to_string(free_b >> 20) + " MiB free");
  }
  if (qwen4exp_mmq_init(h->device) != 0)
    return h->Fail(GUFO_CUDA_INTERNAL, "quantized GEMM initialisation failed on the helper device");

  // Mailbox: register the same pages the main device maps (Mapped|Portable) and get this device's view.
  cudaError_t e = cudaHostRegister(c->mailbox, c->mailbox_bytes, cudaHostRegisterMapped | cudaHostRegisterPortable);
  if (e != cudaSuccess) return h->FailCuda(e, "cudaHostRegister(mailbox)");
  h->mailbox_host = c->mailbox;
  h->registered = true;
  void* dev = nullptr;
  e = cudaHostGetDevicePointer(&dev, c->mailbox, 0);
  if (e != cudaSuccess) return h->FailCuda(e, "cudaHostGetDevicePointer(mailbox)");
  h->mailbox_dev = static_cast<char*>(dev);
  if ((e = cudaStreamCreateWithFlags(&h->stream, cudaStreamNonBlocking)) != cudaSuccess)
    return h->FailCuda(e, "helper stream");
  if (qwen4exp_mmq_reserve_stream(h->device, h->stream, gui::kHelperMmqPoolBytes) != 0)
    return h->Fail(GUFO_CUDA_INTERNAL, "quantized tier scratch block");
  if ((e = cudaMalloc(reinterpret_cast<void**>(&h->arena), h->arena_size)) != cudaSuccess)
    return h->FailCuda(e, "helper memory (one region)");
  h->allocations.push_back(h->arena);

  // Buffers are carved from the region; an overflow is an accounting bug.
  const auto alloc = [&](void** p, size_t bytes, const char* what) -> gufo_cuda_status {
    const size_t take = gui::RegionBuffer(bytes);
    if (h->arena_used + take > h->arena_size)
      return h->Fail(GUFO_CUDA_INTERNAL, std::string("expert helper memory accounting: ") + what + " does not fit the planned region");
    *p = h->arena + h->arena_used;
    h->arena_used += take;
    return GUFO_CUDA_OK;
  };
  const size_t rows_used = size_t{kMaxRows} * c->used;
  void* tmp = nullptr;
  gufo_cuda_status s;
  if ((s = alloc(&tmp, map.size() * 4, "expert map")) != GUFO_CUDA_OK) return s;
  h->map_dev = static_cast<int32_t*>(tmp);
  if ((e = cudaMemcpy(h->map_dev, map.data(), map.size() * 4, cudaMemcpyHostToDevice)) != cudaSuccess)
    return h->FailCuda(e, "expert map upload");
  if ((s = alloc(reinterpret_cast<void**>(&h->x), size_t{kMaxRows} * c->hidden * 4, "helper rows")) != GUFO_CUDA_OK ||
      (s = alloc(reinterpret_cast<void**>(&h->w), rows_used * 4, "helper weights")) != GUFO_CUDA_OK ||
      (s = alloc(reinterpret_cast<void**>(&h->gate_e), rows_used * c->expert_ff * 4, "helper gate output")) != GUFO_CUDA_OK ||
      (s = alloc(reinterpret_cast<void**>(&h->down_e), rows_used * c->hidden * 4, "helper down output")) != GUFO_CUDA_OK ||
      (s = alloc(reinterpret_cast<void**>(&h->ids_hot), rows_used * 4, "helper ids")) != GUFO_CUDA_OK ||
      (s = alloc(reinterpret_cast<void**>(&h->arrived), 64, "helper counter")) != GUFO_CUDA_OK)
    return s;
  if (h->arena_used != fixed) return h->Fail(GUFO_CUDA_INTERNAL, "expert helper memory accounting: fixed buffers took " + std::to_string(h->arena_used) +
                                                                     " bytes, planned " + std::to_string(fixed));
  if ((e = cudaMemset(h->arrived, 0, 64)) != cudaSuccess || (e = cudaMemset(h->x, 0, size_t{kMaxRows} * c->hidden * 4)) != cudaSuccess)
    return h->FailCuda(e, "helper memset");

  // Upload the hot experts through a pinned staging buffer (the source is memory-mapped GGUF: pageable, may fault).
  size_t staging_bytes = size_t{32} << 20;
  for (const LayerData& L : h->layer)
    for (size_t sl : L.slab) staging_bytes = std::max(staging_bytes, sl);
  char* staging = nullptr;
  if ((e = cudaHostAlloc(reinterpret_cast<void**>(&staging), staging_bytes, cudaHostAllocPortable)) != cudaSuccess)
    return h->FailCuda(e, "staging buffer");
  struct StagingFree {
    char* p;
    ~StagingFree() { (void)cudaFreeHost(p); }
  } staging_free{staging};
  for (uint32_t l = 0; l < c->layers; ++l) {
    LayerData& L = h->layer[l];
    if (!L.served || L.nhot == 0) continue;
    const gufo_cuda_expert_layer_desc& d = c->layer[l];
    const void* src[3] = {d.gate, d.up, d.down};
    for (int t = 0; t < 3; ++t) {
      if ((s = alloc(&L.w[t], size_t{L.nhot} * L.slab[t], "hot expert weights")) != GUFO_CUDA_OK) return s;
      h->bytes += uint64_t{L.nhot} * L.slab[t];
      uint32_t j = 0;
      while (j < L.nhot) {
        size_t filled = 0;
        const uint32_t first = j;
        while (j < L.nhot && filled + L.slab[t] <= staging_bytes) {
          std::memcpy(staging + filled, static_cast<const char*>(src[t]) + size_t{static_cast<uint32_t>(hot_sets[l][j])} * L.slab[t],
                      L.slab[t]);
          filled += L.slab[t];
          ++j;
        }
        if ((e = cudaMemcpy(static_cast<char*>(L.w[t]) + size_t{first} * L.slab[t], staging, filled, cudaMemcpyHostToDevice)) != cudaSuccess)
          return h->FailCuda(e, "hot expert upload");
      }
    }
  }

  // Warm up the GEMV scratch arenas for every row count (a graph capture cannot allocate); all slots inactive.
  {
    std::vector<int32_t> none(rows_used, -1);
    if ((e = cudaMemcpy(h->ids_hot, none.data(), rows_used * 4, cudaMemcpyHostToDevice)) != cudaSuccess)
      return h->FailCuda(e, "helper warm-up");
    int first = -1, first_wide = -1;
    for (uint32_t l = 0; l < c->layers; ++l) {
      if (h->layer[l].served && h->layer[l].nhot != 0 && first < 0) first = static_cast<int>(l);
      if (h->layer[l].served && h->layer[l].wide_ok && h->layer[l].nhot != 0 && first_wide < 0) first_wide = static_cast<int>(l);
    }
    const int ids_n = static_cast<int>(std::max(h->hot, h->used));
    for (uint32_t n = 1; first >= 0 && n <= kMaxRows; ++n) {
      if (n > kNarrowRows && first_wide < 0) break;
      const LayerData& L = h->layer[n > kNarrowRows ? first_wide : first];
      if (qwen4exp_mmq_moe_gated_vec(static_cast<int>(L.gate_type), L.w[0], L.w[1], h->x, h->ids_hot, h->gate_e,
                                     static_cast<int>(h->ff), static_cast<int>(h->hidden), static_cast<int>(n), ids_n,
                                     static_cast<int>(h->used), h->stream) != 0 ||
          qwen4exp_mmq_moe_vec(static_cast<int>(L.down_type), L.w[2], h->gate_e, h->ids_hot, h->down_e,
                               static_cast<int>(h->hidden), static_cast<int>(h->ff), static_cast<int>(n * h->used), ids_n, 1,
                               h->stream, nullptr, nullptr) != 0)
        return h->Fail(GUFO_CUDA_INTERNAL, "helper warm-up kernels failed");
    }
    if ((e = cudaStreamSynchronize(h->stream)) != cudaSuccess) return h->FailCuda(e, "helper warm-up sync");
  }
  {
    size_t cap = 0, peak = 0;
    qwen4exp_mmq_scratch_bytes(h->device, h->stream, &cap, &peak);
    if (cap != gui::kHelperMmqPoolBytes || peak > cap)
      std::fprintf(stderr, "[cuda-plugin] WARNING quantized tier scratch of the expert helper: block %zu bytes (planned %llu), peak use %zu bytes\n",
                   cap, static_cast<unsigned long long>(gui::kHelperMmqPoolBytes), peak);
    else
      std::fprintf(stderr, "[cuda-plugin] quantized tier scratch (expert helper): %zu KiB block, peak use %zu KiB\n", cap >> 10, peak >> 10);
  }
  if (h->arena_used != h->arena_size)
    std::fprintf(stderr, "[cuda-plugin] WARNING expert helper region: %zu of %zu bytes carved (accounting bug)\n", h->arena_used, h->arena_size);
  {
    size_t free_b = 0, total_b = 0;
    if (cudaMemGetInfo(&free_b, &total_b) == cudaSuccess) {
      const uint64_t used_now = h->free_at_start > free_b ? h->free_at_start - free_b : 0;
      uint64_t planned = planned_total;
      if (c->size >= offsetof(gufo_cuda_expert_helper_config, planned_bytes) + sizeof(c->planned_bytes) && c->planned_bytes != 0)
        planned = c->planned_bytes;
      char text[200];
      std::snprintf(text, sizeof text, "hot experts %.1f + buffers %.2f + quantized-tier %.1f MiB, %u hot per layer, 2 MiB rounding included",
                    static_cast<double>(need) / (1 << 20), static_cast<double>(fixed) / (1 << 20),
                    static_cast<double>(gui::kHelperMmqPoolBytes) / (1 << 20), h->hot);
      gui::plugin_internal::LogMemoryPlan("expert helper", planned, used_now, free_b, text);
    }
  }
  return GUFO_CUDA_OK;
}

}  // namespace

gufo_cuda_status CreateExpertHelper(const gufo_cuda_expert_helper_config* config, gufo_cuda_expert_helper** out_helper,
                                    const gufo_cuda_expert_helper_ops** out_ops, std::string* error) {
  try {
    if (config == nullptr || out_helper == nullptr || out_ops == nullptr ||
        config->size < offsetof(gufo_cuda_expert_helper_config, weight_budget_bytes) + sizeof(config->weight_budget_bytes)) {
      *error = "create_expert_helper: null argument or config too small";
      return GUFO_CUDA_INVALID_ARGUMENT;
    }
    *out_helper = nullptr;
    *out_ops = nullptr;
    auto* h = new Helper();
    const gufo_cuda_status s = Build(h, config);
    if (s != GUFO_CUDA_OK) {
      *error = h->error;
      OpDestroy(h);
      return s;
    }
    *out_helper = h;
    *out_ops = &kOps;
    return GUFO_CUDA_OK;
  } catch (const std::exception& ex) {
    *error = std::string("exception in CUDA expert helper: ") + ex.what();
    return GUFO_CUDA_INTERNAL;
  } catch (...) {
    *error = "unknown exception in CUDA expert helper";
    return GUFO_CUDA_INTERNAL;
  }
}

}  // namespace gufo::cuda::plugin_internal
