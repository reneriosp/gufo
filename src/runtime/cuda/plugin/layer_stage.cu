// CUDA layer stage (Track L, package L1): layers [a,b) of a qwen4exp model (Qwen4-35B-A3B) on an RTX 50 series card.
// Mirrors the decode path of src/families/qwen/qwen4exp_engine/rocm/executor_layers.cpp / executor_passes.cpp (1..8
// rows, one session, no graphs) with the same device kernels (qwen4exp_engine/cuda/*.cu, quantized tier
// qwen4exp_mmq_cuda_*). Where the ROCm executor has a fused or deferred variant (fused HC mixer, RouterFused,
// IndexerDecodeFused, GatedDeltaNet fused decode, deferred MoE epilogue, chained GDN state) this stage runs the
// separate launches the executor falls back to; those compute the same values. ABI: include/gufo/cuda_layer_stage_abi.h.
// Nothing here throws across the ABI; a sticky CUDA error poisons the stage.
#include <hip/hip_runtime.h>  // the CUDA shim (also pulls in cuda_runtime.h)

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <initializer_list>
#include <memory>
#include <string>
#include <vector>

#include "gufo/cuda_layer_stage_abi.h"
#include "qwen4exp_mmq_cuda.h"
#include "src/families/qwen/qwen4exp_engine/rocm/kernels.hpp"
#include "src/runtime/cuda/plugin/layer_stage.hpp"
#include "src/runtime/cuda/plugin/plugin_util.hpp"

// Host symbols the engine kernel objects reference that the real build gets elsewhere (see tests/cuda/engine_kernels/
// link_check.cu): only the NPU encoders use QuantizedRowBytes; the wave64 W8A8 unit is ROCm-only.
namespace gufo::core {
std::size_t QuantizedRowBytes(GgmlType, std::size_t) noexcept { return 0; }
}  // namespace gufo::core
namespace gufo::models::qwen4exp::rocm {
hipError_t PrepareW8A8GemmWave64() { return hipErrorNotSupported; }
void W8A8GemmWave64(const void*, const void*, float*, std::size_t, std::size_t, std::size_t, hipStream_t) {}
}  // namespace gufo::models::qwen4exp::rocm

namespace rk = gufo::models::qwen4exp::rocm;

namespace gufo::cuda::plugin_internal::stage {

constexpr size_t kTail = 4096;         // zero tail after every weight: the quantized tier over-reads whole k-iterations
constexpr uint32_t kMaxRows = 8;       // rk kVecBatch
constexpr uint32_t kAttnSplits = 8;    // executor_internal.hpp
constexpr uint32_t kRollbackRows = 7;  // RollbackRows::rows
constexpr size_t kAlign = 256;         // every region inside an arena starts on this boundary
constexpr size_t kGranule = size_t{2} << 20;  // cudaMalloc rounds a region up to this
// Device memory the driver takes for the two copy streams of the wide route (measured: used - planned on sm_120).
constexpr uint64_t kCopyStreamBytes = 2ULL << 20;
// Scratch arena of the quantized GEMM tier (decode passes of up to 8 rows): ONE block allocated at create. The largest
// simultaneous use is read back after the warm-up and logged; the stage fails if a pass would need more.
constexpr size_t kMmqPoolBytes = size_t{2} << 20;
constexpr size_t AlignUp(size_t n, size_t a) { return (n + a - 1) / a * a; }
constexpr uint32_t kF32 = 0, kF16 = 1, kQ5_1 = 7, kQ8_0 = 8, kQ4_K = 12, kQ5_K = 13, kBF16 = 30;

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

struct TypeInfo {
  uint32_t block;  // elements per block
  uint32_t bytes;  // bytes per block
};
bool InfoOf(uint32_t type, TypeInfo* out) {
  switch (type) {
    case kF32: *out = {1, 4}; return true;
    case kF16: *out = {1, 2}; return true;
    case kBF16: *out = {1, 2}; return true;
    case kQ8_0: *out = {32, 34}; return true;
    case kQ5_1: *out = {32, 24}; return true;
    case kQ4_K: *out = {256, 144}; return true;
    case kQ5_K: *out = {256, 176}; return true;
    default: return false;
  }
}
const char* TypeName(uint32_t t) {
  switch (t) {
    case kF32: return "F32";
    case kF16: return "F16";
    case kBF16: return "BF16";
    case kQ8_0: return "Q8_0";
    case kQ5_1: return "Q5_1";
    case kQ4_K: return "Q4_K";
    case kQ5_K: return "Q5_K";
    case 14: return "Q6_K (the host re-encodes it to Q8_0)";
    case 20: return "IQ4_NL";
    default: return "unknown";
  }
}

// A weight on the device (still in its GGUF encoding).
struct Dev {
  void* p = nullptr;
  uint32_t type = 0, cols = 0, rows = 0, experts = 1;
  bool empty() const { return p == nullptr; }
  const float* f32() const { return static_cast<const float*>(p); }
};
struct MixerDev {
  Dev norm, down, up, inject;
};
struct LayerDev {
  bool linear = false;
  MixerDev hc_attn, hc_ffn;
  Dev ssm_in, ssm_conv1d, ssm_alpha_beta, ssm_dt, ssm_a, ssm_norm, ssm_out;
  Dev attn_qkv, attn_out, attn_q_norm, attn_k_norm, indexer_q, indexer_k, indexer_q_norm, indexer_k_norm;
  Dev router, gate_exps, up_exps, down_exps, shexp_gate, shexp_up, shexp_down;
};

struct Control {  // read by the kernels from device memory (positions are pointers into it)
  uint32_t position;
  uint32_t blocks;
};

}  // namespace gufo::cuda::plugin_internal::stage

using gufo::cuda::plugin_internal::stage::Control;
using gufo::cuda::plugin_internal::stage::Dev;
using gufo::cuda::plugin_internal::stage::LayerDev;
using gufo::cuda::plugin_internal::stage::MixerDev;
namespace st = gufo::cuda::plugin_internal::stage;
using st::DeviceScope;
using st::AlignUp;
using st::kAlign;
using st::kGranule;
using st::kMmqPoolBytes;
using st::kTail;
using st::kAttnSplits;
using st::kMaxRows;
using st::kRollbackRows;

struct gufo_cuda_stage_session {
  gufo_cuda_stage* stage = nullptr;
  uint32_t max_context = 0, capacity = 0 /* indexer ring rows */;
  uint32_t position = 0, blocks = 0;
  uint32_t spec_base = 0, spec_n = 0;
  struct Lin {
    float* conv = nullptr;
    float* state = nullptr;
    rk::RollbackRows conv_snap, state_snap;
  };
  struct Att {
    __half* k = nullptr;
    __half* v = nullptr;
    float* index_k = nullptr;
    __half* block_k = nullptr;
  };
  std::vector<Lin> lin;  // indexed by layer - first
  std::vector<Att> att;
  std::vector<void*> allocations;
  uint64_t bytes = 0;
};

struct gufo_cuda_stage {
  using Config = gufo_cuda_stage_config;
  // geometry
  int device = 0;
  uint32_t a = 0, b = 0, hidden = 0, hc = 0, hc_dim = 0, rank = 0, heads = 0, kv_heads = 0, head_dim = 0, rotary = 0;
  uint32_t idx_heads = 0, idx_dim = 0, top_k = 0, ratio = 0, conv_kernel = 0, d = 0, k_heads = 0, v_heads = 0;
  uint32_t experts = 0, used = 0, ff = 0, sff = 0, channels = 0, value_dim = 0, q_dim = 0, kv_dim = 0, interval = 0;
  uint32_t max_context = 0, mask_words = 0, max_blocks = 0;
  float theta = 0, eps = 0;
  gufo::models::qwen4exp::YarnRope yarn;
  std::vector<LayerDev> layers;
  std::vector<void*> allocations;
  uint64_t bytes = 0, scratch_bytes = 0, weight_bytes = 0;
  // Memory accounting: weights, scratch and wide scratch are carved from ONE device region allocated at create.
  char* arena = nullptr;
  size_t arena_size = 0, arena_used = 0;
  bool counting = false;       // dry run: Alloc only adds up the aligned sizes
  uint64_t counted = 0;
  size_t mmq_pool = 0;         // bytes of the quantized tier's scratch block (a plan term)
  uint64_t free_at_start = 0;  // device free memory before the stage's first allocation (context and modules already in)
  uint64_t planned_bytes = 0;  // what the host's plan said create + create_session take
  bool first_forward_checked = false;
  cudaStream_t stream = nullptr;
  cudaEvent_t ev0 = nullptr, ev1 = nullptr;
  float* pin_in = nullptr;
  float* pin_out = nullptr;
  Control* ctl_host = nullptr;
  Control* ctl = nullptr;
  bool poisoned = false;
  std::string error;
  gufo_cuda_stage_session* session = nullptr;
  gufo_cuda_stage_stats stats{};
  float* dbg_host = nullptr;  // debug: residual rows after every layer (host destination)
  float* dbg_pin = nullptr;
  const float* teacher = nullptr;  // debug: reference residual after every layer
  float* sub_host = nullptr;  // debug: sub-layer buffers of layer sub_layer
  float* sub_pin = nullptr;
  uint32_t sub_layer = 0;

  // scratch (rows <= kMaxRows)
  float *res = nullptr, *xn = nullptr, *lo = nullptr, *hc_gate = nullptr, *mixed = nullptr, *inject = nullptr,
        *block_out = nullptr;
  void *q8_a = nullptr, *q8_b = nullptr, *xn_q8 = nullptr, *lo_q8 = nullptr, *gdn_q8 = nullptr, *ctx_q8 = nullptr;
  float *qkvz = nullptr, *alpha_beta = nullptr, *conv_scratch = nullptr, *qn = nullptr, *kn = nullptr, *raw = nullptr,
        *gdn_out = nullptr;
  float *qg = nullptr, *q = nullptr, *attn_gate = nullptr, *ik = nullptr, *iq = nullptr, *ctx = nullptr,
        *scores = nullptr, *partials = nullptr;
  uint32_t *mask = nullptr, *lists = nullptr, *counts = nullptr;
  float *router = nullptr, *weights = nullptr, *gate_e = nullptr, *down_e = nullptr, *shexp_up = nullptr,
        *shexp_out = nullptr;
  int32_t* ids = nullptr;
  uint32_t inject_parts = 1;
  uint32_t lo_q8_cols = 0;
  bool xn_q8_ready = false;

  gufo_cuda_status Fail(gufo_cuda_status s, const std::string& what) {
    error = what;
    return s;
  }
  gufo_cuda_status FailCuda(cudaError_t e, const std::string& what) {
    const gufo_cuda_status s = st::StatusOf(e);
    if (s == GUFO_CUDA_DEVICE_LOST) poisoned = true;
    return Fail(s, what + ": " + cudaGetErrorName(e) + " (" + cudaGetErrorString(e) + ")");
  }

  // Scratch comes out of the arena (or, in a dry run, is only counted). An overflow is an accounting bug and fails the create.
  template <class T>
  cudaError_t Alloc(T** out, size_t wanted, bool scratch = true) {
    const size_t n = AlignUp(std::max<size_t>(wanted, kAlign), kAlign);
    if (counting) {
      counted += n;
      if (scratch) scratch_bytes += n;
      *out = reinterpret_cast<T*>(uintptr_t{0x10000} + counted);  // never dereferenced
      return cudaSuccess;
    }
    if (arena_used + n > arena_size) {
      error = "layer stage memory accounting: scratch needs " + std::to_string(arena_used + n) + " bytes, the planned region has " +
              std::to_string(arena_size);
      return cudaErrorMemoryAllocation;
    }
    *out = reinterpret_cast<T*>(arena + arena_used);
    arena_used += n;
    bytes += n;
    if (scratch) scratch_bytes += n;
    return cudaSuccess;
  }

  gufo_cuda_status SetGeometry(const Config* c);
  cudaError_t ScratchLayout();
  cudaError_t WideLayout(const Config* c);
  uint64_t SessionBytes(uint32_t ctx_cap, bool linear) const;
  gufo_cuda_status CheckPlan(const char* what, uint64_t extra_planned);
  gufo_cuda_status Build(const Config* c);
  gufo_cuda_status Forward(gufo_cuda_stage_session* s, uint32_t n, const uint32_t* positions, const float* in,
                           float* out, uint32_t flags);
  gufo_cuda_status Rollback(gufo_cuda_stage_session* s, uint32_t keep);
  gufo_cuda_status ImportState(gufo_cuda_stage_session* s, uint32_t layer, uint32_t kind, uint32_t first, uint32_t rows,
                               const void* host);
  gufo_cuda_status SetPosition(gufo_cuda_stage_session* s, uint32_t position, uint32_t blocks);
  gufo_cuda_status CreateSession(uint32_t max_context, gufo_cuda_stage_session** out);
  void DestroySession(gufo_cuda_stage_session* s);
  gufo_cuda_status ResetSession(gufo_cuda_stage_session* s);
  void Destroy();

  // ---- per layer (decode path) ----
  void DebugSub(uint32_t il, uint32_t slot, const float* src, uint32_t n, uint32_t width) {
    if (sub_pin == nullptr || il != sub_layer) return;
    (void)cudaMemcpy2DAsync(sub_pin + size_t{slot} * kMaxRows * hc_dim, size_t{hc_dim} * 4, src, size_t{width} * 4,
                            size_t{width} * 4, n, cudaMemcpyDeviceToHost, stream);
  }
  bool Check(bool ok, const char* what) {
    if (!ok) Fail(GUFO_CUDA_INTERNAL, std::string(what) + " failed");
    return ok;
  }
  // ---- wide (prefill) route; layer_stage_wide.inc ----
  struct HostRange {
    char* p;
    size_t bytes;
  };
  enum WideCat {
    kCatCopy, kCatMixer, kCatGdnProj, kCatGdn, kCatGdnOut, kCatAttnProj, kCatIndexer, kCatAttn, kCatAttnOut, kCatRouter,
    kCatShared, kCatRouted, kCatCombine, kCatCount
  };
  uint32_t wide_rows = 0;
  uint64_t wide_scratch = 0;
  std::vector<HostRange> registered;
  float* wpin_in = nullptr;   // staging for unregistered caller buffers (lazy)
  float* wpin_out = nullptr;
  struct Wide {
    float *res = nullptr, *xn = nullptr, *lo = nullptr, *mixed = nullptr, *inject = nullptr, *block_out = nullptr;
    __half *xn_half = nullptr, *x_half = nullptr, *shexp_half = nullptr;
    void *xn_q8t = nullptr, *x_q8t = nullptr;
    float *stage = nullptr, *hc_gate = nullptr, *qkvz = nullptr, *alpha_beta = nullptr, *conv_scratch = nullptr, *qn = nullptr,
          *kn = nullptr, *raw = nullptr, *gdn_out = nullptr;
    float *qg = nullptr, *q = nullptr, *attn_gate = nullptr, *iq = nullptr, *ik = nullptr, *ctx = nullptr;
    uint32_t* mask = nullptr;
    float* scores = nullptr;
    size_t scores_floats = 0;
    float *router = nullptr, *weights = nullptr, *shexp_a = nullptr, *shexp_b = nullptr, *shexp_out = nullptr;
    int32_t *ids = nullptr, *bounds = nullptr, *cursors = nullptr, *rows_token = nullptr, *rows_slot = nullptr, *tiles = nullptr;
    uint32_t* counts = nullptr;
    __half *up_e = nullptr, *down_e = nullptr;
    uint32_t* counts_host = nullptr;  // pinned
    int32_t* tiles_host = nullptr;    // pinned
    size_t tiles_capacity = 0;
    cudaEvent_t counts_ready = nullptr;
    float *res_next = nullptr, *res_out = nullptr;  // overlapped copies: prefetched input, snapshot being downloaded
  } w;
  cudaStream_t up_stream = nullptr, down_stream = nullptr;
  cudaEvent_t up_done = nullptr, snap_done = nullptr, down_done[3] = {};
  const float* pre_in = nullptr;  // host rows now in (or on the way to) w.res_next
  uint32_t pre_rows = 0;
  gufo_cuda_status WideWait(uint32_t slot);
  void WideFlush();
  struct WideState {
    enum Norm { kNone, kF32, kF16 } norm = kNone;
    const void* half_src = nullptr;
    uint32_t half_cols = 0;
    bool half_bf16 = false;
    const void* q8t_src = nullptr;
    uint32_t q8t_cols = 0;
    uint32_t inject_parts = 1;
  } wst;
  // profiling (GUFO_CUDA_STAGE_WIDE_PROFILE=1): events between op groups
  bool prof_on = false;
  std::vector<cudaEvent_t> prof_ev;
  std::vector<int> prof_cat;
  size_t prof_used = 0;
  double prof_us[kCatCount] = {};
  uint64_t prof_chunks = 0, prof_rows = 0;
  double wait_us_chunk = 0;
  void Mark(int cat) {
    if (!prof_on || prof_used >= prof_ev.size()) return;
    (void)cudaEventRecord(prof_ev[prof_used], stream);
    prof_cat[prof_used++] = cat;
  }
  void ProfSettle();
  void ProfSummary();
  bool IsRegistered(const void* p, size_t bytes) const {
    const char* c = static_cast<const char*>(p);
    for (const HostRange& r : registered)
      if (c >= r.p && c + bytes <= r.p + r.bytes) return true;
    return false;
  }
  gufo_cuda_status BuildWide(const Config* c);
  gufo_cuda_status ForwardWide(gufo_cuda_stage_session* s, uint32_t n, const uint32_t* positions, const float* in, float* out,
                               uint32_t flags, const float* next_in = nullptr, uint32_t next_rows = 0,
                               const uint32_t* next_ready = nullptr, int slot = -1);
  gufo_cuda_status RegisterHost(void* ptr, uint64_t bytes);
  void UnregisterHost(void* ptr);
  bool WPrepHalf(const float* x, uint32_t n, uint32_t cols, bool bf16);
  bool WPrepQ8t(const float* x, uint32_t n, uint32_t cols);
  bool WDense(const Dev& wt, const float* x, float* out, uint32_t n, const char* what);
  bool WMix(const MixerDev& m, uint32_t n, bool want_q8);
  void WCombine(const float* gamma, uint32_t n);
  bool WLinear(const LayerDev& l, gufo_cuda_stage_session* s, uint32_t il, uint32_t n);
  bool WAttention(const LayerDev& l, gufo_cuda_stage_session* s, uint32_t il, uint32_t n, uint32_t start, bool sparse,
                  uint32_t pool_grid);
  bool WMoe(const LayerDev& l, uint32_t n);
  bool QuantizeTo(const float* x, uint32_t n, uint32_t k, void* slot, const char* what) {
    return Check(qwen4exp_mmq_quantize_q8_1(x, slot, static_cast<int>(n), static_cast<int>(k), stream) == 0, what);
  }
  bool DenseQ8(const Dev& w, const void* x_q8, float* out, uint32_t n, const char* what) {
    return Check(qwen4exp_mmq_q8_0_dense_vec_preq(w.p, nullptr, x_q8, out, static_cast<int>(w.rows), static_cast<int>(n),
                                                  static_cast<int>(w.cols), stream) == 0,
                 what);
  }
  void Small(const Dev& w, const float* x, float* out, uint32_t n) {
    rk::SmallGemm(w.p, static_cast<rk::WeightType>(w.type), x, out, n, w.rows, w.cols, stream);
  }
  bool HcMix(const MixerDev& m, bool normed, uint32_t n);
  void Combine(const float* gamma, uint32_t n);
  bool LinearBlock(const LayerDev& l, gufo_cuda_stage_session* s, uint32_t il, uint32_t n, bool spec);
  bool AttentionBlock(const LayerDev& l, gufo_cuda_stage_session* s, uint32_t il, uint32_t n, bool sparse,
                      uint32_t pool_grid);
  bool Moe(const LayerDev& l, uint32_t n);
};

namespace gufo::cuda::plugin_internal::stage {
namespace {

// Pinned staging for the weight upload: two chunks in flight.
struct Uploader {
  static constexpr size_t kChunk = size_t{32} << 20;
  char* buf[2] = {nullptr, nullptr};
  cudaEvent_t ev[2] = {nullptr, nullptr};
  bool recorded[2] = {false, false};
  int next = 0;
  cudaStream_t stream = nullptr;

  cudaError_t Init(cudaStream_t s) {
    stream = s;
    for (int i = 0; i < 2; ++i) {
      cudaError_t e = cudaHostAlloc(reinterpret_cast<void**>(&buf[i]), kChunk, cudaHostAllocPortable);
      if (e != cudaSuccess) return e;
      e = cudaEventCreateWithFlags(&ev[i], cudaEventDisableTiming);
      if (e != cudaSuccess) return e;
    }
    return cudaSuccess;
  }
  cudaError_t Copy(void* dst, const void* src, size_t n) {
    for (size_t off = 0; off < n;) {
      const size_t chunk = std::min(kChunk, n - off);
      const int k = next;
      next ^= 1;
      if (recorded[k]) {
        const cudaError_t e = cudaEventSynchronize(ev[k]);
        if (e != cudaSuccess) return e;
      }
      std::memcpy(buf[k], static_cast<const char*>(src) + off, chunk);
      cudaError_t e = cudaMemcpyAsync(static_cast<char*>(dst) + off, buf[k], chunk, cudaMemcpyHostToDevice, stream);
      if (e != cudaSuccess) return e;
      e = cudaEventRecord(ev[k], stream);
      if (e != cudaSuccess) return e;
      recorded[k] = true;
      off += chunk;
    }
    return cudaSuccess;
  }
  cudaError_t Finish() { return cudaStreamSynchronize(stream); }
  void Release() {
    (void)cudaStreamSynchronize(stream);
    for (int i = 0; i < 2; ++i) {
      if (buf[i] != nullptr) (void)cudaFreeHost(buf[i]);
      if (ev[i] != nullptr) (void)cudaEventDestroy(ev[i]);
      buf[i] = nullptr;
      ev[i] = nullptr;
    }
  }
};

uint64_t EncodedBytes(uint32_t type, uint64_t cols, uint64_t rows, uint64_t experts) {
  TypeInfo ti{};
  if (!InfoOf(type, &ti) || cols % ti.block != 0) return UINT64_MAX;
  return cols / ti.block * ti.bytes * rows * experts;
}

struct Expect {
  const char* name;
  std::initializer_list<uint32_t> types;
  uint64_t rows = 0, cols = 0, experts = 1;  // 0 = unchecked (then `elements` applies)
  uint64_t elements = 0;
};

// Validates a host tensor against the expectation; fills *size (encoded bytes) on success.
gufo_cuda_status Validate(gufo_cuda_stage* s, const gufo_cuda_stage_tensor& t, const Expect& e, uint32_t layer,
                          uint64_t* size) {
  const std::string where = std::string("layer ") + std::to_string(layer) + " " + e.name;
  if (t.data == nullptr) return s->Fail(GUFO_CUDA_INVALID_ARGUMENT, where + ": tensor missing");
  bool type_ok = false;
  for (uint32_t ty : e.types) type_ok = type_ok || ty == t.type;
  if (!type_ok) {
    std::string want;
    for (uint32_t ty : e.types) want += std::string(want.empty() ? "" : "/") + TypeName(ty);
    return s->Fail(GUFO_CUDA_UNSUPPORTED_SHAPE,
                   where + ": format " + TypeName(t.type) + " is not supported by the CUDA stage (needs " + want + ")");
  }
  if (e.rows != 0 && (t.rows != e.rows || t.cols != e.cols || t.experts != e.experts))
    return s->Fail(GUFO_CUDA_INVALID_ARGUMENT,
                   where + ": shape " + std::to_string(t.cols) + "x" + std::to_string(t.rows) + "x" +
                       std::to_string(t.experts) + " expected " + std::to_string(e.cols) + "x" + std::to_string(e.rows) +
                       "x" + std::to_string(e.experts));
  if (e.rows == 0 && uint64_t{t.cols} * t.rows * t.experts != e.elements)
    return s->Fail(GUFO_CUDA_INVALID_ARGUMENT, where + ": " + std::to_string(uint64_t{t.cols} * t.rows * t.experts) +
                                                   " elements, expected " + std::to_string(e.elements));
  const uint64_t need = EncodedBytes(t.type, t.cols, t.rows, t.experts);
  if (need == UINT64_MAX) return s->Fail(GUFO_CUDA_INVALID_ARGUMENT, where + ": columns are not a whole number of blocks");
  if (t.bytes != need)
    return s->Fail(GUFO_CUDA_INVALID_ARGUMENT, where + ": " + std::to_string(t.bytes) + " bytes given, shape needs " +
                                                   std::to_string(need));
  *size = need;
  return GUFO_CUDA_OK;
}

struct Pending {
  const gufo_cuda_stage_tensor* host;
  Dev* dev;
  uint64_t size;
};

}  // namespace
}  // namespace gufo::cuda::plugin_internal::stage

gufo_cuda_status gufo_cuda_stage::SetGeometry(const Config* c) {
  using namespace gufo::cuda::plugin_internal::stage;
  device = c->device_index;
  a = c->first_layer;
  b = c->end_layer;
  hidden = c->hidden;
  hc = c->hc_count;
  hc_dim = hc * hidden;
  rank = c->hc_low_rank;
  heads = c->num_heads;
  kv_heads = c->num_kv_heads;
  head_dim = c->head_dim;
  rotary = c->rotary_dim;
  idx_heads = c->indexer_heads;
  idx_dim = c->indexer_head_dim;
  top_k = c->indexer_top_k;
  ratio = c->compress_ratio;
  conv_kernel = c->ssm_conv_kernel;
  d = c->ssm_head_dim;
  k_heads = c->ssm_num_k_heads;
  v_heads = c->ssm_num_v_heads;
  experts = c->num_experts;
  used = c->num_experts_used;
  ff = c->expert_ff;
  sff = c->shared_expert_ff;
  interval = c->full_attention_interval;
  theta = c->rope_theta;
  eps = c->rms_eps;
  max_context = c->max_context;
  channels = 2 * k_heads * d + v_heads * d;
  value_dim = v_heads * d;
  q_dim = heads * head_dim;
  kv_dim = kv_heads * head_dim;

  // Only the geometry the kernels were written and validated for (kQwen4_35B_A3BGeometry and its fixed shapes).
  if (c->num_layers != 40 || hidden != 2048 || hc != 4 || rank != 256 || heads != 16 || kv_heads != 2 || head_dim != 256 ||
      rotary != 64 || idx_heads != 4 || idx_dim != 128 || ratio != 4 || conv_kernel != 4 || d != 128 || k_heads != 16 ||
      v_heads != 32 || experts != 256 || used != 8 || ff != 512 || sff != 512 || top_k == 0 || top_k % ratio != 0 ||
      interval != 4)
    return Fail(GUFO_CUDA_UNSUPPORTED_SHAPE, "layer stage: geometry is not Qwen4-35B-A3B (the only one this stage supports)");
  if (c->max_rows == 0 || c->max_rows > kMaxRows) return Fail(GUFO_CUDA_INVALID_ARGUMENT, "layer stage: max_rows must be 1..8");
  if (c->sessions != 1) return Fail(GUFO_CUDA_UNSUPPORTED_SHAPE, "layer stage v1 serves exactly one session");
  if (max_context < 64 || max_context > 4u * 1024 * 1024)
    return Fail(GUFO_CUDA_INVALID_ARGUMENT, "layer stage: max_context out of range");
  mask_words = (((max_context + ratio - 1) / ratio) + 31) / 32;
  max_blocks = mask_words * 32;
  wide_rows = c->size >= offsetof(Config, max_wide_rows) + sizeof(c->max_wide_rows) ? c->max_wide_rows : 0;
  return GUFO_CUDA_OK;
}

// Device bytes of one layer's session state for a context of `ctx_cap` tokens, exactly as CreateSession allocates it.
uint64_t gufo_cuda_stage::SessionBytes(uint32_t ctx_cap, bool linear) const {
  const auto one = [](size_t n) { return AlignUp(std::max<size_t>(n, kAlign), kAlign); };
  const size_t conv_elems = size_t{conv_kernel - 1} * channels;
  const size_t state_elems = size_t{v_heads} * d * d;
  const size_t update_elems = rk::GdnRollbackRowFloats(1, k_heads, v_heads, d);
  if (linear) {
    uint64_t total = one(conv_elems * 4) + one(state_elems * 4);
    for (uint32_t r = 0; r < kRollbackRows; ++r) total += one(conv_elems * 4) + one((r == 0 ? state_elems : update_elems) * 4);
    return total;
  }
  const uint64_t capacity = std::bit_ceil(std::min<uint64_t>(ctx_cap, uint64_t{top_k} + std::max<uint32_t>(kMaxRows, wide_rows)));
  return one(size_t{ctx_cap} * kv_dim * 2) * 2 + one(capacity * idx_dim * 4) + one((size_t{ctx_cap} / ratio + 1) * idx_dim * 2);
}

// Decode scratch (rows <= kMaxRows). Run twice by Build: counting (dry) and then for real out of the arena.
cudaError_t gufo_cuda_stage::ScratchLayout() {
  using namespace gufo::cuda::plugin_internal::stage;
  cudaError_t e;
  const uint32_t R = kMaxRows;
  const auto q8_bytes = [&](uint32_t k) { return qwen4exp_mmq_q8_1_bytes(static_cast<int>(R), static_cast<int>(k)); };
  uint32_t widest = std::max({hc_dim, hidden, value_dim, q_dim, ff, rank});
  inject_parts = rk::HcInjectParts(hidden);
  lo_q8_cols = static_cast<uint32_t>(qwen4exp_mmq_q8_1_bytes(1, static_cast<int>(rank)) / 36 * 32);
  const size_t slots = size_t{R} * used;
#define STAGE_ALLOC(ptr, bytes_wanted)                          \
  do {                                                          \
    if ((e = Alloc(&(ptr), (bytes_wanted))) != cudaSuccess) return e; \
  } while (0)
  STAGE_ALLOC(res, size_t{R} * hc_dim * 4);
  STAGE_ALLOC(xn, size_t{R} * hc_dim * 4);
  STAGE_ALLOC(lo, size_t{R} * rank * 4);
  STAGE_ALLOC(hc_gate, size_t{R} * hc_dim * 4);
  STAGE_ALLOC(mixed, size_t{R} * hidden * 4);
  STAGE_ALLOC(inject, size_t{R} * hc * inject_parts * 4);
  STAGE_ALLOC(block_out, size_t{R} * hidden * 4);
  STAGE_ALLOC(q8_a, q8_bytes(widest));
  STAGE_ALLOC(q8_b, q8_bytes(widest));
  STAGE_ALLOC(xn_q8, q8_bytes(hc_dim));
  STAGE_ALLOC(lo_q8, q8_bytes(rank));
  STAGE_ALLOC(gdn_q8, q8_bytes(value_dim));
  STAGE_ALLOC(ctx_q8, q8_bytes(q_dim));
  STAGE_ALLOC(qkvz, size_t{R} * (channels + value_dim) * 4);
  STAGE_ALLOC(alpha_beta, size_t{R} * 2 * v_heads * 4);
  STAGE_ALLOC(conv_scratch, size_t{R + conv_kernel} * channels * 4);
  STAGE_ALLOC(qn, size_t{R} * k_heads * d * 4);
  STAGE_ALLOC(kn, size_t{R} * k_heads * d * 4);
  STAGE_ALLOC(raw, size_t{R} * value_dim * 4);
  STAGE_ALLOC(gdn_out, size_t{R} * value_dim * 4);
  STAGE_ALLOC(qg, size_t{R} * (2 * q_dim + 2 * kv_dim) * 4);
  STAGE_ALLOC(q, size_t{R} * q_dim * 4);
  STAGE_ALLOC(attn_gate, size_t{R} * q_dim * 4);
  STAGE_ALLOC(ik, size_t{R} * idx_dim * 4);
  STAGE_ALLOC(iq, size_t{R} * idx_heads * idx_dim * 4);
  STAGE_ALLOC(ctx, size_t{R} * q_dim * 4);
  STAGE_ALLOC(scores, size_t{R} * max_blocks * 4);
  STAGE_ALLOC(partials, size_t{R} * heads * kAttnSplits * (head_dim + 2) * 4);
  STAGE_ALLOC(mask, size_t{R} * mask_words * 4);
  STAGE_ALLOC(lists, size_t{R} * (top_k / ratio) * 4);
  STAGE_ALLOC(counts, size_t{R} * 4);
  STAGE_ALLOC(router, size_t{R} * (experts + 1) * 4);
  STAGE_ALLOC(ids, slots * 4);
  STAGE_ALLOC(weights, slots * 4);
  STAGE_ALLOC(gate_e, slots * ff * 4);
  STAGE_ALLOC(down_e, slots * hidden * 4);
  STAGE_ALLOC(shexp_up, size_t{R} * sff * 4);
  STAGE_ALLOC(shexp_out, size_t{R} * hidden * 4);
  STAGE_ALLOC(ctl, sizeof(Control));
#undef STAGE_ALLOC
  return cudaSuccess;
}

gufo_cuda_status gufo_cuda_stage::Build(const Config* c) {
  using namespace gufo::cuda::plugin_internal::stage;
  if (const gufo_cuda_status g = SetGeometry(c); g != GUFO_CUDA_OK) return g;
  if (c->size >= offsetof(Config, planned_bytes) + sizeof(c->planned_bytes)) planned_bytes = c->planned_bytes;
  if (a < 2 || a >= b || b > c->num_layers) return Fail(GUFO_CUDA_INVALID_ARGUMENT, "layer stage: need 2 <= first < end <= num_layers");
  if (c->ple_layer >= 0 && static_cast<uint32_t>(c->ple_layer) >= a)
    return Fail(GUFO_CUDA_INVALID_ARGUMENT, "layer stage: the PLE layer must lie below the stage's range");
  if (c->layer == nullptr) return Fail(GUFO_CUDA_INVALID_ARGUMENT, "layer stage: no layer descriptors");

  // ---- validate every tensor of the range and add up the bytes before touching the device ----
  const uint32_t n_layers = b - a;
  std::vector<Pending> pending;
  layers.assign(n_layers, LayerDev{});
  uint64_t total = 0;
  const auto want = [&](const gufo_cuda_stage_tensor& t, Dev* dev, uint32_t il, const Expect& e) -> gufo_cuda_status {
    uint64_t size = 0;
    const gufo_cuda_status v = Validate(this, t, e, il, &size);
    if (v != GUFO_CUDA_OK) return v;
    pending.push_back({&t, dev, size});
    dev->type = t.type;
    dev->cols = t.cols;
    dev->rows = t.rows;
    dev->experts = t.experts;
    total += AlignUp(size + kTail, kAlign);
    return GUFO_CUDA_OK;
  };
#define STAGE_WANT(...)                                                  \
  do {                                                                   \
    const gufo_cuda_status w__ = want(__VA_ARGS__);                      \
    if (w__ != GUFO_CUDA_OK) return w__;                                 \
  } while (0)
  for (uint32_t i = 0; i < n_layers; ++i) {
    const uint32_t il = a + i;
    const gufo_cuda_stage_layer& h = c->layer[i];
    LayerDev& L = layers[i];
    const bool linear = (il + 1) % interval != 0;
    if ((h.linear != 0) != linear)
      return Fail(GUFO_CUDA_INVALID_ARGUMENT, "layer " + std::to_string(il) + ": kind does not match full_attention_interval");
    L.linear = linear;
    for (int m = 0; m < 2; ++m) {
      const gufo_cuda_stage_mixer& hm = m == 0 ? h.hc_attn : h.hc_ffn;
      MixerDev& dm = m == 0 ? L.hc_attn : L.hc_ffn;
      STAGE_WANT(hm.norm, &dm.norm, il, {m == 0 ? "hc_attn.norm" : "hc_ffn.norm", {st::kF32}, 0, 0, 1, hc_dim});
      STAGE_WANT(hm.down, &dm.down, il, {m == 0 ? "hc_attn.down" : "hc_ffn.down", {st::kQ8_0}, rank, hc_dim, 1});
      STAGE_WANT(hm.up, &dm.up, il, {m == 0 ? "hc_attn.up" : "hc_ffn.up", {st::kQ8_0}, hc_dim, rank, 1});
      STAGE_WANT(hm.inject, &dm.inject, il, {m == 0 ? "hc_attn.inject" : "hc_ffn.inject", {st::kF32}, hc, hc_dim, 1});
    }
    if (linear) {
      STAGE_WANT(h.ssm_in, &L.ssm_in, il, {"ssm_in", {st::kQ8_0}, channels + value_dim, hidden, 1});
      STAGE_WANT(h.ssm_conv1d, &L.ssm_conv1d, il, {"ssm_conv1d", {st::kF32}, 0, 0, 1, uint64_t{conv_kernel} * channels});
      STAGE_WANT(h.ssm_alpha_beta, &L.ssm_alpha_beta, il, {"ssm_alpha_beta", {st::kF16}, 2 * v_heads, hidden, 1});
      STAGE_WANT(h.ssm_dt, &L.ssm_dt, il, {"ssm_dt", {st::kF32}, 0, 0, 1, v_heads});
      STAGE_WANT(h.ssm_a, &L.ssm_a, il, {"ssm_a", {st::kF32}, 0, 0, 1, v_heads});
      STAGE_WANT(h.ssm_norm, &L.ssm_norm, il, {"ssm_norm", {st::kF32}, 0, 0, 1, d});
      STAGE_WANT(h.ssm_out, &L.ssm_out, il, {"ssm_out", {st::kQ8_0}, hidden, value_dim, 1});
    } else {
      STAGE_WANT(h.attn_qkv, &L.attn_qkv, il, {"attn_qkv", {st::kQ8_0}, uint64_t{2 * heads + 2 * kv_heads} * head_dim, hidden, 1});
      STAGE_WANT(h.attn_out, &L.attn_out, il, {"attn_out", {st::kQ8_0}, hidden, q_dim, 1});
      STAGE_WANT(h.attn_q_norm, &L.attn_q_norm, il, {"attn_q_norm", {st::kF32}, 0, 0, 1, head_dim});
      STAGE_WANT(h.attn_k_norm, &L.attn_k_norm, il, {"attn_k_norm", {st::kF32}, 0, 0, 1, head_dim});
      STAGE_WANT(h.indexer_q, &L.indexer_q, il, {"indexer_q", {st::kF32, st::kF16, st::kBF16}, uint64_t{idx_heads} * idx_dim, hidden, 1});
      STAGE_WANT(h.indexer_k, &L.indexer_k, il, {"indexer_k", {st::kF32, st::kF16, st::kBF16}, idx_dim, hidden, 1});
      if (h.indexer_q.type != h.indexer_k.type)
        return Fail(GUFO_CUDA_UNSUPPORTED_SHAPE, "layer " + std::to_string(il) + ": indexer q and k must share a format");
      STAGE_WANT(h.indexer_q_norm, &L.indexer_q_norm, il, {"indexer_q_norm", {st::kF32}, 0, 0, 1, idx_dim});
      STAGE_WANT(h.indexer_k_norm, &L.indexer_k_norm, il, {"indexer_k_norm", {st::kF32}, 0, 0, 1, idx_dim});
    }
    STAGE_WANT(h.router, &L.router, il, {"router", {st::kF16}, experts + 1, hidden, 1});
    STAGE_WANT(h.ffn_gate_exps, &L.gate_exps, il, {"ffn_gate_exps", {st::kQ4_K, st::kQ5_K}, ff, hidden, experts});
    STAGE_WANT(h.ffn_up_exps, &L.up_exps, il, {"ffn_up_exps", {st::kQ4_K, st::kQ5_K}, ff, hidden, experts});
    if (h.ffn_gate_exps.type != h.ffn_up_exps.type)
      return Fail(GUFO_CUDA_UNSUPPORTED_SHAPE, "layer " + std::to_string(il) + ": gate and up experts must share a format");
    STAGE_WANT(h.ffn_down_exps, &L.down_exps, il, {"ffn_down_exps", {st::kQ5_K, st::kQ5_1, st::kQ8_0}, hidden, ff, experts});
    STAGE_WANT(h.shexp_gate, &L.shexp_gate, il, {"shexp_gate", {st::kQ8_0}, sff, hidden, 1});
    STAGE_WANT(h.shexp_up, &L.shexp_up, il, {"shexp_up", {st::kQ8_0}, sff, hidden, 1});
    STAGE_WANT(h.shexp_down, &L.shexp_down, il, {"shexp_down", {st::kQ8_0}, hidden, sff, 1});
  }
#undef STAGE_WANT
  weight_bytes = total;
  if (c->weight_budget_bytes != 0 && total > c->weight_budget_bytes)
    return Fail(GUFO_CUDA_OUT_OF_MEMORY, "layers [" + std::to_string(a) + "," + std::to_string(b) + ") need " +
                                             std::to_string(total) + " bytes of weights, budget is " +
                                             std::to_string(c->weight_budget_bytes));

  // ---- exact plan of the device regions, before anything is allocated ----
  // The scratch layout is walked once in counting mode (the same code that later allocates), so the sizes cannot drift.
  counting = true;
  counted = 0;
  scratch_bytes = 0;
  {
    cudaError_t le = ScratchLayout();
    if (le == cudaSuccess && wide_rows != 0) {
      if (wide_rows < 96 || wide_rows > 16384 || wide_rows % 4 != 0) {
        counting = false;
        return Fail(GUFO_CUDA_INVALID_ARGUMENT, "layer stage: max_wide_rows must be 96..16384 and a multiple of 4");
      }
      le = WideLayout(c);
    }
    counting = false;
    if (le != cudaSuccess) return FailCuda(le, "scratch layout");
  }
  scratch_bytes = 0;
  arena_size = static_cast<size_t>(total + counted);
  mmq_pool = kMmqPoolBytes;

  DeviceScope scope(device);
  if (scope.status != cudaSuccess) return FailCuda(scope.status, "cudaSetDevice");
  {
    size_t free_b = 0, total_b = 0;
    if (cudaMemGetInfo(&free_b, &total_b) != cudaSuccess) return Fail(GUFO_CUDA_INTERNAL, "cudaMemGetInfo failed");
    free_at_start = free_b;
    const uint64_t need = AlignUp(arena_size, kGranule) + AlignUp(mmq_pool, kGranule);
    if (need > free_b)
      return Fail(GUFO_CUDA_OUT_OF_MEMORY, "layer stage: weights " + std::to_string(total >> 20) + " MiB + scratch " +
                                               std::to_string(counted >> 20) + " MiB + quantized-tier scratch " +
                                               std::to_string(mmq_pool >> 20) + " MiB need " + std::to_string(need >> 20) +
                                               " MiB, the device has " + std::to_string(free_b >> 20) + " MiB free");
  }
  if (qwen4exp_mmq_init(device) != 0) return Fail(GUFO_CUDA_INTERNAL, "quantized GEMM initialisation failed on the stage device");
  cudaError_t e = cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking);
  if (e != cudaSuccess) return FailCuda(e, "stage stream");
  if ((e = cudaEventCreate(&ev0)) != cudaSuccess || (e = cudaEventCreate(&ev1)) != cudaSuccess) return FailCuda(e, "stage events");
  if (qwen4exp_mmq_reserve_stream(device, stream, mmq_pool) != 0) return Fail(GUFO_CUDA_INTERNAL, "quantized tier scratch block");
  if ((e = cudaHostAlloc(reinterpret_cast<void**>(&pin_in), size_t{kMaxRows} * hc_dim * 4, cudaHostAllocPortable)) != cudaSuccess ||
      (e = cudaHostAlloc(reinterpret_cast<void**>(&pin_out), size_t{kMaxRows} * hc_dim * 4, cudaHostAllocPortable)) != cudaSuccess ||
      (e = cudaHostAlloc(reinterpret_cast<void**>(&ctl_host), sizeof(Control), cudaHostAllocPortable)) != cudaSuccess)
    return FailCuda(e, "stage pinned buffers");

  // The one device region: weights first, then scratch.
  if ((e = cudaMalloc(reinterpret_cast<void**>(&arena), arena_size)) != cudaSuccess) return FailCuda(e, "stage memory (one region)");
  allocations.push_back(arena);

  // weights
  Uploader up;
  struct UpGuard {
    Uploader& u;
    ~UpGuard() { u.Release(); }
  } up_guard{up};
  if ((e = up.Init(stream)) != cudaSuccess) return FailCuda(e, "weight staging buffers");
  for (const Pending& p : pending) {
    char* ptr = arena + arena_used;
    arena_used += AlignUp(p.size + kTail, kAlign);
    bytes += AlignUp(p.size + kTail, kAlign);
    if ((e = cudaMemsetAsync(ptr + p.size, 0, kTail, stream)) != cudaSuccess) return FailCuda(e, "weight tail");
    if ((e = up.Copy(ptr, p.host->data, p.size)) != cudaSuccess) return FailCuda(e, "weight upload");
    p.dev->p = ptr;
  }
  if ((e = up.Finish()) != cudaSuccess) return FailCuda(e, "weight upload sync");
  if (arena_used != total) return Fail(GUFO_CUDA_INTERNAL, "layer stage memory accounting: weights took " + std::to_string(arena_used) +
                                                                " bytes, planned " + std::to_string(total));
  if ((e = cudaMemsetAsync(arena + arena_used, 0, arena_size - arena_used, stream)) != cudaSuccess) return FailCuda(e, "scratch clear");

  // scratch
  if ((e = ScratchLayout()) != cudaSuccess) return FailCuda(e, "scratch");
  if ((e = cudaStreamSynchronize(stream)) != cudaSuccess) return FailCuda(e, "stage setup sync");

  // Warm up the quantized tier for every row count before the first real pass.
  const size_t slots = size_t{kMaxRows} * used;
  std::vector<int32_t> none(slots, 0);
  for (uint32_t n = 1; n <= kMaxRows; ++n) {
    const LayerDev& L = layers[0];
    if (qwen4exp_mmq_moe_gated_vec(static_cast<int>(L.gate_exps.type), L.gate_exps.p, L.up_exps.p, mixed, ids, gate_e,
                                   static_cast<int>(ff), static_cast<int>(hidden), static_cast<int>(n),
                                   static_cast<int>(experts), static_cast<int>(used), stream) != 0 ||
        qwen4exp_mmq_moe_vec(static_cast<int>(L.down_exps.type), L.down_exps.p, gate_e, ids, down_e, static_cast<int>(hidden),
                             static_cast<int>(ff), static_cast<int>(n * used), static_cast<int>(experts), 1, stream, nullptr,
                             nullptr) != 0)
      return Fail(GUFO_CUDA_INTERNAL, "stage warm-up kernels failed");
  }
  if ((e = cudaStreamSynchronize(stream)) != cudaSuccess) return FailCuda(e, "stage warm-up sync");
  if (wide_rows != 0) {
    const gufo_cuda_status ws = BuildWide(c);
    if (ws != GUFO_CUDA_OK) return ws;
  }
  {
    size_t cap = 0, peak = 0;
    qwen4exp_mmq_scratch_bytes(device, stream, &cap, &peak);
    if (cap != mmq_pool || peak > mmq_pool)
      std::fprintf(stderr, "[cuda-plugin] WARNING quantized tier scratch: block %zu bytes (planned %zu), peak use %zu bytes\n", cap,
                   mmq_pool, peak);
    else
      std::fprintf(stderr, "[cuda-plugin] quantized tier scratch: %zu KiB block, peak use %zu KiB\n", cap >> 10, peak >> 10);
  }
  if (arena_used != arena_size)
    std::fprintf(stderr, "[cuda-plugin] WARNING layer stage region: %zu of %zu bytes carved (accounting bug)\n", arena_used, arena_size);
  weight_bytes = total;
  return GUFO_CUDA_OK;
}

// Free memory now against the free memory before the stage's first allocation; `extra_planned` is what the session adds.
gufo_cuda_status gufo_cuda_stage::CheckPlan(const char* what, uint64_t extra_planned) {
  size_t free_b = 0, total_b = 0;
  if (cudaMemGetInfo(&free_b, &total_b) != cudaSuccess) return GUFO_CUDA_OK;
  const uint64_t used_now = free_at_start > free_b ? free_at_start - free_b : 0;
  const uint64_t own = AlignUp(arena_size, kGranule) + AlignUp(mmq_pool, kGranule) + extra_planned +
                       (wide_rows != 0 ? gufo::cuda::plugin_internal::stage::kCopyStreamBytes : 0);
  char text[256];
  std::snprintf(text, sizeof text, "weights %.1f + scratch %.1f (wide %.1f) + quantized-tier %.1f + state %.1f MiB, 2 MiB rounding included",
                static_cast<double>(weight_bytes ? weight_bytes : arena_used) / (1 << 20), static_cast<double>(counted) / (1 << 20),
                static_cast<double>(wide_scratch) / (1 << 20), static_cast<double>(mmq_pool) / (1 << 20),
                static_cast<double>(extra_planned) / (1 << 20));
  gufo::cuda::plugin_internal::LogMemoryPlan(what, planned_bytes != 0 ? planned_bytes : own, used_now, free_b, text);
  if (planned_bytes == 0 || own != planned_bytes)
    if (planned_bytes != 0)
      std::fprintf(stderr, "[cuda-plugin] note: the plugin's own sum is %.1f MiB, the host planned %.1f MiB\n",
                   static_cast<double>(own) / (1 << 20), static_cast<double>(planned_bytes) / (1 << 20));
  return GUFO_CUDA_OK;
}

// ------------------------------------------------------------------------------------------------ layer operations

// Grouped norm of the residual, the two HC projections (down -> SiLU -> up), then the epilogue: mixed (the block input),
// inject (stream gate logits). `normed`: the previous Combine left the norm in xn (and its Q8_1 rows in xn_q8 when
// xn_q8_ready). executor_layers.cpp HcMix, non-fused decode route.
bool gufo_cuda_stage::HcMix(const MixerDev& m, bool normed, uint32_t n) {
  if (!normed) {
    rk::RmsNormRows(res, m.norm.f32(), xn, n, hc_dim, hc, eps, stream);
    xn_q8_ready = false;
  }
  const void* xq = xn_q8;
  if (!xn_q8_ready) {
    if (!QuantizeTo(xn, n, hc_dim, q8_a, "mixer input quantization")) return false;
    xq = q8_a;
  }
  if (!DenseQ8(m.down, xq, lo, n, "HC down projection")) return false;
  const float scale = 1.0F / static_cast<float>(hc);
  if (rk::SiluScaleQ8_1(lo, scale, n, rank, lo_q8_cols, lo_q8, stream)) {
    if (!DenseQ8(m.up, lo_q8, hc_gate, n, "HC up projection")) return false;
  } else {
    rk::SiluScale(lo, scale, size_t{n} * rank, stream);
    if (!QuantizeTo(lo, n, rank, q8_b, "HC low-rank quantization") || !DenseQ8(m.up, q8_b, hc_gate, n, "HC up projection"))
      return false;
  }
  rk::HcMixEpilogue(xn, hc_gate, m.inject.f32(), mixed, inject, n, hidden, hc, stream, nullptr);
  xn_q8_ready = false;
  return true;
}

// res += block_out * 2 sigmoid(inject / streams); with `gamma` also the next mixer's grouped norm into xn (and its Q8_1
// rows). Decode route of Executor::Combine without the fused next mixer.
void gufo_cuda_stage::Combine(const float* gamma, uint32_t n) {
  xn_q8_ready = false;
  if (gamma != nullptr &&
      rk::HcCombineQ8_1(res, block_out, inject, inject_parts, gamma, xn, xn_q8, n, hidden, hc, eps, stream)) {
    xn_q8_ready = true;
    return;
  }
  rk::HcCombine(res, block_out, inject, inject_parts, gamma, xn, n, hidden, hc, eps, stream);
}

// Gated DeltaNet block (executor_layers.cpp DefaultLinearAttention, decode rows, unfused route).
bool gufo_cuda_stage::LinearBlock(const LayerDev& l, gufo_cuda_stage_session* s, uint32_t il, uint32_t n, bool spec) {
  auto& ls = s->lin[il - a];
  if (!QuantizeTo(mixed, n, hidden, q8_a, "GDN input quantization") || !DenseQ8(l.ssm_in, q8_a, qkvz, n, "SSM input projection"))
    return false;
  const rk::GdnAlphaBeta projection{l.ssm_alpha_beta.p, static_cast<rk::WeightType>(l.ssm_alpha_beta.type), mixed,
                                    alpha_beta, l.ssm_alpha_beta.cols};
  const bool snapshots = spec && n > 1;
  if (!Check(rk::GatedDeltaNet(qkvz, channels + value_dim, qkvz + channels, channels + value_dim, alpha_beta, l.ssm_conv1d.f32(),
                               l.ssm_a.f32(), l.ssm_dt.f32(), l.ssm_norm.f32(), ls.conv, conv_scratch, qn, kn, raw, ls.state,
                               gdn_out, nullptr, snapshots ? ls.state_snap : rk::RollbackRows{},
                               snapshots ? ls.conv_snap : rk::RollbackRows{}, n, k_heads, v_heads, d, conv_kernel, false, false,
                               eps, stream, nullptr, rk::GdnCheckpoint{}, 0, gdn_q8, nullptr, nullptr, projection,
                               rk::GdnPending{}),
             "DeltaNet launch"))
    return false;
  return DenseQ8(l.ssm_out, gdn_q8, block_out, n, "SSM output projection");
}

// Full attention with the sparse indexer (DefaultAttention, decode rows, unfused indexer route).
bool gufo_cuda_stage::AttentionBlock(const LayerDev& l, gufo_cuda_stage_session* s, uint32_t il, uint32_t n, bool sparse,
                                     uint32_t pool_grid) {
  auto& at = s->att[il - a];
  const uint32_t* pos = &ctl->position;
  const uint32_t* first_block = &ctl->blocks;
  if (!QuantizeTo(mixed, n, hidden, q8_a, "attention input quantization") ||
      !DenseQ8(l.attn_qkv, q8_a, qg, n, "attention QKV projection"))
    return false;
  if (!Check(rk::PrepareAttention(qg, l.attn_qkv.rows, l.attn_q_norm.f32(), l.attn_k_norm.f32(), q, attn_gate, at.k, at.v, n,
                                  heads, kv_heads, head_dim, rotary, pos, theta, eps, stream, nullptr, false, yarn),
             "attention preparation"))
    return false;
  // Raw indexer keys always go to the ring; pooling and selection only once a query can see more than the budget.
  Small(l.indexer_k, mixed, ik, n);
  rk::StoreRows(ik, at.index_k, n, idx_dim, pos, s->capacity, stream);
  const uint32_t* mask_ptr = nullptr;
  if (sparse) {
    Small(l.indexer_q, mixed, iq, n);
    rk::RmsNormRows(iq, l.indexer_q_norm.f32(), iq, n * idx_heads, idx_dim, 1, eps, stream);
    rk::Rope(iq, n, idx_heads, idx_dim, rotary, pos, theta, stream, nullptr, yarn);
    rk::PoolIndexerBlocks(at.index_k, l.indexer_k_norm.f32(), at.block_k, first_block, pos, n, pool_grid, ratio, idx_dim,
                          rotary, theta, eps, s->capacity, stream, nullptr, yarn);
    rk::SelectBlocks(iq, at.block_k, mask, scores, n, pos, 0, idx_heads, idx_dim, ratio, top_k / ratio, mask_words,
                     max_blocks, stream, 0);
    mask_ptr = mask;
  }
  rk::Attention(q, at.k, at.v, mask_ptr, mask_words, ctx, partials, kAttnSplits, n, pos, heads, kv_heads, head_dim, ratio,
                stream, lists, counts, ratio > 0 ? top_k / ratio : 0, top_k);
  if (rk::SigmoidMulQ8_1(ctx, attn_gate, size_t{n} * q_dim, ctx_q8, stream))
    return DenseQ8(l.attn_out, ctx_q8, block_out, n, "attention output projection");
  rk::SigmoidMul(ctx, attn_gate, size_t{n} * q_dim, stream);
  return QuantizeTo(ctx, n, q_dim, q8_b, "attention output quantization") &&
         DenseQ8(l.attn_out, q8_b, block_out, n, "attention output projection");
}

// Router, shared expert, routed experts and their epilogue (Moe + DefaultMoeFfn + MoeExperts, decode rows).
bool gufo_cuda_stage::Moe(const LayerDev& l, uint32_t n) {
  Small(l.router, mixed, router, n);
  rk::RouterTopK(router, experts + 1, ids, weights, n, experts, used, stream);
  if (!QuantizeTo(mixed, n, hidden, q8_a, "MoE input quantization")) return false;
  // Shared expert: fused SwiGLU of the two Q8_0 projections, then the down projection.
  if (!Check(qwen4exp_mmq_q8_0_dense_vec_preq(l.shexp_up.p, l.shexp_gate.p, q8_a, shexp_up, static_cast<int>(l.shexp_up.rows),
                                              static_cast<int>(n), static_cast<int>(l.shexp_up.cols), stream) == 0,
             "shared expert gate/up") ||
      !QuantizeTo(shexp_up, n, sff, q8_b, "shared expert activation quantization") ||
      !DenseQ8(l.shexp_down, q8_b, shexp_out, n, "shared expert down projection"))
    return false;
  // Routed experts.
  if (!Check(qwen4exp_mmq_moe_gated_vec_preq(static_cast<int>(l.gate_exps.type), l.gate_exps.p, l.up_exps.p, q8_a, ids, gate_e,
                                             static_cast<int>(ff), static_cast<int>(hidden), static_cast<int>(n),
                                             static_cast<int>(experts), static_cast<int>(used), stream) == 0,
             "routed expert gate/up") ||
      !Check(qwen4exp_mmq_moe_vec(static_cast<int>(l.down_exps.type), l.down_exps.p, gate_e, ids, down_e,
                                  static_cast<int>(hidden), static_cast<int>(ff), static_cast<int>(n * used),
                                  static_cast<int>(experts), 1, stream, nullptr, nullptr) == 0,
             "routed expert down"))
    return false;
  rk::MoeEpilogue(down_e, weights, shexp_out, router + experts, experts + 1, block_out, n, used, hidden, stream);
  return true;
}

// ------------------------------------------------------------------------------------------------ sessions

gufo_cuda_status gufo_cuda_stage::CreateSession(uint32_t ctx_cap, gufo_cuda_stage_session** out) {
  if (poisoned) return Fail(GUFO_CUDA_DEVICE_LOST, "stage poisoned by an earlier CUDA failure: " + error);
  if (session != nullptr) return Fail(GUFO_CUDA_UNSUPPORTED_SHAPE, "layer stage v1 serves one session");
  if (ctx_cap == 0) ctx_cap = max_context;
  if (ctx_cap > max_context) return Fail(GUFO_CUDA_INVALID_ARGUMENT, "session context exceeds the stage's max_context");
  DeviceScope scope(device);
  if (scope.status != cudaSuccess) return FailCuda(scope.status, "cudaSetDevice");
  auto s = std::make_unique<gufo_cuda_stage_session>();
  s->stage = this;
  s->max_context = ctx_cap;
  s->capacity = std::bit_ceil(std::min<uint64_t>(ctx_cap, uint64_t{top_k} + std::max<uint32_t>(kMaxRows, wide_rows)));
  s->lin.resize(b - a);
  s->att.resize(b - a);
  const size_t conv_elems = size_t{conv_kernel - 1} * channels;
  const size_t state_elems = size_t{v_heads} * d * d;
  const size_t update_elems = rk::GdnRollbackRowFloats(1, k_heads, v_heads, d);
  // One region for the whole session, sized exactly (SessionBytes mirrors the loop below; the carve is checked at the end).
  uint64_t session_total = 0;
  for (uint32_t i = 0; i < b - a; ++i) session_total += SessionBytes(ctx_cap, layers[i].linear);
  char* region = nullptr;
  size_t carved = 0;
  {
    const cudaError_t me = cudaMalloc(reinterpret_cast<void**>(&region), session_total);
    if (me != cudaSuccess) return FailCuda(me, "session state (one region of " + std::to_string(session_total >> 20) + " MiB)");
  }
  s->allocations.push_back(region);
  s->bytes = session_total;
  const auto alloc = [&](void** p, size_t n) -> cudaError_t {
    const size_t take = AlignUp(std::max<size_t>(n, kAlign), kAlign);
    if (carved + take > session_total) return cudaErrorMemoryAllocation;
    *p = region + carved;
    carved += take;
    return cudaSuccess;
  };
  const auto fail = [&](cudaError_t e, const char* what) {
    for (void* p : s->allocations) (void)cudaFree(p);
    return FailCuda(e, std::string("session state (") + what + ")");
  };
  for (uint32_t i = 0; i < b - a; ++i) {
    cudaError_t e;
    if (layers[i].linear) {
      auto& l = s->lin[i];
      if ((e = alloc(reinterpret_cast<void**>(&l.conv), conv_elems * 4)) != cudaSuccess ||
          (e = alloc(reinterpret_cast<void**>(&l.state), state_elems * 4)) != cudaSuccess)
        return fail(e, "GDN state");
      for (uint32_t r = 0; r < kRollbackRows; ++r) {
        if ((e = alloc(reinterpret_cast<void**>(&l.conv_snap.rows[r]), conv_elems * 4)) != cudaSuccess ||
            (e = alloc(reinterpret_cast<void**>(&l.state_snap.rows[r]), (r == 0 ? state_elems : update_elems) * 4)) != cudaSuccess)
          return fail(e, "GDN rollback rows");
      }
    } else {
      auto& t = s->att[i];
      if ((e = alloc(reinterpret_cast<void**>(&t.k), size_t{ctx_cap} * kv_dim * 2)) != cudaSuccess ||
          (e = alloc(reinterpret_cast<void**>(&t.v), size_t{ctx_cap} * kv_dim * 2)) != cudaSuccess ||
          (e = alloc(reinterpret_cast<void**>(&t.index_k), size_t{s->capacity} * idx_dim * 4)) != cudaSuccess ||
          (e = alloc(reinterpret_cast<void**>(&t.block_k), (size_t{ctx_cap} / ratio + 1) * idx_dim * 2)) != cudaSuccess)
        return fail(e, "attention caches");
    }
  }
  if (carved != session_total) std::fprintf(stderr, "[cuda-plugin] WARNING session region: %zu of %llu bytes carved (accounting bug)\n", carved,
                                            static_cast<unsigned long long>(session_total));
  if (cudaMemsetAsync(region, 0, session_total, stream) != cudaSuccess || cudaStreamSynchronize(stream) != cudaSuccess)
    return fail(cudaGetLastError(), "clear");
  *out = s.get();
  session = s.release();
  return CheckPlan("layer stage", AlignUp(session_total, kGranule));
}

void gufo_cuda_stage::DestroySession(gufo_cuda_stage_session* s) {
  if (s == nullptr) return;
  DeviceScope scope(device);
  (void)cudaStreamSynchronize(stream);
  for (void* p : s->allocations) (void)cudaFree(p);
  if (session == s) session = nullptr;
  delete s;
}

gufo_cuda_status gufo_cuda_stage::ImportState(gufo_cuda_stage_session* s, uint32_t layer, uint32_t kind, uint32_t first,
                                              uint32_t rows, const void* host) {
  if (poisoned) return Fail(GUFO_CUDA_DEVICE_LOST, "stage poisoned by an earlier CUDA failure: " + error);
  if (s == nullptr || s != session || host == nullptr) return Fail(GUFO_CUDA_INVALID_ARGUMENT, "import_state: null or unknown argument");
  if (layer < a || layer >= b) return Fail(GUFO_CUDA_INVALID_ARGUMENT, "import_state: layer outside the range");
  DeviceScope scope(device);
  if (scope.status != cudaSuccess) return FailCuda(scope.status, "cudaSetDevice");
  const uint32_t i = layer - a;
  const bool linear = layers[i].linear;
  const auto copy = [&](void* dst, const void* src, size_t bytes) -> gufo_cuda_status {
    const cudaError_t e = cudaMemcpy(dst, src, bytes, cudaMemcpyHostToDevice);
    return e == cudaSuccess ? GUFO_CUDA_OK : FailCuda(e, "state import");
  };
  const auto bad = [&](const char* what) { return Fail(GUFO_CUDA_INVALID_ARGUMENT, std::string("import_state: ") + what); };
  switch (kind) {
    case GUFO_CUDA_STAGE_STATE_GDN_CONV:
      if (!linear || rows != 1) return bad("GDN conv needs a GDN layer and rows == 1");
      return copy(s->lin[i].conv, host, size_t{conv_kernel - 1} * channels * 4);
    case GUFO_CUDA_STAGE_STATE_GDN_STATE:
      if (!linear || rows != 1) return bad("GDN state needs a GDN layer and rows == 1");
      return copy(s->lin[i].state, host, size_t{v_heads} * d * d * 4);
    case GUFO_CUDA_STAGE_STATE_KV_K:
    case GUFO_CUDA_STAGE_STATE_KV_V: {
      if (linear || uint64_t{first} + rows > s->max_context) return bad("KV rows outside the session context or a GDN layer");
      __half* dst = kind == GUFO_CUDA_STAGE_STATE_KV_K ? s->att[i].k : s->att[i].v;
      return rows == 0 ? GUFO_CUDA_OK : copy(dst + size_t{first} * kv_dim, host, size_t{rows} * kv_dim * 2);
    }
    case GUFO_CUDA_STAGE_STATE_INDEX_KEYS: {
      if (linear || rows > s->capacity) return bad("indexer rows do not fit the raw key ring or a GDN layer");
      for (uint32_t r = 0; r < rows;) {
        const uint32_t slot = (first + r) % s->capacity;
        const uint32_t run = std::min(rows - r, s->capacity - slot);
        const gufo_cuda_status st_ = copy(s->att[i].index_k + size_t{slot} * idx_dim,
                                          static_cast<const float*>(host) + size_t{r} * idx_dim, size_t{run} * idx_dim * 4);
        if (st_ != GUFO_CUDA_OK) return st_;
        r += run;
      }
      return GUFO_CUDA_OK;
    }
    case GUFO_CUDA_STAGE_STATE_BLOCK_KEYS:
      if (linear || uint64_t{first} + rows > size_t{s->max_context} / ratio + 1) return bad("pooled block rows outside the session or a GDN layer");
      return rows == 0 ? GUFO_CUDA_OK : copy(s->att[i].block_k + size_t{first} * idx_dim, host, size_t{rows} * idx_dim * 2);
    default:
      return bad("unknown state kind");
  }
}

gufo_cuda_status gufo_cuda_stage::SetPosition(gufo_cuda_stage_session* s, uint32_t position, uint32_t blocks) {
  if (s == nullptr || s != session) return Fail(GUFO_CUDA_INVALID_ARGUMENT, "set_position: unknown session");
  if (position > s->max_context || (ratio != 0 && blocks > position / ratio))
    return Fail(GUFO_CUDA_INVALID_ARGUMENT, "set_position: position or block count out of range");
  s->position = position;
  s->blocks = blocks;
  s->spec_base = position;
  s->spec_n = 0;
  return GUFO_CUDA_OK;
}

gufo_cuda_status gufo_cuda_stage::ResetSession(gufo_cuda_stage_session* s) {
  if (poisoned) return Fail(GUFO_CUDA_DEVICE_LOST, "stage poisoned by an earlier CUDA failure: " + error);
  if (s == nullptr || s != session) return Fail(GUFO_CUDA_INVALID_ARGUMENT, "reset_session: unknown session");
  WideFlush();
  DeviceScope scope(device);
  if (scope.status != cudaSuccess) return FailCuda(scope.status, "cudaSetDevice");
  const size_t conv_elems = size_t{conv_kernel - 1} * channels;
  const size_t state_elems = size_t{v_heads} * d * d;
  for (uint32_t i = 0; i < b - a; ++i) {
    if (!layers[i].linear) continue;
    cudaError_t e;
    if ((e = cudaMemsetAsync(s->lin[i].conv, 0, conv_elems * 4, stream)) != cudaSuccess ||
        (e = cudaMemsetAsync(s->lin[i].state, 0, state_elems * 4, stream)) != cudaSuccess)
      return FailCuda(e, "session reset");
  }
  const cudaError_t e = cudaStreamSynchronize(stream);
  if (e != cudaSuccess) return FailCuda(e, "session reset sync");
  s->position = s->blocks = s->spec_base = s->spec_n = 0;
  return GUFO_CUDA_OK;
}

// ------------------------------------------------------------------------------------------------ passes

gufo_cuda_status gufo_cuda_stage::Forward(gufo_cuda_stage_session* s, uint32_t n, const uint32_t* positions, const float* in,
                                          float* out, uint32_t flags) {
  if (poisoned) return Fail(GUFO_CUDA_DEVICE_LOST, "stage poisoned by an earlier CUDA failure: " + error);
  if (s == nullptr || s != session || in == nullptr || out == nullptr || positions == nullptr)
    return Fail(GUFO_CUDA_INVALID_ARGUMENT, "forward: null or unknown argument");
  if (n == 0 || n > kMaxRows)
    return Fail(GUFO_CUDA_UNSUPPORTED_SHAPE, "forward: " + std::to_string(n) + " rows (the stage runs 1..8 rows per call)");
  const uint32_t start = s->position;
  for (uint32_t i = 0; i < n; ++i)
    if (positions[i] != start + i)
      return Fail(GUFO_CUDA_INVALID_ARGUMENT, "forward: positions must continue the session (expected " +
                                                  std::to_string(start + i) + ", got " + std::to_string(positions[i]) + ")");
  if (start + n > s->max_context) return Fail(GUFO_CUDA_UNSUPPORTED_SHAPE, "forward: session context is full");
  const bool spec = (flags & GUFO_CUDA_STAGE_FORWARD_SPECULATIVE) != 0;
  const bool sparse = ratio > 0 && start + n > top_k;
  const uint32_t complete = ratio > 0 ? (start + n) / ratio : 0;
  const uint32_t pool_grid = sparse && complete > s->blocks ? complete - s->blocks : 0;

  DeviceScope scope(device);
  if (scope.status != cudaSuccess) return FailCuda(scope.status, "cudaSetDevice");
  ctl_host->position = start;
  ctl_host->blocks = s->blocks;
  std::memcpy(pin_in, in, size_t{n} * hc_dim * 4);
  cudaError_t e;
  if ((e = cudaMemcpyAsync(ctl, ctl_host, sizeof(Control), cudaMemcpyHostToDevice, stream)) != cudaSuccess ||
      (e = cudaMemcpyAsync(res, pin_in, size_t{n} * hc_dim * 4, cudaMemcpyHostToDevice, stream)) != cudaSuccess ||
      (e = cudaEventRecord(ev0, stream)) != cudaSuccess)
    return FailCuda(e, "forward input");

  xn_q8_ready = false;
  for (uint32_t il = a; il < b; ++il) {
    const LayerDev& l = layers[il - a];
    bool forced = false;
    if (teacher != nullptr && il != a) {
      if ((e = cudaMemcpyAsync(res, teacher + size_t{il - 1 - a} * kMaxRows * hc_dim, size_t{n} * hc_dim * 4,
                               cudaMemcpyHostToDevice, stream)) != cudaSuccess)
        return FailCuda(e, "teacher residual");
      forced = true;
    }
    if (!HcMix(l.hc_attn, il != a && !forced, n)) return error.empty() ? Fail(GUFO_CUDA_INTERNAL, "mixer failed") : GUFO_CUDA_INTERNAL;
    DebugSub(il, 0, mixed, n, hidden);
    const bool ok = l.linear ? LinearBlock(l, s, il, n, spec) : AttentionBlock(l, s, il, n, sparse, pool_grid);
    if (!ok) return GUFO_CUDA_INTERNAL;
    DebugSub(il, 1, block_out, n, hidden);
    Combine(l.hc_ffn.norm.f32(), n);
    DebugSub(il, 2, res, n, hc_dim);
    if (!HcMix(l.hc_ffn, true, n)) return GUFO_CUDA_INTERNAL;
    DebugSub(il, 3, mixed, n, hidden);
    if (!Moe(l, n)) return GUFO_CUDA_INTERNAL;
    DebugSub(il, 4, block_out, n, hidden);
    DebugSub(il, 5, reinterpret_cast<const float*>(ids), n, used);
    DebugSub(il, 6, router, n, experts + 1);
    if (sub_pin != nullptr && il == sub_layer) {  // contiguous: expert intermediates and the shared expert
      const size_t slot = size_t{kMaxRows} * hc_dim;
      (void)cudaMemcpyAsync(sub_pin + 7 * slot, gate_e, std::min(slot, size_t{n} * used * ff) * 4, cudaMemcpyDeviceToHost, stream);
      (void)cudaMemcpyAsync(sub_pin + 8 * slot, down_e, std::min(slot, size_t{n} * used * hidden) * 4, cudaMemcpyDeviceToHost, stream);
      (void)cudaMemcpyAsync(sub_pin + 9 * slot, shexp_out, size_t{n} * hidden * 4, cudaMemcpyDeviceToHost, stream);
    }
    Combine(il + 1 < b ? layers[il + 1 - a].hc_attn.norm.f32() : nullptr, n);
    if (dbg_pin != nullptr) {
      // Debugging aid: the residual after this layer. Layer il + 1's mixer norm is already in xn, res is settled.
      if ((e = cudaMemcpyAsync(dbg_pin + size_t{il - a} * kMaxRows * hc_dim, res, size_t{n} * hc_dim * 4,
                               cudaMemcpyDeviceToHost, stream)) != cudaSuccess)
        return FailCuda(e, "debug layer copy");
    }
  }
  if ((e = cudaGetLastError()) != cudaSuccess) {
    (void)cudaStreamSynchronize(stream);
    return FailCuda(e, "forward launch");
  }
  if ((e = cudaEventRecord(ev1, stream)) != cudaSuccess ||
      (e = cudaMemcpyAsync(pin_out, res, size_t{n} * hc_dim * 4, cudaMemcpyDeviceToHost, stream)) != cudaSuccess ||
      (e = cudaStreamSynchronize(stream)) != cudaSuccess)
    return FailCuda(e, "forward");
  std::memcpy(out, pin_out, size_t{n} * hc_dim * 4);
  if (dbg_pin != nullptr && dbg_host != nullptr)
    for (uint32_t i = 0; i < b - a; ++i)
      std::memcpy(dbg_host + size_t{i} * kMaxRows * hc_dim, dbg_pin + size_t{i} * kMaxRows * hc_dim, size_t{n} * hc_dim * 4);
  if (sub_pin != nullptr && sub_host != nullptr)
    std::memcpy(sub_host, sub_pin, size_t{10} * kMaxRows * hc_dim * 4);
  float ms = 0.0F;
  if (cudaEventElapsedTime(&ms, ev0, ev1) == cudaSuccess) {
    stats.timed_forwards[n] += 1;
    stats.gpu_us_total[n] += static_cast<double>(ms) * 1000.0;
  }
  stats.forwards += 1;
  stats.rows += n;
  s->position = start + n;
  if (sparse) s->blocks = complete;
  s->spec_base = start;
  s->spec_n = spec ? n : 0;
  return GUFO_CUDA_OK;
}

gufo_cuda_status gufo_cuda_stage::Rollback(gufo_cuda_stage_session* s, uint32_t keep) {
  if (poisoned) return Fail(GUFO_CUDA_DEVICE_LOST, "stage poisoned by an earlier CUDA failure: " + error);
  if (s == nullptr || s != session) return Fail(GUFO_CUDA_INVALID_ARGUMENT, "rollback: unknown session");
  const uint32_t n = s->spec_n;
  if (n == 0 || keep == 0 || keep > n) return Fail(GUFO_CUDA_INVALID_ARGUMENT, "rollback outside the pending speculative batch");
  s->spec_n = 0;
  if (keep == n) return GUFO_CUDA_OK;
  DeviceScope scope(device);
  if (scope.status != cudaSuccess) return FailCuda(scope.status, "cudaSetDevice");
  const size_t conv_elems = size_t{conv_kernel - 1} * channels;
  for (uint32_t i = 0; i < b - a; ++i) {
    if (!layers[i].linear) continue;
    auto& l = s->lin[i];
    rk::RestoreGdnState(l.state, l.state_snap, keep, k_heads, v_heads, stream);
    const cudaError_t e = cudaMemcpyAsync(l.conv, l.conv_snap.rows[keep - 1], conv_elems * 4, cudaMemcpyDeviceToDevice, stream);
    if (e != cudaSuccess) return FailCuda(e, "rollback copy");
  }
  cudaError_t e = cudaGetLastError();
  if (e == cudaSuccess) e = cudaStreamSynchronize(stream);
  if (e != cudaSuccess) return FailCuda(e, "rollback");
  s->position = s->spec_base + keep;
  s->blocks = ratio == 0 ? 0 : std::min(s->blocks, s->position / ratio);
  return GUFO_CUDA_OK;
}

void gufo_cuda_stage::Destroy() {
  DeviceScope scope(device);
  if (stream != nullptr) (void)cudaStreamSynchronize(stream);
  WideFlush();
  ProfSummary();
  for (cudaEvent_t* ev : {&up_done, &snap_done, &down_done[0], &down_done[1], &down_done[2]})
    if (*ev != nullptr) (void)cudaEventDestroy(*ev), *ev = nullptr;
  for (cudaStream_t* st : {&up_stream, &down_stream})
    if (*st != nullptr) (void)cudaStreamDestroy(*st), *st = nullptr;
  for (const HostRange& r : registered) (void)cudaHostUnregister(r.p);
  registered.clear();
  if (wpin_in != nullptr) (void)cudaFreeHost(wpin_in);
  if (wpin_out != nullptr) (void)cudaFreeHost(wpin_out);
  wpin_in = wpin_out = nullptr;
  if (w.counts_host != nullptr) (void)cudaFreeHost(w.counts_host);
  if (w.tiles_host != nullptr) (void)cudaFreeHost(w.tiles_host);
  w.counts_host = nullptr;
  w.tiles_host = nullptr;
  if (w.counts_ready != nullptr) (void)cudaEventDestroy(w.counts_ready);
  w.counts_ready = nullptr;
  for (cudaEvent_t ev : prof_ev) (void)cudaEventDestroy(ev);
  prof_ev.clear();
  if (session != nullptr) {
    for (void* p : session->allocations) (void)cudaFree(p);
    delete session;
    session = nullptr;
  }
  if (stream != nullptr) qwen4exp_mmq_release_stream(stream);
  for (void* p : allocations) (void)cudaFree(p);
  allocations.clear();
  if (dbg_pin != nullptr) (void)cudaFreeHost(dbg_pin);
  dbg_pin = nullptr;
  if (sub_pin != nullptr) (void)cudaFreeHost(sub_pin);
  sub_pin = nullptr;
  if (pin_in != nullptr) (void)cudaFreeHost(pin_in);
  if (pin_out != nullptr) (void)cudaFreeHost(pin_out);
  if (ctl_host != nullptr) (void)cudaFreeHost(ctl_host);
  pin_in = pin_out = nullptr;
  ctl_host = nullptr;
  if (ev0 != nullptr) (void)cudaEventDestroy(ev0);
  if (ev1 != nullptr) (void)cudaEventDestroy(ev1);
  if (stream != nullptr) (void)cudaStreamDestroy(stream);
  stream = nullptr;
}

// ------------------------------------------------------------------------------------------------ ABI

namespace gufo::cuda::plugin_internal {
namespace {

using Stage = gufo_cuda_stage;
using Session = gufo_cuda_stage_session;

template <class F>
gufo_cuda_status Guarded(Stage* s, F&& f) {
  try {
    return f();
  } catch (const std::exception& ex) {
    return s->Fail(GUFO_CUDA_INTERNAL, std::string("exception in CUDA layer stage: ") + ex.what());
  } catch (...) {
    return s->Fail(GUFO_CUDA_INTERNAL, "unknown exception in CUDA layer stage");
  }
}

void OpDestroy(Stage* s) {
  if (s == nullptr) return;
  try {
    s->Destroy();
  } catch (...) {
  }
  delete s;
}
gufo_cuda_status OpCreateSession(Stage* s, uint32_t max_context, Session** out) {
  if (s == nullptr || out == nullptr) return GUFO_CUDA_INVALID_ARGUMENT;
  return Guarded(s, [&] { return s->CreateSession(max_context, out); });
}
void OpDestroySession(Stage* s, Session* session) {
  if (s == nullptr) return;
  try {
    s->DestroySession(session);
  } catch (...) {
  }
}
gufo_cuda_status OpReset(Stage* s, Session* session) {
  if (s == nullptr) return GUFO_CUDA_INVALID_ARGUMENT;
  return Guarded(s, [&] { return s->ResetSession(session); });
}
gufo_cuda_status OpForward(Stage* s, Session* session, uint32_t n, const uint32_t* positions, const float* in, float* out,
                           uint32_t flags) {
  if (s == nullptr) return GUFO_CUDA_INVALID_ARGUMENT;
  return Guarded(s, [&] { return s->Forward(session, n, positions, in, out, flags); });
}
gufo_cuda_status OpRollback(Stage* s, Session* session, uint32_t keep) {
  if (s == nullptr) return GUFO_CUDA_INVALID_ARGUMENT;
  return Guarded(s, [&] { return s->Rollback(session, keep); });
}
gufo_cuda_status OpPosition(const Stage* s, const Session* session, uint32_t* out) {
  if (s == nullptr || session == nullptr || out == nullptr || session != s->session) return GUFO_CUDA_INVALID_ARGUMENT;
  *out = session->position;
  return GUFO_CUDA_OK;
}
gufo_cuda_status OpSetDebug(Stage* s, float* dst) {
  if (s == nullptr) return GUFO_CUDA_INVALID_ARGUMENT;
  return Guarded(s, [&]() -> gufo_cuda_status {
    st::DeviceScope scope(s->device);
    s->dbg_host = dst;
    if (dst != nullptr && s->dbg_pin == nullptr) {
      const cudaError_t e = cudaHostAlloc(reinterpret_cast<void**>(&s->dbg_pin),
                                          size_t{s->b - s->a} * kMaxRows * s->hc_dim * 4, cudaHostAllocPortable);
      if (e != cudaSuccess) return s->FailCuda(e, "debug buffer");
    }
    if (dst == nullptr && s->dbg_pin != nullptr) {
      (void)cudaStreamSynchronize(s->stream);
      (void)cudaFreeHost(s->dbg_pin);
      s->dbg_pin = nullptr;
    }
    return GUFO_CUDA_OK;
  });
}
gufo_cuda_status OpSetTeacher(Stage* s, const float* src) {
  if (s == nullptr) return GUFO_CUDA_INVALID_ARGUMENT;
  s->teacher = src;
  return GUFO_CUDA_OK;
}
gufo_cuda_status OpSetSub(Stage* s, uint32_t layer, float* dst) {
  if (s == nullptr) return GUFO_CUDA_INVALID_ARGUMENT;
  return Guarded(s, [&]() -> gufo_cuda_status {
    st::DeviceScope scope(s->device);
    if (dst != nullptr && (layer < s->a || layer >= s->b)) return s->Fail(GUFO_CUDA_INVALID_ARGUMENT, "debug layer outside the range");
    s->sub_host = dst;
    s->sub_layer = layer;
    if (dst != nullptr && s->sub_pin == nullptr) {
      const cudaError_t e = cudaHostAlloc(reinterpret_cast<void**>(&s->sub_pin), size_t{10} * kMaxRows * s->hc_dim * 4, cudaHostAllocPortable);
      if (e != cudaSuccess) return s->FailCuda(e, "debug buffer");
    }
    if (dst == nullptr && s->sub_pin != nullptr) {
      (void)cudaStreamSynchronize(s->stream);
      (void)cudaFreeHost(s->sub_pin);
      s->sub_pin = nullptr;
    }
    return GUFO_CUDA_OK;
  });
}
gufo_cuda_status OpImport(Stage* s, Session* session, uint32_t layer, uint32_t kind, uint32_t first, uint32_t rows, const void* host) {
  if (s == nullptr) return GUFO_CUDA_INVALID_ARGUMENT;
  return Guarded(s, [&] { return s->ImportState(session, layer, kind, first, rows, host); });
}
gufo_cuda_status OpSetPosition(Stage* s, Session* session, uint32_t position, uint32_t blocks) {
  if (s == nullptr) return GUFO_CUDA_INVALID_ARGUMENT;
  return Guarded(s, [&] { return s->SetPosition(session, position, blocks); });
}
gufo_cuda_status OpForwardWide(Stage* s, Session* session, uint32_t n, const uint32_t* positions, const float* in, float* out,
                               uint32_t flags) {
  if (s == nullptr) return GUFO_CUDA_INVALID_ARGUMENT;
  return Guarded(s, [&] { return s->ForwardWide(session, n, positions, in, out, flags); });
}
gufo_cuda_status OpRegisterHost(Stage* s, void* ptr, uint64_t bytes) {
  if (s == nullptr) return GUFO_CUDA_INVALID_ARGUMENT;
  return Guarded(s, [&] { return s->RegisterHost(ptr, bytes); });
}
void OpUnregisterHost(Stage* s, void* ptr) {
  if (s == nullptr) return;
  try {
    s->UnregisterHost(ptr);
  } catch (...) {
  }
}
uint32_t OpMaxWideRows(const Stage* s) { return s != nullptr ? s->wide_rows : 0; }
gufo_cuda_status OpForwardWideOverlap(Stage* s, Session* session, uint32_t n, const uint32_t* positions, const float* in,
                                      float* out, const float* next_in, uint32_t next_rows, const uint32_t* next_ready, uint32_t slot) {
  if (s == nullptr || slot > 2) return GUFO_CUDA_INVALID_ARGUMENT;
  return Guarded(s, [&] { return s->ForwardWide(session, n, positions, in, out, 0, next_in, next_rows, next_ready, static_cast<int>(slot));
  });
}
gufo_cuda_status OpWideWait(Stage* s, uint32_t slot) {
  if (s == nullptr || slot > 2) return GUFO_CUDA_INVALID_ARGUMENT;
  return s->WideWait(slot);
}
void OpWideFlush(Stage* s) {
  if (s != nullptr) s->WideFlush();
}
const char* OpLastError(const Stage* s) { return s != nullptr ? s->error.c_str() : ""; }
uint64_t OpResident(const Stage* s) { return s != nullptr ? s->bytes + (s->session != nullptr ? s->session->bytes : 0) : 0; }
gufo_cuda_status OpStats(const Stage* s, gufo_cuda_stage_stats* out) {
  if (s == nullptr || out == nullptr || out->size < offsetof(gufo_cuda_stage_stats, session_bytes) + sizeof(out->session_bytes))
    return GUFO_CUDA_INVALID_ARGUMENT;
  const uint32_t size = out->size;
  gufo_cuda_stage_stats copy = s->stats;
  std::memset(out, 0, size);
  std::memcpy(out, &copy, std::min<size_t>(size, sizeof(copy)));
  out->size = size;
  if (size >= offsetof(gufo_cuda_stage_stats, wide_scratch_bytes) + sizeof(out->wide_scratch_bytes))
    out->wide_scratch_bytes = s->wide_scratch;
  out->resident_bytes = s->bytes + (s->session != nullptr ? s->session->bytes : 0);
  out->session_bytes = s->session != nullptr ? s->session->bytes : 0;
  return GUFO_CUDA_OK;
}

const gufo_cuda_stage_ops kStageOps = {
    /*size*/ sizeof(gufo_cuda_stage_ops),
    /*destroy*/ &OpDestroy,
    /*create_session*/ &OpCreateSession,
    /*destroy_session*/ &OpDestroySession,
    /*reset_session*/ &OpReset,
    /*forward*/ &OpForward,
    /*rollback*/ &OpRollback,
    /*session_position*/ &OpPosition,
    /*last_error*/ &OpLastError,
    /*resident_bytes*/ &OpResident,
    /*get_stats*/ &OpStats,
    /*set_debug_layers*/ &OpSetDebug,
    /*set_debug_sublayer*/ &OpSetSub,
    /*import_state*/ &OpImport,
    /*set_position*/ &OpSetPosition,
    /*set_teacher_layers*/ &OpSetTeacher,
    /*reserved*/ {nullptr, nullptr, nullptr},
    /*forward_wide*/ &OpForwardWide,
    /*register_host_buffer*/ &OpRegisterHost,
    /*unregister_host_buffer*/ &OpUnregisterHost,
    /*max_wide_rows*/ &OpMaxWideRows,
    /*forward_wide_overlap*/ &OpForwardWideOverlap,
    /*wide_wait*/ &OpWideWait,
    /*wide_flush*/ &OpWideFlush,
};

}  // namespace

gufo_cuda_status CreateLayerStage(const void* config, void** out_stage, std::string* error) {
  try {
    const auto* c = static_cast<const gufo_cuda_stage_config*>(config);
    if (c == nullptr || out_stage == nullptr ||
        c->size < offsetof(gufo_cuda_stage_config, out_ops) + sizeof(c->out_ops) || c->out_ops == nullptr) {
      *error = "create_layer_stage: null argument or config too small";
      return GUFO_CUDA_INVALID_ARGUMENT;
    }
    *out_stage = nullptr;
    auto* s = new Stage();
    const gufo_cuda_status status = s->Build(c);
    if (status != GUFO_CUDA_OK) {
      *error = s->error;
      OpDestroy(s);
      return status;
    }
    *c->out_ops = &kStageOps;
    *out_stage = s;
    return GUFO_CUDA_OK;
  } catch (const std::exception& ex) {
    *error = std::string("exception in CUDA layer stage: ") + ex.what();
    return GUFO_CUDA_INTERNAL;
  } catch (...) {
    *error = "unknown exception in CUDA layer stage";
    return GUFO_CUDA_INTERNAL;
  }
}

gufo_cuda_status PlanLayerStage(const void* config, void* out_plan, std::string* error) {
  try {
    const auto* c = static_cast<const gufo_cuda_stage_config*>(config);
    auto* out = static_cast<gufo_cuda_stage_memory_plan*>(out_plan);
    if (c == nullptr || out == nullptr || c->size < offsetof(gufo_cuda_stage_config, out_ops) + sizeof(c->out_ops) ||
        out->size < offsetof(gufo_cuda_stage_memory_plan, alloc_granularity) + sizeof(out->alloc_granularity)) {
      *error = "plan_layer_stage: null argument or struct too small";
      return GUFO_CUDA_INVALID_ARGUMENT;
    }
    Stage s;
    if (const gufo_cuda_status g = s.SetGeometry(c); g != GUFO_CUDA_OK) {
      *error = s.error;
      return g;
    }
    s.counting = true;
    cudaError_t e = s.ScratchLayout();
    out->scratch_bytes = s.counted;
    out->wide_scratch_bytes = 0;
    if (e == cudaSuccess && s.wide_rows != 0) {
      if (s.wide_rows < 96 || s.wide_rows > 16384 || s.wide_rows % 4 != 0) {
        *error = "layer stage: max_wide_rows must be 96..16384 and a multiple of 4";
        return GUFO_CUDA_INVALID_ARGUMENT;
      }
      const uint64_t before = s.counted;
      e = s.WideLayout(c);
      out->wide_scratch_bytes = s.counted - before + gufo::cuda::plugin_internal::stage::kCopyStreamBytes;
    }
    if (e != cudaSuccess) {
      *error = "plan_layer_stage: layout failed";
      return GUFO_CUDA_INTERNAL;
    }
    out->mmq_pool_bytes = kMmqPoolBytes;
    out->session_linear_bytes = s.SessionBytes(s.max_context, true);
    out->session_attention_bytes = s.SessionBytes(s.max_context, false);
    out->weight_align = kAlign;
    out->weight_tail = kTail;
    out->alloc_granularity = kGranule;
    return GUFO_CUDA_OK;
  } catch (const std::exception& ex) {
    *error = std::string("exception in CUDA layer stage plan: ") + ex.what();
    return GUFO_CUDA_INTERNAL;
  } catch (...) {
    *error = "unknown exception in CUDA layer stage plan";
    return GUFO_CUDA_INTERNAL;
  }
}

}  // namespace gufo::cuda::plugin_internal

#include "src/runtime/cuda/plugin/layer_stage_wide.inc"
