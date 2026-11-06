#include <hip/hip_bfloat16.h>
#include <hip/hip_runtime.h>
#include <hipblas/hipblas.h>
#include <openssl/evp.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <list>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <tuple>
#include <unordered_map>
#include <utility>

#include "src/core/embedding_cache_settings.hpp"
#include "src/core/gguf_reader.hpp"
#include "src/core/hip/host_allocations.hpp"
#include "src/core/hip/managed_alloc.hpp"
#include "src/core/logging/logging.hpp"
#include "src/families/qwen/kernels/ops/gemm.hpp"
#include "src/families/qwen/vision/embedding_disk_cache.hpp"
#include "src/families/qwen/vision/encoder.hpp"

namespace gufo::models::qwen::vision {
namespace {
using Bf16 = hip_bfloat16;
constexpr unsigned kHidden = 1152;
constexpr unsigned kHeads = 16;
constexpr unsigned kHeadDim = 72;
constexpr unsigned kFfn = 4304;
constexpr unsigned kMergeHidden = kHidden * 4;
constexpr unsigned kPatchDim = 3 * 2 * 16 * 16;
constexpr unsigned kThreads = 256;

void Check(hipError_t error) {
  if (error != hipSuccess)
    throw std::runtime_error(hipGetErrorString(error));
}
void CheckBlas(hipblasStatus_t status) {
  if (status != HIPBLAS_STATUS_SUCCESS) {
    throw std::runtime_error("vision hipBLAS failure: " +
                             std::to_string(status));
  }
}

struct Allocation {
  void* data{nullptr};
  Allocation() = default;
  explicit Allocation(std::size_t bytes) { Check(hipMalloc(&data, bytes)); }
  static Allocation Weight(std::size_t bytes) {
    // Keep the copied weights in the device heap when its reserve permits.
    // Movable managed pages can evict text inference queues even when no
    // image request is using this sidecar.
    Allocation allocation;
    Check(gufo::hip::AllocateDevice(&allocation.data, bytes));
    return allocation;
  }
  ~Allocation() {
    if (data != nullptr)
      (void)hipFree(data);
  }
  Allocation(const Allocation&) = delete;
  Allocation& operator=(const Allocation&) = delete;
  Allocation(Allocation&& other) noexcept
      : data(std::exchange(other.data, nullptr)) {}
  Allocation& operator=(Allocation&& other) noexcept {
    if (this != &other) {
      if (data != nullptr)
        (void)hipFree(data);
      data = std::exchange(other.data, nullptr);
    }
    return *this;
  }
  template<class T>
  T* As() const {
    return static_cast<T*>(data);
  }
};

// Pageable async copies leave the source ranges registered in ROCr's SVM
// cache. Moving those file/heap pages can then evict unrelated text queues
// long after upload. Copy through one bounded, explicitly owned host buffer.
class PinnedUpload {
public:
  explicit PinnedUpload(hipStream_t stream, std::size_t bytes = kBytes)
      : capacity_(std::min(bytes, kBytes)), stream_(stream) {
    Check(allocations_.Allocate(&data_, capacity_));
  }
  PinnedUpload(const PinnedUpload&) = delete;
  PinnedUpload& operator=(const PinnedUpload&) = delete;

  void Copy(void* destination, const void* source, std::size_t bytes) {
    auto* out = static_cast<std::byte*>(destination);
    const auto* in = static_cast<const std::byte*>(source);
    for (std::size_t offset = 0; offset < bytes;) {
      const auto count = std::min(capacity_, bytes - offset);
      std::memcpy(data_, in + offset, count);
      Check(hipMemcpyAsync(out + offset, data_, count, hipMemcpyHostToDevice,
                           stream_));
      // The next CPU copy must not overwrite a buffer still read by the GPU.
      Check(hipStreamSynchronize(stream_));
      offset += count;
    }
  }

private:
  static constexpr std::size_t kBytes = 16ULL << 20;
  gufo::hip::HostAllocations allocations_;
  void* data_{nullptr};
  std::size_t capacity_;
  hipStream_t stream_;
};

__device__ __forceinline__ float Round(float x) {
  return static_cast<float>(Bf16(x));
}

__global__ void Patchify(const std::uint8_t* pixels, Bf16* patches,
                         unsigned width, unsigned grid_width, unsigned count) {
  const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= count * kPatchDim)
    return;
  const unsigned patch = i / kPatchDim;
  const unsigned element = i % kPatchDim;
  const unsigned merge = patch / 4;
  const unsigned y = (merge / (grid_width / 2)) * 2 + (patch % 4) / 2;
  const unsigned x = (merge % (grid_width / 2)) * 2 + patch % 2;
  const unsigned channel = element / (2 * 16 * 16);
  const unsigned spatial = element % (16 * 16);
  const unsigned pixel =
      ((y * 16 + spatial / 16) * width + x * 16 + spatial % 16) * 3;
  // Match rescale_and_normalize: multiply by 1/255 then subtract/divide.
  patches[i] = Bf16(
      (static_cast<float>(pixels[pixel + channel]) * (1.0F / 255.0F) - 0.5F) /
      0.5F);
}

__global__ void PatchPosition(float* hidden, const float* bias,
                              const float* positions, unsigned grid_height,
                              unsigned grid_width, unsigned count) {
  const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= count * kHidden)
    return;
  const unsigned patch = i / kHidden;
  const unsigned dim = i % kHidden;
  const unsigned merge = patch / 4;
  const unsigned y = (merge / (grid_width / 2)) * 2 + (patch % 4) / 2;
  const unsigned x = (merge % (grid_width / 2)) * 2 + patch % 2;
  const float fy = static_cast<float>(y) * (47.0F / (grid_height - 1));
  const float fx = static_cast<float>(x) * (47.0F / (grid_width - 1));
  const unsigned y0 = min(static_cast<unsigned>(fy), 47U);
  const unsigned x0 = min(static_cast<unsigned>(fx), 47U);
  const unsigned y1 = min(y0 + 1, 47U);
  const unsigned x1 = min(x0 + 1, 47U);
  const float wy = fy - y0;
  const float wx = fx - x0;
  // The reference sums four interpolation products in this order.
  float position =
      positions[(y0 * 48 + x0) * kHidden + dim] * ((1 - wy) * (1 - wx));
  position += positions[(y0 * 48 + x1) * kHidden + dim] * ((1 - wy) * wx);
  position += positions[(y1 * 48 + x0) * kHidden + dim] * (wy * (1 - wx));
  position += positions[(y1 * 48 + x1) * kHidden + dim] * (wy * wx);
  hidden[i] = Round(Round(Round(hidden[i]) + bias[dim]) + Round(position));
}

__global__ void LayerNorm(const float* input, Bf16* output, const float* weight,
                          const float* bias, unsigned width) {
  const unsigned row = blockIdx.x;
  __shared__ float sum[kThreads];
  float value = 0;
  for (unsigned j = threadIdx.x; j < width; j += kThreads)
    value += input[row * width + j];
  sum[threadIdx.x] = value;
  __syncthreads();
  for (unsigned stride = kThreads / 2; stride > 0; stride /= 2) {
    if (threadIdx.x < stride)
      sum[threadIdx.x] += sum[threadIdx.x + stride];
    __syncthreads();
  }
  const float mean = sum[0] / width;
  __syncthreads();
  value = 0;
  for (unsigned j = threadIdx.x; j < width; j += kThreads) {
    const float centered = input[row * width + j] - mean;
    value += centered * centered;
  }
  sum[threadIdx.x] = value;
  __syncthreads();
  for (unsigned stride = kThreads / 2; stride > 0; stride /= 2) {
    if (threadIdx.x < stride)
      sum[threadIdx.x] += sum[threadIdx.x + stride];
    __syncthreads();
  }
  const float scale = rsqrtf(sum[0] / width + 1e-6F);
  for (unsigned j = threadIdx.x; j < width; j += kThreads) {
    output[row * width + j] =
        Bf16((input[row * width + j] - mean) * scale * weight[j] + bias[j]);
  }
}

__global__ void BiasResidual(float* hidden, const float* projection,
                             const float* bias, unsigned size, unsigned width) {
  const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < size)
    hidden[i] = Round(hidden[i] + Round(projection[i] + bias[i % width]));
}

__global__ void Activate(const float* input, const float* bias, Bf16* output,
                         unsigned size, unsigned width, bool approximate) {
  const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= size)
    return;
  const float x = Round(input[i] + bias[i % width]);
  const float gelu = approximate
                         ? 0.5F * x *
                               (1.0F + tanhf(0.7978845608028654F *
                                             (x + 0.044715F * x * x * x)))
                         : 0.5F * x * (1.0F + erff(x * 0.7071067811865475F));
  output[i] = Bf16(gelu);
}

__global__ void QkvRope(const float* input, const float* bias, Bf16* q, Bf16* k,
                        Bf16* v, unsigned count, unsigned grid_width) {
  const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= count * kHidden)
    return;
  const unsigned token = i / kHidden;
  const unsigned head = (i % kHidden) / kHeadDim;
  const unsigned d = i % kHeadDim;
  const unsigned pair = d % (kHeadDim / 2);
  const unsigned merge = token / 4;
  const unsigned y = (merge / (grid_width / 2)) * 2 + (token % 4) / 2;
  const unsigned x = (merge % (grid_width / 2)) * 2 + token % 2;
  const unsigned position = pair < kHeadDim / 4 ? y : x;
  const float angle =
      position / powf(10000.0F, static_cast<float>(pair % (kHeadDim / 4)) /
                                    (kHeadDim / 4));
  const float cosine = cosf(angle);
  const float sine = sinf(angle);
  const unsigned first = head * kHeadDim + pair;
  const unsigned base = token * 3 * kHidden;
  const float q0 = Round(input[base + first] + bias[first]);
  const float q1 =
      Round(input[base + first + kHeadDim / 2] + bias[first + kHeadDim / 2]);
  const float k0 = Round(input[base + kHidden + first] + bias[kHidden + first]);
  const float k1 = Round(input[base + kHidden + first + kHeadDim / 2] +
                         bias[kHidden + first + kHeadDim / 2]);
  const unsigned target = (head * count + token) * kHeadDim + d;
  q[target] = Bf16(d < kHeadDim / 2 ? q0 * cosine - q1 * sine
                                    : q1 * cosine + q0 * sine);
  k[target] = Bf16(d < kHeadDim / 2 ? k0 * cosine - k1 * sine
                                    : k1 * cosine + k0 * sine);
  v[target] = Bf16(input[base + 2 * kHidden + head * kHeadDim + d] +
                   bias[2 * kHidden + head * kHeadDim + d]);
}

// Keep bounded rows in registers through normalization. Larger rows retain
// the streaming path; caching them would spill and reread private memory.
template<unsigned kValues>
__global__ void Softmax(const float* scores, Bf16* probabilities,
                        unsigned length) {
  const unsigned row = blockIdx.x;
  __shared__ float reduce[kThreads];
  float values[kValues != 0 ? kValues : 1];
  float maximum = -INFINITY;
  if constexpr (kValues != 0) {
#pragma unroll
    for (unsigned j = 0; j < kValues; ++j) {
      const unsigned i = threadIdx.x + j * kThreads;
      values[j] =
          i < length
              ? Round(Round(scores[row * length + i]) * 0.1178511301977579F)
              : -INFINITY;
      maximum = fmaxf(maximum, values[j]);
    }
  } else {
    for (unsigned i = threadIdx.x; i < length; i += kThreads) {
      maximum = fmaxf(maximum, Round(Round(scores[row * length + i]) *
                                     0.1178511301977579F));
    }
  }
  reduce[threadIdx.x] = maximum;
  __syncthreads();
  for (unsigned stride = kThreads / 2; stride; stride /= 2) {
    if (threadIdx.x < stride)
      reduce[threadIdx.x] =
          fmaxf(reduce[threadIdx.x], reduce[threadIdx.x + stride]);
    __syncthreads();
  }
  maximum = reduce[0];
  __syncthreads();
  float sum = 0;
  if constexpr (kValues != 0) {
#pragma unroll
    for (unsigned j = 0; j < kValues; ++j) {
      if (threadIdx.x + j * kThreads < length) {
        values[j] = expf(values[j] - maximum);
        sum += values[j];
        // Limit overlapping exponential temporaries without changing their
        // order. Wider shapes otherwise spill registers on gfx1151.
        if constexpr (kValues > 16)
          __builtin_amdgcn_sched_barrier(0);
      }
    }
  } else {
    for (unsigned i = threadIdx.x; i < length; i += kThreads)
      sum += expf(Round(Round(scores[row * length + i]) * 0.1178511301977579F) -
                  maximum);
  }
  reduce[threadIdx.x] = sum;
  __syncthreads();
  for (unsigned stride = kThreads / 2; stride; stride /= 2) {
    if (threadIdx.x < stride)
      reduce[threadIdx.x] += reduce[threadIdx.x + stride];
    __syncthreads();
  }
  const float inverse = 1.0F / reduce[0];
  if constexpr (kValues != 0) {
#pragma unroll
    for (unsigned j = 0; j < kValues; ++j) {
      const unsigned i = threadIdx.x + j * kThreads;
      if (i < length)
        probabilities[row * length + i] = Bf16(values[j] * inverse);
    }
  } else {
    for (unsigned i = threadIdx.x; i < length; i += kThreads) {
      probabilities[row * length + i] = Bf16(
          expf(Round(Round(scores[row * length + i]) * 0.1178511301977579F) -
               maximum) *
          inverse);
    }
  }
}

__global__ void AttentionRows(const float* input, Bf16* output, unsigned begin,
                              unsigned rows) {
  const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= rows * kHidden)
    return;
  const unsigned token = i / kHidden;
  const unsigned head = (i % kHidden) / kHeadDim;
  const unsigned d = i % kHeadDim;
  output[(begin + token) * kHidden + head * kHeadDim + d] =
      Bf16(input[(head * rows + token) * kHeadDim + d]);
}

__global__ void Finish(float* output, const float* bias, unsigned size,
                       unsigned width) {
  const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < size)
    output[i] = Round(output[i] + bias[i % width]);
}

// Fused (flash-style) attention for the vision tower; tools/bench/vision_fused_attention_test.hip checks it against a CPU reference.
using bf16x16 = __attribute__((ext_vector_type(16))) __bf16;
using f32x8 = __attribute__((ext_vector_type(8))) float;
using u32x4 = __attribute__((ext_vector_type(4))) unsigned;

constexpr unsigned kAttnWaves = 4;                   // waves per block, 16 query rows each
constexpr unsigned kAttnQueries = 16 * kAttnWaves;   // query rows per block
constexpr unsigned kAttnKeys = 64;                   // keys per tile held in LDS (four 16-key WMMA groups)
constexpr unsigned kAttnDim = 80;                    // head dim padded to five 16-wide WMMA steps
constexpr unsigned kKStride = kAttnDim + 8;          // LDS row stride (elements): 16-byte aligned, off bank period
constexpr unsigned kVStride = kAttnKeys + 8;
constexpr unsigned kPStride = kAttnKeys + 8;
constexpr float kLog2e = 1.4426950408889634F;

__device__ __forceinline__ bf16x16 LoadFragment(const unsigned short* p) {
  bf16x16 r;
  __builtin_memcpy(&r, p, sizeof(r));
  return r;
}

// q, k, v: [head][token][72] bf16. out: [token][1152] bf16 (head-major columns), as AttentionRows wrote it.
// One block = 4 waves = 64 query rows of one head. Keys stream through LDS in tiles of 64; scores,
// softmax statistics and the output accumulator never leave registers.
__global__ __launch_bounds__(32 * kAttnWaves) void FusedAttention(
    const unsigned short* __restrict__ q, const unsigned short* __restrict__ k,
    const unsigned short* __restrict__ v, unsigned short* __restrict__ out,
    unsigned count) {
  __shared__ __attribute__((aligned(16))) unsigned short k_tile[kAttnKeys * kKStride];
  __shared__ __attribute__((aligned(16))) unsigned short v_tile[kAttnDim * kVStride];  // [dim][key]
  __shared__ __attribute__((aligned(16))) unsigned short p_tile[kAttnWaves * 16 * kPStride];

  const unsigned head = blockIdx.y;
  const unsigned tid = threadIdx.x;
  const unsigned wave = tid / 32;
  const unsigned lane = tid % 32;
  const unsigned row = lane % 16;   // A row / B column inside a 16x16 tile
  const unsigned half = lane / 16;  // C rows are 2*j + half
  const unsigned query = blockIdx.x * kAttnQueries + wave * 16 + row;
  const std::size_t head_base = static_cast<std::size_t>(head) * count * kHeadDim;

  // Padding columns (dims 72..79) stay zero for the whole kernel.
  for (unsigned idx = tid; idx < kAttnKeys * (kAttnDim - kHeadDim); idx += 32 * kAttnWaves)
    k_tile[(idx / (kAttnDim - kHeadDim)) * kKStride + kHeadDim + idx % (kAttnDim - kHeadDim)] = 0;
  for (unsigned idx = tid; idx < (kAttnDim - kHeadDim) * kAttnKeys; idx += 32 * kAttnWaves)
    v_tile[(kHeadDim + idx / kAttnKeys) * kVStride + idx % kAttnKeys] = 0;

  // This wave's 16 query rows as five A fragments (dims 72..79 are zero).
  bf16x16 qa[5];
#pragma unroll
  for (unsigned s = 0; s < 5; ++s) {
    unsigned short tmp[16];
#pragma unroll
    for (unsigned i = 0; i < 16; ++i) {
      const unsigned d = s * 16 + i;
      tmp[i] = (query < count && d < kHeadDim)
                   ? q[head_base + static_cast<std::size_t>(query) * kHeadDim + d]
                   : 0;
    }
    __builtin_memcpy(&qa[s], tmp, sizeof(tmp));
  }

  f32x8 acc[5];
  float row_max[8], lane_sum[8];  // lane_sum: this lane's share of the row sum, reduced once at the end
#pragma unroll
  for (unsigned t = 0; t < 5; ++t)
    acc[t] = (f32x8){0, 0, 0, 0, 0, 0, 0, 0};
#pragma unroll
  for (unsigned j = 0; j < 8; ++j) {
    row_max[j] = -INFINITY;
    lane_sum[j] = 0;
  }

  unsigned short* my_p = p_tile + wave * 16 * kPStride;

  for (unsigned base = 0; base < count; base += kAttnKeys) {
    __syncthreads();  // previous tile fully consumed (and the padding writes above are visible)
    // 16-byte loads: a row is 144 bytes = nine chunks of eight bf16, 16-byte aligned in global memory.
    for (unsigned c = tid; c < kAttnKeys * (kHeadDim / 8); c += 32 * kAttnWaves) {
      const unsigned key = c / (kHeadDim / 8);
      const unsigned part = c % (kHeadDim / 8);
      u32x4 kv = {0, 0, 0, 0}, vv = {0, 0, 0, 0};
      if (base + key < count) {
        const std::size_t src = head_base + static_cast<std::size_t>(base + key) * kHeadDim + part * 8;
        kv = *reinterpret_cast<const u32x4*>(k + src);
        vv = *reinterpret_cast<const u32x4*>(v + src);
      }
      *reinterpret_cast<u32x4*>(&k_tile[key * kKStride + part * 8]) = kv;
      unsigned short ve[8];
      __builtin_memcpy(ve, &vv, sizeof(ve));
#pragma unroll
      for (unsigned e = 0; e < 8; ++e)
        v_tile[(part * 8 + e) * kVStride + key] = ve[e];
    }
    __syncthreads();

    // Scores for 16 queries x 64 keys.
    f32x8 s_acc[4];
#pragma unroll
    for (unsigned sub = 0; sub < 4; ++sub) {
      s_acc[sub] = (f32x8){0, 0, 0, 0, 0, 0, 0, 0};
      if (base + sub * 16 < count) {  // uniform: skip groups wholly past the end
#pragma unroll
        for (unsigned s = 0; s < 5; ++s) {
          const bf16x16 kb = LoadFragment(&k_tile[(sub * 16 + row) * kKStride + s * 16]);
          s_acc[sub] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(qa[s], kb, s_acc[sub]);
        }
      }
    }

    float p[4][8];
#pragma unroll
    for (unsigned j = 0; j < 8; ++j) {
      float score[4];
      float local_max = -INFINITY;
#pragma unroll
      for (unsigned sub = 0; sub < 4; ++sub) {
        // Same rounding steps as the unfused path's Softmax kernel.
        score[sub] = Round(Round(s_acc[sub][j]) * 0.1178511301977579F);
        if (base + sub * 16 + row >= count)
          score[sub] = -INFINITY;
        local_max = fmaxf(local_max, score[sub]);
      }
      local_max = fmaxf(local_max, __shfl_xor(local_max, 1));
      local_max = fmaxf(local_max, __shfl_xor(local_max, 2));
      local_max = fmaxf(local_max, __shfl_xor(local_max, 4));
      local_max = fmaxf(local_max, __shfl_xor(local_max, 8));
      const float new_max = fmaxf(row_max[j], local_max);
      const float alpha = row_max[j] == -INFINITY ? 0.0F : exp2f((row_max[j] - new_max) * kLog2e);
      float tile_sum = 0;
#pragma unroll
      for (unsigned sub = 0; sub < 4; ++sub) {
        p[sub][j] = score[sub] == -INFINITY ? 0.0F : exp2f((score[sub] - new_max) * kLog2e);
        tile_sum += p[sub][j];
      }
      lane_sum[j] = lane_sum[j] * alpha + tile_sum;
      row_max[j] = new_max;
#pragma unroll
      for (unsigned t = 0; t < 5; ++t)
        acc[t][j] *= alpha;
    }

    // P (C layout) -> this wave's LDS strip -> A layout. Only this wave touches the strip.
#pragma unroll
    for (unsigned sub = 0; sub < 4; ++sub)
#pragma unroll
      for (unsigned j = 0; j < 8; ++j)
        my_p[(2 * j + half) * kPStride + sub * 16 + row] = Bf16(p[sub][j]).data;
    asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
    __builtin_amdgcn_wave_barrier();

#pragma unroll
    for (unsigned sub = 0; sub < 4; ++sub) {
      if (base + sub * 16 < count) {
        const bf16x16 pa = LoadFragment(&my_p[row * kPStride + sub * 16]);
#pragma unroll
        for (unsigned t = 0; t < 5; ++t) {
          const bf16x16 vb = LoadFragment(&v_tile[(t * 16 + row) * kVStride + sub * 16]);
          acc[t] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(pa, vb, acc[t]);
        }
      }
    }
  }

#pragma unroll
  for (unsigned j = 0; j < 8; ++j) {
    float total = lane_sum[j];
    total += __shfl_xor(total, 1);
    total += __shfl_xor(total, 2);
    total += __shfl_xor(total, 4);
    total += __shfl_xor(total, 8);
    const unsigned out_query = blockIdx.x * kAttnQueries + wave * 16 + 2 * j + half;
    if (out_query >= count)
      continue;
    const float inverse = 1.0F / total;
#pragma unroll
    for (unsigned t = 0; t < 5; ++t) {
      const unsigned d = t * 16 + row;
      if (d < kHeadDim)
        out[static_cast<std::size_t>(out_query) * kHidden + head * kHeadDim + d] =
            Bf16(acc[t][j] * inverse).data;
    }
  }
}

/// GUFO_VISION_FUSED_ATTENTION=0 selects the original GEMM + softmax path.
bool FusedAttentionEnabled() {
  static const bool enabled = [] {
    const char* env = std::getenv("GUFO_VISION_FUSED_ATTENTION");
    return env == nullptr || std::strcmp(env, "0") != 0;
  }();
  return enabled;
}

std::uint16_t ToBf16(float value) {
  const auto bits = std::bit_cast<std::uint32_t>(value);
  return static_cast<std::uint16_t>((bits + 0x7fff + ((bits >> 16) & 1)) >> 16);
}
}  // namespace

namespace {
/// Host RAM kept for encoded images (GUFO_VISION_EMBED_CACHE_MIB, default
/// 1024; 0 turns the cache off). Re-encoding is the expensive step of a long
/// image conversation, and prefill repeats whenever a prompt's session is
/// taken over or a client retries.
std::size_t EmbeddingCacheLimitBytes() {
  if (const char* env = std::getenv("GUFO_VISION_EMBED_CACHE_MIB")) {
    char* end = nullptr;
    const auto parsed = std::strtoull(env, &end, 10);
    if (end != env && *end == '\0')
      return static_cast<std::size_t>(parsed) << 20;
  }
  return core::GetEmbeddingCacheSettings().ram_bytes.value_or(std::size_t{1024}
                                                              << 20);
}

/// Restart-safe second tier (GUFO_VISION_EMBED_CACHE_DIR; unset or empty turns
/// it off). Its size is GUFO_VISION_EMBED_CACHE_DISK_MIB (default 8192): the
/// least recently used entries are removed once the directory exceeds it.
std::filesystem::path EmbeddingDiskDirectory() {
  const char* env = std::getenv("GUFO_VISION_EMBED_CACHE_DIR");
  if (env != nullptr && *env != '\0') return std::filesystem::path(env);
  return core::GetEmbeddingCacheSettings().disk_directory;
}

std::size_t EmbeddingDiskLimitBytes() {
  if (const char* env = std::getenv("GUFO_VISION_EMBED_CACHE_DISK_MIB")) {
    char* end = nullptr;
    const auto parsed = std::strtoull(env, &end, 10);
    if (end != env && *end == '\0') return static_cast<std::size_t>(parsed) << 20;
  }
  const auto configured = core::GetEmbeddingCacheSettings().disk_bytes;
  return configured != 0 ? configured : std::size_t{8192} << 20;
}
}  // namespace

struct Encoder::Impl {
  std::unique_ptr<core::GgufReader> reader;
  std::uint32_t output_width;
  /// Encoded images by exact pixel grid, most recently used first. Serialized
  /// by the owning scheduler like Encode itself; the mutex only guards the
  /// bookkeeping.
  struct CachedEmbedding {
    std::array<std::uint8_t, 32> key;
    std::uint32_t rows;
    std::vector<float> data;
  };
  std::mutex cache_mutex;
  std::list<CachedEmbedding> cache;
  std::size_t cache_bytes{0};
  const std::size_t cache_limit_bytes{EmbeddingCacheLimitBytes()};
  const std::filesystem::path disk_directory{EmbeddingDiskDirectory()};
  const std::size_t disk_limit_bytes{EmbeddingDiskLimitBytes()};
  std::once_flag disk_once;
  std::unique_ptr<EmbeddingDiskCache> disk;
  std::string identity;
  std::once_flag identity_once;
  std::atomic<std::size_t> resident_bytes{0};
  std::unordered_map<std::string, Allocation> weights;
  hipStream_t stream{nullptr};
  hipblasHandle_t blas{nullptr};
  std::unique_ptr<gufo::hip::HipblasLtGemm> lt;
  bool uploaded{false};

  Impl(const std::filesystem::path& path, std::uint32_t width)
      : output_width(width) {
    std::string error;
    reader = core::GgufReader::OpenFile(path, &error);
    if (!reader)
      throw std::invalid_argument(error);
    const auto expect = [&](std::string_view key, std::uint64_t value) {
      if (reader->GetMetadataUint64(key) != value) {
        throw std::invalid_argument("incompatible Qwen vision metadata: " +
                                    std::string(key));
      }
    };
    expect("clip.vision.projection_dim", width);
    expect("clip.vision.patch_size", 16);
    expect("clip.vision.embedding_length", kHidden);
    expect("clip.vision.feed_forward_length", kFfn);
    expect("clip.vision.block_count", 27);
    expect("clip.vision.attention.head_count", kHeads);
    expect("clip.vision.spatial_merge_size", 2);
    expect("clip.vision.image_size", 768);
    if ((width != 5120 && width != 2560) ||
        reader->GetMetadataString("general.architecture") != "clip" ||
        reader->GetMetadataString("general.type") != "mmproj" ||
        reader->GetMetadataBool("clip.has_vision_encoder") != true ||
        reader->GetMetadataBool("clip.use_gelu") != true ||
        reader->GetMetadataFloat32(
            "clip.vision.attention.layer_norm_epsilon") != 1e-6F) {
      throw std::invalid_argument(
          "vision sidecar does not match the Qwen3.8 model");
    }
    for (const auto key : {"clip.vision.image_mean", "clip.vision.image_std"}) {
      const auto* value = reader->FindMetadata(key);
      const auto* array =
          value ? std::get_if<std::vector<double>>(&value->value) : nullptr;
      if (!array || *array != std::vector<double>{0.5, 0.5, 0.5}) {
        throw std::invalid_argument("unsupported Qwen image normalization");
      }
    }
    const auto* deepstack_value =
        reader->FindMetadata("clip.vision.is_deepstack_layers");
    const auto* deepstack =
        deepstack_value
            ? std::get_if<std::vector<std::uint64_t>>(&deepstack_value->value)
            : nullptr;
    if (!deepstack || deepstack->size() != 27 ||
        std::any_of(deepstack->begin(), deepstack->end(),
                    [](auto enabled) { return enabled != 0; })) {
      throw std::invalid_argument(
          "Qwen3.8 vision requires a final-layer-only merger");
    }
    if (reader->GetMetadataString("clip.projector_type") != "qwen3vl_merger") {
      throw std::invalid_argument("unsupported Qwen vision projector");
    }
    const auto require = [&](const std::string& name,
                             std::initializer_list<std::uint64_t> shape,
                             core::GgmlType type) {
      const auto* tensor = reader->FindTensor(name);
      if (tensor == nullptr ||
          tensor->dimensions != std::vector<std::uint64_t>(shape) ||
          tensor->type != type) {
        throw std::invalid_argument("invalid BF16 Qwen vision tensor: " + name);
      }
      const auto bytes =
          tensor->ElementCount() * (type == core::GgmlType::kF32 ? 4 : 2);
      const auto address = reinterpret_cast<std::uintptr_t>(tensor->data);
      const bool mapped = std::any_of(
          reader->GetMappedRegions().begin(), reader->GetMappedRegions().end(),
          [&](const auto& region) {
            const auto begin = reinterpret_cast<std::uintptr_t>(region.data);
            return address >= begin && address - begin <= region.size &&
                   bytes <= region.size - (address - begin);
          });
      if (!mapped)
        throw std::invalid_argument("truncated Qwen vision tensor: " + name);
    };
    for (unsigned layer = 0; layer < 27; ++layer) {
      const auto prefix = "v.blk." + std::to_string(layer) + ".";
      for (const auto* norm : {"ln1", "ln2"}) {
        require(prefix + norm + ".weight", {kHidden}, core::GgmlType::kF32);
        require(prefix + norm + ".bias", {kHidden}, core::GgmlType::kF32);
      }
      for (const auto& [name, in, out] :
           std::array{std::tuple{"attn_qkv", kHidden, 3 * kHidden},
                      std::tuple{"attn_out", kHidden, kHidden},
                      std::tuple{"ffn_up", kHidden, kFfn},
                      std::tuple{"ffn_down", kFfn, kHidden}}) {
        require(prefix + name + ".weight", {in, out}, core::GgmlType::kBF16);
        require(prefix + name + ".bias", {out}, core::GgmlType::kF32);
      }
    }
    require("v.patch_embd.weight", {16, 16, 3, kHidden}, core::GgmlType::kF32);
    require("v.patch_embd.weight.1", {16, 16, 3, kHidden},
            core::GgmlType::kF32);
    require("v.patch_embd.bias", {kHidden}, core::GgmlType::kF32);
    require("v.position_embd.weight", {kHidden, 2304}, core::GgmlType::kF32);
    require("v.post_ln.weight", {kHidden}, core::GgmlType::kF32);
    require("v.post_ln.bias", {kHidden}, core::GgmlType::kF32);
    require("mm.0.weight", {kMergeHidden, kMergeHidden}, core::GgmlType::kBF16);
    require("mm.0.bias", {kMergeHidden}, core::GgmlType::kF32);
    require("mm.2.weight", {kMergeHidden, width}, core::GgmlType::kBF16);
    require("mm.2.bias", {width}, core::GgmlType::kF32);
    if (reader->GetTensorCount() != 334) {
      throw std::invalid_argument(
          "unexpected tensors in Qwen vision projector");
    }
  }

  ~Impl() {
    if (stream != nullptr)
      (void)hipStreamSynchronize(stream);
    lt.reset();
    weights.clear();
    if (blas != nullptr)
      (void)hipblasDestroy(blas);
    if (stream != nullptr)
      (void)hipStreamDestroy(stream);
  }

  void Upload() {
    if (uploaded)
      return;
    if (stream == nullptr)
      Check(hipStreamCreateWithFlags(&stream, hipStreamNonBlocking));
    Check(hipStreamSynchronize(stream));
    weights.clear();
    resident_bytes.store(0);
    std::size_t bytes_uploaded = 0;
    if (blas == nullptr)
      CheckBlas(hipblasCreate(&blas));
    CheckBlas(hipblasSetStream(blas, stream));
    lt = std::make_unique<gufo::hip::HipblasLtGemm>(
        gufo::hip::HipblasLtGemmOptions{.ignore_environment = true});
    PinnedUpload upload(stream);
    for (const auto& tensor : reader->GetTensors()) {
      if (tensor.name == "v.patch_embd.weight" ||
          tensor.name == "v.patch_embd.weight.1")
        continue;
      const std::size_t bytes =
          tensor.ElementCount() * (tensor.type == core::GgmlType::kF32 ? 4 : 2);
      Allocation buffer = Allocation::Weight(bytes);
      bytes_uploaded += bytes;
      upload.Copy(buffer.data, tensor.data, bytes);
      weights.emplace(tensor.name, std::move(buffer));
    }
    const auto* first = static_cast<const float*>(
        reader->FindTensor("v.patch_embd.weight")->data);
    const auto* second = static_cast<const float*>(
        reader->FindTensor("v.patch_embd.weight.1")->data);
    std::vector<std::uint16_t> patch(kHidden * kPatchDim);
    for (unsigned h = 0; h < kHidden; ++h) {
      for (unsigned c = 0; c < 3; ++c) {
        for (unsigned t = 0; t < 2; ++t) {
          for (unsigned p = 0; p < 256; ++p) {
            patch[h * kPatchDim + (c * 2 + t) * 256 + p] =
                ToBf16((t == 0 ? first : second)[(h * 3 + c) * 256 + p]);
          }
        }
      }
    }
    Allocation buffer =
        Allocation::Weight(patch.size() * sizeof(std::uint16_t));
    upload.Copy(buffer.data, patch.data(),
                patch.size() * sizeof(std::uint16_t));
    weights.emplace("patch", std::move(buffer));
    Check(hipStreamSynchronize(stream));
    resident_bytes.store(bytes_uploaded + patch.size() * sizeof(std::uint16_t));
    uploaded = true;
  }

  const float* FloatWeight(const std::string& name) const {
    return weights.at(name).As<float>();
  }
  void Gemm(const std::string& weight, const Bf16* input, float* output,
            unsigned rows, unsigned out, unsigned in) {
    const auto* w = weights.at(weight).data;
    if (lt->RunBf16(w, input, output, rows, out, in, stream))
      return;
    constexpr float alpha = 1, beta = 0;
    CheckBlas(hipblasGemmEx(blas, HIPBLAS_OP_T, HIPBLAS_OP_N, out, rows, in,
                            &alpha, w, HIP_R_16BF, in, input, HIP_R_16BF, in,
                            &beta, output, HIP_R_32F, out, HIPBLAS_COMPUTE_32F,
                            HIPBLAS_GEMM_DEFAULT));
  }
};

Encoder::Encoder(const std::filesystem::path& path, std::uint32_t width)
    : impl_(std::make_unique<Impl>(path, width)) {}
Encoder::~Encoder() = default;
std::shared_ptr<Encoder> Encoder::Open(const std::filesystem::path& target,
                                       const std::filesystem::path& sidecar,
                                       std::uint32_t width) {
  if (!sidecar.empty())
    return std::make_shared<Encoder>(sidecar, width);
  auto directory = target.parent_path();
  for (unsigned level = 0; level < 2; ++level) {
    const auto path = directory / "mmproj-BF16.gguf";
    if (std::filesystem::is_regular_file(path))
      return std::make_shared<Encoder>(path, width);
    directory = directory.parent_path();
  }
  return {};
}
const std::string& Encoder::identity() const {
  std::call_once(impl_->identity_once, [&] {
    // Hash the complete projector once. OpenSSL uses the CPU's SHA
    // instructions, avoiding seconds of scalar hashing on the first image.
    const std::unique_ptr<EVP_MD_CTX, decltype(&EVP_MD_CTX_free)> hash(
        EVP_MD_CTX_new(), EVP_MD_CTX_free);
    if (!hash || EVP_DigestInit_ex(hash.get(), EVP_sha256(), nullptr) != 1)
      throw std::runtime_error("cannot initialize vision fingerprint");
    for (const auto& region : impl_->reader->GetMappedRegions()) {
      if (EVP_DigestUpdate(hash.get(), region.data, region.size) != 1)
        throw std::runtime_error("cannot hash vision projector");
    }
    std::array<unsigned char, 32> digest{};
    unsigned length = 0;
    if (EVP_DigestFinal_ex(hash.get(), digest.data(), &length) != 1 ||
        length != digest.size())
      throw std::runtime_error("cannot finish vision fingerprint");
    constexpr std::string_view hex = "0123456789abcdef";
    impl_->identity.reserve(digest.size() * 2);
    for (const auto byte : digest) {
      impl_->identity.push_back(hex[byte >> 4]);
      impl_->identity.push_back(hex[byte & 15]);
    }
  });
  return impl_->identity;
}
std::size_t Encoder::ResidentBytes() const noexcept {
  return impl_->resident_bytes.load();
}
void Encoder::Upload() {
  impl_->Upload();
}
Encoder::Embedding::~Embedding() {
  if (data_ != nullptr)
    (void)hipFree(data_);
}

std::shared_ptr<const Encoder::Embedding> Encoder::Encode(
    const core::Image& image, const Observer& observer,
    const CancellationCheck& is_cancelled) {
  LazyImage source;
  source.width = image.width;
  source.height = image.height;
  source.pixels = [&image]() -> const core::Image& { return image; };
  return Encode(source, observer, is_cancelled);
}

std::shared_ptr<const Encoder::Embedding> Encoder::Encode(
    const LazyImage& source, const Observer& observer,
    const CancellationCheck& is_cancelled) {
  const auto check_cancelled = [&] {
    if (is_cancelled && is_cancelled())
      throw std::runtime_error("vision encoding cancelled");
  };
  check_cancelled();
  const std::uint32_t width = source.width;
  const std::uint32_t height = source.height;
  if (width == 0 || height == 0 || width % 32 != 0 || height % 32 != 0 ||
      std::uint64_t{width} * height > 16777216) {
    throw std::invalid_argument("vision encoder requires a resized RGB32 grid");
  }
  // The pixels are produced only when they are needed: a keyed source that
  // hits a cache never decodes its image at all.
  const auto fetch_pixels = [&]() -> const core::Image& {
    const core::Image& image = source.pixels();
    if (image.width != width || image.height != height ||
        image.pixels.size() != std::size_t{width} * height * 3) {
      throw std::invalid_argument(
          "vision encoder requires a resized RGB32 grid");
    }
    return image;
  };
  impl_->Upload();
  const auto stream = impl_->stream;
  // An observer wants every stage, which a cached result cannot replay.
  const bool disk_enabled =
      !impl_->disk_directory.empty() && impl_->disk_limit_bytes != 0;
  const bool use_cache =
      (impl_->cache_limit_bytes != 0 || disk_enabled) && !observer;
  // Keep a result in host RAM when it fits the RAM budget.
  const auto remember = [&](const std::array<std::uint8_t, 32>& entry_key,
                            std::uint32_t entry_rows,
                            std::vector<float>&& host) {
    const auto bytes = host.size() * sizeof(float);
    if (impl_->cache_limit_bytes == 0 || bytes > impl_->cache_limit_bytes)
      return;
    std::lock_guard lock(impl_->cache_mutex);
    impl_->cache.push_front({entry_key, entry_rows, std::move(host)});
    impl_->cache_bytes += bytes;
    while (impl_->cache_bytes > impl_->cache_limit_bytes &&
           impl_->cache.size() > 1) {
      impl_->cache_bytes -= impl_->cache.back().data.size() * sizeof(float);
      impl_->cache.pop_back();
    }
  };
  std::array<std::uint8_t, 32> key{};
  if (use_cache) {
    const std::unique_ptr<EVP_MD_CTX, decltype(&EVP_MD_CTX_free)> hash(
        EVP_MD_CTX_new(), EVP_MD_CTX_free);
    const std::uint32_t dimensions[2] = {width, height};
    unsigned length = 0;
    if (!hash || EVP_DigestInit_ex(hash.get(), EVP_sha256(), nullptr) != 1 ||
        EVP_DigestUpdate(hash.get(), dimensions, sizeof(dimensions)) != 1)
      throw std::runtime_error("cannot fingerprint vision input");
    if (source.keyed) {
      // Identified by its source: the resized pixels are a pure function of
      // the original bytes and the preprocessing version.
      constexpr std::string_view domain = "gufo-vision-source-v1";
      if (EVP_DigestUpdate(hash.get(), domain.data(), domain.size()) != 1 ||
          EVP_DigestUpdate(hash.get(), source.key.data(),
                           source.key.size()) != 1)
        throw std::runtime_error("cannot fingerprint vision input");
    } else {
      const core::Image& image = fetch_pixels();
      if (EVP_DigestUpdate(hash.get(), image.pixels.data(),
                           image.pixels.size()) != 1)
        throw std::runtime_error("cannot fingerprint vision input");
    }
    if (EVP_DigestFinal_ex(hash.get(), key.data(), &length) != 1 ||
        length != key.size())
      throw std::runtime_error("cannot fingerprint vision input");
    std::lock_guard lock(impl_->cache_mutex);
    for (auto it = impl_->cache.begin(); it != impl_->cache.end(); ++it) {
      if (it->key != key)
        continue;
      impl_->cache.splice(impl_->cache.begin(), impl_->cache, it);
      const auto& hit = impl_->cache.front();
      auto cached = std::shared_ptr<Embedding>(new Embedding);
      cached->rows_ = hit.rows;
      cached->width_ = impl_->output_width;
      const auto bytes = hit.data.size() * sizeof(float);
      Check(hipMalloc(&cached->data_, bytes));
      PinnedUpload upload(stream, bytes);
      upload.Copy(cached->data_, hit.data.data(), bytes);
      return cached;
    }
  }
  EmbeddingDiskCache* disk = nullptr;
  if (use_cache && disk_enabled) {
    std::call_once(impl_->disk_once, [&] {
      impl_->disk = std::make_unique<EmbeddingDiskCache>(
          impl_->disk_directory, impl_->disk_limit_bytes, identity(),
          impl_->output_width);
    });
    disk = impl_->disk.get();
    std::uint32_t disk_rows = 0;
    std::vector<float> host;
    if (disk->Load(key, disk_rows, host)) {
      auto cached = std::shared_ptr<Embedding>(new Embedding);
      cached->rows_ = disk_rows;
      cached->width_ = impl_->output_width;
      const auto bytes = host.size() * sizeof(float);
      Check(hipMalloc(&cached->data_, bytes));
      PinnedUpload upload(stream, bytes);
      upload.Copy(cached->data_, host.data(), bytes);
      remember(key, disk_rows, std::move(host));
      return cached;
    }
  }
  const core::Image& image = fetch_pixels();
  const unsigned count = (width / 16) * (height / 16);
  const unsigned merged = count / 4;
  Allocation pixels(image.pixels.size());
  Allocation hidden(std::size_t{count} * kHidden * sizeof(float));
  Allocation work(std::size_t{count} * std::max(kFfn, 3 * kHidden) *
                  sizeof(float));
  Allocation normalized(std::size_t{count} * std::max(kFfn, kPatchDim) *
                        sizeof(Bf16));
  Allocation qkv(std::size_t{3} * count * kHidden * sizeof(Bf16));
  Allocation attention(std::size_t{count} * kHidden * sizeof(Bf16));
  // Smaller attention tiles reduce scratch traffic for the 4096-patch
  // shape while preserving its BLAS reductions. Ragged tails require
  // their existing GEMM shapes to preserve rounding.
  const unsigned tile = std::min(count, count == 4096 ? 64U : 128U);
  // The fused kernel keeps scores in registers, so none of this scratch (about
  // 180 MB at 14k patches) exists on that path.
  const bool fused = FusedAttentionEnabled();
  Allocation scores, probabilities, output_tile;
  if (!fused) {
    scores = Allocation(std::size_t{kHeads} * tile * count * sizeof(float));
    probabilities =
        Allocation(std::size_t{kHeads} * tile * count * sizeof(Bf16));
    output_tile = Allocation(std::size_t{tile} * kHidden * sizeof(float));
  }
  {
    // The input image can outlive encoding as part of a cached prompt.
    // Do not leave its pageable vector in ROCr's implicit SVM copy cache.
    PinnedUpload upload(stream, image.pixels.size());
    upload.Copy(pixels.data, image.pixels.data(), image.pixels.size());
  }
  Patchify<<<(count * kPatchDim + kThreads - 1) / kThreads, kThreads, 0,
             stream>>>(pixels.As<std::uint8_t>(), normalized.As<Bf16>(),
                       width, width / 16, count);
  impl_->Gemm("patch", normalized.As<Bf16>(), hidden.As<float>(), count,
              kHidden, kPatchDim);
  PatchPosition<<<(count * kHidden + kThreads - 1) / kThreads, kThreads, 0,
                  stream>>>(hidden.As<float>(),
                            impl_->FloatWeight("v.patch_embd.bias"),
                            impl_->FloatWeight("v.position_embd.weight"),
                            height / 16, width / 16, count);
  const auto observe = [&](const std::string& stage, const float* data,
                           std::size_t size) {
    if (!observer)
      return;
    std::vector<float> copy(size);
    Check(hipMemcpyAsync(copy.data(), data, size * sizeof(float),
                         hipMemcpyDeviceToHost, stream));
    Check(hipStreamSynchronize(stream));
    observer(stage, copy);
  };
  observe("patch", hidden.As<float>(), std::size_t{count} * kHidden);
  for (unsigned layer = 0; layer < 27; ++layer) {
    check_cancelled();
    const auto prefix = "v.blk." + std::to_string(layer) + ".";
    LayerNorm<<<count, kThreads, 0, stream>>>(
        hidden.As<float>(), normalized.As<Bf16>(),
        impl_->FloatWeight(prefix + "ln1.weight"),
        impl_->FloatWeight(prefix + "ln1.bias"), kHidden);
    impl_->Gemm(prefix + "attn_qkv.weight", normalized.As<Bf16>(),
                work.As<float>(), count, 3 * kHidden, kHidden);
    auto* q = qkv.As<Bf16>();
    auto* k = q + count * kHidden;
    auto* v = k + count * kHidden;
    QkvRope<<<(count * kHidden + kThreads - 1) / kThreads, kThreads, 0,
              stream>>>(work.As<float>(),
                        impl_->FloatWeight(prefix + "attn_qkv.bias"), q, k, v,
                        count, width / 16);
    if (fused) {
      FusedAttention<<<dim3((count + kAttnQueries - 1) / kAttnQueries, kHeads),
                       32 * kAttnWaves, 0, stream>>>(
          reinterpret_cast<const unsigned short*>(q),
          reinterpret_cast<const unsigned short*>(k),
          reinterpret_cast<const unsigned short*>(v),
          reinterpret_cast<unsigned short*>(attention.As<Bf16>()), count);
      Check(hipGetLastError());
    }
    for (unsigned begin = 0; !fused && begin < count; begin += tile) {
      check_cancelled();
      const unsigned rows = std::min(tile, count - begin);
      constexpr float zero = 0, one = 1;
      CheckBlas(hipblasGemmStridedBatchedEx(
          impl_->blas, HIPBLAS_OP_T, HIPBLAS_OP_N, count, rows, kHeadDim, &one,
          k, HIP_R_16BF, kHeadDim, count * kHeadDim, q + begin * kHeadDim,
          HIP_R_16BF, kHeadDim, count * kHeadDim, &zero, scores.data, HIP_R_32F,
          count, rows * count, kHeads, HIPBLAS_COMPUTE_32F,
          HIPBLAS_GEMM_DEFAULT));
      if (count <= 1024)
        Softmax<4><<<kHeads * rows, kThreads, 0, stream>>>(
            scores.As<float>(), probabilities.As<Bf16>(), count);
      else if (count <= 2048)
        Softmax<8><<<kHeads * rows, kThreads, 0, stream>>>(
            scores.As<float>(), probabilities.As<Bf16>(), count);
      else if (count <= 4096)
        Softmax<16><<<kHeads * rows, kThreads, 0, stream>>>(
            scores.As<float>(), probabilities.As<Bf16>(), count);
      else if (count <= 8192)
        Softmax<32><<<kHeads * rows, kThreads, 0, stream>>>(
            scores.As<float>(), probabilities.As<Bf16>(), count);
      else
        Softmax<0><<<kHeads * rows, kThreads, 0, stream>>>(
            scores.As<float>(), probabilities.As<Bf16>(), count);
      CheckBlas(hipblasGemmStridedBatchedEx(
          impl_->blas, HIPBLAS_OP_N, HIPBLAS_OP_N, kHeadDim, rows, count, &one,
          v, HIP_R_16BF, kHeadDim, count * kHeadDim, probabilities.data,
          HIP_R_16BF, count, rows * count, &zero, output_tile.data, HIP_R_32F,
          kHeadDim, rows * kHeadDim, kHeads, HIPBLAS_COMPUTE_32F,
          HIPBLAS_GEMM_DEFAULT));
      AttentionRows<<<(rows * kHidden + kThreads - 1) / kThreads, kThreads, 0,
                      stream>>>(output_tile.As<float>(), attention.As<Bf16>(),
                                begin, rows);
    }
    impl_->Gemm(prefix + "attn_out.weight", attention.As<Bf16>(),
                work.As<float>(), count, kHidden, kHidden);
    BiasResidual<<<(count * kHidden + kThreads - 1) / kThreads, kThreads, 0,
                   stream>>>(hidden.As<float>(), work.As<float>(),
                             impl_->FloatWeight(prefix + "attn_out.bias"),
                             count * kHidden, kHidden);
    LayerNorm<<<count, kThreads, 0, stream>>>(
        hidden.As<float>(), normalized.As<Bf16>(),
        impl_->FloatWeight(prefix + "ln2.weight"),
        impl_->FloatWeight(prefix + "ln2.bias"), kHidden);
    impl_->Gemm(prefix + "ffn_up.weight", normalized.As<Bf16>(),
                work.As<float>(), count, kFfn, kHidden);
    Activate<<<(count * kFfn + kThreads - 1) / kThreads, kThreads, 0, stream>>>(
        work.As<float>(), impl_->FloatWeight(prefix + "ffn_up.bias"),
        normalized.As<Bf16>(), count * kFfn, kFfn, true);
    impl_->Gemm(prefix + "ffn_down.weight", normalized.As<Bf16>(),
                work.As<float>(), count, kHidden, kFfn);
    BiasResidual<<<(count * kHidden + kThreads - 1) / kThreads, kThreads, 0,
                   stream>>>(hidden.As<float>(), work.As<float>(),
                             impl_->FloatWeight(prefix + "ffn_down.bias"),
                             count * kHidden, kHidden);
    observe("layer" + std::to_string(layer), hidden.As<float>(),
            std::size_t{count} * kHidden);
  }
  LayerNorm<<<count, kThreads, 0, stream>>>(
      hidden.As<float>(), normalized.As<Bf16>(),
      impl_->FloatWeight("v.post_ln.weight"),
      impl_->FloatWeight("v.post_ln.bias"), kHidden);
  impl_->Gemm("mm.0.weight", normalized.As<Bf16>(), work.As<float>(), merged,
              kMergeHidden, kMergeHidden);
  Activate<<<(merged * kMergeHidden + kThreads - 1) / kThreads, kThreads, 0,
             stream>>>(work.As<float>(), impl_->FloatWeight("mm.0.bias"),
                       normalized.As<Bf16>(), merged * kMergeHidden,
                       kMergeHidden, false);
  auto embedding = std::shared_ptr<Embedding>(new Embedding);
  embedding->rows_ = merged;
  embedding->width_ = impl_->output_width;
  Check(hipMalloc(&embedding->data_,
                  std::size_t{merged} * embedding->width_ * sizeof(float)));
  impl_->Gemm("mm.2.weight", normalized.As<Bf16>(), embedding->data_, merged,
              embedding->width_, kMergeHidden);
  Finish<<<(merged * embedding->width_ + kThreads - 1) / kThreads, kThreads, 0,
           stream>>>(embedding->data_, impl_->FloatWeight("mm.2.bias"),
                     merged * embedding->width_, embedding->width_);
  Check(hipGetLastError());
  Check(hipStreamSynchronize(stream));
  check_cancelled();
  observe("embedding", embedding->data_,
          std::size_t{merged} * embedding->width_);
  if (use_cache) {
    const auto floats = std::size_t{merged} * embedding->width_;
    const auto bytes = floats * sizeof(float);
    const bool fits_ram =
        impl_->cache_limit_bytes != 0 && bytes <= impl_->cache_limit_bytes;
    if (fits_ram || disk != nullptr) {
      std::vector<float> host(floats);
      Check(hipMemcpyAsync(host.data(), embedding->data_, bytes,
                           hipMemcpyDeviceToHost, stream));
      Check(hipStreamSynchronize(stream));
      if (disk != nullptr) disk->Store(key, merged, host);
      remember(key, merged, std::move(host));
    }
  }
  return embedding;
}

void PrepareForServing(const std::shared_ptr<Encoder>& encoder) {
  if (!encoder)
    return;
  using Clock = std::chrono::steady_clock;
  const auto started = Clock::now();
  (void)encoder->identity();
  const auto hashed = Clock::now();
  try {
    encoder->Upload();
  } catch (const std::exception& e) {
    throw std::runtime_error(
        std::string("could not upload the Qwen vision sidecar: ") + e.what());
  }
  const auto uploaded = Clock::now();
  std::size_t heap_free = 0, heap_total = 0;
  (void)hipMemGetInfo(&heap_free, &heap_total);
  using Milliseconds = std::chrono::duration<double, std::milli>;
  server::Logger::Info(
      "loader",
      "event=vision_prepared resident_bytes=" +
          std::to_string(encoder->ResidentBytes()) + " identity_ms=" +
          std::to_string(Milliseconds(hashed - started).count()) +
          " upload_ms=" +
          std::to_string(Milliseconds(uploaded - hashed).count()) +
          " device_heap_free_bytes=" + std::to_string(heap_free) + " " +
          server::Logger::MemoryStatus());
}
}  // namespace gufo::models::qwen::vision
