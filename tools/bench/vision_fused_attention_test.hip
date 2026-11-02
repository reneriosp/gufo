// Standalone test for a fused (flash-style) ViT attention kernel, head_dim 72, bf16 in, fp32 accumulate,
// WMMA 16x16x16 on gfx1151. Compares against a CPU reference that follows the encoder's current rounding
// steps (scores rounded to bf16, scaled, rounded again, softmax in fp32, probabilities rounded to bf16),
// then times a full-size image (14,304 patches, 16 heads).
//   vision_fused_attention_test            correctness cases + timing
//   vision_fused_attention_test 14304      only the timing case for that patch count
// The kernel below is a copy of FusedAttention in
// src/families/qwen/vision/encoder.hip; keep the two in step.
#include <hip/hip_bfloat16.h>
#include <hip/hip_runtime.h>

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>

using Bf16 = hip_bfloat16;
constexpr unsigned kHidden = 1152;
constexpr unsigned kHeadDim = 72;

__device__ __forceinline__ float Round(float x) {
  return static_cast<float>(Bf16(x));
}

// ---------------------------------------------------------------- kernel (copy of the one in encoder.hip)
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
// ---------------------------------------------------------------- end kernel

static float HostRound(float x) {
  const auto bits = std::bit_cast<std::uint32_t>(x);
  const std::uint32_t r = (bits + 0x7fff + ((bits >> 16) & 1)) >> 16;
  return std::bit_cast<float>(r << 16);
}
static unsigned short ToBits(float x) {
  const auto bits = std::bit_cast<std::uint32_t>(x);
  return static_cast<unsigned short>((bits + 0x7fff + ((bits >> 16) & 1)) >> 16);
}
static float FromBits(unsigned short b) { return std::bit_cast<float>(std::uint32_t{b} << 16); }

static void Check(hipError_t e, const char* what) {
  if (e != hipSuccess) {
    std::printf("HIP error at %s: %s\n", what, hipGetErrorString(e));
    std::exit(2);
  }
}

static void Generate(std::vector<unsigned short>& v, std::uint32_t seed, float scale) {
  std::uint32_t s = seed;
  for (auto& x : v) {
    s = s * 1664525u + 1013904223u;
    const float u = ((s >> 8) & 0xffff) / 65535.0F * 2.0F - 1.0F;
    x = ToBits(u * scale);
  }
}

// CPU reference following the unfused path's arithmetic. out layout as the kernel's.
static void Reference(const std::vector<unsigned short>& q, const std::vector<unsigned short>& k,
                      const std::vector<unsigned short>& v, std::vector<unsigned short>& out,
                      unsigned count, unsigned heads) {
  std::vector<float> scores(count), probs(count);
  for (unsigned h = 0; h < heads; ++h) {
    const std::size_t hb = std::size_t{h} * count * kHeadDim;
    for (unsigned i = 0; i < count; ++i) {
      float maximum = -INFINITY;
      for (unsigned j = 0; j < count; ++j) {
        float dot = 0;
        for (unsigned d = 0; d < kHeadDim; ++d)
          dot += FromBits(q[hb + i * kHeadDim + d]) * FromBits(k[hb + j * kHeadDim + d]);
        scores[j] = HostRound(HostRound(dot) * 0.1178511301977579F);
        maximum = std::max(maximum, scores[j]);
      }
      float sum = 0;
      for (unsigned j = 0; j < count; ++j) {
        probs[j] = std::exp(scores[j] - maximum);
        sum += probs[j];
      }
      for (unsigned j = 0; j < count; ++j)
        probs[j] = HostRound(probs[j] * (1.0F / sum));
      for (unsigned d = 0; d < kHeadDim; ++d) {
        float acc = 0;
        for (unsigned j = 0; j < count; ++j)
          acc += probs[j] * FromBits(v[hb + j * kHeadDim + d]);
        out[std::size_t{i} * kHidden + h * kHeadDim + d] = ToBits(acc);
      }
    }
  }
}

static bool RunCase(unsigned count, unsigned heads_for_buffers, bool compare) {
  const std::size_t qkv = std::size_t{heads_for_buffers} * count * kHeadDim;
  std::vector<unsigned short> q(qkv), k(qkv), v(qkv);
  Generate(q, 11 + count, 1.5F);
  Generate(k, 22 + count, 1.5F);
  Generate(v, 33 + count, 1.0F);
  std::vector<unsigned short> out(std::size_t{count} * kHidden, 0), ref(out.size(), 0);

  unsigned short *dq, *dk, *dv, *dout;
  Check(hipMalloc(&dq, qkv * 2), "malloc q");
  Check(hipMalloc(&dk, qkv * 2), "malloc k");
  Check(hipMalloc(&dv, qkv * 2), "malloc v");
  Check(hipMalloc(&dout, out.size() * 2), "malloc out");
  Check(hipMemcpy(dq, q.data(), qkv * 2, hipMemcpyHostToDevice), "copy q");
  Check(hipMemcpy(dk, k.data(), qkv * 2, hipMemcpyHostToDevice), "copy k");
  Check(hipMemcpy(dv, v.data(), qkv * 2, hipMemcpyHostToDevice), "copy v");
  Check(hipMemset(dout, 0, out.size() * 2), "memset out");

  const dim3 grid((count + kAttnQueries - 1) / kAttnQueries, heads_for_buffers);
  FusedAttention<<<grid, 32 * kAttnWaves>>>(dq, dk, dv, dout, count);
  Check(hipGetLastError(), "launch");
  Check(hipDeviceSynchronize(), "run");
  Check(hipMemcpy(out.data(), dout, out.size() * 2, hipMemcpyDeviceToHost), "copy out");

  bool ok = true;
  if (compare) {
    Reference(q, k, v, ref, count, heads_for_buffers);
    double max_abs = 0, sum_abs = 0, ref_abs = 0;
    std::size_t n = 0, big = 0;
    for (unsigned i = 0; i < count; ++i)
      for (unsigned h = 0; h < heads_for_buffers; ++h)
        for (unsigned d = 0; d < kHeadDim; ++d) {
          const auto idx = std::size_t{i} * kHidden + h * kHeadDim + d;
          const double a = FromBits(out[idx]), b = FromBits(ref[idx]);
          const double diff = std::fabs(a - b);
          max_abs = std::max(max_abs, diff);
          sum_abs += diff;
          ref_abs += std::fabs(b);
          if (diff > 0.02 + 0.02 * std::fabs(b) || std::isnan(a))
            ++big;
          ++n;
        }
    std::printf("count=%5u heads=%u  max|diff|=%.5f  mean|diff|=%.6f  mean|ref|=%.5f  outliers=%zu/%zu\n",
                count, heads_for_buffers, max_abs, sum_abs / n, ref_abs / n, big, n);
    ok = big == 0;
  }

  // Timing (also for the large case where no reference is computed).
  hipEvent_t t0, t1;
  Check(hipEventCreate(&t0), "event");
  Check(hipEventCreate(&t1), "event");
  FusedAttention<<<grid, 32 * kAttnWaves>>>(dq, dk, dv, dout, count);  // warm up
  Check(hipEventRecord(t0), "record");
  const int reps = count > 8000 ? 2 : 10;
  for (int r = 0; r < reps; ++r)
    FusedAttention<<<grid, 32 * kAttnWaves>>>(dq, dk, dv, dout, count);
  Check(hipEventRecord(t1), "record");
  Check(hipEventSynchronize(t1), "sync");
  float ms = 0;
  Check(hipEventElapsedTime(&ms, t0, t1), "elapsed");
  ms /= reps;
  const double flops = 4.0 * count * double(count) * kHeadDim * heads_for_buffers;  // QK^T + PV
  std::printf("   fused kernel: %.2f ms per call for %u heads (%.2f TFLOPs useful)", ms, heads_for_buffers,
              flops / (ms * 1e-3) / 1e12);
  if (heads_for_buffers == 16)
    std::printf("   -> x27 layers = %.2f s of attention per image", ms * 27 / 1000.0);
  std::printf("\n");

  hipFree(dq); hipFree(dk); hipFree(dv); hipFree(dout);
  return ok;
}

int main(int argc, char** argv) {
  int device = 0;
  Check(hipGetDevice(&device), "device");
  hipDeviceProp_t prop{};
  Check(hipGetDeviceProperties(&prop, device), "props");
  std::printf("device: %s (%s)\n", prop.name, prop.gcnArchName);
  if (argc > 1) {
    const unsigned n = static_cast<unsigned>(std::atoi(argv[1]));
    return RunCase(n, 16, false) ? 0 : 1;
  }
  bool ok = true;
  for (unsigned count : {5u, 16u, 37u, 64u, 100u, 200u, 513u})
    ok = RunCase(count, 2, true) && ok;
  std::printf("%s\n", ok ? "ALL CORRECTNESS CASES PASSED" : "SOME CASES FAILED");
  RunCase(4096, 16, false);
  RunCase(14304, 16, false);
  return ok ? 0 : 1;
}
