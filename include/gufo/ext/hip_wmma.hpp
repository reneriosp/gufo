#pragma once

// WMMA across RDNA generations (device code only).
//
// gfx11 (RDNA3 / 3.5, gfx1151) and gfx12 (RDNA4, gfx1201) both multiply
// 16x16x16 tiles per wave32, but place the fragments differently:
//
//   gfx11  A/B: sixteen k values per lane; lanes l and l + 16 hold the same
//          row (A) or column (B).  C/D: element i of a lane in half-wave h is
//          output row 2i + h.
//   gfx12  A/B: eight k values per lane; half-wave h holds k = 8h .. 8h + 7.
//          C/D: element i of a lane in half-wave h is output row 8h + i.
//
// The kernels stage gfx11 fragments (sixteen k per lane). On gfx12 each lane
// takes the half of the k values it needs from the lane gfx11 would have read
// (see FragHalfA / FragHalfB), which makes the product identical; only the
// accumulator rows move. AccRow(i, h) says which output row element i of a
// lane in half-wave h holds, and AccPos(row) is its inverse (h * 8 + i).

#include <hip/hip_runtime.h>

// NVIDIA (CUDA) backend: the same API on mma.sync, with gfx11 lane semantics
// (see the CUDA section below). Clang defines __CUDACC__ in HIP mode too.
#if defined(GUFO_CUDA) || (defined(__CUDACC__) && !defined(__HIP__))
#define GUFO_WMMA_CUDA 1
#endif

#include <atomic>
#include <cstdint>
#include <cstdlib>
#include <cstring>

namespace gufo::ext::wmma {

#if defined(__GFX12__)
inline constexpr bool kGfx12 = true;
#else
inline constexpr bool kGfx12 = false;
#endif

__device__ __host__ constexpr std::uint32_t AccRow(std::uint32_t i,
                                                   std::uint32_t half) {
  return kGfx12 ? (8 * half) + i : (2 * i) + half;
}

__device__ __host__ constexpr std::uint32_t AccPos(std::uint32_t row) {
  return kGfx12 ? row : ((row % 2) * 8) + (row / 2);
}

#if defined(GUFO_WMMA_CUDA)
// ---------------------------------------------------------------------------
// NVIDIA backend (sm_80+): a 16x16x16 gfx11 tile as two m16n8 mma.sync halves.
//
// mma.m16n8k16 fragments, lane = 4 * g + t:
//   A (16x16): reg 0 = row g, k 2t..2t+1;  reg 1 = row g + 8, k 2t..;
//              reg 2 = row g, k 2t + 8..;  reg 3 = row g + 8, k 2t + 8..
//   B (16x8):  reg 0 = k 2t..2t+1, column g;  reg 1 = k 2t + 8.., column g
//   C/D (16x8): reg 0,1 = row g, columns 2t, 2t + 1; reg 2,3 = row g + 8.
// int8 m16n8k32 is the same with four k per register; the K = 16 product is
// padded with zeros (A regs 2,3 and B reg 1 are zero).
//
// Shuffles redistribute the gfx11 fragments (sixteen k per lane; B column n
// from lane n; A row m from lane m, or m + 16 for odd m unless the operands
// are "Dup") into that layout and the D tile back into gfx11's (lane l holds
// D[row 2i + l / 16][l % 16] in element i). Correct first, not fast.
// ---------------------------------------------------------------------------
namespace cuda_detail {

struct Words8 {
  unsigned v[8];
};

__device__ __forceinline__ unsigned Lane() {
  unsigned l;
  asm volatile("mov.u32 %0, %%laneid;" : "=r"(l));
  return l;
}

// Gathers this lane's A registers. `w` are the source lane's 32-bit words
// (8 for 16-bit types, 4 for int8); out[2 * q + rr] = words 4q + t of row
// g + 8 * rr, q < nw / 4.
template<bool Dup>
__device__ __forceinline__ void GatherA(const unsigned* w, int nw,
                                        unsigned (&out)[4]) {
  const unsigned t = Lane() & 3, g = (Lane() >> 2) & 7;
#pragma unroll
  for (int q = 0; q < 2; ++q) {
    if (q * 4 >= nw) {
      out[2 * q] = out[2 * q + 1] = 0;
      continue;
    }
#pragma unroll
    for (int rr = 0; rr < 2; ++rr) {
      const unsigned row = g + 8 * rr;
      const unsigned src = Dup ? row : ((row & 1) ? row + 16 : row);
      unsigned pick = 0;
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        const unsigned x = __shfl_sync(0xffffffffu, w[4 * q + k], src);
        if (t == static_cast<unsigned>(k)) pick = x;
      }
      out[2 * q + rr] = pick;
    }
  }
}

// B registers for column 8 * j + g: out[q] = words 4q + t of lane 8 * j + g.
__device__ __forceinline__ void GatherB(const unsigned* w, int nw, int j,
                                        unsigned (&out)[2]) {
  const unsigned t = Lane() & 3, g = (Lane() >> 2) & 7;
  const unsigned src = 8 * j + g;
#pragma unroll
  for (int q = 0; q < 2; ++q) {
    if (q * 4 >= nw) {
      out[q] = 0;
      continue;
    }
    unsigned pick = 0;
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      const unsigned x = __shfl_sync(0xffffffffu, w[4 * q + k], src);
      if (t == static_cast<unsigned>(k)) pick = x;
    }
    out[q] = pick;
  }
}

// c[i] (gfx11 layout, as raw words) -> mma C registers of column half j.
__device__ __forceinline__ void GatherC(const unsigned (&c)[8], int j,
                                        unsigned (&out)[4]) {
  const unsigned t = Lane() & 3, g = (Lane() >> 2) & 7;
#pragma unroll
  for (int rr = 0; rr < 2; ++rr) {
#pragma unroll
    for (int e = 0; e < 2; ++e) {
      const unsigned row = g + 8 * rr, col = 8 * j + 2 * t + e;
      const unsigned src = (row & 1) * 16 + col;  // element row / 2
      unsigned pick = 0;
#pragma unroll
      for (int i0 = 0; i0 < 4; ++i0) {
        const unsigned x = __shfl_sync(0xffffffffu, c[i0 + 4 * rr], src);
        if ((g >> 1) == static_cast<unsigned>(i0)) pick = x;
      }
      out[2 * rr + e] = pick;
    }
  }
}

// mma D registers of both column halves -> gfx11 layout.
__device__ __forceinline__ void ScatterD(const unsigned (&d)[2][4],
                                         unsigned (&out)[8]) {
  const unsigned lane = Lane();
  const unsigned h = lane >> 4, n = lane & 15;
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    const unsigned row = 2 * i + h;
    const unsigned src = 4 * (row & 7) + ((n & 7) >> 1);
    const int base = i >= 4 ? 2 : 0;  // uniform: rows 8.. live in regs 2, 3
    unsigned x[2][2];
#pragma unroll
    for (int j = 0; j < 2; ++j)
#pragma unroll
      for (int e = 0; e < 2; ++e)
        x[j][e] = __shfl_sync(0xffffffffu, d[j][base + e], src);
    out[i] = x[n >> 3][n & 1];
  }
}

template<int Kind>  // 0 = f16, 1 = bf16
__device__ __forceinline__ void MmaF(const unsigned (&a)[4],
                                     const unsigned (&b)[2], unsigned (&c)[4]) {
  float r0 = __uint_as_float(c[0]), r1 = __uint_as_float(c[1]),
        r2 = __uint_as_float(c[2]), r3 = __uint_as_float(c[3]);
  if constexpr (Kind == 0) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+f"(r0), "+f"(r1), "+f"(r2), "+f"(r3)
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
  } else {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+f"(r0), "+f"(r1), "+f"(r2), "+f"(r3)
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
  }
  c[0] = __float_as_uint(r0);
  c[1] = __float_as_uint(r1);
  c[2] = __float_as_uint(r2);
  c[3] = __float_as_uint(r3);
}

__device__ __forceinline__ void MmaS8(const unsigned (&a)[4],
                                      const unsigned (&b)[2],
                                      unsigned (&c)[4]) {
  int r0 = 0, r1 = 0, r2 = 0, r3 = 0;
  asm volatile(
      "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
      "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
      : "+r"(r0), "+r"(r1), "+r"(r2), "+r"(r3)
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
  c[0] = static_cast<unsigned>(r0);
  c[1] = static_cast<unsigned>(r1);
  c[2] = static_cast<unsigned>(r2);
  c[3] = static_cast<unsigned>(r3);
}

template<int Kind, bool Dup, typename V16, typename Acc>
__device__ __forceinline__ Acc Mma16(const V16& a, const V16& b,
                                     const Acc& acc) {
  static_assert(sizeof(V16) == 32);
  const Words8 aw = __builtin_bit_cast(Words8, a);
  const Words8 bw = __builtin_bit_cast(Words8, b);
  unsigned c[8];
#pragma unroll
  for (int i = 0; i < 8; ++i) c[i] = __float_as_uint(acc[i]);
  unsigned ra[4];
  GatherA<Dup>(aw.v, 8, ra);
  unsigned d[2][4];
#pragma unroll
  for (int j = 0; j < 2; ++j) {
    unsigned rb[2];
    GatherB(bw.v, 8, j, rb);
    GatherC(c, j, d[j]);
    MmaF<Kind>(ra, rb, d[j]);
  }
  unsigned out[8];
  ScatterD(d, out);
  Acc result = acc;
#pragma unroll
  for (int i = 0; i < 8; ++i) result[i] = __uint_as_float(out[i]);
  return result;
}

template<bool Clamp, bool Dup, typename Int4, typename Acc>
__device__ __forceinline__ Acc MmaInt8(const Int4& a, const Int4& b,
                                       const Acc& acc) {
  const unsigned aw[4] = {static_cast<unsigned>(a[0]),
                          static_cast<unsigned>(a[1]),
                          static_cast<unsigned>(a[2]),
                          static_cast<unsigned>(a[3])};
  const unsigned bw[4] = {static_cast<unsigned>(b[0]),
                          static_cast<unsigned>(b[1]),
                          static_cast<unsigned>(b[2]),
                          static_cast<unsigned>(b[3])};
  unsigned ra[4];
  GatherA<Dup>(aw, 4, ra);
  unsigned d[2][4];
#pragma unroll
  for (int j = 0; j < 2; ++j) {
    unsigned rb[2];
    GatherB(bw, 4, j, rb);
    d[j][0] = d[j][1] = d[j][2] = d[j][3] = 0;
    MmaS8(ra, rb, d[j]);  // the product alone: |sum| <= 16 * 128 * 128
  }
  unsigned product[8];
  ScatterD(d, product);
  Acc result = acc;
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    const long long sum = static_cast<long long>(acc[i]) +
                          static_cast<long long>(static_cast<int>(product[i]));
    if constexpr (Clamp) {
      result[i] = static_cast<int>(sum > 2147483647LL    ? 2147483647LL
                                   : sum < -2147483648LL ? -2147483648LL
                                                         : sum);
    } else {
      result[i] = static_cast<int>(static_cast<unsigned>(acc[i]) +
                                   product[i]);  // wraps like the hardware
    }
  }
  return result;
}

}  // namespace cuda_detail

// ---------------------------------------------------------------------------
// Native NVIDIA fragments (GUFO_CUDA_NATIVE). The engine's prefill kernels
// feed mma.m16n8k16 / m16n8k32 directly from shared memory (ldmatrix) or from
// registers laid out for the mma, and keep their accumulators in the mma's C
// layout during the K loop: a 16 x 16 tile held in a v8f / float[8] is the
// two n8 halves back to back (elements 0..3 = columns 0..7, 4..7 = columns
// 8..15; within a half c0,c1 = row g, columns 2t, 2t+1 and c2,c3 = row g + 8
// for lane = 4g + t). NativeToGfx11 converts a finished tile to the gfx11
// layout the epilogues use (once per tile, not per K step).
// The sum over k inside one mma is order-free, so operands may use any k
// permutation as long as A and B agree; accumulation inside an mma is
// hardware defined, so f16/bf16 results are not bit-identical to the
// emulation (int8 results are). Define GUFO_CUDA_NATIVE_MMA=0 to disable.
// ---------------------------------------------------------------------------
#ifndef GUFO_CUDA_NATIVE_MMA
#define GUFO_CUDA_NATIVE_MMA 1
#endif
#if GUFO_CUDA_NATIVE_MMA
#define GUFO_CUDA_NATIVE 1
namespace cuda_native {

__device__ __forceinline__ unsigned SmemAddr(const void* p) {
  return static_cast<unsigned>(__cvta_generic_to_shared(p));
}

/// Four 8x8 b16 matrices; lane l supplies the address of row (l & 7) of
/// matrix (l >> 3); r[i] is this lane's fragment of matrix i.
__device__ __forceinline__ void Ldmatrix4(unsigned addr, unsigned (&r)[4]) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
               : "r"(addr));
}

/// d (four floats at `base` of any float vector/array) += A(16x16) * B(16x8).
template<int Kind, int Base, typename Acc>  // Kind 0 = f16, 1 = bf16
__device__ __forceinline__ void MmaHalf(Acc& acc, const unsigned (&a)[4],
                                        unsigned b0, unsigned b1) {
  constexpr int base = Base;  // compile-time: the accumulators stay in registers
  float r0 = acc[base], r1 = acc[base + 1], r2 = acc[base + 2],
        r3 = acc[base + 3];
  if constexpr (Kind == 0) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+f"(r0), "+f"(r1), "+f"(r2), "+f"(r3)
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
  } else {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+f"(r0), "+f"(r1), "+f"(r2), "+f"(r3)
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
  }
  acc[base] = r0;
  acc[base + 1] = r1;
  acc[base + 2] = r2;
  acc[base + 3] = r3;
}

/// One 16 x 16 tile over a K32 block: both n8 halves, K16 lo then hi. `b0` /
/// `b1` are the ldmatrix results of tokens 0-7 / 8-15 (chunks 0..3 of the K32
/// block); `c_hi` may be `c_lo` (one chain) or a separate accumulator.
template<int Kind, typename AccLo, typename AccHi>
__device__ __forceinline__ void MmaK32(AccLo& c_lo, AccHi& c_hi,
                                       const unsigned (&a_lo)[4],
                                       const unsigned (&a_hi)[4],
                                       const unsigned (&b0)[4],
                                       const unsigned (&b1)[4]) {
  MmaHalf<Kind, 0>(c_lo, a_lo, b0[0], b0[1]);
  MmaHalf<Kind, 0>(c_hi, a_hi, b0[2], b0[3]);
  MmaHalf<Kind, 4>(c_lo, a_lo, b1[0], b1[1]);
  MmaHalf<Kind, 4>(c_hi, a_hi, b1[2], b1[3]);
}

/// Exact int32 product of A(16x32) * B(32x8) (s8), no accumulation.
__device__ __forceinline__ void MmaS8Product(int (&d)[4],
                                             const unsigned (&a)[4],
                                             unsigned b0, unsigned b1) {
  int r0 = 0, r1 = 0, r2 = 0, r3 = 0;
  asm volatile(
      "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
      "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
      : "+r"(r0), "+r"(r1), "+r"(r2), "+r"(r3)
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
  d[0] = r0;
  d[1] = r1;
  d[2] = r2;
  d[3] = r3;
}

/// A finished tile (two n8 halves of mma C registers) in the gfx11 layout.
template<typename Acc>
__device__ __forceinline__ Acc NativeToGfx11(const Acc& acc) {
  unsigned d[2][4];
#pragma unroll
  for (int j = 0; j < 2; ++j)
#pragma unroll
    for (int e = 0; e < 4; ++e)
      d[j][e] = __float_as_uint(acc[4 * j + e]);
  unsigned out[8];
  cuda_detail::ScatterD(d, out);
  Acc result = acc;
#pragma unroll
  for (int i = 0; i < 8; ++i)
    result[i] = __uint_as_float(out[i]);
  return result;
}

/// In-place form for plain float[8] accumulators.
template<typename Acc>
__device__ __forceinline__ void NativeToGfx11InPlace(Acc& acc) {
  unsigned d[2][4];
#pragma unroll
  for (int j = 0; j < 2; ++j)
#pragma unroll
    for (int e = 0; e < 4; ++e)
      d[j][e] = __float_as_uint(acc[4 * j + e]);
  unsigned out[8];
  cuda_detail::ScatterD(d, out);
#pragma unroll
  for (int i = 0; i < 8; ++i)
    acc[i] = __uint_as_float(out[i]);
}

}  // namespace cuda_native
#endif  // GUFO_CUDA_NATIVE_MMA
#endif  // GUFO_WMMA_CUDA

#if defined(__GFX12__)
/// The value of `v` in the same position of the other half-wave (lane ^ 16).
__device__ __forceinline__ unsigned OtherHalfWave(unsigned v) {
  return static_cast<unsigned>(
      __builtin_amdgcn_permlanex16(static_cast<int>(v), static_cast<int>(v),
                                   0x76543210, 0xfedcba98, false, false));
}

// Which lanes' operand registers a gfx11 WMMA actually reads (measured on
// gfx1151 with a probe kernel; the documented "lanes l and l + 16 hold the
// same data" is only what a well-behaved caller provides):
//   B  column n is read from lane n (the lower half-wave only);
//   A  row m is read from lane m for even m and from lane m + 16 for odd m.
// Some kernels park different data in the lanes the hardware does not read,
// so the emulation must take each row's and column's data from the lane gfx11
// would have read. gfx12 wants k 0..7 from half-wave 0 and k 8..15 from
// half-wave 1, i.e. 32-bit words 0..3 / 4..7 of the source lane.

/// This lane's share of an A fragment (see above).
template<typename V8, typename V16>
__device__ __forceinline__ V8 FragHalfA(const V16& fragment) {
  static_assert(sizeof(V16) == 32 && sizeof(V8) == 16);
  using U8 = __attribute__((ext_vector_type(8))) unsigned;
  using U4 = __attribute__((ext_vector_type(4))) unsigned;
  const U8 words = __builtin_bit_cast(U8, fragment);
  const unsigned lane = __lane_id();
  const bool upper = (lane & 16) != 0;
  const bool odd_row = (lane & 1) != 0;
  U4 half;
#pragma unroll
  for (int q = 0; q < 4; ++q) {
    // Send the words the partner lane may need (its half is the other one).
    const unsigned from_partner =
        OtherHalfWave(upper ? words[q] : words[4 + q]);
    half[q] =
        (upper == odd_row) ? (upper ? words[4 + q] : words[q]) : from_partner;
  }
  return __builtin_bit_cast(V8, half);
}

/// This lane's share of a B fragment (see above).
template<typename V8, typename V16>
__device__ __forceinline__ V8 FragHalfB(const V16& fragment) {
  static_assert(sizeof(V16) == 32 && sizeof(V8) == 16);
  using U8 = __attribute__((ext_vector_type(8))) unsigned;
  using U4 = __attribute__((ext_vector_type(4))) unsigned;
  const U8 words = __builtin_bit_cast(U8, fragment);
  const bool upper = (__lane_id() & 16) != 0;
  U4 half;
#pragma unroll
  for (int q = 0; q < 4; ++q) {
    const unsigned from_lower = OtherHalfWave(words[4 + q]);
    half[q] = upper ? from_lower : words[q];
  }
  return __builtin_bit_cast(V8, half);
}

/// For operands that hold the same data in both half-waves (every kernel that
/// loads a fragment by `lane % 16`): each lane simply keeps its own half, with
/// no cross-lane traffic. Wrong for kernels that park other data in the lanes
/// gfx11 does not read; those use FragHalfA / FragHalfB.
template<typename V8, typename V16>
__device__ __forceinline__ V8 FragHalfOwn(const V16& fragment) {
  static_assert(sizeof(V16) == 32 && sizeof(V8) == 16);
  using U8 = __attribute__((ext_vector_type(8))) unsigned;
  using U4 = __attribute__((ext_vector_type(4))) unsigned;
  const U8 words = __builtin_bit_cast(U8, fragment);
  const bool upper = (__lane_id() & 16) != 0;
  U4 half;
#pragma unroll
  for (int q = 0; q < 4; ++q)
    half[q] = upper ? words[4 + q] : words[q];
  return __builtin_bit_cast(V8, half);
}
#endif

/// C += A * B, F16 inputs, F32 accumulate. A and B are any 32-byte fragment
/// type holding sixteen halves.
template<typename V16, typename Acc>
__device__ __forceinline__ Acc F16(const V16& a, const V16& b, const Acc& c) {
#if defined(__GFX12__)
  using V8 = __attribute__((ext_vector_type(8))) _Float16;
  return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(FragHalfA<V8>(a),
                                                          FragHalfB<V8>(b), c);
#elif defined(GUFO_WMMA_CUDA)
  return cuda_detail::Mma16<0, false>(a, b, c);
#else
  using V16h = __attribute__((ext_vector_type(16))) _Float16;
  return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(
      __builtin_bit_cast(V16h, a), __builtin_bit_cast(V16h, b), c);
#endif
}

/// C += A * B, BF16 inputs, F32 accumulate.
template<typename V16, typename Acc>
__device__ __forceinline__ Acc Bf16(const V16& a, const V16& b, const Acc& c) {
#if defined(__GFX12__)
  using V8 = __attribute__((ext_vector_type(8))) short;
  return __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(FragHalfA<V8>(a),
                                                           FragHalfB<V8>(b), c);
#elif defined(GUFO_WMMA_CUDA)
  return cuda_detail::Mma16<1, false>(a, b, c);
#else
  using V16s = __attribute__((ext_vector_type(16))) short;
  return __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(
      __builtin_bit_cast(V16s, a), __builtin_bit_cast(V16s, b), c);
#endif
}

/// C += A * B, signed 8-bit inputs (sixteen bytes per lane as four ints),
/// 32-bit integer accumulate.
template<bool Clamp, typename Int4, typename Acc>
__device__ __forceinline__ Acc Iu8(const Int4& a, const Int4& b, const Acc& c) {
#if defined(__GFX12__)
  using Int2 = __attribute__((__vector_size__(2 * sizeof(int)))) int;
  using V4i = __attribute__((ext_vector_type(4))) int;
  using V2i = __attribute__((ext_vector_type(2))) int;
  const V4i av = {a[0], a[1], a[2], a[3]};
  const V4i bv = {b[0], b[1], b[2], b[3]};
  // Same lane rules as FragHalfA / FragHalfB, on two 32-bit words per half.
  const unsigned lane = __lane_id();
  const bool upper = (lane & 16) != 0;
  const bool odd_row = (lane & 1) != 0;
  int a_half[2], b_half[2];
#pragma unroll
  for (int q = 0; q < 2; ++q) {
    const int from_partner = static_cast<int>(
        OtherHalfWave(static_cast<unsigned>(upper ? av[q] : av[2 + q])));
    a_half[q] = (upper == odd_row) ? (upper ? av[2 + q] : av[q]) : from_partner;
    const int from_lower =
        static_cast<int>(OtherHalfWave(static_cast<unsigned>(bv[2 + q])));
    b_half[q] = upper ? from_lower : bv[q];
  }
  const Int2 a2 = {a_half[0], a_half[1]};
  const Int2 b2 = {b_half[0], b_half[1]};
  (void)sizeof(V2i);
  return __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, a2, true, b2, c,
                                                          Clamp);
#elif defined(GUFO_WMMA_CUDA)
  return cuda_detail::MmaInt8<Clamp, false>(a, b, c);
#else
  return __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a, true, b, c, Clamp);
#endif
}

// Variants for kernels whose A and B hold the same data in both half-waves
// (fragments loaded by lane % 16): identical results on gfx11, and on gfx12
// no cross-lane permutes.

template<typename V16, typename Acc>
__device__ __forceinline__ Acc F16Dup(const V16& a, const V16& b,
                                      const Acc& c) {
#if defined(__GFX12__)
  using V8 = __attribute__((ext_vector_type(8))) _Float16;
  return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(
      FragHalfOwn<V8>(a), FragHalfOwn<V8>(b), c);
#elif defined(GUFO_WMMA_CUDA)
  return cuda_detail::Mma16<0, true>(a, b, c);
#else
  return F16(a, b, c);
#endif
}

template<typename V16, typename Acc>
__device__ __forceinline__ Acc Bf16Dup(const V16& a, const V16& b,
                                       const Acc& c) {
#if defined(__GFX12__)
  using V8 = __attribute__((ext_vector_type(8))) short;
  return __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(
      FragHalfOwn<V8>(a), FragHalfOwn<V8>(b), c);
#elif defined(GUFO_WMMA_CUDA)
  return cuda_detail::Mma16<1, true>(a, b, c);
#else
  return Bf16(a, b, c);
#endif
}

template<bool Clamp, typename Int4, typename Acc>
__device__ __forceinline__ Acc Iu8Dup(const Int4& a, const Int4& b,
                                      const Acc& c) {
#if defined(__GFX12__)
  using Int2 = __attribute__((__vector_size__(2 * sizeof(int)))) int;
  const bool upper = (__lane_id() & 16) != 0;
  const Int2 a2 = upper ? Int2{a[2], a[3]} : Int2{a[0], a[1]};
  const Int2 b2 = upper ? Int2{b[2], b[3]} : Int2{b[0], b[1]};
  return __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, a2, true, b2, c,
                                                          Clamp);
#elif defined(GUFO_WMMA_CUDA)
  return cuda_detail::MmaInt8<Clamp, true>(a, b, c);
#else
  return Iu8<Clamp>(a, b, c);
#endif
}

/// Whether the wave64 matrix kernels may run on the current device. They use
/// gfx11's wave64 WMMA layout; gfx12 has its own, not ported, so on gfx12 the
/// callers fall back to the wave32 kernels. GUFO_GFX12_WAVE64=1 forces them on
/// (they trap on gfx12 where a wave64 WMMA is reached).
__host__ inline bool Wave64Supported() {
  static std::atomic<int> cache[16] = {};
  int device = 0;
  if (hipGetDevice(&device) != hipSuccess || device < 0 || device >= 16)
    return true;
  int value = cache[device].load(std::memory_order_relaxed);
  if (value == 0) {
    hipDeviceProp_t properties{};
    bool supported = true;
    if (hipGetDeviceProperties(&properties, device) == hipSuccess &&
        std::strncmp(properties.gcnArchName, "gfx12", 5) == 0) {
      const char* force = std::getenv("GUFO_GFX12_WAVE64");
      supported = force != nullptr && force[0] == '1';
    }
    value = supported ? 1 : 2;
    cache[device].store(value, std::memory_order_relaxed);
  }
  return value == 1;
}

}  // namespace gufo::ext::wmma
