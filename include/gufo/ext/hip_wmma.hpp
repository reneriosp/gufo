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
