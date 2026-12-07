#ifndef GUFO_QWEN4EXP_ROCM_KV_FORMAT_HPP_
#define GUFO_QWEN4EXP_ROCM_KV_FORMAT_HPP_

// The main K/V cache holds either 16-bit floats (default) or 8-bit FP8 E4M3 (GUFO_KV_BITS=8): half the memory and half
// the bytes read per attention pass. Offsets stay in elements either way, and readers turn eight codes back into eight
// halves at the load, so the attention arithmetic is the same. Magnitudes below E4M3's smallest normal (2^-6) are
// rounded to 0 or 2^-6, which keeps the decode to a few integer operations; larger than 448 saturate.

#include <cstdint>
#include <cstdlib>
#include <cstring>

#if defined(__HIPCC__) || defined(__CUDACC__)
#define GUFO_KV_HD __host__ __device__ __forceinline__
#else
#define GUFO_KV_HD inline
#endif

namespace gufo::models::qwen4exp::rocm {

/// Whether this process stores the K/V cache in 8 bits. Read once.
inline bool KvFp8() {
  static const bool fp8 = [] {
    const char* const v = std::getenv("GUFO_KV_BITS");
    return v != nullptr && std::strcmp(v, "8") == 0;
  }();
  return fp8;
}
/// Bytes of one cache element.
inline std::size_t KvElementBytes() { return KvFp8() ? 1 : 2; }

GUFO_KV_HD std::uint8_t EncodeE4m3(float value) {
  std::uint32_t bits;
  __builtin_memcpy(&bits, &value, sizeof(bits));
  const std::uint32_t sign = (bits >> 24) & 0x80u;
  std::uint32_t mag = bits & 0x7fffffffu;
  if (mag < 0x3c000000u)  // below 2^-7
    return static_cast<std::uint8_t>(sign);
  if (mag < 0x3c800000u)  // [2^-7, 2^-6): the smallest normal
    mag = 0x3c800000u;
  if (mag > 0x43e00000u)  // 448, also infinities and NaN
    mag = 0x43e00000u;
  // Round to three mantissa bits (half away from zero); the carry moves the exponent.
  const std::uint32_t rounded = (mag + (1u << 19)) >> 20;
  return static_cast<std::uint8_t>(sign | (rounded - (120u << 3)));
}

/// Two codes, in bits 0-7 and 16-23 of `pair`, as two halves.
GUFO_KV_HD std::uint32_t E4m3PairToHalves(std::uint32_t pair) {
  const std::uint32_t mag = pair & 0x007f007fu;
  const std::uint32_t nonzero = (mag + 0x007f007fu) & 0x00800080u;
  return ((pair & 0x00800080u) << 8) | ((mag << 7) + (nonzero << 6));
}
/// Four codes of `word` as halves: codes 0 and 1 in `low`, 2 and 3 in `high`.
GUFO_KV_HD void E4m3WordToHalves(std::uint32_t word, std::uint32_t* low, std::uint32_t* high) {
  *low = E4m3PairToHalves((word & 0xffu) | ((word & 0xff00u) << 8));
  *high = E4m3PairToHalves(((word >> 16) & 0xffu) | ((word >> 8) & 0x00ff0000u));
}

#if defined(__HIPCC__) || defined(__CUDACC__)
/// Element `index` of a cache whose base pointer is typed as halves.
template<bool kFp8>
__device__ __forceinline__ void StoreKvElement(__half* base, std::size_t index, float value) {
  if constexpr (kFp8)
    reinterpret_cast<std::uint8_t*>(base)[index] = EncodeE4m3(value);
  else
    base[index] = __float2half(value);
}
/// Eight elements from `index` (a multiple of 8) as eight halves.
template<bool kFp8>
__device__ __forceinline__ uint4 LoadKv8(const __half* base, std::size_t index) {
  if constexpr (kFp8) {
    const uint2 codes = *reinterpret_cast<const uint2*>(reinterpret_cast<const std::uint8_t*>(base) + index);
    uint4 out;
    E4m3WordToHalves(codes.x, &out.x, &out.y);
    E4m3WordToHalves(codes.y, &out.z, &out.w);
    return out;
  } else {
    return *reinterpret_cast<const uint4*>(base + index);
  }
}
#endif

}  // namespace gufo::models::qwen4exp::rocm

#endif  // GUFO_QWEN4EXP_ROCM_KV_FORMAT_HPP_
