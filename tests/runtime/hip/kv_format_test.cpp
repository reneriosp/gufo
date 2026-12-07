#include "src/families/qwen/qwen4exp_engine/rocm/kv_format.hpp"

#include <cmath>
#include <cstdlib>
#include <iostream>

using namespace gufo::models::qwen4exp::rocm;

namespace {
void Expect(bool ok, const char* what) {
  if (!ok) {
    std::cerr << what << '\n';
    std::abort();
  }
}
float Reference(unsigned code) {  // E4M3 as specified
  const int e = (code >> 3) & 15, m = code & 7;
  const float a = e == 0 ? std::ldexp(m / 8.0f, -6) : std::ldexp(1.0f + m / 8.0f, e - 7);
  return (code & 0x80) ? -a : a;
}
float Half(unsigned h) {
  const int e = (h >> 10) & 31, m = h & 1023;
  const float a = e == 0 ? std::ldexp(m / 1024.0f, -14) : std::ldexp(1.0f + m / 1024.0f, e - 15);
  return (h & 0x8000) ? -a : a;
}
}  // namespace

int main() {
  // Every code the encoder can produce: normals and the two zeros (0x7f is NaN).
  for (unsigned code = 0; code < 256; ++code) {
    if ((code & 0x7f) == 0x7f || ((code & 0x7f) != 0 && (code & 0x7f) < 8))
      continue;
    Expect(EncodeE4m3(Reference(code)) == code, "a representable value encodes to its code");
    for (int slot = 0; slot < 4; ++slot) {
      std::uint32_t lo, hi;
      E4m3WordToHalves((0x5a5a5a5au & ~(0xffu << (8 * slot))) | (code << (8 * slot)), &lo, &hi);
      const std::uint32_t w = slot < 2 ? lo : hi;
      Expect(Half((w >> (16 * (slot & 1))) & 0xffff) == Reference(code), "decode matches the format in every slot");
    }
  }
  // Any value: the nearest representable one (relative error at most 1/16 in range).
  for (float x = 0.0158f; x < 440.0f; x *= 1.0007f)
    for (float v : {x, -x})
      Expect(std::fabs(Reference(EncodeE4m3(v)) - v) <= std::fabs(v) / 16.0f + 1e-7f, "rounding error");
  Expect(Reference(EncodeE4m3(1e9f)) == 448.0f && Reference(EncodeE4m3(-1e9f)) == -448.0f, "saturates");
  Expect(Reference(EncodeE4m3(0.001f)) == 0.0f && Reference(EncodeE4m3(0.012f)) == std::ldexp(1.0f, -6), "tiny values");
  std::cout << "K/V format checks passed.\n";
}
