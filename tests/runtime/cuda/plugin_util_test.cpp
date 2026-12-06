#include <string>

#include "check.hpp"
#include "src/runtime/cuda/plugin/plugin_util.hpp"

using namespace gufo::cuda::plugin_internal;

int main() {
  const std::string dev = "0000:03:00.0";
  CHECK(PciMatches("0000:03:00.0", dev));
  CHECK(PciMatches("00000000:03:00.0", dev));  // nvidia-smi style
  CHECK(PciMatches("03:00.0", dev));
  CHECK(PciMatches("0000:03:00.0", "0000:03:00.0"));
  CHECK(!PciMatches("0001:03:00.0", dev));      // other domain
  CHECK(!PciMatches("04:00.0", dev));
  CHECK(!PciMatches("03:00.1", dev));
  CHECK(!PciMatches("", dev));
  CHECK(!PciMatches("GPU-1234", dev));
  CHECK(!PciMatches("zz:00.0", dev));
  CHECK(PciMatches("0A:00.0", "0000:0a:00.0"));  // case-insensitive hex

  const unsigned char b[16] = {0xde, 0xad, 0xbe, 0xef, 0x01, 0x02, 0x03, 0x04, 0x05, 0x06, 0x07, 0x08, 0x09, 0x0a, 0x0b, 0x0c};
  const std::string u = FormatUuid(b);
  CHECK(u == "GPU-deadbeef-0102-0304-0506-0708090a0b0c");
  CHECK(UuidMatches(u, u));
  CHECK(UuidMatches("deadbeef-0102-0304-0506-0708090a0b0c", u));
  CHECK(UuidMatches("GPU-DEADBEEF-0102-0304-0506-0708090A0B0C", u));
  CHECK(!UuidMatches("GPU-deadbeef-0102-0304-0506-0708090a0b0d", u));
  CHECK(!UuidMatches("GPU-", u));
  CHECK(!UuidMatches("", u));
  return Finish("plugin_util_test");
}
