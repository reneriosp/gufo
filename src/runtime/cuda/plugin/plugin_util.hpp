// Pure host helpers of the CUDA plugin (no CUDA headers): device selection strings. Header-only so tests can use it.
#pragma once

#include <cctype>
#include <cstdint>
#include <cstdio>
#include <string>

namespace gufo::cuda::plugin_internal {

struct PciAddress {
  bool has_domain = false;
  uint32_t domain = 0, bus = 0, device = 0, function = 0;
};

// Parses "[dddd[dddd]:]bb:dd.f" in hex (nvidia-smi prints "00000000:03:00.0", sysfs "0000:03:00.0", lspci "03:00.0").
inline bool ParsePciAddress(const std::string& text, PciAddress* out) {
  unsigned a = 0, b = 0, c = 0, d = 0;
  char tail = 0;
  // domain:bus:dev.fn (domain up to 8 hex digits)
  if (std::sscanf(text.c_str(), "%x:%x:%x.%x%c", &a, &b, &c, &d, &tail) == 4 && text.find(':') != std::string::npos &&
      text.find(':', text.find(':') + 1) != std::string::npos) {
    out->has_domain = true; out->domain = a; out->bus = b; out->device = c; out->function = d;
    return b < 256 && c < 32 && d < 8;
  }
  if (std::sscanf(text.c_str(), "%x:%x.%x%c", &a, &b, &c, &tail) == 3) {
    out->has_domain = false; out->domain = 0; out->bus = a; out->device = b; out->function = c;
    return a < 256 && b < 32 && c < 8;
  }
  return false;
}

inline std::string FormatPci(const PciAddress& p) {
  char buf[40];
  std::snprintf(buf, sizeof buf, "%04x:%02x:%02x.%x", p.domain, p.bus, p.device, p.function);
  return buf;
}

// True if `spec` names the device with PCI address `device_pci` (a full address as returned by cudaDeviceGetPCIBusId).
inline bool PciMatches(const std::string& spec, const std::string& device_pci) {
  PciAddress want, have;
  if (!ParsePciAddress(spec, &want) || !ParsePciAddress(device_pci, &have)) return false;
  if (want.has_domain && want.domain != have.domain) return false;
  return want.bus == have.bus && want.device == have.device && want.function == have.function;
}

inline std::string Lower(std::string s) {
  for (char& c : s) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
  return s;
}

// UUID match, case-insensitive, with or without the "GPU-" prefix. `device_uuid` is "GPU-xxxxxxxx-...".
inline bool UuidMatches(const std::string& spec, const std::string& device_uuid) {
  auto strip = [](std::string s) {
    s = Lower(std::move(s));
    if (s.rfind("gpu-", 0) == 0) s.erase(0, 4);
    return s;
  };
  const std::string a = strip(spec);
  return a.size() >= 8 && a == strip(device_uuid);
}

// "GPU-" + 8-4-4-4-12 hex from 16 raw bytes.
inline std::string FormatUuid(const unsigned char bytes[16]) {
  char buf[48];
  std::snprintf(buf, sizeof buf, "GPU-%02x%02x%02x%02x-%02x%02x-%02x%02x-%02x%02x-%02x%02x%02x%02x%02x%02x", bytes[0], bytes[1],
                bytes[2], bytes[3], bytes[4], bytes[5], bytes[6], bytes[7], bytes[8], bytes[9], bytes[10], bytes[11],
                bytes[12], bytes[13], bytes[14], bytes[15]);
  return buf;
}


// One line per component that planned device memory: what its plan said against what the card's free memory dropped by.
// A difference over 8 MiB is a WARNING with the breakdown (an accounting bug: something allocated that the plan missed).
inline void LogMemoryPlan(const char* what, uint64_t planned, uint64_t used, uint64_t free_now, const std::string& breakdown) {
  const auto mib = [](uint64_t b) { return static_cast<double>(b) / (1 << 20); };
  const int64_t diff = static_cast<int64_t>(used) - static_cast<int64_t>(planned);
  std::fprintf(stderr, "[cuda-plugin] memory plan (%s): planned %.1f MiB, used %.1f MiB (free %.1f MiB)%s\n", what, mib(planned),
               mib(used), mib(free_now), breakdown.empty() ? "" : (" [" + breakdown + "]").c_str());
  if (planned != 0 && (diff > (8 << 20) || diff < -(8 << 20)))
    std::fprintf(stderr, "[cuda-plugin] WARNING memory plan (%s) is off by %+.1f MiB: used %.1f MiB, planned %.1f MiB; breakdown [%s]\n",
                 what, mib(static_cast<uint64_t>(diff < 0 ? -diff : diff)) * (diff < 0 ? -1 : 1), mib(used), mib(planned),
                 breakdown.c_str());
}

}  // namespace gufo::cuda::plugin_internal
