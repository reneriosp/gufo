// Loads the real plugin through the loader, lists the devices and selects the 5070 Ti by PCI address.
// Exit 77 (ctest SKIP) when there is no NVIDIA driver or device in this environment.
#include <unistd.h>

#include <cstdio>
#include <cstdlib>
#include <string>

#include "check.hpp"
#include "src/runtime/cuda/plugin_loader.hpp"

using namespace gufo::cuda;

int main() {
  if (::access("/dev/nvidia0", R_OK | W_OK) != 0) {
    std::printf("plugin_test: SKIP (no /dev/nvidia0)\n");
    return 77;
  }
  std::string err;
  LoadedPlugin p;
  if (!LoadPluginFromPath(PLUGIN_PATH, nullptr, /*enforce_trust=*/false, &p, &err)) {
    if (err.find("no_driver") != std::string::npos || err.find("no_device") != std::string::npos) {
      std::printf("plugin_test: SKIP (%s)\n", err.c_str());
      return 77;
    }
    std::fprintf(stderr, "load failed: %s\n", err.c_str());
    return 1;
  }
  const gufo_cuda_plugin_v1* api = p.api;
  int32_t n = 0;
  CHECK(api->device_count(&n) == GUFO_CUDA_OK);
  CHECK(n >= 1);
  for (int32_t i = 0; i < n; ++i) {
    gufo_cuda_device_info d{};
    CHECK(api->get_device_info(i, &d) == GUFO_CUDA_OK);
    std::printf("device %d: %s pci=%s uuid=%s sm_%d%d total=%llu MiB free=%llu MiB max_dyn_smem=%llu\n", d.index, d.name, d.pci_bus_id,
                d.uuid, d.sm_major, d.sm_minor, (unsigned long long)(d.total_bytes >> 20), (unsigned long long)(d.free_bytes >> 20),
                (unsigned long long)d.max_dynamic_smem);
    CHECK(d.total_bytes > 0 && d.free_bytes <= d.total_bytes && d.pci_bus_id[0] && d.uuid[0] == 'G');
  }
  const char* env = std::getenv("GUFO_CUDA_DEVICE");
  const std::string spec = env && *env ? env : "03:00.0";
  int32_t idx = -1;
  gufo_cuda_status s = api->select_device_by_uuid_or_pci(spec.c_str(), &idx);
  CHECK_MSG(s == GUFO_CUDA_OK, std::string("select ") + spec + ": " + api->get_last_error());
  if (s == GUFO_CUDA_OK) {
    gufo_cuda_device_info d{};
    CHECK(api->get_device_info(idx, &d) == GUFO_CUDA_OK);
    std::printf("selected %s -> index %d: %s sm_%d%d\n", spec.c_str(), idx, d.name, d.sm_major, d.sm_minor);
    // the same device by every spelling
    int32_t again = -1;
    CHECK(api->select_device_by_uuid_or_pci(d.uuid, &again) == GUFO_CUDA_OK && again == idx);
    CHECK(api->select_device_by_uuid_or_pci(d.uuid + 4, &again) == GUFO_CUDA_OK && again == idx);
    CHECK(api->select_device_by_uuid_or_pci(d.pci_bus_id, &again) == GUFO_CUDA_OK && again == idx);
    const std::string long_pci = "0000" + std::string(d.pci_bus_id);
    CHECK(api->select_device_by_uuid_or_pci(long_pci.c_str(), &again) == GUFO_CUDA_OK && again == idx);
    uint64_t f = 0, t = 0;
    CHECK(api->query_memory && api->query_memory(idx, &f, &t) == GUFO_CUDA_OK && t > 0 && f <= t);
    if (spec == "03:00.0") CHECK_MSG(d.sm_major == 12, "expected an sm_120 device at 03:00.0");
  }
  CHECK(api->select_device_by_uuid_or_pci("ff:00.0", &idx) == GUFO_CUDA_NO_DEVICE);
  CHECK(std::string(api->get_last_error()).find("ff:00.0") != std::string::npos);
  CHECK(api->select_device_by_uuid_or_pci("", &idx) == GUFO_CUDA_INVALID_ARGUMENT);
  { gufo_cuda_device_info junk{}; CHECK(api->get_device_info(99, &junk) == GUFO_CUDA_INVALID_ARGUMENT); }
  UnloadPlugin(&p);
  return Finish("plugin_test");
}
