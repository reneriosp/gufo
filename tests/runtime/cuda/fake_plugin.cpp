// A stand-in plugin for loader tests. FAKE_PLUGIN_MODE (read at entry/init time): "" = good, "badabi", "small", "initfail".
#include <cstdlib>
#include <cstring>
#include <string>

#include "gufo/cuda_plugin_abi.h"

namespace {
std::string Mode() { const char* m = std::getenv("FAKE_PLUGIN_MODE"); return m ? m : ""; }
int g_shutdowns = 0;
gufo_cuda_status Init(const gufo_cuda_host_services* host) {
  if (host && host->log) host->log(GUFO_CUDA_LOG_INFO, "fake plugin init");
  return Mode() == "initfail" ? GUFO_CUDA_NO_DRIVER : GUFO_CUDA_OK;
}
void Shutdown() { ++g_shutdowns; }
gufo_cuda_status Count(int32_t* n) { *n = 1; return GUFO_CUDA_OK; }
gufo_cuda_status Info(int32_t i, gufo_cuda_device_info* out) {
  if (i != 0) return GUFO_CUDA_INVALID_ARGUMENT;
  std::memset(out, 0, sizeof *out);
  out->size = sizeof *out; std::strcpy(out->name, "fake"); std::strcpy(out->pci_bus_id, "0000:03:00.0");
  out->sm_major = 12; out->total_bytes = 16ull << 30; out->free_bytes = 15ull << 30;
  return GUFO_CUDA_OK;
}
gufo_cuda_status Select(const char* s, int32_t* idx) { if (std::strcmp(s, "03:00.0") != 0) return GUFO_CUDA_NO_DEVICE; *idx = 0; return GUFO_CUDA_OK; }
const char* LastError() { return "fake: no libcuda.so.1"; }
int32_t Probe() { return 7; }
gufo_cuda_plugin_v1 g_plugin;
}  // namespace

extern "C" GUFO_CUDA_PLUGIN_EXPORT const gufo_cuda_plugin_v1* gufo_cuda_plugin_entry_v1(void) {
  std::memset(&g_plugin, 0, sizeof g_plugin);
  g_plugin.abi_version = Mode() == "badabi" ? 99 : GUFO_CUDA_PLUGIN_ABI_VERSION;
  g_plugin.size = Mode() == "small" ? 16 : sizeof g_plugin;
  g_plugin.init = &Init; g_plugin.shutdown = &Shutdown; g_plugin.device_count = &Count; g_plugin.get_device_info = &Info;
  g_plugin.select_device_by_uuid_or_pci = &Select; g_plugin.get_last_error = &LastError; g_plugin.isolation_probe = &Probe;
  return &g_plugin;
}
