// libgufo_cuda.so: the CUDA plugin of Gufo (ABI: include/gufo/cuda_plugin_abi.h).
// Built with clang-CUDA (sm_120), static cudart, -fvisibility=hidden: the only exported symbol is the entry point, so
// the plugin's C++ symbols never meet the server's (same sources are compiled into both for the shared kernels).
// Nothing here throws across the C boundary.
#include <cuda_runtime.h>
#include <dlfcn.h>

#include <chrono>
#include <cstdio>
#include <cstring>
#include <exception>
#include <mutex>
#include <string>
#include <vector>

#include "gufo/cuda_plugin_abi.h"
#include "src/runtime/cuda/plugin/expert_helper.hpp"
#include "src/runtime/cuda/plugin/layer_stage.hpp"
#include "src/runtime/cuda/plugin/plugin_util.hpp"

namespace gufo::cuda::plugin_internal {

// Tiny kernel: its presence proves the fat binary has an image for the device (sm_120), checked in init().
__global__ void PingKernel(int* out) {
  if (out) *out = 1;
}

// The symbol-isolation test defines a function with this exact name in the host executable and expects the plugin to
// call its own one. noinline so the call really goes through a symbol.
__attribute__((noinline)) int32_t IsolationProbeValue() { return 1111; }

namespace {

struct State {
  std::mutex mutex;
  bool initialised = false;
  void (*log)(int, const char*) = nullptr;
  int device_count = 0;
  std::vector<gufo_cuda_device_info> devices;  // static fields only; free_bytes refreshed on demand
};
State g_state;
thread_local std::string t_error;

void Log(int level, const std::string& msg) {
  if (g_state.log) g_state.log(level, msg.c_str());
}

gufo_cuda_status SetError(gufo_cuda_status s, const std::string& what) {
  t_error = what;
  return s;
}

gufo_cuda_status FromCuda(cudaError_t e, const char* what) {
  const std::string text = std::string(what) + ": " + cudaGetErrorName(e) + " (" + cudaGetErrorString(e) + ")";
  gufo_cuda_status s;
  switch (e) {
    case cudaSuccess: return GUFO_CUDA_OK;
    case cudaErrorInsufficientDriver:
    case cudaErrorStubLibrary:
    case cudaErrorSystemDriverMismatch:
    case cudaErrorCompatNotSupportedOnDevice:
      s = GUFO_CUDA_DRIVER_MISMATCH; break;
    case cudaErrorNoDevice:
    case cudaErrorInvalidDevice:
    case cudaErrorDevicesUnavailable:
      s = GUFO_CUDA_NO_DEVICE; break;
    case cudaErrorNoKernelImageForDevice:
    case cudaErrorInvalidPtx:
    case cudaErrorUnsupportedPtxVersion:
      s = GUFO_CUDA_UNSUPPORTED_SHAPE; break;
    case cudaErrorMemoryAllocation:
      s = GUFO_CUDA_OUT_OF_MEMORY; break;
    case cudaErrorECCUncorrectable:
    case cudaErrorHardwareStackError:
    case cudaErrorIllegalInstruction:
    case cudaErrorMisalignedAddress:
    case cudaErrorIllegalAddress:
    case cudaErrorLaunchFailure:
      s = GUFO_CUDA_DEVICE_LOST; break;
    case cudaErrorLaunchTimeout:
      s = GUFO_CUDA_TIMEOUT; break;
    case cudaErrorInvalidValue:
      s = GUFO_CUDA_INVALID_ARGUMENT; break;
    default:
      s = GUFO_CUDA_INTERNAL; break;
  }
  return SetError(s, text);
}

// Is libcuda.so.1 loadable at all? Distinguishes "no driver" from "driver too old" when cudart reports
// cudaErrorInsufficientDriver / cudaErrorStubLibrary for both.
bool DriverLibraryPresent(std::string* why) {
  void* h = dlopen("libcuda.so.1", RTLD_LAZY | RTLD_LOCAL);
  if (!h) {
    const char* e = dlerror();
    if (why) *why = e ? e : "dlopen(libcuda.so.1) failed";
    return false;
  }
  dlclose(h);
  return true;
}

void CopyStr(char* dst, size_t cap, const std::string& s) {
  std::strncpy(dst, s.c_str(), cap - 1);
  dst[cap - 1] = '\0';
}

gufo_cuda_status Enumerate() {
  int n = 0;
  cudaError_t e = cudaGetDeviceCount(&n);
  if (e != cudaSuccess) return FromCuda(e, "cudaGetDeviceCount");
  g_state.device_count = n;
  g_state.devices.clear();
  for (int i = 0; i < n; ++i) {
    cudaDeviceProp prop;
    e = cudaGetDeviceProperties(&prop, i);
    if (e != cudaSuccess) return FromCuda(e, "cudaGetDeviceProperties");
    gufo_cuda_device_info info;
    std::memset(&info, 0, sizeof info);
    info.size = sizeof info;
    info.index = i;
    CopyStr(info.name, sizeof info.name, prop.name);
    unsigned char uuid[16];
    std::memcpy(uuid, prop.uuid.bytes, 16);
    CopyStr(info.uuid, sizeof info.uuid, FormatUuid(uuid));
    char pci[32] = {0};
    e = cudaDeviceGetPCIBusId(pci, sizeof pci, i);
    if (e != cudaSuccess) return FromCuda(e, "cudaDeviceGetPCIBusId");
    PciAddress addr;
    CopyStr(info.pci_bus_id, sizeof info.pci_bus_id, ParsePciAddress(pci, &addr) ? FormatPci(addr) : Lower(pci));
    info.sm_major = prop.major;
    info.sm_minor = prop.minor;
    info.total_bytes = prop.totalGlobalMem;
    int smem = 0;
    if (cudaDeviceGetAttribute(&smem, cudaDevAttrMaxSharedMemoryPerBlockOptin, i) == cudaSuccess) info.max_dynamic_smem = static_cast<uint64_t>(smem);
    g_state.devices.push_back(info);
  }
  return GUFO_CUDA_OK;
}

// Free/total of device `index`; restores the calling thread's current device.
gufo_cuda_status MemoryOf(int index, uint64_t* free_b, uint64_t* total_b) {
  int prev = 0;
  cudaGetDevice(&prev);
  cudaError_t e = cudaSetDevice(index);
  if (e != cudaSuccess) return FromCuda(e, "cudaSetDevice");
  e = cudaFree(nullptr);  // context (and, with eager loading, every module) of THIS device is in before the free memory is read
  if (e != cudaSuccess) return FromCuda(e, "cudaFree(0)");
  size_t f = 0, t = 0;
  e = cudaMemGetInfo(&f, &t);
  cudaSetDevice(prev);
  if (e != cudaSuccess) return FromCuda(e, "cudaMemGetInfo");
  *free_b = f;
  *total_b = t;
  return GUFO_CUDA_OK;
}

template <class F>
gufo_cuda_status Guard(F&& f) {
  try {
    return f();
  } catch (const std::exception& ex) {
    return SetError(GUFO_CUDA_INTERNAL, std::string("exception in CUDA plugin: ") + ex.what());
  } catch (...) {
    return SetError(GUFO_CUDA_INTERNAL, "unknown exception in CUDA plugin");
  }
}

gufo_cuda_status Init(const gufo_cuda_host_services* host) {
  return Guard([&]() -> gufo_cuda_status {
    std::lock_guard<std::mutex> lock(g_state.mutex);
    if (g_state.initialised) return GUFO_CUDA_OK;
    if (host && host->size >= offsetof(gufo_cuda_host_services, log) + sizeof(host->log)) g_state.log = host->log;
    const auto t0 = std::chrono::steady_clock::now();
    std::string why;
    if (!DriverLibraryPresent(&why))
      return SetError(GUFO_CUDA_NO_DRIVER, "libcuda.so.1 cannot be loaded: " + why);
    // Load every kernel module with the context: the free memory read afterwards then already holds the whole fixed cost
    // of this process on the card (lazy loading would take it later, in the middle of a plan).
    setenv("CUDA_MODULE_LOADING", "EAGER", 0);
    cudaError_t e = cudaFree(nullptr);  // creates the primary context on the current device
    if (e != cudaSuccess) {
      gufo_cuda_status s = FromCuda(e, "CUDA runtime initialisation (cudaFree(0))");
      return s;
    }
    const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    gufo_cuda_status s = Enumerate();
    if (s != GUFO_CUDA_OK) return s;
    if (g_state.device_count == 0) return SetError(GUFO_CUDA_NO_DEVICE, "the CUDA driver reports no devices");
    cudaFuncAttributes attr;
    e = cudaFuncGetAttributes(&attr, PingKernel);
    if (e != cudaSuccess) return FromCuda(e, "plugin kernel image check (built for sm_120?)");
    int driver = 0, runtime = 0;
    cudaDriverGetVersion(&driver);
    cudaRuntimeGetVersion(&runtime);
    char line[256];
    std::snprintf(line, sizeof line, "CUDA init %.0f ms, %d device(s), driver %d.%d, runtime %d.%d", ms, g_state.device_count,
                  driver / 1000, driver % 1000 / 10, runtime / 1000, runtime % 1000 / 10);
    Log(GUFO_CUDA_LOG_INFO, line);
    g_state.initialised = true;
    return GUFO_CUDA_OK;
  });
}

void Shutdown() {
  try {
    std::lock_guard<std::mutex> lock(g_state.mutex);
    if (!g_state.initialised) return;
    g_state.devices.clear();
    g_state.device_count = 0;
    g_state.log = nullptr;
    g_state.initialised = false;  // the CUDA context stays; cudart tears it down at process exit
  } catch (...) {
  }
}

gufo_cuda_status DeviceCount(int32_t* out) {
  return Guard([&]() -> gufo_cuda_status {
    if (!out) return SetError(GUFO_CUDA_INVALID_ARGUMENT, "device_count: null output");
    std::lock_guard<std::mutex> lock(g_state.mutex);
    if (!g_state.initialised) return SetError(GUFO_CUDA_INTERNAL, "plugin not initialised");
    *out = g_state.device_count;
    return GUFO_CUDA_OK;
  });
}

gufo_cuda_status GetDeviceInfo(int32_t index, gufo_cuda_device_info* out) {
  return Guard([&]() -> gufo_cuda_status {
    if (!out) return SetError(GUFO_CUDA_INVALID_ARGUMENT, "get_device_info: null output");
    std::lock_guard<std::mutex> lock(g_state.mutex);
    if (!g_state.initialised) return SetError(GUFO_CUDA_INTERNAL, "plugin not initialised");
    if (index < 0 || index >= g_state.device_count)
      return SetError(GUFO_CUDA_INVALID_ARGUMENT, "device index " + std::to_string(index) + " out of range");
    gufo_cuda_device_info info = g_state.devices[static_cast<size_t>(index)];
    uint64_t f = 0, t = 0;
    gufo_cuda_status s = MemoryOf(index, &f, &t);
    if (s != GUFO_CUDA_OK) return s;
    info.free_bytes = f;
    info.total_bytes = t;
    *out = info;
    return GUFO_CUDA_OK;
  });
}

gufo_cuda_status SelectDevice(const char* spec, int32_t* out_index) {
  return Guard([&]() -> gufo_cuda_status {
    if (!spec || !*spec || !out_index) return SetError(GUFO_CUDA_INVALID_ARGUMENT, "select_device: empty spec or null output");
    std::lock_guard<std::mutex> lock(g_state.mutex);
    if (!g_state.initialised) return SetError(GUFO_CUDA_INTERNAL, "plugin not initialised");
    std::string listing;
    for (const auto& d : g_state.devices) {
      if (PciMatches(spec, d.pci_bus_id) || UuidMatches(spec, d.uuid)) {
        *out_index = d.index;
        return GUFO_CUDA_OK;
      }
      listing += std::string(listing.empty() ? "" : ", ") + d.pci_bus_id + " " + d.uuid;
    }
    return SetError(GUFO_CUDA_NO_DEVICE, std::string("no CUDA device matches '") + spec + "' (visible: " + (listing.empty() ? "none" : listing) +
                                             "); note CUDA_DEVICE_ORDER and CUDA_VISIBLE_DEVICES");
  });
}

gufo_cuda_status QueryMemory(int32_t index, uint64_t* out_free, uint64_t* out_total) {
  return Guard([&]() -> gufo_cuda_status {
    if (!out_free || !out_total) return SetError(GUFO_CUDA_INVALID_ARGUMENT, "query_memory: null output");
    std::lock_guard<std::mutex> lock(g_state.mutex);
    if (!g_state.initialised) return SetError(GUFO_CUDA_INTERNAL, "plugin not initialised");
    if (index < 0 || index >= g_state.device_count) return SetError(GUFO_CUDA_INVALID_ARGUMENT, "device index out of range");
    return MemoryOf(index, out_free, out_total);
  });
}

gufo_cuda_status CreateExpertHelperEntry(const gufo_cuda_expert_helper_config* config, gufo_cuda_expert_helper** out_helper,
                                         const gufo_cuda_expert_helper_ops** out_ops) {
  return Guard([&]() -> gufo_cuda_status {
    std::string err;
    const gufo_cuda_status s = CreateExpertHelper(config, out_helper, out_ops, &err);
    if (s != GUFO_CUDA_OK) SetError(s, err);
    return s;
  });
}

gufo_cuda_status CreateLayerStageEntry(const void* config, void** out_stage) {
  return Guard([&]() -> gufo_cuda_status {
    std::string err;
    const gufo_cuda_status s = CreateLayerStage(config, out_stage, &err);
    if (s != GUFO_CUDA_OK) SetError(s, err);
    return s;
  });
}

gufo_cuda_status PlanLayerStageEntry(const void* config, void* out_plan) {
  return Guard([&]() -> gufo_cuda_status {
    std::string err;
    const gufo_cuda_status s = PlanLayerStage(config, out_plan, &err);
    if (s != GUFO_CUDA_OK) SetError(s, err);
    return s;
  });
}

const char* GetLastError() {
  return t_error.c_str();
}

int32_t IsolationProbe() { return IsolationProbeValue(); }

const gufo_cuda_plugin_v1 kPlugin = {
    /*abi_version*/ GUFO_CUDA_PLUGIN_ABI_VERSION,
    /*size*/ sizeof(gufo_cuda_plugin_v1),
    /*init*/ &Init,
    /*shutdown*/ &Shutdown,
    /*device_count*/ &DeviceCount,
    /*get_device_info*/ &GetDeviceInfo,
    /*select_device_by_uuid_or_pci*/ &SelectDevice,
    /*query_memory*/ &QueryMemory,
    /*get_last_error*/ &GetLastError,
    /*create_expert_helper*/ &CreateExpertHelperEntry,
    /*create_layer_stage*/ &CreateLayerStageEntry,
    /*isolation_probe*/ &IsolationProbe,
    /*plan_layer_stage*/ &PlanLayerStageEntry,
    /*reserved*/ {nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr},
};

}  // namespace
}  // namespace gufo::cuda::plugin_internal

extern "C" GUFO_CUDA_PLUGIN_EXPORT const gufo_cuda_plugin_v1* gufo_cuda_plugin_entry_v1(void) {
  return &gufo::cuda::plugin_internal::kPlugin;
}
