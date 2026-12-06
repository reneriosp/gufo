// Server-side loader of the CUDA plugin (libgufo_cuda.so). See include/gufo/cuda_plugin_abi.h for the C ABI.
//
// The plugin is arbitrary native code, so it is loaded only on request (a CUDA mode) and only from a trusted place:
// next to the running executable, or from GUFO_CUDA_PLUGIN when that file is owned by the current user or root and is
// writable by nobody else. libcuda is never linked here: the plugin loads it itself through cudart, so a host
// without an NVIDIA driver runs every non-CUDA mode unchanged and gets a clear error from the CUDA modes.
#pragma once

#include <string>

#include "gufo/cuda_plugin_abi.h"

namespace gufo::cuda {

// Name of the environment variable that overrides the plugin path.
inline constexpr const char* kPluginPathEnv = "GUFO_CUDA_PLUGIN";

// Path of the default plugin: <directory of the executable>/libgufo_cuda.so. Empty if /proc/self/exe cannot be read.
std::string DefaultPluginPath();

// Checks that `path` may be loaded as an override: a regular file, owned by the effective user or root, not writable
// by group or others. Returns false and fills `error` otherwise.
bool CheckPluginFileTrusted(const std::string& path, std::string* error);

// A loaded and initialised plugin. Plain data; the library stays mapped until UnloadPlugin().
struct LoadedPlugin {
  void* handle = nullptr;
  const gufo_cuda_plugin_v1* api = nullptr;
  std::string path;
};

// Loads `path` (RTLD_LOCAL | RTLD_NOW), checks the entry symbol, ABI version and struct size, and calls init() with
// `services` (a default host services table that logs to stderr when null). `enforce_trust` applies
// CheckPluginFileTrusted. Returns true on success; on failure `error` has an actionable message and nothing stays loaded.
bool LoadPluginFromPath(const std::string& path, const gufo_cuda_host_services* services, bool enforce_trust,
                        LoadedPlugin* out, std::string* error);

// shutdown() and dlclose(). Safe on an empty LoadedPlugin. (CUDA runtimes do not like being unloaded: the server
// normally never calls this; tests do.)
void UnloadPlugin(LoadedPlugin* plugin);

// Process-wide plugin: resolves the path (GUFO_CUDA_PLUGIN, else next to the executable), loads it once and returns
// the vtable; later calls return the same pointer. Returns nullptr and fills `error` on failure (and retries next time).
const gufo_cuda_plugin_v1* LoadPlugin(std::string* error);

// Test hook: forget the process-wide plugin (calls UnloadPlugin).
void ResetLoadedPluginForTesting();

}  // namespace gufo::cuda
