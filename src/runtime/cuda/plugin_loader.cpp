#include "src/runtime/cuda/plugin_loader.hpp"

#include <dlfcn.h>
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

#include <cerrno>
#include <climits>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>

namespace gufo::cuda {
namespace {

void DefaultLog(int level, const char* message) {
  static const char* const kNames[] = {"error", "warn", "info", "debug"};
  const char* name = level >= 0 && level <= 3 ? kNames[level] : "log";
  std::fprintf(stderr, "[cuda-plugin] %s: %s\n", name, message ? message : "");
}

void Fail(std::string* error, std::string message) {
  if (error) *error = std::move(message);
}

const char* StatusName(gufo_cuda_status s) {
  switch (s) {
    case GUFO_CUDA_OK: return "ok";
    case GUFO_CUDA_NO_DRIVER: return "no_driver";
    case GUFO_CUDA_DRIVER_MISMATCH: return "driver_mismatch";
    case GUFO_CUDA_NO_DEVICE: return "no_device";
    case GUFO_CUDA_OUT_OF_MEMORY: return "out_of_memory";
    case GUFO_CUDA_DEVICE_LOST: return "device_lost";
    case GUFO_CUDA_UNSUPPORTED_SHAPE: return "unsupported_shape";
    case GUFO_CUDA_TIMEOUT: return "timeout";
    case GUFO_CUDA_INVALID_ARGUMENT: return "invalid_argument";
    case GUFO_CUDA_INTERNAL: return "internal";
  }
  return "unknown";
}

std::mutex g_mutex;
LoadedPlugin g_plugin;

}  // namespace

std::string DefaultPluginPath() {
  char buf[PATH_MAX];
  const ssize_t n = ::readlink("/proc/self/exe", buf, sizeof buf - 1);
  if (n <= 0) return {};
  std::string exe(buf, static_cast<size_t>(n));
  const size_t slash = exe.rfind('/');
  if (slash == std::string::npos) return {};
  return exe.substr(0, slash + 1) + GUFO_CUDA_PLUGIN_FILE_NAME;
}

namespace {
bool CheckStat(const struct stat& st, const std::string& path, std::string* error) {
  if (!S_ISREG(st.st_mode)) {
    Fail(error, "CUDA plugin override " + path + " is not a regular file");
    return false;
  }
  if (st.st_uid != ::geteuid() && st.st_uid != 0) {
    Fail(error, "CUDA plugin override " + path + " is owned by uid " + std::to_string(st.st_uid) +
                    ", not by the current user or root; refusing to load it (a plugin is arbitrary code)");
    return false;
  }
  if (st.st_mode & (S_IWGRP | S_IWOTH)) {
    Fail(error, "CUDA plugin override " + path + " is writable by group or others; refusing to load it "
                "(chmod go-w, a plugin is arbitrary code)");
    return false;
  }
  return true;
}
}  // namespace

bool CheckPluginFileTrusted(const std::string& path, std::string* error) {
  struct stat st {};
  if (::stat(path.c_str(), &st) != 0) {
    Fail(error, "CUDA plugin " + path + " cannot be read: " + std::strerror(errno));
    return false;
  }
  return CheckStat(st, path, error);
}

bool LoadPluginFromPath(const std::string& path, const gufo_cuda_host_services* services, bool enforce_trust,
                        LoadedPlugin* out, std::string* error) {
  if (!out) {
    Fail(error, "LoadPluginFromPath: null output");
    return false;
  }
  *out = LoadedPlugin{};
  if (path.empty()) {
    Fail(error, std::string("cannot locate the CUDA plugin: /proc/self/exe is unreadable; set ") + kPluginPathEnv);
    return false;
  }
  // Open once, check the open file, and load that same file through /proc/self/fd so the checked file is the loaded
  // one (no swap between check and dlopen).
  int fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
  if (fd < 0) {
    const int e = errno;
    if (e == ENOENT || e == ENOTDIR)
      Fail(error, "CUDA plugin not found: " + path + " (build with -DGUFO_ENABLE_CUDA=ON and install " +
                      GUFO_CUDA_PLUGIN_FILE_NAME + " next to the gufo executable, or set " + kPluginPathEnv + ")");
    else
      Fail(error, "CUDA plugin " + path + " cannot be opened: " + std::strerror(e));
    return false;
  }
  struct stat st {};
  if (::fstat(fd, &st) != 0 || !S_ISREG(st.st_mode)) {
    ::close(fd);
    Fail(error, "CUDA plugin " + path + " is not a regular file");
    return false;
  }
  if (enforce_trust && !CheckStat(st, path, error)) {
    ::close(fd);
    return false;
  }
  const std::string fd_path = "/proc/self/fd/" + std::to_string(fd);
  ::dlerror();
  void* handle = ::dlopen(fd_path.c_str(), RTLD_NOW | RTLD_LOCAL);
  if (!handle) {
    const char* de = ::dlerror();
    std::string msg = de ? de : "unknown error";
    for (size_t p; (p = msg.find(fd_path)) != std::string::npos;) msg.replace(p, fd_path.size(), path);
    Fail(error, "dlopen of CUDA plugin " + path + " failed: " + msg +
                    " (a missing libcuda.so.1 means the NVIDIA driver library is not visible, for example not bind-mounted "
                    "into the container; an undefined symbol or version error means a driver or toolkit mismatch)");
    ::close(fd);
    return false;
  }
  ::close(fd);  // the mapping stays valid

  auto unload = [&] { ::dlclose(handle); };
  ::dlerror();
  void* sym = ::dlsym(handle, GUFO_CUDA_PLUGIN_ENTRY_SYMBOL);
  if (!sym) {
    Fail(error, "CUDA plugin " + path + " does not export " GUFO_CUDA_PLUGIN_ENTRY_SYMBOL
                    " (ABI mismatch: not a Gufo CUDA plugin, or built for a different ABI version)");
    unload();
    return false;
  }
  const gufo_cuda_plugin_v1* api = nullptr;
  // dlsym returns void*; converting through memcpy keeps this well-defined.
  gufo_cuda_plugin_entry_v1_fn entry = nullptr;
  std::memcpy(&entry, &sym, sizeof entry);
  api = entry();
  if (!api) {
    Fail(error, "CUDA plugin " + path + " returned no vtable (ABI mismatch)");
    unload();
    return false;
  }
  if (api->abi_version != GUFO_CUDA_PLUGIN_ABI_VERSION) {
    Fail(error, "CUDA plugin ABI mismatch: " + path + " has ABI version " + std::to_string(api->abi_version) +
                    ", the server expects " + std::to_string(GUFO_CUDA_PLUGIN_ABI_VERSION) +
                    "; rebuild the plugin and the server from the same source");
    unload();
    return false;
  }
  // Required prefix: everything up to and including get_last_error. A larger table (newer plugin) is fine.
  const size_t required = offsetof(gufo_cuda_plugin_v1, get_last_error) + sizeof(api->get_last_error);
  if (api->size < required) {
    Fail(error, "CUDA plugin ABI mismatch: " + path + " reports a vtable of " + std::to_string(api->size) +
                    " bytes, at least " + std::to_string(required) + " are needed; rebuild the plugin");
    unload();
    return false;
  }
  if (!api->init || !api->shutdown || !api->device_count || !api->get_device_info ||
      !api->select_device_by_uuid_or_pci || !api->get_last_error) {
    Fail(error, "CUDA plugin ABI mismatch: " + path + " has null required entries");
    unload();
    return false;
  }

  gufo_cuda_host_services defaults{};
  if (!services) {
    defaults.size = sizeof defaults;
    defaults.abi_version = GUFO_CUDA_PLUGIN_ABI_VERSION;
    defaults.log = &DefaultLog;
    services = &defaults;
  }
  const gufo_cuda_status st_init = api->init(services);
  if (st_init != GUFO_CUDA_OK) {
    const char* detail = api->get_last_error();
    std::string hint;
    if (st_init == GUFO_CUDA_NO_DRIVER)
      hint = " (libcuda.so.1 was not found: install the NVIDIA driver, or in a container bind-mount the host's libcuda "
             "and pass the /dev/nvidia* devices)";
    else if (st_init == GUFO_CUDA_DRIVER_MISMATCH)
      hint = " (the driver is older than the CUDA runtime in the plugin, or the kernel module and user library differ)";
    else if (st_init == GUFO_CUDA_NO_DEVICE)
      hint = " (no CUDA device is visible to this process)";
    Fail(error, std::string("CUDA plugin init failed: ") + StatusName(st_init) + ": " + (detail ? detail : "") + hint);
    api->shutdown();
    unload();
    return false;
  }
  out->handle = handle;
  out->api = api;
  out->path = path;
  return true;
}

void UnloadPlugin(LoadedPlugin* plugin) {
  if (!plugin || !plugin->handle) return;
  if (plugin->api && plugin->api->shutdown) plugin->api->shutdown();
  ::dlclose(plugin->handle);
  *plugin = LoadedPlugin{};
}

const gufo_cuda_plugin_v1* LoadPlugin(std::string* error) {
  std::lock_guard<std::mutex> lock(g_mutex);
  if (g_plugin.api) return g_plugin.api;
  const char* override_path = std::getenv(kPluginPathEnv);
  const bool overridden = override_path && *override_path;
  const std::string path = overridden ? std::string(override_path) : DefaultPluginPath();
  LoadedPlugin loaded;
  if (!LoadPluginFromPath(path, nullptr, /*enforce_trust=*/overridden, &loaded, error)) return nullptr;
  g_plugin = loaded;
  return g_plugin.api;
}

void ResetLoadedPluginForTesting() {
  std::lock_guard<std::mutex> lock(g_mutex);
  UnloadPlugin(&g_plugin);
}

}  // namespace gufo::cuda
