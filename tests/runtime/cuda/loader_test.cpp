#include <sys/stat.h>
#include <unistd.h>

#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <string>

#include "check.hpp"
#include "src/runtime/cuda/plugin_loader.hpp"

using namespace gufo::cuda;
namespace fs = std::filesystem;

static bool Contains(const std::string& s, const char* part) { return s.find(part) != std::string::npos; }

static void Quiet(int, const char*) {}

static bool Load(const std::string& path, std::string* err, bool trust = false, LoadedPlugin* out = nullptr) {
  gufo_cuda_host_services svc{};
  svc.size = sizeof svc; svc.abi_version = GUFO_CUDA_PLUGIN_ABI_VERSION; svc.log = &Quiet;
  LoadedPlugin p;
  const bool ok = LoadPluginFromPath(path, &svc, trust, out ? out : &p, err);
  if (!out && ok) UnloadPlugin(&p);
  return ok;
}

int main() {
  const std::string fake = FAKE_PLUGIN_PATH, noentry = FAKE_NOENTRY_PATH;
  std::string err;
  ::unsetenv("FAKE_PLUGIN_MODE");

  // good plugin
  {
    LoadedPlugin p;
    CHECK_MSG(Load(fake, &err, false, &p), err);
    CHECK(p.api && p.handle);
    int32_t n = 0, idx = -1;
    gufo_cuda_device_info info{};
    CHECK(p.api->device_count(&n) == GUFO_CUDA_OK && n == 1);
    CHECK(p.api->get_device_info(0, &info) == GUFO_CUDA_OK && std::string(info.name) == "fake");
    CHECK(p.api->select_device_by_uuid_or_pci("03:00.0", &idx) == GUFO_CUDA_OK && idx == 0);
    CHECK(p.api->select_device_by_uuid_or_pci("04:00.0", &idx) == GUFO_CUDA_NO_DEVICE);
    CHECK(p.api->create_expert_helper == nullptr && p.api->create_layer_stage == nullptr);
    UnloadPlugin(&p);
    CHECK(p.handle == nullptr);
  }
  // file missing
  CHECK(!Load("/nonexistent/libgufo_cuda.so", &err));
  CHECK_MSG(Contains(err, "not found") && Contains(err, "GUFO_ENABLE_CUDA"), err);
  // dlopen failure (not an ELF object)
  {
    const fs::path bad = fs::temp_directory_path() / "gufo_cuda_loader_test_notelf.so";
    std::ofstream(bad) << "this is not a shared library\n";
    CHECK(!Load(bad.string(), &err));
    CHECK_MSG(Contains(err, "dlopen") && Contains(err, "libcuda.so.1") && Contains(err, bad.string().c_str()), err);
    CHECK_MSG(!Contains(err, "/proc/self/fd"), err);
    fs::remove(bad);
  }
  // no entry symbol
  CHECK(!Load(noentry, &err));
  CHECK_MSG(Contains(err, "does not export"), err);
  // ABI version mismatch, vtable too small, init failure
  ::setenv("FAKE_PLUGIN_MODE", "badabi", 1);
  CHECK(!Load(fake, &err));
  CHECK_MSG(Contains(err, "ABI mismatch") && Contains(err, "99"), err);
  ::setenv("FAKE_PLUGIN_MODE", "small", 1);
  CHECK(!Load(fake, &err));
  CHECK_MSG(Contains(err, "ABI mismatch") && Contains(err, "16 bytes"), err);
  ::setenv("FAKE_PLUGIN_MODE", "initfail", 1);
  CHECK(!Load(fake, &err));
  CHECK_MSG(Contains(err, "init failed") && Contains(err, "no_driver") && Contains(err, "libcuda"), err);
  ::unsetenv("FAKE_PLUGIN_MODE");

  // trust rules for the override
  {
    const fs::path dir = fs::temp_directory_path() / ("gufo_cuda_loader_test_" + std::to_string(::getpid()));
    fs::create_directories(dir);
    const fs::path copy = dir / "libgufo_cuda.so";
    fs::copy_file(fake, copy);
    ::chmod(copy.c_str(), 0666);
    CHECK(!Load(copy.string(), &err, /*trust=*/true));
    CHECK_MSG(Contains(err, "writable by group or others"), err);
    ::chmod(copy.c_str(), 0775);
    CHECK(!Load(copy.string(), &err, true));
    CHECK_MSG(Contains(err, "writable by group or others"), err);
    ::chmod(copy.c_str(), 0755);
    CHECK_MSG(Load(copy.string(), &err, true), err);
    CHECK_MSG(Load(copy.string(), &err, false), err);
    if (::geteuid() == 0) {
      CHECK(::chown(copy.c_str(), 65534, 65534) == 0);
      CHECK(!Load(copy.string(), &err, true));
      CHECK_MSG(Contains(err, "owned by uid 65534"), err);
      if (::chown(copy.c_str(), 0, 0) != 0) {}
    }
    // through the environment override and the process-wide entry point
    ::setenv(kPluginPathEnv, copy.c_str(), 1);
    const gufo_cuda_plugin_v1* api = LoadPlugin(&err);
    CHECK_MSG(api != nullptr, err);
    CHECK(LoadPlugin(&err) == api);  // cached
    ResetLoadedPluginForTesting();
    ::chmod(copy.c_str(), 0666);
    CHECK(LoadPlugin(&err) == nullptr);
    CHECK_MSG(Contains(err, "writable by group or others"), err);
    ::unsetenv(kPluginPathEnv);
    fs::remove_all(dir);
  }
  // default location: next to the executable
  {
    const std::string def = DefaultPluginPath();
    CHECK_MSG(def.size() > 16 && def.substr(def.size() - 16) == "/libgufo_cuda.so", def);
    CHECK(def.rfind(fs::read_symlink("/proc/self/exe").parent_path().string(), 0) == 0);
    if (!fs::exists(def)) {
      CHECK(LoadPlugin(&err) == nullptr);
      CHECK_MSG(Contains(err, "not found") && Contains(err, def.c_str()), err);
    }
  }
  return Finish("loader_test");
}
