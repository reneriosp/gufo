// Symbol isolation: the host defines a function with the same mangled name as one inside the plugin, returning a
// different value. The executable exports its symbols (-rdynamic), the plugin is loaded RTLD_LOCAL; each side must call
// its own. Needs no GPU: the plugin is only dlopen'ed and its vtable read (init is never called).
#include <dlfcn.h>

#include <cstdint>
#include <cstdio>
#include <string>

#include "check.hpp"
#include "gufo/cuda_plugin_abi.h"

namespace gufo::cuda::plugin_internal {
// Same namespace, name and signature as in plugin.cu; different value. Default visibility, exported by the executable.
__attribute__((noinline, visibility("default"))) int32_t IsolationProbeValue() { return 2222; }
}  // namespace gufo::cuda::plugin_internal

int main() {
  const char* kMangled = "_ZN4gufo4cuda15plugin_internal19IsolationProbeValueEv";
  void* h = dlopen(PLUGIN_PATH, RTLD_NOW | RTLD_LOCAL);
  if (!h) {
    std::fprintf(stderr, "dlopen failed: %s\n", dlerror());
    return 1;
  }
  auto entry = reinterpret_cast<gufo_cuda_plugin_entry_v1_fn>(dlsym(h, GUFO_CUDA_PLUGIN_ENTRY_SYMBOL));
  CHECK(entry != nullptr);
  const gufo_cuda_plugin_v1* api = entry ? entry() : nullptr;
  CHECK(api && api->isolation_probe);
  CHECK(gufo::cuda::plugin_internal::IsolationProbeValue() == 2222);       // host calls its own
  if (api && api->isolation_probe) CHECK(api->isolation_probe() == 1111);  // plugin calls its own
  // the host's global lookup finds the host's function, the plugin's handle exports nothing under that name
  void* host_sym = dlsym(RTLD_DEFAULT, kMangled);
  CHECK(host_sym != nullptr);
  if (host_sym) CHECK(reinterpret_cast<int32_t (*)()>(host_sym)() == 2222);
  CHECK(dlsym(h, kMangled) == nullptr);
  CHECK(dlsym(h, "gufo_cuda_plugin_entry_v1") != nullptr);
  dlclose(h);
  return Finish("isolation_test");
}
