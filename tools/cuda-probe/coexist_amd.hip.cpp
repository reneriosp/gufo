// Phase 0b (AMD half): HIP device 0 (R9700). Built with clang -x hip --offload-arch=gfx1201.
#include <hip/hip_runtime.h>
#include <cstdio>
#include <cstdint>
extern "C" {
int amd_init(int* n) { hipError_t e = hipGetDeviceCount(n); if (e != hipSuccess) return -1; e = hipSetDevice(0); if (e != hipSuccess) return -2; e = hipFree(0); return e == hipSuccess ? 0 : -3; }
int amd_register(void* p, size_t n) { return hipHostRegister(p, n, hipHostRegisterMapped | hipHostRegisterPortable); }
int amd_hostfree(void* p) { return hipHostFree(p); }
int amd_unregister(void* p) { return hipHostUnregister(p); }
int amd_devptr(void** d, void* p) { return hipHostGetDevicePointer(d, p, 0); }
void* amd_hostmalloc(size_t n) { void* p = nullptr; if (hipHostMalloc(&p, n, hipHostMallocMapped | hipHostMallocPortable | hipHostMallocCoherent) != hipSuccess) return nullptr; return p; }
}
// Ping: write seq to a, wait for the CUDA side to echo it in b; `rounds` times.
__global__ void ping(volatile uint32_t* a, volatile uint32_t* b, uint32_t rounds, uint32_t* bad) {
  for (uint32_t i = 1; i <= rounds; ++i) {
    a[1] = i * 3u;  // payload
    __atomic_thread_fence(__ATOMIC_RELEASE);
    __hip_atomic_store((uint32_t*)&a[0], i, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
    uint64_t spins = 0;
    while (__hip_atomic_load((uint32_t*)&b[0], __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM) != i) { if (++spins > (1ull << 31)) { *bad = 0xdead; return; } }
    if (b[1] != i * 3u + 1u) (*bad)++;
  }
}
extern "C" int amd_run(void* a, void* b, uint32_t rounds, uint32_t* bad_host_dev) {
  void *da, *db; if (hipHostGetDevicePointer(&da, a, 0) || hipHostGetDevicePointer(&db, b, 0)) return -1;
  void* dbad; if (hipHostGetDevicePointer(&dbad, bad_host_dev, 0)) return -2;
  hipLaunchKernelGGL(ping, dim3(1), dim3(1), 0, 0, (volatile uint32_t*)da, (volatile uint32_t*)db, rounds, (uint32_t*)dbad);
  return hipGetLastError();
}
extern "C" int amd_sync() { return hipDeviceSynchronize(); }
