// Phase 0b (CUDA half + driver). Built with clang -x cuda; links the AMD object and both runtimes.
#include <cuda_runtime.h>
#include <sys/mman.h>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <cstdlib>
#include <unistd.h>
extern "C" { int amd_hostfree(void*); int amd_init(int*); int amd_register(void*, size_t); int amd_unregister(void*); int amd_run(void*, void*, uint32_t, uint32_t*); int amd_sync(); void* amd_hostmalloc(size_t); }
__global__ void pong(volatile uint32_t* a, volatile uint32_t* b, uint32_t rounds) {
  for (uint32_t i = 1; i <= rounds; ++i) {
    uint32_t spins = 0;
    while (true) { uint32_t v; asm volatile("ld.acquire.sys.global.u32 %0, [%1];" : "=r"(v) : "l"(a)); if (v == i) break; if (++spins > (1u << 30)) { b[0] = 0xdead; return; } }
    uint32_t payload = a[1];
    b[1] = payload + 1u;
    asm volatile("st.release.sys.global.u32 [%0], %1;" :: "l"(b), "r"(i) : "memory");
  }
}
static double now() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
int main(int argc, char** argv) {
  bool cuda_first = argc > 1 && argv[1][0] == 'c';
  int nhip = 0;
  if (cuda_first) { if (cudaSetDevice(0) || cudaFree(0)) { puts("cuda init fail"); return 1; } }
  int r = amd_init(&nhip); printf("hip init rc=%d devices=%d (order %s)\n", r, nhip, cuda_first ? "cuda,hip" : "hip,cuda"); if (r) return 1;
  if (!cuda_first) { if (cudaSetDevice(0) || cudaFree(0)) { puts("cuda init fail"); return 1; } }
  const size_t sz = 1 << 20;
  // Case 1: plain mmap pages registered with both runtimes.
  void* m = mmap(nullptr, sz, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_ANONYMOUS, -1, 0); memset(m, 0, sz);
  int ra = amd_register(m, sz); cudaError_t rc = cudaHostRegister(m, sz, cudaHostRegisterMapped | cudaHostRegisterPortable);
  printf("case1 mmap pages: hipHostRegister rc=%d  cudaHostRegister rc=%d (%s)\n", ra, (int)rc, cudaGetErrorString(rc));
  // Case 2: hipHostMalloc memory registered with CUDA.
  void* hm = amd_hostmalloc(sz); cudaError_t rc2 = hm ? cudaHostRegister(hm, sz, cudaHostRegisterMapped | cudaHostRegisterPortable) : cudaErrorMemoryAllocation;
  printf("case2 hipHostMalloc pages: ptr=%p cudaHostRegister rc=%d (%s)\n", hm, (int)rc2, cudaGetErrorString(rc2));
  // Case 3: cudaHostAlloc memory registered with HIP.
  void* cm = nullptr; cudaHostAlloc(&cm, sz, cudaHostAllocMapped | cudaHostAllocPortable); int ra3 = cm ? amd_register(cm, sz) : -1;
  printf("case3 cudaHostAlloc pages: hipHostRegister rc=%d\n", ra3);
  if (ra || rc) { puts("G0 FAIL: dual registration of plain pages"); return 2; }
  volatile uint32_t* a = (volatile uint32_t*)m; volatile uint32_t* b = a + 1024; volatile uint32_t* bad = a + 2048;
  void *da, *db; cudaHostGetDevicePointer(&da, (void*)a, 0); cudaHostGetDevicePointer(&db, (void*)b, 0);
  const uint32_t rounds = 20000; double t0 = now();
  cudaStream_t s; cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking);
  pong<<<1, 1, 0, s>>>((volatile uint32_t*)da, (volatile uint32_t*)db, rounds);
  int e = amd_run((void*)a, (void*)b, rounds, (uint32_t*)bad); if (e) { printf("amd_run rc=%d\n", e); return 3; }
  cudaError_t ce = cudaStreamSynchronize(s); int ae = amd_sync(); double dt = now() - t0;
  printf("AMD<->CUDA ping-pong via shared pinned pages: %u round trips in %.3f s = %.2f us per round trip; cuda=%s amd=%d bad=%u\n", rounds, dt, dt / rounds * 1e6, cudaGetErrorString(ce), ae, *bad);
  bool ok = *bad == 0 && ce == cudaSuccess && ae == 0;
  puts(ok ? "G0 PASS" : "G0 FAIL");
  const char* mode = argc > 2 ? argv[2] : "n";
  if (mode[0] == 'x') { fflush(stdout); _exit(ok ? 0 : 1); }              // skip all teardown
  cudaHostUnregister(m); amd_unregister(m); munmap(m, sz);                 // cuda first, then hip
  if (hm) { cudaHostUnregister(hm); amd_hostfree(hm); }
  if (cm) { amd_unregister(cm); cudaFreeHost(cm); }
  puts("buffers released"); fflush(stdout);
  if (mode[0] == 'r') { cudaDeviceReset(); puts("cudaDeviceReset done"); fflush(stdout); }
  return 0;
}
