// Phase 0 probe: clang-CUDA on sm_120 + PCIe link measurement. Not part of the build.
#include <cuda_runtime.h>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#include <cstdint>
#include <unistd.h>
#include <cuda_fp16.h>
#define CK(x) do { cudaError_t e = (x); if (e != cudaSuccess) { printf("CUDA error %s at %d: %s\n", #x, __LINE__, cudaGetErrorString(e)); exit(1);} } while (0)
typedef float v4f __attribute__((ext_vector_type(4)));
typedef int v4i __attribute__((ext_vector_type(4)));

__global__ void k_vec(const float* a, float* out) {  // ext_vector_type + bit_cast
  v4f v = {a[threadIdx.x*4], a[threadIdx.x*4+1], a[threadIdx.x*4+2], a[threadIdx.x*4+3]};
  v4i bits = __builtin_bit_cast(v4i, v);
  bits += 1;
  v4f w = __builtin_bit_cast(v4f, bits);
  out[threadIdx.x] = w.x + w.y + w.z + w.w;
}
__global__ void k_dp4a(const int* a, const int* b, int* out) { out[threadIdx.x] = __dp4a(a[threadIdx.x], b[threadIdx.x], 0); }
// m16n8k16 f16 -> f32
__global__ void k_mma_f16(const __half* A, const __half* B, float* C) {  // A 16x16 row, B 16x8 col(k-major rows) ; layouts per PTX ISA
  int lane = threadIdx.x, g = lane >> 2, t = lane & 3;
  unsigned a[4], b[2]; float c[4] = {0, 0, 0, 0};
  auto A_at = [&](int r, int k) { return A[r * 16 + k]; };
  auto B_at = [&](int k, int n) { return B[k * 8 + n]; };
  auto pack = [](__half lo, __half hi) { unsigned short l = __half_as_ushort(lo), h = __half_as_ushort(hi); return (unsigned)l | ((unsigned)h << 16); };
  a[0] = pack(A_at(g, 2*t), A_at(g, 2*t+1));
  a[1] = pack(A_at(g+8, 2*t), A_at(g+8, 2*t+1));
  a[2] = pack(A_at(g, 2*t+8), A_at(g, 2*t+9));
  a[3] = pack(A_at(g+8, 2*t+8), A_at(g+8, 2*t+9));
  b[0] = pack(B_at(2*t, g), B_at(2*t+1, g));
  b[1] = pack(B_at(2*t+8, g), B_at(2*t+9, g));
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
               : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
  C[g * 8 + 2*t] = c[0]; C[g * 8 + 2*t+1] = c[1]; C[(g+8) * 8 + 2*t] = c[2]; C[(g+8) * 8 + 2*t+1] = c[3];
}
// m16n8k32 s8 -> s32
__global__ void k_mma_s8(const signed char* A, const signed char* B, int* C) {
  int lane = threadIdx.x, g = lane >> 2, t = lane & 3;
  unsigned a[4], b[2]; int c[4] = {0, 0, 0, 0};
  auto A_at = [&](int r, int k) { return (unsigned)(unsigned char)A[r * 32 + k]; };
  auto B_at = [&](int k, int n) { return (unsigned)(unsigned char)B[k * 8 + n]; };
  auto p4 = [](unsigned x0, unsigned x1, unsigned x2, unsigned x3) { return x0 | (x1 << 8) | (x2 << 16) | (x3 << 24); };
  a[0] = p4(A_at(g,4*t), A_at(g,4*t+1), A_at(g,4*t+2), A_at(g,4*t+3));
  a[1] = p4(A_at(g+8,4*t), A_at(g+8,4*t+1), A_at(g+8,4*t+2), A_at(g+8,4*t+3));
  a[2] = p4(A_at(g,4*t+16), A_at(g,4*t+17), A_at(g,4*t+18), A_at(g,4*t+19));
  a[3] = p4(A_at(g+8,4*t+16), A_at(g+8,4*t+17), A_at(g+8,4*t+18), A_at(g+8,4*t+19));
  b[0] = p4(B_at(4*t,g), B_at(4*t+1,g), B_at(4*t+2,g), B_at(4*t+3,g));
  b[1] = p4(B_at(4*t+16,g), B_at(4*t+17,g), B_at(4*t+18,g), B_at(4*t+19,g));
  asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
               : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
  C[g * 8 + 2*t] = c[0]; C[g * 8 + 2*t+1] = c[1]; C[(g+8) * 8 + 2*t] = c[2]; C[(g+8) * 8 + 2*t+1] = c[3];
}
// spin kernel on host-mapped flag (doorbell latency)
__global__ void k_wait(volatile unsigned* flag, unsigned want, unsigned long long* cycles) {
  unsigned long long t0 = clock64();
  while (*flag != want) {}
  *cycles = clock64() - t0;
}
__global__ void k_post(volatile unsigned* flag, unsigned v) { *flag = v; __threadfence_system(); }
static double now() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
int main() {
  double t0 = now();
  CK(cudaSetDevice(0)); CK(cudaFree(0));
  printf("context init: %.2f s\n", now() - t0);
  cudaDeviceProp p; CK(cudaGetDeviceProperties(&p, 0));
  size_t fr, tot; CK(cudaMemGetInfo(&fr, &tot));
  printf("%s sm_%d%d  smem/block %zu  optin %zu  smem/SM %zu  regs/SM %d  SMs %d  free %.0f MiB / %.0f MiB\n", p.name, p.major, p.minor,
         p.sharedMemPerBlock, p.sharedMemPerBlockOptin, p.sharedMemPerMultiprocessor, p.regsPerMultiprocessor, p.multiProcessorCount, fr/1048576.0, tot/1048576.0);
  // vec test
  float *da, *dout; CK(cudaMalloc(&da, 32*4*4)); CK(cudaMalloc(&dout, 32*4));
  std::vector<float> ha(128, 1.0f); CK(cudaMemcpy(da, ha.data(), 512, cudaMemcpyHostToDevice));
  k_vec<<<1, 32>>>(da, dout); CK(cudaGetLastError()); CK(cudaDeviceSynchronize());
  float ho[32]; CK(cudaMemcpy(ho, dout, 128, cudaMemcpyDeviceToHost));
  // 1.0f bits + 1 = 1.0000001192...; sum of 4 ~ 4.0000005
  printf("ext_vector_type/bit_cast kernel: out[0]=%.9f (expect ~4.000000477)\n", ho[0]);
  // dp4a
  int ha4[32], hb4[32]; for (int i = 0; i < 32; i++) { ha4[i] = 0x01020304 + i; hb4[i] = 0x7f01ff02; }
  int *dA, *dB, *dO; CK(cudaMalloc(&dA, 128)); CK(cudaMalloc(&dB, 128)); CK(cudaMalloc(&dO, 128));
  CK(cudaMemcpy(dA, ha4, 128, cudaMemcpyHostToDevice)); CK(cudaMemcpy(dB, hb4, 128, cudaMemcpyHostToDevice));
  k_dp4a<<<1, 32>>>(dA, dB, dO); CK(cudaDeviceSynchronize()); int hO[32]; CK(cudaMemcpy(hO, dO, 128, cudaMemcpyDeviceToHost));
  int ref0 = 0; for (int i = 0; i < 4; i++) ref0 += (int)(signed char)((ha4[0] >> (8*i)) & 0xff) * (int)(signed char)((hb4[0] >> (8*i)) & 0xff);
  printf("dp4a: %d expect %d %s\n", hO[0], ref0, hO[0] == ref0 ? "OK" : "MISMATCH");
  // mma f16
  std::vector<__half> hA(256), hB(128); std::vector<float> fA(256), fB(128);
  for (int i = 0; i < 256; i++) { fA[i] = ((i * 7) % 13 - 6) * 0.25f; hA[i] = __float2half(fA[i]); }
  for (int i = 0; i < 128; i++) { fB[i] = ((i * 5) % 11 - 5) * 0.5f; hB[i] = __float2half(fB[i]); }
  __half *dHA, *dHB; float* dC; CK(cudaMalloc(&dHA, 512)); CK(cudaMalloc(&dHB, 256)); CK(cudaMalloc(&dC, 512));
  CK(cudaMemcpy(dHA, hA.data(), 512, cudaMemcpyHostToDevice)); CK(cudaMemcpy(dHB, hB.data(), 256, cudaMemcpyHostToDevice));
  k_mma_f16<<<1, 32>>>(dHA, dHB, dC); CK(cudaGetLastError()); CK(cudaDeviceSynchronize());
  float hC[128]; CK(cudaMemcpy(hC, dC, 512, cudaMemcpyDeviceToHost));
  int bad = 0; for (int r = 0; r < 16; r++) for (int n = 0; n < 8; n++) { float s = 0; for (int k = 0; k < 16; k++) s += fA[r*16+k] * fB[k*8+n]; if (s != hC[r*8+n]) bad++; }
  printf("mma.sync m16n8k16 f16: %d mismatches of 128\n", bad);
  // mma s8
  std::vector<signed char> sA(512), sB(256); for (int i = 0; i < 512; i++) sA[i] = (signed char)((i * 37) % 255 - 127); for (int i = 0; i < 256; i++) sB[i] = (signed char)((i * 53) % 255 - 127);
  signed char *dsA, *dsB; int* dsC; CK(cudaMalloc(&dsA, 512)); CK(cudaMalloc(&dsB, 256)); CK(cudaMalloc(&dsC, 512));
  CK(cudaMemcpy(dsA, sA.data(), 512, cudaMemcpyHostToDevice)); CK(cudaMemcpy(dsB, sB.data(), 256, cudaMemcpyHostToDevice));
  k_mma_s8<<<1, 32>>>(dsA, dsB, dsC); CK(cudaGetLastError()); CK(cudaDeviceSynchronize());
  int hsC[128]; CK(cudaMemcpy(hsC, dsC, 512, cudaMemcpyDeviceToHost));
  bad = 0; for (int r = 0; r < 16; r++) for (int n = 0; n < 8; n++) { int s = 0; for (int k = 0; k < 32; k++) s += (int)sA[r*32+k] * (int)sB[k*8+n]; if (s != hsC[r*8+n]) bad++; }
  printf("mma.sync m16n8k32 s8: %d mismatches of 128\n", bad);
  // bandwidth / latency
  const size_t big = 256u << 20; void *hp, *dp; CK(cudaMallocHost(&hp, big)); CK(cudaMalloc(&dp, big)); memset(hp, 1, big);
  cudaStream_t s; CK(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking));
  for (int dir = 0; dir < 2; dir++) {
    CK(cudaMemcpyAsync(dp, hp, big, dir ? cudaMemcpyDeviceToHost : cudaMemcpyHostToDevice, s)); CK(cudaStreamSynchronize(s));
    double a = now(); for (int i = 0; i < 4; i++) CK(cudaMemcpyAsync(dp, hp, big, dir ? cudaMemcpyDeviceToHost : cudaMemcpyHostToDevice, s)); CK(cudaStreamSynchronize(s));
    printf("%s 256 MiB pinned: %.2f GB/s\n", dir ? "D2H" : "H2D", 4.0 * big / (now() - a) / 1e9);
  }
  size_t sizes[] = {4096, 32768, 262144, 1048576, 16u << 20, 128u << 20};
  for (size_t sz : sizes) for (int dir = 0; dir < 2; dir++) {
    int n = sz >= (16u<<20) ? 10 : 200;
    CK(cudaMemcpyAsync(dp, hp, sz, dir ? cudaMemcpyDeviceToHost : cudaMemcpyHostToDevice, s)); CK(cudaStreamSynchronize(s));
    double a = now(); for (int i = 0; i < n; i++) { CK(cudaMemcpyAsync(dp, hp, sz, dir ? cudaMemcpyDeviceToHost : cudaMemcpyHostToDevice, s)); CK(cudaStreamSynchronize(s)); }
    double dt = (now() - a) / n; printf("%s %8zu B sync copy: %8.1f us  (%.2f GB/s)\n", dir ? "D2H" : "H2D", sz, dt * 1e6, sz / dt / 1e9);
  }
  // doorbell: host sets flag, GPU spinning on mapped host memory sees it; and GPU sets flag, host sees it
  unsigned* flag; CK(cudaHostAlloc((void**)&flag, 4096, cudaHostAllocMapped | cudaHostAllocPortable)); unsigned* dflag; CK(cudaHostGetDevicePointer((void**)&dflag, flag, 0));
  unsigned long long* cyc; CK(cudaHostAlloc((void**)&cyc, 8, cudaHostAllocMapped)); unsigned long long* dcyc; CK(cudaHostGetDevicePointer((void**)&dcyc, cyc, 0));
  double sum = 0; int N = 200;
  for (int i = 1; i <= N; i++) {
    *flag = 0; __sync_synchronize();
    k_wait<<<1, 1, 0, s>>>(dflag, i, dcyc); CK(cudaGetLastError());
    usleep(200);
    double a = now(); *(volatile unsigned*)flag = i; CK(cudaStreamSynchronize(s)); sum += now() - a;
  }
  printf("host->GPU doorbell (set flag -> spinning kernel exits -> stream sync): %.1f us avg\n", sum / N * 1e6);
  sum = 0;
  for (int i = 1; i <= N; i++) {
    *flag = 0; __sync_synchronize();
    double a = now(); k_post<<<1, 1, 0, s>>>(dflag, i); while (*(volatile unsigned*)flag != (unsigned)i) {} sum += now() - a;
    CK(cudaStreamSynchronize(s));
  }
  printf("GPU->host flag (launch + kernel write seen by host spin): %.1f us avg\n", sum / N * 1e6);
  printf("done\n"); return 0;
}
