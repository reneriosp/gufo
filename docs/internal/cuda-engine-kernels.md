# CUDA build of the ROCm engine kernels (Track L, package G0: compile-only feasibility)

Written 2026-12-06. Labels: [measured] = produced by the build in this package, [estimate], [unverified].
No GPU was used; nothing here has been executed. "Compiles" means clang-22 `-x cuda --cuda-gpu-arch=sm_120` front end + ptxas accept it.

## 1. What exists

- `src/families/qwen/qwen4exp_engine/cuda/`
  - `engine_cuda_prelude.h`: included first by every TU. The HIP->CUDA shim (`src/runtime/cuda_compat`), `ENGINE_ENABLE_HIP`, symbol helpers (`HIP_SYMBOL`, `hipMemcpyToSymbolAsync`, `hipMemcpyFromSymbol`), AMD builtin replacements (`__builtin_amdgcn_perm/readlane/readfirstlane/mov_dpp/sudot4`, `__ballot`), `__builtin_bit_cast` routed through a helper that accepts `__half2`, and a `hipLaunchKernelGGL` that raises `MaxDynamicSharedMemorySize` when needed (section 4).
  - `engine_kernels_{core,gemm,gdn,attention,moe,draft}.cu`: each includes the matching `rocm/*.hip.cpp` (same split as the HIP build, so each TU keeps its own anonymous-namespace copy of `kernels_common.hip.hpp`).
  - `engine_kernels_ops_{qwen4,flashnext}.cu`: include `src/models/*/kernels/rocm/model_ops.hip.cpp`, which instantiates the fused HC mixer (`HcMixQ8FusedKernel`, `hc_mix_fused.hip.hpp`) at each geometry.
  - `engine_kernels_smem_probe.cu`: compile-only probe of the >48 KiB shared-memory mechanism.
  - `compat/hip/hip_bfloat16.h`, `compat/hipcub/block/block_radix_sort.hpp` (-> CUB): shims for the two non-shim headers `kernels_common.hip.hpp` includes.
- `src/families/qwen/hip_common/gufo_portable.hpp`: `GUFO_PIN*`, `GUFO_KEEP`, `GUFO_SHARED_ARRAY`, `GUFO_DYN_SMEM`. On ROCm every macro expands to the original text.
- `tests/cuda/engine_kernels/`: `build.sh` (podman as `user`, image `gufo-fork-build:rust`, container `cuda-agent-g0-build`, no GPU), `link_check.cu`, `ptxas_report.py`, `launcher_report.py`, `.gitignore` (`out/`).
  Usage: `tests/cuda/engine_kernels/build.sh [tu ...]` (`JOBS=n`, `PTXAS=0`); then `python3 ptxas_report.py > out/stats.tsv` and `python3 launcher_report.py > out/launchers.tsv`. Wall time for all TUs with ptxas: 43 s with 8 jobs [measured].

## 2. Summary numbers [measured]

| | count |
|---|---|
| `__global__` kernel templates/functions in the target sources | 98 (kernels.hip.cpp 23, kernels_gemm 10, kernels_gdn 19, kernels_attention 13, kernels_moe 29, draft_head 2, kernels_common.hip.hpp 1, hc_mix_fused.hip.hpp 1) |
| compiled for sm_120 (distinct templates, incl. NPU encoders) | 98 of 98 (+2 helper kernels: shim fill, `PrefetchRangesKernel`) |
| excluded kernels from target sources | 0 |
| kernel instantiations ptxas'd (including the 2 probe kernels) | 347 |
| host launchers in `kernels.hpp` (parsed) | 90; 88 defined by the CUDA objects, 2 are ROCm-only wave64 (`PrepareW8A8GemmWave64`, `W8A8GemmWave64`) and stubbed in `link_check.cu` |
| link of all objects + `link_check` | OK; no undefined reference except the two stubs above and `gufo::core::QuantizedRowBytes` (host, from `gufo_core`, stubbed) |
| kernels with ptxas register spills | 11 instantiations: `HcMixQ8FusedKernel<1..4, 2560, 320>` (Flash-Next, 255 regs, 364-428 B each way), `W8A8BlockedWmmaGEMMKernel<32,128,8,1,8,true,true>` (124/80 B), `IndexerDecodeFusedKernel` x6 (4/8 B, trivial) |
| instantiations with a non-zero stack frame | 76 (dynamically indexed local arrays; mostly the WMMA emulation fragments, e.g. `DenseF16GEMMKernel` 656-1232 B) |
| largest static shared memory | 49152 B (`DenseF16GEMMKernel<256,128,2,8,1,...>`): exactly the 48 KiB limit; nothing instantiated today exceeds it |

Files NOT compiled (out of this package): `rocm/w8a8_wave64.hip` (+ `src/families/qwen/kernels/prefill_quant_gemm.hip`, gfx11 wave64 WMMA, no NVIDIA equivalent), `rocm/dflash2.hip`, `rocm/expert_helper*.hip.cpp` (Track E, another agent), all other `src/families/qwen/kernels/*.hip` (27B engine, MFMA/wave64 kernels), `blaslt.cpp` (hipBLASLt).

## 3. Per source file

| File | What compiled | Guarded changes |
|---|---|---|
| `rocm/kernels_common.hip.hpp` | everything (shared helpers, `HcMixEpilogueF16Kernel`, `FusedWait/Done/Clear`, `SyncLds`, `XorLane`, `Materialize`, `RoPE` helpers) | include of `gufo_portable.hpp`; 3 `GUFO_PIN` (Materialize, RoPE scaled, sine/cosine); `SyncLds` CUDA branch (`__syncthreads`) |
| `rocm/kernels.hip.cpp` | 23 kernels: norms, HC combine/epilogue, indexer fused, RoPE/KV append, vision RoPE | 1 `GUFO_PIN4` |
| `rocm/kernels_gemm.hip.cpp` | 10 templates, 95 instantiations: `DenseF16GEMMKernel` (19), `RoutedF16GEMMKernel`/`RoutedDownF16Kernel`/`RoutedPairF16Kernel` (13), `W8A8BlockedWmmaGEMMKernel` (5) + tail, `SmallGemmKernel`, HC-down | 11 `GUFO_PIN`; `SwapHalves` -> `__shfl_xor_sync(...,16)`; `GUFO_SHARED_ARRAY` for `s_lds`; `W8A8Gemm` wave64 branch excluded (`#if !defined(GUFO_CUDA)`). gfx12-native fragment code (`#if defined(__GFX12__)`) is not defined on CUDA: the generic gfx11-style path is taken as intended |
| `rocm/kernels_gdn.hip.cpp` | 19 templates, 52 instantiations: GDN decode fused, prefill, epilogue, conv | `GdnXorAddDpp` -> `__shfl_xor_sync`; `GdnLastUpdate` asm -> `__fmaf_rn(state, decay, __fmul_rn(__fmul_rn(error,key),beta))` (same op order as the v_mul/v_mul/v_fma sequence); `lds_barrier` -> `__syncthreads`; 2 `GUFO_PIN` |
| `rocm/kernels_attention.hip.cpp` | 13 templates, 26 instantiations: decode attention, select (top-k/score/mark), `WmmaCausalAttentionKernel` | 3 `GUFO_PIN` (one on a `v8f`, element-wise); `__ballot`, `mov_dpp`, `perm` handled in the prelude (no source change) |
| `rocm/kernels_moe.hip.cpp` | 29 templates, 57 instantiations: router (top-k, fused), MTP candidate sort (CUB), NPU encoders, SSM conv | none (hipcub and symbol helpers come from shims) |
| `rocm/draft_head.hip.cpp` | 2 kernels (compiles unchanged) | none |
| `qwen4exp_kernels/hc_mix_fused.hip.hpp` (via `ops_*` TUs) | `HcMixQ8FusedKernel<1..8>` at both geometries (16 instantiations) | include; 2 `GUFO_PIN`, 1 `GUFO_KEEP` |
| `qwen4exp_kernels/{hc_mix,qwen4exp_ops,qwen4exp_default_ops}` | headers only | none |
| `hip_common/rope.hpp`, `qwen4exp_model/rope_scaling.hpp` | `__device__` helpers gated by `__HIPCC__` | `#if defined(__HIPCC__) \|\| defined(GUFO_CUDA)` (2 lines) |

Change classes and counts in existing files (8 files, 53 insertions / 25 deletions [measured by `git diff --stat`]): register pins 22 sites (mechanical macro, preprocesses to the identical ROCm text); `#if defined(GUFO_CUDA)` branches 5 (SwapHalves, GdnXorAddDpp, GdnLastUpdate, SyncLds, lds_barrier); `#if !defined(GUFO_CUDA)` 1 (wave64); gate widening 2; shared-array macro 1; include 2.

### Pitfall checklist (task items 1-9)

1. **Static smem > 48 KiB**: see section 4. No instantiated kernel exceeds 48 KiB (DenseF16 256x128 BK2 is exactly 48 KiB: `2*(256+128)*4*16 B`); the plan's "49-66 KB" does not occur for the shapes the launchers instantiate. [measured via ptxas]
2. **Independent thread scheduling**: all warp primitives are the `_sync` forms with full mask (shim macros). A heuristic scan (`out/warp_audit.txt`: shuffle/ballot/WaveSum/`QuantizeQ8_1Lane` calls nested under conditions that mention lane/thread/row/wave) found 8 sites; all conditions are warp-uniform (wave index, or `row`/`live` that is constant per 32-lane group, as the source comments state). [unverified beyond this heuristic: a full audit of every call path was not done; a violation hangs or returns garbage on CUDA but works on AMD.]
3. **AMD inline asm**: 22 register-pin sites -> `GUFO_PIN` (`"+f"` float, `"+r"` 32-bit int, per element for vectors); `SyncLds`/`lds_barrier` asm -> `__syncthreads`; `GdnLastUpdate` -> explicit `_rn` intrinsics; `SwapHalves` `"=v"` undefined-old trick -> shuffle. Remaining `asm volatile("" ::: "memory")` compile as-is (compiler barrier, valid in CUDA). Note: PTX has no instruction for an empty asm, so the pin only constrains LLVM; contraction is prevented by `-ffp-contract=off` (PTX `mul.rn`/`add.rn` are never fused by ptxas). Dependence on ptxas not reassociating is [unverified]; compare outputs on the GPU.
4. **Types**: `_Float16` + `__vector_size__` vectors, `__half2`, `hip_bfloat16` all compile. `__builtin_bit_cast` to/from `__half2` is rejected by clang (non-trivially copyable) -> prelude macro routes it through a memcpy fallback.
5. **`__launch_bounds__`**: 16 uses, one with two arguments (`WmmaCausalAttentionKernel`, `(256, 2)`): on CUDA minBlocksPerSM = 2, which is what the ROCm value expresses; ptxas gives 128 regs, 38 KB smem, no spill (2 blocks = 76 KB of the SM's 100 KB). Other launch bounds are `(256)`/`(kThreads)`.
6. **`__builtin_amdgcn_*` leftovers** (all handled): `update_dpp`/`permlanex16` (inside `__gfx1151__` guards -> generic `__shfl_xor`), `mov_dpp` 0xB1 -> `__shfl_xor_sync(...,1)`, `perm` -> `__byte_perm` (selector bytes 0-7 only), `readlane`/`readfirstlane` -> `__shfl_sync`, `sudot4` (signed x signed) -> `__dp4a`, `s_barrier`/`wave_barrier`/`sched_barrier`/`s_sleep`/`fence` (shim), `wmma_*_gfx12` (inside `__GFX12__`, not compiled). `__builtin_nontemporal_store` compiles on NVPTX [unverified what it lowers to].
7. **Spin-wait/atomics**: `FusedWait/Done` (indexer fused, GDN decode fused, router fused, HC mixer): scoped atomics map via the shim; `s_sleep(1)` -> `__nanosleep(32)`; agent fence -> `__threadfence()`. The protocol text is unchanged. **Risk**: these kernels rely on "a block that holds an item is running"; on NVIDIA block dispatch order is usually ascending but not guaranteed. [unverified, phase 3 must test with grids larger than co-resident capacity.]
8. **WMMA**: all through `hip_wmma.hpp`'s CUDA backend (emulation on `mma.sync`). Kernels using it: `DenseF16GEMMKernel`, `RoutedF16GEMMKernel`, `RoutedDownF16Kernel`, `RoutedPairF16Kernel`, `SmallGemmKernel`, `W8A8BlockedWmmaGEMMKernel` (+ tail/HC-down variants), `WmmaCausalAttentionKernel`. List for "native rewrite later" in section 6.
9. **Excluded**: rocWMMA, hipBLASLt (`blaslt.cpp`: the dense-F16 path of the executor may call it), MFMA, wave64 (`w8a8_wave64.hip`); none appear in the target kernel sources apart from the wave64 W8A8 branch (removed under `GUFO_CUDA`).

## 4. Shared-memory mechanism (one for all kernels)

`gufo_portable.hpp`:

- Kernel side: `GUFO_SHARED_ARRAY(T, name, N)`. ROCm: the original `__shared__ __attribute__((aligned(16))) T name[N]` (textually identical). CUDA: a static array when `sizeof(T)*N <= 48 KiB`, otherwise `name` is a `T (&)[N]` view of the dynamic shared memory (`extern __shared__`); `sizeof(name)` stays the full array, so existing `static_assert(... <= sizeof(s_lds))` still work. If the launch passed too little dynamic memory the kernel executes `__trap()` (read from `%dynamic_smem_size`) instead of corrupting memory.
- Launch side: pass `GUFO_DYN_SMEM(bytes)` as the shmem argument (0 on ROCm; `bytes` on CUDA only when above 48 KiB). The CUDA `hipLaunchKernelGGL` in the prelude calls `cudaFuncSetAttribute(kernel, MaxDynamicSharedMemorySize, bytes)` first when `shmem > 48 KiB` (once per thread/kernel/size, legal during graph capture). It accepts a function, an instantiation or a runtime function pointer.
- Applied to `DenseF16GEMMKernel::s_lds` (the kernel at the limit); no launch site needed a change because today's instantiations fit statically. Any new instantiation above 48 KiB (up to 99 KiB on sm_120) needs only `GUFO_DYN_SMEM(sizeof(T)*N)` at its launch. `engine_kernels_smem_probe.cu` instantiates 80 KiB (dynamic) and 40 KiB (static) kernels: compiles, ptxas reports 40960 B static for the small one and the big one uses 0 static [measured]; the 80 KiB launch itself has not been run [unverified].
- Other kernels use fixed-size `__shared__` arrays (73 declarations); all total <= 38 KiB except the Dense GEMM, so they are untouched. To convert one: replace the declaration with `GUFO_SHARED_ARRAY` (one array per kernel only: all `GUFO_SHARED_ARRAY` views of one kernel alias the same dynamic base, so split a kernel's big array into one view, as `s_lds` already does).

## 5. ptxas statistics (hot kernels) [measured, `-O3 -ffp-contract=off`, sm_120]

Aggregate over instantiations of each template (`out/stats.tsv` has every instantiation). Regs = per thread; spill = bytes (stores + loads); smem = static.

| TU | kernel | inst | max regs | max spill B | max stack B | max static smem B |
|---|---|---|---|---|---|---|
| gemm | W8A8BlockedWmmaGEMMKernel | 5 | 255 | 204 | 80 | 46080 |
| ops_flashnext | HcMixQ8FusedKernel (1..8 tokens, 2560x320) | 8 | 255 | 856 | 432 | 7112 |
| ops_qwen4 | HcMixQ8FusedKernel (1..8 tokens, 2048x256) | 8 | 227 | 0 | 0 | 6536 |
| attention | SelectScoreKernel | 1 | 168 | 0 | 0 | 0 |
| gdn | GdnDecodeFusedKernel | 25 | 142 | 0 | 0 | 0 |
| attention | WmmaCausalAttentionKernel | 4 | 128 | 0 | 0 | 38192 |
| gdn | GdnKernel | 2 | 128 | 0 | 0 | 0 |
| gemm | RoutedDownF16Kernel | 3 | 128 | 0 | 0 | 17408 |
| gemm | RoutedF16GEMMKernel | 8 | 128 | 0 | 48 | 15488 |
| gemm | RoutedPairF16Kernel | 2 | 128 | 0 | 0 | 16896 |
| gemm | DenseF16GEMMKernel | 19 | 126 | 0 | 0 | 49152 |
| attention | AttentionKernel | 2 | 121 | 0 | 0 | 21920 |
| core | HcCombineMoeF16Kernel | 10 | 107 | 0 | 0 | 128 |
| core | HcCombineVec4Kernel | 7 | 94 | 0 | 32 | 20608 |
| core | RmsNormCachedKernel | 2 | 93 | 0 | 0 | 128 |
| gdn | GdnPrefillKernel | 4 | 80 | 0 | 0 | 22688 |
| moe | RouterTopKKernel | 2 | 72 | 0 | 0 | 4480 |
| moe | RouterFusedKernel | 24 | 64 | 0 | 0 | 4480 |
| moe | NpuEncodeActivationsKernel | 2 | 61 | 0 | 0 | 25600 |
| core | IndexerDecodeFusedKernel | 48 | 52 | 12 | 40 | 1152 |

Reading: `HcMixQ8FusedKernel` at 255 regs x 256 threads is one block per SM and spills on the Flash-Next geometry; `W8A8BlockedWmmaGEMMKernel<32,128,...>` spills. `DenseF16GEMMKernel` has a stack frame (emulated fragments indexed dynamically) although registers are 126.

## 6. Launchers (kernels.hpp)

All 88 non-wave64 host launchers declared in `rocm/kernels.hpp` are defined by the CUDA objects (`out/launchers.tsv`; the check is name-based on `llvm-nm` output, so overloads are not distinguished). Not available: `PrepareW8A8GemmWave64`, `W8A8GemmWave64` (ROCm only; `W8A8Gemm` no longer selects it on CUDA). Launchers whose implementation calls a runtime facility still absent on CUDA: none found at link level, but note `NpuInvalidClear/Read` use a `__device__` global through `cudaMemcpy*Symbol` (compiled, semantically only meaningful with the NPU, i.e. never). Executor-level paths that bypass these launchers (hipBLASLt for dense F16 projections, `hipMemCreate` virtual memory, graph capture, the paged state pool) are Track L's host work, not part of this package.

## 7. What must be rewritten natively for speed (priority order) [estimate]

1. **WMMA kernels on `mma.sync`/`ldmatrix` natively** (currently the gfx11-semantics emulation; dynamic indexing already produces stack frames of 0.6-1.2 KB): `DenseF16GEMMKernel` (prefill projections), `RoutedF16GEMMKernel`/`RoutedDownF16Kernel`/`RoutedPairF16Kernel` (MoE prefill), `W8A8BlockedWmmaGEMMKernel` (int8, `m16n8k32`; also spills), `WmmaCausalAttentionKernel`. Re-derive LDS swizzles (E-K4) and re-tile for 99 KiB smem.
2. **Decode-path MoE and projection kernels from the quantized tier** (already in `qwen4exp_mmq/cuda`; this package's `RouterFused`/`RouterTopK` are launch-bound small kernels; fuse or graph them).
3. **`HcMixQ8FusedKernel`**: 255 regs + spills at Flash-Next, spin-wait co-residency assumption; rework the cooperative protocol (cooperative launch or split into 2-3 kernels) and tune tokens/geometry for 65536 regs/SM.
4. **GDN decode/prefill** (`GdnDecodeFusedKernel` 25 variants, 142 regs, spin-wait `FusedWait`): `__shfl_xor_sync` replaces DPP so reductions are slower than on RDNA; re-profile; GDN state in 2 MiB/layer is bandwidth-bound anyway.
5. **Attention** (`AttentionKernel`, `SelectScore/Mark`, `IndexerDecodeFused`): `__ballot`-based top-k selection and the 4096-entry candidate list were sized for wave32 and 64 KiB LDS; check bank conflicts and occupancy.
6. `sincosf`/`__expf`/`rsqrtf` accuracy differs from AMD's (bitwise results will differ in the last ulps, E-K7): decide per kernel whether the golden comparison is bitwise or tolerance-based.
7. NPU encoder kernels (`NpuEncode*`, `g_npu_invalid`) compile but are meaningless on CUDA; drop them from the plugin TU when the plugin is assembled (guard or exclude `moe` sections).

## 8. Open risks

- Co-residency/ordering assumptions in the 4 spin-wait kernels (section 3, item 7); needs a stress test with grids larger than the GPU.
- `GUFO_PIN` correctness depends on ptxas not reordering across fused expressions; only a GPU A/B against ROCm tells.
- Full-mask shuffles on partially active warps: heuristic audit only.
- Numerics: `-ffp-contract=off` is required (set in `build.sh`); `__expf`/division/`sincosf` differences vs AMD.
- Register pressure: 255-reg kernels with spills (HC mixer, W8A8) will under-perform the AMD versions until rewritten.
- `kernels.hpp` is included by the CUDA TUs, which pulls the model headers (`weights.hpp`, `config.hpp`, `ngram.hpp`); the eventual plugin must provide those include paths.

## 9. ROCm build proof [measured 2026-12-06]

`build/rocm-g0` (command from the task: gfx1151;gfx1201, qwen38_flash_next;qwen4_35b_a3b;qwen, NPU on), `ninja -j8 gufo`: 337/337 steps, EXIT=0, `build/rocm-g0/gufo` linked. The edits to existing files are `GUFO_PIN*`/`GUFO_KEEP`/`GUFO_SHARED_ARRAY` macros (ROCm expansion = the original statement), `#if defined(GUFO_CUDA)` / `#if !defined(GUFO_CUDA)` blocks, two `|| defined(GUFO_CUDA)` gate widenings, and two `#include`s. No object-code comparison against the pre-change build was made [unverified; the macros are textually identical after preprocessing].
