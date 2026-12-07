# Plan v2: use the RTX 5070 Ti (CUDA) next to the R9700 / iGPU (ROCm) in one Gufo server

Written 2026-12-06, rewritten after reading the code and measuring the machine. Status marks: [ ] open, [x] done, [measured] / [unverified] as in CLAUDE.md.
Nothing is built yet. The user's request: "split one model across AMD and NVIDIA".

## 0. Summary of decisions (and what changed from v1)
1. **In-process plugin, not a worker process.** The CUDA backend is a shared library (`libgufo_cuda.so`) that the server `dlopen`s (RTLD_LOCAL) when a CUDA mode is
   requested. Same address space as the ROCm side: pinned host buffers are shared by pointer, sessions/scheduler/launcher are shared. v1's separate-process idea stays
   as the *fallback* if phase 0 finds the two runtimes cannot coexist (section 3, D1).
2. **The CUDA side is not a second copy of `Executor`.** The ROCm `Executor` (12.8k lines host code) is welded to hipMemCreate/Map virtual memory, the paged state pool,
   hipBLASLt, mem pools, graph capture and the NPU. The CUDA backend gets its own small host classes and reuses the *device* kernels through a compatibility layer.
3. **Two tracks, smallest first.**
   - **Track E: CUDA expert helper** (hot routed experts of Flash-Next in the 5070 Ti's 16 GiB; the model that actually needs more memory; ~2k lines host+device; no sessions, no
     rollback, no PLE, no head). Same shape as the existing `--gpu expert` (R9700 as helper).
   - **Track L: CUDA layer stage** (a contiguous layer range as a *middle* stage between two ROCm executors; the R9700 keeps embedding, PLE, head, MTP, sampling). Works for Qwen4 too.
4. **Expected benefit is unproven; phase 1 measures it before the big port.** See section 7.

## 1. Facts [measured 2026-12-06]
Hardware
- RTX 5070 Ti (GB203, sm_120, compute 12.0), 16303 MiB, 0 MiB used, no processes, **display disabled**, persistence mode off, power limit 300 W, max SM clock 3105 MHz.
- **PCIe link: Gen4 x4 (downgraded from Gen5 x16 capability)** -> ~7 GB/s at best, same class as the R9700's OCuLink link (R9700 host copies measured 7.2 GB/s, ~21 us per small copy).
  The slot/riser is the limit; check `lspci -vv` after any reseat. Both cards plus NVMe share the CPU's lanes/chipset: concurrent transfers may contend [unverified].
- Driver: NVIDIA open kernel module 615.71.09, `/dev/nvidia0`, `nvidiactl`, `nvidia-uvm`, `nvidia-uvm-tools` are world rw. No `nvidia-ctk`, no CDI specs.
Toolchain
- Host CUDA toolkits: 12.4 (default `nvcc` on PATH, **does not know sm_120**) and **13.3** (`/usr/local/cuda-13.3`, lists compute_120/121). Always pass the 13.3 path.
- **nvcc 13.3 rejects gcc > 15** (`host_config.h`: "gcc versions later than 15 are not supported"). Host has gcc 13/15; the build image `gufo-fork-build:rust` uses gcc-16.
- No HIP-on-NVIDIA headers (`/usr/include/hip/nvidia_detail` missing).
Code
- Engine kernels: ~15k lines (`qwen4exp_engine/rocm/*.hip.cpp` 12.4k incl. gemm 3.1k, moe 1.6k, gdn 1.8k, attention, `qwen4exp_kernels/hc_mix_fused.hip.hpp` 0.8k) + `qwen4exp_mmq`
  (vendored ggml mmq/mmvq, CUDA in origin, has `vendors/hip.h` only).
- AMD-only builtins in them: WMMA f16/bf16/iu8 (gfx11 and gfx12 forms), `update_dpp`, `permlanex16`, `sudot4`, `perm`, `readlane`, `sched_barrier`, `wave_barrier`, `s_sleep`, `fence`, MFMA (wave64 only),
  36 inline-asm blocks (register pinning `asm volatile("" : "+v")` and a few real AMD sequences such as `GdnLastUpdate`), `__attribute__((ext_vector_type))` and `__builtin_bit_cast` (clang-only).
- Runtime calls used by the engine/runtime: 69+ distinct `hip*` names including virtual memory (`hipMemCreate/Map/SetAccess/ExportToShareableHandle`), mem pools, `hipMallocAsync`,
  `hipMemPrefetchAsync/Advise`, `hipLaunchHostFunc`, graph capture/instantiate/launch, hipBLASLt, `hipHostMalloc{Mapped,Coherent,Portable}`.
- Layer split today: `Executor::SetBack` (executor.cpp:1444) hands residual rows (`max_batch x hc_dim` floats = 32 KiB per row for Qwen4: 4 streams x 2048 x 4 B) through pinned host memory once per pass;
  ~135 `back_` call sites (executor 72, passes 40, batch 17, layers 6). The front owns the embedding **and PLE/n-gram injection** (`ple_layer`, n-gram table read from disk per token).
  The back owns head, MTP draft block, sampling support (`Rollback`, `ReadVerificationRows`, `GreedyMtpPredictions`, `SampledMtpCandidates`, `MtpForward`).
- Expert helper: `expert_helper.{cpp,hip.cpp,hpp}` + `expert_helper_kernels.hpp` = ~1.9k lines; hip API surface ~20 names (Malloc/Memcpy/HostMalloc/HostGetDevicePointer/streams/graph destroy);
  rows and routing are posted through pinned memory and the main device spins on the result (4 s timeout, then the pass fails, fail-fast).
- Qwen4 config numbers needed for budgets (layers 40, hidden 2048, 256 experts / 8 used, attention every 4th layer): read the rest from the GGUF/config in phase 0, do not assume.

## 2. Value check: what could the 5070 Ti buy? [estimates, unverified]
- **Flash-Next (104 GiB, iGPU)**: expert helper. The R9700 helper holds ~197 hot experts/layer (27.6 GiB) for +19-30% decode. A 5070 Ti can hold ~12-13 GiB (about half) -> expect a
  smaller share of picks served; it is *additional* to the R9700 only if the design allows two helpers (not today; one helper per executor). Decision needed (open question Q2).
- **Qwen4 (33.75 GiB)**: layer stage. The R9700 alone holds 32 GiB so it spills ~2 GiB to host today. Moving ~12-15 layers (~10-12 GiB) to the 5070 Ti removes the spill and frees
  VRAM for context (400k tokens) and for more concurrent sessions. Decode latency per pass is serial (R9700 stage + 5070 stage + 2 handovers), so single-session speed improves only if
  the 5070 Ti runs its layers faster than the R9700 does. The engine is dispatch/latency-bound on AMD (~670 graph nodes/token, ~13 us each); CUDA graph nodes are typically cheaper, so a
  gain is plausible but must be measured (phase 1 gate). With >= 2 concurrent sessions the stages overlap (pipeline), which is the surer gain.
- Handover cost: decode 1-8 rows = 32-256 KiB per hop -> ~5-40 us transfer + doorbell/latency ~20-50 us, x2 hops for a middle stage. Prefill 4096 rows = 128 MiB per hop ~ 18-20 ms vs a
  ~475 ms pass at 8.6k tok/s (4-8% if not pipelined, ~0 if pipelined). Residuals stay F32 (exactness with the existing split); F16 residuals would halve bytes but change numerics.

## 3. Architecture decisions
### D1 In-process plugin (fallback: process)
- `libgufo_cuda.so`, built with the CUDA toolchain, statically linked cudart, `dlopen("libcuda.so.1")` at runtime (no link-time dependence on the driver). Exports one `extern "C"` entry
  `gufo_cuda_plugin_v1()` returning a table of function pointers (version, create stage, destroy, query devices, ...). The server loads it only for CUDA modes. Missing library, missing driver,
  wrong ABI version => the CUDA modes report "unavailable" and everything else works exactly as before.
- Symbol isolation: ROCm and CUDA code share class/namespace names (same sources compiled twice). The plugin is built with `-fvisibility=hidden` and loaded `RTLD_LOCAL|RTLD_NOW`;
  only the entry symbol is exported, so duplicate mangled names never meet in one link. The plugin must not call into the server's singletons (logger, flags, GGUF reader) by symbol: it gets a
  **host services table** (log callback, error callback, tensor-read callback, config) from the server. Rule: no `gufo::` global state is duplicated across the boundary.
- The plugin and server must agree on a stable C ABI (plain structs, no `std::` across the boundary, no exceptions crossing it: catch at the entry points and return error codes).
- Phase 0 proves (a) libamdhip64 and libcudart initialise in one process in either order, (b) `hipHostRegister` and `cudaHostRegister` can both pin the *same* pages (see E-R4), (c) `dlopen`
  RTLD_LOCAL isolation works with the real build flags, (d) signals/threads: neither runtime installs a handler that breaks the other (server uses SIGTERM/SIGINT handlers).
  If any fails: fallback = same plugin code run in a child process (`gufo-cuda-worker`) over a `memfd` shared mapping + unix socket; the plugin interface is already narrow enough for that.
### D2 What runs where
- **Track E** (first): CUDA `ExpertHelper` analogue: owns hot experts' Q4_K/Q5_K gate+up and Q5_1/Q8_0 down weights, runs the helper kernels, communicates with the main executor exactly like
  `ExpertHelper::Post/Wait` (pinned host rows, routing ids, result sums, spin flag). The main (ROCm) executor does not know which vendor the helper is: a small interface `IExpertHelper`
  (Create, Serves, Post, Wait/accumulate, Abandon) extracted from `ExpertHelper`.
- **Track L** (second): `ILayerStage` = "run layers [a,b) on these residual rows". The ROCm front (embedding, PLE, layers [0,a)) hands rows to the CUDA stage, which hands rows to the ROCm back (layers [b,L),
  head, MTP) as that back's `res_in_host_` input; the back's contract is unchanged. Front->mid->back chain generalises `SetBack` (it currently requires `back->layer_begin()==layer_end()` and exactly one back).
  Why a *middle* stage: the CUDA side never needs embedding/PLE/n-gram table, head, MTP, sampling, speculative rollback of the draft block, or logits. It needs only per-layer state for its range
  (GDN conv/recurrent state, KV of its attention layers) and `Rollback`/trim of that state.
  Both ends then live on the R9700 (two HIP executors, same device, different slices), which also removes the spill.
- Rejected: CUDA as back (needs head+MTP+sampling+rollback ported, 5 more interfaces), CUDA as front (needs PLE/n-gram host gather and embedding), whole-engine CUDA port (the full `Executor`).
### D3 Compilation strategy (decision gate in phase 0)
- Device code is shared with the ROCm build. A shim include dir (`src/runtime/cuda_compat/`) provides `hip/hip_runtime.h`, `hip/hip_fp16.h`, `hip/hip_bf16.h` replacements for the CUDA TUs
  (maps `hip*` runtime names to `cuda*` for the ~20 (Track E) / ~45 (Track L) names actually used, `hipLaunchKernelGGL`, `__half`, bf16, `dim3`). Real AMD headers are never included in CUDA TUs.
- Compiler: **prefer clang (CUDA mode, `--cuda-gpu-arch=sm_120 --cuda-path=/usr/local/cuda-13.3`)** because the kernels use `ext_vector_type`, `__builtin_bit_cast` and `_Float16` (clang-only or
  nvcc-unfriendly); build image already has clang-22. Risk: clang 22 may not know CUDA 13.3 (`-Wno-unknown-cuda-version` normally suffices). If clang fails: nvcc 13.3 with host gcc-15 and
  a rewrite of the vector types to a small `gufo::vec` header.
- Arch: `sm_120` SASS (plus PTX for forward compat is unnecessary). `sm_120a` only if an arch-specific instruction is needed.
- Flags: `-ffp-contract=off` / `--fmad=false`, no fast-math (the engine writes its FMA structure with explicit `__fmaf_rn/__fmul_rn/__fadd_rn`; contraction would silently change rounding).
- WMMA: `include/gufo/ext/hip_wmma.hpp` gains a CUDA backend: `mma.sync.aligned.m16n8k16` (f16/bf16, f32 acc) and `m16n8k32` s8 -> s32; a 16x16x16 tile = two n8 halves. Fragment layout is
  native to NVIDIA from the start (like the gfx12 native fragments we just did).
### D4 Handover and memory model
- Buffers: allocated by the server with plain `mmap(MAP_SHARED|MAP_ANONYMOUS)` or `memfd` (not `hipHostMalloc`), then registered with **both** runtimes (`hipHostRegister(..., Mapped)` and
  `cudaHostRegister(..., cudaHostRegisterMapped|Portable)`). Reason: `hipHostMalloc` memory is KFD-pinned and `cudaHostRegister` on it may fail (E-R4); both runtimes pin the same pages via get_user_pages.
- Doorbell: a 64-bit sequence number per hop in the same mapping. GPU side spins with `ld.acquire.sys` / `st.release.sys` (CUDA: `cuda::atomic_ref<..., thread_scope_system>`); ROCm side
  uses the existing agent/system-scope pattern plus `hipHostMallocCoherent`-equivalent semantics. Timeout 4 s then abandon (fail-fast, like the expert helper), never spin forever.
- Prefer **host-driven** handover for decode (CPU waits on an event, then posts/launches) before building the in-graph spin handover; the in-graph spin is an optimisation after correctness (phase 5).
- Everything crossing the boundary is explicit: pass id, row count, position/slot ids, `abandon` flag, layer range, and a version stamp to catch stale rows after an abort.

## 4. Edge-case catalogue (each item has a phase where it is handled or verified)
### E-H Hardware / system
- E-H1 PCIe x4 Gen4 is the real link; measure H2D/D2H bandwidth and latency per transfer size (4 KiB..128 MiB), uni- and bi-directional, with the R9700 transferring at the same time. Phase 0.
- E-H2 No peer-to-peer between AMD and NVIDIA: every hop is device -> host RAM -> device. Do not attempt P2P; do not rely on IOMMU/ACS settings. (The existing note: AMD peer copies page-fault; same rule.)
- E-H3 Persistence mode off: first CUDA context creation takes seconds and the driver tears the state down when the last client exits. Launcher must tolerate a 3-10 s init; consider `nvidia-persistenced`
  (root system change: **ask first**, document undo).
- E-H4 Power/thermals: two 300 W class cards + iGPU on one PSU; sustained 5070 Ti load while the R9700 runs. Monitor `nvidia-smi` power/clock, and the R9700's measured throttling when both run [unverified]. Note the earlier
  finding that forcing the R9700 to `high` DPM was *slower* (power limited); do not touch NVIDIA clocks/limits without measurement.
- E-H5 Display: none on the 5070 Ti now (good: no watchdog kills long kernels). If a monitor is ever attached to it, the 4 s spin handover and long prefill kernels can trip the display watchdog: document and detect (`display_active`).
- E-H6 Other users of the 5070 Ti VRAM (a desktop session, another container): read `cudaMemGetInfo` at start and budget from *free*, not total; handle a mid-run OOM.
- E-H7 NUMA / pinned memory limits: `ulimit -l` (memlock) must cover both pinned regions; the launcher already sets `--ulimit memlock=-1`; check the NVIDIA pin does not exceed `RLIMIT_MEMLOCK` and `vm.max_map_count`.
- E-H8 Slot: the card trains at x4 on a x16-capable slot (riser/adapter?). If the user reseats it to x16 the numbers change; make the cost model read the measured link, not a constant.
### E-T Toolchain / build / container
- E-T1 CUDA 13.3 vs default 12.4: the build must use 13.3 explicitly; CMake `CUDAToolkit_ROOT=/usr/local/cuda-13.3`; fail with a clear message if sm_120 is not in `nvcc --list-gpu-arch`.
- E-T2 gcc 16 unsupported by nvcc 13.3: use clang for CUDA, or build the plugin outside the gcc-16 image. Never use `-allow-unsupported-compiler` (silent miscompiles are exactly the failure we cannot detect).
- E-T3 **Build image**: needs CUDA headers/cudart (static) available in the container: mount `/usr/local/cuda-13.3` read-only into the build container (no package install) or extend the image with a new tag
  (**ask before installing; never overwrite `gufo-fork-build`**).
- E-T4 **Runtime container**: the server runs in podman. Add `/dev/nvidia0 /dev/nvidiactl /dev/nvidia-uvm /dev/nvidia-uvm-tools` and a read-only bind of the host `libcuda.so.1`
  (`/usr/lib/x86_64-linux-gnu/libcuda.so.615.71.09` + soname) via `PODMAN_ARGS`; the driver userspace must match the kernel module exactly (615.71.09): bind from the host, never bake into the image.
  No CDI/`nvidia-ctk` available; do not install it without asking. `CUDA_VISIBLE_DEVICES` and `HIP_VISIBLE_DEVICES` are independent: pin each.
- E-T5 CMake: a `GUFO_ENABLE_CUDA` option, default OFF; ROCm-only builds (CI, other machines, the Windows fork) must be bit-for-bit unaffected; no CUDA header may leak into non-CUDA TUs; the plugin is a separate target.
- E-T6 License/vendoring: ggml-cuda sources are MIT; keep `VENDOR.md` updated with the CUDA vendor shim and any pulled files.
- E-T7 Plugin load policy: load only from a fixed path next to the executable (or an explicit config path the user set), never from an unvalidated env path (arbitrary code execution on a server that serves a network). Services stay on 127.0.0.1.
- E-T8 ABI drift: plugin carries `GUFO_CUDA_ABI_VERSION`; the server refuses mismatches; build both from the same commit; CI check.
### E-K Kernel porting (compile and behave on sm_120)
- E-K1 **Static shared memory > 48 KB is a compile error on CUDA.** The dense GEMM `s_lds` is ~49-66 KB, W8A8 and routed kernels use large LDS. Convert to dynamic shared memory + `cudaFuncSetAttribute(MaxDynamicSharedMemorySize)`
  (sm_120: up to 99 KB per block, 128 KB per SM; occupancy differs from RDNA4's 64 KB/CU, retune tile sizes per kernel, record in the test).
- E-K2 **Independent thread scheduling**: AMD wave32 lockstep assumptions (warp-synchronous reductions, DPP, "all lanes active" comments in `XorLane`, `SwapHalves`, `FusedScatterSum`) become `__shfl_*_sync(0xffffffff, ...)`
  plus `__syncwarp()` where lanes diverge. Audit every `__shfl`, `__ballot`, `__any`, `wave_barrier` site; a missed one gives rare wrong results, not crashes.
- E-K3 Shuffle semantics: DPP row_xmask for offsets <16 and permlanex16 for 16 -> `__shfl_xor_sync` (same result for all lanes active); `readlane` -> `__shfl_sync` with a constant lane.
- E-K4 Shared-memory banking differs (32 banks x 4 B both, but the AMD swizzle functions assume 64 B stride groups): re-derive the swizzles for conflict-free ldmatrix-style access; correctness is unaffected, speed is.
- E-K5 Cooperative/persistent patterns: `HcMixQ8FusedKernel`, `RouterFusedKernel` use global counters with spin waits ("only a running block ever holds an item, so no co-residency needed"). That design is
  portable but needs acquire/release device-scope atomics (`cuda::atomic_ref`, `thread_scope_device`), `__nanosleep` in spins, and verification that the last-block-clears-counters protocol survives graph replay and concurrent kernels on other streams.
- E-K6 Memory model: AMD `__threadfence()`/agent fences -> CUDA `__threadfence()` (device) and `__threadfence_system()` for host-visible flags; `volatile` loads are not enough on host-mapped memory without the system-scope fence.
- E-K7 Floating point: no contraction (E-T flags), explicit `__fmaf_rn` chains kept; `__expf`, `rsqrtf`, `roundf`, `__frcp_rn`, division and `sqrt` differ in the last ulps from AMD's; `asm volatile("" : "+v")` register pins -> `"+f"`/`"+r"`.
  Accept non-identical results across vendors, but each vendor must be deterministic against itself (run-to-run bitwise) -- test this, atomics-based reductions break it.
- E-K8 Types: `_Float16`, `__half`, `hip_bfloat16`, `v16h/v8h/v8f` (clang ext_vector or `__vector_size__`) -> CUDA: `__half`, `__nv_bfloat16`; conversions (`__float2half_rn`) must round identically (RN) to AMD's used `__float2half`.
- E-K9 Integer dot: `sudot4` / `ggml_hip_dp4a` -> `__dp4a` (signed x signed) and `__dp4a` unsigned variants; check the sign-flip tricks (`^ 0x80808080`) still produce the same ints.
- E-K10 WMMA fragment layout (E-K1..): `mma.sync` layouts for m16n8k16 differ from both gfx11 and gfx12; the engine's k-order inside a product must match between A and B only; reductions across K blocks keep their order (exactness policy).
  Int8 `mma` accumulates exactly; f16 -> f32 accumulation order inside one instruction is hardware-defined: expect last-bit differences vs AMD.
- E-K11 Launch bounds / registers: `__launch_bounds__(256, 1)` heavy kernels (HcMix, Gdn) may spill on NVIDIA's 255-register cap (AMD allows 256 VGPR/wave32 but 1.5 waves/SIMD patterns); inspect `-Xptxas -v` for spills in every ported kernel, fail the build on spill > threshold for the hot ones.
- E-K12 Grid limits: grid.y/z <= 65535 (AMD allows larger in practice used here?): check grids like `dim3(rows/32, tokens/128)`; `gridDim.x` up to 2^31-1 fine.
- E-K13 `printf`/`assert` in device code, `__builtin_trap`: unify behind a macro; `hipGetLastError` semantics (sticky errors on CUDA after an illegal address): after any error the context is poisoned -> treat as device lost (E-R6).
- E-K14 Graph capture: CUDA graph capture forbids sync calls, `cudaMalloc` in some modes, and pending event waits across capture; phase 3-4 run **without graphs**; graphs are a measured optimisation (phase 5) with the same node-count logic as the ROCm decode graphs.
- E-K15 Dispatch of template-instantiated kernels: the ROCm code selects among ~hundreds of instantiations by shape; the CUDA stage supports only the shapes Qwen4/Flash-Next use, and returns "unsupported shape" (not a wrong result) otherwise.
### E-R Runtime / lifecycle
- E-R1 Device selection: a CUDA thread must `cudaSetDevice` (ScopedDevice analogue) whenever it touches the card; ROCm's `hipSetDevice` is independent. Both calls per thread; the thread pool in the server runs passes on worker threads (prefill worker thread + decode through a layer hook): each needs its CUDA current device; never rely on the main thread's.
- E-R2 One CUDA primary context per process; do not create extra contexts; do not use the driver API `cuCtx*` stack mixed with the runtime API.
- E-R3 Streams: dedicated `cudaStreamNonBlocking` streams per stage and per hop; no legacy default stream (implicit sync with everything).
- E-R4 **Dual-registration of the same pages**: `hipHostRegister` and `cudaHostRegister` on the same range -- must be tested (phase 0): if either refuses, fall back to two pinned buffers + a CPU `memcpy` between them (adds ~10 us for 32 KiB, ~20 ms for 128 MiB) or to separate-process shm.
  Unregister order on shutdown; `munmap` only after both unregister; pinned size limits.
- E-R5 Allocation: `cudaMalloc` only (no VMM `cuMem*`, no managed memory, no mem pools) in the first versions: state/scratch sizes are fixed at session create time, bounded by the budget in E-M. No paged-KV, no idle spill, no preemption for CUDA-resident state: the split modes refuse these features explicitly (same policy as `--gpu split`).
- E-R6 **Device lost / Xid / illegal address / OOM mid-pass**: classify errors; on a fatal CUDA error mark the stage dead, abort the in-flight pass with a clear request error (HTTP 500 with reason), never hang the ROCm side in a spin (timeouts E-D4), keep the server alive for non-CUDA requests or exit cleanly with a log line `event=cuda_device_lost`. Existing `gufo_device_lost_total` metric must count it.
- E-R7 Shutdown order: stop passes, post `abandon`, join threads, destroy streams/events, free CUDA allocations, unregister pinned memory, `dlclose` last (or never; RTLD_NODELETE) to avoid unloading while driver threads still reference plugin code. `cudaDeviceReset` only at process exit if at all.
- E-R8 Fork/exec: the server must not fork after CUDA init (CUDA is not fork-safe); the launcher runs the server once per container, but any helper subprocess (tokenizer tools etc.) must be spawned before CUDA init or via posix_spawn.
- E-R9 Signals: CUDA runtime threads and the server's signal handlers must not conflict (phase 0 check); SIGTERM path must still shut down cleanly with a CUDA pass in flight.
- E-R10 Library init failure modes: no driver loaded, driver/CUDA version mismatch (userspace vs module), `libcuda.so.1` missing in the container, device busy/exclusive mode: each maps to a distinct, actionable error message.
### E-M Memory budget (16 GiB)
- E-M1 Budget = free VRAM at start - CUDA context (~0.3-0.6 GiB measured in phase 0) - scratch (activations for `max_batch` rows incl. MoE F16 rows `rows x used x hidden x 2 B`, GDN scratch, attention partials) - per-session state x sessions - safety margin (default 1 GiB, `GUFO_CUDA_MARGIN_MIB`).
- E-M2 Per-layer weights ~0.8 GiB for Qwen4 (33.75 GiB / 40, head/embedding excluded) [estimate]: ~12-15 layers fit; compute from real tensor sizes at load, do not hard-code.
- E-M3 **KV grows with context**: bytes/token/attention layer = 2 (K,V) x kv_heads x head_dim x 2 B (F16); read kv_heads/head_dim from the config. Attention layers are every 4th layer, so a stage with `m` attention layers needs `m x tokens x that` at the longest context
  (400k tokens makes this multi-GiB). The layer count `N` therefore depends on max context and sessions: the launcher computes it (and refuses if impossible) from `--context` and `--sessions`; `GUFO_CUDA_LAYERS=a:b` overrides.
- E-M4 GDN state: `v_heads x 128 x 128 x 4 B` (2 MiB for 32 heads) + conv state per linear layer per session, plus rollback rows for speculative verification (`k` rows). Size from config; included in the per-session budget.
- E-M5 Weights upload: the ROCm path re-encodes IQ4_NL/Q6_K to Q8_0 at upload time and has per-type handling (`device_model.cpp`, `weight_upload.cpp`): the CUDA upload must apply the *same* host-side transforms so both vendors consume identical bytes; verify with a checksum per tensor.
- E-M6 Never copy the model off the Windows drive: weights are read through the same mmap/read path as today (mount rules in CLAUDE.md); the plugin gets tensor bytes through the host services table, it opens no files itself.
- E-M7 Pinned host RAM: residual buffers `max_batch x hc_dim x 4 B` (Qwen4: 128 MiB at 4096 rows) x 3 (existing `split_res_` scheme) x 2 hops; plus the expert helper's rows. Count against `PAGED_HOST_MARGIN_MIB` style guards.
### E-S Sessions, speculation, scheduler (Track L)
- E-S1 State ownership: each stage owns the state of its layers; `Rollback(keep)` after a partially accepted MTP draft must roll back GDN recurrent state (snapshot rows) and truncate KV on **every** stage identically; test with forced rejections.
- E-S2 Speculative decoding: MTP drafts run on the back (R9700); verification passes carry 2-8 rows through all stages; the mid stage must handle `rows <= 8` decode and arbitrary prefill chunks with the same position/slot arguments.
- E-S3 Cancellation/abort mid-pass: if a client disconnects or the pass times out, the stage must discard its partial output and its in-flight state changes (or roll back) so the next pass sees consistent state; a version stamp on each hop prevents applying a stale result to a new pass.
- E-S4 Concurrency: v1 = 1 session (like `--gpu split`); batched decode, wide verification, prefill/decode interleave (the layer hook used by NPU/prefill workers), checkpoints/snapshots, prefix-cache capture/restore, idle spill, preemption, vision prompts, NPU: **refuse with a clear message** until each is designed. Prefix cache (RAM) requires snapshotting CUDA-side state: out of v1.
- E-S5 Pipeline overlap (phase 5): while the stage runs pass k for session A, the R9700 can run pass k' for session B; requires per-session streams and the scheduler to allow it; deadlock review of the hook (decode inside prefill layer hook uses a separate residual buffer `[2]`).
- E-S6 The router runs on the R9700 for experts of its own layers; the CUDA stage runs its own routers (deterministic given identical logits; tie-breaking in top-k must be deterministic: lowest index wins, same as AMD kernel). Different last-bit logits may flip ties across vendors: acceptable, but the golden test must tolerate it (E-V).
- E-S7 Expert helper specifics (Track E): hot-set files are per model; the helper must handle `Serves(layer, rows)` false (cold experts handled by the main device), `kAbandoned` flag, and the main executor continuing if the helper times out (existing 4 s fail-fast).
### E-N Numerics / validation
- E-V1 Reference hierarchy: CPU reference (existing CPU tests) -> R9700 -> CUDA. Per-kernel op tests compare CUDA to the CPU reference (int8 paths bit-exact, F16/BF16 paths within a documented tolerance), never CUDA to AMD bit-exactly.
- E-V2 Whole-model checks: greedy text on the 6 golden prompts + 9.8k-token long prompt (`gufo-merge-040/golden.py`, `longgold.py`): require identical first N tokens and report divergence point and logit KL against the R9700-only run (Qwen4 tests use KL vs llama.cpp 0.02 as scale); smoke 7/7 with CUDA stage active.
- E-V3 Layer-by-layer checksum comparison (existing `gufo-layer-debug.patch` hooks) to localise the first diverging layer when a kernel is wrong.
- E-V4 Determinism: run-to-run bitwise identical on the CUDA stage (same prompt twice, greedy). Atomics in reductions must be avoided or ordered.
- E-V5 Soak: 1 h of mixed requests with random aborts and one injected CUDA fault (kill via `cudaDeviceReset` in a test hook) -> server stays responsive; memory (host and device) does not leak (compare `nvidia-smi`/`mem_info` before/after).
- E-V6 Negative tests: no GPU, wrong driver, full VRAM (another process holds 15 GiB), host memory pressure, plugin missing, ABI mismatch; every mode that does not use CUDA must be unaffected (run the existing smoke on ROCm-only builds with `GUFO_ENABLE_CUDA=OFF` in CI).
### E-L Launcher (`run-gufo.sh`)
- E-L1 Launcher: `--gpu r9700,cuda --split layers` (Track L: R9700 front/back + CUDA mid; model Qwen4) and `--gpu expert --helper-gpu r9700|cuda|r9700,cuda` (Track E: Flash-Next on the iGPU, CUDA and/or R9700 expert helpers); existing modes and defaults unchanged; `--gpu both` still means one server per card for the two AMD cards.
- E-L2 Device lookup by PCI id/UUID (like the KFD target lookup): CUDA index of the 5070 Ti may change when cards are added; use `nvidia-smi -L` UUID or `CUDA_DEVICE_ORDER=PCI_BUS_ID` + PCI address `03:00.0`, not an ordinal.
- E-L3 Container flags (E-T4) added only for CUDA modes; the container must never see a GPU it was not asked to use; rootless podman device permissions (nodes are 0666, OK).
- E-L4 Memory sanity before start: `podman ps`, `nvidia-smi` free memory, `mem_info_gtt_used`, as CLAUDE.md requires for GPU runs; refuse if another server holds the 5070 Ti.
- E-L5 Ports/names: container `gufo-qwen4-r9700-cuda`, port 8083 (same as the R9700 server: they cannot run together because they share the R9700) -- keep services on 127.0.0.1.
- E-L6 After any run both AMD cards must read `auto` in `power_dpm_force_performance_level` (CLAUDE.md rule); NVIDIA: no persistent setting is changed by the launcher.
### E-D Performance / robustness at the boundary
- E-D1 Latency budget per decode pass (R9700-only AR is ~8.5 ms): handover must stay < ~5% (~0.4 ms for two hops). Measure doorbell round-trip host<->each GPU separately (phase 0): if > 100 us per hop the middle-stage design is not worth it for single-session decode.
- E-D2 Bandwidth contention with the R9700's OCuLink and NVMe reads (weights streaming, engram n-gram table read per token) on the same CPU complex; measure under load.
- E-D3 CPU-side spin vs sleep: a waiting host thread must not burn a core at 100% for ms-long prefills (use event/futex wait with a brief spin); decode hops use short spin.
- E-D4 Every wait has a timeout and an abandon path (4 s like the expert helper, configurable); on timeout the pass fails with an error that names the stage and hop.
- E-D5 First-use costs: CUDA module load and JIT (none if SASS embedded for sm_120), cuBLAS/cuBLASLt not used (no hipBLASLt equivalent needed in v1: own kernels), CUDA graph warm-up like `session.warmed_`.
- E-D6 Metrics/logs: `gufo_cuda_*` counters (passes, hop latency histogram, timeouts, bytes), log events `event=cuda_stage_*`; no user data or paths in logs beyond what existing events print.

## 5. Phases (with go/no-go gates)
**Phase 0 -- probes (1-2 days, no installs; host CUDA 13.3 only)**
- [ ] 0a. Link and latency: H2D/D2H bandwidth and small-copy latency of the 5070 Ti (pinned, uni/bidirectional, with and without the R9700 copying). Output: measured numbers into this file.
- [ ] 0b. Coexistence: one process initialising `libamdhip64` and `libcudart` in both orders; `hipHostRegister` + `cudaHostRegister` on the same `mmap` pages; GPU spin on a host flag written by the other GPU; signal handling; `dlopen` RTLD_LOCAL plugin with duplicate mangled symbols. **Gate G0: all pass => in-process plugin; any fails => worker-process fallback (plan unchanged otherwise).**
- [ ] 0c. Compiler: compile a small clang-CUDA program using `ext_vector_type`, `__builtin_bit_cast`, `mma.sync` m16n8k16/k32 and `__dp4a` for sm_120 with the image's clang and CUDA 13.3; if it fails try nvcc + gcc-15. Output: the chosen toolchain and flags (E-T2/T3).
- [ ] 0d. Container: a podman run that sees the 5070 Ti (device nodes + `libcuda.so.1` bind) and runs the probe from 0b/0c (E-T4).
- [ ] 0e. Read Qwen4/Flash-Next config for the numbers in E-M (`ple_layer`, kv_heads, head_dim, layers, hot-set sizes); record them.
**Phase 1 -- value gate before the big port (3-5 days)**
- [ ] 1a. Port only what a *microbenchmark of one Qwen4 layer's worth* needs on CUDA (GDN decode + attention decode + MoE decode GEMV at real shapes) and time a layer pass vs the R9700 (eager and graph). Compute the predicted split speedup from measured per-layer times and hop latencies.
- [ ] 1b. For Track E: time the helper's expert GEMVs for the real hot-set sizes on the 5070 Ti vs the R9700.
- **Gate G1: continue only if the model predicts a net gain (decode or capacity) that the user accepts (section 7). Otherwise stop with the numbers documented.**
**Phase 2 -- infrastructure (1 week)**: `cuda_compat` headers, plugin skeleton + C ABI + host services table, `GUFO_ENABLE_CUDA` CMake, CUDA WMMA backend in `hip_wmma.hpp`, CUDA vendor shim for mmq, budget calculator, error classification (E-R6/E-T).
**Phase 3 -- Track E (1-2 weeks)**: `IExpertHelper` extraction (no behaviour change; ROCm-only tests must stay identical), CUDA helper kernels (mmvq Q4_K/Q5_K/Q8_0/Q5_1 from the vendored ggml-cuda), hot-set loading, handover, `--gpu igpu,cuda --split experts`, tests E-V1/E-V2 on Flash-Next (expert split unit test needs both cards: `HIP_VISIBLE_DEVICES=<igpu>,<r9700>` + CUDA), A/B vs `--gpu expert` with the R9700.
**Phase 4 -- Track L (3-5 weeks)**: stage chain generalisation of `SetBack`, CUDA stage host class (state, rollback, scratch), kernel ports in dependency order (RMSNorm/quantize/small GEMMs -> mmq GEMV/GEMM -> attention -> GDN -> router/MoE -> HcMix -> prefill GEMMs), per-kernel op tests, layer checksums, then `--gpu r9700,cuda --split layers`, 1 session, goldens + smoke.
**Phase 5 -- performance (1-2 weeks)**: CUDA graphs for decode, in-graph spin handover, pipelined prefill, stage-count tuning, multi-session overlap.
**Phase 6 -- hardening**: soak (E-V5), negative tests (E-V6), docs, CLAUDE.md/handoff update, publish only after the user approves.

## 6. Explicitly out of scope (v1)
Whole-engine CUDA port; paged KV, preemption, idle spill, prefix cache, NPU, vision, LoRA, DFlash2 and batched decode on the CUDA stage; any use of the 5070 Ti for a second independent model server (that already works with a stock llama.cpp CUDA build if wanted); changing NVIDIA clocks/power/persistence without asking; installing packages (CUDA dev image, nvidia-container-toolkit, nvidia-persistenced) without asking.

## 7. Honest expectations
- Qwen4 single-session decode may not get faster (serial stages + hops); capacity (no spill, 400k context headroom) and multi-session throughput are the surer wins. Phase 1 turns this into numbers before weeks of work.
- Flash-Next with a CUDA expert helper is the most direct speed target, but the 5070 Ti holds about half of what the R9700 does; the gain over the R9700 helper alone depends on whether two helpers can coexist (Q2).
- Bit-identical output across vendors is not promised; per-vendor determinism and golden-prompt agreement are.
- Effort: phases 0-1 ~1-2 weeks, Track E +2 weeks, Track L +4-6 weeks.

## 8. Open questions for the user
- Q1 Track order: start with Track E (Flash-Next expert helper) or Track L (Qwen4 layer stage)? Recommended: E first.
- Q2 For Flash-Next: should the 5070 Ti *add to* the R9700 helper (two helpers; needs a multi-helper design) or *replace* it in a CUDA-only test mode?
- Q3 May I mount `/usr/local/cuda-13.3` and the host `libcuda.so.1` into containers (no install), and, if clang-CUDA does not work, extend the build image with a new tag containing a CUDA-capable host compiler?
- Q4 May the launcher call `nvidia-smi` (read-only) for device lookup and free-memory checks?
- Q5 Is a worker-process fallback acceptable if phase 0 shows the runtimes cannot share a process?


## 9. Phase 0 results (2026-12-06, probes in `tools/cuda-probe/`) [measured]
- 0c Toolchain: **clang++-22 in `gufo-fork-build:rust` compiles CUDA for sm_120 against the host CUDA 13.3** (`-x cuda --cuda-gpu-arch=sm_120 --cuda-path=/usr/local/cuda-13.3 -Wno-unknown-cuda-version`,
  static cudart). `ext_vector_type`, `__builtin_bit_cast`, `__dp4a`, `mma.sync.m16n8k16` f16->f32 and `m16n8k32` s8->s32 all give exact results. No gcc/nvcc needed; no package install.
- 0d Container: `--device /dev/nvidia0 /dev/nvidiactl /dev/nvidia-uvm /dev/nvidia-uvm-tools` + `-v /usr/lib/x86_64-linux-gnu/libcuda.so.<driver>:/usr/lib/x86_64-linux-gnu/libcuda.so.1:ro` is enough
  (rootless podman as `user`). CUDA context init 0.26 s. sm_120: 70 SMs, 48 KiB static smem/block, **99 KiB opt-in dynamic smem/block**, 100 KiB/SM, 64k regs/SM; free VRAM 15703 MiB of 15933.
- 0a Link: **3.87 GB/s each direction for pinned copies** (R9700 was 7.2 GB/s), 4 KiB copy 7.6 us, 32 KiB 16.8 us, 256 KiB 76 us, 1 MiB 280 us, 128 MiB 34.7 ms. Host->GPU doorbell 3.4 us, GPU->host flag 7.2 us.
  Consequence: a Qwen4 prefill hop of 4096 rows (128 MiB) costs ~35 ms vs a ~475 ms pass (7% unless pipelined); decode hops (32-256 KiB) cost 17-76 us each.
- 0b **Gate G0 PASS (in-process works).** libamdhip64 + libcudart in one process, both init orders; `hipHostRegister` + `cudaHostRegister` on the same `mmap` pages succeed; hipHostMalloc pages register with CUDA and cudaHostAlloc pages
  register with HIP; an AMD kernel and a CUDA kernel hand off through the shared pages with system-scope release/acquire: **16-20 us per round trip, 20000 round trips, 0 errors**.
  Teardown rule [measured]: unregister with CUDA first, then HIP, then free; a probe that unregistered in another order segfaulted at exit. Still to verify in phase 2: RTLD_LOCAL plugin with duplicate mangled symbols, signal handlers.
- 0e Config: Qwen4 = 40 trunk layers (+1 MTP block), hidden 2048, 4 hc streams, 16 q heads / **2 kv heads x 256 dim** (K+V F16 = 2 KiB per token per attention layer; 400k tokens = 0.8 GB per attention layer), attention every 4th layer
  (10 layers), 256 experts / 8 used, expert ff 512, GDN 32 v heads x 128 state (2 MiB/layer), **`ple.layers = [1]`: PLE injection is in the front of the model, so a middle CUDA stage never needs PLE/n-gram**, context 1,048,576.

## Track E interface (added with the ROCm-side extraction)
- `src/families/qwen/qwen4exp_engine/rocm/expert_helper_interface.hpp`: `IExpertHelper` = `IExpertHelperDevice` (helper-device role, host side: device/hot_per_layer/resident_bytes/launches/expected_share,
  EnableWide, Launch, LaunchWide, CheckFault, Abandon, Synchronize, NotePass, Rebalance) + `IExpertHelperExchange` (main-device role: Serves, Post, WaitAdd, wide_rows, ServesWide, PostWide,
  WaitAddWide, constants kMaxRows/kNarrowRows/kAbandoned). `Executor` holds `unique_ptr<IExpertHelper>`; `ExpertHelper` (ROCm) implements both. Factories (`Create`, `MakePlan`) stay on the
  concrete class and are called only from `engine.cpp` (the place that will pick the vendor).
- A CUDA helper implements `IExpertHelperDevice`; the exchange kernels run on the main (ROCm) device against the shared pinned mailbox, so the CUDA path needs a ROCm-side class implementing
  `IExpertHelperExchange` over a mailbox the CUDA side also maps, and a small composite `IExpertHelper` forwarding to both. The mailbox layout/ownership is currently inside `ExpertHelper::Mailbox`
  (private members `pinned_*`, offsets); factoring it out is the first step of the CUDA work.

## 10. Phase 2 work package D: plugin skeleton (2026-12-06)
- ABI `include/gufo/cuda_plugin_abi.h`; loader + budget `src/runtime/cuda/{plugin_loader,budget}.{hpp,cpp}` (`gufo_cuda_host`); plugin `src/runtime/cuda/plugin/` (one exported symbol, version script `plugin.map`);
  `cmake/CudaPlugin.cmake` (`-DGUFO_ENABLE_CUDA=ON`, tests in `tests/runtime/cuda`, `-DGUFO_CUDA_TESTS=ON` builds them without BUILD_TESTING); the launcher takes `--gpu` as a list of the GPUs to use plus a required `--split experts|layers` when there are several (e.g. `--gpu igpu,r9700,cuda --split experts`, `--model qwen4 --gpu r9700,cuda --split layers`), plus `DRY_RUN=1`, in `run-gufo.sh` (one `--gpu` list; no separate helper/stage parameters).
  The server does not yet call the loader nor understand `--cuda-mode`.

## 11. Track E results (2026-12-06, first end-to-end run) [measured]
- Setup: Flash-Next UD-Q4_K_XL on the iGPU (no NPU, ctx 32768, 1 session), 4 greedy prompts x N rounds on one server (`gufo-merge-040/fn_soak.sh`, `fn_regress.sh`), tokens/s from the server timings.
- **CUDA helper works end to end**: `run-gufo.sh --gpu igpu,cuda --split experts` (`GUFO_EXPERT_CUDA=1`): plugin loaded from `/g/libgufo_cuda.so`, 98 hot experts per layer on the RTX 5070 Ti (13.7 GiB), expected share of picks 48% (measured 43.9% over 513k decode picks).
  5 rounds on one server: **identical text every round** (deterministic), no crash, no fault in the container log.
- Speed, warm rounds (code / prose / JSON / B-tree): CUDA helper 76 / 48 / 104 / 71; the R9700 helper (197 experts, share 73%) 87 / 50 / 108 / 71; cold first round: CUDA 50 / 38 / 90 / 54, R9700 68 / 41 / 84 / 55.
  So the 5070 Ti with half the experts delivers 88-100% of the R9700 helper's decode speed.
- Text vs the R9700-helper run: 1 of 4 prompts bit-identical; the others agree for 240-750 characters then diverge at near-tie wording (cross-vendor float differences, as predicted in E-K7); not a defect.
- ROCm-only regression after the interface/mailbox/exchange refactor (E, E2, B) on the same 4 prompts: hashes identical to the pre-refactor build, speeds within noise.
- Hand-over cost [measured, plugin test]: ~50 us per layer round trip (n=1) incl. helper wake-up and the expert GEMVs; the CUDA GEMV decode kernels reach 75-88% of the 5070 Ti's bandwidth bound.
- Bugs found by the integration run: the plugin copy in a build tree can be stale relative to the helper sources (build `gufo_cuda_plugin` together with `gufo`; the CMake post-build step copies it next to `gufo`).

## 12. Track L, package L1: CUDA layer stage + observer (2026-12-06) [measured]
- **What exists**: ABI `include/gufo/cuda_layer_stage_abi.h` (config with per-layer host tensors in the ROCm DeviceModel's device format, ops: create/destroy/reset session, `forward` 1..8 rows with positions, `rollback`, `import_state`/`set_position`,
  stats, debug hooks); plugin side `src/runtime/cuda/plugin/layer_stage.{hpp,cu}` (+ the engine kernels core/gemm/gdn/attention/moe TUs added to the plugin target); server side `rocm/stage_observer.{hpp,cpp}` with small hooks in `executor.cpp`
  (create, `ObserverResync`) and `executor_passes.cpp` (ForwardStage begin/end, rollback, ForwardBody capture points). Test: `tests/runtime/cuda/cuda_layer_stage_test.cpp` (creation errors, sessions, rollback bookkeeping, both layer kinds with zero weights).
- **Stage design**: per layer the decode path of `executor_layers.cpp` with the separate launches the executor falls back to (HcMix unfused, RouterTopK, unfused indexer, unfused GatedDeltaNet with RollbackRows for verification, MoeEpilogue). Same device kernels, same quantized tier.
  Q6_K/IQ4_NL tensors must be re-encoded by the host (the observer copies the ROCm executor's device tensors, which already are). No graphs, one session, rows <= 8, a >= 2 (no PLE).
- **Observer** (`GUFO_CUDA_STAGE_OBSERVE=a:b`, default off, one pointer test per hook): the residual rows entering layer a / leaving layer b-1 are copied by the ROCm executor's own stream (the copies are nodes of its decode graphs, captured right after the mixer of layer a / layer b has settled the residual);
  after the pass the shadow stage replays the rows (prefill chunks in slices of 8) and compares. Rollbacks, session resets and position jumps (cache restore, new request) are mirrored; a stage that is not at the pass's position takes over the executor's session state (`import_state`).
  ROCm results with the observer on are text-identical to the observer off (6 golden prompts + 3 long-prompt answers). Debug env: `GUFO_CUDA_STAGE_{LOG_EVERY,EAGER,PER_LAYER,TEACHER,RESYNC,SUBLAYER}` (the last three cut the fused combine: ROCm text then differs slightly).
- **Numbers** (Qwen4 UD-Q4_K_XL on the R9700, ~600-730 passes per run incl. ~480 MTP verification passes with rollbacks, 9.8k-token prompt with sparse attention):
  per-layer LOCAL error with the same input and state (teacher forced, state imported every pass) median 4-9e-8 (float ulps), p90 2-7e-4, max 4e-2 (a flipped int8 activation rounding or top-8 choice);
  free-running [30,40): decode rms_rel median 2.4e-2 (1.3e-2 with state imported every pass), max 0.14; [2,12): median 1.9e-2, max 0.13; [4,7) (GDN only): median 2.2e-3, max 3e-2; prefill chunks 1-6e-2 (wide F16/W8A8 route vs the 8-row decode route).
  Free-running errors stay flat over passes (no growth); they come from int8 activation quantization decorrelating once the inputs differ by more than a rounding step.
- **Per-layer time, n=1**: CUDA stage (cudaEvent, eager, no graph) 162 us ([30,40): 7 GDN + 3 attention), 156 us ([2,12)), 154 us (3 GDN); ROCm R9700 eager 268 us (GPU events), ROCm R9700 graph replay 209 us (whole 8.36 ms pass incl. embedding and head / 40).

## 13. Flash-Next on the R9700 + 5070 Ti without the iGPU (2026-12-06) [measured]
`run-gufo.sh --gpu r9700,cuda` (main = R9700 with host-memory weights, 98 hot experts/layer on the 5070 Ti, 45% of picks served by the helper): 3.4 / 2.2 / 4.4 / 3.2 tok/s (code / prose / JSON / B-tree), deterministic over 2 rounds, same as the R9700 alone with host-memory weights
(3-4 tok/s measured earlier). The cold experts (about half of all picks, plus the weights of non-expert tensors that spill) stream from host RAM over the R9700's PCIe link and dominate; the helper cannot hide that. Flash-Next (104 GiB) needs the iGPU's unified memory as its main device
(61-120 tok/s). Qwen4 (33.75 GiB) does not need the iGPU: R9700 alone, or R9700 + CUDA layer stage (Track L).

## 13. Track L, package L2: the CUDA layer stage in the data path (2026-12-07) [measured]
- `GUFO_CUDA_STAGE=auto|a:b` (launcher: `--model qwen4 --gpu r9700,cuda --split layers`, `CUDA_STAGE_LAYERS=a:b`): two ROCm executors on the R9700 (front [0,a) with embedding/PLE, back [b,40) with head/MTP) built with the layer split's plumbing (`SetBack`), the stage (`rocm/cuda_stage.{hpp,cpp}`, `Executor::SetCudaStage`) runs the residual rows in place in the pinned hand-over buffers between them (slices of <= 8 rows, positions from the front session, rollback and reset in lockstep). The stage's weights are the bytes of a temporary ROCm upload of [a,b), read back and freed. Refused: >1 session, NPU, DFlash2, LoRA, expert split, vision prompts, prefix-cache capture/restore (live-frontier continuation works).
- Auto = layers 20-38 (12.2 GiB on the card), R9700 VRAM used 31-32 GB -> 19-20 GB. AR decode 119 tok/s (same as R9700-only), MTP 177/144/207/176/177/197 vs 182/134/217/183/181/203; prefill 1020 tok/s (4k and 20k) vs ~6400-6900 R9700-only (the stage runs 8 rows per call); stage call at n=1: 3.08 ms wall for 19 layers (3.03 ms on the GPU, 160 us/layer).

## 14. Fast prefill on the CUDA layer stage (2026-12-06) [measured]
Two packages: P-A native tensor-core kernels (`GUFO_CUDA_NATIVE_MMA`, default on; `=0` is the emulated oracle; bit-exact to it) and P-B the wide prefill route (`forward_wide`, chunks of `GUFO_CUDA_STAGE_WIDE_ROWS`=1024) with a three-part pipeline (front thread, stage thread, back worker; 3 registered pinned buffers).
- Per kernel, 4096 tokens, 5070 Ti: SSM in-proj 78.5 -> 4.0 ms (51 TF), routed pair 40.5 -> 2.0 ms (71 TF), routed down 20.8 -> 1.2 ms, dense 27 -> 1.2 ms, W8A8 4.0 -> 0.8 ms (86 TOPS), causal attention 40.9 -> 4.6 ms, GDN prefill 25 -> 2.1 ms (NVPTX did not inline the stage lambdas: `GUFO_INLINE_LAMBDA`).
- Stage prefill on the real server (Qwen4, `--gpu r9700,cuda --split layers`): 1000 tok/s (8-row slices) -> ~2250 (wide route, old kernels) -> **7184 tok/s on a 20.6k-token prompt with both** (R9700-only 7125-7175). Decode unchanged (156-202 tok/s MTP).
  Long-prompt (9.8k) answers byte-identical to R9700-only; goldens coherent (1 of 6 identical, the rest diverge at near-tie wording); smoke 6/7 (vision refused by design); 3-round soak deterministic; client disconnect during a 25k prefill recovers.
- ROCm-only build of the same tree: goldens and long prompts bit-identical to before, speed unchanged, smoke 7/7 (kernel-source edits are HIP-neutral).
- Wide scratch costs ~278 KiB/row (278 MiB at 1024 rows): the auto range moved from layers 20-38 to 21-38.
- Remaining stage time shares (old kernels, 14.5k rows): routed MoE GEMMs 44%, GDN recurrence 23% (32 blocks on 70 SMs), attention 13%; re-profile with `GUFO_CUDA_STAGE_WIDE_PROFILE=1`. Open: sparse-attention checked only with random masks, Q5_1 routed down faults on NVIDIA (Flash-Next only, refused), 400k context untested.

## 15. Exact memory accounting on the eGPUs (2026-12-06) [measured]
No guessed reserve on discrete cards (only the iGPU keeps 4 GiB). The plugin runs with `CUDA_MODULE_LOADING=EAGER` and reads the free memory after the context and all modules are loaded; stage and helper allocate ONE region each at create (weights + scratch + wide scratch + quantized-tier scratch; session state) with every buffer's alignment and the driver's 2 MiB rounding counted; nothing allocates after create. The plugin computes its own sizes by running its allocation code in a counting mode (`plan_layer_stage`), the host adds exact per-layer weights. Startup logs `memory plan: planned X, used Y (free Z)` and warns above 8 MiB difference.
- planned = used: CUDA stage (Qwen4, 32k) 15626.0 MiB (weights 14910.5 + scratch 282.6 incl. wide 277.7 + quantized tier 2.0 + state 430.0), 64.9 MiB free; CUDA helper (Flash-Next chain) 15648 MiB, 42.9 MiB free; R9700 helper 32290 planned vs 32288 used, 98 MiB free.
- Capacity: stage layers 16-38 (23 layers; was 21-38 with 1.5 GiB margins), CUDA helper 109 hot experts/layer (was 98), R9700 helper 225 (was 197 at a 4 GiB reserve). Stage prefill 6307 tok/s on a 20.6k prompt (was 7184 with 18 layers on the card: the stage is the bottleneck), decode 155-208 tok/s, long answers byte-identical to R9700-only.
- R9700 as main (Qwen4, 32k, 1 session): `DiscreteWorkingSetBytes` (src/runtime/hip/working_set.hpp) replaces the flat 4 GiB for discrete mains: the real working set is 4456 MiB (more than the old flat 4096), so no VRAM is gained at 32k, but the slack (1859 MiB) is now known and usable for context/sessions; goldens bit-identical, AR 116.9 tok/s, MTP 182/134/217/183/182/204, smoke 7/7, 0 MiB host fallback.
- Not exactly accounted: the ROCm runtime footprint (~1510 MiB: code objects, vision libraries, graph/first-request allocations) is a calibrated constant (`GUFO_DISCRETE_RUNTIME_MIB`) verified for one configuration only; executor allocations beyond row scratch/logits are inside that constant; the R9700 helper's wide route scratch is not in its plan.

## 16. Overlapped PCIe copies on the CUDA layer stage (2026-12-06) [measured]
`forward_wide_overlap`: the next part is uploaded on its own stream while the current one computes (started between layers, as soon as the front has written it), the output is snapshotted on the card and downloaded on a second stream (the back thread waits: `wide_wait`), and the router's expert counts are stored to pinned host memory by a kernel (as a memcpy they queued behind the residual download: router 231 -> 758 ms). `GUFO_CUDA_STAGE_COPY_OVERLAP=0` is the old path.
- 24k-token prompts, same build and 22 layers: 6405 -> 6825 tok/s (+6.6%); 20.6k needle 6458 -> 6971. Stage GPU time 130 -> 118 ms per 1000 rows.
- Greedy goldens and long answers identical on/off; 3 cancelled prefills followed by identical answers.
- Memory: two more 32 MiB buffers plus 2 MiB for the copy streams, all in the plan (planned = used). The auto range is one layer shorter (17-38).
- Tried, no gain: downloading in 256 KiB pieces.

## 17. EXPERT_FREE with any mix of helpers (2026-12-06) [measured]
The CUDA expert helper has the wide (prefill) route, the chain forwards it, and in a chain the last helper renumbers the main device's experts for the union of the hot sets. Both helpers' wide scratch (1227 MiB at 14336 rows) is taken out of their budgets; the HIP helper allocates it before the experts and keeps 96 MiB (ROCm reports memory free on the R9700 that it cannot allocate: failed with 17 MiB spare, works with 98). Q5_1 routed down now runs on NVIDIA (native kernel, bit-exact to the emulation; the emulated path's misaligned 16-byte load is fixed).
Flash-Next, 32k, 1 session, no NPU. iGPU memory without freeing: 83 GiB.
| helpers (EXPERT_FREE=1) | iGPU GiB | warm decode code/prose/JSON/B-tree | 17-22k prefill tok/s |
|---|---|---|---|
| 5070 Ti | 70 | 79-85 / 49 / 107 / 66 | 1340-1480 (not freed: 1660-1850) |
| R9700 | 54 | 84 / 54 / 119 / 70 | 1690-1850 (not freed: 1680-1840) |
| R9700 + 5070 Ti | 40 | 78 / 55 / 118 / 73 | 1300-1470 (not freed: 1620-1830) |
Long-prompt answers correct in all. Not tested with EXPERT_FREE: NPU, paged KV/preemption under load, several sessions, long contexts, vision, soak.

Freed-mode prefill, helper input by DMA instead of kernel loads of host memory (`GUFO_CUDA_HELPER_DMA=0` = old) [measured, iGPU + 5070 Ti, A/B/A/B]: 17-22k prompts 1336-1496 -> 1468-1573 tok/s (about +8%; not freed: 1660-1850). Answers and golden text identical.
