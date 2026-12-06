# Quantized HIP kernels

Adapted from `ggml-org/llama.cpp` at
`5c0e9468378eba6bf3cc1989ff5d62fbbe4d9e3a` (MIT; see `LICENSE`).
The upstream source directory is `ggml/src/ggml-cuda`; Gufo builds these
sources with HIP for AMD Strix Halo (`gfx1151`).

`qwen4exp_mmq.h` is the public adapter. It supplies Q8_0 dense projections and
Q4_K, Q5_K, Q5_1 and Q8_0 routed expert projections, including the paired
Q4_K gate/up path. `qwen4exp_ggml_stubs.*` supplies the minimal context and scratch
pool without the ggml graph runtime. Gufo owns scheduling and HIP graphs.

The kernels use native HIP runtime, hipBLAS and HIP numeric types. The
upstream runtime aliases, NVIDIA capability dispatch and PTX branches have
been removed; retained matrix fragments use AMD WMMA/MFMA. Headers use the
`.hpp` suffix. Gufo owns scheduling and HIP graphs.

When importing an upstream fix, preserve the Gufo namespace, adapter and
HIP-only dispatch, update the pin, and run the operator tests of every model
that links this tier (`tests/models/qwen38_flash_next/` and
`tests/models/qwen4_35b_a3b/`) plus the AR/MTP session replay.
The routed GEMM test compares supported formats against a floating-point
reference and checks the paired adapter against two separate projections.
Build and validate through Nix as described in `AGENTS.md`.

## CUDA build (sm_120, decode paths only)

`cuda/qwen4exp_mmq_cuda.cu` is one translation unit that includes `qwen4exp_ggml_stubs`, `quantize`, `mmvq`,
`moe_wave32` and the adapter `qwen4exp_mmq.hip.cpp` unchanged, under the HIP-to-CUDA shim
(`src/runtime/cuda_compat`, which defines `GUFO_CUDA`). Compile with `clang++ -x cuda --cuda-gpu-arch=sm_120
-I src/runtime/cuda_compat -I include -I <this dir> -I <this dir>/cuda -O3 -ffp-contract=off -fvisibility=hidden`.
`cuda/qwen4exp_mmq_cuda.h` replaces `qwen4exp_mmq.h` for consumers: every C symbol becomes
`qwen4exp_mmq_cuda_*` and the namespace `qwen4exp_mmq_cuda`, so it can sit in the same process as the HIP tier
(only those C symbols are exported, the rest is hidden).

- Shared: all kernels (`mmvq`, `moe_wave32`, `quantize`, `vecdotq`), the scratch pool, the adapter's argument checks and
  launchers. There is no AMD architecture macro on CUDA, so the generic wave32 paths are taken; `ggml_hip_dp4a` is `__dp4a`.
- Guarded by `GUFO_CUDA` (HIP text unchanged): `vendors/cuda.h` instead of `vendors/hip.h` (ballot/any/all `_sync` forms,
  `__builtin_amdgcn_perm`/`sudot4` replacements, hipBLAS stubs); prelude (no fp8/hipBLAS headers, `using std::min/max`);
  `ggml_hip_info` (cc = major*100+minor*10) and `hipMalloc` for the scratch pool in the stubs; `"+f"` register pin in `mmvq`;
  the adapter's mmq-tile code (`qwen4exp_mmq_q8_0_dense`, `*_moe_raw`, `q4_K_moe_pair_unique`) is replaced by entry points that
  return -1.
- Supported: `init`, `release_stream`, `quantize_q8_1`, `q8_1_bytes`, `moe_vec` (Q4_K, Q5_K, Q5_1, Q8_0, including the
  expert-ordered down view and the paired form), `moe_gated_vec` and `_preq` (Q4_K up to 64 rows, Q5_K and Q8_0 up to 8),
  `q8_0_dense_vec_preq` (also N up to 48 through the WMMA emulation of `include/gufo/ext/hip_wmma.hpp`),
  `q4_K_dense_vec_preq`, `q6_K_dense_vec_preq`. Not enabled: the large-batch matrix kernels (`mmq.hpp`), `build_ids_maps`.
  `q4_K_sketch_vec_preq` compiles but is untested.
- Test and timing: `tests/cuda/mmq/run.sh` (build image, RTX GPU, podman as `user`; `--bench` times only).
