# Qwen4-35B-A3B on the Radeon AI PRO R9700 (gfx1201): kernel notes and possible improvements

Measured 2026-12-06, R9700 alone (HIP device 0), greedy, `gufo bench` and the HTTP server.

## What landed
| Change | Effect |
|---|---|
| `AllocateDevice` keeps session state on a discrete card (was `hipMallocManaged` = host RAM below a 4 GiB free reserve) | server decode 96 -> 190 tok/s (code), 65 -> 134 (prose) |
| Drop the duplicate `RouterTopK` after the fused router (merge leftover) | AR decode 114.4 -> 117.6 tok/s |
| `WmmaDup` / `Iu8Dup` in the dense F16 GEMM, W8A8 blocked GEMM, prefill attention, decode-batch q8 | prefill 4268 -> 5700 tok/s |
| Native gfx12 fragments (8 k per lane) in the dense F16 / SSM-conv GEMM | 5700 -> 7600 |
| Native gfx12 fragments in `RoutedPairF16` / `RoutedDownF16` (4-word partner exchange) | 7600 -> 8640 |

All of them keep the operands and accumulation order, so output is bit-identical (6 decode prompts, a 9.8k-token prefill, smoke 7/7).
Why they work: gfx12 WMMA lanes hold 8 k of a K16 product (half-wave h: k 8h..8h+7), gfx11 holds 16. The kernels stage gfx11 fragments, and
`include/gufo/ext/hip_wmma.hpp` emulated gfx11's lane rules with permlanes and selects; the native form loads/exchanges only what a lane uses.

## Method (keep using it)
- Eager per-kernel timing (`tools/kprof`) misleads for decode: tiny kernels sit at an event-timing floor (~66 us), and graph replay hides gaps.
- Marginal cost of a kernel = launch it twice (`KPROF_DUP=substr[@gridx]`, kernels must be idempotent) and read the `gufo bench` tg drop.
  `KPROF_SKIP` removes a kernel but corrupts routing, so its numbers overstate.
- Reference for bit-exactness: build the commit before the change; do not use the old `gufo-main/build/multi` (pre-merge).
- Scripts: `gufo-merge-040/{abl,pp,kprof,serve,golden,longgold}` (outside the repo).

## Possible improvements, by expected value
1. **Decode launch overhead** (largest). ~670 graph nodes per token at ~13 us each. True per-token costs: MoE GEMVs 1.9 ms, HcMix 1.1, q8 GEMV
   (12288 rows) 0.5, PrefetchRanges 0.4, router 0.3+0.3, quantize 0.2, of 8.7 ms. Fuse neighbours: quantize into the producer's epilogue
   (as HcMix already does), router GEMV + top-k are fused already, shared-expert gate/up + down with the routed MoE, norm/Sigmoid/Store small
   kernels in attention layers (PrepareAttention, StoreRows, SigmoidMulQ8, AttentionMerge: ~10 nodes per attention layer). Expect 5-15%.
2. **DeltaNet prefill** (`GdnPrefillKernel`, 11% of prefill): one block per head = 32 blocks on 64 CUs. Splitting rows over blocks needs a cross-block
   reduction for the per-token output RMS norm (the old split kernel + `GdnEpilogueKernel` did that in two launches). A 2-block split with an
   atomic-counter hand-off for the sum of squares could use the idle CUs. Expect <= 5% of prefill.
3. **W8A8 blocked GEMM** (25% of prefill): VALU-bound on the per-K32 scale arithmetic (cvt, mul, fma per accumulator element per block). Wider
   integer accumulation across blocks would change rounding (breaks exactness), so it needs an accepted numeric change; VOPD/dual-issue-friendly
   ordering may help without one.
4. **Flash-Next routed Q5_1/Q8 kernel** (kernels_gemm ~line 790): same gfx11 shuffles as the ones removed above; both half-waves decode the same row,
   so a lane can keep dwords 4h..4h+3 with no exchange. Untested here (Qwen4 does not run it); tried once, no change on Qwen4.
5. **MoE GEMVs** (`mul_mat_vec_q_moe`): rows-per-wave 1/2/4 made no difference; they run ~50% of bandwidth. Untried: split-K across lanes with fewer
   dependent loads, expert-sorted prefetch into MALL.
6. **Weights vs. the 4 GiB reserve:** `WeightAllocator` and `model_loader.cpp` still use `kDispatchReserve` for weights on a discrete card; harmless for
   Qwen4 (33.75 GiB on 32 GiB + host spill) but wrong for a model that nearly fills the card.
7. **Not worth repeating:** MTP cost tables (upstream audited: no decision changes), HIP graph env knobs, forcing `high` DPM (slower: 105.6 vs 118.1),
   rows-per-wave retuning, shared-expert q8 GEMV "ahead" variants, a router-top-k fusion (already fused).
8. **Untested after these changes:** Flash-Next on the R9700 (layer/expert split), the iGPU beyond a bench, launcher `--gpu both`.
