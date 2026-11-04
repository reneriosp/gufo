# NPU prefill port (Gufo 0.28.1 + mikealanni/gufo `fork-enhancements`)

Ports the XDNA2-NPU prefill offload of the fork onto upstream Gufo 0.28.1 for
Qwen3.8 Flash-Next on Strix Halo (gfx1151). Everything is off unless
`GUFO_NPU_DIR` is set; without it the binary behaves like upstream.

## Build (container `gufo-fork-build`, see /home/user/gufo-fork/Containerfile)

    # step 1: configure (CC=gcc-16 CXX=g++-16)
    cmake -S . -B build/npu -G Ninja -DCMAKE_BUILD_TYPE=Release \
      -DCMAKE_HIP_COMPILER=/usr/bin/clang++-22 -DCMAKE_PREFIX_PATH=/usr \
      -DGUFO_ENABLE_NPU=ON -DGUFO_XRT_INCLUDE_DIR=/usr/include
    # step 2: only now add the linker flag (gcc-16 rejects -fuse-ld=lld-22 in CMake's first compiler test)
    cmake -S . -B build/npu -DCMAKE_EXE_LINKER_FLAGS=-fuse-ld=lld-22
    cmake --build build/npu --target gufo

(lld is needed because of a library-order issue in upstream's own link line on this toolchain; the
container only has `ld.lld-22`, so the flag must be `-fuse-ld=lld-22`, which only clang accepts. A
single-step configure with the flag fails.)

## Run

    ./run-gufo.sh [context] [sessions]          # default: NPU OFF (plain upstream behaviour), no root
    ./run-gufo.sh --npu [context] [sessions]    # NPU ON (z, shared expert, two-bank), asks for root

The NPU is off by default. With `--npu` the launcher uses `pkexec` to hold the GPU fabric clock at its top
level and keep the NPU awake, only while the server runs, and restores both on exit. Server on 127.0.0.1:8080.
Requirements for `--npu`: memlock limit unlimited (`/etc/security/limits.d/99-npu-memlock.conf`),
XRT 2.25 (inside the container), `amdxdna` driver. Whether the root settings are really needed on this machine
has not been measured; they were taken over from the fork as a hang precaution.

## Switches

| Variable | Effect |
| --- | --- |
| `GUFO_NPU_DIR=/npu` | Turns the NPU on (kernel files in `tools/npu`). |
| `GUFO_NPU_WHOLE=1` | Stages every `ssm_in` / `attn_qkv` row for the NPU (needed for two-bank). |
| `GUFO_TWO_BANK=1` | Two-bank prefill (needs `GUFO_NPU_WHOLE=1`); prefill chunk defaults to 16384. |
| `GUFO_PREFILL_CHUNK=N` | Prefill chunk size (default 4096 without two-bank). |
| `GUFO_NPU_SHEXP=0` | Do not use the shared-expert NPU offload (it is on by default with `GUFO_NPU_DIR`; it adds logit error, see Accuracy). |
| `GUFO_NPU_DEBUG=1` | Print why the two-bank path was declined / when it runs. |
| `GUFO_NPU_TEST_FAIL_AFTER=N` | Test hook: mark the NPU failed after N submissions (see `failure-test.sh`). |

## What is ported

* NPU GEMM engine, encode/decode kernels, CMake option, weight staging.
* z projection on the NPU (single-bank; +1.8%).
* Two-bank prefill: two equal halves of a >=16384-token chunk run layer by
  layer in lock-step; the NPU computes one half's whole projection
  (`ssm_in` / `attn_qkv`) while the GPU runs the other half's layer.
* Linear layers convolve straight from the NPU output streams
  (`SsmConv4Streams`, same arithmetic as upstream's `SsmConv4Kernel`).
* Shared expert gate/up on the NPU (two passes: activations and their
  residual). The NPU run is submitted at the start of the MoE block; its
  SwiGLU and down projection run on upstream's side stream beside the routed
  experts, so they stay hidden. Measured ceiling of removing the shared expert
  from the GPU entirely: +3.8%.

## Removed after measurement

* Attention query/gate rows on the NPU (no gain on upstream; also removed its `skip_gate_heads`
  kernel parameter and `PrepareQueryHeads` kernel).
* The inline per-group whole-projection pipeline (1,394 tok/s, slower than GPU-only 1,618).
  Verified behaviour-preserving: the KL probe's top-20 log-probabilities for two-bank and
  two-bank + shared expert are bit-identical before and after the removal on all 12 prompts; the
  bench stayed at 1,810 +/- 7 tok/s (session drift range 1,790-1,835).

## Not ported

* F16 residual in two-bank mode (+~1.5%, costs ~+0.5% perplexity).
* Direct-from-stream z rows and attention rows, chunked DeltaNet for the whole
  path (fork-specific numerics; marginal).
* Q4_1 decode copies, DFlash2 (no gain measured on this machine).
* Windows-only switches (do not apply).

## Measured (pp16384, tok/s, Q4_K_XL, this machine)

| Setup | Prefill |
| --- | --- |
| upstream GPU-only, 4096 chunks | 1,618 |
| upstream GPU-only, 16384 chunks | 1,655 |
| port: z projection only | 1,647 |
| port: two-bank, decoded results | 1,771 |
| port: two-bank + stream convolution | 1,817 |
| **port: + shared expert on the NPU (side stream)** | **1,835** (same-session control without it: 1,790) |
| fork best (whole + two-bank) | 1,832 |

Server, 23.7k-token prompt, warmed: GPU-only 1,451 / 1,476 (4096 / 16384
chunks), two-bank 1,498 (before the shared-expert offload; 1,509 with it).
Greedy output with MTP on was byte-identical to GPU-only over 80 tokens before
the shared-expert offload; with it (`GUFO_NPU_SHEXP` on) the text diverges
after 192 characters (a synonym). Decode speed is unchanged.

## Accuracy (prefill logits vs the sequential reference, 4096 tokens)

| Mode | rmse | cosine | max error |
| --- | ---: | ---: | ---: |
| GPU-only | 0.2045 | 0.99815 | 1.161 |
| NPU z projection only | 0.2148 | 0.99820 | 1.169 |
| NPU z projection + shared expert | 0.2379 | 0.99762 | 1.340 |

The shared-expert offload adds about 11% rmse over z-only (16% over GPU-only)
for +2.5% prefill (1,835 vs 1,790 tok/s in the same session). In one greedy
80-token test the text matched GPU-only for 192 of 317 characters and then
chose a synonym.

### Final-token KL vs GPU-only (`kl-probe.py`, `kl-compare.py`)

12 different long prompts (8 documentation windows, 4 source-code windows, 16.6k-24.2k tokens each);
the first generated token's top-20 log-probabilities are compared with GPU-only prefill.

| Config | Top-1 same | Mean KL | Max KL |
| --- | ---: | ---: | ---: |
| GPU-only, 16K chunks (noise floor) | 12/12 | 0.00000 | 0.00000 |
| NPU z projection only | 12/12 | 0.00098 | 0.00332 |
| NPU two-bank | 12/12 | 0.00136 | 0.01000 |
| NPU two-bank + shared expert | 12/12 | 0.00087 | 0.00262 |

GPU-only is exactly independent of the chunk size (KL 0). The NPU modes differ by KL ~0.001, below the
0.003-0.02 the fork documents, and the differences between the NPU modes are within noise for 12 prompts.
The rmse table above (all 4096 positions vs a sequential reference) did show the shared expert adding
error; the final-token KL does not. Limits: final token only, top-20 truncated, 12 prompts, no
perplexity over generated text yet.

## Failure behaviour

* The second bank's scratch buffers are allocated at startup. If that fails,
  two-bank prefill is disabled with a message; no request is affected.
* A timed-out or failed NPU run releases its waits, so the GPU would read
  garbage without noticing. Both prefill paths therefore check the NPU after
  the pass: if it failed, the chunk is discarded and the request fails with
  "the NPU failed during prefill; chunk discarded" (HTTP 500). The NPU stays
  marked unhealthy, so later requests run on the GPU path. A per-layer GPU
  fallback is not possible without a host synchronization per layer.
* On error exits, queued NPU runs are drained before their buffers can be
  reused. Tested with `./failure-test.sh 60` (first request fails explicitly,
  the next two succeed, the server stays up).

### Over 40 generated positions (`kl-multi.py`)

Same 12 long prompts, 40 greedy tokens each, top-20 log-probabilities at every position. A prompt's positions are
compared with GPU-only up to and including the first differing token (the context is identical until then).

| NPU config | Identical 40-token text | Median first mismatch | Positions compared | Mean KL | Max KL |
| --- | ---: | ---: | ---: | ---: | ---: |
| z projection only | 5/12 | position 12 | 317 | 0.00332 | 0.04620 |
| two-bank + shared expert | 5/12 | position 11 | 297 | 0.00245 | 0.02711 |

Every NPU mode keeps the same first token as GPU-only on all 12 prompts, but 7 of 12 prompts diverge within
40 tokens (a near-tie flips). Even the z-only mode does this, so it comes from the block-float arithmetic itself.
Expect NPU-mode text to differ from GPU-only text; the per-position distribution gap stays small (mean KL
0.002-0.003).

## Memory and configuration (measured, load only, same binary)

| Configuration | Result |
| --- | --- |
| no NPU, 400k context, 2 sessions | loads, 103.5 GiB GPU |
| NPU z + shared expert (no two-bank), 400k, 2 sessions | loads, 103.5 GiB |
| NPU two-bank, 400k, 1 session | loads, 99.9 GiB |
| NPU two-bank, 262144, 2 sessions | loads, 103.4 GiB |
| NPU two-bank, 400k, 2 sessions, 16384 chunks | **fails** (`request-state claim exceeds state capacity`) |
| NPU two-bank, 400k, 2 sessions, **8192 chunks** | loads, 106.3-108.8 GiB GPU, only ~5 GiB host free |

Two-bank's 16384-token chunks need larger scratch buffers plus the second bank. `run-gufo.sh [context]
[sessions]` therefore uses 8192-token chunks when context x sessions exceeds 524288 and adds `--enable-yarn`
above 262144. 8192 chunks cost about 1% prefill speed (1,798 vs 1,819 tok/s at 16K).

## Scenario tests (`scenario-test.py`, 400k context, 2 sessions, 8192 chunks)

9/9 checks passed: solo and concurrent long requests, a request cancelled mid-prefill (server healthy, next
request works), an image request, an image + 14.8k-token prompt (two-bank with a vision prefix), a 20-request
soak (329 s, 0 failures, 0 log errors, container memory 6.78 -> 6.73 GB) and NPU health. The concurrent check
in that script was served from the prefix cache; `concurrent-test.py` and `concurrent-lp-test.py` are the
proper tests with fresh prefills.

## Concurrency and determinism

* A solo request is reproducible across server restarts (NPU modes included).
* GPU-only is exactly independent of the prefill chunking. The NPU modes are not.
* Under load the scheduler slices prefill (`--prefill-chunk`, default 512) differently from a solo run, so
  the NPU/GPU mix per piece differs: the first generated token's distribution then differs from a solo run by
  KL 0.0004-0.0008 (top-1 unchanged in every comparison). With `--prefill-chunk 16384` (no slicing) the
  concurrent prefill state is bit-identical to solo (KL 0.00000), so there is no race in the NPU path.
* Small decode-side differences between concurrent and solo runs also occur in GPU-only (batched decode
  rounding) and are not specific to the NPU.
* Consequence: the same prompt can give very slightly different results depending on server load.
  Upstream's strict "identical across scheduling" expectation does not hold for the NPU modes, which is why
  they are opt-in (`GUFO_NPU_DIR`).

## Upstream functional runs (`tests/functional/run.py`, `functional/run-suites.sh`)

Suites: long-context, batch, state-edges, prefill-scheduling, cache, conversation, tools, image-inputs,
logprobs (tier `pr`, qwen38 sampling preset, 32768 context, 4 sessions, Flash-Next Q4_K_XL). The reference was
recorded with the pristine upstream 0.28.1 binary built in the same container.

| Run | Functional | Correctness changes vs reference | Timing flags (of ~3,700) |
| --- | --- | ---: | ---: |
| pristine, MTP (control 1 / control 2) | passed | 0 / 0 | 192 / 89 |
| port, NPU off, MTP (two runs) | passed | 0 / 0 | 290 / 324 |
| port, NPU on (z + shared expert + two-bank), MTP | passed | 290 | 376 |
| pristine, `--speculative off` (baseline) / port NPU off | `batch` fails in both, identically; everything else passes | n/a | n/a |

* NPU off: identical results to upstream. Timing flags differ between two runs of the same pristine binary by more
  than 2x (89 vs 192), every flag is in the "slower" direction (the reference was recorded once), and the median
  change per metric is within +/-1% in all runs. No systematic slowdown; the port's extra flags are outliers.
* NPU on: all suites pass; the correctness changes are changed generated text (history hashes) and request-coverage
  differences on sampled/batched requests, as expected from block-float numerics (see Accuracy). The largest timing
  outliers are first-request queue times of up to ~5.9 s (NPU warm-up).
* `--speculative off`: the `batch` suite's batched-vs-solo comparison fails with the pristine binary
  (one of four batched streams ends differently), and the port fails with the identical text, so it is existing
  upstream batched-decode behaviour on this machine, not a port regression. No timing comparison exists for this
  mode because the baseline run counts as failed.
* Pi agent replay (`pi_agent.py`, Pi 0.87.0 from npm `@earendil-works/pi-coding-agent`, Node 22.23.4 in
  `/home/user/pi-env`), port with NPU off: 12 of 13 cases passed; `literal-protocol` failed from the model's own tool
  errors. The same case fails the same way (pass, pass, fail at the third run) on the pristine binary, twice.
* `gpu-test` build (RelWithDebInfo, `GUFO_BUILD_TOOLS=OFF` because the container lacks the roctx header that only
  the `gufo-kernel-bench` tool needs; linker `-fuse-ld=lld -B<dir with ld.lld symlink>` so both gcc and clang link) and
  `ctest -R qwen38_flash_next -LE "slow|external-model"`: 20 of 22 pass. `projection_ops` ("Q8 dense grouping
  differs: M=320 K=10240 N=9") and `routed_wmma_ops` ("gated decode shape differs from single-token launches: Q4_K
  n=3") fail, and fail identically when built from the pristine upstream source with the same flags, so they are an
  existing upstream/toolchain issue on this machine (gfx1151, ROCm 10, rocWMMA headers), not a port regression.
* Run with absolute `--output` paths (Pi runs from another directory and cannot find a relative config path).

## Notes

* Two-bank applies to prefill chunks that are a multiple of 8192 tokens and
  not part of a prompt-cache checkpoint capture; other chunks run normally.
* Extra memory: a second scratch set for bank B and 16K-token chunks
  (GPU used 92 GiB of 115 at 131072 context).
* Files from before the two-bank work: `executor.cpp.bak1`, `executor.hpp.bak1`.
