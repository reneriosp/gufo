# Expert-split mailbox protocol (as implemented, ROCm-only baseline)

Source of truth: `expert_mailbox_layout.hpp` (offsets), `expert_helper.hip.cpp` (kernels), `expert_exchange.cpp` (main side),
`expert_helper.cpp` (helper side, host). This document is what a CUDA helper is coded against. [read from code, not measured]

Roles: **main** = device running the model (ROCm); **helper** = device holding each layer's hot experts. Both map the same pinned host
memory (the **mailbox**); neither side copies it with DMA, they read/write it directly over PCIe from kernels.

## 1. Parameters and notation
`L` layers, `E` experts per layer, `U` experts used per token (<= 32), `H` hidden size, `R` = max rows = 64 (`kMailboxMaxRows`),
`Line` = 64 bytes, `RU(v,a)` = round `v` up to a multiple of `a`. All words are native-endian u32/u64/f32/i32.

## 2. Decode mailbox (one allocation)
| Region | Offset | Size | Alignment |
|---|---|---|---|
| per-layer counters | `flags = 0` | `L * 128` (2 lines per layer) | 64 |
| `requests[l]` (u32) | `flags + l*128` | 4 (own line) | 64 |
| `answers[l]` (u32) | `flags + l*128 + 64` | 4 (own line) | 64 |
| fault word (u32) | `fault = RU(L*128, 64)` | 64 (line) | 64 |
| pick histogram `picks[l][e]` (u32) | `picks = fault + 64` | `RU(L*E*4, 64)` | 64 |
| waited ticks, decode (u64) | `waited = picks + RU(L*E*4,64)` | 64 | 64 |
| waited ticks, wide (u64) | `wide_waited = waited + 64` | 64 | 64 |
| request region of layer l | `rows0 + l*in_stride`, `rows0 = wide_waited + 64` | `in_stride = RU(R*(H+2U)*4, 64)` | 64 |
| partial-sum region of layer l | `out0 + l*out_stride`, `out0 = rows0 + L*in_stride` | `out_stride = RU(R*H*4, 64)` | 64 |
| total | `out0 + L*out_stride` | | |

Worked values (R=64): L=40,E=256,U=8,H=2048: in_stride 528384, out_stride 524288, fault 5120, picks 5184, waited 46144, wide_waited 46208,
rows0 46272, out0 21181632, total 42153152 bytes. L=48,E=512,U=10,H=2560: total 63264960.

**Request region of layer l, for an `n`-row pass (n <= 64), packed with `n`, NOT with `R`:**
`x`: f32 `[n][H]` at +0; `ids`: i32 `[n][U]` at `+n*H*4` (expert id or -1); `weights`: f32 `[n][U]` at `+n*H*4 + n*U*4`.
**Partial-sum region of layer l:** f32 `[n][H]` at +0 (stride H, only the first n rows are meaningful).
The allocation is zero-filled at creation. Counters and the fault word are zero initially.

## 3. Wide mailbox (second allocation, only after `EnableWide(rows)`; `rows` = executor max batch, prefill chunks)
`W = rows`, `S = W*U`, `hot` = hot experts per layer. Sizes: `in_bytes = RU(W*H*2 + S*8, 64)`.
| Region | Offset | Size |
|---|---|---|
| input (per pass of `n` rows) | 0 | `in_bytes`; inside: `x` f16 `[n][H]` at +0 (n*H*2 must be a multiple of 16), `ids` i32 `[n][U]` at `+n*H*2`, `weights` f32 `[n][U]` at `+n*H*2 + n*U*4` |
| output partial sums | `out = in_bytes` | `W*H*4` f32 `[n][H]` (unrounded; H%16==0 keeps the next region aligned) |
| `hot_counts` u32 `[hot]` | `counts = in_bytes + W*H*4` | `RU(hot*4, 64)` |
| helper-private tile ring | `tiles = counts + RU(hot*4,64)` | `4 * tile_cap * 4`, `tile_cap = S/128 + hot + 8`; NOT protocol: only the ROCm helper's host/async-copy staging, a CUDA helper may ignore it |
| total | | `tiles + 4*tile_cap*4` |
Only `in_bytes` is zeroed at creation. The wide route shares the decode mailbox's `requests[l]/answers[l]`, `fault`, `picks`, `wide_waited`.
Example W=1024,U=8,H=2048,hot=197: in 4259840, out 8388608, counts at 12648448, tiles at 12649280, total 12653584.

## 4. Who writes / reads each word
| Word | Writer | Reader |
|---|---|---|
| `requests[l]` | main (Post/PostWide kernel: one release `fetch_add(1)`, system scope, by the last block) ; host resync only | helper (Begin/WaitOnly acquire load), main (WaitAdd/WaitOnly acquire load, reads its own latest value) |
| `answers[l]` | helper (Finish/Answer kernel: release `fetch_add(1)`, system scope) ; host resync only | main (acquire load while spinning), helper (reads it to compute target) |
| `fault` | either device on timeout (CAS 0 -> layer+1, relaxed, system scope; first fault wins); host: `kAbandoned` (0xFFFFFFFF) on Abandon, cleared (0) by CheckFault | both (relaxed load in every spin iteration and in LoadWide/AddPartial) |
| request region (x/ids/w) | main | helper |
| partial region / wide out | helper (plain stores, then fence) | main |
| `picks` | main (`atomicAdd` per picked expert id, every Post and PostWide) | host (NotePass statistics, `GUFO_EXPERT_DECODE_STATS`) |
| `waited`, `wide_waited` | main (`atomicAdd` of wall-clock ticks spent spinning, block 0 / the single thread) | host (statistics) |
| `hot_counts` | host zeroes before each PostWide (host memset, previous layer's tile map already built); main kernel `atomicAdd` per hot pick | host (LaunchWide builds the tile map from it) |

## 5. Counter semantics
- u32, **monotonic**, wrap-around allowed: every comparison is `(int32)(a - b) >= 0`. Initial value 0 for both.
- Exactly one request per (layer, pass) in flight: main Post raises `requests[l]`; helper answers once per request. A request is **pending** iff `requests[l] != answers[l]`
  (`requests - answers > 0`).
- Helper wait (Begin / WaitOnly(helper)): `target = acquire(answers[l]) + 1`; spin until `(int32)(acquire(requests[l]) - target) >= 0`. (Reads `answers` once at the start.)
- Main wait (WaitAdd / WaitOnly(main)): `target = acquire(requests[l])` (the latest, i.e. this pass's Post, which precedes the wait in stream order);
  spin until `(int32)(acquire(answers[l]) - target) >= 0`.
- Counters are never reset by the devices. Only the host resynchronizes them (CheckFault/Abandon): with both devices drained,
  for each layer `if requests != answers: answers = requests`.
- When a wait times out or the fault word is non-zero, the *waiting kernel does not stop the pass*: the helper still runs its kernels on zeroed inputs
  (`x = 0, ids = -1, weights = 0`) and **still raises `answers`** from Finish, so the pass drains; the main skips the `out += partial` add (wide: AddPartial returns when fault != 0).

## 6. Memory ordering
- Producer (Post/PostWide, Finish/Answer): plain stores of the payload; `__threadfence_system()` + block barrier in every block; each block's thread 0 increments an
  on-device arrival counter (`arrived`, plain device memory, 64 B per side, self-reset to 0 by the last block); the **last block** executes `__threadfence()` then the
  **release `fetch_add(+1)` at system scope** on the counter. (Wide AnswerKernel: `__threadfence_system()` then the release add, single thread; its payload reached host memory
  by an in-stream D2H copy earlier in the same stream.)
- Consumer: **acquire load, system scope** on the counter; payload loads happen after it (Begin: block barrier after thread 0 observed the counter).
- Fault, picks, waited: relaxed, system scope.
- Timeout: `wall_clock64()` ticks; `timeout_ticks = timeout_ms * min(main_khz, helper_khz)` with `timeout_ms = 4000` (env `GUFO_EXPERT_TIMEOUT_MS`).
  Spins use `s_sleep(1)` between polls. A CUDA helper must use its own clock for its own spins (`globaltimer`/`clock64` converted), the timeouts do not need to be equal.
- Mailbox memory must be coherent across the two devices: ROCm uses `hipHostMallocCoherent` (fine-grained); the shared mode uses `mmap(MAP_SHARED|MAP_ANONYMOUS)` +
  `hipHostRegister(Mapped|Portable)` + `cudaHostRegister(Mapped|Portable)` of the same pages (device views come from `*HostGetDevicePointer` per device; the pointer values may differ).

## 7. Per-pass sequence
Decode pass of `n` rows (single session decode / batch, n <= 64; n > 8 only for layers whose gate/up are Q4_K):
```
host(helper): Launch(n, lo, hi)  -- first time eager then captured graph, enqueued BEFORE the main pass; helper graph per served layer l in [lo,hi):
   helper: Begin(l)  spin: requests[l] - (answers[l]+1) >= 0   (or timeout -> fault=l+1, zero inputs)
           load x, ids (-> local index via map_helper[e], -1 if not hot or e out of range), weights from request region
           expert kernels (gate/up gated vec, down vec) on hot experts
           Finish(l)  partial[t][c] = sum over hot slots w*expert_out ; fence ; answers[l] += 1 (release)
main (graph): per served layer l (Serves(l,n)):
   Post(l)   copy x/ids/weights into request region; ids_cold = e<0?e : (map[e]>=0 ? -1 : cold[e]); picks[e]++ ; fence ; requests[l] += 1 (release)
   ... main computes the routed experts it holds (ids_cold), shared expert ...
   WaitAdd(l) spin answers[l] - requests[l] >= 0 (timeout -> fault = l+1) ; out[n][H] += partial
host: after the main stream drained: helper Synchronize(); CheckFault()  (resync counters, report fault)  ; NotePass()
```
Wide (prefill) pass, `n` rows <= W, F16 rows, not graph-captured, per layer (executor layers loop):
```
host: PostWide enqueued on main: host-zero hot_counts; kernel copies f16 x, ids, weights; picks[e]++;
      for each pick: local = map[e]; local>=0 -> hot_counts[local]++, ids[i]=-1, weights[i]=0 (in place, main then runs only cold); else ids[i]=cold[e];
      last block: requests[l] += 1 (release)
host: waits until the post completed on the main device (counts valid), then helper.LaunchWide(l, n):
      tile map = 128-row tiles per local expert from hot_counts (value j | t<<16), uploaded to the helper
      helper stream: WaitOnly(helper) [same wait as Begin] ; LoadWide (fault!=0 -> zeros; ids->local, weights zeroed for non-hot);
      expert counts/compaction, routed F16 gate/up GEMM, routed down GEMM, epilogue -> partial f32 ; D2H copy into wide out ;
      Answer: fence_system ; answers[l] += 1 (release)
main: WaitAddWide(l): WaitOnly(main) (spin answers >= requests; adds ticks to wide_waited) ; AddPartial out[n*H] += wide_out unless fault != 0
```
`LaunchWide` is called per layer; the helper's expert kernels need the counts, so the host is in the loop (prefill is not latency critical).

## 8. Failure and abandon
- **Timeout**: a spinning kernel (either side) raises `fault = layer+1` (first wins) and proceeds without data; later spins see `fault != 0` and end at once (no more 4 s waits).
  Host `CheckFault` (after both streams drained): resync counters, read+clear fault; `fault` in 1..L => error `"layer N timed out waiting for the other device"`.
- **Abandon** (main will not post the rest of a launched pass, e.g. cancelled batch): host writes `fault = kAbandoned` (0xFFFFFFFF), synchronizes the helper stream, then `CheckFault`
  (equalize counters, clear fault, **no error**). Consequence: helper graphs that were launched finish quickly on zeroed inputs and raise their answers.
- Main-side kernels never write garbage into `out` when `ok == false`. Helper-side must keep raising `answers` even after a fault (see 5).
- Debug hooks: `GUFO_EXPERT_DEBUG_DROP=N` skips the Nth Launch (tests recovery); `GUFO_EXPERT_TRACE` prints counters.
- Teardown: kShared mode: helper plugin `cudaHostUnregister` first, then `ExpertMailbox::Release()` (hipHostUnregister + munmap); only after all streams of both devices drained.

## 9. What a CUDA helper (`IExpertHelperDevice`) must implement
Begin/Finish equivalents on its own stream/graph, against the mailbox pointers it registered:
1. Begin(l,n): thread 0 spin as in 5 (helper wait), shared-memory `ok`; if ok copy `x` (n*H f32), map ids with its own `map[l][e]` (range check `e < E`), copy weights; else zeros/-1.
2. Expert gate/up/down kernels over `ids_hot` (the existing gated-vec / vec MoE kernels, ported).
3. Finish(l,n): `partial = sum_s w * expert_out` in the exact summation order (slot order s=0..U-1, skipping `ids_hot<0`, fp32), store to the partial region,
   `__threadfence_system()`, last-block release add to `answers[l]` (system scope).
4. Wide: WaitOnly(helper) + LoadWide + routed F16 GEMMs + epilogue + D2H into wide out + Answer (release add after the copy).
5. Host methods: Launch/LaunchWide, CheckFault/Abandon (can reuse `ExpertMailbox::ResolveFault/MarkAbandoned`), Synchronize, NotePass (reads `picks`, `waited`), Rebalance, hot set + `map` upload.
The main-side exchange (Post/WaitAdd/PostWide/WaitAddWide, `ExpertExchange`) is unchanged and already vendor-neutral; build the mailbox with `Mode::kShared`
and register `host()/size()` (and `wide_host()/wide_size()` after `EnableWide`) with `cudaHostRegister(Mapped|Portable)`.
