# Demand-paged KV (Qwen3.8-Flash-Next, ROCm)

By default every session allocates its K, V and pooled-key buffers for the whole
context when it is created. With `--sessions 4 --context 400000` that is
4 x 10 GiB reserved before a single token arrives, so few sessions fit.

Paged KV reserves the *address range* for the full context but maps physical
memory only for the tokens a session actually holds. Several sessions with a
large context limit can then coexist, each using memory in proportion to its
real length. It is **off by default**.

This document covers the Flash-Next ROCm path only. Other models are unchanged.

## Turning it on

```sh
gufo serve llm --model ... --context 400000 --sessions 4 --paged-kv on
```

Every flag has an environment variable (the flag wins):

| Flag | Variable | Default | Meaning |
| --- | --- | --- | --- |
| `--paged-kv on\|off` | `GUFO_PAGED_KV=1` | off | Map KV on demand. Needs ROCm virtual memory support; if the device lacks it the server logs a warning and uses contiguous KV. |
| `--paged-kv-floor-mib N` | `GUFO_PAGED_KV_FLOOR_MIB` | 2048 | A page is refused if it would leave less than this free (`hipMemGetInfo`). Keeps room for scratch and the driver. |
| `--paged-kv-reserve-tokens N` | `GUFO_PAGED_KV_RESERVE_TOKENS` | 32768 | KV tokens each session is charged at admission, instead of the whole context. |
| `--paged-kv-chunk-kib N` | `GUFO_PAGED_KV_CHUNK_KIB` | 2048 | Physical page size, rounded to the device granularity. |
| `--paged-kv-decode-reserve N` | `GUFO_PAGED_KV_DECODE_RESERVE` | 4096 | Tokens of the answer backed when a request starts (capped by its own token limit), all or nothing. `0` backs only the prompt. |
| `--paged-kv-wait-ms N` | `GUFO_PAGED_KV_WAIT_MS` | 30000 | How long a request refused for lack of memory waits before the 503. `0` fails at once. |
| `--paged-kv-deadlock-grace-ms N` | `GUFO_PAGED_KV_DEADLOCK_GRACE_MS` | 3000 | See [Waiting](#waiting-instead-of-failing). |
| `--paged-kv-reclaim on\|off` | `GUFO_PAGED_KV_RECLAIM` | on | Give up idle sessions' memory when KV runs short. |
| `--paged-kv-spill on\|off` | `GUFO_PAGED_KV_SPILL` | on | Save work no checkpoint covers to `--cache-disk` before reclaiming its slot. |
| (variable only) | `GUFO_PAGED_KV_DEBUG` | off | Print every map, refusal and release with the device free MiB to stderr. |

## How it works

Each KV buffer is a `gufo::hip::LazyBuffer`: one `hipMemAddressReserve` of the
full capacity, then `hipMemCreate` + `hipMemMap` of 2 MiB chunks as the
sequence grows. Kernels see one ordinary contiguous pointer, so there is no
block table and no indirection in the attention kernels, and HIP graph capture
is unaffected (addresses never move). Fresh pages are zeroed, because a
contiguous allocation would have been and kernels may read past the last row.
`Session::EnsureKv` is called before every KV write and maps whatever is
missing, with about 1024 rows of slack.

Only KV is paged. The hybrid model's DeltaNet state, the indexer ring and
scratch stay allocated up front: only every fourth layer is attention, so KV is
about 27 KiB per token across the attention layers and the MTP head, about
10.3 GiB at 400k tokens.

**Admission is overcommitted on purpose.** With paging on, the KV part of a
session's claim is limited to `--paged-kv-reserve-tokens`, not the context. A
session that grows past what the device can still back does not crash; see
below.

## When memory runs short

Memory can never be guaranteed with overcommit, so the server degrades in
steps, each of them an ordinary answer and never an out-of-memory crash:

1. **Reclaim.** Idle sessions' live state is dropped, one slot at a time, and
   its pages returned. Victims are ordered like cold slot selection: the least
   recomputable work goes last. A returning conversation restores from its
   checkpoint (1.1 s against 8.8 s cold in the test).
2. **Spill.** If the victim holds work no checkpoint covers (a long generated
   tail), and `--cache-disk` is set, it is captured and written first. With
   `--cache-ram-bytes off` the capture streams straight to disk; with a small
   non-zero RAM budget a capture larger than the budget is refused and the tail
   is lost. Resuming a spilled 14k-token conversation took 0.1 s from RAM and
   0.5 s from disk (9.9 s cold). A conversation with images is never spilled.
3. **Wait.** See below.
4. **503.** A request that still cannot be backed fails with HTTP 503
   `memory_exhausted` (retryable), at the start, before any compute. The
   prompt **and the start of the answer** (up to `--paged-kv-decode-reserve`
   tokens, never more than the request's own limit) are reserved up front, all
   or nothing, including for requests served entirely from the cache. A request
   that starts can therefore finish a typical answer; a shortage is a wait or a
   clean 503 at the start, not an answer cut off in the middle.
5. **Truncate.** Only an answer longer than the reserve can still run out of
   memory while decoding; it then ends with `finish_reason: "length"` and the
   text so far. This is deliberate: waiting mid-stream could leave two growing
   decoders waiting on each other, while ending one of them frees its pages for
   the other.

### Waiting instead of failing

A request refused for lack of memory is not failed at once. It stays admitted
and is retried every 50 ms while the scheduler keeps decoding and prefilling
the others; a finished request's idle slot is reclaimed by the retry. It gets
the 503 only after `--paged-kv-wait-ms`. Cancellation and deadlines still apply
at every retry.

Waiting is only useful while something else can finish. When every admitted
request is waiting (nothing decoding, capturing or prefilling) and that state
holds without a break for `--paged-kv-deadlock-grace-ms`, the *youngest* waiter
is failed with the 503 and releases what it holds so the older ones go on. A
lone request nothing can help fails after the same grace. The grace counts only
unbroken stuck time, so a request that waited behind a long prefill still gets
time for the finished request's checkpoint write before its slot can be
reclaimed.

## Disk spill speed

A disk checkpoint is thousands of payload files. Each used to be written, then
`fsync`ed (a device flush of about 0.9 ms), then renamed, one after another:
2.8 of a 3.1 s spill was fsync. Payloads are now written in batches (256 files
or 128 MiB), one `syncfs` on the cache filesystem makes the batch durable, and
each is then renamed; the directory barrier and manifest ordering are
unchanged. Where `syncfs` is unavailable or fails, each file is fsynced as
before. The same spill went from 3125 ms to 488 ms. `syncfs` flushes everything
dirty on that filesystem, so put `--cache-disk` on a drive that is not busy
with other writes.

## Observing it

`GUFO_PAGED_KV_DEBUG=1` prints every map, refusal and release. Log events
(`[cache]` / `[scheduler]`): `slot_reclaimed`, `slot_reclaim_refused`,
`slot_spill` and `slot_spill_timing` (capture, publish and drain time plus the
queue's per-phase costs), `memory_wait_begin`, `memory_wait_end`,
`memory_wait_timeout`, `memory_wait_deadlock`, `prompt_reservation_failed`,
`decode_stopped_no_memory`.

## Limits

- Flash-Next on ROCm devices with virtual memory management (checked on gfx1151,
  4 KiB granularity). Not tried on other GPUs.
- Tested with paging: MTP, the GPU path, images (output identical to unpaged),
  concurrent requests under forced shortage, a full cache disk, a 40-round soak.
  **Not tested: the NPU two-bank path.**
- Pages are returned by reclaim, not when a slot is merely reset. A reset slot
  can still have rows pinned by a pending checkpoint write, and unmapping a
  pinned page would be a use-after-free; reclaim is safe because it first
  completes the slot's reassignment and preservation.
- The spill runs on the scheduler thread: other sessions' decoding pauses for
  its duration (0.2-0.5 s for a 14k-token conversation).
- A slot reclaimed right after its request finished can lose a disk write that
  was still queued.
- Per-session state that is not KV (120-250 MiB of rollback and checkpoint
  storage) is not returned by reclaim; size `--paged-kv-floor-mib` with it in mind.

## Tests

- `lazy_buffer_test`, `lazy_buffer_floor_test` (GPU): mapping, zeroing,
  contiguity across chunks, trim, create/destroy, the floor.
- `text_generation_scheduler_test` (no GPU): the memory-wait scheduler cases.
- `cache_disk_publication_test`, `cache_streaming_test`: batched sync, fallback
  and the crash matrix in both modes.
- Live, against a real model on a forced shortage (a free-memory floor set to
  the measured free memory minus a headroom): `paged-compare.py` (identical
  output), `paged-reclaim.py` (reclaim and spill), `paged-concurrent.py`
  (simultaneous requests, full disk, soak), `paged-images.py`. Run them on an
  idle machine: a compile or another job changes the free memory the floor was
  calibrated against.
