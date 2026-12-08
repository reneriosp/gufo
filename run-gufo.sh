#!/bin/sh
# run-gufo.sh - launcher for the Gufo text server (Qwen3.8 Flash-Next Q4_K_XL, MTP drafting) in a container.
#
# USAGE
#   run-gufo.sh [--gpu igpu|r9700|LIST|both] [--split experts|layers] [--npu|--no-npu] [--kv-bits 8|16] [--vision-gpu igpu|r9700] [--detach] [--stop] [--help] [PROFILE] [CONTEXT [SESSIONS]]
#
#   --kv-bits 8 (or KV_BITS=8) keeps the K/V cache in 8-bit FP8 E4M3 instead of 16-bit: half the memory and half the
#   bytes attention reads, at some loss of precision. Not with the NPU, a CUDA layer stage or YaRN scaling.
#   The old form `run-gufo.sh [--npu] [context] [sessions]` still works (the context default is unchanged; sessions now default to 3).
#   Every setting is an environment variable with the default shown below; a variable that is unset is simply
#   not passed, so the server's own default applies. 
#   Examples:
#     run-gufo.sh                                  everything on: NPU, preempt-partial, vision, MTP, 131072 context, 3 sessions
#     run-gufo.sh plain 131072 1                   upstream behaviour, nothing paged
#     run-gufo.sh --no-npu                         the same without the NPU (no root needed)
#     run-gufo.sh preempt 256 3                    256 = 256000 tokens; 400 or 400k = 400000                 paged KV + preemption, 3 sessions
#     PREEMPT_MARGIN=10 run-gufo.sh preempt-partial 131072 3
#     THINK=off TEMPERATURE=0 run-gufo.sh
#
# QWEN4  (--model qwen4 or MODEL_FAMILY=qwen4)
#   Qwen4-35B-A3B from QWEN4_DIR (default ~/Desktop/gufo/models/qwen4-unsloth: UD-Q4_K_XL/, MTP/, mmproj-BF16.gguf, engram/).
#   The server reads one folder, so the preset hard-links the files it needs into QWEN4_RUN_DIR (default ~/qwen4-run; no
#   copy, same filesystem needed) and serves from there: the trunk shards of QWEN4_QUANT (default UD-Q4_K_XL), the MTP
#   sidecar, and the vision projector (MMPROJ=off drops it). Defaults: MTP, no NPU (its programs are built for 2560-wide
#   models), served name "Qwen4 35B A3B", container name gufo-qwen4-<gpu>, port 8082 (iGPU) or 8083 (R9700), so it never
#   replaces the Flash-Next server (gufo-port, 8080) or gufo-r9700 (8081).
#   ENGRAM=bf16|q8_0|iq4_nl|<file>  swap the n-gram table (GUFO_ENGRAM, "--engram"): BF16 is lossless (41 GB, read from disk);
#                   only single-file tables are read (BF16 is; the others need set_split.py stamping first).
#     run-gufo.sh --model qwen4 --gpu igpu --no-npu --detach 32768 1
#     ENGRAM=bf16 run-gufo.sh --model qwen4 --gpu r9700 --detach 32768 1
#
# GPU SELECTION  (--gpu or GPU=; default igpu)
#   igpu    the Ryzen AI Max+ 395's Radeon 8060S (gfx1151, unified memory). The NPU may be used. Port 8080.
#   r9700   the Radeon AI PRO R9700 (gfx1201, 32 GiB VRAM, OCuLink). Own container name (gufo-r9700), port 8081,
#           disk-cache directory and no NPU. A model larger than its VRAM falls back to managed (host) memory.
#   both    start both servers at once, one per card (a model is never shared between two servers' memory:
#           two copies of the 104 GiB Flash-Next do not fit in RAM). The iGPU server uses the usual settings;
#           the R9700 server takes R9700_MODEL (required), R9700_MODEL_DIR (default MODEL_DIR), R9700_SPECULATIVE
#           (default off), R9700_PROFILE, R9700_MTP_MODEL, R9700_MMPROJ (default off), R9700_CONTEXT, R9700_SESSIONS,
#           R9700_PORT (8081). --stop with --gpu both stops both. Example, Flash-Next on the iGPU + the 27B on the R9700:
#             R9700_MODEL_DIR=<dir of the 27B> R9700_MODEL=Qwen3.8-27B-UD-Q4_K_M.gguf run-gufo.sh --gpu both --no-npu --detach
#   split   ONE Flash-Next server on both cards (layer split): the first layers and the embedding on the iGPU, the last
#           layers, the output head and the MTP block on the R9700 (about a quarter of the model fits its 32 GiB), the
#           residual rows handed over once per pass through pinned host memory. Decode is 19-30% faster than the iGPU
#           alone [measured], prefill level. The iGPU server's name and port; profile plain, 1 session, no NPU. The
#           RAM prefix cache works (state of both halves is captured and restored); more sessions (-j) decode as one batch, and a decode batch beside a prefill uses its own R9700 executor
#           after the other. Not available: NPU, paged KV, preemption, disk cache, prefill checkpoints.
#           Prefill chunks are 16384 rows (SPLIT_PREFILL_CHUNK) run as passes of 4224 whose halves overlap.
#           SPLIT_LAYER=N (first layer on the R9700), SPLIT_RESERVE_MIB (R9700 memory kept free, default 6400 plus the
#           sessions' K/V), SPLIT_BACK_MIB (cap on the R9700's layer weights), SPLIT_PROFILE=1 (time of each half),
#           DEBUG_LAYER_ERRORS=1, CONTAINER_ENV="A=1 B=2" (extra server environment).
#   expert  ONE Flash-Next server on both cards, split by EXPERT instead of by layer: the whole model stays on the iGPU
#           (so the NPU, paged KV, preemption and the disk cache keep working) and the R9700 holds a copy of each layer's
#           hottest routed experts (about 190 of 512 per layer in 32 GiB). In decode-sized passes (up to 8 rows) the
#           iGPU hands each layer's input rows and routing to the R9700 through pinned memory, computes the other
#           experts itself, and adds the R9700's weighted sums; spin-wait kernels inside the graphs do the handshake
#           (4 s timeout, then the pass fails). Prefill and batched multi-session decode run on the iGPU alone.
#           EXPERT_FREE=1 leaves the hot experts out of the iGPU's upload altogether (about 27 GiB of RAM back; the R9700
#           then holds the only copy and prefill goes through it too; layers the helper cannot serve completely keep theirs).
#           An alternative to `split`, not combined with it. EXPERT_COUNT=N (hot experts per layer, default: what fits),
#           EXPERT_RESERVE_MIB (R9700 memory kept free: default 0, the helper counts its own memory exactly; 4096 on an integrated GPU), EXPERT_HOT=<file> (routing histogram ranking the
#           experts; default tools/expert-hot/qwen38-flash-next.txt: decode picks over 46 varied prompts, thinking on and off), EXPERT_DECODE_STATS=<file> (the server rewrites it
#           with how often each expert was picked in decode passes: the same format, to use as EXPERT_HOT; its log
#           line "[expert-split] ... hot experts took N% of decode picks" shows how well the hot sets fit the workload).
#   --gpu LIST --split experts|layers   (EXPERIMENTAL when it includes cuda) several GPUs, comma separated from igpu, r9700, cuda; --split is required:
#           --split experts   Flash-Next: the iGPU (else the R9700) runs the whole model; every other listed GPU holds copies of the hottest experts:
#                             igpu,r9700 (= the old `expert`) | igpu,cuda | igpu,r9700,cuda (a chain on disjoint hot sets) | r9700,cuda (no iGPU: slow,
#                             the model streams from host RAM). Hot sets: EXPERT_COUNT, EXPERT_RESERVE_MIB, EXPERT_HOT, EXPERT_DECODE_STATS for the R9700;
#                             EXPERT_CUDA_COUNT / EXPERT_CUDA_RESERVE_MIB (GUFO_EXPERT_CUDA_*) for the NVIDIA card; EXPERT_FREE=1 works with any of these (each helper then holds the only copy of its experts); GUFO_EXPERT_ADAPT is
#                             refused with a CUDA helper.
#           --split layers    each GPU runs different layers: Flash-Next igpu,r9700 (= the old `split`); Qwen4 (--model qwen4) r9700,cuda = the R9700 holds the
#                             first and the last layers, the NVIDIA card a range in between (GUFO_CUDA_STAGE=auto|a:b: the largest range that fits the card,
#                             less GUFO_CUDA_STAGE_RESERVE_MIB (default 64); CUDA_STAGE_LAYERS=a:b picks it yourself, a >= 2, b < 40); container gufo-qwen4-r9700, port 8083.
#           A single GPU needs no --split: --gpu igpu, --gpu r9700. For the NVIDIA card the launcher passes the /dev/nvidia* nodes, a read-only bind of the
#           host's libcuda (LIBCUDA=<file> overrides the lookup), GUFO_CUDA_DEVICE=<PCI address from nvidia-smi> (CUDA_PCI=<address> picks the card) and
#           CUDA_DEVICE_ORDER=PCI_BUS_ID, and refuses when nvidia-smi or the card is missing or it has under 1 GiB free. The plugin libgufo_cuda.so must sit
#           next to the gufo binary (a GUFO_ENABLE_CUDA=ON build puts it there). See docs/internal/cuda-backend-plan.md.
#   DRY_RUN=1 (any mode) prints the final `podman run` command, one argument per line, and exits without running anything.
#   The HIP device of each card is looked up by its KFD gfx_target_version (gfx1151 = 110501, gfx1201 = 120001),
#   never by position, because adding a card renumbers the others.
#
# PROFILES  (name as an argument, or PROFILE=...)
#   plain            Upstream behaviour: every session allocates its whole context up front.
#   paged            Same as plain: the session state is demand-mapped and shared when the sessions do not all fit.
#   preempt          + preemption: a waiting request may suspend a running one (whole session saved to the disk
#                    cache, restored later). Uses CACHE_DISK_DIR and turns the RAM cache off (see CACHE_RAM).
#   preempt-partial  [DEFAULT] everything on. + partial swap: only the tail KV pages the waiter needs go to disk and the victim keeps its
#                    slot (measured: 53 ms out / 71 ms in for 136 MB; whole suspend 190 / 183 ms for 247 MB).
#   preempt and preempt-partial need this fork's build (branch `preempt`).
#
# NPU  (on by default when /dev/accel/accel0 exists; --no-npu turns it off)
#   Dense prefill work is offloaded to the XDNA2 NPU. The same binary as everything else (the build has
#   GUFO_ENABLE_NPU=ON), so the NPU works together with paged KV, preemption and vision.
#   While the server runs the fabric clock is held and the NPU kept awake; both are restored on stop/exit.
#   NPU_PMODE (default turbo; empty = leave it) sets the NPU power mode before the server starts: the driver only accepts
#   turbo while no NPU context is open, so a running server of the same NAME is removed first. Root only.
#   That needs root: via pkexec when you run it, or directly when this script is started as root.
#   Passes /dev/accel/accel0 and GUFO_NPU_DIR=/npu GUFO_NPU_WHOLE=1 GUFO_TWO_BANK=1 GUFO_PREFILL_CHUNK=<16384,
#   or 8192 when CONTEXT x SESSIONS > 524288: two-bank prefill needs a bigger scratch footprint and the load fails
#   otherwise>. With --detach the clock stays held until `run-gufo.sh --stop`.
#   --npu        require the NPU (error if the device is missing); --no-npu  GPU only, no root needed
#   NPU_DIR      tree with tools/npu (fabric-clock.sh, NPU kernels)        default: the directory of this script
#   NPU_PCI      NPU PCI address (power control)                           default: found by device id 1022:17f0
#                (bus numbers move when a card is added; 0000:68:00.1 became the R9700's audio device)
#
# CONTAINER / PATHS
#   MODEL_DIR    GGUF directory, mounted read-only at /models. The model is never copied.
#                required, no default
#   MODEL        file in MODEL_DIR            default Qwen3.8-Flash-Next-UD-Q4_K_XL-00001-of-00004.gguf
#   MMPROJ       vision sidecar in MODEL_DIR                   default mmproj-BF16.gguf when that file exists; MMPROJ=off disables
#   GUFO_BUILD   directory with the `gufo` binary (mounted read-only at /g); NPU-enabled
#                default <this script's directory>/build/base
#   IMAGE        container image                                          default localhost/gufo-fork-build
#   NAME         container name; only this exact name is ever replaced or stopped    default gufo-port
#   PORT         host port, bound to 127.0.0.1 only                       default 8080
#   LORA         abliteration LoRA (a rank-1 GGUF adapter, see src/models/qwen38_flash_next/abliteration.hpp), mounted read-only; the
#                server checks it against the model at load and refuses one it cannot apply exactly. Default: none.
#   LORA_SCALE   strength of the removal, 1 = complete (default 1); below 1 removes only that fraction of the direction
#   GPU_DEVICE   HIP device index to use (default: detected from KFD for the --gpu choice); "all" leaves HIP's own order
#   VISION_GPU   (or --vision-gpu) igpu = with --gpu r9700, run the encoder on the iGPU, leaving the R9700 to the model
#                and its K/V. r9700 = with --gpu igpu, run the image (vision) encoder on the R9700 while the language model stays on
#                the iGPU: one server using both cards. Default same (the encoder shares the model's card).
#   RUN_AS       account owning the rootless podman storage; started as root the script re-runs as this user
#                                                                          default user
#
# MODEL / CONTEXT
#   CONTEXT      context tokens per session; 0 = model native (262144). A number below 1000 or with a k suffix is
#                thousands: 400 or 400k = 400000, 128 = 128000 (131072 and other full counts are used as given). Above 262144 --enable-yarn is added
#                (a session stays native until it holds more than 262144 tokens)           default 131072
#   SESSIONS     preallocated GPU sessions = requests decoding at once (-j). Each is claimed at startup for its non-KV
#                state, the paged KV reserve and (with vision) the image reserve, ~1.5-2 GiB at 400k paged (~5 GiB before
#                the image reserve was capped); real use is ~250 MiB until it fills. Plain: all KV up front                  default 3
#   SERVED_NAME  model id in the API (clients must use it)  default "Qwen3.8 Flash Next <context>", e.g.
#                "Qwen3.8 Flash Next 128k" for 131072, "... 400k" for 400000, "... 400" for 400 tokens
#
# SPECULATIVE DECODING
#   SPECULATIVE  mtp | dspark | dflash2 | off                                               default mtp
#   MTP_MODEL    MTP draft sidecar in MODEL_DIR    default mtp-Qwen3.8-Flash-Next-shared-Q8_0.gguf
#   DFLASH_MODEL / DSPARK_MODEL   draft GGUF (in MODEL_DIR) for dflash2 / dspark
#   DRAFT_TOKENS max draft tokens per step (server default 7)    MIN_DRAFT_TOKENS adaptive floor (default 1)
#   DRAFT_POLICY dflash2 block length: fixed | adaptive (default adaptive)
#
# SAMPLING DEFAULTS  (used when a request sets nothing; unset = model preset)
#   MAX_TOKENS  TEMPERATURE (0 = greedy)  TOP_K  TOP_P  MIN_P  MIN_KEEP  SEED  REPEAT_PENALTY  REPEAT_LAST_N
#   FREQUENCY_PENALTY  PRESENCE_PENALTY
#
# REASONING DEFAULTS
#   THINK on|off|auto     REASONING_EFFORT auto|minimal|low|medium|high|xhigh|max
#   PRESERVE_THINKING on|off|auto (replay prior reasoning)
#   REASONING_BUDGET tokens before </think> is forced: -1 unlimited, 0 none (server default -1)
#
# SCHEDULING / LIMITS
#   PREFILL_CHUNK prompt tokens between decode rounds (server default 512). With the NPU the chunk comes from
#                 GUFO_PREFILL_CHUNK; do not set this.
#   MAX_PENDING (16)  MAX_PENDING_PER_CLIENT  REQUEST_TIMEOUT_MS (0 = off)  STALL_TIMEOUT_MS (0 = off, else
#   >= 60000; exits as device_lost when nothing progresses)  MAX_OUTPUT_BYTES (1048576)
#   MAX_BUFFERED_OUTPUT_BYTES (65536)  MAX_BUFFERED_OUTPUT_TOTAL (262144)  MAX_CONNECTIONS (16)
#   MAX_REQUEST_BYTES (8388608)
#
# CONTINUATION CACHE  (keeps finished or suspended work so a repeated prefix is not recomputed)
#   CACHE_RAM    --cache-ram-bytes: bytes, 0 = auto (half of free RAM, max 32 GiB) or `off`.
#                default 2147483648; `off` for the preempt profiles (RAM checkpoints compete with the GPU's
#                unified memory and distort the free-memory floor)
#   CACHE_DISK_DIR  --cache-disk directory, restart-safe, owned by ONE process. Preempt profiles default to
#                <this script's directory>/cache/gufo-paged (suspended states and partial-swap files go in <dir>/swap).
#                Other profiles use no disk cache unless you set this.
#   CACHE_DISK_BYTES  disk-cache budget (server default 8 GiB; launcher default 200 GiB). Size it above the largest KV you expect
#                to suspend.
#   CACHE_DISK_BACKING_MIB  pinned RAM that disk captures copy through (default 512). A conversation larger than this cannot be saved to the
#                        disk cache at all (idle spill, cold preserve, preemption): ~29 KB per token, 4096 MiB holds ~140k tokens
#   CACHE_DISK_STAGING_BYTES  pinned transfer buffer (server default 1 MiB)
#   VISION_CACHE_RAM_BYTES (default 1073741824, 0 = off)   VISION_CACHE_DISK_BYTES (needs a disk cache)
#
# SHARED SESSION STATE  (the server's --paged-kv-* flags; K/V is demand-mapped and shared by the sessions that do not all
# fit at full context, a request waits for state, idle sessions give it back: upstream's session-state model)
#   ADMISSION_MARGIN_MIB RAM the iGPU leaves out of the session state capacity                              default 4096
#   STATE_CAP_MIB        ceiling on the state of all sessions together; beyond it they share and spill to disk   default none
#   PAGED_HOST_MARGIN_MIB host RAM the state pool keeps beyond its background floor before it makes pages  default 4096
#   PRESSURE_RELEASE_MIB when host RAM available falls below this, the longest-idle conversation is saved to the disk cache and
#                        released, even while the server is busy (needs IDLE_SPILL_S)          default 12288, 0 = off
#   PAGED_SPILL          on|off  save uncheckpointed work to the disk cache before reclaiming a slot    default on
#                        (what the old PAGED_FLOOR_MIB, PAGED_POOL_MIB, PAGED_RESERVE_TOKENS, PAGED_CHUNK_KIB, PAGED_DECODE_RESERVE,
#                        PAGED_WAIT_MS, PAGED_DEADLOCK_MS and PAGED_RECLAIM set is upstream's now: its page floor, request
#                        claims (prompt plus 8192 tokens), waiting until the request deadline, and reclaim; they are ignored)
#   PREFILL_LAYER_GROUPS  layer groups a prefill pass is split into, with a decode round after each (Flash-Next; default 8, max 48).
#                        More groups let decoders run more often during a long prefill and cost a little prefill speed.
#   YIELD_DECODE_ROUNDS   decode steps per session at each layer-group boundary of a prefill pass (default 8, max 16). The GPU work
#                        is fixed: more rounds make streaming answers faster and a cold prompt's first token later
#                        (4 streams beside a cold 103k prompt: 1 round = 7.7 tok/s each and 88 s; 8 rounds = 15 tok/s and 108 s).
#   PREFILL_SERIAL       1 = run prefills one at a time (the oldest finishes before the next starts) instead of
#                        rotating one pass each. A long prompt then finishes sooner and a client timeout is less
#                        likely to cancel all of them; a request that arrives later waits behind it. Default 0.
#   IDLE_SPILL_S         seconds. When the server is idle and a conversation (8192+ tokens) has been unused
#                        this long, its KV is written to the disk cache and its device memory released; the
#                        next turn restores it from disk (a few to ~15 s) instead of recomputing (minutes).
#                        One slot per 5 s wake-up, only while nothing is running. Setting it turns paged KV
#                        on, forces CACHE_RAM=off (a RAM copy frees nothing on unified memory), uses the
#                        disk cache (preempt default dir) and the disk cache defaults to 200 GiB unless CACHE_DISK_BYTES is set.
#                        300 = 5 minutes.                                                                 default off
#
# PREEMPTION  (preempt profiles). Requests are classed by tokens to reserve (prompt + answer budget). A waiter
#   gains priority as it waits and may suspend a running request only if it outranks it by more than the margin,
#   the victim is not immune, rate/space/wear limits allow, and the swap costs under half the wait it saves.
#   PREEMPT_PARTIAL on|off        partial swap (the preempt-partial profile sets on)                   default off
#   PREEMPT_PARTIAL_MAX_SHARE     a partial swap taking more than this share of the victim's KV becomes a
#                                 whole-session suspend (0-1)                                          default 0.8
#   PREEMPT_SMALL_TOKENS 16384    "small" below this      PREEMPT_MEDIUM_TOKENS 98304   "medium" below, else "big"
#   PREEMPT_SMALL_AFTER_MS 2000   a small waiter must have waited this long    PREEMPT_AFTER_MS 8000   others
#   PREEMPT_AGING_MS 2000         waiting time worth one priority point
#   PREEMPT_MARGIN 30             waiter must outrank the victim by more than this (stops ping-pong)
#   PREEMPT_MAX_PER_SESSION 2     most times one request may be preempted
#   PREEMPT_MAX_PAUSED_S 90       most seconds one request may spend suspended in total
#   PREEMPT_IMMUNE_GRACE_MS 30000 a restored request is safe this long    PREEMPT_FINISH_SOON_MS 10000  never
#                                 preempt a request about to finish
#   PREEMPT_MAX_PER_MIN 6         preemptions per minute server-wide      PREEMPT_MAX_VICTIMS 2   per waiter
#   PREEMPT_WAIT_SMALL_MS 120000  PREEMPT_WAIT_MEDIUM_MS 600000  PREEMPT_WAIT_BIG_MS 3600000   memory-wait limits
#                                 per class (big also caps time spent suspended); then a retryable 503
#   PREEMPT_MAX_SPILL_GIB         space suspended states may use; 0 disables preemption      default unlimited
#   PREEMPT_MAX_WRITE_GIB_PER_DAY SSD wear budget per 24 h (resets on restart)               default unlimited
#   PREEMPT_ASSUMED_GIBPS 0.5     storage speed assumed until measured (learned afterwards)
#
# LOGGING
#   LOG_LEVEL error|warn|info|debug (info)   LOG_PROGRESS 1 = live prefill/decode progress   VERBOSE 1 = debug
#   TRACE_FILE   append request/response bodies to this file (holds client content!)
#   Log events: [scheduler] preempt_begin restore_end swap_out swap_in memory_wait_begin memory_wait_end.
#   /metrics: gufo_preemptions_total gufo_preempt_restores_total gufo_preempted_requests
#   gufo_preempt_written_bytes_total gufo_preempt_storage_gibps gufo_preempt_partial_total.
#   Streaming clients waiting for memory receive `: queued: waiting for device memory position=N eta_s=S`.
#
# ANYTHING ELSE
#   SERVER_ARGS  appended verbatim to `gufo serve` before `llm` (server-level options)
#   PODMAN_ARGS  extra `podman run` options (a profiler output mount, for example)
#   RUN_PREFIX   words placed before /g/gufo in the container (`rocprofv3 --kernel-trace -- `, with IMAGE=...:prof)
#   EXTRA_ARGS   appended verbatim to `gufo serve llm ...` (any option not listed above)
#
# SAFETY
#   Listens on 127.0.0.1 only. Replaces only the container named $NAME; if another container holds the port it
#   is reported and left alone. Warns when the GPU is already busy (two servers will not both fit the model).
set -u

DETACH=0; STOP=0; NPU=auto; NUMS=0; GPU=${GPU:-igpu}
while [ $# -gt 0 ]; do
  case "$1" in
    --gpu) shift; GPU=${1:-} ;;
    --gpu=*) GPU=${1#--gpu=} ;;
    --split) shift; SPLIT_KIND=${1:-} ;;
    --split=*) SPLIT_KIND=${1#--split=} ;;
    --model) shift; MODEL_FAMILY=${1:-} ;;
    --model=*) MODEL_FAMILY=${1#--model=} ;;
    --detach|-d) DETACH=1 ;;
    --stop) STOP=1 ;;
    --npu) NPU=1 ;;
    --no-npu) NPU=0 ;;
    --vision-gpu) shift; VISION_GPU=${1:-} ;;
    --vision-gpu=*) VISION_GPU=${1#--vision-gpu=} ;;
    --kv-bits) shift; KV_BITS=${1:-} ;;
    --kv-bits=*) KV_BITS=${1#--kv-bits=} ;;
    -h|--help) sed -n '2,/^set -u/p' "$0" | sed '$d' | sed 's/^# \{0,1\}//'; exit 0 ;;
    plain|paged|preempt|preempt-partial) PROFILE=$1 ;;
    [0-9]*) NUMS=$((NUMS + 1))
            [ $NUMS = 1 ] && CONTEXT=$1
            [ $NUMS = 2 ] && SESSIONS=$1
            [ $NUMS -gt 2 ] && { echo "too many numbers (see --help)" >&2; exit 2; } ;;
    *) echo "unknown argument: $1 (see --help)" >&2; exit 2 ;;
  esac
  shift
done

# --gpu takes ONE GPU or a LIST of the GPUs to use (comma separated: igpu, r9700, cuda). With two or more GPUs, --split says how they share the model:
#   --split experts   one GPU (the iGPU if listed, else the R9700) runs the whole model, the others hold copies of the hottest experts   (Flash-Next)
#   --split layers    each GPU runs different layers: igpu,r9700 = first layers on the iGPU, the last on the R9700 (Flash-Next);
#                     r9700,cuda = the R9700 plus a CUDA layer stage in the middle (Qwen4)
# The old single values (igpu, r9700, both, split, expert) keep their meaning (split = igpu,r9700 --split layers; expert = igpu,r9700 --split experts).
# CUDA_MODE is the internal result (exported so the re-run as RUN_AS keeps it; that re-run passes the already resolved GPU).
CUDA_MODE=${CUDA_MODE:-}
SPLIT_KIND=${SPLIT_KIND:-}
case "${VISION_GPU:-same}" in same|igpu|r9700) ;; *) echo "bad --vision-gpu: '$VISION_GPU' (igpu, r9700 or same)" >&2; exit 2 ;; esac
case "${KV_BITS:-16}" in 8|16) ;; *) echo "bad --kv-bits: '$KV_BITS' (8 or 16)" >&2; exit 2 ;; esac
case "$SPLIT_KIND" in ''|layers|experts) ;; *) echo "bad --split: '$SPLIT_KIND' (experts or layers)" >&2; exit 2 ;; esac
case "$GPU" in
  *,*|cuda)
    g_igpu=0; g_r9700=0; g_cuda=0; g_n=0
    for g in $(printf '%s' "$GPU" | tr ',' ' '); do
      case "$g" in
        igpu) [ $g_igpu = 1 ] && { echo "--gpu: igpu listed twice" >&2; exit 2; }; g_igpu=1 ;;
        r9700) [ $g_r9700 = 1 ] && { echo "--gpu: r9700 listed twice" >&2; exit 2; }; g_r9700=1 ;;
        cuda) [ $g_cuda = 1 ] && { echo "--gpu: cuda listed twice" >&2; exit 2; }; g_cuda=1 ;;
        *) echo "bad --gpu entry: '$g' (igpu, r9700 or cuda; both, split and expert are single legacy values)" >&2; exit 2 ;;
      esac
      g_n=$((g_n + 1))
    done
    [ $g_n -lt 2 ] && { echo "--gpu cuda: the NVIDIA card needs another GPU that holds (part of) the model: --gpu igpu,cuda --split experts (Flash-Next) or --model qwen4 --gpu r9700,cuda --split layers" >&2; exit 2; }
    [ -z "$SPLIT_KIND" ] && { echo "--gpu $GPU: say how the GPUs share the model: --split experts or --split layers" >&2; exit 2; }
    if [ "${MODEL_FAMILY:-}" = qwen4 ]; then
      if [ $g_igpu = 0 ] && [ $g_r9700 = 1 ] && [ $g_cuda = 1 ] && [ "$SPLIT_KIND" = layers ]; then GPU=r9700; CUDA_MODE=r9700+cuda    # CUDA layer stage next to the R9700
      else echo "--model qwen4 supports only --gpu r9700,cuda --split layers for several GPUs (a CUDA layer stage; the iGPU and expert helpers are not used by Qwen4)" >&2; exit 2; fi
    elif [ "$SPLIT_KIND" = layers ]; then
      if [ $g_igpu = 1 ] && [ $g_r9700 = 1 ] && [ $g_cuda = 0 ]; then GPU=split
      else echo "--split layers for Flash-Next is --gpu igpu,r9700 (the CUDA layer stage is for --model qwen4)" >&2; exit 2; fi
    else
      [ $g_cuda = 0 ] && [ $g_igpu = 1 ] && [ $g_r9700 = 1 ] && GPU=expert
      if [ $g_cuda = 1 ]; then
        if [ $g_igpu = 1 ] && [ $g_r9700 = 1 ]; then GPU=expert; CUDA_MODE=expert+cuda      # iGPU + R9700 experts + CUDA experts, a chain
        elif [ $g_igpu = 1 ]; then GPU=igpu; CUDA_MODE=expert-cuda                           # iGPU + CUDA experts
        else GPU=r9700; CUDA_MODE=expert-cuda; fi                                            # R9700 holds the model, CUDA experts (no iGPU)
      fi
    fi ;;
  *) [ -n "$SPLIT_KIND" ] && case "$GPU" in igpu|r9700|both) { echo "--split needs two or more GPUs in --gpu (e.g. --gpu igpu,r9700 --split experts)" >&2; exit 2; } ;; esac ;;
esac
case "$GPU" in igpu|r9700|both|split|expert) ;; *) echo "bad --gpu: '$GPU' (igpu, r9700, cuda, a comma list of them with --split, or the legacy modes both, split, expert)" >&2; exit 2 ;; esac
export CUDA_MODE
case "$CUDA_MODE" in expert-cuda|expert+cuda) [ "${MODEL_FAMILY:-}" = qwen4 ] && { echo "NVIDIA GPU ($CUDA_MODE): the CUDA expert helper is for Flash-Next only (Qwen4 uses r9700,cuda = a layer stage)" >&2; exit 2; } ;; esac
# DRY_RUN=1: no NPU power handling and no root re-run, the command is only printed (see below)
[ -n "${DRY_RUN:-}" ] && NPU_POWER_DONE=${NPU_POWER_DONE:-1}
APP_DIR_FOR_QWEN4=$(dirname "$(readlink -f "$0")")

# --model qwen4: one preset for the Qwen4-35B-A3B files (see QWEN4 above). Idempotent: the `both` mode re-runs this script.
MODEL_FAMILY=${MODEL_FAMILY:-}
case "$MODEL_FAMILY" in
  ""|flash-next) ;;
  qwen4)
    QWEN4_DIR=${QWEN4_DIR:-$HOME/Desktop/gufo/models/qwen4-unsloth}
    QWEN4_QUANT=${QWEN4_QUANT:-UD-Q4_K_XL}
    QWEN4_RUN_DIR=${QWEN4_RUN_DIR:-$HOME/qwen4-run}
    [ -d "$QWEN4_DIR/$QWEN4_QUANT" ] || { echo "--model qwen4: no $QWEN4_DIR/$QWEN4_QUANT (set QWEN4_DIR / QWEN4_QUANT)" >&2; exit 1; }
    mkdir -p "$QWEN4_RUN_DIR" || exit 1
    link_in() { # file -> QWEN4_RUN_DIR (hard link; a bind mount cannot follow a symlink out of the folder)
      [ -e "$QWEN4_RUN_DIR/${2:-$(basename "$1")}" ] && return 0
      ln "$1" "$QWEN4_RUN_DIR/${2:-$(basename "$1")}" 2>/dev/null || { echo "--model qwen4: cannot hard-link $1 into $QWEN4_RUN_DIR (same filesystem needed)" >&2; exit 1; }
    }
    for f in "$QWEN4_DIR/$QWEN4_QUANT"/Qwen4-35B-A3B-"$QWEN4_QUANT"-0000*-of-*.gguf; do
      [ -e "$f" ] || { echo "--model qwen4: no trunk shards for $QWEN4_QUANT in $QWEN4_DIR/$QWEN4_QUANT" >&2; exit 1; }
      link_in "$f"
    done
    MODEL=${MODEL:-$(basename "$(ls "$QWEN4_DIR/$QWEN4_QUANT"/Qwen4-35B-A3B-"$QWEN4_QUANT"-00001-of-*.gguf | head -1)")}
    if [ "${SPECULATIVE:-mtp}" = mtp ]; then
      mtp=$QWEN4_DIR/MTP/mtp-Qwen4-35B-A3B-Q8_0.gguf
      [ -e "$mtp" ] || { echo "--model qwen4: no MTP sidecar at $mtp (SPECULATIVE=off to run without)" >&2; exit 1; }
      link_in "$mtp"; MTP_MODEL=${MTP_MODEL:-mtp-Qwen4-35B-A3B-Q8_0.gguf}
    fi
    if [ "${MMPROJ:-}" != off ] && [ -e "$QWEN4_DIR/mmproj-BF16.gguf" ]; then link_in "$QWEN4_DIR/mmproj-BF16.gguf"; MMPROJ=${MMPROJ:-mmproj-BF16.gguf}; else MMPROJ=off; fi
    if [ -n "${ENGRAM:-}" ]; then
      case "$ENGRAM" in
        bf16|q8_0|iq4_nl|q5_1) kw=$(echo "$ENGRAM" | tr a-z A-Z); eng=$QWEN4_DIR/engram/Qwen4-35B-A3B-engram-$kw.gguf_file ;;
        *) eng=$ENGRAM ;;
      esac
      [ -e "$eng" ] || { echo "ENGRAM: no such table: $eng" >&2; exit 1; }
      link_in "$eng" engram.gguf
      CONTAINER_ENV="${CONTAINER_ENV:-} GUFO_ENGRAM=/models/engram.gguf"
    fi
    MODEL_DIR=$QWEN4_RUN_DIR
    SERVED_NAME=${SERVED_NAME:-Qwen4 35B A3B}
    if [ "$NPU" = 1 ]; then echo "--model qwen4: the NPU programs are built for 2560-wide models; running without it" >&2; fi
    NPU=0
    case "$GPU" in
      igpu) : "${NAME:=gufo-qwen4-igpu}" "${PORT:=8082}" ;;
      r9700) : "${NAME:=gufo-qwen4-r9700}" "${PORT:=8083}" ;;
      *) echo "--model qwen4: use --gpu igpu or r9700 (the layer and expert splits are not supported for it)" >&2; exit 2 ;;
    esac
    if [ -n "${PROFILE:-}" ] && [ "$PROFILE" != plain ]; then CACHE_DISK_DIR=${CACHE_DISK_DIR:-$APP_DIR_FOR_QWEN4/cache/gufo-qwen4-$GPU}; fi
    ;;
  *) echo "bad --model: '$MODEL_FAMILY' (qwen4)" >&2; exit 2 ;;
esac
# --gpu expert: the iGPU's server with the R9700 computing each layer's hottest routed experts (see GPU SELECTION).
EXPERT_GPU=${EXPERT_GPU-}
if [ "$GPU" = expert ]; then GPU=igpu; EXPERT_GPU=r9700; fi
[ -n "$EXPERT_GPU" ] && [ "$EXPERT_GPU" != r9700 ] && { echo "bad EXPERT_GPU: $EXPERT_GPU (r9700)" >&2; exit 2; }
[ -n "$EXPERT_GPU" ] && [ -n "${SPLIT_GPU:-}" ] && { echo "the expert split and the layer split are alternatives" >&2; exit 2; }
# --gpu split: ONE Flash-Next server whose layers are split over both cards (see GPU SELECTION). It is the iGPU's
# server (name, port, container) with the last layers, the output head and the MTP block on the R9700.
SPLIT_GPU=${SPLIT_GPU-}
if [ "$GPU" = split ]; then GPU=igpu; SPLIT_GPU=r9700; fi
[ -n "$SPLIT_GPU" ] && [ "$SPLIT_GPU" != r9700 ] && { echo "bad SPLIT_GPU: $SPLIT_GPU (r9700)" >&2; exit 2; }
export GPU SPLIT_GPU EXPERT_GPU
# The device id never changes, the bus number does.
find_npu_pci() {
  for d in /sys/bus/pci/devices/*; do
    [ "$(cat "$d/vendor" 2>/dev/null)" = 0x1022 ] && [ "$(cat "$d/device" 2>/dev/null)" = 0x17f0 ] && { basename "$d"; return 0; }
  done
  return 1
}
APP_DIR=$(dirname "$(readlink -f "$0")")   # the checkout this script lives in; default build and cache paths hang off it
NPU_DIR=${NPU_DIR:-$APP_DIR}
NPU_PCI=${NPU_PCI:-$(find_npu_pci || echo 0000:6a:00.1)}
# --gpu both: one server per card, each by this same script (settings of the second come from R9700_*).
if [ "$GPU" = both ]; then
  self=$(readlink -f "$0")
  [ -n "${R9700_MODEL:-}" ] || [ $STOP = 1 ] || { echo "--gpu both needs R9700_MODEL (a GGUF in MODEL_DIR that fits the R9700's 32 GiB; two copies of Flash-Next do not fit in RAM)" >&2; exit 2; }
  pass=""; [ $DETACH = 1 ] && pass="--detach"; [ $STOP = 1 ] && pass="$pass --stop"
  # shellcheck disable=SC2086
  GPU=igpu NAME=${NAME:-gufo-port} PORT=${PORT:-8080} "$self" --gpu igpu $( [ "$NPU" = 1 ] && echo --npu; [ "$NPU" = 0 ] && echo --no-npu ) $pass ${PROFILE:-} ${CONTEXT:-} ${SESSIONS:-}
  rc1=$?
  # shellcheck disable=SC2086
  GPU=r9700 MODEL=${R9700_MODEL:-} MODEL_DIR=${R9700_MODEL_DIR:-${MODEL_DIR:-}} SPECULATIVE=${R9700_SPECULATIVE:-off} \
    SERVED_NAME=${R9700_SERVED_NAME:-} MTP_MODEL=${R9700_MTP_MODEL:-${MTP_MODEL:-}} MMPROJ=${R9700_MMPROJ:-off} \
    PROFILE=${R9700_PROFILE:-${PROFILE:-}} CONTEXT=${R9700_CONTEXT:-${CONTEXT:-}} SESSIONS=${R9700_SESSIONS:-${SESSIONS:-}} \
    PORT=${R9700_PORT:-8081} NAME=gufo-r9700 \
    "$self" --gpu r9700 --no-npu $pass
  rc2=$?
  [ $rc1 = 0 ] && [ $rc2 = 0 ]; exit $?
fi
if [ "$GPU" = r9700 ]; then
  if [ "$NPU" = 1 ]; then echo "--gpu r9700: the NPU belongs to the iGPU's server; ignoring --npu" >&2; fi
  NPU=0
  : "${NAME:=gufo-r9700${CUDA_MODE:+-cuda}}" "${PORT:=8081}"
  # Never the iGPU server's cache. The R9700's own directory is used only when the profile wants a disk cache
  # (preempt profiles, IDLE_SPILL_S) or CACHE_DISK_DIR names one; `plain` has none.
  CACHE_DEFAULT_DIR=$APP_DIR/cache/gufo-paged-r9700
fi
if [ -n "$SPLIT_GPU" ]; then NPU=0; fi
if [ "$NPU" = auto ]; then if [ -e /dev/accel/accel0 ]; then NPU=1; else NPU=0; echo "note: no /dev/accel/accel0, running without the NPU" >&2; fi; fi
[ "$NPU" = 1 ] && [ ! -e /dev/accel/accel0 ] && { echo "--npu: /dev/accel/accel0 not found" >&2; exit 1; }
FC=$NPU_DIR/tools/npu/fabric-clock.sh
NAME=${NAME:-gufo-port}
as_root() { if [ "$(id -u)" = 0 ]; then sh -c "$1"; else pkexec sh -c "$1"; fi; }
npu_hold() { as_root "sh $FC hold && echo on > /sys/bus/pci/devices/$NPU_PCI/power/control"; }
npu_release() { as_root "sh $FC release; echo auto > /sys/bus/pci/devices/$NPU_PCI/power/control"; }

# NPU power mode (NPU_PMODE: turbo | performance | balanced | powersaver | default; empty = leave it). The driver only
# accepts turbo while no NPU context is open, so a server of this name that is still running is removed first (the
# new one replaces it anyway); xrt-smi comes from the container image, copied once to NPU_XRT_DIR for root to run.
NPU_PMODE=${NPU_PMODE-turbo}
NPU_XRT_DIR=${NPU_XRT_DIR:-/var/lib/gufo-xrt}
npu_pmode() {
  [ -n "$NPU_PMODE" ] || return 0
  [ "$(id -u)" = 0 ] || { echo "NPU power mode needs root; leaving it as it is" >&2; return 0; }
  runuser -u "$RUN_AS" -- env XDG_RUNTIME_DIR="/run/user/$(id -u "$RUN_AS")" podman rm -f "${NAME:-gufo-port}" >/dev/null 2>&1
  XS=$NPU_XRT_DIR/usr/bin/xrt-smi; XL=$NPU_XRT_DIR/usr/lib/x86_64-linux-gnu
  if [ ! -x "$XS" ]; then
    mkdir -p "$NPU_XRT_DIR" && chown "$RUN_AS" "$NPU_XRT_DIR" &&
    runuser -u "$RUN_AS" -- env XDG_RUNTIME_DIR="/run/user/$(id -u "$RUN_AS")" podman run --rm -v "$NPU_XRT_DIR":/out:Z \
      "${IMAGE:-localhost/gufo-fork-build}" sh -c 'mkdir -p /out/usr/bin /out/usr/lib/x86_64-linux-gnu && cp /usr/bin/xrt-smi /out/usr/bin/ && cp -a /usr/lib/x86_64-linux-gnu/libxrt* /usr/lib/x86_64-linux-gnu/libboost_* /out/usr/lib/x86_64-linux-gnu/' \
      >/dev/null 2>&1 && chown -R root "$NPU_XRT_DIR" ||
      { echo "NPU power mode: could not copy xrt-smi from the image; leaving the mode as it is" >&2; return 0; }
  fi
  LD_LIBRARY_PATH="$XL" timeout 30 "$XS" configure --pmode "$NPU_PMODE" >/dev/null 2>&1
  mode=$(LD_LIBRARY_PATH="$XL" timeout 30 "$XS" examine --report platform 2>/dev/null | sed -n 's/.*Power Mode *: *\([a-z]*\).*/\1/p')
  echo "NPU power mode: ${mode:-unknown} (wanted $NPU_PMODE)" >&2
}

# Rootless podman storage belongs to the user, not root. A root parent keeps the NPU power state itself and runs
# the real work as that user (NPU_POWER_DONE=1 tells the child not to do it again).
RUN_AS=${RUN_AS:-user}
if [ "$(id -u)" = 0 ] && [ "$RUN_AS" != root ] && [ -z "${NPU_POWER_DONE:-}" ]; then
  child() { runuser -u "$RUN_AS" -- env XDG_RUNTIME_DIR="/run/user/$(id -u "$RUN_AS")" NPU_POWER_DONE=1 NPU="$NPU" \
    PROFILE="${PROFILE:-}" CONTEXT="${CONTEXT:-}" SESSIONS="${SESSIONS:-}" "$0" \
    $( [ $DETACH = 1 ] && echo --detach ) $( [ $STOP = 1 ] && echo --stop ) $( [ "$NPU" = 1 ] && echo --npu || echo --no-npu ); }
  if [ "$NPU" != 1 ]; then child; exit $?; fi
  if [ $STOP = 1 ]; then child; rc=$?; npu_release; exit $rc; fi
  npu_hold || exit 1
  npu_pmode
  if [ $DETACH = 1 ]; then child; rc=$?; [ $rc != 0 ] && npu_release; exit $rc; fi
  trap npu_release EXIT; trap 'exit 130' INT TERM
  child; exit $?
fi

NAME=${NAME:-gufo-port}
if [ $STOP = 1 ]; then podman rm -f "$NAME"; rc=$?; [ "$NPU" = 1 ] && [ -z "${NPU_POWER_DONE:-}" ] && npu_release; exit $rc; fi

# Paged KV and preemption exist only in the Flash-Next engine, and were built for the iGPU's unified memory: the R9700
# server defaults to `plain` (name another profile to try it).
if [ "$GPU" = r9700 ] || [ -n "$SPLIT_GPU" ]; then PROFILE=${PROFILE:-plain}; else PROFILE=${PROFILE:-preempt-partial}; fi
case "${IDLE_SPILL_S:-0}" in
  *[!0-9]*) echo "bad IDLE_SPILL_S: $IDLE_SPILL_S (seconds, e.g. 300)" >&2; exit 2 ;;
esac
IDLE_SPILL_S=${IDLE_SPILL_S:-0}
[ "$IDLE_SPILL_S" -gt 0 ] && : "${CACHE_RAM:=off}"
case "$PROFILE" in
  plain) PAGED=0; PREEMPT=0; PARTIAL=0; : "${CACHE_RAM:=2147483648}" ;;
  paged) PAGED=1; PREEMPT=0; PARTIAL=0; : "${CACHE_RAM:=2147483648}" ;;
  preempt) PAGED=1; PREEMPT=1; PARTIAL=0; : "${CACHE_RAM:=off}" ;;
  preempt-partial) PAGED=1; PREEMPT=1; PARTIAL=1; : "${CACHE_RAM:=off}" ;;
  *) echo "bad PROFILE: $PROFILE" >&2; exit 2 ;;
esac
[ -n "${SPLIT_CACHE_RAM:-}" ] && CACHE_RAM=$SPLIT_CACHE_RAM
if [ -n "${PREEMPT_PARTIAL:-}" ]; then
  if [ "$PREEMPT_PARTIAL" = on ]; then PARTIAL=1; PREEMPT=1; PAGED=1; else PARTIAL=0; fi
fi
if [ "$IDLE_SPILL_S" -gt 0 ]; then
  PAGED=1
  [ "$CACHE_RAM" = off ] || { echo "IDLE_SPILL_S needs CACHE_RAM=off (got $CACHE_RAM): a RAM copy frees no memory on unified memory" >&2; exit 2; }
fi

MODEL_DIR=${MODEL_DIR:-}
MODEL=${MODEL:-Qwen3.8-Flash-Next-UD-Q4_K_XL-00001-of-00004.gguf}
MTP_MODEL=${MTP_MODEL:-mtp-Qwen3.8-Flash-Next-shared-Q8_0.gguf}
SPECULATIVE=${SPECULATIVE:-mtp}
CONTEXT=${CONTEXT:-131072}
# 400 or 400k -> 400000 tokens; 128 -> 128000; 131072 and 0 are used as given
case "$CONTEXT" in
  *[kK]) CONTEXT=$(( ${CONTEXT%[kK]} * 1000 )) ;;
  *[!0-9]*) echo "bad CONTEXT: $CONTEXT (use a token count, or a number of thousands like 400 or 400k)" >&2; exit 2 ;;
  *) [ "$CONTEXT" -gt 0 ] && [ "$CONTEXT" -lt 1000 ] && CONTEXT=$((CONTEXT * 1000)) ;;
esac
# The R9700 has 32 GiB: the 27B's weights take 16.5 and one 131k session about 10.5 (admission refuses more).
if [ "$GPU" = r9700 ] || [ -n "$SPLIT_GPU" ]; then SESSIONS=${SESSIONS:-1}; else SESSIONS=${SESSIONS:-3}; fi
if [ -z "${SERVED_NAME:-}" ]; then
  # name carries the context so clients and logs show what this server was started with: 131072 -> 128k, 400000 -> 400k
  c=$CONTEXT; [ "$c" = 0 ] && c=262144
  if [ "$c" -ge 1000 ] 2>/dev/null; then
    if [ $((c % 1024)) = 0 ]; then ctxname="$((c / 1024))k"; elif [ $((c % 1000)) = 0 ]; then ctxname="$((c / 1000))k"; else ctxname="${c}"; fi
  else ctxname="${c}"; fi
  stem=${MODEL%.gguf}; stem=${stem%%-UD-*}; stem=${stem%%-0000*}; stem=${stem%%-Q[0-9]*}
  SERVED_NAME="$(echo "$stem" | tr - ' ') $ctxname"
fi
PORT=${PORT:-8080}
IMAGE=${IMAGE:-localhost/gufo-fork-build}
GUFO_BUILD=${GUFO_BUILD:-$APP_DIR/build/base}
if [ $PREEMPT = 1 ] || [ "$IDLE_SPILL_S" -gt 0 ]; then CACHE_DISK_DIR=${CACHE_DISK_DIR:-${CACHE_DEFAULT_DIR:-$APP_DIR/cache/gufo-paged}}; else CACHE_DISK_DIR=${CACHE_DISK_DIR:-}; fi
if [ -n "$CACHE_DISK_DIR" ] && [ -z "${CACHE_DISK_BYTES:-}" ]; then
  # One 300k-400k conversation checkpoint is 8-10 GiB and each conversation keeps several, so the
  # server default (8 GiB) cannot hold even one and 32 GiB holds about three.
  CACHE_DISK_BYTES=214748364800
  echo "disk cache: CACHE_DISK_BYTES not set, using 200 GiB" >&2
fi

[ -d "$MODEL_DIR" ] || { echo "model directory not found: '$MODEL_DIR' (set MODEL_DIR to the directory that holds the GGUF files)" >&2; exit 1; }
[ -x "$GUFO_BUILD/gufo" ] || { echo "no gufo binary at $GUFO_BUILD/gufo" >&2; exit 1; }

if ss -ltn 2>/dev/null | awk '{print $4}' | grep -q "^127.0.0.1:$PORT\$" && ! podman ps -q -f "name=^$NAME\$" | grep -q .; then
  echo "port $PORT is in use by something that is not container '$NAME'. Not touching it." >&2
  podman ps --format '{{.Names}} {{.Ports}}' | grep ":$PORT->" >&2
  exit 1
fi
busy=$(cat /sys/class/drm/card*/device/gpu_busy_percent 2>/dev/null | sort -n | tail -1)
[ "${busy:-0}" -gt 20 ] 2>/dev/null && echo "warning: GPU is ${busy}% busy; another server may be using it." >&2
[ -n "$CACHE_DISK_DIR" ] && [ -z "${DRY_RUN:-}" ] && mkdir -p "$CACHE_DISK_DIR"

# ---- container arguments ----
set -- podman run --name "$NAME" --device /dev/kfd --device /dev/dri --group-add keep-groups \
  --ulimit memlock=-1 -p "127.0.0.1:$PORT:8080" -v "$GUFO_BUILD":/g:ro,Z -v "$MODEL_DIR":/models:ro
[ -n "$CACHE_DISK_DIR" ] && set -- "$@" -v "$CACHE_DISK_DIR":/cachedisk:Z
if [ -n "${LORA:-}" ]; then
  [ -f "$LORA" ] || { echo "LORA: no such file: $LORA" >&2; exit 1; }
  set -- "$@" -v "$LORA":/lora/adapter.gguf:ro -e GUFO_LORA=/lora/adapter.gguf -e "GUFO_LORA_SCALE=${LORA_SCALE:-1}"
  echo "abliteration adapter: $LORA (scale ${LORA_SCALE:-1})" >&2
fi
# More than one GPU: the HIP index of a card changes when a card is added (the R9700 became device 0 and the iGPU
# device 1). Find the wanted card by its KFD gfx_target_version (gfx1151 = 110501, gfx1201 = 120001); HIP numbers
# the GPU nodes in KFD order. GPU_DEVICE: empty = detect; a number = that HIP device; "all" = leave HIP's own order.
hip_index_of() {
  gpu_index=0
  for node in $(ls -d /sys/class/kfd/kfd/topology/nodes/* 2>/dev/null | sort -V); do
    [ "$(awk '/^simd_count/{print $2}' "$node/properties" 2>/dev/null)" -gt 0 ] 2>/dev/null || continue
    [ "$(awk '/^gfx_target_version/{print $2}' "$node/properties")" = "$1" ] && { echo "$gpu_index"; return 0; }
    gpu_index=$((gpu_index + 1))
  done
  return 1
}
GPU_DEVICE=${GPU_DEVICE-}
if [ -z "$GPU_DEVICE" ]; then
  if [ "$GPU" = r9700 ]; then want=120001; else want=110501; fi
  GPU_DEVICE=$(hip_index_of "$want") || { echo "no $GPU found among the GPU nodes (gfx_target_version $want)" >&2; exit 1; }
fi
if [ -n "$GPU_DEVICE" ] && [ "$GPU_DEVICE" != all ]; then
  # VISION_GPU=r9700 (with --gpu igpu): one server on the iGPU whose vision encoder runs on the R9700. Both cards are
  # made visible with the iGPU first, so the engine keeps using device 0; the encoder takes device 1 (GUFO_VISION_DEVICE)
  # and copies each image embedding over to the iGPU.
  if [ -n "$SPLIT_GPU" ]; then
    # The iGPU stays HIP device 0 (the engine's default), the R9700 is device 1 and takes the last layers.
    split_idx=$(hip_index_of 120001) || { echo "--gpu split: no R9700 found" >&2; exit 1; }
    set -- "$@" -e "HIP_VISIBLE_DEVICES=$GPU_DEVICE,$split_idx" -e GUFO_SPLIT_DEVICE=1
    [ "${VISION_GPU:-same}" = r9700 ] && set -- "$@" -e GUFO_VISION_DEVICE=1
    # Chunks of 4 passes: the front half of a pass overlaps the back half of the one before.
    set -- "$@" -e "GUFO_PREFILL_CHUNK=${SPLIT_PREFILL_CHUNK:-16384}"
    for v in SPLIT_LAYER SPLIT_BACK_MIB SPLIT_RESERVE_MIB SPLIT_PROFILE DEBUG_LAYER_ERRORS; do
      eval "val=\${$v:-}"
      [ -n "$val" ] && set -- "$@" -e "GUFO_$v=$val"
    done
    echo "GPU: layers split over the iGPU (HIP device $GPU_DEVICE, first layers) and the R9700 (HIP device $split_idx, last layers, head, MTP)" >&2
  elif [ "$CUDA_MODE" = expert-cuda ]; then
    # Whole model on the main GPU (iGPU or R9700), hot experts on the NVIDIA card (CUDA plugin). No other AMD card is involved: only the main GPU is visible.
    set -- "$@" -e "HIP_VISIBLE_DEVICES=$GPU_DEVICE" -e GUFO_EXPERT_CUDA=1
    EXPERT_HOT=${EXPERT_HOT:-$(cd "$(dirname "$0")" && pwd)/tools/expert-hot/qwen38-flash-next.txt}
    if [ -f "$EXPERT_HOT" ]; then
      set -- "$@" -v "$EXPERT_HOT":/expert-hot.txt:ro,Z -e GUFO_EXPERT_HOT=/expert-hot.txt
    else
      echo "note: no routing histogram at $EXPERT_HOT, hot experts are the lowest ids" >&2
    fi
    if [ -n "${EXPERT_DECODE_STATS:-}" ]; then
      [ -e "$EXPERT_DECODE_STATS" ] || : > "$EXPERT_DECODE_STATS"
      set -- "$@" -v "$EXPERT_DECODE_STATS":/expert-decode-stats.txt:Z -e GUFO_EXPERT_DECODE_STATS=/expert-decode-stats.txt
    fi
    [ -n "${EXPERT_FREE:-}" ] && set -- "$@" -e "GUFO_EXPERT_FREE=$EXPERT_FREE"
    [ -n "${EXPERT_COUNT:-}" ] && set -- "$@" -e "GUFO_EXPERT_COUNT=$EXPERT_COUNT"
    [ -n "${EXPERT_RESERVE_MIB:-}" ] && set -- "$@" -e "GUFO_EXPERT_RESERVE_MIB=$EXPERT_RESERVE_MIB"
    [ "${VISION_GPU:-same}" = r9700 ] && echo "note: VISION_GPU=r9700 ignored with the CUDA expert helper" >&2
    echo "GPU: whole model on the $([ "$GPU" = r9700 ] && echo R9700 || echo iGPU) (HIP device $GPU_DEVICE), hot experts on the NVIDIA card (CUDA plugin)" >&2
  elif [ -n "$EXPERT_GPU" ]; then
    expert_idx=$(hip_index_of 120001) || { echo "--gpu expert: no R9700 found" >&2; exit 1; }
    set -- "$@" -e "HIP_VISIBLE_DEVICES=$GPU_DEVICE,$expert_idx" -e GUFO_EXPERT_DEVICE=1
    [ "$CUDA_MODE" = expert+cuda ] && set -- "$@" -e GUFO_EXPERT_CUDA=1
    EXPERT_HOT=${EXPERT_HOT:-$(cd "$(dirname "$0")" && pwd)/tools/expert-hot/qwen38-flash-next.txt}
    if [ -f "$EXPERT_HOT" ]; then
      set -- "$@" -v "$EXPERT_HOT":/expert-hot.txt:ro,Z -e GUFO_EXPERT_HOT=/expert-hot.txt
    else
      echo "note: no routing histogram at $EXPERT_HOT, hot experts are the lowest ids" >&2
    fi
    if [ -n "${EXPERT_DECODE_STATS:-}" ]; then
      [ -e "$EXPERT_DECODE_STATS" ] || : > "$EXPERT_DECODE_STATS"
      set -- "$@" -v "$EXPERT_DECODE_STATS":/expert-decode-stats.txt:Z -e GUFO_EXPERT_DECODE_STATS=/expert-decode-stats.txt
    fi
    [ -n "${EXPERT_FREE:-}" ] && set -- "$@" -e "GUFO_EXPERT_FREE=$EXPERT_FREE"
    [ -n "${EXPERT_COUNT:-}" ] && set -- "$@" -e "GUFO_EXPERT_COUNT=$EXPERT_COUNT"
    [ -n "${EXPERT_RESERVE_MIB:-}" ] && set -- "$@" -e "GUFO_EXPERT_RESERVE_MIB=$EXPERT_RESERVE_MIB"
    if [ "$CUDA_MODE" = expert+cuda ]; then
      [ -n "${EXPERT_CUDA_COUNT:-}" ] && set -- "$@" -e "GUFO_EXPERT_CUDA_COUNT=$EXPERT_CUDA_COUNT"
      [ -n "${EXPERT_CUDA_RESERVE_MIB:-}" ] && set -- "$@" -e "GUFO_EXPERT_CUDA_RESERVE_MIB=$EXPERT_CUDA_RESERVE_MIB"
    fi
    [ "${VISION_GPU:-same}" = r9700 ] && echo "note: VISION_GPU=r9700 ignored with --gpu expert (the R9700 holds experts)" >&2
    echo "GPU: whole model on the iGPU (HIP device $GPU_DEVICE), hot experts on the R9700 (HIP device $expert_idx)" >&2
    [ "$CUDA_MODE" = expert+cuda ] && echo "GPU: plus the next-ranked experts on the NVIDIA card (CUDA plugin), a chain of two helpers" >&2
  elif [ "${VISION_GPU:-same}" = igpu ] && [ "$GPU" = r9700 ]; then
    vision_idx=$(hip_index_of 110501) || { echo "--vision-gpu igpu: no iGPU found" >&2; exit 1; }
    set -- "$@" -e "HIP_VISIBLE_DEVICES=$GPU_DEVICE,$vision_idx" -e GUFO_VISION_DEVICE=1
    echo "GPU: r9700 = HIP device $GPU_DEVICE, vision encoder on the iGPU (HIP device $vision_idx)" >&2
  elif [ "${VISION_GPU:-same}" = r9700 ] && [ "$GPU" = igpu ]; then
    vision_idx=$(hip_index_of 120001) || { echo "VISION_GPU=r9700: no R9700 found" >&2; exit 1; }
    set -- "$@" -e "HIP_VISIBLE_DEVICES=$GPU_DEVICE,$vision_idx" -e GUFO_VISION_DEVICE=1
    echo "GPU: igpu = HIP device $GPU_DEVICE, vision encoder on the R9700 (HIP device $vision_idx)" >&2
  else
    set -- "$@" -e "HIP_VISIBLE_DEVICES=$GPU_DEVICE"
    echo "GPU: $GPU = HIP device $GPU_DEVICE (GPU_DEVICE=all to disable)" >&2
  fi
fi
if [ $NPU = 1 ]; then
  CHUNK=16384; [ $((CONTEXT * SESSIONS)) -gt 524288 ] && CHUNK=8192
  set -- "$@" --device /dev/accel/accel0 -v "$NPU_DIR/tools/npu":/npu:ro,Z \
    -e GUFO_NPU_DIR=/npu -e GUFO_NPU_WHOLE=1 -e GUFO_TWO_BANK=1 -e "GUFO_PREFILL_CHUNK=$CHUNK"
fi
# CUDA modes: the NVIDIA card and the host's libcuda go into the container (nothing is installed; the plugin dlopens libcuda.so.1)
if [ -n "$CUDA_MODE" ]; then
  command -v nvidia-smi >/dev/null 2>&1 || { echo "NVIDIA GPU ($CUDA_MODE): nvidia-smi not found (NVIDIA driver not installed?)" >&2; exit 1; }
  cuda_row=$(nvidia-smi --query-gpu=pci.bus_id,memory.free,driver_version --format=csv,noheader,nounits 2>/dev/null | { if [ -n "${CUDA_PCI:-}" ]; then grep -i -- "${CUDA_PCI#0000}" || true; else head -1; fi; } | head -1)
  [ -n "$cuda_row" ] || { echo "NVIDIA GPU ($CUDA_MODE): no NVIDIA GPU found by nvidia-smi${CUDA_PCI:+ at $CUDA_PCI}" >&2; exit 1; }
  cuda_pci=$(echo "$cuda_row" | awk -F', *' '{print $1}'); cuda_free=$(echo "$cuda_row" | awk -F', *' '{print $2}'); cuda_drv=$(echo "$cuda_row" | awk -F', *' '{print $3}')
  case "$cuda_pci" in ????????:*) cuda_pci=${cuda_pci#????} ;; esac   # nvidia-smi: 00000000:03:00.0 -> 0000:03:00.0
  cuda_pci=$(echo "$cuda_pci" | tr 'A-F' 'a-f')
  case "$cuda_free" in ''|*[!0-9]*) echo "NVIDIA GPU ($CUDA_MODE): cannot read the free memory of $cuda_pci (got '$cuda_free')" >&2; exit 1 ;; esac
  [ "$cuda_free" -ge 1024 ] || { echo "NVIDIA GPU ($CUDA_MODE): the NVIDIA GPU $cuda_pci has only $cuda_free MiB free (need at least 1024); stop whatever uses it" >&2; exit 1; }
  cuda_lib=${LIBCUDA:-}
  if [ -z "$cuda_lib" ]; then
    [ -e "/usr/lib/x86_64-linux-gnu/libcuda.so.$cuda_drv" ] && cuda_lib=/usr/lib/x86_64-linux-gnu/libcuda.so.$cuda_drv
    [ -n "$cuda_lib" ] || cuda_lib=$(ls /usr/lib/x86_64-linux-gnu/libcuda.so.*.* 2>/dev/null | head -1)
  fi
  [ -n "$cuda_lib" ] && [ -e "$cuda_lib" ] || { echo "NVIDIA GPU ($CUDA_MODE): no host libcuda.so.<driver> found under /usr/lib/x86_64-linux-gnu (set LIBCUDA=<file>)" >&2; exit 1; }
  cuda_lib=$(readlink -f "$cuda_lib")
  for n in /dev/nvidia[0-9]* /dev/nvidiactl /dev/nvidia-uvm /dev/nvidia-uvm-tools; do
    [ -e "$n" ] && set -- "$@" --device "$n"
  done
  set -- "$@" -v "$cuda_lib":/usr/lib/x86_64-linux-gnu/libcuda.so.1:ro -e "GUFO_CUDA_DEVICE=$cuda_pci" -e CUDA_DEVICE_ORDER=PCI_BUS_ID
  echo "CUDA: $CUDA_MODE on NVIDIA GPU $cuda_pci ($cuda_free MiB free, driver $cuda_drv), libcuda $cuda_lib" >&2
  if [ "$CUDA_MODE" = r9700+cuda ]; then
    [ "${MODEL_FAMILY:-}" = qwen4 ] || { echo "--gpu r9700,cuda: with Qwen4 this is the CUDA layer stage; use --model qwen4" >&2; exit 2; }
    set -- "$@" -e "GUFO_CUDA_STAGE=${CUDA_STAGE_LAYERS:-auto}"
    [ -n "${CUDA_STAGE_RESERVE_MIB:-}" ] && set -- "$@" -e "GUFO_CUDA_STAGE_RESERVE_MIB=$CUDA_STAGE_RESERVE_MIB"
    # Prefill through the stage: CUDA_STAGE_WIDE_ROWS = widest chunk of one wide call (default 1024, 0 = the 8-row route only; the
    # plugin's scratch grows ~0.27 MiB per row), CUDA_STAGE_PART_ROWS = rows of one part of a chunk pipelined across front,
    # stage and back (default 1024, 0 = no pipelining).
    [ -n "${CUDA_STAGE_WIDE_ROWS:-}" ] && set -- "$@" -e "GUFO_CUDA_STAGE_WIDE_ROWS=$CUDA_STAGE_WIDE_ROWS"
    [ -n "${CUDA_STAGE_PART_ROWS:-}" ] && set -- "$@" -e "GUFO_CUDA_STAGE_PART_ROWS=$CUDA_STAGE_PART_ROWS"
  fi
fi
if [ $DETACH = 1 ]; then set -- "$@" -d; else set -- "$@" --rm; fi
[ "${KV_BITS:-16}" = 8 ] && set -- "$@" -e GUFO_KV_BITS=8
[ -n "${STATE_CAP_MIB:-}" ] && set -- "$@" -e "GUFO_STATE_CAP_MIB=$STATE_CAP_MIB"
set -- "$@" -e "GUFO_ADMISSION_MARGIN_MIB=${ADMISSION_MARGIN_MIB:-4096}"
for v in GUFO_STATE_HOST_MIB GUFO_STATE_DEVICE_RESERVE_MIB; do eval "x=\${$v:-}"; [ -n "$x" ] && set -- "$@" -e "$v=$x"; done
[ -n "${CACHE_DISK_BACKING_MIB:-}" ] && set -- "$@" -e "GUFO_CACHE_DISK_BACKING_MIB=$CACHE_DISK_BACKING_MIB"
[ -n "${PREFILL_LAYER_GROUPS:-}" ] && set -- "$@" -e "GUFO_PREFILL_LAYER_GROUPS=$PREFILL_LAYER_GROUPS"
# CONTAINER_ENV="A=1 B=2": extra environment variables for the server (debugging, e.g. AMD_LOG_LEVEL=1)
for kv in ${CONTAINER_ENV:-}; do set -- "$@" -e "$kv"; done
[ -n "${YIELD_DECODE_ROUNDS:-}" ] && set -- "$@" -e "GUFO_YIELD_DECODE_ROUNDS=$YIELD_DECODE_ROUNDS"
[ -n "${PRESSURE_RELEASE_MIB:-}" ] && set -- "$@" -e "GUFO_PAGED_KV_PRESSURE_RELEASE_MIB=$PRESSURE_RELEASE_MIB"
[ "${PREFILL_SERIAL:-0}" = 1 ] && set -- "$@" -e GUFO_PREFILL_SERIAL=1
# VISION_DEVICE=N: the vision encoder's device among the visible ones (set automatically by VISION_GPU=r9700)
[ -n "${VISION_DEVICE:-}" ] && set -- "$@" -e "GUFO_VISION_DEVICE=$VISION_DEVICE"
# GFX12_WAVE64=1: let the wave64 matrix kernels run on gfx12 (they are not ported and trap there)
[ -n "${GFX12_WAVE64:-}" ] && set -- "$@" -e "GUFO_GFX12_WAVE64=$GFX12_WAVE64"
[ -n "${PREEMPT_PARTIAL_MAX_SHARE:-}" ] && set -- "$@" -e "GUFO_PAGED_KV_PREEMPT_PARTIAL_MAX_SHARE=$PREEMPT_PARTIAL_MAX_SHARE"
for v in SMALL_TOKENS MEDIUM_TOKENS SMALL_AFTER_MS AFTER_MS AGING_MS MARGIN MAX_PER_SESSION MAX_PAUSED_S \
         IMMUNE_GRACE_MS FINISH_SOON_MS MAX_PER_MIN MAX_VICTIMS WAIT_SMALL_MS WAIT_MEDIUM_MS WAIT_BIG_MS \
         MAX_SPILL_GIB MAX_WRITE_GIB_PER_DAY ASSUMED_GIBPS; do
  eval "val=\${PREEMPT_$v:-}"
  [ -n "$val" ] && set -- "$@" -e "GUFO_PAGED_KV_PREEMPT_$v=$val"
done

# ---- server arguments ----
# shellcheck disable=SC2086
[ -n "${PODMAN_ARGS:-}" ] && set -- "$@" $PODMAN_ARGS
# shellcheck disable=SC2086
set -- "$@" "$IMAGE" ${RUN_PREFIX:-} /g/gufo serve --host 0.0.0.0 --port 8080 -j "$SESSIONS"
[ -n "${LOG_LEVEL:-}" ] && set -- "$@" --log-level "$LOG_LEVEL"
[ -n "${VERBOSE:-}" ] && set -- "$@" --verbose
[ -n "${MAX_CONNECTIONS:-}" ] && set -- "$@" --max-connections "$MAX_CONNECTIONS"
[ -n "${MAX_REQUEST_BYTES:-}" ] && set -- "$@" --max-request-bytes "$MAX_REQUEST_BYTES"
# shellcheck disable=SC2086
[ -n "${SERVER_ARGS:-}" ] && set -- "$@" $SERVER_ARGS
set -- "$@" llm --model "/models/$MODEL" --context "$CONTEXT" --served-model-name "$SERVED_NAME" \
  --cache-ram-bytes "$CACHE_RAM" --speculative "$SPECULATIVE"
[ "${MODEL_FAMILY:-}" != qwen4 ] && [ "$CONTEXT" -gt 262144 ] 2>/dev/null && set -- "$@" --enable-yarn
if [ -z "${MMPROJ:-}" ] && [ -f "$MODEL_DIR/mmproj-BF16.gguf" ]; then MMPROJ=mmproj-BF16.gguf; fi
[ -n "${MMPROJ:-}" ] && [ "$MMPROJ" != off ] && set -- "$@" --mmproj "/models/$MMPROJ"
[ "$SPECULATIVE" = mtp ] && set -- "$@" --mtp-model "/models/$MTP_MODEL"
[ -n "${DFLASH_MODEL:-}" ] && set -- "$@" --dflash-model "/models/$DFLASH_MODEL"
[ -n "${DSPARK_MODEL:-}" ] && set -- "$@" --dspark-model "/models/$DSPARK_MODEL"

# every remaining option is VAR:flag, passed only when the variable is set
for pair in DRAFT_TOKENS:draft-tokens MIN_DRAFT_TOKENS:min-draft-tokens DRAFT_POLICY:draft-policy \
  MAX_TOKENS:max-tokens TEMPERATURE:temperature TOP_K:top-k TOP_P:top-p MIN_P:min-p MIN_KEEP:min-keep SEED:seed \
  REPEAT_PENALTY:repeat-penalty REPEAT_LAST_N:repeat-last-n FREQUENCY_PENALTY:frequency-penalty \
  PRESENCE_PENALTY:presence-penalty THINK:think REASONING_EFFORT:reasoning-effort \
  PRESERVE_THINKING:preserve-thinking REASONING_BUDGET:reasoning-budget \
  PREFILL_CHUNK:prefill-chunk MAX_PENDING:max-pending MAX_PENDING_PER_CLIENT:max-pending-per-client \
  REQUEST_TIMEOUT_MS:request-timeout-ms STALL_TIMEOUT_MS:stall-timeout-ms MAX_OUTPUT_BYTES:max-output-bytes \
  MAX_BUFFERED_OUTPUT_BYTES:max-buffered-output-bytes MAX_BUFFERED_OUTPUT_TOTAL:max-buffered-output-total \
  CACHE_DISK_STAGING_BYTES:cache-disk-staging-bytes VISION_CACHE_RAM_BYTES:vision-cache-ram-bytes \
  VISION_CACHE_DISK_BYTES:vision-cache-disk-bytes TRACE_FILE:trace; do
  eval "val=\${${pair%%:*}:-}"
  [ -n "$val" ] && set -- "$@" "--${pair#*:}" "$val"
done
[ -n "${LOG_PROGRESS:-}" ] && set -- "$@" --log-progress
if [ -n "$CACHE_DISK_DIR" ]; then
  set -- "$@" --cache-disk /cachedisk
  [ -n "${CACHE_DISK_BYTES:-}" ] && set -- "$@" --cache-disk-bytes "$CACHE_DISK_BYTES"
fi
for pair in PAGED_HOST_MARGIN_MIB:host-margin-mib PAGED_SPILL:spill; do
  eval "val=\${${pair%%:*}:-}"
  [ -n "$val" ] && set -- "$@" "--paged-kv-${pair#*:}" "$val"
done
[ "$IDLE_SPILL_S" -gt 0 ] && set -- "$@" --paged-kv-idle-spill-s "$IDLE_SPILL_S"
if [ $PREEMPT = 1 ]; then
  set -- "$@" --paged-kv-preempt on
  [ $PARTIAL = 1 ] && set -- "$@" --paged-kv-preempt-partial on
fi
# shellcheck disable=SC2086
[ -n "${EXTRA_ARGS:-}" ] && set -- "$@" $EXTRA_ARGS

echo "profile=$PROFILE npu=$NPU context=$CONTEXT sessions=$SESSIONS port=127.0.0.1:$PORT cache-ram=$CACHE_RAM disk=${CACHE_DISK_DIR:-none} build=$GUFO_BUILD" >&2

if [ -n "${DRY_RUN:-}" ]; then printf '%s\n' "$@"; exit 0; fi   # DRY_RUN=1: print the command, one argument per line

podman rm -f "$NAME" >/dev/null 2>&1   # our own name only
if [ $NPU = 1 ] && [ -z "${NPU_POWER_DONE:-}" ]; then
  # started by the user directly: hold the clock here and restore it when the server stops
  npu_hold || exit 1
  if [ $DETACH = 1 ]; then "$@"; rc=$?; [ $rc != 0 ] && npu_release; exit $rc; fi
  trap 'podman rm -f "$NAME" >/dev/null 2>&1; npu_release' EXIT; trap 'exit 130' INT TERM
  "$@"; exit $?
fi
exec "$@"
