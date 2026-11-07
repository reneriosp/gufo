#!/bin/sh
# run-gufo.sh - launcher for the Gufo server with paged KV and request preemption
# (branch `preempt`, build in $GUFO_BUILD). Serves Qwen3.8 Flash-Next Q4_K_XL with MTP drafting on
# 127.0.0.1 (never on a public interface).
#
# USAGE
#   run-gufo.sh [--npu] [--dry-run] [--detach] [--stop] [--help] [PROFILE] [CONTEXT [SESSIONS]]
#   (the old `run-gufo.sh [--npu] [context] [sessions]` form still works)
#   Settings are environment variables (below); every one has a default, so `run-gufo.sh` alone works.
#
# PROFILES  (choose with the PROFILE argument or the PROFILE variable; any variable you set still wins)
#   plain            Upstream behaviour: every session allocates its whole context up front. Nothing paged.
#   paged            Paged KV: KV memory is mapped on demand, idle sessions give memory back, requests that do
#                    not fit wait (up to PAGED_WAIT_MS) and then get a 503 with Retry-After.   [default]
#   preempt          paged + preemption: a waiting request may suspend a running one (whole session saved to
#                    the disk cache and restored later). Needs a disk cache (CACHE_DISK_DIR, set below).
#   preempt-partial  preempt + partial swap: only the tail KV pages the waiter needs are written to disk and
#                    the victim keeps its slot. Fastest (about 0.05 s out / 0.07 s back for ~135 MB, measured).
#
# NPU  (--npu; the old run-gufo.sh behaviour, restored)
#   --npu            Use the NPU path: holds the fabric clock and keeps the NPU awake only while the server runs
#                    (asks for root via pkexec; both are restored on exit), passes /dev/accel/accel0 and the NPU
#                    environment (GUFO_NPU_DIR=/npu, GUFO_NPU_WHOLE=1, GUFO_TWO_BANK=1, GUFO_PREFILL_CHUNK).
#                    Without --npu the NPU is off and no root is needed (upstream behaviour).
#                    Needs an NPU-enabled build: GUFO_BUILD defaults to $NPU_DIR/build/npu with --npu.
#                    The paged-merge tree has no NPU build yet. This path is NOT tested since the rewrite.
#   NPU_DIR          Tree holding build/npu and tools/npu. default /home/user/gufo-port
#   NPU_PCI          NPU PCI address for the power control.                                  default 0000:68:00.1
#   Prefill chunk with --npu is 16384, or 8192 when CONTEXT x SESSIONS > 524288 (two-bank prefill needs more
#   scratch; measured: load fails otherwise). --enable-yarn is added above 262144 context as before.
#   --npu cannot be used with --detach (the clock/power restore needs this script to stay alive).
#
# CORE
#   MODEL_DIR        Directory with the GGUF files, mounted read-only at /models.
#                    default /run/media/user/A4EA802BEA7FF7BE/gufo/fn  (Windows drive; mount it read-only by UUID:
#                    udisksctl mount -b /dev/disk/by-uuid/A4EA802BEA7FF7BE -o ro)
#   MODEL            Model file inside MODEL_DIR. default Qwen3.8-Flash-Next-UD-Q4_K_XL-00001-of-00004.gguf
#   MTP_MODEL        MTP draft sidecar inside MODEL_DIR (speculative decoding). default mtp-Qwen3.8-Flash-Next-shared-Q8_0.gguf
#                    Set SPECULATIVE=off to run without it.
#   SPECULATIVE      mtp | dspark | dflash2 | off.                                          default mtp
#   DRAFT_TOKENS     Max speculative draft tokens per step.                                  default 7
#   CONTEXT          Context tokens per session. 0 = model native (262144). Above 262144 --enable-yarn is added
#                    automatically.                                                          default 131072
#   SESSIONS         Preallocated GPU sessions = most requests decoding at once. Each costs fixed non-KV state
#                    (~120-250 MiB) plus its KV.                                              default 1
#   SERVED_NAME      Model id the API reports.                                               default "Qwen3.8 Flash Next" (the live test scripts use fn)
#   PORT             Host port (bound to 127.0.0.1 only).                                    default 8080
#   NAME             Container name. Only a container with this exact name is ever replaced. default gufo-paged
#   IMAGE            Container image.                                                        default localhost/gufo-fork-build
#   GUFO_BUILD       Directory holding the `gufo` binary (mounted read-only at /g).
#                    default /home/user/gufo-paged-merge/build/base
#
# CACHE  (continuation cache: saves finished/preempted work so a repeated prefix is not recomputed)
#   CACHE_RAM        --cache-ram-bytes: a byte count, 0 (= auto, half of free RAM up to 32 GiB) or `off`.
#                    default off with preempt profiles (RAM checkpoints compete with the GPU's unified memory and
#                    skew the memory floor), 2147483648 otherwise.
#   CACHE_DISK_DIR   --cache-disk directory (restart-safe cache; also where suspended states and partial-swap
#                    files go, under <dir>/swap). Required for the preempt profiles.
#                    preempt profiles: /home/user/.cache/gufo-paged (created; one server process owns it). Plain/paged profiles use no disk cache unless you set this.
#   CACHE_DISK_BYTES --cache-disk-bytes: disk cache budget.                                 default 8589934592 (8 GiB)
#                    Suspended states live here too: size it above the biggest KV you expect to suspend.
#
# PAGED KV  (paged and preempt profiles; same names as the server's --paged-kv-* flags, env form in brackets)
#   PAGED_FLOOR_MIB      [GUFO_PAGED_KV_FLOOR_MIB] Device memory that must stay free; a page below it is refused.
#                        Compared with hipMemGetInfo, not sysfs.                              default 2048
#   PAGED_RESERVE_TOKENS [GUFO_PAGED_KV_RESERVE_TOKENS] KV tokens charged to a session at admission. default 32768
#   PAGED_CHUNK_KIB      [GUFO_PAGED_KV_CHUNK_KIB] Physical page size (rounded to device granularity). default 2048
#   PAGED_DECODE_RESERVE [GUFO_PAGED_KV_DECODE_RESERVE] Answer tokens backed at start, all or nothing; 0 = prompt only. default 4096
#   PAGED_WAIT_MS        [GUFO_PAGED_KV_WAIT_MS] How long a request refused for memory waits before a 503. 0 = at once. default 30000
#                        With preemption on, the per-class limits PREEMPT_WAIT_* replace this.
#   PAGED_DEADLOCK_MS    [GUFO_PAGED_KV_DEADLOCK_GRACE_MS] If every admitted request waits for memory, the youngest
#                        fails after this long (preempted requests get 10x).                  default 3000
#   PAGED_RECLAIM        [GUFO_PAGED_KV_RECLAIM] on|off: idle sessions give memory back when KV runs short. default on
#   PAGED_SPILL          [GUFO_PAGED_KV_SPILL] on|off: save a slot with uncheckpointed work to the disk cache
#                        before reclaiming it.                                                 default on
#   PAGED_DEBUG          [GUFO_PAGED_KV_DEBUG] 1 prints every map/trim/refuse event to the log. Verbose. default 0
#
# PREEMPTION  (preempt profiles). Requests are classed by tokens to reserve (prompt + answer budget). A waiter
#   gains priority as it waits; it may suspend a running request only if it outranks it by more than the margin,
#   the victim is not immune, rate/space/wear limits allow, and the swap costs under half the wait it saves.
#   PREEMPT_PARTIAL           on|off: swap only the needed tail pages (preempt-partial profile sets on). default off
#   PREEMPT_PARTIAL_MAX_SHARE [GUFO_PAGED_KV_PREEMPT_PARTIAL_MAX_SHARE] A partial swap taking more than this share
#                             of the victim's KV is done as a whole-session suspend instead. 0-1. default 0.8
#   PREEMPT_SMALL_TOKENS      Requests under this many tokens are "small".                   default 16384
#   PREEMPT_MEDIUM_TOKENS     Under this "medium", above "big".                              default 98304
#   PREEMPT_SMALL_AFTER_MS    A small waiter must have waited this long before it may preempt. default 2000
#   PREEMPT_AFTER_MS          Same for medium/big waiters.                                   default 8000
#   PREEMPT_AGING_MS          Waiting time worth one priority point (all waiters age).       default 2000
#   PREEMPT_MARGIN            Waiter must outrank the victim by more than this (stops ping-pong). default 30
#   PREEMPT_MAX_PER_SESSION   Most times one request may be preempted.                       default 2
#   PREEMPT_MAX_PAUSED_S      Most total seconds one request may spend suspended.            default 90
#   PREEMPT_IMMUNE_GRACE_MS   A restored request cannot be preempted again for this long.    default 30000
#   PREEMPT_FINISH_SOON_MS    Never preempt a request estimated to finish within this.       default 10000
#   PREEMPT_MAX_PER_MIN       Most preemptions server-wide per minute.                       default 6
#   PREEMPT_MAX_VICTIMS       Most requests suspended for one waiter.                        default 2
#   PREEMPT_WAIT_SMALL_MS     Memory-wait limit, small requests (then retryable 503).        default 120000
#   PREEMPT_WAIT_MEDIUM_MS    Memory-wait limit, medium requests.                            default 600000
#   PREEMPT_WAIT_BIG_MS       Memory-wait limit, big requests (also caps time spent suspended). default 3600000
#   PREEMPT_MAX_SPILL_GIB     Space suspended states may use. 0 disables preemption.         default unlimited
#   PREEMPT_MAX_WRITE_GIB_PER_DAY  Wear budget: GiB preemption may write per 24 h (resets on restart). default unlimited
#   PREEMPT_ASSUMED_GIBPS     Storage speed assumed until a real spill is measured (learned afterwards). default 0.5
#   (A variable that is unset is not passed, so the server's built-in default above applies.)
#
# SCHEDULING / SERVER
#   PREFILL_CHUNK     Prompt tokens processed between decode rounds.                         default 512
#   MAX_PENDING       Queued generation requests before new ones get 503.                    default 16
#   REQUEST_TIMEOUT_MS  Queue + generation timeout, 0 = off.                                default 0
#   LOG_LEVEL         error | warn | info | debug.                                           default info
#   TRACE_FILE        Append request/response bodies (client content!) to this file.        default unset
#   EXTRA_ARGS        Anything else appended verbatim to `gufo serve llm`, e.g. "--think off --max-tokens 4096".
#
# WHAT YOU SEE
#   Log events: [scheduler] preempt_begin / restore_end / swap_out / swap_in / memory_wait_begin / memory_wait_end.
#   /metrics:   gufo_preemptions_total, gufo_preempt_restores_total, gufo_preempted_requests,
#               gufo_preempt_written_bytes_total, gufo_preempt_storage_gibps, gufo_preempt_partial_total.
#   Streaming clients waiting for memory receive `: queued: waiting for device memory position=N eta_s=S`
#   comments; a refused request gets 503 with Retry-After when waiting cannot succeed.
#
# NOTES
#   - Needs rootless podman: when run as root this script re-executes itself as user `user` (override: RUN_AS).
#   - Stops/replaces only the container named $NAME. Another container on the same PORT is reported, not touched.
#   - Check GPU use first (rocm-smi / gpu_busy_percent); two servers will not both fit the model.
#   - The model is never copied; it is mounted read-only.
#   - --dry-run prints the exact podman command and exits.  --detach runs in the background (stop with --stop).
set -u

DRY=0; DETACH=0; STOP=0; NPU=0
while [ $# -gt 0 ]; do
  case "$1" in
    --dry-run) DRY=1 ;;
    --detach|-d) DETACH=1 ;;
    --stop) STOP=1 ;;
    --npu) NPU=1 ;;
    -h|--help) sed -n '2,/^set -u/p' "$0" | sed '$d' | sed 's/^# \{0,1\}//'; exit 0 ;;
    plain|paged|preempt|preempt-partial) PROFILE=$1 ;;
    [0-9]*) if [ -z "${CONTEXT_SET:-}" ]; then CONTEXT=$1; CONTEXT_SET=1; else SESSIONS=$1; fi ;;   # old style: run-gufo.sh [context] [sessions]
    *) echo "unknown argument: $1 (see --help)" >&2; exit 2 ;;
  esac
  shift
done

# --- rootless podman storage belongs to the user, not root ---
RUN_AS=${RUN_AS:-user}
if [ "$(id -u)" = 0 ] && [ "$RUN_AS" != root ]; then
  exec runuser -u "$RUN_AS" -- env XDG_RUNTIME_DIR="/run/user/$(id -u "$RUN_AS")" PROFILE="${PROFILE:-}" CONTEXT="${CONTEXT:-}" SESSIONS="${SESSIONS:-}" "$0" \
    $( [ $DRY = 1 ] && echo --dry-run ) $( [ $DETACH = 1 ] && echo --detach ) $( [ $STOP = 1 ] && echo --stop ) $( [ $NPU = 1 ] && echo --npu )
fi

NAME=${NAME:-gufo-paged}
if [ $STOP = 1 ]; then podman rm -f "$NAME"; exit $?; fi

PROFILE=${PROFILE:-paged}
case "$PROFILE" in plain|paged|preempt|preempt-partial) ;; *) echo "bad PROFILE: $PROFILE" >&2; exit 2 ;; esac

MODEL_DIR=${MODEL_DIR:-/run/media/user/A4EA802BEA7FF7BE/gufo/fn}
MODEL=${MODEL:-Qwen3.8-Flash-Next-UD-Q4_K_XL-00001-of-00004.gguf}
MTP_MODEL=${MTP_MODEL:-mtp-Qwen3.8-Flash-Next-shared-Q8_0.gguf}
SPECULATIVE=${SPECULATIVE:-mtp}
DRAFT_TOKENS=${DRAFT_TOKENS:-7}
CONTEXT=${CONTEXT:-131072}
SESSIONS=${SESSIONS:-1}
SERVED_NAME=${SERVED_NAME:-Qwen3.8 Flash Next}
PORT=${PORT:-8080}
IMAGE=${IMAGE:-localhost/gufo-fork-build}
NPU_DIR=${NPU_DIR:-/home/user/gufo-port}
NPU_PCI=${NPU_PCI:-0000:68:00.1}
if [ $NPU = 1 ]; then GUFO_BUILD=${GUFO_BUILD:-$NPU_DIR/build/npu}; else GUFO_BUILD=${GUFO_BUILD:-/home/user/gufo-paged-merge/build/base}; fi
[ $NPU = 1 ] && [ $DETACH = 1 ] && { echo "--npu cannot be combined with --detach" >&2; exit 2; }
CACHE_DISK_BYTES=${CACHE_DISK_BYTES:-8589934592}
LOG_LEVEL=${LOG_LEVEL:-info}

case "$PROFILE" in
  plain) PAGED=0; PREEMPT=0; PARTIAL=0; : "${CACHE_RAM:=2147483648}" ;;
  paged) PAGED=1; PREEMPT=0; PARTIAL=0; : "${CACHE_RAM:=2147483648}" ;;
  preempt) PAGED=1; PREEMPT=1; PARTIAL=0; : "${CACHE_RAM:=off}" ;;
  preempt-partial) PAGED=1; PREEMPT=1; PARTIAL=1; : "${CACHE_RAM:=off}" ;;
esac
[ -n "${PREEMPT_PARTIAL:-}" ] && { [ "$PREEMPT_PARTIAL" = on ] && PARTIAL=1 || PARTIAL=0; }
if [ "$PREEMPT" = 1 ]; then CACHE_DISK_DIR=${CACHE_DISK_DIR:-/home/user/.cache/gufo-paged}; else CACHE_DISK_DIR=${CACHE_DISK_DIR:-}; fi

[ -d "$MODEL_DIR" ] || { echo "model directory not found: $MODEL_DIR (mount the Windows drive read-only: udisksctl mount -b /dev/disk/by-uuid/A4EA802BEA7FF7BE -o ro)" >&2; exit 1; }
[ -x "$GUFO_BUILD/gufo" ] || { echo "no gufo binary at $GUFO_BUILD/gufo" >&2; exit 1; }

# --- only look at our own container; report a port clash instead of fixing it ---
if [ $DRY = 0 ]; then
  if ss -ltn 2>/dev/null | awk '{print $4}' | grep -q "^127.0.0.1:$PORT\$"; then
    if ! podman ps -q -f "name=^$NAME\$" | grep -q .; then
      echo "port $PORT is in use by something that is not container '$NAME'. Not touching it." >&2
      podman ps --format '{{.Names}} {{.Ports}}' | grep ":$PORT->" >&2
      exit 1
    fi
  fi
  busy=$(cat /sys/class/drm/card*/device/gpu_busy_percent 2>/dev/null | sort -n | tail -1)
  [ "${busy:-0}" -gt 20 ] 2>/dev/null && echo "warning: GPU is ${busy}% busy; another server may be using it." >&2
  [ -n "$CACHE_DISK_DIR" ] && mkdir -p "$CACHE_DISK_DIR"
fi

# --- build the command ---
set -- podman run --name "$NAME" --device /dev/kfd --device /dev/dri --group-add keep-groups \
  --ulimit memlock=-1 -p "127.0.0.1:$PORT:8080" \
  -v "$GUFO_BUILD":/g:ro,Z -v "$MODEL_DIR":/models:ro
[ -n "$CACHE_DISK_DIR" ] && set -- "$@" -v "$CACHE_DISK_DIR":/cachedisk:Z
if [ $NPU = 1 ]; then
  CHUNK=16384; [ $((CONTEXT * SESSIONS)) -gt 524288 ] && CHUNK=8192
  set -- "$@" --device /dev/accel/accel0 -v "$NPU_DIR/tools/npu":/npu:ro,Z \
    -e GUFO_NPU_DIR=/npu -e GUFO_NPU_WHOLE=1 -e GUFO_TWO_BANK=1 -e "GUFO_PREFILL_CHUNK=$CHUNK"
fi
[ $DETACH = 1 ] && set -- "$@" -d || set -- "$@" --rm
[ "$PAGED" = 1 ] && [ -n "${PAGED_DEBUG:-}" ] && set -- "$@" -e "GUFO_PAGED_KV_DEBUG=$PAGED_DEBUG"
[ -n "${PREEMPT_PARTIAL_MAX_SHARE:-}" ] && set -- "$@" -e "GUFO_PAGED_KV_PREEMPT_PARTIAL_MAX_SHARE=$PREEMPT_PARTIAL_MAX_SHARE"
# Preempt tuning goes through the server's own environment variables; unset ones are not passed.
for v in SMALL_TOKENS MEDIUM_TOKENS SMALL_AFTER_MS AFTER_MS AGING_MS MARGIN MAX_PER_SESSION MAX_PAUSED_S \
         IMMUNE_GRACE_MS FINISH_SOON_MS MAX_PER_MIN MAX_VICTIMS WAIT_SMALL_MS WAIT_MEDIUM_MS WAIT_BIG_MS \
         MAX_SPILL_GIB MAX_WRITE_GIB_PER_DAY ASSUMED_GIBPS; do
  eval "val=\${PREEMPT_$v:-}"
  [ -n "$val" ] && set -- "$@" -e "GUFO_PAGED_KV_PREEMPT_$v=$val"
done
set -- "$@" "$IMAGE" /g/gufo serve --host 0.0.0.0 --port 8080 -j "$SESSIONS" --log-level "$LOG_LEVEL" llm \
  --model "/models/$MODEL" --context "$CONTEXT" --served-model-name "$SERVED_NAME" \
  --speculative "$SPECULATIVE" --draft-tokens "$DRAFT_TOKENS" \
  --cache-ram-bytes "$CACHE_RAM"
[ -n "$CACHE_DISK_DIR" ] && set -- "$@" --cache-disk /cachedisk --cache-disk-bytes "$CACHE_DISK_BYTES"
[ -n "${PREFILL_CHUNK:-}" ] && set -- "$@" --prefill-chunk "$PREFILL_CHUNK"
[ -n "${MAX_PENDING:-}" ] && set -- "$@" --max-pending "$MAX_PENDING"
[ -n "${REQUEST_TIMEOUT_MS:-}" ] && set -- "$@" --request-timeout-ms "$REQUEST_TIMEOUT_MS"
[ "$SPECULATIVE" = mtp ] && set -- "$@" --mtp-model "/models/$MTP_MODEL"
[ "$CONTEXT" -gt 262144 ] 2>/dev/null && set -- "$@" --enable-yarn
[ -n "${TRACE_FILE:-}" ] && set -- "$@" --trace "$TRACE_FILE"
if [ "$PAGED" = 1 ]; then
  set -- "$@" --paged-kv on
  for pair in floor-mib:PAGED_FLOOR_MIB reserve-tokens:PAGED_RESERVE_TOKENS chunk-kib:PAGED_CHUNK_KIB \
              decode-reserve:PAGED_DECODE_RESERVE wait-ms:PAGED_WAIT_MS deadlock-grace-ms:PAGED_DEADLOCK_MS \
              reclaim:PAGED_RECLAIM spill:PAGED_SPILL; do
    eval "val=\${${pair#*:}:-}"
    [ -n "$val" ] && set -- "$@" "--paged-kv-${pair%%:*}" "$val"
  done
fi
if [ "$PREEMPT" = 1 ]; then
  set -- "$@" --paged-kv-preempt on
  [ "$PARTIAL" = 1 ] && set -- "$@" --paged-kv-preempt-partial on
fi
# shellcheck disable=SC2086
[ -n "${EXTRA_ARGS:-}" ] && set -- "$@" $EXTRA_ARGS

echo "profile=$PROFILE context=$CONTEXT sessions=$SESSIONS port=127.0.0.1:$PORT cache-ram=$CACHE_RAM disk=$CACHE_DISK_DIR" >&2
if [ $DRY = 1 ]; then printf '%s\n' "$*"; exit 0; fi
podman rm -f "$NAME" >/dev/null 2>&1   # our own name only
if [ $NPU = 1 ]; then
  FC=$NPU_DIR/tools/npu/fabric-clock.sh
  restore() { podman rm -f "$NAME" >/dev/null 2>&1; pkexec sh -c "sh $FC release; echo auto > /sys/bus/pci/devices/$NPU_PCI/power/control"; }
  trap restore EXIT
  trap 'exit 130' INT TERM
  pkexec sh -c "sh $FC hold && echo on > /sys/bus/pci/devices/$NPU_PCI/power/control" || exit 1
  "$@"
  exit $?
fi
exec "$@"
