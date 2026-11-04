#!/bin/sh
# Gufo 0.28.1 launcher (with the optional NPU port). With --npu the fabric clock is held and the
# NPU kept awake only while the server runs; both are restored on exit.
# usage: run-gufo.sh [--npu] [context] [sessions]    (defaults 131072 and 1; server on 127.0.0.1:8080)
# Default is plain upstream behaviour: NPU OFF, no root needed. --npu turns the NPU path on and asks for root
# (pkexec) to hold the fabric clock and keep the NPU awake while the server runs.
# Two-bank prefill needs a bigger scratch footprint with 16384-token chunks, which does not leave room for
# two 400k sessions (measured: load fails). Above 524288 context-tokens in total (262144 x 2 loads with 16384, 400000 x 2 does not) the chunk is 8192 (about
# -1% prefill speed); --enable-yarn is added above the native 262144 context.
set -u
D=/home/user/gufo-port
W=/run/media/user/A4EA802BEA7FF7BE/gufo/fn
NPU=0
if [ "${1:-}" = "--npu" ]; then NPU=1; shift; fi
CTX=${1:-131072}
SESSIONS=${2:-1}
CHUNK=16384
[ $((CTX * SESSIONS)) -gt 524288 ] && CHUNK=8192
YARN=
[ "$CTX" -gt 262144 ] && YARN=--enable-yarn
NPU_PCI=0000:68:00.1
FC=$D/tools/npu/fabric-clock.sh
[ -d "$W" ] || { echo "Windows drive not mounted: udisksctl mount -b /dev/disk/by-uuid/A4EA802BEA7FF7BE -o ro" >&2; exit 1; }
restore() {
  podman rm -f gufo-port >/dev/null 2>&1
  [ "$NPU" = 1 ] && pkexec sh -c "sh $FC release; echo auto > /sys/bus/pci/devices/$NPU_PCI/power/control"
}
trap restore EXIT
trap 'exit 130' INT TERM
if [ "$NPU" = 1 ]; then
  pkexec sh -c "sh $FC hold && echo on > /sys/bus/pci/devices/$NPU_PCI/power/control" || exit 1
  NPU_ENV="-e GUFO_NPU_DIR=/npu -e GUFO_NPU_WHOLE=1 -e GUFO_TWO_BANK=1 -e GUFO_PREFILL_CHUNK=$CHUNK"
else
  NPU_ENV=
fi
podman rm -f gufo-port >/dev/null 2>&1
podman run --rm --name gufo-port \
  --device /dev/kfd --device /dev/dri --device /dev/accel/accel0 \
  --group-add keep-groups --ulimit memlock=-1 \
  -p 127.0.0.1:8080:8080 \
  $NPU_ENV \
  -v "$D/build/npu":/g:ro,Z -v "$D/tools/npu":/npu:ro,Z -v "$W":/models:ro \
  gufo-fork-build /g/gufo serve --host 0.0.0.0 --port 8080 llm \
  --model /models/Qwen3.8-Flash-Next-UD-Q4_K_XL-00001-of-00004.gguf \
  --speculative mtp --mtp-model /models/mtp-Qwen3.8-Flash-Next-shared-Q8_0.gguf \
  --context "$CTX" --sessions "$SESSIONS" $YARN --cache-ram-bytes 2147483648 \
  --served-model-name "Qwen3.8 Flash Next"
