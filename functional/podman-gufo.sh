#!/bin/sh
# Lets upstream's tests/functional/run.py drive a gufo binary that lives in the build container.
# run.py calls:  podman-gufo.sh serve --host 127.0.0.1 --port N llm --model /models/... [--cache-disk DIR ...]
# PG_BIN = host directory holding the `gufo` binary; PG_MODEL_DIR = directory holding the model; PG_ENV = extra podman flags, e.g. "-e GUFO_NPU_DIR=/npu".
BIN=${PG_BIN:?set PG_BIN to the build directory that holds gufo}
APP=$(cd "$(dirname "$0")/.." && pwd)   # repository root
W=${PG_MODEL_DIR:?set PG_MODEL_DIR to the directory that holds the GGUF files}
mounts=""; prev=""
for a in "$@"; do
  if [ "$prev" = "--cache-disk" ]; then mkdir -p "$a"; mounts="$mounts -v $a:$a:Z"; fi
  prev=$a
done
exec podman run --rm --name "gufo-fn-$$" --network host --device /dev/kfd --device /dev/dri --device /dev/accel/accel0 \
  --group-add keep-groups --ulimit memlock=-1 ${PG_ENV:-} -v "$BIN":/g:ro,Z -v "$APP"/tools/npu:/npu:ro,Z \
  -v "$W":/models:ro $mounts gufo-fork-build /g/gufo "$@"
