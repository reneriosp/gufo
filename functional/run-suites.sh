#!/bin/sh
# usage: [SPEC=mtp|off] run-suites.sh <record|compare> <outdir> <bindir> [baseline-dir]    (Flash-Next Q4_K_XL; default SPEC=mtp)
MODE=$1; OUT=$2; export PG_BIN=$3; BASE=$4
D=$(cd "$(dirname "$0")/.." && pwd)   # repository root
SUITES="--suite long-context --suite batch --suite state-edges --suite prefill-scheduling --suite cache --suite conversation --suite tools --suite image-inputs --suite logprobs"
if [ "${SPEC:-mtp}" = off ]; then SPECARGS="--speculative off"; else SPECARGS="--speculative mtp --mtp-model /models/mtp-Qwen3.8-Flash-Next-shared-Q8_0.gguf"; fi
if [ "$MODE" = record ]; then FLAG="--record-baseline"; else FLAG="--baseline $BASE"; fi
exec $D/.venv/bin/python $D/tests/functional/run.py --output "$OUT" --sampling-preset qwen38 --tier pr $FLAG $SUITES -- \
  $D/functional/podman-gufo.sh serve llm --model /models/Qwen3.8-Flash-Next-UD-Q4_K_XL-00001-of-00004.gguf \
  --mmproj /models/mmproj-BF16.gguf $SPECARGS \
  --context 32768 --sessions 4
