#!/bin/sh
# Starts the NPU port server like run-gufo.sh would, reports memory, prefill and decode speed, stops it.
D=/home/user/gufo-port; W=/run/media/user/A4EA802BEA7FF7BE/gufo/fn
podman rm -f gufo-t >/dev/null 2>&1
podman run -d --name gufo-t --device /dev/kfd --device /dev/dri --device /dev/accel/accel0 --group-add keep-groups --ulimit memlock=-1 \
  -p 127.0.0.1:8090:8080 -e GUFO_NPU_DIR=/npu -e GUFO_NPU_WHOLE=1 -e GUFO_TWO_BANK=1 -e GUFO_NPU_SHEXP=0 \
  -v $D/build/npu:/g:ro,Z -v $D/tools/npu:/npu:ro,Z -v $W:/models:ro gufo-fork-build \
  /g/gufo serve --host 0.0.0.0 --port 8080 llm --model /models/Qwen3.8-Flash-Next-UD-Q4_K_XL-00001-of-00004.gguf \
  --speculative mtp --mtp-model /models/mtp-Qwen3.8-Flash-Next-shared-Q8_0.gguf \
  --context 131072 --sessions 1 --cache-ram-bytes 2147483648 --served-model-name fn >/dev/null
for i in $(seq 1 120); do podman logs gufo-t 2>&1 | grep -q 'event=listening' && break; sleep 2; done
podman logs gufo-t 2>&1 | grep -E 'load_completed' | sed -E 's/.*(elapsed_ms=[0-9]+).*(host_available_mib=[0-9]+) (gpu_device_used_mib=[0-9]+) (gpu_device_total_mib=[0-9]+).*/\1 \2 \3 \4/' | head -2
python3 -I - <<'PY'
import json, time, urllib.request
def chat(content, n):
    b={"model":"fn","messages":[{"role":"user","content":content}],"max_tokens":n,"temperature":0.7,"chat_template_kwargs":{"enable_thinking":False}}
    d=json.load(urllib.request.urlopen(urllib.request.Request("http://127.0.0.1:8090/v1/chat/completions",data=json.dumps(b).encode(),headers={"Content-Type":"application/json"}),timeout=900))
    return d
chat("Say hi.",16)
for i in range(3):
    d=chat("Write a complete Python implementation of a B-tree with insertion, deletion and search, with type hints and tests. No commentary. (%d)"%i,1200)
    t=d["timings"]; print("decode %.1f tok/s  accepted %s/%s"%(t["predicted_per_second"],d["usage"].get("draft_tokens_accepted"),d["usage"].get("draft_tokens")))
PY
podman logs gufo-t 2>&1 | grep -E 'Fault|rror' | head -3
free -g | sed -n 2p
podman rm -f gufo-t >/dev/null 2>&1
