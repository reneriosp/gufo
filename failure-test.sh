#!/bin/sh
# Starts the NPU server with a forced NPU failure after N submissions, sends two long requests,
# and reports what each returned (the first must fail explicitly, the second must work on the GPU).
FAIL=$1
W=/run/media/user/A4EA802BEA7FF7BE/gufo/fn; D=/home/user/gufo-port
podman rm -f gufo-t >/dev/null 2>&1
podman run -d --name gufo-t --device /dev/kfd --device /dev/dri --device /dev/accel/accel0 --group-add keep-groups --ulimit memlock=-1 \
  -p 127.0.0.1:8090:8080 -e GUFO_NPU_DIR=/npu -e GUFO_NPU_WHOLE=1 -e GUFO_TWO_BANK=1 -e GUFO_NPU_TEST_FAIL_AFTER=$FAIL \
  -v $D/build/npu:/g:ro,Z -v $D/tools/npu:/npu:ro,Z -v $W:/models:ro gufo-fork-build \
  /g/gufo serve --host 0.0.0.0 --port 8080 llm --model /models/Qwen3.8-Flash-Next-UD-Q4_K_XL-00001-of-00004.gguf \
  --speculative mtp --mtp-model /models/mtp-Qwen3.8-Flash-Next-shared-Q8_0.gguf \
  --context 32768 --sessions 1 --cache-ram-bytes 2147483648 --served-model-name fn >/dev/null
for i in $(seq 1 120); do podman logs gufo-t 2>&1 | grep -q 'event=listening' && break; sleep 2; done
podman logs gufo-t 2>&1 | grep -E 'two-bank' | head -2
python3 -I - <<'PY'
import json, urllib.request, urllib.error
prompt=open('/home/user/gufo-port/test-prompt.txt').read()
def ask(tag):
    b={"model":"fn","messages":[{"role":"user","content":"Session %s.\n"%tag+prompt}],"max_tokens":40,"temperature":0,"chat_template_kwargs":{"enable_thinking":False}}
    try:
        d=json.load(urllib.request.urlopen(urllib.request.Request("http://127.0.0.1:8090/v1/chat/completions",data=json.dumps(b).encode(),headers={"Content-Type":"application/json"}),timeout=600))
        return "OK: "+d["choices"][0]["message"]["content"][:90].replace("\n"," ")
    except urllib.error.HTTPError as e:
        return "HTTP %d: %s"%(e.code, e.read()[:200].decode(errors="replace"))
    except Exception as e:
        return "ERR: %r"%e
for t in ("one","two","three"):
    print("request",t,"->",ask(t))
PY
echo "--- server log (errors):"; podman logs gufo-t 2>&1 | grep -iE 'NPU failed|discard|error|device_lost' | sort | uniq -c | head -5 | cut -c1-200
echo "--- container alive: $(podman ps --format '{{.Names}}' | grep -c gufo-t)"
podman rm -f gufo-t >/dev/null 2>&1
