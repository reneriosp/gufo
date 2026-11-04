#!/bin/sh
# Starts the NPU server with a forced NPU failure after N submissions, sends three long requests,
# and reports what each returned. With the GPU retry (L-REL-2) all three must succeed: the chunk
# that hits the fault is run again on the GPU (the log says "retried on the GPU"), and the later
# requests run on the GPU path. Without a usable retry backup the first request fails explicitly.
# usage: failure-test.sh N [tree] [build dir]   (defaults: this tree, build/base)
# N is the number of NPU submissions after which the NPU is marked failed (XRT-level fault). To
# exercise the invalid-result path instead (a conversion kernel flags the pass), run
#   INVALID=k failure-test.sh 1000000 ...
# which reports an invalid result on the k-th NPU pass (counted from 0). NONPU=1 starts the same server
# with no NPU at all (the GPU-only control whose text the retried request must equal).
FAIL=$1
W=/run/media/user/A4EA802BEA7FF7BE/gufo/fn; D=${2:-/home/user/gufo-merge}; B=${3:-build/base}
if [ -n "$NONPU" ]; then NPU_ENV=""; else
  NPU_ENV="-e GUFO_NPU_DIR=/npu -e GUFO_NPU_WHOLE=1 -e GUFO_TWO_BANK=1 -e GUFO_NPU_TEST_FAIL_AFTER=$FAIL ${INVALID:+-e GUFO_NPU_TEST_INVALID_PASS=$INVALID}"; fi
podman rm -f gufo-t >/dev/null 2>&1
podman run -d --name gufo-t --device /dev/kfd --device /dev/dri --device /dev/accel/accel0 --group-add keep-groups --ulimit memlock=-1 \
  -p 127.0.0.1:8090:8080 $NPU_ENV \
  -v $D/$B:/g:ro,Z -v $D/tools/npu:/npu:ro,Z -v $W:/models:ro gufo-fork-build \
  /g/gufo serve --host 0.0.0.0 --port 8080 llm --model /models/Qwen3.8-Flash-Next-UD-Q4_K_XL-00001-of-00004.gguf \
  --speculative mtp --mtp-model /models/mtp-Qwen3.8-Flash-Next-shared-Q8_0.gguf \
  --context 32768 --sessions 1 --cache-ram-bytes 2147483648 --served-model-name fn >/dev/null
for i in $(seq 1 120); do podman logs gufo-t 2>&1 | grep -q 'event=listening' && break; sleep 2; done
podman logs gufo-t 2>&1 | grep -E 'two-bank' | head -2
python3 -I - <<'PY'
import json, urllib.request, urllib.error
prompt=open('/home/user/gufo-port/test-prompt.txt').read()  # local file kept in the original tree
def ask(tag):
    b={"model":"fn","messages":[{"role":"user","content":"Session %s.\n"%tag+prompt}],"max_tokens":40,"temperature":0,"chat_template_kwargs":{"enable_thinking":False}}
    try:
        d=json.load(urllib.request.urlopen(urllib.request.Request("http://127.0.0.1:8090/v1/chat/completions",data=json.dumps(b).encode(),headers={"Content-Type":"application/json"}),timeout=600))
        return "OK: "+d["choices"][0]["message"]["content"][:200].replace("\n"," ")
    except urllib.error.HTTPError as e:
        return "HTTP %d: %s"%(e.code, e.read()[:200].decode(errors="replace"))
    except Exception as e:
        return "ERR: %r"%e
for t in ("one","two","three"):
    print("request",t,"->",ask(t))
PY
echo "--- server log (errors):"; podman logs gufo-t 2>&1 | grep -iE 'NPU failed|NPU produced|discard|retried on the GPU|retry|error|device_lost' | sort | uniq -c | head -5 | cut -c1-200
echo "--- container alive: $(podman ps --format '{{.Names}}' | grep -c gufo-t)"
podman rm -f gufo-t >/dev/null 2>&1
