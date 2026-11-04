#!/bin/sh
# usage: serve-test.sh <label> [podman -e options...]   (needs the NPU env/clock set by the caller)
LABEL=$1; shift
W=/run/media/user/A4EA802BEA7FF7BE/gufo/fn
D=/home/user/gufo-port
podman rm -f gufo-t >/dev/null 2>&1
podman run -d --name gufo-t --device /dev/kfd --device /dev/dri --device /dev/accel/accel0 --group-add keep-groups --ulimit memlock=-1 \
  -p 127.0.0.1:8090:8080 "$@" -v $D/build/npu:/g:ro,Z -v $D/tools/npu:/npu:ro,Z -v $W:/models:ro gufo-fork-build \
  /g/gufo serve --host 0.0.0.0 --port 8080 llm --model /models/Qwen3.8-Flash-Next-UD-Q4_K_XL-00001-of-00004.gguf \
  --speculative mtp --mtp-model /models/mtp-Qwen3.8-Flash-Next-shared-Q8_0.gguf \
  --context 32768 --sessions 1 --cache-ram-bytes 2147483648 --served-model-name fn >/dev/null
for i in $(seq 1 120); do podman logs gufo-t 2>&1 | grep -q 'event=listening' && break; sleep 2; done
python3 -I - "$LABEL" <<'PY'
import json, sys, time, urllib.request
label=sys.argv[1]
prompt=open('/home/user/gufo-port/test-prompt.txt').read()
body={"model":"fn","messages":[{"role":"user","content":prompt}],"max_tokens":80,"temperature":0,"chat_template_kwargs":{"enable_thinking":False}}
def one(tag):
  b=dict(body); b["messages"]=[{"role":"user","content":"Session %s.\n"%tag+prompt}]
  t=time.time()
  d=json.load(urllib.request.urlopen(urllib.request.Request("http://127.0.0.1:8090/v1/chat/completions",data=json.dumps(b).encode(),headers={"Content-Type":"application/json"}),timeout=900))
  return d,time.time()-t
one("warmup")
t=time.time()
d=json.load(urllib.request.urlopen(urllib.request.Request("http://127.0.0.1:8090/v1/chat/completions",data=json.dumps(body).encode(),headers={"Content-Type":"application/json"}),timeout=900))
tm=d.get("timings",{})
txt=d["choices"][0]["message"]["content"]
open('/home/user/gufo-port/out-%s.txt'%label,'w').write(txt)
print(label,"prompt_tokens=%d"%d["usage"]["prompt_tokens"],"prefill=%.0f tok/s"%tm.get("prompt_per_second",0),"wall=%.1fs"%(time.time()-t))
print(txt[:300].replace("\n"," "))
PY
podman logs gufo-t 2>&1 | grep -E 'two-bank|Fault|rror' | sort | uniq -c | head -5
podman rm -f gufo-t >/dev/null 2>&1
