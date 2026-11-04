#!/usr/bin/env python3
"""Forced-shortage test for paged KV. Phase 0 loads the model to measure free device memory; phase 1
restarts with GUFO_PAGED_KV_FLOOR_MIB set so only ~HEADROOM_GIB of KV can still be mapped, then checks:
  a) a short request still works
  b) a ~24k-token prompt is refused at the start with a clear message (no compute wasted)
  c) a long generation ends early, with the text so far, not an error
  d) the server still answers afterwards
Usage: python3 -I paged-shortage.py [headroom_gib]"""
import os, json, subprocess, sys, time, urllib.request, urllib.error
D = os.environ.get("PAGED_TREE", "/home/user/gufo-paged"); P="/home/user/gufo-port"; W="/run/media/user/A4EA802BEA7FF7BE/gufo/fn"
NAME="gufo-pc"; PORT=8093; GPU="/sys/class/drm/card0/device"
HEADROOM=float(sys.argv[1]) if len(sys.argv)>1 else 0.15
def rd(p): return int(open(f"{GPU}/{p}").read())
def logs():
    r=subprocess.run(["podman","logs",NAME],capture_output=True,text=True); return r.stdout+r.stderr
def start(floor_mib):
    subprocess.run(["podman","rm","-f",NAME],capture_output=True)
    env=["-e","GUFO_PAGED_KV=1"]+(["-e",f"GUFO_PAGED_KV_FLOOR_MIB={floor_mib}"] if floor_mib is not None else [])
    subprocess.run(["podman","run","-d","--name",NAME,"--device","/dev/kfd","--device","/dev/dri","--group-add","keep-groups",
      "--ulimit","memlock=-1","-p",f"127.0.0.1:{PORT}:8080",*env,"-v",f"{D}/build/{os.environ.get("PAGED_BUILD", "paged")}:/g:ro,Z","-v",f"{W}:/models:ro",
      "gufo-fork-build","/g/gufo","serve","--host","0.0.0.0","--port","8080","llm",
      "--model","/models/Qwen3.8-Flash-Next-UD-Q4_K_XL-00001-of-00004.gguf","--speculative","mtp",
      "--mtp-model","/models/mtp-Qwen3.8-Flash-Next-shared-Q8_0.gguf","--context","49152","--sessions","1",
      "--cache-ram-bytes","2147483648","--served-model-name","fn"],capture_output=True,check=True)
    for _ in range(300):
        if "event=listening" in logs(): return True
        time.sleep(2)
    return False
def chat(content,max_tokens):
    body={"model":"fn","messages":[{"role":"user","content":content}],"max_tokens":max_tokens,"temperature":0,
          "chat_template_kwargs":{"enable_thinking":False}}
    t=time.time()
    try:
        d=json.load(urllib.request.urlopen(urllib.request.Request(f"http://127.0.0.1:{PORT}/v1/chat/completions",
            data=json.dumps(body).encode(),headers={"Content-Type":"application/json"}),timeout=1800))
        c=d["choices"][0]
        return {"ok":True,"finish":c.get("finish_reason"),"completion_tokens":d["usage"]["completion_tokens"],
                "text_tail":c["message"]["content"][-60:],"wall":round(time.time()-t,1)}
    except urllib.error.HTTPError as e:
        return {"ok":False,"http":e.code,"body":e.read().decode()[:300],"wall":round(time.time()-t,1)}
    except Exception as e:
        return {"ok":False,"error":repr(e)[:200],"wall":round(time.time()-t,1)}
def complete(prompt,max_tokens):
    body={"model":"fn","prompt":prompt,"max_tokens":max_tokens,"temperature":0,"ignore_eos":True}
    t=time.time()
    try:
        d=json.load(urllib.request.urlopen(urllib.request.Request(f"http://127.0.0.1:{PORT}/v1/completions",
            data=json.dumps(body).encode(),headers={"Content-Type":"application/json"}),timeout=3000))
        c=d["choices"][0]
        return {"ok":True,"finish":c.get("finish_reason"),"completion_tokens":d["usage"]["completion_tokens"],
                "text_tail":c["text"][-40:],"wall":round(time.time()-t,1)}
    except urllib.error.HTTPError as e:
        return {"ok":False,"http":e.code,"body":e.read().decode()[:300],"wall":round(time.time()-t,1)}
    except Exception as e:
        return {"ok":False,"error":repr(e)[:200],"wall":round(time.time()-t,1)}
# phase 0
assert start(None), "phase 0 did not start"
free_mib=(rd("mem_info_gtt_total")-rd("mem_info_gtt_used"))//2**20
subprocess.run(["podman","rm","-f",NAME],capture_output=True)
floor=int(free_mib-HEADROOM*1024)
print(f"phase 0: gtt free after load ~{free_mib} MiB -> floor {floor} MiB (~{HEADROOM} GiB of KV may still be mapped)",flush=True)
# phase 1
assert start(floor), "phase 1 did not start"
prompt=open(f"{P}/test-prompt.txt").read()
print("a) short request  :",chat("Name three uses of a hash map, one line each.",60),flush=True)
print("b) 24k prompt     :",chat(prompt,40),flush=True)
print("c) long generation:",complete("Counting upward, one number per line:\n1\n2\n3\n4\n5\n",30000),flush=True)
print("d) after          :",chat("Say hello in one short sentence.",20),flush=True)
print("\nserver log lines:")
for l in logs().splitlines():
    if "event=prompt_reservation_failed" in l or "event=decode_stopped_no_memory" in l or "paged KV" in l:
        print("  ",l[:260])
print("container alive:",bool(subprocess.run(["podman","ps","-q","-f",f"name={NAME}"],capture_output=True,text=True).stdout.strip()))
subprocess.run(["podman","rm","-f",NAME],capture_output=True)
