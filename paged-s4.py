#!/usr/bin/env python3
"""Startup + growth test: --context 400000 --enable-yarn --sessions 2, GUFO_PAGED_KV off then on.
Usage: python3 -I paged-400k.py"""
import os, json, subprocess, threading, time, urllib.request
D = os.environ.get("PAGED_TREE", "/home/user/gufo-paged"); P="/home/user/gufo-port"; W="/run/media/user/A4EA802BEA7FF7BE/gufo/fn"
NAME="gufo-pc"; PORT=8093; GPU="/sys/class/drm/card0/device"
def gib(p):
    try: return round(int(open(f"{GPU}/{p}").read())/2**30,2)
    except OSError: return None
def logs(): 
    r=subprocess.run(["podman","logs",NAME],capture_output=True,text=True); return r.stdout+r.stderr
def chat(text,tag):
    body={"model":"fn","messages":[{"role":"user","content":f"Session {tag}.\n"+text}],"max_tokens":60,"temperature":0,
          "chat_template_kwargs":{"enable_thinking":False}}
    t=time.time()
    d=json.load(urllib.request.urlopen(urllib.request.Request(f"http://127.0.0.1:{PORT}/v1/chat/completions",
        data=json.dumps(body).encode(),headers={"Content-Type":"application/json"}),timeout=1800))
    return d["usage"]["prompt_tokens"],round(time.time()-t,1)
def run(paged):
    subprocess.run(["podman","rm","-f",NAME],capture_output=True)
    subprocess.run(["podman","run","-d","--name",NAME,"--device","/dev/kfd","--device","/dev/dri","--group-add","keep-groups",
      "--ulimit","memlock=-1","-p",f"127.0.0.1:{PORT}:8080","-e",f"GUFO_PAGED_KV={'1' if paged else '0'}",
      "-v",f"{D}/build/{os.environ.get("PAGED_BUILD", "paged")}:/g:ro,Z","-v",f"{W}:/models:ro","gufo-fork-build","/g/gufo","serve","--host","0.0.0.0","--port","8080","llm",
      "--model","/models/Qwen3.8-Flash-Next-UD-Q4_K_XL-00001-of-00004.gguf","--speculative","mtp",
      "--mtp-model","/models/mtp-Qwen3.8-Flash-Next-shared-Q8_0.gguf","--context","400000","--enable-yarn","--sessions","4",
      "--cache-ram-bytes","2147483648","--served-model-name","fn"],capture_output=True,check=True)
    up=False
    for _ in range(400):
        t=logs()
        if "event=listening" in t: up=True; break
        if not subprocess.run(["podman","ps","-q","-f",f"name={NAME}"],capture_output=True,text=True).stdout.strip(): break
        time.sleep(2)
    t=logs(); print(f"\n=== paged={'on' if paged else 'off'}: {'STARTED' if up else 'DID NOT START'}; gtt idle {gib('mem_info_gtt_used')} GiB")
    if not up:
        print("log tail:\n"+t[-1200:]); subprocess.run(["podman","rm","-f",NAME],capture_output=True); return
    prompt=open(f"{P}/test-prompt.txt").read(); out={}
    def go(tag): out[tag]=chat(prompt,tag)
    th=[threading.Thread(target=go,args=(x,)) for x in "ABCD"]
    [x.start() for x in th]; [x.join() for x in th]
    print("four concurrent ~24k-token requests:",out,"; gtt after",gib('mem_info_gtt_used'),"GiB")
    subprocess.run(["podman","rm","-f",NAME],capture_output=True)
for p in (True,False): run(p)
