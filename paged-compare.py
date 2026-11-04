#!/usr/bin/env python3
"""Paged-KV check: the same greedy requests against the same binary with GUFO_PAGED_KV off and on.

Usage: python3 -I paged-compare.py [context]

Requests (temperature 0, MTP on):
  short    a short prompt
  long1    a ~20k-token prompt
  long1b   the same prompt again (continuation-cache restore path)
  follow   long1's conversation plus a follow-up turn (partial-prefix restore)
Greedy text must match byte for byte (the memory layout does not change), and the first token's
top-20 log-probs must match. Memory is read from the GPU's GTT counter after each request.
"""
import json, os, subprocess, sys, time, urllib.request

D = os.environ.get("PAGED_TREE", "/home/user/gufo-paged")
P = "/home/user/gufo-port"
W = "/run/media/user/A4EA802BEA7FF7BE/gufo/fn"
CTX = sys.argv[1] if len(sys.argv) > 1 else "49152"
NPU = os.environ.get("PAGED_COMPARE_NPU") == "1"   # also run the NPU two-bank path (see run-paged-npu-check.sh)
PORT = 8093
NAME = "gufo-pc"
GPU = "/sys/class/drm/card0/device"
OUT = f"{D}/paged-compare"


def gib(path):
    try:
        return int(open(f"{GPU}/{path}").read()) / 2**30
    except OSError:
        return float("nan")


def mem():
    return {"gtt": round(gib("mem_info_gtt_used"), 2), "vram": round(gib("mem_info_vram_used"), 2)}


def chat(messages, max_tokens=120, logprobs=False):
    body = {"model": "fn", "messages": messages, "max_tokens": max_tokens, "temperature": 0,
            "chat_template_kwargs": {"enable_thinking": False}}
    if logprobs:
        body.update({"logprobs": True, "top_logprobs": 20})
    t = time.time()
    d = json.load(urllib.request.urlopen(urllib.request.Request(
        f"http://127.0.0.1:{PORT}/v1/chat/completions", data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"}), timeout=1800))
    return d, time.time() - t


def run(label, paged):
    subprocess.run(["podman", "rm", "-f", NAME], capture_output=True)
    args = ["podman", "run", "-d", "--name", NAME, "--device", "/dev/kfd", "--device", "/dev/dri",
            "--group-add", "keep-groups", "--ulimit", "memlock=-1", "-p", f"127.0.0.1:{PORT}:8080",
            "-e", f"GUFO_PAGED_KV={'1' if paged else '0'}"]
    if NPU:
        args += ["--device", "/dev/accel/accel0", "-e", "GUFO_NPU_DIR=/npu", "-e", "GUFO_NPU_WHOLE=1",
                 "-e", "GUFO_TWO_BANK=1", "-e", "GUFO_PREFILL_CHUNK=16384", "-v", f"{D}/tools/npu:/npu:ro,Z"]
    args += ["-v", f"{D}/build/{os.environ.get("PAGED_BUILD", "paged")}:/g:ro,Z", "-v", f"{W}:/models:ro", "gufo-fork-build",
            "/g/gufo", "serve", "--host", "0.0.0.0", "--port", "8080", "llm",
            "--model", "/models/Qwen3.8-Flash-Next-UD-Q4_K_XL-00001-of-00004.gguf",
            "--speculative", "mtp", "--mtp-model", "/models/mtp-Qwen3.8-Flash-Next-shared-Q8_0.gguf",
            "--context", CTX, "--sessions", "1", "--cache-ram-bytes", "2147483648",
            "--served-model-name", "fn"]
    subprocess.run(args, capture_output=True, check=True)
    up = False
    for _ in range(300):
        log = subprocess.run(["podman", "logs", NAME], capture_output=True, text=True)
        text = log.stdout + log.stderr
        if "event=listening" in text:
            up = True
            break
        if subprocess.run(["podman", "ps", "-q", "-f", f"name={NAME}"], capture_output=True,
                          text=True).stdout.strip() == "":
            break
        time.sleep(2)
    log = subprocess.run(["podman", "logs", NAME], capture_output=True, text=True)
    text = log.stdout + log.stderr
    res = {"label": label, "paged": paged, "started": up,
           "paged_line": [l for l in text.splitlines() if "paged KV" in l][:3],
           "mem_idle": mem(), "requests": {}}
    if not up:
        res["log_tail"] = text[-1500:]
        return res
    long_prompt = open(f"{P}/test-prompt.txt").read()
    seq = [("short", [{"role": "user", "content": "Name three uses of a hash map, one line each."}], True),
           ("long1", [{"role": "user", "content": long_prompt}], True),
           ("long1b", [{"role": "user", "content": long_prompt}], True)]
    first_reply = None
    for name, msgs, lp in seq:
        try:
            d, wall = chat(msgs, logprobs=lp)
            txt = d["choices"][0]["message"]["content"]
            if name == "long1":
                first_reply = txt
            top = None
            if lp and d["choices"][0].get("logprobs"):
                top = [[t["token"], t["logprob"]] for t in d["choices"][0]["logprobs"]["content"][0]["top_logprobs"]]
            res["requests"][name] = {"text": txt, "prompt_tokens": d["usage"]["prompt_tokens"],
                                     "completion_tokens": d["usage"]["completion_tokens"],
                                     "wall": round(wall, 1), "top": top, "mem": mem()}
        except Exception as e:  # keep going; the comparison reports it
            res["requests"][name] = {"error": repr(e)[:200], "mem": mem()}
    if first_reply is not None:
        msgs = [{"role": "user", "content": long_prompt}, {"role": "assistant", "content": first_reply},
                {"role": "user", "content": "Now answer again in exactly five words."}]
        try:
            d, wall = chat(msgs)
            res["requests"]["follow"] = {"text": d["choices"][0]["message"]["content"],
                                         "prompt_tokens": d["usage"]["prompt_tokens"],
                                         "wall": round(wall, 1), "mem": mem()}
        except Exception as e:
            res["requests"]["follow"] = {"error": repr(e)[:200], "mem": mem()}
    res["log_tail"] = text[-600:]
    subprocess.run(["podman", "rm", "-f", NAME], capture_output=True)
    return res


def main():
    os.makedirs(OUT, exist_ok=True)
    results = {}
    for label, paged in (("off", False), ("on", True)):
        r = run(label, paged)
        json.dump(r, open(f"{OUT}/{label}.json", "w"), indent=1)
        results[label] = r
        print(label, "started" if r["started"] else "FAILED TO START", r["paged_line"], "idle", r["mem_idle"], flush=True)
        for k, v in r["requests"].items():
            print("  ", k, v.get("error") or f"{v['prompt_tokens']} prompt tok, {v['wall']} s, mem {v['mem']}", flush=True)
    off, on = results["off"]["requests"], results["on"]["requests"]
    print("\nCOMPARISON (paged vs unpaged)")
    ok = True
    for k in off:
        a, b = off.get(k, {}), on.get(k, {})
        if "error" in a or "error" in b:
            print(f"  {k}: ERROR off={a.get('error')} on={b.get('error')}")
            ok = False
            continue
        same_text = a["text"] == b["text"]
        same_top = a.get("top") == b.get("top")
        ok = ok and same_text and same_top
        print(f"  {k}: text {'IDENTICAL' if same_text else 'DIFFERENT'}, first-token top-20 {'identical' if same_top else 'DIFFERENT'}")
    print("RESULT:", "PASS" if ok else "FAIL")


main()
