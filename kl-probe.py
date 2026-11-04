#!/usr/bin/env python3
"""Final-token KL probe: sends long prompts (>16384 tokens) to a server configured per label and
stores the first generated token's top-20 log-probabilities. Usage: kl-probe.py LABEL [LABEL...]"""
import glob, json, os, subprocess, sys, time, urllib.request

D = os.environ.get("KL_TREE", "/home/user/gufo-port")        # tree holding the build and tools/npu
B = os.environ.get("KL_BUILD", "build/npu")                  # build directory inside it
PROMPTS = os.environ.get("KL_PROMPTS", "/home/user/gufo-port/kl-prompts")
RESULTS = os.environ.get("KL_RESULTS", "/home/user/gufo-port/kl-results")
W = "/run/media/user/A4EA802BEA7FF7BE/gufo/fn"
NPU = {"GUFO_NPU_DIR": "/npu"}
CONF = {
    "G":   {},                                                    # GPU-only, default 4096 chunks
    "G16": {"GUFO_PREFILL_CHUNK": "16384"},                       # GPU-only, 16384 chunks (noise floor)
    "Z":   {**NPU, "GUFO_NPU_SHEXP": "0"},                        # NPU z projection only
    "P":   {**NPU, "GUFO_NPU_SHEXP": "0", "GUFO_NPU_WHOLE": "1", "GUFO_TWO_BANK": "1"},   # two-bank
    "PS":  {**NPU, "GUFO_NPU_WHOLE": "1", "GUFO_TWO_BANK": "1"},  # two-bank + shared expert
}

def make_prompts():
    os.makedirs(PROMPTS, exist_ok=True)
    if glob.glob(f"{PROMPTS}/*.txt"):
        return
    docs = ""
    for f in sorted(glob.glob("/home/user/Desktop/gufo-src/docs/**/*.md", recursive=True)):
        docs += f"\n\n=== {f.split('/')[-1]} ===\n" + open(f, errors="ignore").read()
    code = ""
    for f in sorted(glob.glob("/home/user/Desktop/gufo-src/src/**/*.cpp", recursive=True))[::7]:
        code += f"\n// ===== {f.split('/')[-1]} =====\n" + open(f, errors="ignore").read()
    n = 0
    for source, tag, count in ((docs, "doc", 8), (code, "code", 4)):
        step = max(1, (len(source) - 80000) // count)
        for i in range(count):
            text = source[i * step: i * step + 80000]
            q = "\n\nQuestion: In one sentence, what is the main topic of the text above?"
            open(f"{PROMPTS}/{n:02d}-{tag}.txt", "w").write(text + q)
            n += 1

def run(label):
    env = CONF[label]
    subprocess.run(["podman", "rm", "-f", "gufo-kl"], capture_output=True)
    args = ["podman", "run", "-d", "--name", "gufo-kl", "--device", "/dev/kfd", "--device", "/dev/dri",
            "--device", "/dev/accel/accel0", "--group-add", "keep-groups", "--ulimit", "memlock=-1",
            "-p", "127.0.0.1:8092:8080"]
    for k, v in env.items():
        args += ["-e", f"{k}={v}"]
    args += ["-v", f"{D}/{B}:/g:ro,Z", "-v", f"{D}/tools/npu:/npu:ro,Z", "-v", f"{W}:/models:ro",
             "gufo-fork-build", "/g/gufo", "serve", "--host", "0.0.0.0", "--port", "8080", "llm",
             "--model", "/models/Qwen3.8-Flash-Next-UD-Q4_K_XL-00001-of-00004.gguf",
             "--speculative", "mtp", "--mtp-model", "/models/mtp-Qwen3.8-Flash-Next-shared-Q8_0.gguf",
             "--context", "49152", "--sessions", "1", "--cache-ram-bytes", "2147483648",
             "--served-model-name", "fn"]
    subprocess.run(args, capture_output=True, check=True)
    for _ in range(150):
        log = subprocess.run(["podman", "logs", "gufo-kl"], capture_output=True, text=True)
        if "event=listening" in log.stdout + log.stderr:
            break
        time.sleep(2)
    results = []
    for path in sorted(glob.glob(f"{PROMPTS}/*.txt")):
        body = {"model": "fn", "messages": [{"role": "user", "content": open(path).read()}], "max_tokens": 1,
                "temperature": 0, "logprobs": True, "top_logprobs": 20,
                "chat_template_kwargs": {"enable_thinking": False}}
        try:
            d = json.load(urllib.request.urlopen(urllib.request.Request(
                "http://127.0.0.1:8092/v1/chat/completions", data=json.dumps(body).encode(),
                headers={"Content-Type": "application/json"}), timeout=900))
            top = d["choices"][0]["logprobs"]["content"][0]["top_logprobs"]
            results.append({"prompt": os.path.basename(path), "tokens": d["usage"]["prompt_tokens"],
                            "top": [[t["token"], t["logprob"]] for t in top]})
            print(label, os.path.basename(path), d["usage"]["prompt_tokens"], "tokens", flush=True)
        except Exception as e:
            print(label, os.path.basename(path), "FAILED", repr(e)[:150], flush=True)
            results.append({"prompt": os.path.basename(path), "error": repr(e)[:150]})
    os.makedirs(RESULTS, exist_ok=True)
    json.dump(results, open(f"{RESULTS}/{label}.json", "w"))
    subprocess.run(["podman", "rm", "-f", "gufo-kl"], capture_output=True)

make_prompts()
for label in sys.argv[1:]:
    run(label)
