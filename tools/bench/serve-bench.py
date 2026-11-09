#!/usr/bin/env python3
"""Decode and prefill/decode interference benchmark against a running gufo server.

  serve-bench.py [--url http://127.0.0.1:8080] [--model NAME] [--long-chars 300000]

Phases (nothing else should be using the server):
  decode-1        one session, 1200 generated tokens
  decode-6        six concurrent sessions, 1200 tokens each
  prefill-alone   one cold ~100k-token prompt
  interference    the same cold prompt while four short sessions decode 800 tokens each

Prints one line per phase: total tok/s, per-session tok/s measured on the wall clock (which includes
time spent waiting for other work, unlike the server's own decode_tps), time to first token of the
short requests, and the cold prompt's prefill time.
"""
import argparse, json, random, threading, time, urllib.request

TOPICS = ["a Python function that merges overlapping intervals", "a Rust function that parses a CSV line with quotes",
          "a SQL query that ranks employees by salary per department", "a JavaScript debounce function with tests",
          "a C function that reverses a linked list", "a Go function that fans out HTTP requests"]


def post(url, model, content, max_tokens, results, i):
    body = {"model": model, "max_tokens": max_tokens, "stream": True, "temperature": 0,
            "stream_options": {"include_usage": True},
            "messages": [{"role": "user", "content": content}],
            "chat_template_kwargs": {"enable_thinking": False}}
    req = urllib.request.Request(url + "/v1/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    t0 = time.time()
    first = None
    tokens = 0
    with urllib.request.urlopen(req, timeout=1800) as resp:
        for raw in resp:
            line = raw.decode().strip()
            if not line.startswith("data:") or line == "data: [DONE]":
                continue
            chunk = json.loads(line[5:])
            if chunk.get("usage"):
                tokens = chunk["usage"].get("completion_tokens", tokens)
            for choice in chunk.get("choices", []):
                if (choice.get("delta") or {}).get("content") and first is None:
                    first = time.time() - t0
    results[i] = {"wall": time.time() - t0, "ttft": first, "tokens": tokens}


def run(url, model, prompts, max_tokens):
    results = [None] * len(prompts)
    threads = [threading.Thread(target=post, args=(url, model, p, max_tokens, results, i)) for i, p in enumerate(prompts)]
    t0 = time.time()
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    return time.time() - t0, results


def code_prompt(i, tag):
    return ("Write a long, complete program containing many functions with comments (at least 200 lines) that includes %s. "
            "Output only code. Run %s-%d." % (TOPICS[i % len(TOPICS)], tag, i))


def long_prompt(chars, seed):
    r = random.Random(seed)
    syl = ["ka", "to", "mi", "re", "su", "lan", "por", "del", "vi", "nor", "qua", "zen", "bru", "fol", "gim", "han"]
    words = ["".join(r.choice(syl) for _ in range(r.randint(1, 3))) for _ in range(4000)]
    parts, n = [], 0
    while n < chars:
        line = " ".join(r.choice(words) for _ in range(14)) + "."
        parts.append(line)
        n += len(line) + 1
    return "\n".join(parts) + "\n\nIn one sentence: what is the most frequent word above?"


def summarize(name, wall, results, extra=""):
    toks = sum(r["tokens"] for r in results)
    ttft = [r["ttft"] for r in results if r["ttft"] is not None]
    per = [r["tokens"] / r["wall"] for r in results if r["tokens"]]
    print("%-14s wall=%6.1fs  total=%6.1f tok/s  per-session(wall)=%s  ttft(max)=%s %s" % (
        name, wall, toks / wall if wall else 0, ",".join("%.1f" % p for p in per) or "-",
        "%.1fs" % max(ttft) if ttft else "-", extra), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8080")
    ap.add_argument("--model", default="Qwen3.8 Flash Next 400k")
    ap.add_argument("--long-chars", type=int, default=300000)
    ap.add_argument("--seed", type=int, default=int(time.time()) % 100000)
    a = ap.parse_args()
    wall, res = run(a.url, a.model, [code_prompt(0, "d1-%d" % a.seed)], 1200)
    summarize("decode-1", wall, res)
    wall, res = run(a.url, a.model, [code_prompt(i, "d6-%d" % a.seed) for i in range(6)], 1200)
    summarize("decode-6", wall, res)
    wall, res = run(a.url, a.model, [long_prompt(a.long_chars, a.seed)], 8)
    summarize("prefill-alone", wall, res, "prefill=%.1fs" % wall)
    holder = {}

    def cold():
        w, r = run(a.url, a.model, [long_prompt(a.long_chars, a.seed + 1)], 8)
        holder["wall"] = w

    th = threading.Thread(target=cold)
    th.start()
    time.sleep(6)
    wall, res = run(a.url, a.model, [code_prompt(i, "if-%d" % a.seed) for i in range(4)], 800)
    th.join()
    summarize("interference", wall, res, "cold-prefill=%.1fs" % holder.get("wall", 0))


if __name__ == "__main__":
    main()
