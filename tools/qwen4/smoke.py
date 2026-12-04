#!/usr/bin/env python3
"""Smoke test for a running Qwen4-35B-A3B server (OpenAI-compatible endpoint).

    python3 tools/qwen4/smoke.py --url http://127.0.0.1:8082 [--needle-lines 900] [--skip vision,needle]

Checks, each printed as PASS/FAIL with the numbers behind it:
  basic      a one-sentence answer, effort off
  levels     low / high / xhigh / off on a counting question: all reach 130, off reasons 0 tokens,
             low reasons no more than xhigh
  code       a code answer with MTP: decode tok/s and draft acceptance
  tools      a function call with arguments, then the tool-result round trip
  multiturn  turn 2 reuses turn 1's prompt from the cache (preserved reasoning keeps it stable)
  vision     a synthetic red / blue / yellow-circle image is described
  needle     a hidden passphrase in a long prompt is found; prefill and decode speed at that depth

Only the standard library is used. Exit status is the number of failed checks.
"""
import argparse
import base64
import json
import random
import struct
import sys
import time
import urllib.error
import urllib.request
import zlib


def post(url, body, timeout=1800):
    request = urllib.request.Request(
        url + "/v1/chat/completions",
        json.dumps(body).encode(),
        {"Content-Type": "application/json"},
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return json.load(response)
    except urllib.error.HTTPError as error:
        raise RuntimeError(f"HTTP {error.code}: {error.read().decode()[:300]}")


def get(url, path):
    with urllib.request.urlopen(url + path, timeout=30) as response:
        return json.load(response)


def png_flag(size=224):
    rows = []
    half, radius = size // 2, size * 40 // 224
    for y in range(size):
        row = bytearray([0])
        for x in range(size):
            if (x - half) ** 2 + (y - half) ** 2 < radius**2:
                row += bytes((255, 220, 0))
            elif x < half:
                row += bytes((220, 20, 20))
            else:
                row += bytes((20, 40, 220))
        rows.append(bytes(row))

    def chunk(tag, data):
        body = struct.pack(">I", len(data)) + tag + data
        return body + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)

    return (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", struct.pack(">IIBBBBB", size, size, 8, 2, 0, 0, 0))
        + chunk(b"IDAT", zlib.compress(b"".join(rows)))
        + chunk(b"IEND", b"")
    )


class Run:
    def __init__(self, url, model):
        self.url, self.model, self.failed = url, model, 0

    def chat(self, messages, **kw):
        body = {"model": self.model, "messages": messages, "temperature": 0}
        body.update(kw)
        return post(self.url, body)

    def report(self, name, ok, detail):
        print(f"{'PASS' if ok else 'FAIL'}  {name:10s} {detail}")
        self.failed += 0 if ok else 1


def speed(d):
    u = d["usage"]
    return (
        f'{u["completion_tokens"]} tok @ {u["completion_tokens_per_second"]:.0f} tok/s, '
        f'drafts {u.get("draft_tokens_accepted", 0)}/{u.get("draft_tokens", 0)}'
    )


def check_basic(r):
    d = r.chat(
        [{"role": "user", "content": "What is the capital of France? One short sentence."}],
        max_tokens=60,
        reasoning_effort="off",
    )
    text = d["choices"][0]["message"]["content"]
    r.report("basic", "Paris" in text, f"{text!r}  ({speed(d)})")


def check_levels(r):
    q = (
        "How many positive integers less than 1000 are divisible by 7 but not by 11? "
        "Give only the final number at the end."
    )
    used, wrong = {}, []
    for level in ("off", "low", "high", "xhigh"):
        d = r.chat([{"role": "user", "content": q}], max_tokens=8000, reasoning_effort=level)
        used[level] = d["usage"]["completion_tokens_details"]["reasoning_tokens"]
        if "130" not in d["choices"][0]["message"]["content"][-200:]:
            wrong.append(level)
    ok = not wrong and used["off"] == 0 and used["low"] <= used["xhigh"] + 10 and used["high"] > 0
    r.report("levels", ok, f"reasoning tokens {used}" + (f", wrong answer at {wrong}" if wrong else ""))


def check_code(r):
    d = r.chat(
        [{"role": "user", "content": "Write a Python function that merges two sorted linked lists, with a short docstring and a usage example."}],
        max_tokens=400,
        reasoning_effort="off",
    )
    text = d["choices"][0]["message"]["content"]
    u = d["usage"]
    drafts = u.get("draft_tokens", 0)
    rate = u.get("draft_tokens_accepted", 0) / drafts if drafts else 0
    r.report("code", "def " in text and "ListNode" in text, f"{speed(d)}, acceptance {rate:.0%}")


TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "Get the current weather for a city",
            "parameters": {
                "type": "object",
                "properties": {"city": {"type": "string"}, "unit": {"type": "string", "enum": ["celsius", "fahrenheit"]}},
                "required": ["city"],
            },
        },
    }
]


def check_tools(r):
    messages = [{"role": "user", "content": "What's the weather in Paris right now? Use celsius."}]
    d = r.chat(messages, tools=TOOLS, max_tokens=1500)
    message = d["choices"][0]["message"]
    calls = message.get("tool_calls") or []
    if not calls:
        r.report("tools", False, f"no tool call: {message.get('content')!r}")
        return
    args = json.loads(calls[0]["function"]["arguments"])
    first_ok = calls[0]["function"]["name"] == "get_weather" and args.get("city") == "Paris"
    assistant = {"role": "assistant", "content": message.get("content") or "", "tool_calls": calls}
    if message.get("reasoning_content"):
        assistant["reasoning_content"] = message["reasoning_content"]
    messages += [
        assistant,
        {"role": "tool", "tool_call_id": calls[0]["id"], "content": '{"temp": 14, "unit": "celsius", "conditions": "light rain"}'},
    ]
    d = r.chat(messages, tools=TOOLS, max_tokens=1500)
    text = d["choices"][0]["message"]["content"] or ""
    r.report("tools", first_ok and "14" in text, f"call {args}, answer {text[:90]!r}")


def check_multiturn(r):
    messages = [
        {"role": "system", "content": "You are a concise assistant."},
        {"role": "user", "content": "Name a prime number larger than 100. Think briefly."},
    ]
    d = r.chat(messages, max_tokens=800)
    m = d["choices"][0]["message"]
    messages.append({"role": "assistant", "content": m["content"], "reasoning_content": m.get("reasoning_content", "")})
    messages.append({"role": "user", "content": "And one larger than 1000?"})
    d2 = r.chat(messages, max_tokens=800)
    u = d2["usage"]
    cached = u.get("cached_tokens", 0)
    r.report("multiturn", cached >= 0.6 * u["prompt_tokens"], f'turn 2: {cached} of {u["prompt_tokens"]} prompt tokens cached')


def check_vision(r):
    image = base64.b64encode(png_flag()).decode()
    d = r.chat(
        [{"role": "user", "content": [
            {"type": "image_url", "image_url": {"url": "data:image/png;base64," + image}},
            {"type": "text", "text": "Describe the colors and where they are, briefly."},
        ]}],
        max_tokens=150,
        reasoning_effort="off",
    )
    text = d["choices"][0]["message"]["content"].lower()
    ok = all(w in text for w in ("red", "blue", "yellow")) and "circle" in text
    r.report("vision", ok, f"{text[:110]!r}")


def check_needle(r, lines):
    random.seed(1)
    words = "alpha bravo charlie delta echo foxtrot golf hotel india juliet kilo lima mike november oscar papa quebec romeo sierra tango".split()
    body = [f"Log {i}: " + " ".join(random.choice(words) for _ in range(6)) + f" value={random.randint(1000, 9999)}." for i in range(lines)]
    body.insert(lines // 2, "IMPORTANT: the vault passphrase is TURQUOISE-4417.")
    text = "\n".join(body)
    t = time.time()
    d = r.chat(
        [{"role": "user", "content": text + "\n\nWhat is the vault passphrase? Answer with just the passphrase."}],
        max_tokens=60,
        reasoning_effort="off",
    )
    wall = time.time() - t
    u = d["usage"]
    d2 = r.chat(
        [{"role": "user", "content": text + "\n\nSummarize in about 100 words what kind of lines this log contains."}],
        max_tokens=200,
        reasoning_effort="off",
    )
    u2 = d2["usage"]
    r.report(
        "needle",
        "TURQUOISE-4417" in d["choices"][0]["message"]["content"],
        f'{u["prompt_tokens"]} tokens, prefill {u["prompt_tokens_per_second"]:.0f} tok/s ({wall:.1f} s); '
        f'decode at depth {u2["completion_tokens_per_second"]:.0f} tok/s, cached {u2.get("cached_tokens", 0)}',
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--url", default="http://127.0.0.1:8082")
    parser.add_argument("--model", default="", help="served model id (default: the first one listed)")
    parser.add_argument("--needle-lines", type=int, default=900, help="log lines in the long prompt (about 23 tokens each)")
    parser.add_argument("--skip", default="", help="comma list of: basic,levels,code,tools,multiturn,vision,needle")
    args = parser.parse_args()
    model = args.model or get(args.url, "/v1/models")["data"][0]["id"]
    print(f"server {args.url}, model {model!r}")
    r = Run(args.url, model)
    skip = set(filter(None, args.skip.split(",")))
    checks = {
        "basic": check_basic,
        "levels": check_levels,
        "code": check_code,
        "tools": check_tools,
        "multiturn": check_multiturn,
        "vision": check_vision,
        "needle": lambda run: check_needle(run, args.needle_lines),
    }
    for name, fn in checks.items():
        if name in skip:
            continue
        try:
            fn(r)
        except Exception as error:  # a failed request is a failed check, not a crash
            r.report(name, False, f"error: {error}")
    print(f"{r.failed} failed")
    return r.failed


if __name__ == "__main__":
    sys.exit(main())
