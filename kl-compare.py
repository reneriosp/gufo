#!/usr/bin/env python3
import json, math, sys
import os
D = os.environ.get("KL_RESULTS", "/home/user/gufo-port/kl-results")
def load(l): return {r["prompt"]: r for r in json.load(open(f"{D}/{l}.json")) if "top" in r}
def kl(a, b):
    p = {t: math.exp(lp) for t, lp in a}; q = {t: math.exp(lp) for t, lp in b}
    floor = 0.5 * min(q.values())
    ps = sum(p.values()); qs = sum(q.get(t, floor) for t in p)
    return sum((v / ps) * math.log((v / ps) / (q.get(t, floor) / qs)) for t, v in p.items())
ref = load("G")
print(f"{'compare':<14}{'prompts':>8}{'top-1 same':>12}{'mean KL':>12}{'max KL':>12}")
for label in sys.argv[1:]:
    x = load(label); ks = []; same = 0
    for k, r in ref.items():
        if k in x:
            ks.append(kl(r["top"], x[k]["top"])); same += r["top"][0][0] == x[k]["top"][0][0]
    if ks:
        print(f"G vs {label:<9}{len(ks):>8}{same:>9}/{len(ks):<2}{sum(ks)/len(ks):>12.5f}{max(ks):>12.5f}")
