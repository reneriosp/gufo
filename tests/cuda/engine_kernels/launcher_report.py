#!/usr/bin/env python3
"""Compares the host launchers declared in rocm/kernels.hpp with the symbols the CUDA objects define
(out/nm_<tu>.txt, produced by build.sh with `llvm-nm-22 -C --defined-only`). Prints a TSV: name, status, tu."""
import re, glob, os, sys
here = os.path.dirname(os.path.abspath(__file__))
hdr = os.path.join(here, "../../../src/families/qwen/qwen4exp_engine/rocm/kernels.hpp")
text = open(hdr).read()
text = re.sub(r"/\*.*?\*/", "", text, flags=re.S)
text = re.sub(r"//[^\n]*", "", text)
text = re.sub(r"^\s*#.*$", "", text, flags=re.M)
decls, depth, cur = [], 0, []
for ch in text:
    if ch == "{":
        # A namespace opens depth 1; any other brace opens a body to skip.
        head = "".join(cur)
        if depth == 0 and "namespace" in head:
            cur = []
        else:
            cur.append(ch)
        depth += 1 if not (depth == 0 and "namespace" in head) else 1
        continue
    if ch == "}":
        depth -= 1
        if depth >= 1: cur = []   # end of a struct/function body at namespace level
        continue
    if depth >= 2:
        continue
    if depth <= 1 and ch == ";":
        decls.append("".join(cur)); cur = []
    elif depth <= 1:
        cur.append(ch)
names = []
for d in decls:
    d = " ".join(d.split())
    if d.startswith(("using", "struct", "enum", "class", "static_assert", "namespace", "template<typename", "typedef")) or "constexpr" in d.split("(")[0]:
        continue
    m = re.search(r"(\w+)\s*\(", d)
    if m and re.match(r"^(\[\[|template|inline|static|\w)", d):
        names.append(m.group(1))
names = sorted(set(n for n in names if n not in ("if", "sizeof", "static_assert", "alignas")))
defined = {}
for f in glob.glob(os.path.join(here, "out", "nm_*.txt")):
    tu = os.path.basename(f)[3:-4]
    for line in open(f, errors="replace"):
        m = re.search(r" [TtWw] (?:\S+ )?(?:gufo::models::qwen4exp::rocm::)(\w+)[(<]", line)
        if m: defined.setdefault(m.group(1), set()).add(tu)
print("launcher\tstatus\ttu")
for n in names:
    print(f"{n}\t{'defined' if n in defined else 'NOT DEFINED'}\t{','.join(sorted(defined.get(n, [])))}")
