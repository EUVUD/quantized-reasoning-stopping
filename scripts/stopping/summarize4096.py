"""Summarize the cap-4096 runs: closure by token cutoff and gap vs BF16, before **Final Answer**.

Closure at cutoff c = the continuation emitted </think> within c tokens (length counts </think>).
CIs: 2000 bootstrap resamples over problems (all boundaries of a resampled problem kept).
Usage: python summarize4096.py DIR   (reads DIR/*.jsonl, writes DIR/summary.txt)
"""
import glob, json, os, random, sys

d = sys.argv[1]
CUTS = [1024, 2048, 3072, 4096]
ORDER = ["bf16", "w3", "attn", "mlp", "layers00_09", "layers10_18", "layers19_27"]
runs, caps = {}, {}
for f in glob.glob(os.path.join(d, "*.jsonl")):
    name = os.path.basename(f)[:-6]
    with open(f) as fh:
        first = fh.readline()
    if not first.strip() or "stop_reason" not in json.loads(first):
        continue  # not a sampling output (e.g. the KL scan copy)
    rows = {}
    cap = 4096
    for l in open(f):
        r = json.loads(l)
        cap = r.get("cap", cap)
        if r["after_final"]:
            continue
        closed = [s == 151649 for s in r["stop_reason"]]
        rows[(r["problem_id"], r["seed"], r["boundary"])] = (closed, r["lengths"])
    runs[name] = rows
    caps[name] = cap

def rate(rows, keys, cut):
    hit = tot = 0
    for k in keys:
        closed, L = rows[k]
        hit += sum(c and l <= cut for c, l in zip(closed, L)); tot += len(L)
    return hit / tot

def boot(fn, keys, B=2000):
    by = {}
    for k in keys:
        by.setdefault(k[0], []).append(k)
    probs = sorted(by); rng = random.Random(0); vals = []
    for _ in range(B):
        ks = [k for p in (rng.choice(probs) for _ in probs) for k in by[p]]
        vals.append(fn(ks))
    vals.sort()
    return vals[int(0.025 * B)], vals[int(0.975 * B) - 1]

out = []
names = [n for n in ORDER if n in runs] + sorted(n for n in runs if n not in ORDER)
for n in names:
    rows = runs[n]; keys = sorted(rows)
    L = [l for k in keys for l in rows[k][1]]
    closedL = [l for k in keys for c, l in zip(*rows[k]) if c]
    out.append(f"{n:12s} boundaries={len(keys):3d}  " +
               f"cap={caps[n]}  " + "  ".join(f"closed<={c}: {rate(rows, keys, c):.1%}" for c in CUTS if c <= caps[n]) +
               f"  | never closed: {1 - len(closedL) / len(L):.1%}  mean length (capped) {sum(L) / len(L):.0f}"
               f"  mean length when closed {sum(closedL) / max(len(closedL), 1):.0f}")
if "bf16" in runs:
    out.append("\nGap vs BF16 in closure (percentage points), same boundaries, 95% CI over problems:")
    for n in names:
        if n == "bf16":
            continue
        keys = sorted(set(runs[n]) & set(runs["bf16"]))
        if not keys:
            continue
        parts = []
        for c in [c for c in CUTS if c <= min(caps[n], caps["bf16"])]:
            g = lambda ks, c=c: 100 * (rate(runs[n], ks, c) - rate(runs["bf16"], ks, c))
            lo, hi = boot(g, keys)
            parts.append(f"@{c}: {g(keys):+.1f} [{lo:+.1f}, {hi:+.1f}]")
        out.append(f"  {n:12s} n={len(keys):3d}  " + "  ".join(parts))
text = "\n".join(out)
print(text)
open(os.path.join(d, "summary.txt"), "w").write(text + "\n")
