"""Closure-rate gaps between runs, with 95% bootstrap CIs over problems.

Usage: python compare.py BASE_FILE RUN_FILE [RUN_FILE ...]   (boundaries before **Final Answer**)
Prints run - base at each cutoff both runs reached.
"""
import json, os, random, sys

CUTS = [1024, 2048, 3072, 4096]


def load(f):
    rows, cap = {}, 4096
    for l in open(f):
        r = json.loads(l)
        cap = r.get("cap", cap)
        if not r["after_final"]:
            rows[(r["problem_id"], r["seed"], r["boundary"])] = list(zip([s == 151649 for s in r["stop_reason"]], r["lengths"]))
    return rows, cap


def rate(d, ks, c):
    return sum(cl and n <= c for k in ks for cl, n in d[k]) / sum(len(d[k]) for k in ks)


base, bcap = load(sys.argv[1])
for f in sys.argv[2:]:
    run, cap = load(f)
    ks = sorted(set(base) & set(run))
    by = {}
    for k in ks:
        by.setdefault(k[0], []).append(k)
    probs = sorted(by); rng = random.Random(0)
    samples = [[k for p in (rng.choice(probs) for _ in probs) for k in by[p]] for _ in range(1000)]
    out = []
    for c in [c for c in CUTS if c <= min(cap, bcap)]:
        g = lambda kk: 100 * (rate(run, kk, c) - rate(base, kk, c))
        v = sorted(g(s) for s in samples)
        out.append(f"@{c}: {g(ks):+.1f} [{v[25]:+.1f},{v[974]:+.1f}]")
    print(f"{os.path.basename(f)[:-6]} vs {os.path.basename(sys.argv[1])[:-6]} (n={len(ks)}): " + "  ".join(out), flush=True)
