import json, random, math
def rank(x):
    o = sorted(range(len(x)), key=lambda i: x[i]); r = [0.0]*len(x); i = 0
    while i < len(o):
        j = i
        while j + 1 < len(o) and x[o[j+1]] == x[o[i]]: j += 1
        for k in range(i, j+1): r[o[k]] = (i + j) / 2
        i = j + 1
    return r
def pearson(a, b):
    n = len(a); ma, mb = sum(a)/n, sum(b)/n
    sa = math.sqrt(sum((x-ma)**2 for x in a)); sb = math.sqrt(sum((y-mb)**2 for y in b))
    return sum((x-ma)*(y-mb) for x, y in zip(a, b)) / (sa*sb)
spear = lambda a, b: pearson(rank(a), rank(b))
CAP = 1024
scores = [json.loads(l) for l in open("scores.jsonl")]
key = lambda r: (r["problem_id"], r["seed"], r["boundary"])
after = {key(r): r["after_final"] for r in scores}
logh = {key(r): r["log_h"] for r in scores}
rng = random.Random(0)
for model, path in [("bf16", "samples_bf16.jsonl"), ("gptq-w3", "samples_w3.jsonl")]:
    rows = [json.loads(l) for l in open(path)]
    mism = sum(sum(L < CAP for L in r["lengths"]) != r["closures"] for r in rows)
    # Per-sample closure is not stored. Reconstruct: the `closures` shortest continuations closed
    # (closing ends a continuation early). Exact for all but `mism` boundaries.
    for r in rows:
        order = sorted(range(r["n"]), key=lambda i: r["lengths"][i])
        r["flags"] = [0]*r["n"]
        for i in order[:r["closures"]]: r["flags"][i] = 1
    print(f"{model}: per-sample closure reconstructed; {mism}/{len(rows)} boundaries needed the tie rule")
    for subset, keep in [("all", lambda r: True), ("before Final Answer", lambda r: not after[key(r)])]:
        R = [r for r in rows if keep(r)]
        out = {}
        for target in ("closure", "mean length"):
            f = (lambda s: sum(c for c, _ in s) / len(s)) if target == "closure" else (lambda s: sum(L for _, L in s) / len(s))
            rs = []
            for _ in range(500):
                a, b = [], []
                for r in R:
                    L = list(zip(r["flags"], r["lengths"])); rng.shuffle(L); a.append(f(L[:4])); b.append(f(L[4:]))
                rs.append(spear(a, b))
            half = sum(rs) / len(rs); full = 2*half / (1 + half)
            out[target] = (half, full, math.sqrt(max(full, 0)))
        # Tony's rho, reproduced
        rho = spear([logh[key(r)][model] for r in R], [r["closures"] / r["n"] for r in R])
        print(f"{model:8s} {subset:20s} n={len(R):3d} | Tony's rho(h, closure)={rho:.3f}")
        for t, (h, fu, ceil) in out.items():
            print(f"{'':31s}{t:12s}: split-half rho={h:.3f}  reliability(8 samples)={fu:.3f}  max achievable rho~{ceil:.3f}")
