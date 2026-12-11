"""Check 1 and Check 2 for the stop-decision score (exploratory, D_sel development data).

Inputs: stop_hazard outputs for bf16 and w3, Tony's scores.jsonl + samples, David's original
d_sel boundaries (answer sentence = positions[0], the same boundaries Tony's validation used).
"""
import json, math, random, sys

A = dict(arg.split("=", 1) for arg in sys.argv[1:])
rng = random.Random(0)


def rank(x):
    o = sorted(range(len(x)), key=lambda i: x[i]); r = [0.0] * len(x); i = 0
    while i < len(o):
        j = i
        while j + 1 < len(o) and x[o[j + 1]] == x[o[i]]: j += 1
        for k in range(i, j + 1): r[o[k]] = (i + j) / 2
        i = j + 1
    return r


def pearson(a, b):
    n = len(a); ma, mb = sum(a) / n, sum(b) / n
    sa = math.sqrt(sum((x - ma) ** 2 for x in a)); sb = math.sqrt(sum((y - mb) ** 2 for y in b))
    return sum((x - ma) * (y - mb) for x, y in zip(a, b)) / (sa * sb) if sa and sb else float("nan")


spear = lambda a, b: pearson(rank(a), rank(b))


def boot(groups, stat, n=2000):
    """Bootstrap over problems: groups = {problem: [items]}, stat(list_of_items) -> float."""
    keys = list(groups); vals = []
    for _ in range(n):
        items = [it for k in (rng.choice(keys) for _ in keys) for it in groups[k]]
        v = stat(items)
        if not math.isnan(v): vals.append(v)
    vals.sort()
    return vals[int(0.025 * len(vals))], vals[int(0.975 * len(vals)) - 1]


def load(path):
    out = {}
    for r in map(json.loads, open(path)):
        p = {pos: min(1.0, math.exp(a) + math.exp(b)) for pos, a, b in zip(r["positions"], r["lp_think"], r["lp_final_answer"])}
        out[(r["problem_id"], r["seed"])] = (r, p)
    return out


H = {"bf16": load(A["bf16"]), "w3": load(A["w3"])}
answer = {(b["problem_id"], b["seed"]): b["positions"][0] for b in map(json.loads, open(A["boundaries"]))}
keys = sorted(set(H["bf16"]) & set(H["w3"]))
print(f"traces scored by both models: {len(keys)}")

# ---------------- Check 1: is W3 less likely to stop on the same text? ----------------
def decision_points(k):
    r, _ = H["bf16"][k]
    stop_at = r["final_answer_at"] - 1 if r["final_answer_at"] else None
    pre = [p for p in r["positions"] if answer[k] <= p and (stop_at is None or p < stop_at)]
    return pre, stop_at

rows = []
for k in keys:
    pre, stop_at = decision_points(k)
    def summ(m):
        p = H[m][k][1]
        surv, exp_par = 1.0, 0.0
        for q in pre:                 # expected number of post-answer paragraph ends passed before stopping
            exp_par += surv; surv *= 1 - p[q]
        return {"mean_log": sum(math.log(max(p[q], 1e-12)) for q in pre) / len(pre) if pre else float("nan"),
                "p_true_stop": p.get(stop_at, float("nan")), "exp_par": exp_par, "surv": surv, "n": len(pre)}
    rows.append((k, summ("bf16"), summ("w3")))

def paired(field, transform=lambda x: x):
    g = {}
    for k, b, w in rows:
        if not (math.isnan(b[field]) or math.isnan(w[field])):
            g.setdefault(k[0], []).append(transform(w[field]) - transform(b[field]))
    flat = [x for v in g.values() for x in v]
    mean = sum(flat) / len(flat)
    lo, hi = boot(g, lambda xs: sum(xs) / len(xs))
    pos = sum(x > 0 for x in flat) / len(flat)
    return mean, lo, hi, pos, len(flat)

print("\nCheck 1 - W3 minus BF16 on identical BF16 text (95% CI, bootstrap over problems)")
print(f"  post-answer paragraph ends per trace: median {sorted(b['n'] for _, b, _ in rows)[len(rows)//2]}")
for field, label, tf in [("mean_log", "mean log P(stop) at post-answer paragraph ends", lambda x: x),
                         ("p_true_stop", "P(stop) where the trace really stopped", lambda x: x),
                         ("exp_par", "expected paragraph ends passed before stopping", lambda x: x),
                         ("surv", "P(no stop before the real end)", lambda x: x)]:
    m, lo, hi, pos, n = paired(field, tf)
    print(f"  {label:50s}: {m:+.3f} [{lo:+.3f}, {hi:+.3f}]  (W3 higher in {pos:.0%} of {n} traces)")
print("  prediction: W3 stops less -> mean log P(stop) and P(stop) at real end NEGATIVE; expected paragraphs and survival POSITIVE")

# ---------------- Check 2: does it track sampled closure? ----------------
scores = {(r["problem_id"], r["seed"], r["boundary"]): r for r in map(json.loads, open(A["scores"]))}
samples = {m: {(r["problem_id"], r["seed"], r["boundary"]): r for r in map(json.loads, open(A[f"samples_{m}"]))} for m in ("bf16", "w3")}
THINK = 151649
traces = {}
for f in A["traces"].split(","):
    for t in map(json.loads, open(f)):
        traces[(t["problem_id"], t["seed"])] = t

def predicted(m, k, pos, horizon=1024):
    r, p = H[m][k]
    stop_at = r["final_answer_at"] - 1 if r["final_answer_at"] else None
    surv = 1.0
    for q in r["positions"]:
        if pos <= q <= pos + horizon and (stop_at is None or q <= stop_at):
            surv *= 1 - p[q]
    return 1 - surv

print("\nCheck 2 - Spearman with the model's own sampled closure rate (boundaries before **Final Answer**)")
for m in ("bf16", "w3"):
    pred, obs, left, grp = [], [], [], {}
    for key, s in scores.items():
        k = key[:2]
        if s["after_final"] or k not in H[m]: continue
        t = traces[k]; P = len(t["prompt_token_ids"]); end = t["output_token_ids"].index(THINK)
        item = (predicted(m, k, s["position"]), samples[m][key]["closures"] / samples[m][key]["n"], -(end - (s["position"] - P)))
        pred.append(item[0]); obs.append(item[1]); left.append(item[2]); grp.setdefault(k[0], []).append(item)
    rho = spear(pred, obs); lo, hi = boot(grp, lambda xs: spear([a for a, _, _ in xs], [b for _, b, _ in xs]))
    rl = spear(left, obs)
    print(f"  {m:5s} n={len(obs)}  new score rho={rho:.3f} [{lo:.3f}, {hi:.3f}]   baseline tokens-left rho={rl:.3f}   "
          f"(old h: {'0.211' if m == 'bf16' else '0.274'}; ceiling ~0.93)")

# gap version: does the model gap in the score track the gap in closure?
dp, do, g = [], [], {}
for key, s in scores.items():
    k = key[:2]
    if s["after_final"] or k not in H["w3"]: continue
    a = predicted("w3", k, s["position"]) - predicted("bf16", k, s["position"])
    b = samples["w3"][key]["closures"] / 8 - samples["bf16"][key]["closures"] / 8
    dp.append(a); do.append(b); g.setdefault(k[0], []).append((a, b))
lo, hi = boot(g, lambda xs: spear([a for a, _ in xs], [b for _, b in xs]))
print(f"  gap (W3-BF16) score vs gap closure: rho={spear(dp, do):.3f} [{lo:.3f}, {hi:.3f}]  (noisy: whole effect ~3 points)")
print(f"  mean predicted closure gap W3-BF16: {sum(dp)/len(dp):+.3f}   observed: {sum(do)/len(do):+.3f} (Tony: -0.032 before Final Answer)")

# ---- does the score add anything beyond tokens-left? (partial Spearman) ----
import numpy as _np
def _rank(x): return _np.argsort(_np.argsort(x)).astype(float)
def _partial(a, b, c):
    a, b, c = _rank(a), _rank(b), _rank(c)
    X = _np.c_[_np.ones_like(c), c]
    ra = a - X @ _np.linalg.lstsq(X, a, rcond=None)[0]; rb = b - X @ _np.linalg.lstsq(X, b, rcond=None)[0]
    return _np.corrcoef(ra, rb)[0, 1]
print("\nPartial Spearman: score vs closure, controlling for tokens-left")
for m in ("bf16", "w3"):
    pred, obs, left, grp = [], [], [], {}
    for key, s in scores.items():
        k = key[:2]
        if s["after_final"] or k not in H[m]: continue
        t = traces[k]; P = len(t["prompt_token_ids"]); end = t["output_token_ids"].index(THINK)
        it = (predicted(m, k, s["position"]), samples[m][key]["closures"] / samples[m][key]["n"], -(end - (s["position"] - P)))
        pred.append(it[0]); obs.append(it[1]); left.append(it[2]); grp.setdefault(k[0], []).append(it)
    lo, hi = boot(grp, lambda xs: _partial([a for a,_,_ in xs], [b for _,b,_ in xs], [c for _,_,c in xs]))
    print(f"  {m:5s} partial rho={_partial(pred, obs, left):.3f} [{lo:.3f}, {hi:.3f}]   score vs tokens-left rho={spear(pred, left):.3f}")
