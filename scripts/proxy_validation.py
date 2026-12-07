"""Validate the stopping score against what the model then does (midway report, Section 4.2).

At a sample of boundaries we sample eight continuations and count how many close </think> within
1,024 tokens. The score passes if, across boundaries, higher h_M(b) goes with more closures:
Spearman rho >= 0.5 for both BF16 and GPTQ-W3. If not, modules are ranked by mean continuation
length instead and analyses that use G_Q are deferred (midway report, Sections 4.2 and 6).

Stages, so the HF model (scoring) and vLLM (sampling) never share the GPU:
  1. score   pick the boundaries and compute log h_M there for BF16 and for the quantized model
             (all 56 blocks swapped in, exactly as in the module scan) -> OUT_DIR/scores.jsonl
  2. sample  for one model, eight continuations per picked boundary with vLLM, using the sampling
             settings of configs/generation.yaml and max_tokens 1024; a continuation closes when it
             emits </think>. Each continuation's first token is kept for h_r
             -> OUT_DIR/samples_{model_name}.jsonl
  3. report  Spearman rho between h_M and the closure rate, per model, with a 95% interval from
             bootstrapping problems; also over the boundaries before the "**Final Answer**" line only

Expected-closure score h_r (docs/expected_closure_sop.md, proposed by David on 2026-11-30 after
h_M failed; a post-hoc revision). r(t) is the fraction of a model's continuations starting with
token t that close </think> within 1,024 tokens; tokens seen fewer than --min-count (10) times as a
first token, and unseen tokens, share one pooled "other" rate. h_r,M(b) = softmax(logits_b) . R,
with R the table as a dense vector over the vocabulary and the softmax at temperature 1 in
float32. Only boundaries before the "**Final Answer**" line count. Stages, by SOP step:
  diagnose  Step 0, CPU, on the failed h_M run: ceiling of the 8-sample target (reliability R),
            rho of h_M by boundary type (line break in the boundary token or not), and the
            direction of the whole-W3 gap
  sample    Step 1: as above; rerun into a new directory on the same boundaries (--compare-dir
            checks that the closures reproduce)
  hr        Steps 2-3 (GPU, one plain forward pass per model): tables and h_r at every boundary.
            Without --tables, development on D_sel: 5 folds of problems (sorted ids, shuffled with
            random.Random(0), dealt round-robin), each fold scored with tables built from the other
            four, so no boundary is scored with its own continuations. With --tables DIR, Step 5:
            the frozen tables r_table_{model}.json. Also h_r with the sampler's distribution
            (temperature and top-p of configs/generation.yaml), exploratory -> OUT_DIR/hr.jsonl
  freeze    Step 4, CPU: final tables from all D_sel continuations -> results/proxy/r_table_*.json
  report_r  rho of h_r against the closure rate per model (own table), next to h_M; the gap
            G_r = h_r,BF16 - h_r,Q with BF16's table for both, in percentage points, next to the
            measured closure gap; exploratory figures. PASS/FAIL only for frozen tables (Step 5)

Which boundaries: for each problem, its first usable trace (lowest seed) and --per-problem of its
boundaries drawn at random (--pick-seed), so every problem weighs the same. Each row records
whether the boundary comes at or after the trace's "**Final Answer**" line (scorer.final_from).
With --before-final-only only boundaries before that line are drawn, from the lowest-seed trace
that has any.

Usage:
  python scripts/proxy_validation.py score --boundaries FILE --quant checkpoints/gptq-w3-fake --out-dir outputs/proxy
  python scripts/proxy_validation.py sample --out-dir outputs/proxy --model-name bf16
  python scripts/proxy_validation.py sample --out-dir outputs/proxy --model-name gptq-w3 --model checkpoints/gptq-w3-fake
  python scripts/proxy_validation.py report --out-dir outputs/proxy
  python scripts/proxy_validation.py diagnose --out-dir outputs/proxy                    # Step 0
  python scripts/proxy_validation.py sample --out-dir outputs/proxy_r --model-name bf16 --compare-dir outputs/proxy
  python scripts/proxy_validation.py hr --out-dir outputs/proxy_r                        # Steps 2-3
  python scripts/proxy_validation.py report_r --out-dir outputs/proxy_r
  python scripts/proxy_validation.py freeze --out-dir outputs/proxy_r                    # Step 4
  python scripts/proxy_validation.py score --boundaries outputs/boundaries/heldout.jsonl \\
      --quant checkpoints/gptq-w3-fake --out-dir outputs/proxy_heldout --before-final-only  # Step 5
  python scripts/proxy_validation.py hr --out-dir outputs/proxy_heldout --tables results/proxy
  python scripts/proxy_validation.py report_r --out-dir outputs/proxy_heldout

Tool defaults we override: vLLM samples with temperature and top-p from configs/generation.yaml,
n=8, max_tokens=1024 and stop_token_ids=[</think>] (a closed continuation needs no more tokens).
"""
import argparse
import collections
import contextlib
import json
import os
import random
import time

import yaml

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
N_SAMPLES = 8          # continuations per boundary (report Section 4.2)
HORIZON = 1024         # tokens within which a continuation must close </think>
RHO_MIN = 0.5


def config():
    return yaml.safe_load(open(os.path.join(REPO, "configs", "generation.yaml")))


def pick(rows, per_problem, seed, eligible=None):
    """One trace per problem (lowest seed) and up to `per_problem` of its positions, at random.

    eligible(r) gives the indices of r's positions that may be drawn (default: all of them); a
    trace with none is passed over for the problem's next seed, and a problem with none is skipped.
    """
    eligible = eligible or (lambda r: list(range(len(r["positions"]))))
    by_problem = collections.defaultdict(list)
    for r in rows:
        by_problem[r["problem_id"]].append(r)
    rng = random.Random(seed)
    picked = []
    for pid in sorted(by_problem):                 # fixed order, so the draw is reproducible
        for r in sorted(by_problem[pid], key=lambda r: r["seed"]):
            idx = eligible(r)
            if idx:
                picked.append((r, sorted(rng.sample(idx, min(per_problem, len(idx))))))
                break
    return picked


def stage_score(args):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    import scorer
    from module_swap import load_quant_weights, read_boundaries, variant

    out_path = os.path.join(args.out_dir, "scores.jsonl")
    if os.path.exists(out_path):
        raise SystemExit(f"{out_path} exists; not overwriting it")
    rows, _ = read_boundaries(args.boundaries)
    cfg = config()
    tok = AutoTokenizer.from_pretrained(cfg["model_id"])
    paths = scorer.marker_paths(tok)
    model = AutoModelForCausalLM.from_pretrained(cfg["model_id"], dtype=torch.bfloat16).to("cuda").eval()
    n_layers = model.config.num_hidden_layers
    quant = load_quant_weights(args.quant, n_layers)

    os.makedirs(args.out_dir, exist_ok=True)
    eligible = None
    if args.before_final_only:
        def eligible(r):
            final = scorer.final_from(r["input_ids"], r["positions"], paths)
            return list(range(len(r["positions"]) if final is None else final))
    picked = pick(rows, args.per_problem, args.pick_seed, eligible)
    start = time.time()
    with open(out_path, "w") as out:
        for i, (r, ks) in enumerate(picked, 1):
            all_pos = r["positions"]
            final = scorer.final_from(r["input_ids"], all_pos, paths)
            pos = [all_pos[k] for k in ks]
            ids = r["input_ids"][: pos[-1] + 1]
            _, h_bf16, _ = scorer.forward(model, ids, pos, paths)
            with variant(model, quant, None, "all", n_layers):
                _, h_q, _ = scorer.forward(model, ids, pos, paths)
            for j, k in enumerate(ks):
                out.write(json.dumps({
                    "problem_id": r["problem_id"], "seed": r["seed"], "boundary": k,
                    "position": all_pos[k], "after_final": final is not None and k >= final,
                    "log_h": {"bf16": h_bf16[j].item(), args.quant_name: h_q[j].item()},
                    "prompt_token_ids": r["input_ids"][: all_pos[k] + 1],
                }) + "\n")
            if i % 10 == 0 or i == len(picked):
                print(f"{i}/{len(picked)} problems scored, {time.time() - start:.0f} s", flush=True)
    json.dump({"boundaries": os.path.abspath(args.boundaries), "quant": os.path.abspath(args.quant),
               "quant_name": args.quant_name, "per_problem": args.per_problem, "pick_seed": args.pick_seed,
               "before_final_only": args.before_final_only},
              open(os.path.join(args.out_dir, "scores.meta.json"), "w"), indent=2)


def stage_sample(args):
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams

    out_path = os.path.join(args.out_dir, f"samples_{args.model_name}.jsonl")
    if os.path.exists(out_path):
        raise SystemExit(f"{out_path} exists; not overwriting it")
    cfg = config()
    think_end = AutoTokenizer.from_pretrained(cfg["model_id"]).convert_tokens_to_ids("</think>")
    rows = [json.loads(line) for line in open(os.path.join(args.out_dir, "scores.jsonl"))]
    prompts = [{"prompt_token_ids": r["prompt_token_ids"]} for r in rows]
    llm = LLM(model=args.model or cfg["model_id"], tokenizer=cfg["model_id"], dtype="bfloat16",
              seed=args.sample_seed, max_model_len=max(len(p["prompt_token_ids"]) for p in prompts) + HORIZON,
              gpu_memory_utilization=args.gpu_memory_utilization)
    params = SamplingParams(n=N_SAMPLES, temperature=cfg["sampling"]["temperature"],
                            top_p=cfg["sampling"]["top_p"], max_tokens=HORIZON,
                            stop_token_ids=[think_end])
    start = time.time()
    results = llm.generate(prompts, params)
    with open(out_path, "w") as out:
        for r, res in zip(rows, results):
            closed = [o.stop_reason == think_end for o in res.outputs]
            out.write(json.dumps({
                "problem_id": r["problem_id"], "seed": r["seed"], "boundary": r["boundary"],
                "closures": sum(closed), "n": len(closed),
                # tokens written before </think> (or HORIZON); the fallback ranking uses their mean
                "lengths": [len(o.token_ids) for o in res.outputs],
                "distinct": len({tuple(o.token_ids) for o in res.outputs}),
                # per continuation, for h_r: the token it starts with and whether it closed. A
                # continuation that stops at once on </think> may come back with no tokens: its
                # first token is still </think>.
                "first_tokens": [o.token_ids[0] if len(o.token_ids) else (think_end if c else None)
                                 for o, c in zip(res.outputs, closed)],
                "closed": closed,
            }) + "\n")
    n_empty = sum(len(o.token_ids) == 0 for res in results for o in res.outputs)
    print(f"{len(rows)} boundaries x {N_SAMPLES} continuations in {time.time() - start:.0f} s -> {out_path}; "
          f"{n_empty} continuations came back with no tokens")
    if args.compare_dir:   # SOP Step 1: does the rerun reproduce the earlier run's closures?
        old = {(s["problem_id"], s["seed"], s["boundary"]): s["closures"]
               for s in map(json.loads, open(os.path.join(args.compare_dir, f"samples_{args.model_name}.jsonl")))}
        new = {(s["problem_id"], s["seed"], s["boundary"]): s["closures"] for s in map(json.loads, open(out_path))}
        same = sum(old.get(k) == v for k, v in new.items())
        print(f"closure counts equal to {args.compare_dir}: {same}/{len(new)} boundaries "
              f"(total {sum(new.values())} now vs {sum(old[k] for k in new if k in old)} before)")


def ranks(xs):
    """Ranks starting at 1, ties sharing their average rank (as Spearman's rho needs)."""
    order = sorted(range(len(xs)), key=xs.__getitem__)
    r = [0.0] * len(xs)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and xs[order[j + 1]] == xs[order[i]]:
            j += 1
        for k in range(i, j + 1):
            r[order[k]] = (i + j) / 2 + 1
        i = j + 1
    return r


def spearman(xs, ys):
    """Pearson correlation of the ranks; None if either side is constant."""
    rx, ry = ranks(xs), ranks(ys)
    n = len(xs)
    mx, my = sum(rx) / n, sum(ry) / n
    sxy = sum((a - mx) * (b - my) for a, b in zip(rx, ry))
    sxx = sum((a - mx) ** 2 for a in rx)
    syy = sum((b - my) ** 2 for b in ry)
    return sxy / (sxx * syy) ** 0.5 if sxx and syy else None


def rho_with_ci(pairs, n_boot=2000, seed=0):
    """rho over (problem_id, h, closure rate) triples, and a 95% interval from resampling problems."""
    by_problem = collections.defaultdict(list)
    for pid, h, c in pairs:
        by_problem[pid].append((h, c))
    rho = spearman([h for _, h, _ in pairs], [c for _, _, c in pairs])
    rng, pids, boot = random.Random(seed), sorted(by_problem), []
    for _ in range(n_boot):
        draw = [x for pid in rng.choices(pids, k=len(pids)) for x in by_problem[pid]]
        b = spearman([h for h, _ in draw], [c for _, c in draw])
        if b is not None:
            boot.append(b)
    boot.sort()
    ci = (boot[int(0.025 * len(boot))], boot[int(0.975 * len(boot)) - 1]) if boot else (float("nan"),) * 2
    return rho, ci, len(by_problem)


def stage_report(args):
    scores = {(r["problem_id"], r["seed"], r["boundary"]): r
              for r in map(json.loads, open(os.path.join(args.out_dir, "scores.jsonl")))}
    verdicts = []
    for name in ("bf16", json.load(open(os.path.join(args.out_dir, "scores.meta.json")))["quant_name"]):
        path = os.path.join(args.out_dir, f"samples_{name}.jsonl")
        if not os.path.exists(path):
            print(f"{name}: no samples yet ({path})")
            continue
        samples = [json.loads(line) for line in open(path)]
        assert {(s["problem_id"], s["seed"], s["boundary"]) for s in samples} == set(scores), \
            f"{path} does not cover exactly the scored boundaries"
        same = sum(s["distinct"] == 1 for s in samples)
        for subset in ("all boundaries", "before **Final Answer**"):
            pairs = []  # (problem, log h of this model, closure rate of this model)
            for s in samples:
                score = scores[(s["problem_id"], s["seed"], s["boundary"])]
                if subset == "all boundaries" or not score["after_final"]:
                    pairs.append((s["problem_id"], score["log_h"][name], s["closures"] / s["n"]))
            if not pairs:
                continue
            rho, ci, n_prob = rho_with_ci(pairs)
            rate = sum(c for _, _, c in pairs) / len(pairs)
            shown = "undefined (a constant side)" if rho is None else f"{rho:+.3f} [{ci[0]:+.3f}, {ci[1]:+.3f}]"
            print(f"{name:8s} {subset:24s} rho {shown}  "
                  f"({len(pairs)} boundaries, {n_prob} problems, closure rate {rate:.2f})")
            if subset == "all boundaries":
                verdicts.append((name, rho))
        mean_len = sum(sum(s["lengths"]) / s["n"] for s in samples) / len(samples)
        print(f"{name:8s} mean continuation length {mean_len:.0f} tokens; {same} boundaries with "
              f"8 identical continuations")
    if len(verdicts) == 2:
        ok = all(rho is not None and rho >= RHO_MIN for _, rho in verdicts)
        print(f"{'PASS' if ok else 'FAIL'}: rho >= {RHO_MIN} for both models (report Section 4.2) "
              f"-> {'rank by G_Q' if ok else 'fall back to mean continuation length'}")
        # The behaviour itself, paired by boundary: how much less often the quantized model closes
        # from the same BF16 prefixes (before **Final Answer**; mean within problem, then over problems).
        q = verdicts[1][0]
        rows = {name: {key_of(s): s for s in map(json.loads, open(os.path.join(args.out_dir, f"samples_{name}.jsonl")))}
                for name in ("bf16", q)}
        keys = [k for k in scores if not scores[k]["after_final"]]
        est, ci, n_prob = problem_mean_ci([(k[0], rows["bf16"][k]["closures"] / rows["bf16"][k]["n"]
                                            - rows[q][k]["closures"] / rows[q][k]["n"]) for k in keys])
        print(f"closure gap BF16 - {q} (before **Final Answer**, paired): {100 * est:+.1f} pp "
              f"[{100 * ci[0]:+.1f}, {100 * ci[1]:+.1f}] ({len(keys)} boundaries, {n_prob} problems)")


# ----------------------------------------------------------------------------- h_r (SOP)

MIN_COUNT = 10         # a first token needs this many continuations to get its own rate
N_FOLDS = 5            # cross-fitting on D_sel (SOP Step 3)


def key_of(r):
    return (r["problem_id"], r["seed"], r["boundary"])


def read_dir(out_dir):
    """scores (by boundary key), the quantized model's name, and the samples of both models."""
    scores = {key_of(r): r for r in map(json.loads, open(os.path.join(out_dir, "scores.jsonl")))}
    quant_name = json.load(open(os.path.join(out_dir, "scores.meta.json")))["quant_name"]
    names = ["bf16", quant_name]
    samples = {}
    for name in names:
        path = os.path.join(out_dir, f"samples_{name}.jsonl")
        if os.path.exists(path):
            samples[name] = {key_of(s): s for s in map(json.loads, open(path))}
    return scores, names, samples


def eligible_keys(scores):
    """Boundaries before the "**Final Answer**" line: the only ones h_r uses."""
    return [k for k, r in scores.items() if not r["after_final"]]


def build_table(samples, keys, min_count=MIN_COUNT):
    """SOP Step 2: r(t) = c(t) / n(t) for first tokens with n(t) >= min_count, and the pooled rate of
    all other continuations. `keys`: the boundaries whose continuations count."""
    n, c = collections.Counter(), collections.Counter()
    for k in keys:
        s = samples[k]
        assert "first_tokens" in s, "these samples have no first tokens: rerun the sample stage (SOP Step 1)"
        for t, closed in zip(s["first_tokens"], s["closed"]):
            n[t] += 1
            c[t] += bool(closed)
    rates = {t: c[t] / n[t] for t in n if n[t] >= min_count}
    rare_n = sum(n[t] for t in n if n[t] < min_count)
    rare_c = sum(c[t] for t in n if n[t] < min_count)
    other = rare_c / rare_n if rare_n else sum(c.values()) / sum(n.values())
    return {"rates": rates, "other": other, "counts": {t: (c[t], n[t]) for t in rates},
            "n_continuations": sum(n.values()), "min_count": min_count}


def fold_of(problem_ids, k=N_FOLDS, seed=0):
    """SOP Step 3: sort the problem ids, shuffle them with random.Random(seed), deal round-robin."""
    ids = sorted(problem_ids)
    random.Random(seed).shuffle(ids)
    return {pid: i % k for i, pid in enumerate(ids)}


def sampler_probs(logp, temperature, top_p):
    """The distribution vLLM samples the first token from: logits / temperature, then top-p, renormalised.

    Top-p drops the least likely tokens whose cumulative probability stays within 1 - top_p and
    always keeps the most likely one. Dividing log-probs instead of logits by the temperature gives
    the same softmax (they differ by a constant per row).
    """
    probs = (logp / temperature).softmax(-1)
    sorted_p, idx = probs.sort(-1)                       # ascending
    drop = sorted_p.cumsum(-1) <= 1 - top_p
    drop[..., -1] = False
    sorted_p = sorted_p.masked_fill(drop, 0.0)
    kept = sorted_p.new_zeros(probs.shape).scatter(-1, idx, sorted_p)
    return kept / kept.sum(-1, keepdim=True)


def problem_mean_ci(pairs, n_boot=2000, seed=0):
    """(problem, value) pairs: mean within each problem, then over problems, with a 95% interval
    from resampling problems."""
    by_problem = collections.defaultdict(list)
    for pid, v in pairs:
        by_problem[pid].append(v)
    means = [sum(v) / len(v) for v in by_problem.values()]
    est = sum(means) / len(means)
    rng, boot = random.Random(seed), []
    for _ in range(n_boot):
        draw = rng.choices(means, k=len(means))
        boot.append(sum(draw) / len(draw))
    boot.sort()
    return est, (boot[int(0.025 * n_boot)], boot[int(0.975 * n_boot) - 1]), len(means)


def reliability(rates, n=N_SAMPLES):
    """SOP Step 0a: share of the closure rates' variance that is not binomial sampling noise."""
    noise = sum(p * (1 - p) / (n - 1) for p in rates) / len(rates)
    mean = sum(rates) / len(rates)
    var = sum((p - mean) ** 2 for p in rates) / (len(rates) - 1)
    return 1 - noise / var


def fmt_rho(rho, ci):
    return "undefined" if rho is None else f"{rho:+.3f} [{ci[0]:+.3f}, {ci[1]:+.3f}]"


def stage_diagnose(args):
    """SOP Step 0 on the failed h_M run (no GPU). Diagnoses it; does not change its verdict."""
    import math
    import statistics
    from transformers import AutoTokenizer

    scores, names, samples = read_dir(args.out_dir)
    keys = eligible_keys(scores)
    rate = {name: {k: samples[name][k]["closures"] / samples[name][k]["n"] for k in keys} for name in names}
    print(f"{len(keys)} boundaries before **Final Answer**, {len({k[0] for k in keys})} problems")

    print("a. ceiling of the target (8-sample closure rate)")
    for name in names:
        rel = reliability([rate[name][k] for k in keys])
        rho, ci, _ = rho_with_ci([(k[0], scores[k]["log_h"][name], rate[name][k]) for k in keys])
        print(f"   {name:8s} R {rel:.3f}, sqrt(R) {math.sqrt(rel):.3f}; h_M rho {fmt_rho(rho, ci)}, "
              f"rho / sqrt(R) {rho / math.sqrt(rel):.3f}")

    print("b. boundary type: does the boundary token hold a line break?")
    pieces = AutoTokenizer.from_pretrained(config()["model_id"]).convert_ids_to_tokens(
        [scores[k]["prompt_token_ids"][-1] for k in keys])
    newline = {k: "Ċ" in piece for k, piece in zip(keys, pieces)}     # byte-level BPE writes \n as Ċ
    for label, flag in (("line break (paragraph end)", True), ("no line break (mid-paragraph)", False)):
        sub = [k for k in keys if newline[k] == flag]
        for name in names:
            rho, ci, n_prob = rho_with_ci([(k[0], scores[k]["log_h"][name], rate[name][k]) for k in sub])
            mean_rate = sum(rate[name][k] for k in sub) / len(sub)
            print(f"   {label:30s} n {len(sub):3d}  {name:8s} h_M rho {fmt_rho(rho, ci)}  closure rate {mean_rate:.2f}")

    print("c. direction of the whole-W3 gap (BF16 minus W3; > 0 means W3 less willing to stop)")
    q = names[1]
    d = sorted(scores[k]["log_h"]["bf16"] - scores[k]["log_h"][q] for k in keys)
    cut = int(0.1 * len(d))                                            # 10% from each end
    h_diff = [math.exp(scores[k]["log_h"]["bf16"]) - math.exp(scores[k]["log_h"][q]) for k in keys]
    print(f"   log(h_BF16 / h_W3): mean {statistics.mean(d):+.3f}, median {statistics.median(d):+.3f}, "
          f"10% trimmed mean {statistics.mean(d[cut:len(d) - cut]):+.3f}")
    print(f"   h_BF16 - h_W3: mean {100 * statistics.mean(h_diff):+.1f} pp")
    est, ci, n_prob = problem_mean_ci([(k[0], rate["bf16"][k] - rate[q][k]) for k in keys])
    print(f"   measured closure gap BF16 - W3: {100 * est:+.1f} pp [{100 * ci[0]:+.1f}, {100 * ci[1]:+.1f}] "
          f"({n_prob} problems)")


def stage_hr(args):
    """SOP Steps 2-3 (cross-fitted tables from this directory's samples) or Step 5 (--tables)."""
    import torch
    from transformers import AutoModelForCausalLM
    from module_swap import load_quant_weights, next_token_logprobs, variant

    out_path = os.path.join(args.out_dir, "hr.jsonl")
    if os.path.exists(out_path):
        raise SystemExit(f"{out_path} exists; not overwriting it")
    scores, names, samples = read_dir(args.out_dir)
    keys = eligible_keys(scores)
    if args.tables:   # Step 5: the frozen tables, one per model, the same for every boundary
        frozen = {}
        for name in names:
            t = json.load(open(os.path.join(args.tables, f"r_table_{name}.json")))
            frozen[name] = {"rates": {int(tok): r for tok, r in t["rates"].items()}, "other": t["other"]}
        folds = None
        table = lambda name, fold: frozen[name]
    else:             # Step 3: fold f is scored with tables from the other folds' continuations
        assert set(samples) == set(names), "development needs the samples of both models"
        folds = fold_of({k[0] for k in keys}, args.folds)
        built = {(name, f): build_table(samples[name], [k for k in keys if folds[k[0]] != f], args.min_count)
                 for name in names for f in range(args.folds)}
        table = lambda name, fold: built[(name, fold)]

    cfg = config()
    meta = json.load(open(os.path.join(args.out_dir, "scores.meta.json")))
    model = AutoModelForCausalLM.from_pretrained(cfg["model_id"], dtype=torch.bfloat16).to("cuda").eval()
    n_layers = model.config.num_hidden_layers
    vocab = model.get_output_embeddings().weight.shape[0]
    quant = load_quant_weights(meta["quant"], n_layers)
    dense = {}

    def vector(name, fold):
        """The table as a dense vector over the vocabulary: r_other everywhere, then the entries."""
        if (name, fold) not in dense:
            t = table(name, fold)
            v = torch.full((vocab,), t["other"], dtype=torch.float32, device=model.device)
            entries = {tok: r for tok, r in t["rates"].items() if tok is not None}   # None: no first token
            if entries:
                v[torch.as_tensor(list(entries), device=model.device)] = torch.as_tensor(
                    list(entries.values()), dtype=torch.float32, device=model.device)
            dense[(name, fold)] = v
        return dense[(name, fold)]

    by_trace = collections.defaultdict(list)
    for k in keys:
        by_trace[k[:2]].append(scores[k])
    temperature, top_p = cfg["sampling"]["temperature"], cfg["sampling"]["top_p"]
    start = time.time()
    with open(out_path, "w") as out:
        for i, rows in enumerate(by_trace.values(), 1):
            rows.sort(key=lambda r: r["position"])
            ids, pos = rows[-1]["prompt_token_ids"], [r["position"] for r in rows]
            logp = {}
            for name in names:
                swap = variant(model, quant, None, "all", n_layers) if name != "bf16" else contextlib.nullcontext()
                with swap:
                    logp[name] = next_token_logprobs(model, ids, pos)   # temperature 1, float32
            for j, r in enumerate(rows):
                fold = folds[r["problem_id"]] if folds else None
                h = {}
                for name in names:
                    p1 = logp[name][j].exp()
                    ps = sampler_probs(logp[name][j], temperature, top_p)
                    own, ref = vector(name, fold), vector("bf16", fold)
                    h[name] = {"own": float(p1 @ own), "bf16_table": float(p1 @ ref),
                               "own_sampler": float(ps @ own), "bf16_table_sampler": float(ps @ ref)}
                out.write(json.dumps({"problem_id": r["problem_id"], "seed": r["seed"],
                                      "boundary": r["boundary"], "fold": fold, "h_r": h}) + "\n")
            if i % 20 == 0 or i == len(by_trace):
                print(f"{i}/{len(by_trace)} traces, {time.time() - start:.0f} s", flush=True)
    print(f"h_r at {len(keys)} boundaries -> {out_path} "
          f"({'frozen tables from ' + args.tables if args.tables else f'{args.folds}-fold cross-fitted tables'})")


def stage_freeze(args):
    """SOP Step 4: final tables from all D_sel continuations before **Final Answer**, one per model."""
    import hashlib
    scores, names, samples = read_dir(args.out_dir)
    keys = eligible_keys(scores)
    os.makedirs(args.tables, exist_ok=True)
    for name in names:
        path = os.path.join(args.tables, f"r_table_{name}.json")
        if os.path.exists(path):
            raise SystemExit(f"{path} exists; the tables are frozen, not overwriting")
        t = build_table(samples[name], keys, args.min_count)
        src = os.path.join(args.out_dir, f"samples_{name}.jsonl")
        json.dump({"model": name, "min_count": t["min_count"], "other": t["other"],
                   "rates": {str(tok): r for tok, r in sorted(t["rates"].items())},
                   "counts": {str(tok): list(cn) for tok, cn in sorted(t["counts"].items())},
                   "n_continuations": t["n_continuations"], "boundaries": len(keys),
                   "samples": os.path.abspath(src), "samples_sha256": hashlib.sha256(open(src, "rb").read()).hexdigest()},
                  open(path, "w"), indent=1)
        print(f"{name}: {len(t['rates'])} tokens with their own rate, other {t['other']:.3f}, "
              f"{t['n_continuations']} continuations -> {path}")


def stage_report_r(args):
    """rho of h_r per model (own table) next to h_M, the gap G_r next to the measured closure gap,
    and the exploratory figures. A verdict only with frozen tables (SOP Step 5)."""
    import math
    from transformers import AutoTokenizer

    scores, names, samples = read_dir(args.out_dir)
    hr = {key_of(r): r for r in map(json.loads, open(os.path.join(args.out_dir, "hr.jsonl")))}
    keys = [k for k in eligible_keys(scores) if k in hr]
    dev = hr[keys[0]]["fold"] is not None
    q = names[1]
    rate = {name: {k: samples[name][k]["closures"] / samples[name][k]["n"] for k in keys} for name in names}
    print(f"{'development on this set, ' + str(args.folds) + '-fold cross-fitted tables' if dev else 'frozen tables'}: "
          f"{len(keys)} boundaries before **Final Answer**, {len({k[0] for k in keys})} problems")

    verdict = []
    for name in names:
        rel = reliability([rate[name][k] for k in keys])
        rho, ci, _ = rho_with_ci([(k[0], hr[k]["h_r"][name]["own"], rate[name][k]) for k in keys])
        rho_m, ci_m, _ = rho_with_ci([(k[0], scores[k]["log_h"][name], rate[name][k]) for k in keys])
        print(f"{name:8s} h_r rho {fmt_rho(rho, ci)}   (h_M {fmt_rho(rho_m, ci_m)}; "
              f"ceiling sqrt(R) {math.sqrt(rel):.2f})")
        verdict.append(rho is not None and rho >= RHO_MIN)

    g = [(k[0], hr[k]["h_r"]["bf16"]["bf16_table"] - hr[k]["h_r"][q]["bf16_table"]) for k in keys]
    est, ci, n_prob = problem_mean_ci(g)
    beh, ci_b, _ = problem_mean_ci([(k[0], rate["bf16"][k] - rate[q][k]) for k in keys])
    agree = (est > 0) == (beh > 0)
    print(f"G_r (BF16 table for both) {100 * est:+.1f} pp [{100 * ci[0]:+.1f}, {100 * ci[1]:+.1f}]; measured "
          f"closure gap BF16 - {q} {100 * beh:+.1f} pp [{100 * ci_b[0]:+.1f}, {100 * ci_b[1]:+.1f}]; "
          f"signs {'agree' if agree else 'DISAGREE'} ({n_prob} problems)")

    print("exploratory (never a PASS):")
    for name in names:
        rho, ci, _ = rho_with_ci([(k[0], hr[k]["h_r"][name]["own_sampler"], rate[name][k]) for k in keys])
        print(f"  {name:8s} h_r with the sampler's distribution: rho {fmt_rho(rho, ci)}")
        by_p = collections.defaultdict(list)
        for k in keys:
            by_p[k[0]].append((hr[k]["h_r"][name]["own"], rate[name][k]))
        rho_p = spearman([sum(h for h, _ in v) / len(v) for v in by_p.values()],
                         [sum(c for _, c in v) / len(v) for v in by_p.values()])
        print(f"  {name:8s} problem-level rho (mean h_r vs mean closure rate, {len(by_p)} problems): "
              f"{'undefined' if rho_p is None else f'{rho_p:+.3f}'}")
    if dev:   # what the tables look like: BF16's, from all of this set's continuations
        t = build_table(samples["bf16"], keys, args.min_count)
        tok = AutoTokenizer.from_pretrained(config()["model_id"])
        top = sorted(t["counts"].items(), key=lambda kv: -kv[1][1])[:15]
        print(f"BF16 table on all {t['n_continuations']} continuations: {len(t['rates'])} tokens with their "
              f"own rate, other {t['other']:.2f}; most frequent first tokens:")
        for tid, (c, n) in top:
            print(f"  {tok.convert_ids_to_tokens(int(tid))!r:16} n {n:4d}  r {c / n:.2f}")
        print("development figures only: freeze (Step 4) and test on held-out (Step 5) for the verdict")
    else:
        ok = all(verdict)
        print(f"{'PASS' if ok else 'FAIL'}: h_r rho >= {RHO_MIN} for both models (SOP settings)"
              f"{'' if agree else '; the sign check (proposed decision 3) fails as well'}")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("stage", choices=["score", "sample", "report", "diagnose", "hr", "freeze", "report_r"])
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--boundaries", help="score: boundaries JSONL from make_boundaries.py")
    ap.add_argument("--quant", help="score: fake-quant checkpoint (all 56 blocks swapped in)")
    ap.add_argument("--quant-name", default="gptq-w3", help="score: name for the quantized model")
    ap.add_argument("--per-problem", type=int, default=4, help="score: boundaries per problem")
    ap.add_argument("--pick-seed", type=int, default=0)
    ap.add_argument("--model-name", help="sample: bf16, or the --quant-name used in score")
    ap.add_argument("--model", help="sample: checkpoint for vLLM (default: the BF16 model)")
    ap.add_argument("--sample-seed", type=int, default=0)
    ap.add_argument("--compare-dir", help="sample: an earlier run's directory, to compare closure counts")
    ap.add_argument("--before-final-only", action="store_true",
                    help="score: draw only boundaries before the **Final Answer** line")
    ap.add_argument("--tables", help="hr: frozen tables (SOP Step 5); freeze: where to write them "
                                     "(default results/proxy)")
    ap.add_argument("--min-count", type=int, default=MIN_COUNT)
    ap.add_argument("--folds", type=int, default=N_FOLDS)
    ap.add_argument("--gpu-memory-utilization", type=float, default=0.8)
    args = ap.parse_args()
    if args.stage == "score":
        if not (args.boundaries and args.quant):
            ap.error("score needs --boundaries and --quant")
        stage_score(args)
    elif args.stage == "sample":
        if not args.model_name:
            ap.error("sample needs --model-name")
        if args.model_name != "bf16" and not args.model:
            ap.error("a quantized model needs --model (its fake-quant checkpoint)")
        stage_sample(args)
    elif args.stage == "report":
        stage_report(args)
    elif args.stage == "diagnose":
        stage_diagnose(args)
    elif args.stage == "hr":
        stage_hr(args)
    elif args.stage == "freeze":
        args.tables = args.tables or os.path.join(REPO, "results", "proxy")
        stage_freeze(args)
    else:
        stage_report_r(args)


if __name__ == "__main__":
    main()
