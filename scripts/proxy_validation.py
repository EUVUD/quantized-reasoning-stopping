"""Validate the stopping score against what the model then does (midway report, Section 4.2).

At a sample of boundaries we sample eight continuations and count how many close </think> within
1,024 tokens. The score passes if, across boundaries, higher h_M(b) goes with more closures:
Spearman rho >= 0.5 for both BF16 and GPTQ-W3. If not, modules are ranked by mean continuation
length instead and analyses that use G_Q are deferred (midway report, Sections 4.2 and 6).

Three stages, so the HF model (scoring) and vLLM (sampling) never share the GPU:
  1. score   pick the boundaries and compute log h_M there for BF16 and for the quantized model
             (all 56 blocks swapped in, exactly as in the module scan) -> OUT_DIR/scores.jsonl
  2. sample  for one model, eight continuations per picked boundary with vLLM, using the sampling
             settings of configs/generation.yaml and max_tokens 1024; a continuation closes when it
             emits </think> -> OUT_DIR/samples_{model_name}.jsonl
  3. report  Spearman rho between h_M and the closure rate, per model, with a 95% interval from
             bootstrapping problems; also over the boundaries before the "**Final Answer**" line only

Which boundaries: for each problem, its first usable trace (lowest seed) and --per-problem of its
boundaries drawn at random (--pick-seed), so every problem weighs the same. Each row records
whether the boundary comes at or after the trace's "**Final Answer**" line (scorer.final_from).

Usage:
  python scripts/proxy_validation.py score --boundaries FILE --quant checkpoints/gptq-w3-fake --out-dir outputs/proxy
  python scripts/proxy_validation.py sample --out-dir outputs/proxy --model-name bf16
  python scripts/proxy_validation.py sample --out-dir outputs/proxy --model-name gptq-w3 --model checkpoints/gptq-w3-fake
  python scripts/proxy_validation.py report --out-dir outputs/proxy

Tool defaults we override: vLLM samples with temperature and top-p from configs/generation.yaml,
n=8, max_tokens=1024 and stop_token_ids=[</think>] (a closed continuation needs no more tokens).
"""
import argparse
import collections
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


def pick(rows, per_problem, seed):
    """One trace per problem (lowest seed) and up to `per_problem` of its positions, at random."""
    first = {}
    for r in rows:
        if r["problem_id"] not in first or r["seed"] < first[r["problem_id"]]["seed"]:
            first[r["problem_id"]] = r
    rng = random.Random(seed)
    picked = []
    for pid in sorted(first):                      # fixed order, so the draw is reproducible
        r = first[pid]
        k = sorted(rng.sample(range(len(r["positions"])), min(per_problem, len(r["positions"]))))
        picked.append((r, k))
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
    picked = pick(rows, args.per_problem, args.pick_seed)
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
               "quant_name": args.quant_name, "per_problem": args.per_problem, "pick_seed": args.pick_seed},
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
            }) + "\n")
    print(f"{len(rows)} boundaries x {N_SAMPLES} continuations in {time.time() - start:.0f} s -> {out_path}")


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


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("stage", choices=["score", "sample", "report"])
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--boundaries", help="score: boundaries JSONL from make_boundaries.py")
    ap.add_argument("--quant", help="score: fake-quant checkpoint (all 56 blocks swapped in)")
    ap.add_argument("--quant-name", default="gptq-w3", help="score: name for the quantized model")
    ap.add_argument("--per-problem", type=int, default=4, help="score: boundaries per problem")
    ap.add_argument("--pick-seed", type=int, default=0)
    ap.add_argument("--model-name", help="sample: bf16, or the --quant-name used in score")
    ap.add_argument("--model", help="sample: checkpoint for vLLM (default: the BF16 model)")
    ap.add_argument("--sample-seed", type=int, default=0)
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
    else:
        stage_report(args)


if __name__ == "__main__":
    main()
