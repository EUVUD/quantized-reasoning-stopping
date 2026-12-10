"""Linear probes for how long the model will keep thinking (post hoc, after h_M and h_r failed).

Two probes, both ridge regressions on BF16 residual-stream states, trained only on MATH-train
problems that are in neither D_sel nor the held-out set:
  B (boundary probe, "Method B"): the state at a sentence end in the thinking -> log(1 + tokens
    left before </think>). Its score at a boundary is minus the prediction (higher = closer to
    stopping), so it can be checked exactly like h_M on the held-out boundaries of
    outputs/proxy_heldout.
  Q (question probe, after Sheng et al. 2025, arXiv 2506.08390): the state at the last prompt
    token -> log(output tokens). Checked on MATH-500 against the existing BF16 and GPTQ-W3 runs.
Applied to GPTQ-W3, both read the same BF16-trained weights off the quantized model's states
(all 56 blocks swapped in, as in the module scan), so a difference in predictions is the probe's
estimate of what quantization changed.

The whole analysis is post hoc. Its pass rule was fixed on 2026-12-01, after the h_M
re-evaluation and before the probe was trained or run on the held-out boundaries:
  the boundary probe is useful for comparing models only if, on the held-out boundaries before
  the "**Final Answer**" line, (1) its partial Spearman rho with the closure rate, controlling for
  the distance to that line, has a 95% interval above 0 for both models, and (2) the Spearman rho
  of its BF16 - W3 difference with the closure-rate difference has a 95% interval above 0. The
  level rho is reported, not tested (distance alone reaches 0.76/0.71). Layer and ridge strength
  are chosen by 5-fold cross-validation over training problems only.

Stages (GPU stages never share the GPU; run them one after another):
  select    CPU. D_probe: --n problems from the MATH-train candidates of make_problem_sets.py that
            are not in D_sel or the held-out set, split over subject x level strata in MATH-500's
            proportions -> data/problem_sets/probe.jsonl (+ probe.meta.json)
  generate  GPU, vLLM. One BF16 trace per D_probe problem with configs/generation.yaml sampling
            (seed 0) -> outputs/probe/traces_bf16_seed0.jsonl. Resumable.
  features  GPU, HF. States after layers LAYERS at the positions each set needs -> outputs/probe/
  train     CPU. Ridge per layer, 5 folds of problems; picks layer and strength; freezes
            -> results/probe/
  report    CPU. The pre-registered checks, next to h_M on the same boundaries; question probe on
            MATH-500.

Usage (from the repo, in the usual venv):
  python scripts/length_probe.py select --n 300        # done once; refuses to change the set
  python scripts/length_probe.py generate              # ~35 min for 300 problems on the 5070 Ti
  python scripts/length_probe.py features --set d_sel
  python scripts/length_probe.py features --set probe
  python scripts/length_probe.py features --set heldout
  python scripts/length_probe.py features --set math500
  python scripts/length_probe.py train                 # --sets d_sel probe (default)
  python scripts/length_probe.py report

Training rows: at most CAP random sentence ends per trace, all before the trace's "**Final
Answer**" line (the held-out boundaries are too). D_sel contributes the boundaries of
outputs/boundaries_final/d_sel.jsonl (answer sentence onward, correct traces); D_probe every
sentence end of the thinking (make_boundaries.py's sentence rules) of each trace that closes
</think>, plus its last prompt token for the question probe.
"""
import argparse
import collections
import hashlib
import json
import os
import random
import time

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PSETS = os.path.join(REPO, "data", "problem_sets")
OUT = os.path.join(REPO, "outputs", "probe")
RESULTS = os.path.join(REPO, "results", "probe")
PROBE_SEED = 1          # make_problem_sets.py used 0 for D_sel and the held-out set
FIELDS = ("problem", "solution", "answer", "subject", "level", "unique_id")
GEN_SEED = 0


def config():
    import yaml
    return yaml.safe_load(open(os.path.join(REPO, "configs", "generation.yaml")))


def sha256_file(path):
    return hashlib.sha256(open(path, "rb").read()).hexdigest()


def read_jsonl(path):
    return [json.loads(line) for line in open(path, encoding="utf-8")]


def prompt_ids(tok, cfg, problem):
    """The prompt exactly as scripts/generate.py builds it."""
    content = problem + "\n\n" + cfg["prompt"]["instruction"]
    assert cfg["prompt"]["use_chat_template"] and cfg["prompt"]["system_prompt"] is None
    return tok.apply_chat_template([{"role": "user", "content": content}], tokenize=True,
                                   add_generation_prompt=True)


# ----------------------------------------------------------------------------- select

def quotas(strata, n):
    """Largest-remainder split of n over the strata in MATH-500's proportions (ties: stratum order)."""
    total = sum(s["math500"] for s in strata)
    exact = [n * s["math500"] / total for s in strata]
    q = [int(x) for x in exact]
    order = sorted(range(len(strata)), key=lambda i: (-(exact[i] - q[i]), i))
    for i in order[: n - sum(q)]:
        q[i] += 1
    return q


def stage_select(args):
    meta = json.load(open(os.path.join(PSETS, "meta.json")))
    raw = os.path.join(REPO, "data", "prm800k", "train.jsonl")
    assert sha256_file(raw) == meta["source"]["sha256"], f"{raw} is not the pinned PRM800K file"
    used = {r["unique_id"] for name in ("d_sel", "heldout") for r in read_jsonl(os.path.join(PSETS, f"{name}.jsonl"))}
    excluded = {u for v in meta["excluded"].values() for u in v["unique_ids"]}
    cand = [r for r in read_jsonl(raw)
            if r["unique_id"].startswith("train/") and r["unique_id"] not in used | excluded]
    assert len(used) == 300 and len(cand) == meta["candidates"] - len(used), (len(used), len(cand))
    by = collections.defaultdict(list)
    for r in cand:
        by[(r["subject"], r["level"])].append(r)
    rng = random.Random(PROBE_SEED)
    picked = []
    for s, q in zip(meta["strata"], quotas(meta["strata"], args.n)):
        pool = sorted(by[(s["subject"], s["level"])], key=lambda r: r["unique_id"])
        assert len(pool) >= q, (s, q, len(pool))
        rng.shuffle(pool)
        picked += pool[:q]
    picked.sort(key=lambda r: r["unique_id"])
    assert len(picked) == args.n and not {r["unique_id"] for r in picked} & used
    text = "".join(json.dumps({k: r[k] for k in FIELDS}, ensure_ascii=False) + "\n" for r in picked)
    out = os.path.join(PSETS, "probe.jsonl")
    if os.path.exists(out):
        if open(out, encoding="utf-8").read() != text:
            raise SystemExit(f"{out} exists with different problems; traces may depend on it. Not replacing it.")
        print(f"{out} already holds the same {len(picked)} problems")
        return
    with open(out, "w", encoding="utf-8") as f:
        f.write(text)
    json.dump({"source": meta["source"], "excludes": ["d_sel", "heldout", *meta["excluded"]],
               "candidates_left": len(cand), "n": args.n, "seed": PROBE_SEED,
               "rule": "subject x level strata in MATH-500 proportions (largest remainder); each "
                       "stratum's candidates sorted by unique_id, shuffled with one random.Random(seed)",
               "sha256": hashlib.sha256(text.encode()).hexdigest()},
              open(os.path.join(PSETS, "probe.meta.json"), "w"), indent=2)
    print(f"wrote {len(picked)} problems to {out} ({len(cand)} candidates were left after D_sel and held-out)")


# ----------------------------------------------------------------------------- generate

def completed_rows(path):
    """Rows already saved; an interrupted last line (no newline) is dropped from the file."""
    if not os.path.exists(path):
        return []
    data = open(path, "rb").read()
    keep = data[: data.rfind(b"\n") + 1]
    if keep != data:
        open(path, "wb").write(keep)
        print(f"dropped an interrupted last line from {path}")
    return [json.loads(line) for line in keep.decode("utf-8").splitlines()]


def stage_generate(args):
    from transformers import AutoTokenizer
    cfg = config()
    problems = read_jsonl(os.path.join(PSETS, "probe.jsonl"))
    tok = AutoTokenizer.from_pretrained(cfg["model_id"])
    prompts = [prompt_ids(tok, cfg, p["problem"]) for p in problems]
    max_tokens = args.max_tokens or cfg["sampling"]["max_new_tokens"]
    os.makedirs(OUT, exist_ok=True)
    out = os.path.join(OUT, f"traces_bf16_seed{GEN_SEED}.jsonl")
    done = {r["problem_id"] for r in completed_rows(out)}
    if len(done) == len(problems):
        print(f"already complete: {out}")
        return
    json.dump({"problems_sha256": sha256_file(os.path.join(PSETS, "probe.jsonl")), "model": cfg["model_id"],
               "temperature": cfg["sampling"]["temperature"], "top_p": cfg["sampling"]["top_p"],
               "max_tokens": max_tokens, "seed": GEN_SEED},
              open(out.replace(".jsonl", ".meta.json"), "w"), indent=2)

    from vllm import LLM, SamplingParams
    from vllm.sampling_params import RequestOutputKind
    llm = LLM(model=cfg["model_id"], dtype="bfloat16", seed=GEN_SEED,
              max_model_len=max(map(len, prompts)) + max_tokens,
              gpu_memory_utilization=args.gpu_memory_utilization)
    params = SamplingParams(temperature=cfg["sampling"]["temperature"], top_p=cfg["sampling"]["top_p"],
                            n=1, max_tokens=max_tokens, seed=GEN_SEED,
                            output_kind=RequestOutputKind.FINAL_ONLY)
    engine, pending = llm.llm_engine, {}
    for i, (p, ids) in enumerate(zip(problems, prompts)):
        if p["unique_id"] not in done:
            pending[str(i)] = (p["unique_id"], ids)
            engine.add_request(str(i), {"prompt_token_ids": ids}, params)
    start, n_done = time.time(), len(done)
    with open(out, "a", encoding="utf-8") as f:
        while engine.has_unfinished_requests():
            for resp in engine.step():
                if not resp.finished:
                    continue
                pid, ids = pending.pop(resp.request_id)
                o = resp.outputs[0]
                f.write(json.dumps({"problem_id": pid, "seed": GEN_SEED, "prompt_token_ids": ids,
                                    "output_token_ids": list(o.token_ids), "output_text": o.text,
                                    "num_output_tokens": len(o.token_ids),
                                    "finish_reason": o.finish_reason}, ensure_ascii=False) + "\n")
                f.flush()
                n_done += 1
                print(f"{n_done}/{len(problems)} | {pid} | {len(o.token_ids)} tokens | "
                      f"{time.time() - start:.0f} s", flush=True)
    assert not pending, f"{len(pending)} requests unfinished; rerun to resume"
    print(f"DONE: {out}")


# ----------------------------------------------------------------------------- features

LAYERS = (4, 8, 12, 16, 20, 24, 28)   # residual stream after these decoder layers (1-based)
CAP = 64                              # training positions kept per trace, drawn at random
QUANT = os.path.join(REPO, "checkpoints", "gptq-w3-fake")
HELDOUT_DIR = os.path.join(REPO, "outputs", "proxy_heldout")


def hidden_at(model, ids, positions):
    """float16 array [len(LAYERS), len(positions), d]: the states after each layer in LAYERS at the
    given positions of one teacher-forced pass (no logits are computed)."""
    import numpy as np
    import torch
    grabbed, hooks = {}, []
    idx = torch.tensor(positions, device="cuda")
    for L in LAYERS:
        def hook(_mod, _inp, out, L=L):
            h = out[0] if isinstance(out, tuple) else out
            grabbed[L] = h[0, idx].float().cpu()
        hooks.append(model.model.layers[L - 1].register_forward_hook(hook))
    try:
        with torch.inference_mode():
            model.model(input_ids=torch.tensor([ids[: max(positions) + 1]], device="cuda"), use_cache=False)
    finally:
        for h in hooks:
            h.remove()
        # Under WSL a full card spills into shared system memory instead of raising OOM, so the caching
        # allocator never releases its blocks and long traces crawl; start every pass from the weights.
        torch.cuda.empty_cache()
    return np.stack([grabbed[L].numpy() for L in LAYERS]).astype(np.float16)


def header_start(ids, heads):
    """Index of the last "**Final Answer" header in ids (scorer.final_from's rule), or None."""
    return next((i for i in range(len(ids) - 3, -1, -1) if tuple(ids[i:i + 3]) in heads), None)


def sentence_ends(tok, think):
    """Token indices (into `think`) of each sentence's last token, by make_boundaries.py's rules 2
    and 5; None if the thinking cannot be decoded byte for byte."""
    import bisect
    from make_boundaries import BYTE_OF, sentences
    pieces = tok.convert_ids_to_tokens(think)
    try:
        raw = bytes(BYTE_OF[c] for p in pieces for c in p)
        text = raw.decode("utf-8")
    except (KeyError, UnicodeDecodeError):
        return None
    byte_ends, n = [], 0
    for p in pieces:
        n += len(p)
        byte_ends.append(n)
    ends = [bisect.bisect_right(byte_ends, len(text[:e].encode())) - 1 for _, e in sentences(text)]
    return sorted({t for t in ends if t >= 0})


def stage_features(args):
    import numpy as np
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    import scorer
    from module_swap import load_quant_weights, read_boundaries, variant

    cfg = config()
    tok = AutoTokenizer.from_pretrained(cfg["model_id"])
    heads = {forced for forced, _ in scorer.marker_paths(tok)[scorer.FINAL]}
    think_end = tok.convert_tokens_to_ids(scorer.THINK_END)
    model = AutoModelForCausalLM.from_pretrained(cfg["model_id"], dtype=torch.bfloat16).to("cuda").eval()
    n_layers = model.config.num_hidden_layers
    os.makedirs(OUT, exist_ok=True)
    out_path = os.path.join(OUT, f"features_{args.set}.npz")
    rng = random.Random(0)
    start = time.time()

    assistant = tok.convert_tokens_to_ids("<｜Assistant｜>")

    def prompt_len(ids, problem):
        """Length of the prompt at the start of ids: generate.py's prompt, or failing that, everything
        up to the template's tail after the Assistant token (traces from another generator)."""
        prompt = prompt_ids(tok, cfg, problem)
        if ids[: len(prompt)] == prompt:
            return len(prompt)
        tail = prompt[prompt.index(assistant):]
        i = ids.index(assistant)
        assert ids[i: i + len(tail)] == tail, "cannot find where the prompt ends"
        return i + len(tail)

    def boundary_rows(ids, n_prompt, positions, pid, source):
        """Training rows at `positions` (sentence ends before the header), at most CAP of them."""
        hs = header_start(ids, heads)
        pos = [p for p in positions if p >= n_prompt and (hs is None or p < hs)]
        pos = sorted(rng.sample(pos, min(CAP, len(pos))))
        return pos, [{"problem_id": pid, "source": source, "position": p,
                      "remaining": len(ids) - 1 - p, "elapsed": p - n_prompt + 1} for p in pos]

    if args.set in ("d_sel", "probe"):
        feats, meta, qfeats, qmeta = [], [], [], []
        if args.set == "d_sel":
            problems = {p["unique_id"]: p for p in read_jsonl(os.path.join(PSETS, "d_sel.jsonl"))}
            rows, _ = read_boundaries(os.path.join(REPO, "outputs", "boundaries_final", "d_sel.jsonl"))
            items = [(r["problem_id"], r["input_ids"], r["positions"], None) for r in rows]
        else:
            problems = {p["unique_id"]: p for p in read_jsonl(os.path.join(PSETS, "probe.jsonl"))}
            items = []
            for r in read_jsonl(os.path.join(OUT, f"traces_bf16_seed{GEN_SEED}.jsonl")):
                out_ids, n_prompt = r["output_token_ids"], len(r["prompt_token_ids"])
                if think_end in out_ids:
                    think = out_ids[: out_ids.index(think_end)]
                    ends = sentence_ends(tok, think) or []
                    items.append((r["problem_id"], r["prompt_token_ids"] + think,
                                  [n_prompt + t for t in ends], r))
                else:
                    items.append((r["problem_id"], r["prompt_token_ids"], [], r))
        for i, (pid, ids, positions, gen) in enumerate(items, 1):
            n_prompt = prompt_len(ids, problems[pid]["problem"])
            pos, m = boundary_rows(ids, n_prompt, positions, pid, args.set)
            want = ([n_prompt - 1] if gen is not None else []) + pos
            if want:
                h = hidden_at(model, ids, want)
                if gen is not None:   # question probe: last prompt token -> log(output tokens)
                    qfeats.append(h[:, :1])
                    qmeta.append({"problem_id": pid, "num_output_tokens": gen["num_output_tokens"],
                                  "finish_reason": gen["finish_reason"]})
                    h = h[:, 1:]
                if pos:
                    feats.append(h)
                    meta += m
            if i % 25 == 0 or i == len(items):
                print(f"{i}/{len(items)} traces, {len(meta)} positions, {time.time() - start:.0f} s", flush=True)
        arrays = {"X": np.concatenate(feats, 1), "meta": np.array(json.dumps(meta))}
        if qfeats:
            arrays.update(QX=np.concatenate(qfeats, 1), qmeta=np.array(json.dumps(qmeta)))
        np.savez(out_path, layers=np.array(LAYERS), **arrays)

    elif args.set == "heldout":
        scores = [r for r in read_jsonl(os.path.join(HELDOUT_DIR, "scores.jsonl")) if not r["after_final"]]
        meta_h = json.load(open(os.path.join(HELDOUT_DIR, "scores.meta.json")))
        assert meta_h["quant_name"] == "gptq-w3"
        assert meta_h["boundaries"].endswith("outputs/boundaries_final/heldout.jsonl"), meta_h["boundaries"]
        traces = {(r["problem_id"], r["seed"]): r for r in read_boundaries(
            os.path.join(REPO, "outputs", "boundaries_final", "heldout.jsonl"))[0]}
        problems = {p["unique_id"]: p for p in read_jsonl(os.path.join(PSETS, "heldout.jsonl"))}
        by_trace = collections.defaultdict(list)
        for s in scores:
            by_trace[(s["problem_id"], s["seed"])].append(s)
        quant = load_quant_weights(QUANT, n_layers)
        work, meta = [], []
        for key, ss in sorted(by_trace.items()):
            ss.sort(key=lambda s: s["position"])
            ids = traces[key]["input_ids"]
            n_prompt = prompt_len(ids, problems[key[0]]["problem"])
            hs = header_start(ids, heads)
            work.append((ids, [s["position"] for s in ss]))
            meta += [{"problem_id": s["problem_id"], "seed": s["seed"], "boundary": s["boundary"],
                      "position": s["position"], "elapsed": s["position"] - n_prompt + 1,
                      "to_header": (hs if hs is not None else len(ids)) - s["position"],
                      "has_header": hs is not None, "log_h": s["log_h"]} for s in ss]
        fb = [hidden_at(model, ids, pos) for ids, pos in work]
        print(f"BF16: {len(work)} traces, {len(meta)} boundaries, {time.time() - start:.0f} s", flush=True)
        with variant(model, quant, None, "all", n_layers):   # all 56 blocks quantized, as in scores.jsonl
            fw = [hidden_at(model, ids, pos) for ids, pos in work]
        print(f"W3: done, {time.time() - start:.0f} s", flush=True)
        np.savez(out_path, layers=np.array(LAYERS), Xb=np.concatenate(fb, 1), Xw=np.concatenate(fw, 1),
                 meta=np.array(json.dumps(meta)))

    elif args.set == "math500":
        from datasets import load_dataset
        data = list(load_dataset(cfg["dataset"], split="test"))
        assert len(data) == 500
        quant = load_quant_weights(QUANT, n_layers)
        prompts = [prompt_ids(tok, cfg, p["problem"]) for p in data]
        fb = [hidden_at(model, ids, [len(ids) - 1]) for ids in prompts]
        with variant(model, quant, None, "all", n_layers):
            fw = [hidden_at(model, ids, [len(ids) - 1]) for ids in prompts]
        print(f"500 prompts under BF16 and W3, {time.time() - start:.0f} s", flush=True)
        lengths = collections.defaultdict(dict)
        for m in ("bf16", "gptq-w3"):
            for s in cfg["seeds"]:
                for r in read_jsonl(os.path.join(REPO, "outputs", f"{m}_seed{s}.jsonl")):
                    lengths[r["problem_id"]].setdefault(m, []).append(r["num_output_tokens"])
        meta = [{"problem_id": p["unique_id"], "level": p["level"], "subject": p["subject"],
                 "lengths": lengths[p["unique_id"]]} for p in data]
        np.savez(out_path, layers=np.array(LAYERS), Xb=np.concatenate(fb, 1), Xw=np.concatenate(fw, 1),
                 meta=np.array(json.dumps(meta)))
    print(f"wrote {out_path} in {time.time() - start:.0f} s")


# ----------------------------------------------------------------------------- statistics

ALPHAS = (1e-4, 1e-3, 1e-2, 1e-1, 1.0)   # ridge strength = alpha x number of training rows
N_FOLDS = 5


def rankdata(a):
    """Average ranks (ties share the mean of their ranks), as scipy.stats.rankdata."""
    import numpy as np
    a = np.asarray(a)
    s = np.argsort(a, kind="mergesort")
    inv = np.empty(len(a), dtype=np.intp)
    inv[s] = np.arange(len(a))
    a = a[s]
    obs = np.r_[True, a[1:] != a[:-1]]
    dense = obs.cumsum()[inv]
    count = np.r_[np.nonzero(obs)[0], len(obs)]
    return 0.5 * (count[dense] + count[dense - 1] + 1)


def rho(x, y):
    import numpy as np
    rx, ry = rankdata(x), rankdata(y)
    if rx.std() == 0 or ry.std() == 0:
        return float("nan")
    return float(np.corrcoef(rx, ry)[0, 1])


def partial_rho(x, y, z):
    """Spearman partial correlation of x and y given z."""
    rxy, rxz, ryz = rho(x, y), rho(x, z), rho(y, z)
    return (rxy - rxz * ryz) / ((1 - rxz ** 2) * (1 - ryz ** 2)) ** 0.5


def boot_ci(stat, groups, *cols, n_boot=2000, seed=0):
    """stat(*cols) and a 95% interval from resampling groups (problems) with replacement."""
    import numpy as np
    groups = np.asarray(groups)
    uniq, inv = np.unique(groups, return_inverse=True)
    members = [np.nonzero(inv == g)[0] for g in range(len(uniq))]
    rng = np.random.default_rng(seed)
    est, boots = stat(*cols), []
    for _ in range(n_boot):
        idx = np.concatenate([members[g] for g in rng.integers(0, len(uniq), len(uniq))])
        v = stat(*(c[idx] for c in cols))
        if v == v:
            boots.append(v)
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return est, (float(lo), float(hi))


def fmt(est, ci):
    return f"{est:+.3f} [{ci[0]:+.3f}, {ci[1]:+.3f}]"


def problem_mean(groups, values):
    import numpy as np
    by = collections.defaultdict(list)
    for g, v in zip(groups, values):
        by[g].append(v)
    return float(np.mean([np.mean(v) for v in by.values()]))


def folds(problem_ids):
    """5 folds of problems: sorted ids, shuffled with random.Random(0), dealt round-robin
    (proxy_validation.fold_of's rule)."""
    ids = sorted(set(problem_ids))
    random.Random(0).shuffle(ids)
    f = {pid: i % N_FOLDS for i, pid in enumerate(ids)}
    import numpy as np
    return np.array([f[p] for p in problem_ids])


def ridge_fit(X, y, alphas):
    """Standardize on X, then ridge weights for each alpha: [(mu, sd, w, intercept), ...]."""
    import numpy as np
    X = X.astype(np.float64)
    mu, sd = X.mean(0), X.std(0) + 1e-6
    Z = (X - mu) / sd
    ym = y.mean()
    ev, V = np.linalg.eigh(Z.T @ Z)
    Vb = V.T @ (Z.T @ (y - ym))
    return [(mu, sd, V @ (Vb / (ev + a * len(y))), ym) for a in alphas]


def ridge_predict(model, X):
    import numpy as np
    mu, sd, w, ym = model
    return ((X.astype(np.float64) - mu) / sd) @ w + ym


def cross_validate(X, y, groups):
    """Out-of-fold Spearman rho for every layer x alpha; X is [layers, rows, d]."""
    import numpy as np
    fold = folds(list(groups))
    table = np.zeros((X.shape[0], len(ALPHAS)))
    for li in range(X.shape[0]):
        pred = np.zeros((len(ALPHAS), len(y)))
        for k in range(N_FOLDS):
            tr, te = fold != k, fold == k
            for ai, m in enumerate(ridge_fit(X[li][tr], y[tr], ALPHAS)):
                pred[ai, te] = ridge_predict(m, X[li][te])
        table[li] = [rho(p, y) for p in pred]
    return table


# ----------------------------------------------------------------------------- train

def load_set(name):
    import numpy as np
    d = np.load(os.path.join(OUT, f"features_{name}.npz"))
    assert tuple(d["layers"]) == LAYERS
    return d


def stage_train(args):
    import numpy as np
    os.makedirs(RESULTS, exist_ok=True)
    summary = {"layers": LAYERS, "alphas": ALPHAS, "train_sets": args.sets}

    # boundary probe
    Xs, meta = [], []
    for name in args.sets:
        d = load_set(name)
        Xs.append(d["X"])
        meta += json.loads(str(d["meta"]))
    X = np.concatenate(Xs, 1)
    y = np.log1p([m["remaining"] for m in meta])
    groups = [m["problem_id"] for m in meta]
    print(f"boundary probe: {len(y)} positions from {len(set(groups))} problems ({', '.join(args.sets)})")
    table = cross_validate(X, y, groups)
    li, ai = np.unravel_index(np.nanargmax(table), table.shape)
    elapsed_rho = rho(np.log1p([m["elapsed"] for m in meta]), y)
    print("out-of-fold Spearman rho with log(1 + tokens left), rows = layer, columns = alpha:")
    print("        " + "  ".join(f"{a:>7g}" for a in ALPHAS))
    for L, row in zip(LAYERS, table):
        print(f"  L{L:<4d} " + "  ".join(f"{v:+7.3f}" for v in row))
    print(f"chosen: layer {LAYERS[li]}, alpha {ALPHAS[ai]} (rho {table[li, ai]:+.3f}); "
          f"tokens already written alone: rho {elapsed_rho:+.3f}")
    mu, sd, w, ym = ridge_fit(X[li], y, [ALPHAS[ai]])[0]
    np.savez(os.path.join(RESULTS, "boundary_probe.npz"), layer=LAYERS[li], alpha=ALPHAS[ai],
             mu=mu, sd=sd, w=w, intercept=ym)
    summary["boundary"] = {"n_positions": len(y), "n_problems": len(set(groups)), "cv_rho": table.tolist(),
                           "layer": LAYERS[li], "alpha": ALPHAS[ai], "elapsed_rho": elapsed_rho}

    # question probe (only D_probe has whole-output lengths)
    if "probe" in args.sets:
        d = load_set("probe")
        qmeta = json.loads(str(d["qmeta"]))
        QX = d["QX"]
        qy = np.log([m["num_output_tokens"] for m in qmeta])
        qtable = cross_validate(QX, qy, [m["problem_id"] for m in qmeta])
        qli, qai = np.unravel_index(np.nanargmax(qtable), qtable.shape)
        print(f"\nquestion probe: {len(qy)} problems; out-of-fold rho by layer (best alpha): " +
              ", ".join(f"L{L} {row.max():+.3f}" for L, row in zip(LAYERS, qtable)))
        print(f"chosen: layer {LAYERS[qli]}, alpha {ALPHAS[qai]} (rho {qtable[qli, qai]:+.3f})")
        mu, sd, w, ym = ridge_fit(QX[qli], qy, [ALPHAS[qai]])[0]
        np.savez(os.path.join(RESULTS, "question_probe.npz"), layer=LAYERS[qli], alpha=ALPHAS[qai],
                 mu=mu, sd=sd, w=w, intercept=ym)
        summary["question"] = {"n_problems": len(qy), "cv_rho": qtable.tolist(), "layer": LAYERS[qli],
                               "alpha": ALPHAS[qai],
                               "truncated": sum(m["finish_reason"] == "length" for m in qmeta)}
    json.dump(summary, open(os.path.join(RESULTS, "train.json"), "w"), indent=2)


# ----------------------------------------------------------------------------- report

def load_probe(name):
    import numpy as np
    p = np.load(os.path.join(RESULTS, f"{name}_probe.npz"))
    return int(p["layer"]), (p["mu"], p["sd"], p["w"], float(p["intercept"]))


def stage_report(args):
    import numpy as np
    report = {}
    d = load_set("heldout")
    meta = json.loads(str(d["meta"]))
    layer, probe = load_probe("boundary")
    li = LAYERS.index(layer)
    samples = {m: {(s["problem_id"], s["seed"], s["boundary"]): s
                   for s in read_jsonl(os.path.join(HELDOUT_DIR, f"samples_{m}.jsonl"))} for m in ("bf16", "gptq-w3")}
    keys = [(m["problem_id"], m["seed"], m["boundary"]) for m in meta]
    g = np.array([k[0] for k in keys])
    rate = {m: np.array([samples[m][k]["closures"] / samples[m][k]["n"] for k in keys]) for m in samples}
    near = -np.array([m["to_header"] for m in meta], dtype=float)      # closer to the header = larger
    scores = {
        "boundary probe": {"bf16": -ridge_predict(probe, d["Xb"][li]), "gptq-w3": -ridge_predict(probe, d["Xw"][li])},
        "h_M": {m: np.array([x["log_h"][m] for x in meta]) for m in samples},
    }
    print(f"Held-out: {len(keys)} boundaries before the **Final Answer** line, {len(set(g))} problems "
          f"(boundary probe: layer {layer}; {sum(not m['has_header'] for m in meta)} boundaries in traces without the line)")
    print(f"distance to the line alone vs closure: " + ", ".join(
        f"{m} {fmt(*boot_ci(rho, g, near, rate[m]))}" for m in samples))
    # ceiling for the gap check: split-half reliability of the 8-sample closure difference
    rs = random.Random(1)
    rels = []
    for _ in range(100):
        a, b = [], []
        for k in keys:
            cb, cw = samples["bf16"][k]["closed"], samples["gptq-w3"][k]["closed"]
            ib, iw = rs.sample(range(len(cb)), len(cb)), rs.sample(range(len(cw)), len(cw))
            h = len(cb) // 2
            a.append(np.mean([cb[i] for i in ib[:h]]) - np.mean([cw[i] for i in iw[:h]]))
            b.append(np.mean([cb[i] for i in ib[h:]]) - np.mean([cw[i] for i in iw[h:]]))
        rels.append(np.corrcoef(a, b)[0, 1])
    half = float(np.mean(rels))
    ceiling = max(2 * half / (1 + half), 0) ** 0.5
    dc = rate["bf16"] - rate["gptq-w3"]
    print(f"measured closure gap BF16 - W3: {100 * problem_mean(g, dc):+.2f} pp; "
          f"ceiling for the gap rho ~ {ceiling:.2f}\n")
    for name, s in scores.items():
        r = {}
        print(name)
        for m in samples:
            lv = boot_ci(rho, g, s[m], rate[m])
            pr = boot_ci(partial_rho, g, s[m], rate[m], near)
            r[m] = {"level": lv, "partial": pr, "with_distance": rho(s[m], near)}
            print(f"  {m:8s} level rho {fmt(*lv)} | with distance {rho(s[m], near):+.3f} | "
                  f"partial rho given distance {fmt(*pr)}")
        ds = s["bf16"] - s["gptq-w3"]
        gp = boot_ci(rho, g, ds, dc)
        r["gap"] = gp
        r["mean_score_diff"] = problem_mean(g, ds)
        print(f"  gap: rho(score BF16 - W3, closure BF16 - W3) {fmt(*gp)}; mean score difference {r['mean_score_diff']:+.3f}")
        if name == "boundary probe":
            ok = all(r[m]["partial"][1][0] > 0 for m in samples) and gp[1][0] > 0
            r["preregistered"] = "PASS" if ok else "FAIL"
            print(f"  pre-registered checks (partial rho > 0 for both models and gap rho > 0, by 95% interval): "
                  f"{r['preregistered']}")
            print(f"  W3 predicted to need {100 * (np.exp(r['mean_score_diff']) - 1):+.1f}% more tokens "
                  f"after these boundaries than BF16 (mean over problems)")
        report[name] = r
        print()

    q = os.path.join(RESULTS, "question_probe.npz")
    if os.path.exists(q) and os.path.exists(os.path.join(OUT, "features_math500.npz")):
        d = load_set("math500")
        meta = json.loads(str(d["meta"]))
        layer, probe = load_probe("question")
        li = LAYERS.index(layer)
        pb, pw = ridge_predict(probe, d["Xb"][li]), ridge_predict(probe, d["Xw"][li])
        logl = {m: [np.log(x["lengths"][m]) for x in meta] for m in ("bf16", "gptq-w3")}
        ab = np.array([v.mean() for v in logl["bf16"]])
        aw = np.array([v.mean() for v in logl["gptq-w3"]])
        level = np.array([x["level"] for x in meta], dtype=float)
        g = np.array([x["problem_id"] for x in meta])
        noise = np.mean([v.var(ddof=1) / len(v) for m in logl for v in logl[m]]) * 2
        rel = 1 - noise / np.var(aw - ab, ddof=1)
        print(f"Question probe on MATH-500 (layer {layer}; actual = mean log output tokens over 3 seeds, "
              f"truncated runs count as 32768)")
        rq = {}
        for m, p, a in (("bf16", pb, ab), ("gptq-w3", pw, aw)):
            lv, pr = boot_ci(rho, g, p, a), boot_ci(partial_rho, g, p, a, level)
            rq[m] = {"level": lv, "partial_given_math_level": pr}
            print(f"  {m:8s} rho(prediction, actual) {fmt(*lv)} | partial given MATH level {fmt(*pr)}")
        gp = boot_ci(rho, g, pw - pb, aw - ab)
        rq["gap"] = gp
        rq["ceiling"] = max(rel, 0) ** 0.5
        print(f"  gap: rho(prediction W3 - BF16, actual W3 - BF16) {fmt(*gp)}; ceiling ~ {rq['ceiling']:.2f}")
        print(f"  mean difference W3 - BF16: predicted {100 * (np.exp(np.mean(pw - pb)) - 1):+.1f}%, "
              f"actual {100 * (np.exp(np.mean(aw - ab)) - 1):+.1f}% (geometric mean of output length)")
        report["question probe"] = rq
    json.dump(report, open(os.path.join(RESULTS, "report.json"), "w"), indent=2)


# ----------------------------------------------------------------------------- main

def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="stage", required=True)
    p = sub.add_parser("select")
    p.add_argument("--n", type=int, default=300)
    p = sub.add_parser("generate")
    p.add_argument("--max-tokens", type=int, help="default: configs/generation.yaml (32768)")
    p.add_argument("--gpu-memory-utilization", type=float, default=0.8)
    p = sub.add_parser("features")
    p.add_argument("--set", required=True, choices=["d_sel", "probe", "heldout", "math500"])
    p = sub.add_parser("train")
    p.add_argument("--sets", nargs="+", default=["d_sel", "probe"], choices=["d_sel", "probe"])
    sub.add_parser("report")
    args = ap.parse_args()
    {"select": stage_select, "generate": stage_generate, "features": stage_features,
     "train": stage_train, "report": stage_report}[args.stage](args)


if __name__ == "__main__":
    main()
