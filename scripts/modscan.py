"""Module scan with word probabilities: the one scan that every scan-based 3.25-bit ranking comes from.

Same design as module_swap.py's downgrade scan (BF16 with ONE block replaced by its GPTQ-W3
weights, and the whole W3 model as the last variant), one plain forward pass per trace and
variant. Besides the KL to BF16, it keeps at every boundary the log-probability that the next
token is
  C  a reconsidering word (HESITATE below, with or without a leading space)
  K  a concluding word (CONCLUDE below)
  T  </think>

The stopping score dR of a variant is the mean change of log C/(C+K) from BF16, over the
boundaries where C + K >= 0.05 in BF16; positive means the variant reconsiders more. dR is post
hoc: it was designed after the planned score h_M (scorer.py) failed its validation. Its two
other forms, reported as a sensitivity check, are
  dR_K    the same with K on top, sign flipped so that positive still means worse
  dR_log  the mean change of log(C/K)
Every value is averaged over the boundaries of a problem first, then over problems.

Usage:
  python scripts/modscan.py --quant W3_FAKE_DIR --boundaries FILE --out SCAN.jsonl
  add --one-trace-per-problem to scan only each problem's lowest-seed trace (the held-out scan)
  add --limit N for a test run on the first N traces

Output: one row per trace and variant ("bf16" with layer -1, the 56 blocks, then "all"):
problem_id, seed, layer, block, n, and the per-boundary lists lc, lk, lt (log C, K, T) and kl.
"""
import argparse
import collections
import json
import os
import time

import numpy as np
import torch
import yaml
from transformers import AutoModelForCausalLM, AutoTokenizer

from module_swap import REPO, kl, load_quant_weights, next_token_logprobs, read_boundaries, variant, variants

HESITATE = ["Wait", "But", "Alternatively", "Hmm", "Perhaps", "Maybe", "However"]
CONCLUDE = ["So", "Therefore", "Thus", "Hence", "Final"]
MIN_MASS = 0.05                          # dR only uses boundaries where C + K is at least this in BF16
MEASURES = ["dR", "dR_K", "dR_log", "KL"]


def token_ids(tokenizer, words):
    """First-token ids of the words, in both spellings, keeping only words that are a single token."""
    ids = set()
    for word in words:
        for spelling in (word, " " + word):
            t = tokenizer.encode(spelling, add_special_tokens=False)
            if len(t) == 1:
                ids.add(t[0])
    return torch.tensor(sorted(ids), device="cuda")


def per_problem_values(scan_path):
    """Read a scan file: {(layer, block) or "all": {measure: array with one value per problem}}.

    Problems are in sorted order, so the arrays of two blocks line up.
    """
    ref = {}                                                      # BF16's (log C, log K) per trace
    sums = collections.defaultdict(lambda: collections.defaultdict(lambda: np.zeros(6)))
    for line in open(scan_path):
        r = json.loads(line)
        trace, c, k = (r["problem_id"], r["seed"]), np.array(r["lc"]), np.array(r["lk"])
        if r["layer"] == -1:                                      # the BF16 row comes first for each trace
            ref[trace] = (c, k)
            continue
        c0, k0 = ref[trace]
        use = np.exp(c0) + np.exp(k0) >= MIN_MASS
        both, both0 = np.logaddexp(c, k), np.logaddexp(c0, k0)    # log(C + K)
        key = "all" if r["block"] == "all" else (r["layer"], r["block"])
        sums[key][r["problem_id"]] += [
            ((c - both) - (c0 - both0))[use].sum(),               # dR
            -((k - both) - (k0 - both0))[use].sum(),              # dR_K
            ((c - k) - (c0 - k0))[use].sum(),                     # dR_log
            use.sum(),
            np.sum(r["kl"]), len(r["kl"])]
    values = {}
    for key, by_problem in sums.items():
        s = np.array([by_problem[p] for p in sorted(by_problem)])
        n = np.maximum(s[:, 3], 1)                                # a problem with no usable boundary counts as 0
        values[key] = {"dR": s[:, 0] / n, "dR_K": s[:, 1] / n, "dR_log": s[:, 2] / n, "KL": s[:, 4] / s[:, 5]}
    return values


def lowest_seed_per_problem(rows):
    """One trace per problem (its lowest seed), in problem order."""
    best = {}
    for r in rows:
        if r["positions"] and (r["problem_id"] not in best or r["seed"] < best[r["problem_id"]]["seed"]):
            best[r["problem_id"]] = r
    return [best[p] for p in sorted(best)]


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--quant", required=True, help="fake-quant GPTQ-W3 checkpoint")
    ap.add_argument("--boundaries", required=True, help="file written by make_boundaries.py")
    ap.add_argument("--out", required=True, help="scan JSONL; an existing file is never overwritten")
    ap.add_argument("--one-trace-per-problem", action="store_true")
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()
    if os.path.exists(args.out):
        raise SystemExit(f"{args.out} exists; not overwriting it")

    cfg = yaml.safe_load(open(os.path.join(REPO, "configs", "generation.yaml")))
    tok = AutoTokenizer.from_pretrained(cfg["model_id"])
    hes, con = token_ids(tok, HESITATE), token_ids(tok, CONCLUDE)
    think = tok.convert_tokens_to_ids("</think>")
    rows, _ = read_boundaries(args.boundaries)
    if args.one_trace_per_problem:
        rows = lowest_seed_per_problem(rows)
    if args.limit:
        rows = rows[: args.limit]

    model = AutoModelForCausalLM.from_pretrained(cfg["model_id"], dtype=torch.bfloat16).to("cuda").eval()
    n_layers = model.config.num_hidden_layers
    quant = load_quant_weights(args.quant, n_layers)
    todo = [v for v in variants(n_layers) if v[1] != "none"]      # the 56 blocks and "all"
    rounded = lambda t: [round(x, 6) for x in t.tolist()]

    def row(trace, layer, block, logp, kls):
        return json.dumps({"problem_id": trace["problem_id"], "seed": trace["seed"], "layer": layer, "block": block,
                           "n": len(kls), "lc": rounded(logp[:, hes].logsumexp(-1)),
                           "lk": rounded(logp[:, con].logsumexp(-1)), "lt": rounded(logp[:, think]), "kl": kls}) + "\n"

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    start = time.time()
    with open(args.out, "w") as f:
        for n, trace in enumerate(rows, 1):
            ids, pos = trace["input_ids"], trace["positions"]
            ref = next_token_logprobs(model, ids, pos)
            f.write(row(trace, -1, "bf16", ref, [0.0] * len(pos)))
            for layer, block in todo:
                with variant(model, quant, layer, block, n_layers):
                    logp = next_token_logprobs(model, ids, pos)
                f.write(row(trace, layer, block, logp, rounded(kl(ref, logp))))
            if n % 10 == 0 or n == len(rows):
                print(f"{n}/{len(rows)} traces, {time.time() - start:.0f} s", flush=True)


if __name__ == "__main__":
    main()
