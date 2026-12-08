"""Build a mixed-precision model: uniform GPTQ-W3 with some blocks upgraded to GPTQ-W4 (report Section 4.4).

A block is one layer's attention or MLP with the RMSNorm in front of it, exactly as in
module_swap.py, so the model built here holds the same weights the upgrade scan measured.
  1. Benefit of a block: the scan's "none" KL (uniform W3) minus its KL with that block alone
     upgraded (module_swap.py --base; averaged within each problem, then over problems).
  2. Rank by benefit per weight and upgrade the longest prefix of the ranking that fits the
     budget (bit_budget.rank_per_weight and bit_budget.allocate).
  3. Start from the W3 checkpoint, put W4's tensors into the upgraded blocks, and save a plain
     BF16 (fake-quant) checkpoint that vLLM and generate.py load like any other model.

--scan ranks by KL from an upgrade scan (steps 1 and 2 above; mixed-kl-3.25 and
mixed-klfinal-3.25). The final models use --benefit instead: a JSON file with one value per block
(see read_benefit), written by make_rankings.py from the downgrade scan (or from a random or
last-layer-first order). Everything else below is the same.

Usage (warm the page cache first, e.g. cat W3_DIR/model.safetensors > /dev/null: cold reads are slow):
  python scripts/build_mixed.py --low W3_DIR --high W4_DIR --benefit RANKING.json --budget 3.25 --out OUT_DIR
  (or --scan UPGRADE_SCAN.jsonl in place of --benefit)
  python scripts/check_quantized.py --ckpt OUT_DIR --bits 4 --group-size 128   # vLLM answers 5 problems
  python scripts/generate.py --model-name mixed-kl-3.25 --model OUT_DIR --seed 0

The scan's .meta.json must name --low as its base and --high as its quant, so the ranking comes
from the same checkpoints the model is built from. OUT_DIR gets model.safetensors, W3's config
and tokenizer files, and allocation.json: budget, achieved bits, the upgraded blocks, the full
ranking with each block's benefit and size, and the inputs.

Checks, run on every build (the first failure stops it):
  - W3 and W4 agree on every tensor outside the 56 blocks (embeddings, lm_head, final norm,
    biases) and on the config and tokenizer files, so nothing depends on which one they come from;
  - read back from disk, every tensor equals W4's if its block was upgraded and W3's otherwise,
    and the average bits counted from the saved tensors equal the allocation's;
  - every group of weights holds at most 2^bits values: 16 in upgraded blocks, 8 elsewhere
    (configs/quantization.yaml, per block: check_quantized.py takes one bit width for the whole
    model, so its --bits 4 run bounds only the upgraded blocks).
"""
import argparse
import hashlib
import json
import math
import os
import shutil
import subprocess
import time

import torch
import yaml
from safetensors.torch import load, save_file

from bit_budget import BUDGETS, HIGH_BITS, LOW_BITS, allocate, block_sizes, linear_names, rank_per_weight
from check_quantized import max_distinct_per_group
from module_swap import param_names, variant_means

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
# Copied from W3 to the output; recipe.yaml, gptq_run.json and README.md describe W3 alone, so not those.
COPY = ["config.json", "generation_config.json", "chat_template.jinja",
        "tokenizer.json", "tokenizer_config.json", "special_tokens_map.json"]


def read_tensors(path):
    """Every tensor in a .safetensors file, read with one sequential read.

    load_file maps the file and reads each page from disk on first use. When the file is not
    in the page cache, that was far slower here than one plain read: a build stalled for 20 min.
    """
    with open(path, "rb") as f:
        return load(f.read())


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 24), b""):  # 16 MB at a time
            h.update(chunk)
    return h.hexdigest()


def block_benefits(scan_path, low_dir, high_dir):
    """{(layer, block): drop in mean KL when that block alone is upgraded}, the number of problems."""
    meta = json.load(open(os.path.splitext(scan_path)[0] + ".meta.json"))
    same = lambda a, b: a is not None and os.path.realpath(a) == os.path.realpath(b)
    assert same(meta["base"], low_dir) and same(meta["quant"], high_dir), \
        f"the scan ran with base {meta['base']} and quant {meta['quant']}, not --low and --high"
    means, n_problems = variant_means(scan_path)
    none = means[(None, "none")]  # uniform W3
    return {v: none - kl for v, kl in means.items() if v[0] is not None}, n_problems


def read_benefit(path):
    """{(layer, block): benefit} from a JSON file {"metric", "n_problems", "benefit": {"12,mlp": value, ...}}.

    The benefit is whatever the file's author measured per block, larger = more worth upgrading
    (e.g. dR, the shift of hesitation against conclusion words when the block alone is W3).
    """
    f = json.load(open(path))
    benefit = {(int(k.split(",")[0]), k.split(",")[1]): v for k, v in f["benefit"].items()}
    return benefit, f["n_problems"], f["metric"]


def check_saved(path, low, high, upgraded, sizes, group_size):
    """Read the saved model back and check where every tensor came from (see the docstring)."""
    saved = read_tensors(path)
    assert saved.keys() == low.keys(), "saved tensor names differ from W3's"
    from_high = {n for b in upgraded for n in param_names(*b)}
    for k, v in saved.items():
        want = high[k] if k in from_high else low[k]
        assert torch.equal(v, want), f"{k} does not hold the {'W4' if k in from_high else 'W3'} weights"
    # Bits counted from the file: a Linear weight is 4-bit if it equals W4's (W3's always differs).
    n_high = sum(saved[n].numel() for b in sizes for n in linear_names(*b) if torch.equal(saved[n], high[n]))
    counted = LOW_BITS + (HIGH_BITS - LOW_BITS) * n_high / sum(sizes.values())
    worst = {}  # most distinct values in any group, per bit width
    for b in sizes:
        bits = HIGH_BITS if b in upgraded else LOW_BITS
        for n in linear_names(*b):
            worst[bits] = max(worst.get(bits, 0), max_distinct_per_group(saved[n], group_size))
    assert all(w <= 2 ** bits for bits, w in worst.items()), f"too many values in a group: {worst}"
    return counted, worst


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--low", required=True, help="uniform GPTQ-W3 fake-quant checkpoint (the scan's --base)")
    ap.add_argument("--high", required=True, help="GPTQ-W4 fake-quant checkpoint (the scan's --quant)")
    ap.add_argument("--scan", help="output of module_swap.py --base (KL ranking)")
    ap.add_argument("--benefit", help="JSON with a benefit per block (any other ranking), instead of --scan")
    ap.add_argument("--budget", type=float, required=True, choices=BUDGETS, help="average bits per weight")
    ap.add_argument("--out", required=True, help="new directory for the mixed checkpoint")
    args = ap.parse_args()
    assert not os.path.exists(args.out), f"{args.out} exists; never overwrite a built model"
    group_size = yaml.safe_load(open(os.path.join(REPO, "configs/quantization.yaml")))["common"]["group_size"]

    # Steps 1 and 2: rank the blocks and pick the ones to upgrade.
    sizes = block_sizes(args.low)
    assert (args.scan is None) != (args.benefit is None), "give exactly one of --scan and --benefit"
    if args.scan:
        benefit, n_problems = block_benefits(args.scan, args.low, args.high)
        metric, ranking_file = "kl", args.scan
    else:
        benefit, n_problems, metric = read_benefit(args.benefit)
        ranking_file = args.benefit
    assert set(benefit) == set(sizes), "the scan does not cover every block"
    ranking = rank_per_weight(benefit, sizes)
    upgraded, bits = allocate(ranking, sizes, args.budget)
    n_attn = sum(b == "attn" for _, b in upgraded)
    print(f"ranking from {n_problems} problems; at {args.budget} bits: {len(upgraded)} blocks upgraded "
          f"({n_attn} attention, {len(upgraded) - n_attn} MLP), {bits:.4f} bits")
    hurt = [b for b in upgraded if benefit[b] <= 0]
    if hurt:  # the budget is spent anyway, so all compared models hold the same number of 4-bit weights
        print(f"note: {len(hurt)} upgraded blocks had no benefit ({metric}) in the ranking file, e.g. {hurt[0]}")

    # Step 3: W3 everywhere, W4 in the upgraded blocks.
    for f in COPY:  # these files go into the output from W3, so W4's must be the same
        a, b = os.path.join(args.low, f), os.path.join(args.high, f)
        if f == "config.json":  # compare as JSON: key order and indentation may differ
            assert json.load(open(a)) == json.load(open(b)), "W3 and W4 configs differ"
        else:
            assert open(a, "rb").read() == open(b, "rb").read(), f"W3 and W4 differ in {f}"
    low = read_tensors(os.path.join(args.low, "model.safetensors"))
    high = read_tensors(os.path.join(args.high, "model.safetensors"))
    assert low.keys() == high.keys(), "W3 and W4 hold different tensors"
    in_blocks = {n for b in sizes for n in param_names(*b)}
    for k in low.keys() - in_blocks:
        assert torch.equal(low[k], high[k]), f"{k} is outside the blocks but differs between W3 and W4"
    from_high = {n for b in upgraded for n in param_names(*b)}
    mixed = {k: (high[k] if k in from_high else low[k]).contiguous() for k in low}

    os.makedirs(args.out)
    model_path = os.path.join(args.out, "model.safetensors")
    save_file(mixed, model_path, metadata={"format": "pt"})
    for f in COPY:
        shutil.copy(os.path.join(args.low, f), args.out)
    counted, worst = check_saved(model_path, low, high, upgraded, sizes, group_size)
    assert math.isclose(counted, bits), f"bits counted from the file {counted} != allocation {bits}"

    # e.g. "32da3c7-dirty" when the working tree has uncommitted changes, so a draft run is visible
    commit = subprocess.run(["git", "-C", REPO, "describe", "--always", "--dirty"],
                            capture_output=True, text=True).stdout.strip()
    allocation = {
        "budget": args.budget, "achieved_bits": bits, "ranking_metric": metric,
        "upgraded": [list(b) for b in upgraded],  # in ranking order
        "n_upgraded": {"attn": n_attn, "mlp": len(upgraded) - n_attn},
        "ranking": [{"layer": l, "block": b, "benefit": benefit[(l, b)], "weights": sizes[(l, b)],
                     "benefit_per_weight": benefit[(l, b)] / sizes[(l, b)]} for l, b in ranking],
        "max_values_per_group": {str(k): v for k, v in sorted(worst.items())},
        "low": os.path.abspath(args.low), "high": os.path.abspath(args.high),
        "scan": os.path.abspath(ranking_file), "scan_sha256": sha256(ranking_file), "scan_problems": n_problems,
        "model_sha256": sha256(model_path), "git_commit": commit,
        "created": time.strftime("%Y-%m-%dT%H:%M:%S"),
    }
    with open(os.path.join(args.out, "allocation.json"), "w") as f:
        json.dump(allocation, f, indent=2)
    print(f"PASS: saved {args.out}; every tensor matches its source, {counted:.4f} bits counted from the "
          f"file, at most {worst} values per group (by bits). Next: check_quantized.py --bits 4 on it.")


if __name__ == "__main__":
    main()
