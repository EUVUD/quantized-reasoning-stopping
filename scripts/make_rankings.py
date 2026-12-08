"""Write the ranking files for build_mixed.py --benefit, one per 3.25-bit model.

The scan-based rankings all come from the same downgrade scan on D_sel (modscan.py): a block's
value is how much quantizing it alone hurts, and the blocks that hurt most per weight are
restored to GPTQ-W4. The other three are controls that need no scan.

  file            model                 value of a block
  kldown.json     mixed-kldown-3.25     KL to BF16
  stop.json       mixed-stop-3.25       dR, change of log C/(C+K)   (primary stopping score)
  drk.json        mixed-drk-3.25        dR_K, the same with K/(C+K), sign flipped
  drlog.json      mixed-drlog-3.25      dR_log, change of log(C/K)
  randdev0.json   mixed-randdev0-3.25   random order, random.Random(100)
  randdev1.json   mixed-randdev1-3.25   random order, random.Random(101)
  last.json       mixed-last-3.25       layer 27 first, attention before MLP in a layer

build_mixed.py sorts by value per weight. For the three fixed orders we store
value = weights x (N - position), so that sort returns the order itself.

Usage:
  python scripts/make_rankings.py --scan SCAN.jsonl --ckpt W3_FAKE_DIR --out-dir DIR
"""
import argparse
import json
import os
import random

from bit_budget import allocate, block_sizes, rank_per_weight
from modscan import per_problem_values

BUDGET = 3.25
SCORES = {"kldown": "KL", "stop": "dR", "drk": "dR_K", "drlog": "dR_log"}     # file name -> measure


def fixed_orders(sizes):
    """The three rankings that ignore the scan: {file name: blocks in upgrade order}."""
    orders = {}
    for name, seed in (("randdev0", 100), ("randdev1", 101)):
        order = list(sizes)
        random.Random(seed).shuffle(order)
        orders[name] = order
    last = max(layer for layer, _ in sizes)
    orders["last"] = [(layer, block) for layer in range(last, -1, -1) for block in ("attn", "mlp")]
    return orders


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--scan", required=True, help="modscan.py output on D_sel")
    ap.add_argument("--ckpt", required=True, help="any unpacked checkpoint, for the block sizes")
    ap.add_argument("--out-dir", required=True)
    args = ap.parse_args()

    sizes = block_sizes(args.ckpt)
    scan = per_problem_values(args.scan)
    assert set(sizes) <= set(scan), "the scan does not cover every block"
    n_problems = len(scan["all"]["KL"])

    rankings = {}                                       # file name -> (metric, problems used, values)
    for name, measure in SCORES.items():
        rankings[name] = (measure, n_problems, {b: float(scan[b][measure].mean()) for b in sizes})
    for name, order in fixed_orders(sizes).items():
        values = {b: sizes[b] * (len(order) - i) for i, b in enumerate(order)}
        assert rank_per_weight(values, sizes) == order
        rankings[name] = (name, 0, values)

    os.makedirs(args.out_dir, exist_ok=True)
    for name, (metric, n, values) in rankings.items():
        upgraded, bits = allocate(rank_per_weight(values, sizes), sizes, BUDGET)
        with open(os.path.join(args.out_dir, f"{name}.json"), "x") as f:      # "x": never overwrite
            json.dump({"metric": metric, "n_problems": n,
                       "benefit": {f"{layer},{block}": v for (layer, block), v in sorted(values.items())}}, f, indent=1)
        n_attn = sum(block == "attn" for _, block in upgraded)
        print(f"{name:9s} {len(upgraded):2d} blocks upgraded ({n_attn} attention, {len(upgraded) - n_attn} MLP), "
              f"{bits:.4f} bits")


if __name__ == "__main__":
    main()
