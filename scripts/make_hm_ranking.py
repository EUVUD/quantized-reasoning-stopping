"""Write the ranking file for mixed-hm-3.25: blocks ranked by the planned stopping score G_Q (h_M).

Same recipe as the dR ranking in make_rankings.py, with G_Q in place of dR. The scan is
module_swap.py --gq from BF16 (one block at GPTQ-W3, the rest BF16) on the D_sel boundaries.
A block's value is its G_Q = mean of log(h_BF16 / h_variant), averaged over the boundaries of
a problem, then over problems (module_swap.variant_means, report Sections 4.2-4.3). G_Q > 0
means that block alone at 3 bits makes the model less willing to stop, so the blocks with the
largest G_Q per weight are restored to GPTQ-W4 first (build_mixed.py --benefit).

The value uses every boundary, as the report defines G_Q. As a sensitivity check the script also
prints the set chosen when only the boundaries before the "**Final Answer**" line are kept.

CPU only.

Usage:
  python scripts/make_hm_ranking.py --scan SCAN_GQ.jsonl --ckpt W3_FAKE_DIR --out RANKING.json
"""
import argparse
import json
import os

from bit_budget import allocate, block_sizes, rank_per_weight
from module_swap import variant_means

BUDGET = 3.25


def gq_values(scan_path, before_final=False):
    """{(layer, block): G_Q} for the 56 single blocks, the whole-W3 G_Q, and the number of problems."""
    means, n_problems = variant_means(scan_path, field="gq", before_final=before_final)
    singles = {v: g for v, g in means.items() if v[0] is not None}
    return singles, means[(None, "all")], n_problems


def describe(upgraded, bits):
    n_attn = sum(block == "attn" for _, block in upgraded)
    return f"{len(upgraded)} blocks ({n_attn} attention, {len(upgraded) - n_attn} MLP), {bits:.4f} bits"


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--scan", required=True, help="module_swap.py --gq output, scanned from BF16 on D_sel")
    ap.add_argument("--ckpt", required=True, help="any unpacked checkpoint, for the block sizes")
    ap.add_argument("--out", required=True, help="ranking JSON for build_mixed.py --benefit")
    args = ap.parse_args()

    meta = json.load(open(os.path.splitext(args.scan)[0] + ".meta.json"))
    assert meta["gq"] and meta["base"] is None, "need a --gq scan that starts from BF16 (no --base)"

    sizes = block_sizes(args.ckpt)
    values, whole, n_problems = gq_values(args.scan)
    assert set(values) == set(sizes), "the scan does not cover every block"
    upgraded, bits = allocate(rank_per_weight(values, sizes), sizes, BUDGET)

    with open(args.out, "x") as f:                    # "x": never overwrite a ranking
        json.dump({"metric": "G_Q", "n_problems": n_problems, "scan": os.path.abspath(args.scan),
                   "benefit": {f"{layer},{block}": v for (layer, block), v in sorted(values.items())}}, f, indent=1)

    print(f"G_Q over {n_problems} problems: whole W3 {whole:+.4f}; "
          f"{sum(v > 0 for v in values.values())} of 56 single blocks above 0")
    print(f"at {BUDGET} bits: {describe(upgraded, bits)}")
    for layer, block in upgraded:
        print(f"  layer {layer:2d} {block:4s} G_Q {values[(layer, block)]:+.5f}")

    # Sensitivity: boundaries before the "**Final Answer**" line only.
    values_bf, whole_bf, n_bf = gq_values(args.scan, before_final=True)
    upgraded_bf, bits_bf = allocate(rank_per_weight(values_bf, sizes), sizes, BUDGET)
    shared = set(upgraded) & set(upgraded_bf)
    print(f"before **Final Answer** only ({n_bf} problems, whole W3 {whole_bf:+.4f}): "
          f"{describe(upgraded_bf, bits_bf)}; {len(shared)} shared with the set above")
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
