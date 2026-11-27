"""Bit accounting for matched-budget repair (report Section 4.4, Table 3).

We start from uniform GPTQ-W3 and upgrade whole blocks (one layer's attention or MLP, as defined
in module_swap.py) to their GPTQ-W4 weights. The budget is the average number of bits per weight
over the 196 decoder Linear matrices, the only weights that GPTQ quantizes:

    avg_bits = 3 + (weights in upgraded blocks) / (weights in all 196 matrices)

Left out, because they are identical in every allocation we compare:
  - embeddings and lm_head (BF16 in every model);
  - each group's scale and zero point (one BF16 scale and one I8 zero point per 128 weights, in
    W3 and W4 alike; counting them would put uniform W3 itself at about 3.19 bits);
  - q/k/v biases and RMSNorm weights (not quantized).
Both 3-bit models are fake-quantized (stored in BF16), so these are nominal bits, not memory.

Ranking (report Section 4.4): a block's benefit (the drop in G_Q or in KL when it alone is
upgraded) divided by its number of weights, so cheap attention blocks are not crowded out by MLPs.

Allocation rule (proposed, to agree with Percy): upgrade blocks in ranking order and stop at the
first block that would push avg_bits above the budget. The upgraded set is then the longest
prefix of the ranking that fits, never over budget and at most one block below it.

Usage:
  python scripts/bit_budget.py --ckpt CKPT_DIR              # block sizes and what each budget buys
  python scripts/bit_budget.py --ckpt CKPT_DIR --self-test
CKPT_DIR is any checkpoint with unpacked weights (BF16 or fake-quant); only tensor shapes are read.
"""
import argparse
import glob
import json
import math
import os

from safetensors import safe_open

from module_swap import BLOCKS, param_names

LOW_BITS, HIGH_BITS = 3, 4      # uniform GPTQ-W3, upgraded to GPTQ-W4
BUDGETS = (3.25, 3.5)           # report Table 3; 3.5 is dropped first if time runs short


def linear_names(layer, block):
    """The quantized weights of a block: its Linear matrices, without the RMSNorm."""
    return [n for n in param_names(layer, block) if "layernorm" not in n]


def block_sizes(ckpt_dir):
    """Number of quantized weights in each block, {(layer, "attn" or "mlp"): count}."""
    shapes = {}
    for f in sorted(glob.glob(os.path.join(ckpt_dir, "*.safetensors"))):
        with safe_open(f, "pt") as fh:
            for k in fh.keys():
                s = fh.get_slice(k)  # reads the file header only, not the tensor data
                shapes[k] = (s.get_dtype(), s.get_shape())
    n_layers = json.load(open(os.path.join(ckpt_dir, "config.json")))["num_hidden_layers"]
    sizes = {}
    for layer in range(n_layers):
        for block in BLOCKS:
            sizes[(layer, block)] = 0
            for name in linear_names(layer, block):
                dtype, shape = shapes[name]
                # A packed checkpoint stores several weights per int32, so its shapes undercount.
                assert dtype == "BF16", f"{name} is {dtype}; need an unpacked (BF16 or fake-quant) checkpoint"
                sizes[(layer, block)] += math.prod(shape)
    return sizes


def avg_bits(upgraded, sizes):
    """Average bits per quantized weight when `upgraded` blocks are 4-bit and the rest 3-bit."""
    n_high = sum(sizes[b] for b in upgraded)
    return LOW_BITS + (HIGH_BITS - LOW_BITS) * n_high / sum(sizes.values())


def rank_per_weight(benefit, sizes):
    """Blocks sorted by benefit per upgraded weight, largest first (report Section 4.4)."""
    return sorted(benefit, key=lambda b: benefit[b] / sizes[b], reverse=True)


def allocate(ranking, sizes, budget):
    """Upgrade blocks in ranking order until the next one would exceed the budget.

    Returns (upgraded blocks, achieved average bits). The budget is turned into a number of
    4-bit weights first, so the comparison is between whole numbers of weights.
    """
    assert len(set(ranking)) == len(ranking) and set(ranking) <= set(sizes), "bad ranking"
    max_high = (budget - LOW_BITS) / (HIGH_BITS - LOW_BITS) * sum(sizes.values())
    upgraded, n_high = [], 0
    for b in ranking:
        if n_high + sizes[b] > max_high:
            break  # stop here: skipping ahead to a smaller block would break the ranking order
        upgraded.append(b)
        n_high += sizes[b]
    return upgraded, avg_bits(upgraded, sizes)


def self_test(sizes, ckpt_dir):
    """Check the sizes against the model config and the allocation rule on hand-made rankings."""
    cfg = json.load(open(os.path.join(ckpt_dir, "config.json")))
    h, inter, n_layers = cfg["hidden_size"], cfg["intermediate_size"], cfg["num_hidden_layers"]
    kv = cfg["num_key_value_heads"] * h // cfg["num_attention_heads"]  # k and v output width
    attn, mlp = 2 * h * h + 2 * kv * h, 3 * inter * h  # q, o: h x h; k, v: kv x h; gate, up, down
    assert len(sizes) == 2 * n_layers
    assert all(sizes[(l, "attn")] == attn and sizes[(l, "mlp")] == mlp for l in range(n_layers))
    total = n_layers * (attn + mlp)
    assert sum(sizes.values()) == total

    every = list(sizes)
    assert avg_bits([], sizes) == LOW_BITS and avg_bits(every, sizes) == HIGH_BITS
    assert allocate(every, sizes, LOW_BITS) == ([], LOW_BITS)
    assert allocate(every, sizes, HIGH_BITS) == (every, HIGH_BITS)

    # MLPs from the last layer down: the budget fits floor((budget - 3) * total / mlp) of them.
    mlps = [(l, "mlp") for l in reversed(range(n_layers))]
    for budget in BUDGETS:
        k = math.floor((budget - LOW_BITS) * total / mlp)
        upgraded, bits = allocate(mlps, sizes, budget)
        assert upgraded == mlps[:k] and math.isclose(bits, LOW_BITS + k * mlp / total)
        assert bits <= budget < bits + mlp / total  # under budget by less than one MLP

    # The prefix rule: once a block does not fit, the smaller blocks after it are not used.
    attns = [(l, "attn") for l in range(n_layers)]
    upgraded, _ = allocate(mlps + attns, sizes, BUDGETS[0])
    assert all(b == "mlp" for _, b in upgraded), "allocation skipped ahead to an attention block"

    # Per-weight ranking: equal benefit, so the 7.5x smaller attention block comes first.
    assert rank_per_weight({(0, "mlp"): 1.0, (0, "attn"): 1.0}, sizes) == [(0, "attn"), (0, "mlp")]
    print(f"PASS: block sizes match the config ({attn:,} per attention, {mlp:,} per MLP, "
          f"{total:,} in all); allocation and ranking behave as specified")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--ckpt", required=True, help="checkpoint with unpacked weights; shapes only")
    ap.add_argument("--self-test", action="store_true", help="check sizes and the allocation rule")
    args = ap.parse_args()
    sizes = block_sizes(args.ckpt)
    if args.self_test:
        self_test(sizes, args.ckpt)
        return

    total = sum(sizes.values())
    for block in BLOCKS:
        counts = sorted({n for (_, b), n in sizes.items() if b == block})
        print(f"{block:4s} block: {', '.join(f'{n:,}' for n in counts)} weights "
              f"({counts[0] / total:.2%} of {total:,})")
    mlps = [(l, "mlp") for l in reversed(range(len(sizes) // 2))]
    attns = [(l, "attn") for l in reversed(range(len(sizes) // 2))]
    for budget in BUDGETS:
        n_mlp, bits_mlp = allocate(mlps, sizes, budget)
        n_attn, bits_attn = allocate(attns, sizes, budget)
        print(f"budget {budget}: {(budget - LOW_BITS) * total:,.0f} weights at 4 bits; "
              f"MLPs only -> {len(n_mlp)} blocks, {bits_mlp:.4f} bits; "
              f"attention only -> {len(n_attn)} blocks, {bits_attn:.4f} bits")


if __name__ == "__main__":
    main()
