"""Swap one block of the BF16 model for its quantized version (module scan, report Section 4.3).

A block is one layer's attention or MLP together with the RMSNorm in front of it. AWQ folds
its smoothing scales into that norm (check_quantized.py, check 1), so swapping only the Linear
weights would pair rescaled weights with an unscaled norm. GPTQ leaves the norms equal to BF16,
so swapping them is a no-op there. 28 layers x 2 blocks = the 56 variants of the scan.

The quantized checkpoint must be plain BF16 ("fake-quant", as written by
check_quantized.py --fake-quant), so its tensors can be copied straight into the model.

For each variant we run the same token sequence through the model (teacher forcing) and read
the next-token distribution at chosen positions; KL(p_BF16 || p_Q) there measures how much
the swapped block changes the model.

Status: swapping, KL and the scan loop. G_Q joins once the scorer exists; it needs the swapped
model, so it will run inside the same `with variant(...)` as the KL.

Usage:
  python scripts/module_swap.py --quant CKPT_DIR --self-test
  python scripts/module_swap.py --quant CKPT_DIR --boundaries FILE --out FILE.jsonl

Boundaries file (written by make_boundaries.py), one JSON object per trace; a problem can have
up to three traces, one per seed:
  problem_id  the problem's unique_id
  seed        the seed of the BF16 trace
  input_ids   prompt tokens (built as in generate.py) followed by the BF16 trace's tokens
  positions   sorted token indices to read; the logits at index t predict token t+1, so the
              boundary after a prefix is the index of the prefix's last token
Output, one row per trace and variant (the 56 single blocks, then "all" = the whole quantized
model): problem_id, seed, layer, block, n_positions, kl_mean, kl (per position, in nats).
Keeping per-trace rows lets us average within each problem, then over problems, and bootstrap
over problems, as in report Section 4.3. A .meta.json next to it records the inputs.

Tool defaults we override: from_pretrained loads in bfloat16 (dtype=torch.bfloat16), the
precision the checkpoints are stored in; the forward pass uses use_cache=False (no KV cache,
since every variant reruns the whole sequence) and logits_to_keep (lm_head only at the
positions we read).
"""
import argparse
import collections
import contextlib
import glob
import hashlib
import json
import math
import os
import subprocess
import tempfile
import time

import torch
import yaml
from safetensors import safe_open
from transformers import AutoModelForCausalLM, AutoTokenizer

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# Parameter names inside model.layers.{i}, per block. Only ".weight" is swapped: the q/k/v
# biases are not quantized and are identical to BF16 in both GPTQ and AWQ checkpoints.
BLOCKS = {
    "attn": ["input_layernorm", "self_attn.q_proj", "self_attn.k_proj",
             "self_attn.v_proj", "self_attn.o_proj"],
    "mlp": ["post_attention_layernorm", "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj"],
}


def param_names(layer, block):
    """Full parameter names of one block, e.g. 'model.layers.3.mlp.up_proj.weight'."""
    return [f"model.layers.{layer}.{p}.weight" for p in BLOCKS[block]]


def load_quant_weights(ckpt_dir, n_layers):
    """Read only the block weights (n_layers x 9 tensors) from a fake-quant checkpoint, on CPU."""
    wanted = {n for i in range(n_layers) for b in BLOCKS for n in param_names(i, b)}
    out = {}
    for f in sorted(glob.glob(os.path.join(ckpt_dir, "*.safetensors"))):
        with safe_open(f, "pt") as fh:  # reads tensors one by one, skipping embeddings and lm_head
            for k in fh.keys():
                if k in wanted:
                    out[k] = fh.get_tensor(k)
    missing = wanted - set(out)
    assert not missing, f"{len(missing)} block weights not in {ckpt_dir}, e.g. {sorted(missing)[0]}"
    assert all(v.dtype == torch.bfloat16 for v in out.values()), "not a BF16 fake-quant checkpoint"
    return out


@contextlib.contextmanager
def swapped(model, quant, layer, block):
    """Inside the `with`, one block holds quantized weights; on exit the BF16 weights come back.

    The copy-in sits inside `try`, so the BF16 weights are restored even if it fails halfway
    or the code inside the `with` raises; later variants never see a half-swapped model.
    """
    names = param_names(layer, block)
    params = [model.get_parameter(n) for n in names]
    originals = [p.detach().to("cpu", copy=True) for p in params]  # BF16 copies to restore
    try:
        with torch.no_grad():  # parameters require grad, so in-place copies need no_grad
            for n, p in zip(names, params):
                assert quant[n].shape == p.shape, f"shape mismatch for {n}"
                p.copy_(quant[n])  # copy_ moves the CPU tensor to the GPU
        yield
    finally:
        with torch.no_grad():
            for p, orig in zip(params, originals):
                p.copy_(orig)


@torch.no_grad()
def next_token_logprobs(model, input_ids, positions):
    """Log-probs of the next token after each position: a [len(positions), vocab] float32 tensor.

    The logits at position t predict token t+1, so to ask "what comes after this prefix", pass
    the index of the prefix's last token. logits_to_keep runs lm_head only at these positions;
    all ~5k positions x 151,936 vocab entries in float32 would take about 3 GB.
    """
    ids = torch.as_tensor(input_ids, device=model.device)[None]  # a batch of one sequence
    pos = torch.as_tensor(positions, device=model.device)
    logits = model(input_ids=ids, logits_to_keep=pos, use_cache=False).logits[0]
    # float32 before log_softmax: bf16 keeps about 3 significant digits, too coarse for small KLs.
    return logits.float().log_softmax(-1)


def kl(logp_ref, logp_q):
    """KL(p_ref || p_q) in nats at each position: sum over the vocab of p_ref * (log p_ref - log p_q)."""
    return (logp_ref.exp() * (logp_ref - logp_q)).sum(-1)


def variants(n_layers):
    """The 56 single-block variants, then "all" (the whole quantized model, Table 2's first row)."""
    return [(layer, block) for layer in range(n_layers) for block in BLOCKS] + [(None, "all")]


@contextlib.contextmanager
def variant(model, quant, layer, block, n_layers):
    """Inside the `with`, one block is quantized, or every block when block == "all"."""
    if block == "all":
        blocks = [(l, b) for l in range(n_layers) for b in BLOCKS]
    else:
        blocks = [(layer, block)]
    with contextlib.ExitStack() as stack:  # on exit, undoes every swap in reverse order
        for l, b in blocks:
            stack.enter_context(swapped(model, quant, l, b))
        yield


def read_boundaries(path):
    """Read and check the boundaries file; drop traces without positions (report Section 4.2)."""
    rows, skipped = [], 0
    for line in open(path):
        r = json.loads(line)
        pos = r["positions"]
        if not pos:
            skipped += 1
            continue
        assert pos == sorted(set(pos)) and pos[0] >= 0 and pos[-1] < len(r["input_ids"]), \
            f"positions must be sorted, unique and inside input_ids ({r['problem_id']})"
        rows.append(r)
    assert len({(r["problem_id"], r["seed"]) for r in rows}) == len(rows), "a trace appears twice"
    return rows, skipped


def scan(model, quant, rows, n_layers, out):
    """For each trace: BF16 log-probs once, then KL at the same positions for every variant."""
    start = time.time()
    for i, r in enumerate(rows, 1):
        pos = r["positions"]
        # Causal model: tokens after the last position cannot change its logits, so drop them.
        ids = r["input_ids"][: pos[-1] + 1]
        ref = next_token_logprobs(model, ids, pos)
        for layer, block in variants(n_layers):
            with variant(model, quant, layer, block, n_layers):
                k = kl(ref, next_token_logprobs(model, ids, pos))
            out.write(json.dumps({
                "problem_id": r["problem_id"], "seed": r["seed"], "layer": layer, "block": block,
                "n_positions": len(pos), "kl_mean": k.mean().item(),
                # 6 significant digits, not 6 decimals: tiny KLs must not round to 0.
                "kl": [float(f"{x:.6g}") for x in k.tolist()],
            }) + "\n")
        out.flush()  # if the run dies, every finished trace is already on disk
        if i % 10 == 0 or i == len(rows):
            print(f"{i}/{len(rows)} traces, {time.time() - start:.0f} s", flush=True)


def summarize(path, top=5):
    """Print each variant's KL averaged over the boundaries within each problem, then over problems."""
    # per_variant[variant][problem_id] = [sum of KL over its boundaries, number of boundaries],
    # pooled over the problem's traces (seeds).
    per_variant = collections.defaultdict(lambda: collections.defaultdict(lambda: [0.0, 0]))
    for line in open(path):
        r = json.loads(line)
        pooled = per_variant[(r["layer"], r["block"])][r["problem_id"]]
        pooled[0] += r["kl_mean"] * r["n_positions"]
        pooled[1] += r["n_positions"]
    means = {v: sum(s / n for s, n in problems.values()) / len(problems) for v, problems in per_variant.items()}
    singles = sorted((v for v in means if v[1] != "all"), key=means.get, reverse=True)
    print(f"mean KL over {len(per_variant[(None, 'all')])} problems: all blocks {means[(None, 'all')]:.4f}; "
          f"largest single blocks:")
    for layer, block in singles[:top]:
        print(f"  layer {layer:2d} {block:4s} {means[(layer, block)]:.4f}")


def write_meta(path, args, n_traces, skipped):
    """Record what the scan read, so a results file can be traced back to its inputs."""
    commit = subprocess.run(["git", "-C", REPO, "rev-parse", "--short", "HEAD"],
                            capture_output=True, text=True).stdout.strip()
    meta = {"quant": os.path.abspath(args.quant), "boundaries": os.path.abspath(args.boundaries),
            "boundaries_sha256": hashlib.sha256(open(args.boundaries, "rb").read()).hexdigest(),
            "traces": n_traces, "skipped_without_positions": skipped, "git_commit": commit,
            "started": time.strftime("%Y-%m-%dT%H:%M:%S")}
    with open(path, "w") as f:
        json.dump(meta, f, indent=2)


def test_weights(model, quant, n_layers):
    """Swap and restore every block; check what changes inside the `with` and that nothing leaks."""
    assert len(quant) == n_layers * 9, len(quant)
    bf16 = {n: p.detach().to("cpu", copy=True) for n, p in model.named_parameters()}
    n_differ = sum(not torch.equal(v, bf16[k]) for k, v in quant.items())
    print(f"{len(quant)} block weights loaded; {n_differ} differ from BF16 "
          f"(AWQ: 196 Linear + 56 norms = 252; GPTQ: 196, its norms equal BF16)")

    for layer in range(n_layers):
        for block in BLOCKS:
            names = param_names(layer, block)
            with swapped(model, quant, layer, block):
                for n in names:
                    assert torch.equal(model.get_parameter(n).cpu(), quant[n]), f"not swapped: {n}"
            for n in names:
                assert torch.equal(model.get_parameter(n).cpu(), bf16[n]), f"not restored: {n}"

    # After all 56 swaps the whole model, not just the swapped blocks, must equal BF16 again.
    leaked = [n for n, p in model.named_parameters() if not torch.equal(p.cpu(), bf16[n])]
    assert not leaked, f"{len(leaked)} parameters differ from BF16 after the scan, e.g. {leaked[0]}"
    print(f"PASS: all {n_layers * len(BLOCKS)} blocks swapped in exactly and restored bit-for-bit")


# A short fixed input for --self-test only (no dataset problem, so it never touches selection).
SAMPLE_PROBLEM = "What is $3 + 5$?"
SAMPLE_TRACE = ("Okay, so I need to add 3 and 5. 3 + 5 = 8. So the answer is 8.\n\n"
                "Wait, let me double-check: 5 + 3 = 8. Yes, that's right.\n</think>\n\n"
                "The answer is $\\boxed{8}$.")


def sample_ids(tokenizer, cfg):
    """Prompt built as in generate.py, then the fixed trace. Returns (token ids, prompt length)."""
    content = SAMPLE_PROBLEM + "\n\n" + cfg["prompt"]["instruction"]
    prompt = tokenizer.apply_chat_template([{"role": "user", "content": content}],
                                           tokenize=True, add_generation_prompt=True)
    return prompt + tokenizer.encode(SAMPLE_TRACE, add_special_tokens=False), len(prompt)


def test_logits(model, quant, quant_dir, ids, positions, n_layers):
    """No swap gives KL 0; all 56 swaps at once give exactly the fake-quant model's output."""
    ref = next_token_logprobs(model, ids, positions)
    again = next_token_logprobs(model, ids, positions)
    # If two identical forward passes differed, every KL would carry a noise floor.
    assert torch.equal(ref, again) and kl(ref, again).abs().max() == 0, "forward pass not deterministic"

    with variant(model, quant, None, "all", n_layers):
        all_swapped = next_token_logprobs(model, ids, positions)
    assert torch.equal(next_token_logprobs(model, ids, positions), ref), "output not BF16 after restore"

    fake = AutoModelForCausalLM.from_pretrained(quant_dir, dtype=torch.bfloat16).to("cuda").eval()
    direct = next_token_logprobs(fake, ids, positions)
    del fake
    torch.cuda.empty_cache()
    diff = (all_swapped - direct).abs().max().item()
    assert diff == 0, f"all 56 swapped differs from loading {quant_dir} directly (max |diff| {diff:.2e})"

    last = n_layers - 1
    with swapped(model, quant, last, "mlp"):
        one = kl(ref, next_token_logprobs(model, ids, positions)).mean().item()
    assert one > 0, "swapping one block changed nothing"
    kl_all = kl(ref, all_swapped).mean().item()
    print(f"PASS: KL 0 with no swap; all 56 swapped = fake-quant model exactly; output BF16 again "
          f"after restore. Mean KL over {len(positions)} positions: all 56 blocks "
          f"{kl_all:.4f}, layer {last} MLP alone {one:.4f}")
    return kl_all, one


def test_scan(model, quant, ids, positions, n_layers, expect_all, expect_one):
    """Run the scan on the sample trace; its rows must agree with test_logits' numbers."""
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "scan.jsonl")
        with open(path, "w") as out:
            scan(model, quant, [{"problem_id": "sample", "seed": 0, "input_ids": ids, "positions": positions}],
                 n_layers, out)
        rows = [json.loads(line) for line in open(path)]
        summarize(path)
    by_variant = {(r["layer"], r["block"]): r for r in rows}
    assert len(rows) == len(by_variant) and set(by_variant) == set(variants(n_layers)), \
        "the scan must write each of the 57 variants exactly once"
    got_all = by_variant[(None, "all")]["kl_mean"]
    got_one = by_variant[(n_layers - 1, "mlp")]["kl_mean"]
    # Close, not bit-equal: the scan drops the tokens after the last position, and attention on a
    # shorter sequence can round differently.
    assert math.isclose(got_all, expect_all, rel_tol=1e-3), (got_all, expect_all)
    assert math.isclose(got_one, expect_one, rel_tol=1e-3), (got_one, expect_one)
    print(f"PASS: scan wrote all {len(rows)} variants once; its KLs match the direct computation "
          f"(all {got_all:.4f} vs {expect_all:.4f}, layer {n_layers - 1} MLP {got_one:.4f} vs {expect_one:.4f})")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--quant", required=True, help="fake-quant (BF16) checkpoint directory")
    ap.add_argument("--self-test", action="store_true", help="check swapping, KL and the scan")
    ap.add_argument("--boundaries", help="boundaries JSONL (format in the header)")
    ap.add_argument("--out", help="scan output JSONL; an existing file is never overwritten")
    args = ap.parse_args()
    # Check the arguments before the slow model load.
    if not args.self_test:
        if not (args.boundaries and args.out):
            ap.error("--boundaries and --out are required unless --self-test is given")
        if os.path.exists(args.out):
            raise SystemExit(f"{args.out} exists; not overwriting it")
        rows, skipped = read_boundaries(args.boundaries)

    cfg = yaml.safe_load(open(os.path.join(REPO, "configs", "generation.yaml")))
    model = AutoModelForCausalLM.from_pretrained(cfg["model_id"], dtype=torch.bfloat16).to("cuda").eval()
    n_layers = model.config.num_hidden_layers
    quant = load_quant_weights(args.quant, n_layers)

    if args.self_test:
        test_weights(model, quant, n_layers)
        ids, n_prompt = sample_ids(AutoTokenizer.from_pretrained(cfg["model_id"]), cfg)
        # From the prompt's last token (predicts the first trace token) to the second-to-last token.
        positions = list(range(n_prompt - 1, len(ids) - 1))
        kl_all, one = test_logits(model, quant, args.quant, ids, positions, n_layers)
        test_scan(model, quant, ids, positions, n_layers, kl_all, one)
        return

    print(f"{len(rows)} traces ({skipped} without positions skipped), {len(variants(n_layers))} variants")
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    write_meta(os.path.splitext(args.out)[0] + ".meta.json", args, len(rows), skipped)
    with open(args.out, "w") as out:
        scan(model, quant, rows, n_layers, out)
    summarize(args.out)


if __name__ == "__main__":
    main()
