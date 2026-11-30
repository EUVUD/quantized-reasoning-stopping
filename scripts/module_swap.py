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

Upgrade scan (--base, report Section 4.4): the variants start from another fake-quant model
instead of BF16. Every block first holds the --base weights (uniform GPTQ-W3), each variant then
puts --quant weights (GPTQ-W4) into its block on top, and KL is still measured against BF16. A
block's benefit is the "none" variant's KL (uniform W3) minus the KL with that block upgraded.
This needs its own scan: quantization errors are not additive, so the block that hurts most when
quantized alone in BF16 need not help most when upgraded alone in W3.

Stopping score (--gq, scorer.py, report Section 4.2): the same forward pass also gives log h_M(b)
at every position. The pass then appends each boundary's **Final Answer** tokens behind a tree
attention mask (see scorer.py), so its KLs can differ from a scan without --gq in the last digits.

Usage:
  python scripts/module_swap.py --quant CKPT_DIR --self-test
  python scripts/module_swap.py --quant CKPT_DIR --boundaries FILE --out FILE.jsonl
  python scripts/module_swap.py --base W3_DIR --quant W4_DIR --self-test
  python scripts/module_swap.py --base W3_DIR --quant W4_DIR --boundaries FILE --out FILE.jsonl

Boundaries file (written by make_boundaries.py), one JSON object per trace; a problem can have
up to three traces, one per seed:
  problem_id  the problem's unique_id
  seed        the seed of the BF16 trace
  input_ids   prompt tokens (built as in generate.py) followed by the BF16 trace's tokens
  positions   sorted token indices to read; the logits at index t predict token t+1, so the
              boundary after a prefix is the index of the prefix's last token
Output, one row per trace and variant: "none" (nothing swapped: BF16 itself, so KL 0, or the
uniform --base model), the 56 single blocks, then "all" (every block swapped: the whole --quant
model). Fields: problem_id, seed, layer, block, n_positions, kl_mean, kl (per position, in nats).
With --gq also: gq (log(h_BF16 / h_variant) per position; > 0 means less willing to stop than
BF16), gq_mean, log_h (log h_variant per position) and final_from (index of the first position at
or after the "**Final Answer**" line, or null; positions from there on come after the stop).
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

import scorer  # the stopping score h_M and G_Q (--gq)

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
    """Read only the block weights (n_layers x 9 tensors) from a fake-quant checkpoint, on CPU.

    safetensors maps the file into memory, so the bytes are read from disk on first use: the
    first swaps of a checkpoint that is not in the page cache can take minutes on a slow disk.
    """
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
    """Inside the `with`, one block holds quantized weights; on exit its previous weights come back
    (BF16, or the base model's in an upgrade scan).

    The copy-in sits inside `try`, so the previous weights are restored even if it fails halfway
    or the code inside the `with` raises; later variants never see a half-swapped model.
    """
    names = param_names(layer, block)
    params = [model.get_parameter(n) for n in names]
    originals = [p.detach().to("cpu", copy=True) for p in params]  # copies of the weights to restore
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
    """"none" (the starting model), the 56 single blocks, then "all" (Table 2's first row)."""
    singles = [(layer, block) for layer in range(n_layers) for block in BLOCKS]
    return [(None, "none")] + singles + [(None, "all")]


@contextlib.contextmanager
def variant(model, quant, layer, block, n_layers):
    """Inside the `with`, one block holds `quant`'s weights, or every block ("all"), or none ("none")."""
    if block == "all":
        blocks = [(l, b) for l in range(n_layers) for b in BLOCKS]
    elif block == "none":
        blocks = []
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


def read_positions(model, ids, pos, paths):
    """Next-token log-probs at the positions, and log h_M there when the stopping score is on."""
    if paths is None:
        return next_token_logprobs(model, ids, pos), None
    logp, log_h, _ = scorer.forward(model, ids, pos, paths)
    return logp, log_h


def scan(model, quant, rows, n_layers, out, base=None, paths=None):
    """For each trace: BF16 log-probs once, then KL at the same positions for every variant.

    With a base (upgrade scan), every block holds the base weights while the variants run, so
    each variant puts `quant`'s weights in on top of the base; the reference stays BF16.
    With `paths` (scorer.marker_paths), G_Q too, from the same forward passes and against BF16.
    """
    start = time.time()
    for i, r in enumerate(rows, 1):
        pos = r["positions"]
        # Causal model: tokens after the last position cannot change its logits, so drop them.
        ids = r["input_ids"][: pos[-1] + 1]
        ref, ref_h = read_positions(model, ids, pos, paths)  # still BF16: the base goes in after this
        final = scorer.final_from(ids, pos, paths) if paths is not None else None
        # The base goes in and out once per trace, so the next trace's reference is BF16 again.
        if base is not None:
            start_from = variant(model, base, None, "all", n_layers)
        else:
            start_from = contextlib.nullcontext()  # start from BF16: nothing to swap in
        with start_from:
            for layer, block in variants(n_layers):
                with variant(model, quant, layer, block, n_layers):
                    logp, log_h = read_positions(model, ids, pos, paths)
                    k = kl(ref, logp)
                row = {
                    "problem_id": r["problem_id"], "seed": r["seed"], "layer": layer, "block": block,
                    "n_positions": len(pos), "kl_mean": k.mean().item(),
                    # 6 significant digits, not 6 decimals: tiny KLs must not round to 0.
                    "kl": [float(f"{x:.6g}") for x in k.tolist()],
                }
                if paths is not None:
                    g = ref_h - log_h  # log(h_BF16 / h_variant) at each position
                    row.update({"gq_mean": g.mean().item(), "gq": [float(f"{x:.6g}") for x in g.tolist()],
                                "log_h": [float(f"{x:.6g}") for x in log_h.tolist()], "final_from": final})
                out.write(json.dumps(row) + "\n")
        out.flush()  # if the run dies, every finished trace is already on disk
        if i % 10 == 0 or i == len(rows):
            print(f"{i}/{len(rows)} traces, {time.time() - start:.0f} s", flush=True)


def variant_means(path, field="kl", before_final=False):
    """Each variant's KL (field="gq": G_Q) averaged over the boundaries within each problem, then
    over problems. before_final=True keeps only the positions before the "**Final Answer**" line
    (scan rows with final_from); problems left without positions are skipped.

    Returns ({(layer, block): mean}, number of problems). build_mixed.py ranks blocks with it.
    """
    # per_variant[variant][problem_id] = [sum of KL over its boundaries, number of boundaries],
    # pooled over the problem's traces (seeds).
    per_variant = collections.defaultdict(lambda: collections.defaultdict(lambda: [0.0, 0]))
    for line in open(path):
        r = json.loads(line)
        pooled = per_variant[(r["layer"], r["block"])][r["problem_id"]]
        if before_final and r.get("final_from") is not None:
            kept = r[field][: r["final_from"]]
            pooled[0] += sum(kept)
            pooled[1] += len(kept)
        else:
            pooled[0] += r[f"{field}_mean"] * r["n_positions"]
            pooled[1] += r["n_positions"]
    per_variant = {v: {p: sn for p, sn in problems.items() if sn[1]} for v, problems in per_variant.items()}
    n_problems = {len(problems) for problems in per_variant.values()}
    assert len(n_problems) == 1, "variants cover different problems: is the scan file complete?"
    means = {v: sum(s / n for s, n in problems.values()) / len(problems) for v, problems in per_variant.items()}
    return means, n_problems.pop()


def summarize(path, from_base=False, top=5, field="kl"):
    """Print each variant's mean KL (see variant_means) and the blocks that matter most.

    From BF16, the largest single-block KLs are the most damaging blocks. From a base, a block's
    benefit is the drop from the "none" KL (the uniform base) when that block alone is upgraded.
    """
    means, n_problems = variant_means(path, field)
    name = {"kl": "KL", "gq": "G_Q"}[field]
    none = means[(None, "none")]
    singles = [v for v in means if v[0] is not None]
    print(f"mean {name} over {n_problems} problems: nothing swapped {none:.4f}, "
          f"every block swapped {means[(None, 'all')]:.4f}")
    if from_base:
        print(f"largest drops in {name} when one block alone is upgraded:")
        for layer, block in sorted(singles, key=means.get)[:top]:  # smallest KL = largest drop
            print(f"  layer {layer:2d} {block:4s} {none - means[(layer, block)]:.4f}")
    else:
        print("largest single blocks:")
        for layer, block in sorted(singles, key=means.get, reverse=True)[:top]:
            print(f"  layer {layer:2d} {block:4s} {means[(layer, block)]:.4f}")


def write_meta(path, args, n_traces, skipped):
    """Record what the scan read, so a results file can be traced back to its inputs."""
    # e.g. "32da3c7-dirty" when the working tree has uncommitted changes, so a draft run is visible
    commit = subprocess.run(["git", "-C", REPO, "describe", "--always", "--dirty"],
                            capture_output=True, text=True).stdout.strip()
    meta = {"base": os.path.abspath(args.base) if args.base else None,  # None: starts from BF16
            "quant": os.path.abspath(args.quant), "boundaries": os.path.abspath(args.boundaries),
            "boundaries_sha256": hashlib.sha256(open(args.boundaries, "rb").read()).hexdigest(),
            "traces": n_traces, "skipped_without_positions": skipped, "gq": args.gq, "git_commit": commit,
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


def test_base(model, base, quant, base_dir, ids, positions, n_layers):
    """Upgrade scan: "none" is exactly the --base model, "all" exactly the --quant model, an
    upgrade restores the base's weights (not BF16's), and the output is BF16 again at the end.

    Returns the KLs that test_scan should find for "none", "all" and the last layer's MLP.
    """
    ref = next_token_logprobs(model, ids, positions)
    with variant(model, quant, None, "all", n_layers):
        quant_only = next_token_logprobs(model, ids, positions)  # = the --quant model (test_logits)
    last = n_layers - 1
    with variant(model, base, None, "all", n_layers):
        none = next_token_logprobs(model, ids, positions)
        with variant(model, quant, None, "all", n_layers):
            # Every base weight must be overwritten, the norms included.
            assert torch.equal(next_token_logprobs(model, ids, positions), quant_only), \
                "base weights leak into the 'all' variant"
        with variant(model, quant, last, "mlp", n_layers):
            one = next_token_logprobs(model, ids, positions)
        for n in param_names(last, "mlp"):
            assert torch.equal(model.get_parameter(n).cpu(), base[n]), f"upgrade did not restore the base: {n}"
    assert torch.equal(next_token_logprobs(model, ids, positions), ref), "output not BF16 after the base is removed"

    direct_model = AutoModelForCausalLM.from_pretrained(base_dir, dtype=torch.bfloat16).to("cuda").eval()
    direct = next_token_logprobs(direct_model, ids, positions)
    del direct_model
    torch.cuda.empty_cache()
    diff = (none - direct).abs().max().item()
    assert diff == 0, f"all 56 base blocks swapped differs from loading {base_dir} directly (max |diff| {diff:.2e})"

    expect = {(None, "none"): kl(ref, none).mean().item(), (None, "all"): kl(ref, quant_only).mean().item(),
              (last, "mlp"): kl(ref, one).mean().item()}
    assert expect[(last, "mlp")] != expect[(None, "none")], "upgrading one block changed nothing"
    print(f"PASS: from the base, nothing swapped = {base_dir} exactly; every block swapped = --quant model "
          f"exactly; an upgrade restores the base weights; output BF16 again afterwards. Mean KL: base "
          f"{expect[(None, 'none')]:.4f}, base with layer {last} MLP upgraded {expect[(last, 'mlp')]:.4f}")
    return expect


def test_scan(model, quant, ids, positions, n_layers, expect, base=None):
    """Run the scan on the sample trace; its rows must agree with the KLs computed directly.

    `expect` maps a variant to its directly computed mean KL.
    """
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "scan.jsonl")
        with open(path, "w") as out:
            scan(model, quant, [{"problem_id": "sample", "seed": 0, "input_ids": ids, "positions": positions}],
                 n_layers, out, base)
        rows = [json.loads(line) for line in open(path)]
        summarize(path, from_base=base is not None)
    by_variant = {(r["layer"], r["block"]): r for r in rows}
    assert len(rows) == len(by_variant) and set(by_variant) == set(variants(n_layers)), \
        f"the scan must write each of the {len(variants(n_layers))} variants exactly once"
    found = []
    for (layer, block), want in expect.items():
        got = by_variant[(layer, block)]["kl_mean"]
        # Close, not bit-equal: the scan drops the tokens after the last position, and attention on
        # a shorter sequence can round differently. An expected 0 must come out exactly 0 (isclose
        # with only rel_tol accepts nothing else).
        assert math.isclose(got, want, rel_tol=1e-3), (layer, block, got, want)
        name = block if layer is None else f"layer {layer} {block}"
        found.append(f"{name} {got:.4f} vs {want:.4f}")
    print(f"PASS: scan wrote all {len(rows)} variants once; its KLs match the direct computation "
          f"({', '.join(found)})")


def test_gq_scan(model, quant, ids, positions, n_layers, paths, base=None):
    """--gq: the scan writes G_Q for every variant; "none" from BF16 is exactly 0; "all" equals G_Q
    computed directly; the KLs stay close to a scan without --gq (only kernels differ)."""
    tag = "from the base" if base is not None else "from BF16"
    trace = [{"problem_id": "sample", "seed": 0, "input_ids": ids, "positions": positions}]
    rows = {}
    with tempfile.TemporaryDirectory() as tmp:
        for name, p in (("plain", None), ("gq", paths)):
            path = os.path.join(tmp, f"{name}.jsonl")
            with open(path, "w") as out:
                scan(model, quant, trace, n_layers, out, base, p)
            rows[name] = {(r["layer"], r["block"]): r for r in map(json.loads, open(path))}
        summarize(path, from_base=base is not None, field="gq")
    gq = rows["gq"]
    assert set(gq) == set(variants(n_layers)) and all(len(r["gq"]) == len(positions) for r in gq.values()), \
        "the --gq scan must write every variant once, with one G_Q per position"
    if base is None:
        assert gq[(None, "none")]["gq_mean"] == 0, "G_Q of BF16 against itself must be exactly 0"
    short = ids[: positions[-1] + 1]  # what the scan feeds the model
    _, ref_h, _ = scorer.forward(model, short, positions, paths)
    with variant(model, quant, None, "all", n_layers):
        _, all_h, _ = scorer.forward(model, short, positions, paths)
    direct = (ref_h - all_h).mean().item()
    assert math.isclose(gq[(None, "all")]["gq_mean"], direct, rel_tol=1e-6, abs_tol=1e-9), \
        (gq[(None, "all")]["gq_mean"], direct)
    k_plain, k_gq = rows["plain"][(None, "all")]["kl_mean"], gq[(None, "all")]["kl_mean"]
    assert math.isclose(k_plain, k_gq, rel_tol=0.05), f"KL of 'all' moves too much with --gq: {k_plain} vs {k_gq}"
    worst = max(abs(rows["plain"][v]["kl_mean"] - gq[v]["kl_mean"]) for v in gq)
    print(f"PASS ({tag}): --gq scan writes G_Q for all {len(gq)} variants; 'all' G_Q {direct:.4f} matches "
          f"the direct computation; KL with/without --gq: 'all' {k_gq:.4f} vs {k_plain:.4f}, "
          f"largest difference over variants {worst:.1e}")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--quant", required=True, help="fake-quant (BF16) checkpoint directory")
    ap.add_argument("--base", help="fake-quant checkpoint to start from instead of BF16 (upgrade scan)")
    ap.add_argument("--self-test", action="store_true", help="check swapping, KL and the scan")
    ap.add_argument("--boundaries", help="boundaries JSONL (format in the header)")
    ap.add_argument("--out", help="scan output JSONL; an existing file is never overwritten")
    ap.add_argument("--gq", action="store_true", help="also write the stopping score G_Q (scorer.py)")
    args = ap.parse_args()
    # Check the arguments before the slow model load.
    if args.base and os.path.realpath(args.base) == os.path.realpath(args.quant):
        ap.error("--base and --quant are the same checkpoint")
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
    base = load_quant_weights(args.base, n_layers) if args.base else None
    # The marker-list check runs here, before any scanning.
    paths = scorer.marker_paths(AutoTokenizer.from_pretrained(cfg["model_id"])) if args.gq else None

    if args.self_test:
        test_weights(model, quant, n_layers)
        ids, n_prompt = sample_ids(AutoTokenizer.from_pretrained(cfg["model_id"]), cfg)
        # From the prompt's last token (predicts the first trace token) to the second-to-last token.
        positions = list(range(n_prompt - 1, len(ids) - 1))
        kl_all, one = test_logits(model, quant, args.quant, ids, positions, n_layers)
        # From BF16, "none" is BF16 itself, so its KL must be exactly 0.
        test_scan(model, quant, ids, positions, n_layers,
                  {(None, "none"): 0.0, (None, "all"): kl_all, (n_layers - 1, "mlp"): one})
        if base is not None:
            test_weights(model, base, n_layers)
            expect = test_base(model, base, quant, args.base, ids, positions, n_layers)
            test_scan(model, quant, ids, positions, n_layers, expect, base)
        if paths is not None:
            test_gq_scan(model, quant, ids, positions, n_layers, paths)
            if base is not None:
                test_gq_scan(model, quant, ids, positions, n_layers, paths, base)
        return

    start = f", starting from {args.base}" if base is not None else ", starting from BF16"
    print(f"{len(rows)} traces ({skipped} without positions skipped), {len(variants(n_layers))} variants{start}")
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    write_meta(os.path.splitext(args.out)[0] + ".meta.json", args, len(rows), skipped)
    with open(args.out, "w") as out:
        scan(model, quant, rows, n_layers, out, base, paths)
    summarize(args.out, from_base=base is not None)
    if paths is not None:
        summarize(args.out, from_base=base is not None, field="gq")


if __name__ == "__main__":
    main()
