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

Status: loading, swapping, next-token log-probs and KL; the scan loop comes next.

Usage: python scripts/module_swap.py --quant CKPT_DIR --self-test

Tool defaults we override: from_pretrained loads in bfloat16 (dtype=torch.bfloat16), the
precision the checkpoints are stored in; the forward pass uses use_cache=False (no KV cache,
since every variant reruns the whole sequence) and logits_to_keep (lm_head only at the
positions we read).
"""
import argparse
import contextlib
import glob
import os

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

    with contextlib.ExitStack() as stack:  # enter all 56 swaps; they are undone in reverse on exit
        for layer in range(n_layers):
            for block in BLOCKS:
                stack.enter_context(swapped(model, quant, layer, block))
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
    print(f"PASS: KL 0 with no swap; all 56 swapped = fake-quant model exactly; output BF16 again "
          f"after restore. Mean KL over {len(positions)} positions: all 56 blocks "
          f"{kl(ref, all_swapped).mean().item():.4f}, layer {last} MLP alone {one:.4f}")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--quant", required=True, help="fake-quant (BF16) checkpoint directory")
    ap.add_argument("--self-test", action="store_true", help="check swapping and restoring")
    args = ap.parse_args()

    cfg = yaml.safe_load(open(os.path.join(REPO, "configs", "generation.yaml")))
    model = AutoModelForCausalLM.from_pretrained(cfg["model_id"], dtype=torch.bfloat16).to("cuda").eval()
    n_layers = model.config.num_hidden_layers
    quant = load_quant_weights(args.quant, n_layers)

    if args.self_test:
        test_weights(model, quant, n_layers)
        ids, n_prompt = sample_ids(AutoTokenizer.from_pretrained(cfg["model_id"]), cfg)
        # From the prompt's last token (predicts the first trace token) to the second-to-last token.
        positions = list(range(n_prompt - 1, len(ids) - 1))
        test_logits(model, quant, args.quant, ids, positions, n_layers)
    else:
        raise SystemExit("Only --self-test exists so far; the scan loop is the next step.")


if __name__ == "__main__":
    main()
