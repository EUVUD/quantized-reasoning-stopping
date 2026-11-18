"""Check a quantized checkpoint against the BF16 model and print PASS/FAIL per check.

Usage: python scripts/check_quantized.py --ckpt PATH --bits 3 --group-size 128
           [--bf16-ref SMOKE_JSON] [--fake-quant [--fake-out DIR]]

Checks (configs/quantization.yaml, plus the AWQ task list):
  1. Coverage: exactly the 28 x 7 = 196 decoder Linear weights (q, k, v, o, gate,
     up, down) differ from BF16, and lm_head and the embeddings are bit-identical.
  2. Really N-bit: after dequantizing, every group of group-size weights holds at
     most 2^bits distinct values; also reports the relative weight error vs BF16.
  3. vLLM loads the checkpoint and answers the first 5 MATH-500 problems with the
     settings in configs/generation.yaml, seed 0, max 4096 new tokens.

Works on compressed-tensors checkpoints in the "naive-quantized" format (3-bit:
one int8 code per weight) or the "pack-quantized" format (4-bit: eight codes per
int32, zero points packed too), each with a scale and zero point per group, and
on a plain BF16 checkpoint. --fake-quant is
the agreed fallback for 3-bit: dequantize and save a plain BF16 checkpoint
(default PATH-fake) that vLLM can load; then rerun the checks on it.
"""
import argparse
import glob
import json
import os
import shutil
import traceback

import torch
import yaml
from compressed_tensors.compressors.quantized_compressors.pack_quantized import unpack_from_int32
from huggingface_hub import snapshot_download
from safetensors.torch import load_file, save_file

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PROJS = ["self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj",
         "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj"]
N_PROBLEMS, MAX_TOKENS, SEED = 5, 4096, 0


def load_tensors(path):
    tensors = {}
    for f in sorted(glob.glob(os.path.join(path, "*.safetensors"))):
        tensors.update(load_file(f))
    return tensors


def dequantized_weights(tensors, group_size, bits):
    """Return {name.weight: BF16 tensor}, dequantizing any layer stored as int codes."""
    if any(k.endswith("_g_idx") for k in tensors):  # groups would not be consecutive columns
        raise SystemExit("g_idx found (activation reordering by group); not supported here")
    out = {k: v for k, v in tensors.items()
           if not k.endswith(("_scale", "_zero_point", "_packed", "_shape"))}
    for key in [k for k in tensors if k.endswith(".weight_scale")]:
        name = key[: -len("_scale")]                      # e.g. "model.layers.0.mlp.up_proj.weight"
        scale, zp = tensors[key].float(), tensors.get(name + "_zero_point")
        if name + "_packed" in tensors:  # pack-quantized: unpack codes (packed along a row)
            shape = torch.Size(tensors[name + "_shape"].tolist())
            q = unpack_from_int32(tensors[name + "_packed"], bits, shape)
            if zp is not None:  # asymmetric: zero points are packed down the columns (dim 0)
                zp = unpack_from_int32(zp, bits, scale.shape, packed_dim=0)
        else:                            # naive-quantized: one int8 code per weight
            q = tensors[name]
        q = q.float()
        zp = torch.zeros_like(scale) if zp is None else zp.float()  # symmetric: no zero point
        rows, cols = q.shape
        groups = q.view(rows, cols // group_size, group_size)
        # compressed-tensors' rule: w = (q - zero_point) * scale, one scale/zp per group
        w = (groups - zp.unsqueeze(-1)) * scale.unsqueeze(-1)
        out[name] = w.view(rows, cols).to(torch.bfloat16)
    return out


def max_distinct_per_group(w, group_size):
    """Largest number of distinct values in any group of group_size consecutive weights in a row."""
    groups = w.float().view(w.shape[0], -1, group_size).sort(dim=-1).values
    return int(1 + (groups.diff(dim=-1) != 0).sum(dim=-1).max())


def rel_err(a, b):
    return float((a.float() - b.float()).norm() / b.float().norm())


def check_weights(ckpt, bits, group_size, model_id):
    cfg = json.load(open(os.path.join(ckpt, "config.json")))
    qcfg = cfg.get("quantization_config")
    if qcfg:  # compressed checkpoint: make sure the flags match what it was built with
        w = next(iter(qcfg["config_groups"].values()))["weights"]
        print(f"checkpoint scheme: {w['num_bits']}-bit {w['type']}, group {w['group_size']}, "
              f"symmetric={w['symmetric']}, format={qcfg.get('format')}")
        assert (w["num_bits"], w["group_size"]) == (bits, group_size), "flags do not match checkpoint"
    raw = load_tensors(ckpt)
    ck = dequantized_weights(raw, group_size, bits)
    ref = load_tensors(snapshot_download(model_id, allow_patterns=["*.safetensors"]))

    # Check 1: which 2-D weights changed, and are the BF16-only tensors untouched?
    expected = {f"model.layers.{i}.{p}.weight" for i in range(cfg["num_hidden_layers"]) for p in PROJS}
    changed = {k for k, v in ck.items() if v.dim() == 2 and not torch.equal(v, ref[k])}
    stored_as_codes = {k[: -len("_scale")] for k in raw if k.endswith(".weight_scale")}
    untouched = all(torch.equal(ck[k], ref[k]) for k in ["lm_head.weight", "model.embed_tokens.weight"])
    ok1 = changed == expected and untouched and (not qcfg or stored_as_codes == expected)
    n_norms = sum(1 for k, v in ck.items() if v.dim() == 1 and not torch.equal(v, ref[k]))
    print(f"CHECK 1 coverage: {'PASS' if ok1 else 'FAIL'} ({len(changed)} Linear weights changed, "
          f"expected {len(expected)}; lm_head and embed_tokens identical to BF16: {untouched}; "
          f"{n_norms} 1-D tensors changed, i.e. layernorms rescaled by AWQ)")
    if changed != expected:
        print("  unexpected:", sorted(changed ^ expected)[:10])

    # Check 2: at most 2^bits values per group, and a clearly nonzero error vs BF16.
    worst = max(max_distinct_per_group(ck[k], group_size) for k in sorted(expected))
    errs = {k: rel_err(ck[k], ref[k]) for k in expected}
    mean_err = sum(errs.values()) / len(errs)
    # AWQ multiplies the input columns of q/k/v (gate) by s and divides the layernorm
    # before them by s, so s = old norm / new norm. Undoing s leaves only rounding error.
    # o_proj is never rescaled for this model; up/down are rescaled on both sides, so skipped.
    rounding = []
    for i in range(cfg["num_hidden_layers"]):
        for norm, projs in [("input_layernorm", PROJS[:3]), ("post_attention_layernorm", ["mlp.gate_proj"]),
                            (None, ["self_attn.o_proj"])]:
            s = 1.0 if norm is None else (ref[f"model.layers.{i}.{norm}.weight"].float()
                                          / ck[f"model.layers.{i}.{norm}.weight"].float())
            for p in projs:
                k = f"model.layers.{i}.{p}.weight"
                rounding.append(rel_err(ck[k].float() / s, ref[k]))
    ok2 = worst <= 2 ** bits and mean_err > 0.01
    print(f"CHECK 2 really {bits}-bit: {'PASS' if ok2 else 'FAIL'} (max distinct values in a group: "
          f"{worst}, limit {2 ** bits}; mean relative weight error vs BF16: {mean_err:.3f} over "
          f"{len(errs)} layers, {sum(rounding) / len(rounding):.3f} on q/k/v/o/gate with AWQ scaling undone)")
    return ck, raw


def save_fake_quant(ckpt, out, ck):
    """Write the dequantized weights as a plain BF16 checkpoint vLLM can load."""
    os.makedirs(out, exist_ok=False)
    save_file({k: v.contiguous() for k, v in ck.items()}, os.path.join(out, "model.safetensors"),
              metadata={"format": "pt"})
    cfg = json.load(open(os.path.join(ckpt, "config.json")))
    cfg.pop("quantization_config")  # now an ordinary BF16 model
    json.dump(cfg, open(os.path.join(out, "config.json"), "w"), indent=2)
    for f in os.listdir(ckpt):  # tokenizer, generation config, recipe
        if not f.endswith(".safetensors") and f not in ("config.json", "model.safetensors.index.json"):
            shutil.copy(os.path.join(ckpt, f), out)
    print(f"Saved fake-quantized BF16 checkpoint to {out}")


def last_boxed(text):
    """Contents of the last complete \\boxed{...}, matching nested braces (None if there is none).

    A \\boxed{ cut off at the token cap is skipped, so the box before it still counts.
    """
    start = len(text)
    while (start := text.rfind("\\boxed{", 0, start)) >= 0:  # walk back through the boxes
        i, depth = start + len("\\boxed{"), 1
        for j in range(i, len(text)):
            depth += {"{": 1, "}": -1}.get(text[j], 0)
            if depth == 0:
                return text[i:j]
    return None


def check_vllm(ckpt, gen_cfg, bf16_ref):
    from datasets import load_dataset
    from vllm import LLM, SamplingParams
    try:
        llm = LLM(model=ckpt, dtype="bfloat16", seed=SEED,
                  gpu_memory_utilization=0.8,  # leaves room for the desktop on a 12 GB card
                  max_model_len=8192)
    except Exception as e:
        print(f"CHECK 3 vLLM: FAIL (could not load: {type(e).__name__}: {e})")
        print(traceback.format_exc())
        return
    problems = load_dataset(gen_cfg["dataset"].split()[0], split="test").select(range(N_PROBLEMS))
    tok = llm.get_tokenizer()
    # Same prompt as the BF16 smoke test: chat template, no system prompt, the
    # problem, a blank line, then the instruction (the config leaves the joiner open).
    prompts = [tok.apply_chat_template(
        [{"role": "user", "content": p["problem"] + "\n\n" + gen_cfg["prompt"]["instruction"]}],
        tokenize=False, add_generation_prompt=True) for p in problems]
    s = gen_cfg["sampling"]
    params = SamplingParams(temperature=s["temperature"], top_p=s["top_p"], n=s["n"],
                            max_tokens=MAX_TOKENS, seed=SEED)
    outs = llm.generate(prompts, params)
    lengths = [len(o.outputs[0].token_ids) for o in outs]
    print(f"CHECK 3 vLLM: {'PASS' if len(outs) == N_PROBLEMS else 'FAIL'} (loaded and answered {len(outs)} problems)")
    for p, o in zip(problems, outs):
        c = o.outputs[0]
        print(f"  {p['unique_id']:35s} boxed={last_boxed(c.text)!r:24s} ref={p['answer']!r:24s} "
              f"tokens={len(c.token_ids):5d} finish={c.finish_reason}")
    line = f"  mean output tokens: {sum(lengths) / len(lengths):.0f}"
    if bf16_ref:
        rows = json.load(open(bf16_ref))["rows"]
        line += f" (BF16 smoke test: {sum(r['num_output_tokens'] for r in rows) / len(rows):.0f})"
    print(line)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--ckpt", required=True)
    parser.add_argument("--bits", type=int, required=True)
    parser.add_argument("--group-size", type=int, required=True)
    parser.add_argument("--bf16-ref", help="JSON from the BF16 smoke test, for the length comparison")
    parser.add_argument("--fake-quant", action="store_true", help="also save a dequantized BF16 copy")
    parser.add_argument("--fake-out", help="where to save it (default: CKPT-fake)")
    args = parser.parse_args()
    gen_cfg = yaml.safe_load(open(os.path.join(REPO, "configs", "generation.yaml")))

    ck, raw = check_weights(args.ckpt, args.bits, args.group_size, gen_cfg["model_id"])
    if args.fake_quant:
        save_fake_quant(args.ckpt, args.fake_out or args.ckpt.rstrip("/") + "-fake", ck)
    del ck, raw  # free CPU memory before vLLM starts
    check_vllm(args.ckpt, gen_cfg, args.bf16_ref)


if __name__ == "__main__":  # required: vLLM workers re-import this file
    main()
