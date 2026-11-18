"""Build a GPTQ model (gptq-w3 or gptq-w4) with llm-compressor and save it compressed.

Usage: python scripts/quantize_gptq.py --bits {3,4} [--calib FILE] [--out DIR] [--smoke]
  --calib defaults to the file in configs/quantization.yaml (data/calib_gptq.jsonl)
  --out   defaults to $SHARED_DIR/checkpoints/gptq-w{bits}; an existing non-empty
          folder is never overwritten
  --smoke test run: accepts fewer or shorter calibration rows and saves to a smoke/
          folder beside --out (e.g. checkpoints/smoke/gptq-w3), never to --out itself

From configs/quantization.yaml (common + gptq-w{bits}): weight-only, group size 128,
asymmetric (a zero point per group, the same for both GPTQ models), embeddings and
lm_head stay BF16, calibration on exactly 128 x 2048 tokens of BF16 reasoning traces
on NuminaMath-1.5 problems. Model id from configs/generation.yaml.

Settings NOT in the config (our choices, or llm-compressor 0.10.0.5 defaults):
  Scheme (spelled out, so 3-bit and 4-bit are built the same way)
    - integer weights; asymmetric is read from the config (the tool's default would
      be symmetric), like awq-w3 and the original GPTQ code
    - activations not quantized (W3A16 / W4A16)
    - targets every nn.Linear except lm_head; embeddings are nn.Embedding, so never targeted
  Calibration data
    - a production run stops before loading the model unless the file has exactly 128
      rows of at least 2048 tokens; each row, in file order, is cut to its first 2048
    - a row holds "input_ids", or "text" that already contains the chat template
      (so no special tokens are added when tokenizing it)
    - oneshot(shuffle_calibration_samples=False), because oneshot's own shuffle is unseeded
    - batch size 1 (default)
  GPTQ (defaults kept)
    - block_size=128, dampening_frac=0.01 (1% of the mean Hessian diagonal added to it)
    - actorder="static" (an alias of "weight"): each group's scale and zero point are
      fixed first from the BF16 weights (min-max), then columns are quantized in order
      of decreasing Hessian diagonal. Groups stay 128 consecutive columns; no g_idx saved.
  Other
    - model loaded in BF16; calibration runs layer by layer on the GPU (sequential pipeline)
    - saved with save_compressed=True; for 3-bit, compressed-tensors picks the
      "naive-quantized" format (one int8 per weight, not packed), as for awq-w3
    - run settings and the per-module GPTQ error are saved to OUT/gptq_run.json
"""
import argparse
import json
import os
import time

import torch
import yaml
from compressed_tensors.quantization import QuantizationArgs, QuantizationScheme
from datasets import Dataset
from llmcompressor import oneshot
from llmcompressor.modifiers.quantization import GPTQModifier
from loguru import logger
from transformers import AutoModelForCausalLM, AutoTokenizer

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def read_calibration(path, tokenizer):
    """Return the token ids of every row in the JSONL file, uncut."""
    ids = []
    for line in open(path):
        if not line.strip():
            continue
        row = json.loads(line)
        if "input_ids" in row:
            ids.append(row["input_ids"])
        elif "text" in row:  # already chat-formatted, so add no special tokens
            ids.append(tokenizer(row["text"], add_special_tokens=False)["input_ids"])
        else:
            raise SystemExit(f"{path}: each row needs 'input_ids' or 'text'; found {sorted(row)}")
    return ids


def main():
    shared = os.environ.get("SHARED_DIR")
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--bits", type=int, choices=[3, 4], required=True)
    parser.add_argument("--calib", help="calibration JSONL (default: from configs/quantization.yaml)")
    parser.add_argument("--out", help="output directory (default: $SHARED_DIR/checkpoints/gptq-w{bits})")
    parser.add_argument("--smoke", action="store_true",
                        help="test run: allow fewer or shorter calibration rows; save under a smoke/ folder")
    args = parser.parse_args()
    name = f"gptq-w{args.bits}"
    out = args.out or (shared and os.path.join(shared, "checkpoints", name))
    if not out:
        parser.error("set SHARED_DIR or pass --out")
    if args.smoke:  # a test run never lands where the real checkpoint goes
        out = os.path.join(os.path.dirname(os.path.abspath(out)), "smoke", os.path.basename(os.path.abspath(out)))
    if os.path.isdir(out) and os.listdir(out):
        raise SystemExit(f"{out} already exists and is not empty; refusing to overwrite it.")

    quant_cfg = yaml.safe_load(open(os.path.join(REPO, "configs", "quantization.yaml")))
    gen_cfg = yaml.safe_load(open(os.path.join(REPO, "configs", "generation.yaml")))
    calib_cfg = quant_cfg[name]["calibration"]
    calib_path = args.calib or os.path.join(REPO, calib_cfg["file"])
    group_size = quant_cfg["common"]["group_size"]
    symmetric = quant_cfg[name]["symmetric"]  # false for both GPTQ models, as the team agreed
    n_rows, seq_len = calib_cfg["num_samples"], calib_cfg["seq_len"]

    start = time.time()
    tokenizer = AutoTokenizer.from_pretrained(gen_cfg["model_id"])
    rows = read_calibration(calib_path, tokenizer)
    short = sum(len(r) < seq_len for r in rows)
    # Checked before the model loads, so a wrong file fails in seconds.
    if not args.smoke and (len(rows) != n_rows or short):
        raise SystemExit(f"{calib_path} has {len(rows)} rows, {short} of them shorter than {seq_len} tokens; "
                         f"a production {name} needs exactly {n_rows} rows of at least {seq_len} tokens. "
                         f"Use --smoke for a test run.")
    ids = [r[:seq_len] for r in rows[:n_rows]]
    if not ids:
        raise SystemExit(f"{calib_path} has no calibration rows.")
    calib = Dataset.from_dict({"input_ids": ids, "attention_mask": [[1] * len(x) for x in ids]})
    lengths = [len(x) for x in ids]
    print(f"Calibration: {len(lengths)} rows from {calib_path}, {min(lengths)} to {max(lengths)} "
          f"tokens each (mean {sum(lengths) / len(lengths):.0f}, total {sum(lengths)})")
    if args.smoke:
        print(f"SMOKE TEST: not for the real {name}; saving to {out}")
    model = AutoModelForCausalLM.from_pretrained(gen_cfg["model_id"], dtype=torch.bfloat16)

    # The scheme: one scale and one zero point per group of 128 input weights.
    weights = QuantizationArgs(num_bits=args.bits, type="int", symmetric=symmetric,
                               strategy="group", group_size=group_size)
    recipe = GPTQModifier(config_groups={name.replace("-", "_"): QuantizationScheme(targets=["Linear"], weights=weights)},
                          ignore=["lm_head"])

    # GPTQ logs "Quantizing NAME using N samples" before each module and "error E" after it.
    errors, current = {}, {"name": None}

    def watch(message):
        text = message.record["message"]
        if text.startswith("Quantizing ") and " using " in text:
            current["name"] = text.split()[1]
        elif text.startswith("error ") and current["name"]:
            errors[current["name"]] = float(text.split()[1])

    logger.add(watch, level="DEBUG")

    quant_start = time.time()
    oneshot(model=model, tokenizer=tokenizer, dataset=calib, recipe=recipe,
            num_calibration_samples=len(calib), max_seq_length=calib_cfg["seq_len"],
            shuffle_calibration_samples=False)
    quant_time = time.time() - quant_start

    # Expected: the 7 Linear layers of every decoder layer (q, k, v, o, gate, up, down), nothing else.
    n_expected = 7 * model.config.num_hidden_layers
    print(f"GPTQ quantized {len(errors)} Linear modules (expected {n_expected})")
    if len(errors) != n_expected or any("lm_head" in n for n in errors):
        raise SystemExit("Unexpected set of quantized modules; not saving.")
    by_proj = {}
    for module_name, err in errors.items():
        by_proj.setdefault(module_name.split(".")[-1], []).append(err)
    for proj, errs in sorted(by_proj.items()):
        print(f"  {proj:10s} GPTQ error: mean {sum(errs) / len(errs):10.2f}, max {max(errs):10.2f}")

    model.save_pretrained(out, save_compressed=True)
    tokenizer.save_pretrained(out)
    run = {"model": name, "calibration_file": calib_path, "calibration_rows": len(lengths),
           "calibration_tokens": sum(lengths), "bits": args.bits, "group_size": group_size,
           "symmetric": symmetric, "smoke": args.smoke, "block_size": recipe.block_size,
           "dampening_frac": recipe.dampening_frac, "actorder": "static",
           "quantization_minutes": round(quant_time / 60, 2), "gptq_error": errors}
    json.dump(run, open(os.path.join(out, "gptq_run.json"), "w"), indent=2)
    print(f"Saved to {out}")
    print(f"Wall-clock: quantization {quant_time / 60:.1f} min, total {(time.time() - start) / 60:.1f} min")


if __name__ == "__main__":
    main()
