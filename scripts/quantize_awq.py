"""Build the AWQ 3-bit model (awq-w3) with llm-compressor and save it compressed.

Usage: python scripts/quantize_awq.py [--out DIR]   (default: $SHARED_DIR/checkpoints/awq-w3)

From configs/quantization.yaml (common + awq-w3): weight-only, 3 bits, group size
128, embeddings and lm_head stay BF16, calibration on 128 x 512 tokens of
mit-han-lab/pile-val-backup. Model id from configs/generation.yaml.

Settings NOT in the config (our choices, or llm-compressor 0.10.0.5 defaults):
  Scheme (spelled out: there is no 3-bit preset)
    - integer weights, asymmetric (a zero point per group), as in the original AWQ
    - activations not quantized (W3A16)
    - targets every nn.Linear except lm_head; embeddings are nn.Embedding, so never targeted
  Calibration data
    - Pile documents shuffled with seed 42, stripped, tokenized without special
      tokens; documents over 512 tokens are skipped and the rest concatenated
      (both as in the original AWQ), then cut into exactly 128 blocks of 512
      (the original takes 128 documents and ends up with fewer blocks)
    - oneshot(shuffle_calibration_samples=False), because oneshot's own shuffle is unseeded
    - batch size 1 (default)
  AWQ (defaults kept)
    - default Qwen2 mappings, duo_scaling=True, n_grid=20
    - weight observer memoryless_minmax; no weight-clipping search (the original
      AWQ's auto_clip step has no counterpart in llm-compressor)
  Other
    - model loaded in BF16; calibration runs layer by layer on the GPU (sequential pipeline)
    - saved with save_compressed=True; for 3-bit, compressed-tensors picks the
      "naive-quantized" format (one int8 per weight, not packed)
"""
import argparse
import os
import time

import torch
import yaml
from compressed_tensors.quantization import QuantizationArgs, QuantizationScheme
from datasets import Dataset, load_dataset
from llmcompressor import oneshot
from llmcompressor.modifiers.awq import AWQModifier
from loguru import logger
from transformers import AutoModelForCausalLM, AutoTokenizer

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SHUFFLE_SEED = 42  # the usual AWQ seed for picking Pile documents


def calibration_blocks(tokenizer, source, n_blocks, block_len):
    """Return a dataset of n_blocks rows, each exactly block_len Pile tokens."""
    docs = load_dataset(source, split="validation").shuffle(seed=SHUFFLE_SEED)
    tokens = []
    for doc in docs:
        ids = tokenizer(doc["text"].strip(), add_special_tokens=False)["input_ids"]
        if 0 < len(ids) <= block_len:  # skip empty and long documents, as AWQ does
            tokens += ids
        if len(tokens) >= n_blocks * block_len:
            break
    blocks = [tokens[i * block_len:(i + 1) * block_len] for i in range(n_blocks)]
    return Dataset.from_dict({"input_ids": blocks, "attention_mask": [[1] * block_len] * n_blocks})


def main():
    shared = os.environ.get("SHARED_DIR")
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", default=shared and os.path.join(shared, "checkpoints", "awq-w3"))
    args = parser.parse_args()
    if not args.out:
        parser.error("set SHARED_DIR or pass --out")

    quant_cfg = yaml.safe_load(open(os.path.join(REPO, "configs", "quantization.yaml")))
    gen_cfg = yaml.safe_load(open(os.path.join(REPO, "configs", "generation.yaml")))
    awq_cfg, calib_cfg = quant_cfg["awq-w3"], quant_cfg["awq-w3"]["calibration"]

    start = time.time()
    model = AutoModelForCausalLM.from_pretrained(gen_cfg["model_id"], dtype=torch.bfloat16)
    tokenizer = AutoTokenizer.from_pretrained(gen_cfg["model_id"])
    calib = calibration_blocks(tokenizer, calib_cfg["source"],
                               calib_cfg["num_samples"], calib_cfg["seq_len"])

    # The 3-bit scheme: one scale and one zero point per group of 128 input weights.
    weights = QuantizationArgs(num_bits=awq_cfg["bits"], type="int", symmetric=False,
                               strategy="group", group_size=quant_cfg["common"]["group_size"])
    recipe = AWQModifier(config_groups={"awq_w3": QuantizationScheme(targets=["Linear"], weights=weights)},
                         ignore=["lm_head"])

    # AWQ logs one line per mapping it smooths (debug level) or skips (warning).
    smoothed, skipped = [], []

    def watch(message):
        text = message.record["message"]
        if text.startswith("AWQ grid search for"):
            smoothed.append(text.split()[4].rstrip(":"))
        elif text.startswith("skipping AWQ for"):
            skipped.append(text.split()[3])

    logger.add(watch, level="DEBUG")

    quant_start = time.time()
    oneshot(model=model, tokenizer=tokenizer, dataset=calib, recipe=recipe,
            num_calibration_samples=calib_cfg["num_samples"], max_seq_length=calib_cfg["seq_len"],
            shuffle_calibration_samples=False)
    quant_time = time.time() - quant_start

    # Expected for Qwen2: per layer, AWQ rescales input_layernorm->q/k/v,
    # post_attention_layernorm->gate/up and up->down. It skips v_proj->o_proj
    # because grouped-query attention makes v_proj's output (256) narrower than
    # o_proj's input (1536); the original AWQ skips it too. o_proj is still quantized.
    n_layers = model.config.num_hidden_layers
    print(f"AWQ smoothed {len(smoothed)} mappings and skipped {len(skipped)}: {sorted(set(s.split('.')[-1] for s in skipped))}")
    if len(smoothed) != 3 * n_layers or len(skipped) != n_layers or not all(s.endswith(".v_proj") for s in skipped):
        raise SystemExit(f"Unexpected AWQ mappings (expected {3 * n_layers} smoothed, {n_layers} v_proj skipped); not saving.")

    model.save_pretrained(args.out, save_compressed=True)
    tokenizer.save_pretrained(args.out)
    print(f"Saved to {args.out}")
    print(f"Wall-clock: quantization {quant_time / 60:.1f} min, total {(time.time() - start) / 60:.1f} min")


if __name__ == "__main__":
    main()
