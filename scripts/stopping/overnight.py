"""Overnight run: BF16, W3 and grouped-block W3 variants, sampled at cap 4096.

A variant = BF16 weights with the chosen blocks' weights taken from Tony's gptq-w3-fake
checkpoint (same block definition as David's module_swap.py: attention = input_layernorm +
q/k/v/o, MLP = post_attention_layernorm + gate/up/down; only .weight tensors). "w3" swaps every
block, which David's self-test showed equals the fake-quant checkpoint exactly.
Each variant is sampled in its own process (frees GPU memory), then its checkpoint is deleted.
"""
import os, shutil, subprocess, sys, time

import torch
from safetensors import safe_open
from safetensors.torch import load_file, save_file

WORK = "/content/work"
BF16 = f"{WORK}/bf16"
W3 = f"{WORK}/w3fake_model.safetensors"
DRIVE_OUT = sys.argv[1]
PROMPTS = f"{WORK}/prompts4096.jsonl"
HERE = os.path.dirname(os.path.abspath(__file__))
PY = sys.executable
N_LAYERS = 28
BLOCKS = {"attn": ["input_layernorm", "self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj"],
          "mlp": ["post_attention_layernorm", "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj"]}
both = ["attn", "mlp"]
VARIANTS = [
    ("bf16", []),
    ("w3", [(l, b) for l in range(N_LAYERS) for b in both]),
    ("attn", [(l, "attn") for l in range(N_LAYERS)]),
    ("mlp", [(l, "mlp") for l in range(N_LAYERS)]),
    ("layers00_09", [(l, b) for l in range(0, 10) for b in both]),
    ("layers10_18", [(l, b) for l in range(10, 19) for b in both]),
    ("layers19_27", [(l, b) for l in range(19, 28) for b in both]),
]
# Linear weights per block that GPTQ changed (norms are equal to BF16 in GPTQ checkpoints).
LINEARS = {"attn": 4, "mlp": 3}


def log(msg):
    line = f"{time.strftime('%H:%M:%S')} {msg}"
    print(line, flush=True)
    with open(os.path.join(DRIVE_OUT, "progress.txt"), "a") as f:
        f.write(line + "\n")


def build(name, blocks):
    out = f"{WORK}/ckpt_{name}"
    shutil.rmtree(out, ignore_errors=True)
    os.makedirs(out)
    for fn in os.listdir(BF16):
        if fn != "model.safetensors" and not fn.startswith("."):
            src = os.path.join(BF16, fn)
            if os.path.isfile(src):
                shutil.copy(src, out)
    sd = load_file(f"{BF16}/model.safetensors")
    names = [f"model.layers.{l}.{p}.weight" for l, b in blocks for p in BLOCKS[b]]
    changed = 0
    with safe_open(W3, "pt") as fh:
        for n in names:
            t = fh.get_tensor(n)
            assert t.shape == sd[n].shape and t.dtype == torch.bfloat16, n
            changed += not torch.equal(t, sd[n])
            sd[n] = t
    expected = sum(LINEARS[b] for _, b in blocks)
    assert changed == expected, f"{name}: {changed} tensors differ from BF16, expected {expected}"
    save_file(sd, f"{out}/model.safetensors", metadata={"format": "pt"})
    log(f"built {name}: {len(blocks)} blocks swapped, {changed} weight tensors differ from BF16")
    return out


def main():
    os.makedirs(DRIVE_OUT, exist_ok=True)
    log(f"overnight start; variants: {[v for v, _ in VARIANTS]}")
    for name, blocks in VARIANTS:
        if os.path.exists(os.path.join(DRIVE_OUT, f"{name}.done")):
            log(f"{name}: already done, skipping")
            continue
        t0 = time.time()
        ckpt = BF16 if name == "bf16" else build(name, blocks)
        r = subprocess.run([PY, os.path.join(HERE, "sample4096.py"), "--model", ckpt, "--name", name,
                            "--prompts", PROMPTS, "--drive_out", DRIVE_OUT])
        if ckpt != BF16:
            shutil.rmtree(ckpt, ignore_errors=True)
        if r.returncode != 0:
            log(f"{name}: sampler FAILED (exit {r.returncode}); see overnight.log. Moving on.")
            continue
        log(f"{name}: finished in {(time.time() - t0) / 60:.1f} min")
        subprocess.run([PY, os.path.join(HERE, "summarize4096.py"), DRIVE_OUT])
    log("ALL DONE")


if __name__ == "__main__":
    main()
