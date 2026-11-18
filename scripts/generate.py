"""Generate MATH-500 responses using the team's configs/generation.yaml.

Run from the repository with its pinned Python environment:
  .venv/bin/python scripts/generate.py --model-name bf16 --seed 0 --smoke
  .venv/bin/python scripts/generate.py --model-name bf16 --seed 0
  .venv/bin/python scripts/generate.py --model-name bf16 --seed 0 --resume
  .venv/bin/python scripts/generate.py --model-name gptq-w4 --model PATH --seed 0

Set SHARED_DIR to a persistent folder, or pass --output-dir. Smoke runs always
go into a smoke/ subfolder and use five problems with a 512-token output cap.
Full runs use all 500 problems and the configured output cap. No grading or
quantization happens here. One process must own each model/seed output file.

Resume checks metadata and skips saved problems. An interrupted final JSONL
line is backed up and removed; complete records are kept. Only completed
responses are recoverable, not a response's in-progress KV cache. Fixed seeds
do not guarantee bitwise identity across GPUs or different batch schedules.
"""

import argparse
import hashlib
import json
import os
from pathlib import Path
import time
from importlib.metadata import version


REPO = Path(__file__).resolve().parents[1]
FIELDS = {
    "problem_id", "model_name", "seed", "output_text",
    "num_output_tokens", "finish_reason",
}


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model-name", required=True,
                        choices=["bf16", "gptq-w4", "gptq-w3", "awq-w3"])
    parser.add_argument("--model", help="Checkpoint directory or HF model ID; required for quantized models")
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--config", type=Path, default=REPO / "configs/generation.yaml")
    parser.add_argument("--output-dir", type=Path, help="Default: $SHARED_DIR/outputs, else repo/outputs")
    parser.add_argument("--batch-size", type=int, default=8,
                        help="Responses per saved batch; reduce for limited GPU memory")
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.8)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args(argv)
    if args.batch_size < 1:
        parser.error("--batch-size must be positive")
    if not 0 < args.gpu_memory_utilization < 1:
        parser.error("--gpu-memory-utilization must be between 0 and 1")
    if args.model_name != "bf16" and not args.model:
        parser.error("quantized models require --model pointing to their checkpoint")
    return args


def read_completed(path, model_name, seed, problem_ids, max_tokens):
    """Validate saved rows, recovering only a final line without a newline."""
    completed = set()
    if not path.exists():
        return completed
    with path.open("rb+") as f:
        while True:
            offset = f.tell()
            line = f.readline()
            if not line:
                break
            if not line.endswith(b"\n"):
                # A write may have been interrupted. Preserve the bytes before repair.
                backup = path.with_name(path.name + f".interrupted-{time.time_ns()}")
                backup.write_bytes(line)
                f.seek(offset)
                f.truncate()
                f.flush()
                os.fsync(f.fileno())
                print(f"Recovered interrupted final line; backup: {backup}", flush=True)
                break
            row = json.loads(line)
            if not isinstance(row, dict) or set(row) != FIELDS:
                raise ValueError(f"Invalid output schema in {path}")
            pid = row["problem_id"]
            if pid not in problem_ids or pid in completed:
                raise ValueError(f"Unknown or duplicate problem ID: {pid}")
            if row["model_name"] != model_name or row["seed"] != seed:
                raise ValueError("Saved row has a different model or seed")
            count = row["num_output_tokens"]
            if (type(count) is not int or not 0 < count <= max_tokens
                    or not isinstance(row["output_text"], str)
                    or row["finish_reason"] not in {"stop", "length"}
                    or (row["finish_reason"] == "length" and count != max_tokens)):
                raise ValueError(f"Invalid completion for {pid}")
            completed.add(pid)
    return completed


def prepare_output(path, metadata, resume):
    """Refuse overwrites and incompatible resumes before loading the GPU model."""
    meta_path = path.with_suffix(".meta.json")
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists() or meta_path.exists():
        if not resume:
            raise ValueError(f"Run already exists: {path}. Use --resume or another --output-dir.")
        if not meta_path.exists() or json.loads(meta_path.read_text()) != metadata:
            raise ValueError("Resume metadata differs or is missing; use a new --output-dir.")
    else:
        temporary = meta_path.with_suffix(".json.tmp")
        with temporary.open("w") as f:
            json.dump(metadata, f, indent=2)
            f.write("\n")
            f.flush()
            os.fsync(f.fileno())
        temporary.replace(meta_path)
    return read_completed(path, metadata["model_name"], metadata["seed"],
                          set(metadata["problem_ids"]), metadata["max_output_tokens"])


def local_identity(path):
    """Detect replaced local checkpoints without rereading gigabytes of weights.

    Keep the checkpoint unchanged during a run. This checks size/mtime and
    config bytes, not a cryptographic hash of every weight file.
    """
    identity = {}
    for f in sorted(path.rglob("*")):
        if f.is_file() and f.suffix in {".safetensors", ".bin", ".json"}:
            stat = f.stat()
            identity[str(f.relative_to(path))] = [stat.st_size, stat.st_mtime_ns]
            if f.suffix == ".json":
                identity[str(f.relative_to(path))].append(hashlib.sha256(f.read_bytes()).hexdigest())
    return identity


def generate_batches(llm, params, rows, prompts, completed, output, model_name, seed, batch_size):
    pending = [(row, prompt) for row, prompt in zip(rows, prompts, strict=True)
               if row["unique_id"] not in completed]
    started = time.perf_counter()
    with output.open("a", encoding="utf-8") as f:
        for start in range(0, len(pending), batch_size):
            batch = pending[start:start + batch_size]
            # Pass token IDs so the chat template's special tokens are not added twice.
            responses = llm.generate(
                [{"prompt_token_ids": ids} for _, ids in batch], params, use_tqdm=True)
            records = []
            for (row, _), response in zip(batch, responses, strict=True):
                if len(response.outputs) != 1:
                    raise ValueError("Expected one completion per problem")
                answer = response.outputs[0]
                count = len(answer.token_ids)
                if not count or answer.finish_reason not in {"stop", "length"}:
                    raise ValueError(f"Invalid completion for {row['unique_id']}")
                if count > params.max_tokens or (answer.finish_reason == "length" and count != params.max_tokens):
                    raise ValueError("Output was capped unexpectedly; check the context limit")
                records.append({
                    "problem_id": row["unique_id"], "model_name": model_name,
                    "seed": seed, "output_text": answer.text,
                    "num_output_tokens": count, "finish_reason": answer.finish_reason,
                })
            # Write complete JSONL rows and flush each batch to the chosen filesystem.
            for record in records:
                f.write(json.dumps(record, ensure_ascii=False) + "\n")
            f.flush()
            os.fsync(f.fileno())
            completed.update(record["problem_id"] for record in records)
            print(f"Saved {len(completed)}/{len(rows)} | "
                  f"batch tokens={sum(r['num_output_tokens'] for r in records)} | "
                  f"generation elapsed={time.perf_counter() - started:.1f}s", flush=True)


def main(argv=None):
    args = parse_args(argv)
    # Lazy imports let --help and the persistence tests run without a GPU stack.
    import yaml
    from datasets import load_dataset
    from transformers import AutoConfig, AutoTokenizer

    cfg = yaml.safe_load(args.config.read_text())
    if args.seed not in cfg["seeds"]:
        raise ValueError(f"Use an agreed seed: {cfg['seeds']}")
    if cfg["sampling"]["n"] != 1 or set(cfg["output"]["fields"]) != FIELDS:
        raise ValueError("This script expects n=1 and the team's six-field output schema")
    model = args.model or cfg["model_id"]
    is_local = Path(model).is_dir()
    if is_local:
        model = str(Path(model).resolve())
    model_config = AutoConfig.from_pretrained(model)
    if args.model_name == "bf16" and getattr(model_config, "quantization_config", None):
        raise ValueError("A quantized checkpoint cannot be labelled bf16")
    model_revision = None if is_local else getattr(model_config, "_commit_hash", None)
    # Always use the base model's tokenizer for comparable prompts across checkpoints.
    base_config = AutoConfig.from_pretrained(cfg["model_id"])
    tokenizer_revision = getattr(base_config, "_commit_hash", None)
    tokenizer = AutoTokenizer.from_pretrained(cfg["model_id"], revision=tokenizer_revision)
    data = load_dataset(cfg["dataset"], split="test")
    if len(data) != 500:
        raise ValueError(f"Expected 500 MATH-500 problems, got {len(data)}")
    rows = list(data.select(range(5))) if args.smoke else list(data)
    prompts = []
    for row in rows:
        content = row["problem"] + "\n\n" + cfg["prompt"]["instruction"]
        if cfg["prompt"]["use_chat_template"]:
            messages = []
            if cfg["prompt"]["system_prompt"] is not None:
                messages.append({"role": "system", "content": cfg["prompt"]["system_prompt"]})
            messages.append({"role": "user", "content": content})
            ids = tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=True)
        else:
            if cfg["prompt"]["system_prompt"] is not None:
                raise ValueError("A system prompt requires use_chat_template=true")
            ids = tokenizer.encode(content, add_special_tokens=True)
        prompts.append(ids)
    problem_ids = [row["unique_id"] for row in rows]
    if len(set(problem_ids)) != len(rows):
        raise ValueError("Dataset contains duplicate problem IDs")
    max_tokens = 512 if args.smoke else cfg["sampling"]["max_new_tokens"]
    # Context length includes BOTH input and output; never silently shorten outputs.
    max_model_len = max(map(len, prompts)) + max_tokens
    shared = os.environ.get("SHARED_DIR")
    output_dir = args.output_dir or ((Path(shared) if shared else REPO) / "outputs")
    if args.smoke:
        output_dir = output_dir / "smoke"
    output = output_dir / cfg["output"]["filename"].format(model_name=args.model_name, seed=args.seed)
    metadata = {
        "format_version": 1,
        "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "config": cfg, "model": model, "model_revision": model_revision,
        "local_checkpoint": local_identity(Path(model)) if is_local else None,
        "tokenizer_revision": tokenizer_revision, "model_name": args.model_name,
        "seed": args.seed, "smoke": args.smoke, "dtype": "bfloat16",
        "problem_ids": problem_ids, "prompt_tokens_sha256": digest(prompts),
        "max_output_tokens": max_tokens, "max_model_len": max_model_len,
        "batch_size": args.batch_size, "gpu_memory_utilization": args.gpu_memory_utilization,
        "versions": {name: version(name) for name in ["vllm", "torch", "transformers", "datasets"]},
    }
    completed = prepare_output(output, metadata, args.resume)
    if len(completed) == len(rows):
        print(f"Already complete: {output}")
        return
    if not shared and args.output_dir is None:
        print("WARNING: outputs are in the repo. Set SHARED_DIR or --output-dir for persistent storage.")

    import torch
    from vllm import LLM, SamplingParams
    if not torch.cuda.is_available() or torch.cuda.get_device_capability(0)[0] < 8:
        raise RuntimeError("This BF16 workflow needs an Ampere-or-newer NVIDIA GPU (e.g. A100/L4/H100)")
    print(f"GPU: {torch.cuda.get_device_name(0)} | remaining={len(rows) - len(completed)} | "
          f"max output={max_tokens} | context={max_model_len} | output={output}", flush=True)
    llm = LLM(model=model, revision=model_revision, tokenizer=cfg["model_id"],
              tokenizer_revision=tokenizer_revision, dtype="bfloat16", seed=args.seed,
              max_model_len=max_model_len, max_num_seqs=args.batch_size,
              gpu_memory_utilization=args.gpu_memory_utilization)
    params = SamplingParams(temperature=cfg["sampling"]["temperature"],
                            top_p=cfg["sampling"]["top_p"], n=1,
                            max_tokens=max_tokens, seed=args.seed)
    generate_batches(llm, params, rows, prompts, completed, output,
                     args.model_name, args.seed, args.batch_size)
    print(f"DONE: {len(completed)}/{len(rows)} responses saved to {output}", flush=True)


if __name__ == "__main__":
    main()
