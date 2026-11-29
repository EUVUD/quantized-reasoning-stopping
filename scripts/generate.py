"""Generate MATH-500 responses using the team's configs/generation.yaml.

Run from the repository with its pinned Python environment:
  .venv/bin/python scripts/generate.py --model-name bf16 --seed 0 --smoke
  .venv/bin/python scripts/generate.py --model-name bf16 --seed 0
  .venv/bin/python scripts/generate.py --model-name bf16 --seed 0 --resume
  .venv/bin/python scripts/generate.py --model-name gptq-w4 --model PATH --seed 0
  .venv/bin/python scripts/generate.py --model-name mixed-kl-3.25 --model PATH --seed 0

Set SHARED_DIR to a persistent folder, or pass --output-dir. Smoke runs always
go into a smoke/ subfolder and use five problems with a 512-token output cap.
Full runs use all 500 problems and the configured output cap. No grading or
quantization happens here. One process must own each model/seed output file.

Resume checks metadata and skips saved problems. An interrupted final JSONL
line is backed up and removed; complete records are kept. Only completed
responses are recoverable, not a response's in-progress KV cache. Fixed seeds
do not guarantee bitwise identity across GPUs or different batch schedules.
Pending problems are queued together; vLLM controls concurrency. Each finished
response is saved immediately, in completion order (join results by problem_id).
Use --max-num-seqs only to override vLLM's default concurrency. Legacy
--batch-size is accepted but ignored. Runtime settings are logged in a separate
*.attempts.jsonl file and do not prevent resuming an otherwise identical run.
"""

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import time
from importlib.metadata import version


REPO = Path(__file__).resolve().parents[1]
FIELDS = {
    "problem_id", "model_name", "seed", "output_text",
    "num_output_tokens", "finish_reason",
}
TABLE1_MODELS = ["bf16", "gptq-w4", "gptq-w3", "awq-w3"]
# Mixed-precision models (report Section 4.4, Table 3): "mixed-", the ranking that chose the
# upgraded blocks, and the bit budget, e.g. mixed-kl-3.25 (KL-guided) or mixed-stop-3.25.
MIXED_MODEL = re.compile(r"mixed-[a-z0-9]+-3\.(25|5)")


def model_name(name):
    """--model-name: a Table 1 model or a mixed-precision model; it also names the output file."""
    if name in TABLE1_MODELS or MIXED_MODEL.fullmatch(name):
        return name
    raise argparse.ArgumentTypeError(
        f"{name!r} is not one of {TABLE1_MODELS} or mixed-<ranking>-<3.25 or 3.5>")


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model-name", required=True, type=model_name,
                        help=f"one of {', '.join(TABLE1_MODELS)}, or mixed-<ranking>-<budget>, e.g. mixed-kl-3.25")
    parser.add_argument("--model", help="Checkpoint directory or HF model ID; required for quantized models")
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--config", type=Path, default=REPO / "configs/generation.yaml")
    parser.add_argument("--output-dir", type=Path, help="Default: $SHARED_DIR/outputs, else repo/outputs")
    parser.add_argument("--batch-size", type=int,
                        help="Deprecated; accepted for old notebooks but ignored")
    parser.add_argument("--max-num-seqs", type=int,
                        help="Optional concurrency override; default: let vLLM choose")
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.8)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args(argv)
    if args.batch_size is not None and args.batch_size < 1:
        parser.error("--batch-size must be positive")
    if args.max_num_seqs is not None and args.max_num_seqs < 1:
        parser.error("--max-num-seqs must be positive")
    if args.batch_size is not None:
        print("WARNING: --batch-size is ignored; responses are saved individually. "
              "Use --max-num-seqs to override concurrency.", flush=True)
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


def resume_identity(metadata):
    """Select experiment settings, also accepting original format-1 sidecars.

    Retain model/tokenizer revisions and local config hashes. Exclude script
    hashes, package versions, concurrency, memory allocation and file mtimes.
    Local weight files must remain unchanged: the original metadata recorded
    sizes, not weight hashes, so same-size weight replacements cannot be detected.
    """
    keys = ("config", "model", "model_revision", "tokenizer_revision",
            "model_name", "seed", "smoke", "dtype", "problem_ids",
            "prompt_tokens_sha256", "max_output_tokens", "local_checkpoint")
    missing = [key for key in keys if key not in metadata]
    if missing:
        raise ValueError(f"Resume metadata is missing experiment fields: {missing}")
    identity = {key: metadata[key] for key in keys}
    checkpoint = identity["local_checkpoint"]
    if checkpoint is not None:
        # Legacy entry: [size, mtime_ns, optional JSON content hash].
        identity["local_checkpoint"] = {
            name: [details[0], *details[2:]] for name, details in checkpoint.items()
        }
    return identity


def prepare_output(path, metadata, resume):
    """Refuse overwrites and incompatible resumes before loading the GPU model."""
    meta_path = path.with_suffix(".meta.json")
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists() or meta_path.exists():
        if not resume:
            raise ValueError(f"Run already exists: {path}. Use --resume or another --output-dir.")
        if not meta_path.exists():
            raise ValueError("Resume metadata is missing; keep the output and restore its .meta.json.")
        saved = resume_identity(json.loads(meta_path.read_text()))
        current = resume_identity(metadata)
        differences = [key for key in current if saved[key] != current[key]]
        if differences:
            raise ValueError(f"Resume experiment differs in {differences}; use a new --output-dir.")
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


def record_attempt(path, metadata, completed):
    """Preserve the original sidecar and record the settings for each attempt."""
    with path.with_suffix(".attempts.jsonl").open("a", encoding="utf-8") as f:
        json.dump({"started_at_unix": time.time(), "completed_before": len(completed),
                   "metadata": metadata}, f, ensure_ascii=False)
        f.write("\n")
        f.flush()
        os.fsync(f.fileno())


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


def generate_streaming(llm, params, rows, prompts, completed, output, model_name, seed):
    """Queue all pending prompts; persist full answers as requests finish."""
    engine = llm.llm_engine
    pending = {}
    for index, (row, ids) in enumerate(zip(rows, prompts, strict=True)):
        if row["unique_id"] in completed:
            continue
        request_id = str(index)
        pending[request_id] = row["unique_id"]
        # Pass token IDs to avoid applying the chat template twice.
        engine.add_request(request_id, {"prompt_token_ids": ids}, params)
    started = time.perf_counter()
    with output.open("a", encoding="utf-8") as f:
        while engine.has_unfinished_requests():
            for response in engine.step():
                if not response.finished:
                    continue
                if response.request_id not in pending:
                    raise ValueError(f"Unknown or duplicate finished request: {response.request_id}")
                pid = pending[response.request_id]
                if len(response.outputs) != 1:
                    raise ValueError("Expected one completion per problem")
                answer = response.outputs[0]
                count = len(answer.token_ids)
                if (not count or not isinstance(answer.text, str)
                        or answer.finish_reason not in {"stop", "length"}):
                    raise ValueError(f"Invalid completion for {pid}")
                if count > params.max_tokens or (answer.finish_reason == "length" and count != params.max_tokens):
                    raise ValueError("Output was capped unexpectedly; check the context limit")
                record = {
                    "problem_id": pid, "model_name": model_name,
                    "seed": seed, "output_text": answer.text,
                    "num_output_tokens": count, "finish_reason": answer.finish_reason,
                }
                f.write(json.dumps(record, ensure_ascii=False) + "\n")
                f.flush()
                os.fsync(f.fileno())
                completed.add(pid)
                del pending[response.request_id]
                print(f"Saved {len(completed)}/{len(rows)} | problem={pid} | "
                      f"tokens={count} | generation elapsed={time.perf_counter() - started:.1f}s",
                      flush=True)
    if pending:
        raise RuntimeError(f"Engine exited with {len(pending)} unsaved requests; rerun with --resume.")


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
        "max_num_seqs": args.max_num_seqs, "saving_mode": "per_response",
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
    from vllm.sampling_params import RequestOutputKind
    if not torch.cuda.is_available() or torch.cuda.get_device_capability(0)[0] < 8:
        raise RuntimeError("This BF16 workflow needs an Ampere-or-newer NVIDIA GPU (e.g. A100/L4/H100)")
    print(f"GPU: {torch.cuda.get_device_name(0)} | remaining={len(rows) - len(completed)} | "
          f"max output={max_tokens} | context={max_model_len} | output={output}", flush=True)
    record_attempt(output, metadata, completed)
    engine_options = {}
    if args.max_num_seqs is not None:
        engine_options["max_num_seqs"] = args.max_num_seqs
    llm = LLM(model=model, revision=model_revision, tokenizer=cfg["model_id"],
              tokenizer_revision=tokenizer_revision, dtype="bfloat16", seed=args.seed,
              max_model_len=max_model_len,
              gpu_memory_utilization=args.gpu_memory_utilization, **engine_options)
    params = SamplingParams(temperature=cfg["sampling"]["temperature"],
                            top_p=cfg["sampling"]["top_p"], n=1,
                            max_tokens=max_tokens, seed=args.seed,
                            output_kind=RequestOutputKind.FINAL_ONLY)
    generate_streaming(llm, params, rows, prompts, completed, output,
                       args.model_name, args.seed)
    print(f"DONE: {len(completed)}/{len(rows)} responses saved to {output}", flush=True)


if __name__ == "__main__":
    main()

