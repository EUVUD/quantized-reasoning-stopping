"""Generate BF16 reasoning traces on the D_sel / held-out MATH-train problem sets.

These traces feed the answer detector and the boundaries file (report Sec. 4.2).
Unlike generate.py (MATH-500 only, text only), this script:
  * reads problems from a JSONL file (Tony's d_sel.jsonl / heldout.jsonl),
  * saves the exact prompt and output token IDs vLLM used, so the boundaries
    file can index logits without re-tokenizing text,
  * grades each response exactly like grade.py (last complete \\boxed{} via
    check_quantized.last_boxed, math-verify; truncated = wrong) and records
    whether the trace closed </think>.

Prompts and sampling come from configs/generation.yaml, built the same way as
generate.py (chat template + instruction suffix, temperature/top-p/cap from the
config, per-request seed = run seed).

Run from the repository root with its pinned environment:
  .venv/bin/python scripts/generate_traces.py --problems D_SEL.jsonl --split d_sel \
      --seeds 0 1 2 --output-dir DIR --smoke
  .venv/bin/python scripts/generate_traces.py --problems D_SEL.jsonl --split d_sel \
      --seeds 0 1 2 --output-dir DIR --resume

One output file per split and seed: DIR/bf16_traces_{split}_seed{seed}.jsonl,
plus a .meta.json next to it. Smoke runs go to DIR/smoke/, use 5 problems and a
512-token cap. --resume skips problems already saved under identical metadata.
"""

import argparse
import hashlib
import json
import os
from pathlib import Path
import time
from importlib.metadata import version


REPO = Path(__file__).resolve().parents[1]
MODEL_NAME = "bf16"
THINK_CLOSE = "</think>"
FIELDS = {
    "problem_id", "split", "seed", "model_name",
    "prompt_token_ids", "output_token_ids", "output_text",
    "num_output_tokens", "finish_reason",
    "closed_think", "pred_answer", "correct", "correct_if_boxed",
}


def sha256_file(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def pkg_versions(names):
    found = {}
    for name in names:
        try:
            found[name] = version(name)
        except Exception:
            found[name] = None
    return found


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


# ---------------------------------------------------------------- grading

def make_grader():
    """Same rule as grade.py: last complete \\boxed{} (check_quantized.last_boxed),
    math_verify.verify(gold, answer) with both parsed from \\boxed{...}."""
    from math_verify import parse, verify
    from check_quantized import last_boxed  # one definition of "the answer", as in grade.py

    def grade(reference, output_text):
        box = last_boxed(output_text)
        right = box is not None and bool(verify(parse("\\boxed{" + reference + "}"),
                                                parse("\\boxed{" + box + "}")))
        return box, right

    return grade


# ---------------------------------------------------------------- I/O

def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--problems", type=Path, required=True,
                   help="JSONL with problem, answer, unique_id (Tony's d_sel.jsonl / heldout.jsonl)")
    p.add_argument("--split", required=True, help="Label written to every row, e.g. d_sel or heldout")
    p.add_argument("--seeds", type=int, nargs="+", required=True)
    p.add_argument("--expected-sha256", help="Refuse to run if the problems file hash differs")
    p.add_argument("--config", type=Path, default=REPO / "configs/generation.yaml")
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--chunk-size", type=int, default=0,
                   help="Problems per vLLM call (saved after each call). 0 = all at once (fastest)")
    p.add_argument("--max-num-seqs", type=int,
                   help="Optional concurrency override; default: let vLLM choose (as generate.py)")
    p.add_argument("--gpu-memory-utilization", type=float, default=0.8)
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--resume", action="store_true")
    a = p.parse_args(argv)
    if a.chunk_size < 0:
        p.error("--chunk-size must be >= 0")
    if not 0 < a.gpu_memory_utilization < 1:
        p.error("--gpu-memory-utilization must be between 0 and 1")
    return a


def load_problems(path):
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    for r in rows:
        missing = {"problem", "answer", "unique_id"} - set(r)
        if missing:
            raise ValueError(f"{path}: row missing {missing}")
    ids = [r["unique_id"] for r in rows]
    if len(set(ids)) != len(ids):
        raise ValueError(f"{path}: duplicate unique_id")
    return rows


def build_prompts(rows, tokenizer, cfg):
    """Same construction as generate.py."""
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
        if hasattr(ids, "keys"):  # newer transformers may return a BatchEncoding
            ids = ids["input_ids"]
        prompts.append([int(t) for t in ids])
    return prompts


def read_completed(path, split, seed, problem_ids, max_tokens):
    """Validate saved rows; drop only an interrupted (newline-less) final line."""
    done = set()
    if not path.exists():
        return done
    with path.open("rb+") as f:
        while True:
            offset = f.tell()
            line = f.readline()
            if not line:
                break
            if not line.endswith(b"\n"):
                backup = path.with_name(path.name + f".interrupted-{time.time_ns()}")
                backup.write_bytes(line)
                f.seek(offset)
                f.truncate()
                f.flush()
                os.fsync(f.fileno())
                print(f"Recovered interrupted final line; backup: {backup}", flush=True)
                break
            row = json.loads(line)
            if set(row) != FIELDS:
                raise ValueError(f"Invalid schema in {path}")
            pid = row["problem_id"]
            if pid not in problem_ids or pid in done:
                raise ValueError(f"Unknown or duplicate problem ID in {path}: {pid}")
            if row["split"] != split or row["seed"] != seed:
                raise ValueError(f"{path}: row has a different split or seed")
            if not 0 < row["num_output_tokens"] <= max_tokens:
                raise ValueError(f"{path}: bad token count for {pid}")
            done.add(pid)
    return done


def prepare_output(path, metadata, resume):
    meta_path = path.with_suffix(".meta.json")
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists() or meta_path.exists():
        if not resume:
            raise ValueError(f"Run already exists: {path}. Use --resume or another --output-dir.")
        if not meta_path.exists() or json.loads(meta_path.read_text()) != metadata:
            raise ValueError(f"Resume metadata differs or is missing for {path}; use a new --output-dir.")
    else:
        tmp = meta_path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(metadata, indent=2) + "\n")
        tmp.replace(meta_path)
    return read_completed(path, metadata["split"], metadata["seed"],
                          set(metadata["problem_ids"]), metadata["max_output_tokens"])


def summarize(paths):
    """Print per-file counts; return {problem_id: number of usable traces}."""
    usable_by_problem = {}
    print(f"\n{'file':40s} {'n':>4s} {'acc':>6s} {'closed':>7s} {'capped':>7s} {'usable':>7s} {'mean len':>9s}")
    for path in paths:
        rows = [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]
        if not rows:
            continue
        n = len(rows)
        usable = [r for r in rows if r["correct"] and r["closed_think"] and r["finish_reason"] == "stop"]
        for r in usable:
            usable_by_problem[r["problem_id"]] = usable_by_problem.get(r["problem_id"], 0) + 1
        print(f"{path.name:40s} {n:4d} {sum(r['correct'] for r in rows) / n:6.1%} "
              f"{sum(r['closed_think'] for r in rows) / n:7.1%} "
              f"{sum(r['finish_reason'] == 'length' for r in rows) / n:7.1%} "
              f"{len(usable):7d} {sum(r['num_output_tokens'] for r in rows) / n:9.0f}")
    return usable_by_problem


# ---------------------------------------------------------------- main

def main(argv=None):
    a = parse_args(argv)
    import yaml
    from transformers import AutoConfig, AutoTokenizer

    problems_sha = sha256_file(a.problems)
    if a.expected_sha256 and problems_sha != a.expected_sha256:
        raise ValueError(f"{a.problems} sha256 {problems_sha} != expected {a.expected_sha256}")
    cfg = yaml.safe_load(a.config.read_text())
    bad = [s for s in a.seeds if s not in cfg["seeds"]]
    if bad:
        raise ValueError(f"Seeds {bad} not in the agreed seeds {cfg['seeds']}")
    if cfg["sampling"]["n"] != 1:
        raise ValueError("Expected n=1 in the config")

    model = cfg["model_id"]
    model_revision = getattr(AutoConfig.from_pretrained(model), "_commit_hash", None)
    tokenizer = AutoTokenizer.from_pretrained(model, revision=model_revision)
    think_close_id = tokenizer.convert_tokens_to_ids(THINK_CLOSE)
    if think_close_id is None or tokenizer.decode([think_close_id]) != THINK_CLOSE:
        raise ValueError(f"{THINK_CLOSE} is not a single token in this tokenizer")

    rows = load_problems(a.problems)
    if a.smoke:
        rows = rows[:5]
    prompts = build_prompts(rows, tokenizer, cfg)
    problem_ids = [r["unique_id"] for r in rows]
    max_tokens = 512 if a.smoke else cfg["sampling"]["max_new_tokens"]
    max_model_len = max(map(len, prompts)) + max_tokens
    out_dir = a.output_dir / "smoke" if a.smoke else a.output_dir

    # Plan every seed (and refuse bad resumes) before loading the GPU model.
    grade = make_grader()
    plans = []
    for seed in a.seeds:
        out = out_dir / f"bf16_traces_{a.split}_seed{seed}.jsonl"
        metadata = {
            "format_version": 1,
            "script_sha256": sha256_file(__file__),
            "config": cfg, "model": model, "model_revision": model_revision,
            "model_name": MODEL_NAME, "dtype": "bfloat16",
            "split": a.split, "seed": seed, "smoke": a.smoke,
            "problems_file": a.problems.name, "problems_sha256": problems_sha,
            "problem_ids": problem_ids, "prompt_tokens_sha256": digest(prompts),
            "think_close_token_id": think_close_id,
            "max_output_tokens": max_tokens, "max_model_len": max_model_len,
            "versions": pkg_versions(["vllm", "torch", "transformers", "math-verify"]),
        }
        done = prepare_output(out, metadata, a.resume)
        plans.append((seed, out, done))
    if all(len(done) == len(rows) for _, _, done in plans):
        print("All requested seeds already complete.")
        summarize([out for _, out, _ in plans])
        return

    import torch
    from vllm import LLM, SamplingParams
    if not torch.cuda.is_available() or torch.cuda.get_device_capability(0)[0] < 8:
        raise RuntimeError("Needs an Ampere-or-newer GPU (A100/L4/H100) for BF16")
    print(f"GPU: {torch.cuda.get_device_name(0)} | split={a.split} | problems={len(rows)} | "
          f"seeds={a.seeds} | max output={max_tokens} | context={max_model_len}", flush=True)
    engine_options = {"max_num_seqs": a.max_num_seqs} if a.max_num_seqs else {}
    llm = LLM(model=model, revision=model_revision, tokenizer=model,
              tokenizer_revision=model_revision, dtype="bfloat16", seed=a.seeds[0],
              max_model_len=max_model_len,
              gpu_memory_utilization=a.gpu_memory_utilization, **engine_options)

    by_id = {r["unique_id"]: (r, p) for r, p in zip(rows, prompts, strict=True)}
    for seed, out, done in plans:
        pending = [pid for pid in problem_ids if pid not in done]
        if not pending:
            print(f"seed {seed}: already complete ({out.name})", flush=True)
            continue
        params = SamplingParams(temperature=cfg["sampling"]["temperature"],
                                top_p=cfg["sampling"]["top_p"], n=1,
                                max_tokens=max_tokens, seed=seed)
        step = a.chunk_size or len(pending)
        started = time.perf_counter()
        with out.open("a", encoding="utf-8") as f:
            for start in range(0, len(pending), step):
                chunk = pending[start:start + step]
                responses = llm.generate(
                    [{"prompt_token_ids": by_id[pid][1]} for pid in chunk], params, use_tqdm=True)
                for pid, resp in zip(chunk, responses, strict=True):
                    row, prompt_ids = by_id[pid]
                    if list(resp.prompt_token_ids) != prompt_ids:
                        raise ValueError(f"vLLM changed the prompt tokens for {pid}")
                    ans = resp.outputs[0]
                    out_ids = [int(t) for t in ans.token_ids]
                    if not out_ids or ans.finish_reason not in {"stop", "length"}:
                        raise ValueError(f"Invalid completion for {pid}")
                    if ans.finish_reason == "length" and len(out_ids) != max_tokens:
                        raise ValueError(f"Output for {pid} was capped early; check the context limit")
                    pred, right = grade(row["answer"], ans.text)
                    f.write(json.dumps({
                        "problem_id": pid, "split": a.split, "seed": seed, "model_name": MODEL_NAME,
                        "prompt_token_ids": prompt_ids, "output_token_ids": out_ids,
                        "output_text": ans.text, "num_output_tokens": len(out_ids),
                        "finish_reason": ans.finish_reason,
                        "closed_think": think_close_id in out_ids,
                        "pred_answer": pred,
                        # grade.py rule: truncated outputs are wrong even with a box
                        "correct": right and ans.finish_reason == "stop",
                        "correct_if_boxed": right,
                    }, ensure_ascii=False) + "\n")
                f.flush()
                os.fsync(f.fileno())
                done.update(chunk)
                print(f"seed {seed}: saved {len(done)}/{len(rows)} | "
                      f"elapsed {time.perf_counter() - started:.0f}s", flush=True)

    usable = summarize([out for _, out, _ in plans])
    print(f"\nProblems with >=1 usable trace (correct, closed </think>, not capped): "
          f"{len(usable)}/{len(rows)}")


if __name__ == "__main__":
    main()
