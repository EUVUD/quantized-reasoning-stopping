#!/usr/bin/env python3
"""Create shared GPTQ calibration from BF16-generated NuminaMath continuations.

Run from the repository root using its .venv. Final JSONL is compatible with
scripts/quantize_gptq.py. Keep the .work.json and .progress.jsonl files to resume.

Construction choice (record in the report): take the first 2048 tokens of the
chat-formatted question + generated continuation. Reject shorter sequences;
never pad/repeat tokens or use dataset reference solutions. This selects for
longer traces. Prompts are limited to half the sequence length. Generation is
capped at 2048 NEW tokens because only the first 2048 combined tokens are used.
This is a calibration construction choice, not the evaluation generation cap.
"""

import argparse
import hashlib
import json
import os
from pathlib import Path
import time
import unicodedata


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True,
                                   ensure_ascii=False).encode()).hexdigest()


def problem_key(text):
    return digest(" ".join(unicodedata.normalize("NFKC", text).split()))


def atomic_json(path, value):
    tmp = path.with_name(path.name + ".tmp")
    with tmp.open("w", encoding="utf-8") as f:
        json.dump(value, f, ensure_ascii=False, indent=2)
        f.write("\n")
        f.flush()
        os.fsync(f.fileno())
    tmp.replace(path)


def append_record(path, value):
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(value, ensure_ascii=False) + "\n")
        f.flush()
        os.fsync(f.fileno())


def read_progress(path, candidates, seq_len):
    """Repair only a torn last line; fail on complete malformed/duplicate rows."""
    result = {}
    if not path.exists():
        return result
    with path.open("rb+") as f:
        while True:
            start = f.tell()
            line = f.readline()
            if not line:
                break
            if not line.endswith(b"\n"):
                backup = path.with_name(path.name + f".torn-{time.time_ns()}")
                backup.write_bytes(line)
                f.truncate(start)
                f.flush()
                os.fsync(f.fileno())
                break
            row = json.loads(line)
            i = row["candidate_index"]
            if type(i) is not int or not 0 <= i < len(candidates) or i in result:
                raise ValueError("Invalid or duplicate candidate in progress file")
            if row["problem_sha256"] != candidates[i]["problem_sha256"]:
                raise ValueError("Progress file does not match candidate manifest")
            ids = row["input_ids"]
            if (not isinstance(ids, list) or len(ids) > seq_len or
                    any(type(t) is not int or t < 0 for t in ids)):
                raise ValueError("Invalid calibration token IDs")
            if row["accepted"] != (len(ids) == seq_len):
                raise ValueError("Invalid acceptance flag")
            result[i] = row
    return result


def final_rows(progress, count):
    # Completion order must not decide which examples enter calibration.
    return [progress[i] for i in sorted(progress) if progress[i]["accepted"]][:count]


def save_final(output, rows, manifest):
    count, length = manifest["identity"]["count"], manifest["identity"]["seq_len"]
    if len(rows) != count or any(len(r["input_ids"]) != length for r in rows):
        raise ValueError("Incomplete calibration: refusing to publish final file")
    tmp = output.with_name(output.name + ".tmp")
    with tmp.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
        f.flush()
        os.fsync(f.fileno())
    checksum = hashlib.sha256(tmp.read_bytes()).hexdigest()
    metadata = {k: v for k, v in manifest.items() if k != "candidates"}
    metadata.update(sha256=checksum, selected_indices=[r["candidate_index"] for r in rows])
    atomic_json(output.with_suffix(".meta.json"), metadata)
    tmp.replace(output)
    print(f"READY: {output}\nRows: {count}; tokens per row: {length}\nSHA256: {checksum}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path(os.environ.get("SHARED_DIR", ".")) / "data/calib_gptq.jsonl")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--smoke", action="store_true", help="Only 2 samples, in a separate smoke/ directory")
    parser.add_argument("--max-candidates", type=int, default=2048)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.85)
    parser.add_argument("--max-num-seqs", type=int, default=None)
    args = parser.parse_args()

    import yaml
    from huggingface_hub import HfApi
    from datasets import load_dataset
    from transformers import AutoTokenizer

    gen = yaml.safe_load(Path("configs/generation.yaml").read_text())
    quant = yaml.safe_load(Path("configs/quantization.yaml").read_text())
    calib = quant["gptq-w4"]["calibration"]
    other = quant["gptq-w3"]["calibration"]
    for key in ("file", "num_samples", "seq_len"):
        if calib[key] != other[key]:
            raise ValueError(f"GPTQ3/4 calibration disagrees: {key}")
    count = 2 if args.smoke else int(calib["num_samples"])
    seq_len = int(calib["seq_len"])
    if args.max_candidates < count or args.seed < 0 or seq_len < 2:
        raise ValueError("Invalid candidate count, sequence length, or seed")
    output = args.output.resolve()
    if args.smoke:
        output = output.parent / "smoke" / output.name
    output.parent.mkdir(parents=True, exist_ok=True)
    work = output.with_suffix(".work.json")
    progress_path = output.with_suffix(".progress.jsonl")
    identity = dict(schema_version=1, model=gen["model_id"], dataset=calib["source"],
                    eval_dataset=gen["dataset"], prompt=gen["prompt"], count=count,
                    seq_len=seq_len, seed=args.seed, max_candidates=args.max_candidates,
                    temperature=gen["sampling"]["temperature"], top_p=gen["sampling"]["top_p"],
                    construction="chat prompt + BF16 continuation; first seq_len tokens; reject short",
                    max_prompt_tokens=seq_len // 2, max_new_tokens=seq_len,
                    shuffle_buffer=10000, request_seed="seed + candidate_index")
    if work.exists():
        if not args.resume:
            raise ValueError("Run exists; pass --resume or use a different --output")
        manifest = json.loads(work.read_text())
        if manifest["identity"] != identity:
            raise ValueError("Calibration settings changed; use a different --output")
    else:
        if output.exists() or progress_path.exists():
            raise ValueError("Existing data without its work manifest; restore the manifest or use another output")
        api = HfApi()
        model_info = api.model_info(gen["model_id"])
        dataset_info = api.dataset_info(calib["source"])
        eval_info = api.dataset_info(gen["dataset"])
        tokenizer = AutoTokenizer.from_pretrained(gen["model_id"], revision=model_info.sha)
        excluded = {problem_key(r["problem"]) for r in load_dataset(
            gen["dataset"], revision=eval_info.sha, split="test")}
        stream = load_dataset(dataset_info.id, revision=dataset_info.sha,
                              split="train", streaming=True).shuffle(seed=args.seed, buffer_size=10000)
        candidates, seen = [], set()
        print("Selecting NuminaMath candidates (no reference solutions used)...", flush=True)
        for row in stream:
            question = row.get("problem")
            if not isinstance(question, str) or not question.strip():
                continue
            key = problem_key(question)
            if key in excluded or key in seen:
                continue
            seen.add(key)
            user = question + "\n\n" + gen["prompt"]["instruction"]
            messages = []
            if gen["prompt"].get("system_prompt"):
                messages.append({"role": "system", "content": gen["prompt"]["system_prompt"]})
            messages.append({"role": "user", "content": user})
            ids = (tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=True)
                   if gen["prompt"]["use_chat_template"] else tokenizer(user, add_special_tokens=False)["input_ids"])
            if not 0 < len(ids) <= seq_len // 2:
                continue
            candidates.append(dict(problem_sha256=key, problem=question,
                                   source=row.get("source"), prompt_token_ids=ids))
            if len(candidates) >= args.max_candidates:
                break
        if len(candidates) < count:
            raise ValueError("Not enough eligible NuminaMath questions")
        manifest = dict(identity=identity, model_revision=model_info.sha,
                        dataset_id=dataset_info.id, dataset_revision=dataset_info.sha,
                        eval_revision=eval_info.sha, candidates=candidates,
                        candidates_sha256=digest(candidates),
                        exclusion="Exact NFKC/whitespace-normalized MATH-500 problem matches only")
        atomic_json(work, manifest)

    candidates = manifest["candidates"]
    if digest(candidates) != manifest["candidates_sha256"]:
        raise ValueError("Candidate manifest checksum mismatch")
    progress = read_progress(progress_path, candidates, seq_len)
    if output.exists():
        meta = json.loads(output.with_suffix(".meta.json").read_text())
        if hashlib.sha256(output.read_bytes()).hexdigest() != meta["sha256"]:
            raise ValueError("Final file checksum mismatch")
        print(f"Already complete: {output}")
        return

    import torch
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("A BF16-capable CUDA GPU is required (e.g. Colab A100 or L4)")
    from vllm import LLM, SamplingParams
    from vllm.sampling_params import RequestOutputKind
    llm = None
    # Fixed candidate windows keep selection independent of finish order or resume.
    window_size = 4 if args.smoke else 64
    for start in range(0, len(candidates), window_size):
        window = list(range(start, min(start + window_size, len(candidates))))
        pending = [i for i in window if i not in progress]
        if pending:
            if llm is None:
                kwargs = dict(model=identity["model"], revision=manifest["model_revision"],
                              tokenizer_revision=manifest["model_revision"], dtype="bfloat16",
                              max_model_len=seq_len + seq_len // 2, seed=args.seed,
                              gpu_memory_utilization=args.gpu_memory_utilization)
                if args.max_num_seqs is not None:
                    kwargs["max_num_seqs"] = args.max_num_seqs
                llm = LLM(**kwargs)
            engine = llm.llm_engine
            outstanding = set(pending)
            for i in pending:
                params = SamplingParams(temperature=identity["temperature"], top_p=identity["top_p"],
                                        max_tokens=seq_len, n=1, seed=args.seed + i,
                                        output_kind=RequestOutputKind.FINAL_ONLY)
                engine.add_request(str(i), {"prompt_token_ids": candidates[i]["prompt_token_ids"]}, params)
            while engine.has_unfinished_requests():
                for response in engine.step():
                    if not response.finished:
                        continue
                    i = int(response.request_id)
                    if i not in outstanding or len(response.outputs) != 1:
                        raise ValueError("Unexpected engine response")
                    answer = response.outputs[0]
                    if answer.finish_reason not in ("stop", "length"):
                        raise ValueError(f"Generation failed: {answer.finish_reason}")
                    prompt_ids = candidates[i]["prompt_token_ids"]
                    ids = (prompt_ids + list(answer.token_ids))[:seq_len]
                    record = dict(candidate_index=i, problem_sha256=candidates[i]["problem_sha256"],
                                  input_ids=ids, accepted=len(ids) == seq_len,
                                  prompt_tokens=len(prompt_ids), generated_tokens=len(answer.token_ids),
                                  finish_reason=answer.finish_reason)
                    append_record(progress_path, record)
                    progress[i] = record
                    outstanding.remove(i)
            if outstanding:
                raise RuntimeError("Engine ended without completing all requests; rerun --resume")
        # All candidates up to this boundary have now finished.
        selected = final_rows({i: progress[i] for i in range(window[-1] + 1)}, count)
        print(f"Candidates completed: {window[-1]+1}; accepted: {len(selected)}/{count}", flush=True)
        if len(selected) == count:
            save_final(output, selected, manifest)
            return
    raise RuntimeError("Candidate pool exhausted before enough long traces; keep work files for diagnosis")


if __name__ == "__main__":
    main()
