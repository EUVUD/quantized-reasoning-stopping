"""Follow-up sampler: like sample4096.py, with --cap and an optional --logit_bias on </think>.

Same settings as Tony's proxy_validation.py (b38f929) except max_tokens=4096 and seed=1:
vLLM 0.19.0, temperature 0.6, top_p 0.95, n=8, stop at </think>, prompts passed as token IDs.
One output row per boundary: closures, lengths (incl. </think>), finish/stop reasons, token_ids.
Resumable: boundaries already in the Drive output are skipped.

Usage: python sample4096.py --model DIR --name NAME --prompts FILE --drive_out DIR
"""
import argparse, json, os, shutil, time

THINK = 151649
CAP = 4096
SEED = 1
CHUNK = 86

ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True)
ap.add_argument("--name", required=True)
ap.add_argument("--prompts", required=True)
ap.add_argument("--drive_out", required=True)
ap.add_argument("--cap", type=int, required=True)
ap.add_argument("--logit_bias", type=float, default=0.0)
a = ap.parse_args()
CAP = a.cap

rows = [json.loads(l) for l in open(a.prompts)]
key = lambda r: (r["problem_id"], r["seed"], r["boundary"])


drive_file = os.path.join(a.drive_out, f"{a.name}.jsonl")
local_file = f"/content/work/out/followup_{a.name}.jsonl"
os.makedirs(os.path.dirname(local_file), exist_ok=True)
done = set()
if os.path.exists(drive_file):
    shutil.copy(drive_file, local_file)
    for l in open(local_file):
        try:
            done.add(key(json.loads(l)))
        except Exception:
            pass
todo = [r for r in rows if key(r) not in done]
print(f"[{a.name}] {len(done)} boundaries already done, {len(todo)} to go", flush=True)
if todo:
    from vllm import LLM, SamplingParams
    from vllm.inputs import TokensPrompt
    maxlen = max(len(r["prompt_token_ids"]) for r in rows) + CAP
    llm = LLM(model=a.model, tokenizer=a.model, seed=SEED, dtype="bfloat16",
              gpu_memory_utilization=0.85, max_model_len=maxlen)
    sp = SamplingParams(n=8, temperature=0.6, top_p=0.95, max_tokens=CAP, stop_token_ids=[THINK],
                        logit_bias={THINK: a.logit_bias} if a.logit_bias else None)
    t0 = time.time()
    for i in range(0, len(todo), CHUNK):
        chunk = todo[i:i + CHUNK]
        outs = llm.generate([TokensPrompt(prompt_token_ids=r["prompt_token_ids"]) for r in chunk], sp)
        with open(local_file, "a") as f:
            for r, o in zip(chunk, outs, strict=True):
                cs = o.outputs
                f.write(json.dumps({
                    "problem_id": r["problem_id"], "seed": r["seed"], "boundary": r["boundary"],
                    "after_final": r["after_final"], "model": a.name, "cap": CAP, "logit_bias": a.logit_bias, "sample_seed": SEED,
                    "closures": sum(c.stop_reason == THINK for c in cs), "n": len(cs),
                    "lengths": [len(c.token_ids) for c in cs],
                    "finish_reason": [c.finish_reason for c in cs],
                    "stop_reason": [c.stop_reason for c in cs],
                    "token_ids": [list(c.token_ids) for c in cs],
                }) + "\n")
        shutil.copy(local_file, drive_file + ".tmp")
        os.replace(drive_file + ".tmp", drive_file)
        print(f"[{a.name}] {len(done) + i + len(chunk)}/{len(rows)} boundaries, "
              f"{(time.time() - t0) / 60:.1f} min", flush=True)
open(os.path.join(a.drive_out, f"{a.name}.done"), "w").write(time.strftime("%Y-%m-%dT%H:%M:%S"))
print(f"[{a.name}] DONE", flush=True)
