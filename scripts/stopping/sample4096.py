"""Sample continuations from one model at Tony's boundaries, cap 4096, saving token IDs.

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
a = ap.parse_args()

rows = [json.loads(l) for l in open(a.prompts)]
key = lambda r: (r["problem_id"], r["seed"], r["boundary"])


def decide_cap():
    """Variants (not bf16/w3) get cap 4096 only if the baseline gap widens past 1024.

    widening = gap(W3-BF16)@4096 - gap@1024, boundaries before **Final Answer**, in points.
    4096 if widening <= -2 points or its 95% CI (bootstrap over problems) is entirely below 0;
    otherwise 1024. A file cap_override.txt in the Drive folder containing 1024 or 4096 wins.
    """
    import random
    ov = os.path.join(a.drive_out, "cap_override.txt")
    if os.path.exists(ov):
        return int(open(ov).read().strip()), "override file"
    base = {}
    for m in ("bf16", "w3"):
        base[m] = {}
        for l in open(os.path.join(a.drive_out, f"{m}.jsonl")):
            r = json.loads(l)
            if not r["after_final"]:
                base[m][key(r)] = [(s == THINK, n) for s, n in zip(r["stop_reason"], r["lengths"])]
    keys = sorted(set(base["bf16"]) & set(base["w3"]))
    def gap(ks, c):
        rt = lambda m: sum(cl and n <= c for k in ks for cl, n in base[m][k]) / sum(len(base[m][k]) for k in ks)
        return 100 * (rt("w3") - rt("bf16"))
    wid = lambda ks: gap(ks, 4096) - gap(ks, 1024)
    by = {}
    for k in keys:
        by.setdefault(k[0], []).append(k)
    probs = sorted(by); rng = random.Random(0); vals = []
    for _ in range(1000):
        vals.append(wid([k for p in (rng.choice(probs) for _ in probs) for k in by[p]]))
    vals.sort()
    w, lo, hi = wid(keys), vals[25], vals[974]
    cap = 4096 if (w <= -2 or hi < 0) else 1024
    why = (f"gap@1024 {gap(keys, 1024):+.1f}, gap@4096 {gap(keys, 4096):+.1f}, "
           f"widening {w:+.1f} [{lo:+.1f}, {hi:+.1f}] points")
    return cap, why


if a.name not in ("bf16", "w3"):
    CAP, why = decide_cap()
    msg = f"[{a.name}] cap {CAP} ({why})"
    print(msg, flush=True)
    with open(os.path.join(a.drive_out, "cap_decision.txt"), "a") as f:
        f.write(msg + "\n")
drive_file = os.path.join(a.drive_out, f"{a.name}.jsonl")
local_file = f"/content/work/out/{a.name}.jsonl"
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
    sp = SamplingParams(n=8, temperature=0.6, top_p=0.95, max_tokens=CAP, stop_token_ids=[THINK])
    t0 = time.time()
    for i in range(0, len(todo), CHUNK):
        chunk = todo[i:i + CHUNK]
        outs = llm.generate([TokensPrompt(prompt_token_ids=r["prompt_token_ids"]) for r in chunk], sp)
        with open(local_file, "a") as f:
            for r, o in zip(chunk, outs, strict=True):
                cs = o.outputs
                f.write(json.dumps({
                    "problem_id": r["problem_id"], "seed": r["seed"], "boundary": r["boundary"],
                    "after_final": r["after_final"], "model": a.name, "cap": CAP, "sample_seed": SEED,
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
