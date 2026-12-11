"""Held-out boundaries for replication, in the same format as prompts4096.jsonl.

From the held-out boundaries file (rule "final"; input_ids = prompt + BF16 thinking, positions =
sentence ends from the answer sentence on): one trace per problem (lowest seed), two boundaries
per trace: the first answer position and one later position drawn at random (seed 0).
after_final = the text up to the boundary already contains "**Final Answer**" (checked by decoding).

Usage: python make_heldout_prompts.py BOUNDARIES.jsonl TOKENIZER_DIR OUT.jsonl
"""
import json, random, sys

from transformers import AutoTokenizer

src, tok_dir, out = sys.argv[1:4]
tok = AutoTokenizer.from_pretrained(tok_dir)
rng = random.Random(0)
best = {}
for r in map(json.loads, open(src)):
    if r["positions"] and (r["problem_id"] not in best or r["seed"] < best[r["problem_id"]]["seed"]):
        best[r["problem_id"]] = r
n = 0
with open(out, "w") as f:
    for pid in sorted(best):
        r = best[pid]
        pos = r["positions"]
        picks = [0] + ([rng.randrange(1, len(pos))] if len(pos) > 1 else [])
        for bi in picks:
            ids = r["input_ids"][: pos[bi] + 1]
            text = tok.decode(ids)
            f.write(json.dumps({"problem_id": pid, "seed": r["seed"], "boundary": bi, "position": pos[bi],
                                "after_final": "**Final Answer**" in text, "prompt_token_ids": ids}) + "\n")
            n += 1
print(f"{n} held-out boundaries from {len(best)} problems -> {out}")
