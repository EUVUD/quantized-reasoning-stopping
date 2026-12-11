"""D_sel prompts for the answer-point sampling runs (Table 2, 4K closure gap).

Takes the 344 boundaries Tony's proxy validation sampled (his scores.jsonl from proxy_validation.py,
b38f929: up to 4 boundaries per trace from the original d_sel boundaries file) and keeps the fields
the samplers need. 24 of them already contain "**Final Answer**" (after_final=true); the analyses
drop those, leaving 320.

Usage: python make_dsel_prompts.py TONY_SCORES.jsonl OUT.jsonl
"""
import json, sys

KEEP = ["problem_id", "seed", "boundary", "position", "after_final", "prompt_token_ids"]
src, out = sys.argv[1:3]
n = 0
with open(out, "w") as f:
    for line in open(src):
        r = json.loads(line)
        f.write(json.dumps({k: r[k] for k in KEEP}) + "\n")
        n += 1
print(f"{n} boundaries -> {out}")
