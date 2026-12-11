"""Compact copies of the answer-point sampling outputs for the repo (token IDs dropped).

The full outputs (with every continuation's token IDs, ~10-23 MB per run) stay in Drive under
outputs/proxy4096/ and outputs/proxy4096/followup/. This keeps, per boundary: the boundary key,
after_final, the 8 continuation lengths (counting </think>), stop reasons and finish reasons, which
is everything summarize4096.py and compare.py read.

Usage: python export_compact.py SRC_DIR [SRC_DIR ...] OUT_DIR
"""
import glob, json, os, sys

*srcs, out = sys.argv[1:]
os.makedirs(out, exist_ok=True)
DROP = {"token_ids", "prompt_token_ids"}
for d in srcs:
    for f in sorted(glob.glob(os.path.join(d, "*.jsonl"))):
        with open(f) as fh:
            first = fh.readline()
        if not first.strip() or "stop_reason" not in json.loads(first):
            continue  # not a sampling output (e.g. the copy of David's KL scan)
        n = 0
        dst = os.path.join(out, os.path.basename(f))
        with open(f) as fi, open(dst, "w") as fo:
            for line in fi:
                r = json.loads(line)
                fo.write(json.dumps({k: v for k, v in r.items() if k not in DROP}) + "\n")
                n += 1
        print(f"{os.path.basename(f):22s} {n:4d} boundaries -> {dst} ({os.path.getsize(dst) // 1024} KB)")
