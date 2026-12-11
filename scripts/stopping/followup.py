"""Follow-up runs after overnight.py: arbitrary block sets, prompt sets, caps and a </think> logit bias.

Spec: a JSON list of runs, each
  {"name": str, "swap": [[layer, "attn"|"mlp"], ...] | "all" | [],   # blocks taken from W3
   "restore": [[layer, block], ...],      # optional: with swap "all", blocks kept BF16 (rescue)
   "prompts": "dsel" | "heldout", "cap": 1024|4096, "logit_bias": float (added to </think>)}
Outputs go to DRIVE_OUT/followup/NAME.jsonl (+ .done); summary in DRIVE_OUT/followup/summary.txt.
Usage: python followup.py SPEC.json DRIVE_OUT
"""
import json, os, subprocess, sys, time

sys.argv, spec_path, DRIVE_OUT = [sys.argv[0], sys.argv[2]], sys.argv[1], sys.argv[2]
import overnight as o  # reuses build(), the block definitions and the paths

OUT = os.path.join(DRIVE_OUT, "followup")
os.makedirs(OUT, exist_ok=True)
o.DRIVE_OUT = OUT
PROMPTS = {"dsel": f"{o.WORK}/prompts4096.jsonl", "heldout": f"{o.WORK}/prompts_heldout.jsonl"}
ALL = [(l, b) for l in range(o.N_LAYERS) for b in ("attn", "mlp")]


GROUPS = {n: [tuple(x) for x in b] for n, b in o.VARIANTS if n not in ("bf16", "w3")}
_top = {}


def top_group():
    """The group whose 1024-token closure is furthest below BF16's (boundaries before Final Answer)."""
    if "name" in _top:
        return _top["name"]
    def load(n):
        rows = {}
        for l in open(os.path.join(DRIVE_OUT, f"{n}.jsonl")):
            r = json.loads(l)
            if not r["after_final"]:
                rows[(r["problem_id"], r["seed"], r["boundary"])] = [s == 151649 and n_ <= 1024 for s, n_ in zip(r["stop_reason"], r["lengths"])]
        return rows
    base = load("bf16"); gaps = {}
    for g in GROUPS:
        if not os.path.exists(os.path.join(DRIVE_OUT, f"{g}.done")):
            continue
        rows = load(g); ks = [k for k in rows if k in base]
        rate = lambda d: sum(sum(d[k]) for k in ks) / sum(len(d[k]) for k in ks)
        gaps[g] = 100 * (rate(rows) - rate(base))
    _top["name"] = min(gaps, key=gaps.get)
    o.log("group gaps vs BF16 @1024: " + ", ".join(f"{g} {v:+.1f}" for g, v in gaps.items()) + f" -> top: {_top['name']}")
    return _top["name"]


def blocks_of(run):
    sw, rs = run.get("swap"), run.get("restore", [])
    swap = ALL if sw == "all" else GROUPS[top_group()] if sw == "top" else [tuple(x) for x in sw or []]
    keep = set(GROUPS[top_group()]) if rs == "top" else {tuple(x) for x in rs}
    return [x for x in swap if x not in keep]


def main():
    spec = json.load(open(spec_path))
    if any(r["prompts"] == "heldout" for r in spec) and not os.path.exists(PROMPTS["heldout"]):
        src = "/content/drive/MyDrive/10723_GenAI/outputs/boundaries_final/heldout.jsonl"
        subprocess.run([o.PY, os.path.join(o.HERE, "make_heldout_prompts.py"), src, o.BF16, PROMPTS["heldout"]], check=True)
    o.log(f"followup start: {[r['name'] for r in spec]}")
    for run in spec:
        name = run["name"]
        if os.path.exists(os.path.join(OUT, f"{name}.done")):
            o.log(f"{name}: already done, skipping"); continue
        blocks = blocks_of(run)
        t0 = time.time()
        ckpt = o.BF16 if not blocks else o.build(name, blocks)
        r = subprocess.run([o.PY, os.path.join(o.HERE, "followup_sample.py"), "--model", ckpt, "--name", name,
                            "--prompts", PROMPTS[run["prompts"]], "--drive_out", OUT,
                            "--cap", str(run["cap"]), "--logit_bias", str(run.get("logit_bias", 0.0))])
        if ckpt != o.BF16:
            subprocess.run(["rm", "-rf", ckpt])
        o.log(f"{name}: {'FAILED' if r.returncode else 'finished'} in {(time.time() - t0) / 60:.1f} min")
        subprocess.run([o.PY, os.path.join(o.HERE, "summarize4096.py"), OUT])
    o.log("FOLLOWUP DONE")


if __name__ == "__main__":
    main()
