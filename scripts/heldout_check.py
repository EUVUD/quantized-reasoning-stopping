"""Does the block ranking found on D_sel hold on the held-out problems?

Reads the two modscan.py outputs and reports, for KL and the three forms of dR:
  - Spearman rho between the 56 blocks' values on D_sel and on held-out, with a bootstrap 95%
    interval (problems resampled in both sets). Resampling adds noise to both rankings, so the
    interval sits low and can miss the point estimate: quote the estimate, and read the interval
    as a conservative guide.
  - how many of the top 10 blocks the two sets share
  - the change for the whole W3 model on each set
And for each built mixed model: its blocks' summed held-out value as a share of the sum over all
56 blocks. Single-block values can be negative, so a share can pass 100% or be negative; it is
only readable where most values have one sign (KL, dR).

CPU only.

Usage:
  python scripts/heldout_check.py --dsel SCAN.jsonl --heldout SCAN.jsonl [--checkpoints DIR]
  --checkpoints: folder holding mixed-*/allocation.json (written by build_mixed.py)
"""
import argparse
import glob
import json
import os

import numpy as np

from modscan import MEASURES, per_problem_values

N_BOOT = 200


def spearman(a, b):
    rank = lambda v: np.argsort(np.argsort(v))
    return float(np.corrcoef(rank(a), rank(b))[0, 1])


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--dsel", required=True)
    ap.add_argument("--heldout", required=True)
    ap.add_argument("--checkpoints")
    args = ap.parse_args()

    scans = {"dsel": per_problem_values(args.dsel), "heldout": per_problem_values(args.heldout)}
    blocks = sorted(b for b in scans["dsel"] if b != "all")
    assert blocks == sorted(b for b in scans["heldout"] if b != "all") and len(blocks) == 56
    n = {s: len(scans[s]["all"]["KL"]) for s in scans}
    rng = np.random.default_rng(0)
    draws = {s: rng.integers(0, n[s], (500, n[s])) for s in scans}          # resampled problem indices
    print(f"problems: D_sel {n['dsel']}, held-out {n['heldout']}")

    for m in MEASURES:
        value = {s: np.array([scans[s][b][m].mean() for b in blocks]) for s in scans}
        resample = lambda s, d: np.array([scans[s][b][m][d].mean() for b in blocks])
        boot = [spearman(resample("dsel", d1), resample("heldout", d2))
                for d1, d2 in zip(draws["dsel"][:N_BOOT], draws["heldout"][:N_BOOT])]
        lo, hi = np.percentile(boot, [2.5, 97.5])
        top = {s: set(np.argsort(-value[s])[:10]) for s in scans}
        whole = []
        for s, label in (("dsel", "D_sel"), ("heldout", "held-out")):
            w = scans[s]["all"][m]
            wlo, whi = np.percentile(w[draws[s]].mean(1), [2.5, 97.5])
            whole.append(f"{label} {w.mean():+.4f} [{wlo:+.4f}, {whi:+.4f}]")
        print(f"{m:7s} Spearman {spearman(value['dsel'], value['heldout']):+.3f} [{lo:+.3f}, {hi:+.3f}]; "
              f"top-10 shared {len(top['dsel'] & top['heldout'])}/10; whole W3: {', '.join(whole)}")

    if args.checkpoints:
        print("\nHeld-out value carried by each built model's blocks, as a share of all 56 blocks:")
        total = {m: sum(scans["heldout"][b][m].mean() for b in blocks) for m in MEASURES}
        for path in sorted(glob.glob(os.path.join(args.checkpoints, "mixed-*", "allocation.json"))):
            upgraded = [tuple(x) for x in json.load(open(path))["upgraded"]]
            shares = "  ".join(f"{m} {100 * sum(scans['heldout'][b][m].mean() for b in upgraded) / total[m]:6.1f}%"
                               for m in MEASURES)
            print(f"  {os.path.basename(os.path.dirname(path)):22s} {len(upgraded):2d} blocks  {shares}")


if __name__ == "__main__":
    main()
