"""Compare every graded model on MATH-500 with paired differences (the numbers behind Table 3).

Reads results/{model}_grades.jsonl (grade.py). The unit is the problem: its 3 seeds are averaged,
and the same 10,000 resamples of the 500 problems are used for every model, so differences are
paired. Intervals are percentile 95%. An output that hit the cap already has
num_output_tokens = 32768 and counts as wrong. The random draws are shown one by one and
averaged per problem ("random"). grade.py's summaries use their own resamples, so their interval
ends differ slightly from the ones printed here; the means are the same.

Prints:
  1. length, accuracy and cap rate per model
  2. paired differences of the stopping-guided and KL-guided models against every other model
  3. the share of the gap between GPTQ-W3 and BF16 that each model closes

CPU only.

Usage: python scripts/compare_models.py
"""
import json
import os

import numpy as np

RESULTS = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results")
MODELS = ["bf16", "gptq-w4", "gptq-w3",
          "mixed-kldown-3.25", "mixed-stop-3.25", "mixed-drk-3.25", "mixed-drlog-3.25", "mixed-hm-3.25", "mixed-last-3.25",
          "mixed-randdev0-3.25", "mixed-randdev1-3.25",
          "mixed-klfinal-3.25", "mixed-kl-3.25"]                 # the last two: earlier upgrade-scan KL
RANDOM = ["mixed-randdev0-3.25", "mixed-randdev1-3.25"]
FOCUS = ["mixed-stop-3.25", "mixed-kldown-3.25", "mixed-hm-3.25"]


def load(model):
    """{problem: [(tokens, correct, hit the cap) for each seed]}"""
    per = {}
    with open(os.path.join(RESULTS, f"{model}_grades.jsonl")) as f:
        for r in map(json.loads, f):
            per.setdefault(r["problem_id"], []).append(
                (r["num_output_tokens"], float(r["correct"]), float(r["finish_reason"] == "length")))
    assert all(len(v) == 3 for v in per.values()), f"{model}: not 3 seeds per problem"
    return per


def main():
    data = {m: load(m) for m in MODELS}
    problems = sorted(data["bf16"])
    assert len(problems) == 500 and all(sorted(data[m]) == problems for m in MODELS)
    # X[model]: one row per problem, columns length, accuracy, cap rate
    X = {m: np.array([np.mean(data[m][p], axis=0) for p in problems]) for m in MODELS}
    X["random"] = np.mean([X[m] for m in RANDOM], axis=0)
    rng = np.random.default_rng(0)
    boots = [rng.integers(0, 500, 500) for _ in range(10000)]

    def ci(v):
        draws = np.array([v[i].mean() for i in boots])
        return v.mean(), *np.percentile(draws, [2.5, 97.5])

    def line(label, values, sign=""):
        length, acc, cap = (ci(values[:, k]) for k in range(3))
        return (f"{label:22s}{length[0]:{sign}8.0f} [{length[1]:{sign}6.0f},{length[2]:{sign}6.0f}]"
                f"{acc[0] * 100:{sign}8.1f} [{acc[1] * 100:{sign}5.1f},{acc[2] * 100:{sign}5.1f}]"
                f"{cap[0] * 100:{sign}8.1f} [{cap[1] * 100:{sign}5.1f},{cap[2] * 100:{sign}5.1f}]")

    header = f"{'model':22s}{'length':>24s}{'accuracy %':>22s}{'hit the cap %':>22s}"
    print(f"500 problems x 3 seeds\n\n{header}")
    for m in X:
        print(line(m, X[m]))

    for a in FOCUS:
        print(f"\nPaired differences, {a} minus each model (length in tokens, the others in points)\n{header}")
        for m in X:
            if m != a:
                print(line(m, X[a] - X[m], sign="+"))

    print("\nShare of the GPTQ-W3 to BF16 gap closed (length; accuracy), with 95% intervals")
    gap_len = X["gptq-w3"][:, 0] - X["bf16"][:, 0]
    gap_acc = X["bf16"][:, 1] - X["gptq-w3"][:, 1]
    for m in X:
        if m in ("bf16", "gptq-w3"):
            continue
        out = []
        for closed, gap in ((X["gptq-w3"][:, 0] - X[m][:, 0], gap_len), (X[m][:, 1] - X["gptq-w3"][:, 1], gap_acc)):
            draws = np.array([closed[i].mean() / gap[i].mean() for i in boots])
            lo, hi = np.percentile(draws, [2.5, 97.5])
            out.append(f"{100 * closed.mean() / gap.mean():6.1f}% [{100 * lo:6.1f}, {100 * hi:6.1f}]")
        print(f"  {m:22s} length {out[0]}   accuracy {out[1]}")


if __name__ == "__main__":
    main()
