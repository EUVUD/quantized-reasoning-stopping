"""Grade MATH-500 (or another problem set's) generations and summarize each model with bootstrap 95% CIs.

Usage: python scripts/grade.py [--outputs DIR] [--models NAME ...] [--seeds N ...] [--smoke]
       python scripts/grade.py --problems FILE [--outputs DIR] [--models NAME ...] [--seeds N ...]
       python scripts/grade.py --self-test

Reads OUTPUTS/{model}_seed{seed}.jsonl and its .meta.json for every model and seed in
configs/generation.yaml. OUTPUTS defaults to $SHARED_DIR/outputs, else repo/outputs,
where generate.py writes them. Rows are matched by problem_id, not by line, because
generate.py saves each response when it finishes. A run is refused unless its
.meta.json stores the same model_id, dataset, prompt and sampling as
configs/generation.yaml (the grading block is left out: runs made before the
truncation rule was added store the older one).

Rules (configs/generation.yaml, grading):
  - the answer is the last complete \\boxed{} in output_text (check_quantized.last_boxed)
  - no complete \\boxed{}: wrong
  - truncated (finish_reason "length"): wrong, even with a \\boxed{}       -> "correct"
  - also reported: truncated outputs graded by their last \\boxed{}        -> "correct_if_boxed"
  - equivalence: math_verify.verify(gold, answer), both parsed from \\boxed{...}
  - length: num_output_tokens (32768 for a truncated output)

Writes, for each model:
  results/{model}_grades.jsonl   one row per output, with the gold answer for hand checks
  results/{model}_summary.json   accuracy both ways, mean length and truncation rate,
                                 each with a bootstrap 95% CI, plus accuracy per seed
With --seeds set to only some of the seeds, both files go to results/test/ instead, so a
partial run is never mistaken for the real one.
Bootstrap: average each problem over its seeds, resample the problems with replacement
10,000 times (numpy seed 0; the same resamples for every model), and take the 2.5th and
97.5th percentiles. A problem's seeds stay together because they are correlated.

--smoke grades generate.py --smoke files (OUTPUTS/smoke: first 5 problems, 512-token
cap) into results/smoke/, to test the plumbing. --self-test needs no outputs: it checks
answer extraction, math-verify on known pairs, every gold answer against itself, and a
synthetic run whose summary is known in advance.

--problems FILE grades another problem set with MATH-500's fields, such as D_sel or the
held-out set from make_problem_sets.py. Gold answers and problem ids come from FILE; runs
are read from OUTPUTS/{FILE's name}/ (e.g. outputs/d_sel/) and written to
results/{FILE's name}/. The stored dataset is not compared there, since it may name
MATH-500 or the problem file; the problem ids must still equal FILE's exactly. Any subset
of seeds is written in place: these sets have no agreed seed count to be partial against.
"""
import argparse
import json
import os
import tempfile
from importlib.metadata import version
from pathlib import Path

import numpy as np
import yaml
from datasets import load_dataset
from math_verify import parse, verify

from check_quantized import last_boxed  # one definition of "the answer" for checks and grading

REPO = Path(__file__).resolve().parents[1]
FIELDS = {"problem_id", "model_name", "seed", "output_text", "num_output_tokens", "finish_reason"}
GENERATION_KEYS = ("model_id", "dataset", "prompt", "sampling")  # must match configs/generation.yaml
PROBLEM_SET_KEYS = ("model_id", "prompt", "sampling")  # --problems: the stored dataset is not compared
N_BOOT, BOOT_SEED, SMOKE_PROBLEMS, SMOKE_CAP = 10_000, 0, 5, 512


def load_gold(cfg):
    """{problem_id: reference answer} for MATH-500, in dataset order."""
    data = load_dataset(cfg["dataset"].split()[0], split="test")
    return {row["unique_id"]: row["answer"] for row in data}


def load_problems(path):
    """{problem_id: reference answer} from a problem file with MATH-500's fields, in file order."""
    gold = {}
    for n, line in enumerate(Path(path).open(encoding="utf-8"), 1):
        row = json.loads(line)
        if row["unique_id"] in gold:
            raise SystemExit(f"{path} line {n}: duplicate problem {row['unique_id']}")
        gold[row["unique_id"]] = row["answer"]
    return gold


def as_boxed(answer):
    """Parse an answer string the way math-verify reads a final \\boxed{} answer."""
    return parse("\\boxed{" + answer + "}")


def read_run(path, model, seed, problem_ids, cap, smoke, cfg, keys=GENERATION_KEYS):
    """Return the rows of one model/seed file keyed by problem_id, after checking every field."""
    meta_path = path.with_suffix(".meta.json")
    if not path.exists() or not meta_path.exists():
        raise SystemExit(f"Missing {path} or its .meta.json")
    meta = json.loads(meta_path.read_text())
    expected = set(problem_ids)
    wrong = []
    if meta["smoke"] != smoke:
        wrong.append(f"smoke={meta['smoke']}")
    if meta["max_output_tokens"] != cap:
        wrong.append(f"output cap {meta['max_output_tokens']}, expected {cap}")
    if meta["model_name"] != model or meta["seed"] != seed:
        wrong.append(f"metadata is for {meta['model_name']} seed {meta['seed']}")
    if set(meta["problem_ids"]) != expected:
        wrong.append(f"{len(meta['problem_ids'])} problem ids, expected the {len(expected)} ids being graded")
    stored = meta.get("config", {})
    wrong += [f"config {key!r} differs from configs/generation.yaml"
              for key in keys if stored.get(key) != cfg[key]]
    if wrong:
        raise SystemExit(f"{meta_path}: " + "; ".join(wrong))

    rows = {}
    for n, line in enumerate(path.open(encoding="utf-8"), 1):
        where = f"{path.name} line {n}"
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            raise SystemExit(f"{where}: not valid JSON (an interrupted run? finish it with generate.py --resume)")
        if set(row) != FIELDS:
            raise SystemExit(f"{where}: fields {sorted(row)}, expected {sorted(FIELDS)}")
        pid, count, reason = row["problem_id"], row["num_output_tokens"], row["finish_reason"]
        if pid not in expected or pid in rows:
            raise SystemExit(f"{where}: unknown or duplicate problem {pid}")
        if row["model_name"] != model or row["seed"] != seed:
            raise SystemExit(f"{where}: row is for {row['model_name']} seed {row['seed']}")
        if reason not in ("stop", "length") or not 0 < count <= cap or (reason == "length" and count != cap):
            raise SystemExit(f"{where}: finish_reason {reason!r} with {count} tokens (cap {cap})")
        rows[pid] = row
    if len(rows) != len(expected):
        raise SystemExit(f"{path.name}: {len(rows)} of {len(expected)} problems; finish it with generate.py --resume")
    return rows


def grade_output(row, gold_answer, gold_parsed):
    """Grade one output both ways: truncated counts as wrong, and graded by its last box."""
    box = last_boxed(row["output_text"])
    right = box is not None and bool(verify(gold_parsed, as_boxed(box)))
    return {"problem_id": row["problem_id"], "seed": row["seed"], "finish_reason": row["finish_reason"],
            "num_output_tokens": row["num_output_tokens"], "gold": gold_answer, "boxed": box,
            "correct": right and row["finish_reason"] == "stop", "correct_if_boxed": right}


def summarize(model, grades, problem_ids, seeds):
    """Means with bootstrap 95% CIs over problems, each problem averaged over its seeds."""
    at = {pid: i for i, pid in enumerate(problem_ids)}
    table = {k: np.zeros((len(problem_ids), len(seeds)))
             for k in ("correct", "correct_if_boxed", "num_output_tokens", "truncated")}
    for g in grades:
        i, s = at[g["problem_id"]], seeds.index(g["seed"])
        table["correct"][i, s] = g["correct"]
        table["correct_if_boxed"][i, s] = g["correct_if_boxed"]
        table["num_output_tokens"][i, s] = g["num_output_tokens"]
        table["truncated"][i, s] = g["finish_reason"] == "length"
    resamples = np.random.default_rng(BOOT_SEED).integers(0, len(problem_ids), (N_BOOT, len(problem_ids)))

    def stat(values):
        per_problem = values.mean(axis=1)
        low, high = np.percentile(per_problem[resamples].mean(axis=1), [2.5, 97.5])
        return {"mean": float(per_problem.mean()), "ci95": [float(low), float(high)]}

    truncated = [g for g in grades if g["finish_reason"] == "length"]
    return {
        "model_name": model, "n_problems": len(problem_ids), "seeds": seeds, "n_outputs": len(grades),
        "accuracy": stat(table["correct"]),
        "accuracy_per_seed": {str(s): float(table["correct"][:, j].mean()) for j, s in enumerate(seeds)},
        "accuracy_truncated_graded_by_last_box": stat(table["correct_if_boxed"]),
        "mean_length_tokens": stat(table["num_output_tokens"]),
        "truncation_rate": stat(table["truncated"]),
        "truncated_outputs": len(truncated),
        "truncated_with_complete_box": sum(g["boxed"] is not None for g in truncated),
        "no_complete_box": sum(g["boxed"] is None for g in grades),
        "bootstrap": {"resamples": N_BOOT, "numpy_seed": BOOT_SEED, "interval": "percentile 2.5 to 97.5",
                      "unit": "problem, its seeds averaged"},
        "math_verify_version": version("math-verify"),
    }


def grade_models(out_dir, results, models, seeds, gold, problem_ids, cap, smoke, cfg, keys=GENERATION_KEYS):
    """Check every file first, then grade and write grades + summary for each model."""
    filename = cfg["output"]["filename"]
    runs = {(m, s): read_run(out_dir / filename.format(model_name=m, seed=s), m, s, problem_ids, cap, smoke,
                             cfg, keys)
            for m in models for s in seeds}
    gold_parsed = {pid: as_boxed(gold[pid]) for pid in problem_ids}
    results.mkdir(parents=True, exist_ok=True)
    summaries = []
    for m in models:
        grades = [grade_output(runs[m, s][pid], gold[pid], gold_parsed[pid]) for s in seeds for pid in problem_ids]
        with open(results / f"{m}_grades.jsonl", "w", encoding="utf-8") as f:
            for g in grades:
                f.write(json.dumps(g, ensure_ascii=False) + "\n")
        summary = summarize(m, grades, problem_ids, seeds)
        (results / f"{m}_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
        summaries.append(summary)
    return summaries


def print_table(summaries):
    pct = lambda s: f"{100 * s['mean']:5.1f}% [{100 * s['ci95'][0]:4.1f}, {100 * s['ci95'][1]:4.1f}]"
    print(f"{'model':9s} {'accuracy (95% CI)':22s} {'truncated graded by box':24s} "
          f"{'mean length (95% CI)':24s} {'truncated':22s} {'trunc. with box':>15s}")
    for s in summaries:
        n = s["mean_length_tokens"]
        print(f"{s['model_name']:9s} {pct(s['accuracy']):22s} {pct(s['accuracy_truncated_graded_by_last_box']):24s} "
              f"{n['mean']:7.0f} [{n['ci95'][0]:6.0f}, {n['ci95'][1]:6.0f}]  {pct(s['truncation_rate']):22s} "
              f"{s['truncated_with_complete_box']:>15d}")


def self_test(cfg):
    """Checks that need no generations; stops at the first failure."""
    cases = [("so \\boxed{14/3} wait \\boxed{", "14/3"), ("\\boxed{\\frac{14}{3}}", "\\frac{14}{3}"),
             ("\\boxed{1} then \\boxed{2}", "2"), ("no answer here", None), ("\\boxed{\\frac{1}{2", None)]
    for text, want in cases:
        assert last_boxed(text) == want, f"last_boxed({text!r}) = {last_boxed(text)!r}, expected {want!r}"
    print(f"1. answer extraction: {len(cases)}/{len(cases)} cases")

    pairs = [("\\frac{14}{3}", "\\dfrac{14}{3}", True),
             ("\\left( 3, \\frac{\\pi}{2} \\right)", "(3, \\frac{\\pi}{2})", True),
             ("\\text{Evelyn}", "\\text{Evelyn}", True), ("9", "10", False)]
    for gold_answer, answer, same in pairs:
        got = bool(verify(as_boxed(gold_answer), as_boxed(answer)))
        assert got == same, f"verify({gold_answer!r}, {answer!r}) = {got}, expected {same}"
    print(f"2. math-verify on known pairs: {len(pairs)}/{len(pairs)}")

    gold = load_gold(cfg)
    bad = [pid for pid, a in gold.items() if not verify(as_boxed(a), as_boxed(a))]
    print(f"3. gold answers verified against themselves: {len(gold) - len(bad)}/{len(gold)}")
    assert not bad, "fails on: " + "; ".join(f"{pid}: {gold[pid]!r}" for pid in bad[:10])

    # 4. A synthetic run: per problem, by position i % 4 -> 0: correct box then a cut-off box
    # at the cap; 1: no box; 2 and 3: correct box, normal stop. Known in advance:
    # accuracy 1/2, truncated graded by box 3/4, truncation 1/4.
    seeds, cap, problem_ids = cfg["seeds"], cfg["sampling"]["max_new_tokens"], list(gold)
    with tempfile.TemporaryDirectory() as tmp:
        out_dir, results = Path(tmp) / "outputs", Path(tmp) / "results"
        out_dir.mkdir()
        for s in seeds:
            path = out_dir / cfg["output"]["filename"].format(model_name="bf16", seed=s)
            meta = {"smoke": False, "max_output_tokens": cap, "model_name": "bf16", "seed": s,
                    "problem_ids": problem_ids, "config": cfg}
            path.with_suffix(".meta.json").write_text(json.dumps(meta))
            with path.open("w", encoding="utf-8") as f:
                for i, pid in reversed(list(enumerate(problem_ids))):  # reversed: order must not matter
                    kind = i % 4
                    text = {0: f"so \\boxed{{{gold[pid]}}} wait \\boxed{{", 1: "I give up."}.get(
                        kind, f"done: \\boxed{{{gold[pid]}}}")
                    row = {"problem_id": pid, "model_name": "bf16", "seed": s, "output_text": text,
                           "num_output_tokens": cap if kind == 0 else 1000,
                           "finish_reason": "length" if kind == 0 else "stop"}
                    f.write(json.dumps(row) + "\n")
        [summary] = grade_models(out_dir, results, ["bf16"], seeds, gold, problem_ids, cap, False, cfg)

        # 5. The same file with a different temperature stored in its .meta.json is refused.
        meta["config"] = {**cfg, "sampling": {**cfg["sampling"], "temperature": 1.0}}
        path.with_suffix(".meta.json").write_text(json.dumps(meta))
        try:
            read_run(path, "bf16", seeds[-1], problem_ids, cap, False, cfg)
            refused = None
        except SystemExit as e:
            refused = str(e)
    n = len(problem_ids)
    cut, no_box = sum(i % 4 == 0 for i in range(n)), sum(i % 4 == 1 for i in range(n))
    checks = {
        "accuracy": (summary["accuracy"]["mean"], (n - cut - no_box) / n),
        "truncated graded by box": (summary["accuracy_truncated_graded_by_last_box"]["mean"], (n - no_box) / n),
        "truncation rate": (summary["truncation_rate"]["mean"], cut / n),
        "mean length": (summary["mean_length_tokens"]["mean"], (cut * cap + (n - cut) * 1000) / n),
        "truncated with box": (summary["truncated_with_complete_box"], cut * len(seeds)),
    }
    for label, (got, want) in checks.items():
        assert abs(got - want) < 1e-9, f"synthetic {label}: got {got}, expected {want}"
    low, high = summary["accuracy"]["ci95"]
    assert low <= summary["accuracy"]["mean"] <= high, "accuracy CI does not contain the mean"
    print(f"4. synthetic run: {len(checks)}/{len(checks)} numbers as expected")
    assert refused and "'sampling'" in refused, "a run with a different temperature was graded"
    print("5. a run with different generation settings is refused")

    # 6. --problems: gold answers come from a problem file, and a run whose stored config
    # names the problem file as its dataset is graded (one right, one wrong -> accuracy 1/2).
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        problems = tmp / "set.jsonl"
        problems.write_text("".join(json.dumps({"problem": "p", "solution": "s", "answer": a, "subject": "Algebra",
                                                "level": 1, "unique_id": f"train/algebra/{i}.json"}) + "\n"
                                    for i, a in enumerate(["3", "\\frac{1}{2}"])), encoding="utf-8")
        set_gold = load_problems(problems)
        ids = list(set_gold)
        path = tmp / cfg["output"]["filename"].format(model_name="bf16", seed=0)
        meta = {"smoke": False, "max_output_tokens": cap, "model_name": "bf16", "seed": 0, "problem_ids": ids,
                "config": {**cfg, "dataset": str(problems)}}
        path.with_suffix(".meta.json").write_text(json.dumps(meta))
        path.write_text("".join(json.dumps({"problem_id": pid, "model_name": "bf16", "seed": 0,
                                            "output_text": f"\\boxed{{{set_gold[pid] if i == 0 else '7'}}}",
                                            "num_output_tokens": 10, "finish_reason": "stop"}) + "\n"
                                for i, pid in enumerate(ids)), encoding="utf-8")
        [summary] = grade_models(tmp, tmp / "results", ["bf16"], [0], set_gold, ids, cap, False, cfg,
                                 PROBLEM_SET_KEYS)
    assert summary["n_problems"] == 2 and summary["accuracy"]["mean"] == 0.5, summary["accuracy"]
    print("6. --problems: gold from the problem file, stored dataset not compared")
    print("SELF-TEST PASSED")


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--outputs", type=Path, help="default: $SHARED_DIR/outputs, else repo/outputs")
    parser.add_argument("--models", nargs="+", help="default: all four models in configs/generation.yaml")
    parser.add_argument("--seeds", type=int, nargs="+", help="default: all seeds in configs/generation.yaml")
    parser.add_argument("--smoke", action="store_true", help="grade generate.py --smoke files into results/smoke/")
    parser.add_argument("--problems", type=Path,
                        help="grade another problem set, e.g. data/problem_sets/d_sel.jsonl, into results/d_sel/")
    parser.add_argument("--self-test", action="store_true", help="run the built-in tests; needs no outputs")
    args = parser.parse_args()
    if args.problems and args.smoke:
        parser.error("--problems and --smoke cannot be combined")
    cfg = yaml.safe_load((REPO / "configs" / "generation.yaml").read_text())
    if args.self_test:
        self_test(cfg)
        return

    shared = os.environ.get("SHARED_DIR")
    out_dir = args.outputs or ((Path(shared) if shared else REPO) / "outputs")
    results = REPO / "results"
    gold = load_problems(args.problems) if args.problems else load_gold(cfg)
    problem_ids, cap, keys = list(gold), cfg["sampling"]["max_new_tokens"], GENERATION_KEYS
    if args.problems:  # e.g. outputs/d_sel/ -> results/d_sel/
        out_dir, results, keys = out_dir / args.problems.stem, results / args.problems.stem, PROBLEM_SET_KEYS
    if args.smoke:  # generate.py --smoke: the first 5 problems, 512-token cap, in a smoke/ folder
        out_dir, results = out_dir / "smoke", results / "smoke"
        problem_ids, cap = problem_ids[:SMOKE_PROBLEMS], SMOKE_CAP
    models, seeds = args.models or cfg["output"]["model_names"], args.seeds or cfg["seeds"]
    if sorted(seeds) != sorted(cfg["seeds"]) and not args.smoke and not args.problems:
        results = results / "test"  # a partial run must not look like the real results
        print(f"WARNING: grading seeds {seeds}, not all of {cfg['seeds']}; writing to {results}")
    summaries = grade_models(out_dir, results, models, seeds, gold, problem_ids, cap, args.smoke, cfg, keys)
    print_table(summaries)
    print(f"Wrote {len(models)} grades and summary files to {results}")


if __name__ == "__main__":
    main()
