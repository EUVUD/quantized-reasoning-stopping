"""Draw D_sel (100 problems) and the held-out set (200) from the MATH training set.

Midway report, Section 2: module selection and confirmation use two disjoint subsets of the
MATH training set, with 100 and 200 problems; MATH-500 is never used for selection.

Source: prm800k/math_splits/train.jsonl from openai/prm800k at a pinned commit. Its rows
have the same six fields as HuggingFaceH4/MATH-500 (problem, solution, answer, subject,
level, unique_id), so the output files can be read the way MATH-500 is. Only rows whose
unique_id starts with "train/" are MATH train; the others are MATH test problems outside
MATH-500 and are not used.

Steps (meta.json records what each one removed):
  1. download the file once into data/prm800k/ and check its SHA-256
  2. keep the MATH train rows
  3. drop a problem whose text equals, after NFKC and whitespace normalization (the rule
     the calibration set used), a MATH-500 problem, one of the 128 calibration problems
     (decoded from data/calib_gptq.jsonl; NuminaMath-1.5 contains MATH-derived problems),
     or an earlier train problem
  4. drop a problem grade.py could not grade reliably: as_boxed(answer) must verify against
     itself and against the last \\boxed{} of the reference solution
  5. split each set across subject x level strata in MATH-500's proportions (largest
     remainder), then shuffle each stratum's candidates with one seeded generator and take
     the D_sel problems first and the held-out problems next, so the sets cannot overlap

Writes data/problem_sets/d_sel.jsonl and heldout.jsonl (MATH-500's fields, sorted by
unique_id) and data/problem_sets/meta.json. Traces are generated from these files, so a
rerun never replaces them with different content; it stops instead.

Usage: python scripts/make_problem_sets.py
"""
import collections
import hashlib
import json
import random
import unicodedata
import urllib.request
from fractions import Fraction
from pathlib import Path

import yaml
from datasets import load_dataset
from math_verify import verify
from transformers import AutoTokenizer

from check_quantized import last_boxed  # the same answer extraction and parsing as grade.py
from grade import as_boxed

REPO = Path(__file__).resolve().parents[1]
COMMIT = "7ecc794703b2877f63226f2477a49b34f9b25163"  # openai/prm800k main on 2026-11-26
SOURCE = f"https://media.githubusercontent.com/media/openai/prm800k/{COMMIT}/prm800k/math_splits/train.jsonl"
SOURCE_SHA256 = "90d96daeac3fe343ebb1e22ce93dd99690f75983e957f88de42f87cffe1e8076"  # its Git LFS object id
RAW = REPO / "data" / "prm800k" / "train.jsonl"
CALIB = REPO / "data" / "calib_gptq.jsonl"
OUT = REPO / "data" / "problem_sets"
SIZES = {"d_sel": 100, "heldout": 200}  # D_sel is drawn first in every stratum
SEED = 0
FIELDS = ("problem", "solution", "answer", "subject", "level", "unique_id")  # MATH-500's fields


def sha256(data):
    return hashlib.sha256(data).hexdigest()


def normalize(text):
    """The calibration set's matching rule: NFKC, then each run of whitespace becomes one space."""
    return " ".join(unicodedata.normalize("NFKC", text).split())


def load_source():
    """The PRM800K rows, downloaded on first use; the file must match the pinned SHA-256."""
    if not RAW.exists():
        RAW.parent.mkdir(parents=True, exist_ok=True)
        part = RAW.with_suffix(".part")
        urllib.request.urlretrieve(SOURCE, part)
        if sha256(part.read_bytes()) != SOURCE_SHA256:
            raise SystemExit(f"Downloaded {part} does not match SHA-256 {SOURCE_SHA256}")
        part.rename(RAW)
    if sha256(RAW.read_bytes()) != SOURCE_SHA256:
        raise SystemExit(f"{RAW} does not match SHA-256 {SOURCE_SHA256}; delete it and rerun")
    return [json.loads(line) for line in RAW.open(encoding="utf-8")]


def calibration_problems(cfg):
    """Problem texts of the GPTQ calibration rows: each prompt's user turn minus the instruction."""
    meta = json.loads((REPO / "data" / "calib_gptq.meta.json").read_text())
    if sha256(CALIB.read_bytes()) != meta["sha256"]:
        raise SystemExit(f"{CALIB} does not match the SHA-256 in its .meta.json")
    tokenizer = AutoTokenizer.from_pretrained(cfg["model_id"], revision=meta["model_revision"])
    user, assistant = tokenizer.convert_tokens_to_ids(["<｜User｜>", "<｜Assistant｜>"])
    suffix = "\n\n" + cfg["prompt"]["instruction"]
    problems = []
    for line in CALIB.open(encoding="utf-8"):
        ids = json.loads(line)["input_ids"]
        content = tokenizer.decode(ids[ids.index(user) + 1:ids.index(assistant)])
        assert content.endswith(suffix), f"calibration prompt without the instruction: ...{content[-80:]!r}"
        problems.append(content[:-len(suffix)])
    assert len(problems) == meta["identity"]["count"], f"{len(problems)} calibration rows"
    return problems, meta["sha256"]


def gradable(row):
    """True if grade.py can read the answer: it verifies against itself and the solution's last box."""
    gold, box = as_boxed(row["answer"]), last_boxed(row["solution"])
    return bool(verify(gold, gold)) and box is not None and bool(verify(gold, as_boxed(box)))


def allocate(total, weights):
    """Split total across strata in proportion to weights: floors, then the largest remainders.

    Ties in the remainder go to the stratum that sorts first, so the split is deterministic.
    """
    whole = sum(weights.values())
    exact = {key: Fraction(total * w, whole) for key, w in weights.items()}
    counts = {key: int(x) for key, x in exact.items()}
    by_remainder = sorted(exact, key=lambda key: (counts[key] - exact[key], key))
    for key in by_remainder[:total - sum(counts.values())]:
        counts[key] += 1
    return counts


def main():
    cfg = yaml.safe_load((REPO / "configs" / "generation.yaml").read_text())
    rows = load_source()
    pool = sorted((r for r in rows if r["unique_id"].startswith("train/")), key=lambda r: r["unique_id"])

    math500 = load_dataset(cfg["dataset"].split()[0], split="test")
    assert len(math500) == 500, f"{len(math500)} MATH-500 problems"
    calib, calib_sha = calibration_problems(cfg)
    blocked = {"MATH-500": {normalize(r["problem"]) for r in math500},
               "calibration": {normalize(p) for p in calib}}

    dropped = {"MATH-500": [], "calibration": [], "duplicate": [], "answer not gradable": []}
    seen, candidates = set(), []
    for r in pool:
        text = normalize(r["problem"])
        reason = next((name for name, texts in blocked.items() if text in texts), None)
        if reason is None and text in seen:
            reason = "duplicate"  # the earlier copy (by unique_id) stays a candidate
        seen.add(text)
        if reason is None and not gradable(r):
            reason = "answer not gradable"
        if reason:
            dropped[reason].append(r["unique_id"])
        else:
            candidates.append(r)

    stratum = lambda r: (r["subject"], int(r["level"]))
    target = collections.Counter(stratum(r) for r in math500)
    by_stratum = collections.defaultdict(list)
    for r in candidates:
        by_stratum[stratum(r)].append(r)
    alloc = {name: allocate(size, target) for name, size in SIZES.items()}
    rng = random.Random(SEED)
    sets = {name: [] for name in SIZES}
    for key in sorted(target):
        group = list(by_stratum[key])  # sorted by unique_id, so the shuffle is reproducible
        need = sum(alloc[name][key] for name in SIZES)
        if len(group) < need:
            raise SystemExit(f"stratum {key}: {len(group)} candidates, {need} needed")
        rng.shuffle(group)
        start = 0
        for name in SIZES:
            sets[name] += group[start:start + alloc[name][key]]
            start += alloc[name][key]

    ids = {name: {r["unique_id"] for r in chosen} for name, chosen in sets.items()}
    assert all(len(ids[name]) == size for name, size in SIZES.items()), {n: len(v) for n, v in ids.items()}
    assert not ids["d_sel"] & ids["heldout"], "D_sel and held-out overlap"
    for chosen in sets.values():
        for r in chosen:
            assert r["unique_id"].startswith("train/")
            assert not any(normalize(r["problem"]) in texts for texts in blocked.values())

    # Check both files before writing either, so a refusal leaves everything as it was.
    files = {name: "".join(json.dumps({k: r[k] for k in FIELDS}, ensure_ascii=False) + "\n"
                           for r in sorted(chosen, key=lambda r: r["unique_id"])).encode("utf-8")
             for name, chosen in sets.items()}
    status = {}
    for name, data in files.items():
        path = OUT / f"{name}.jsonl"
        if path.exists() and path.read_bytes() != data:
            raise SystemExit(f"{path} exists with different content. Traces may already come from it, "
                             "so it is not replaced; move it away by hand only if nobody has used it.")
        status[name] = "unchanged" if path.exists() else "written"

    meta = {
        "source": {"repo": "openai/prm800k", "commit": COMMIT, "path": "prm800k/math_splits/train.jsonl",
                   "sha256": SOURCE_SHA256, "rows": len(rows), "math_train_rows": len(pool)},
        "match_rule": "exact match after NFKC normalization and collapsing whitespace runs to one space",
        "math500": {"dataset": cfg["dataset"], "problems": len(math500)},
        "calibration": {"file": "data/calib_gptq.jsonl", "sha256": calib_sha, "problems": len(calib)},
        "excluded": {reason: {"count": len(v), "unique_ids": v} for reason, v in dropped.items()},
        "candidates": len(candidates),
        "seed": SEED,
        "sizes": SIZES,
        "strata": [{"subject": s, "level": lv, "math500": target[s, lv], "candidates": len(by_stratum[s, lv]),
                    **{name: alloc[name][s, lv] for name in SIZES}} for s, lv in sorted(target)],
        "files": {f"{name}.jsonl": sha256(data) for name, data in files.items()},
    }
    OUT.mkdir(parents=True, exist_ok=True)
    for name, data in files.items():
        (OUT / f"{name}.jsonl").write_bytes(data)
    (OUT / "meta.json").write_bytes((json.dumps(meta, indent=2, ensure_ascii=False) + "\n").encode("utf-8"))

    print(f"{len(rows)} PRM800K rows, {len(pool)} MATH train, {len(candidates)} candidates after excluding "
          + ", ".join(f"{len(v)} {reason}" for reason, v in dropped.items()))
    for name, data in files.items():
        print(f"{name}: {SIZES[name]} problems, {status[name]}, sha256 {sha256(data)}")


if __name__ == "__main__":
    main()
