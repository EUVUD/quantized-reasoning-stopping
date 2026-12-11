# Scripts

Run them from the repository root in the pinned environment (`bash scripts/setup_env.sh`).
Settings come from `configs/`. Each script's docstring gives its usage and every choice that
is not in the configs. "Owner" is the person who answers for the script.

## Build and check models

| Script | What it does | Reads → writes | Owner |
| --- | --- | --- | --- |
| `setup_env.sh` | Creates `.venv` from `requirements.txt` | → `.venv/` | David |
| `make_calibration.py` | Shared GPTQ calibration set: BF16 continuations of NuminaMath-1.5 problems, first 2,048 tokens, MATH-500 excluded | BF16 model, NuminaMath-1.5 → `data/calib_gptq.jsonl` (+ `.meta.json`) | Percy |
| `quantize_gptq.py` | Builds GPTQ 3-bit and 4-bit | BF16 model, calibration file → `checkpoints/gptq-w{3,4}/` | Percy (4-bit), Tony (3-bit) |
| `quantize_awq.py` | Builds AWQ 3-bit | BF16 model, Pile sample → `checkpoints/awq-w3/` | David |
| `check_quantized.py` | Checks coverage, bit width and that vLLM answers 5 problems; `--fake-quant` writes a dequantized copy | checkpoint → PASS/FAIL, `{checkpoint}-fake/` | David (run by each model's owner) |

## Generate and grade on MATH-500

| Script | What it does | Reads → writes | Owner |
| --- | --- | --- | --- |
| `generate.py` | Samples responses, resumable | model, seed → `outputs/{model_name}_seed{seed}.jsonl` | Percy |
| `grade.py` | Accuracy, length and cap rate with bootstrap 95% intervals | output files → `results/{model_name}_grades.jsonl`, `_summary.json` | Tony |

## Module scan and stopping scores

| Script | What it does | Reads → writes | Owner |
| --- | --- | --- | --- |
| `make_problem_sets.py` | Draws D_sel (100) and held-out (200) from MATH train | MATH train, calibration file → `data/problem_sets/` | Tony |
| `generate_traces.py` | BF16 reasoning traces with token ids | problem set → trace files | Percy |
| `make_boundaries.py` | Finds the answer sentence and the sentence ends after it (`--rule final`, revised by Percy after a hand audit, is the default) | traces → boundaries file | David |
| `module_swap.py` | Swaps one block at a time and measures KL to BF16 (`--base` for an upgrade scan, `--gq` adds h_M) | fake-quant checkpoint, boundaries → scan file | David |
| `modscan.py` | The final scan: KL plus the reconsidering and concluding word probabilities behind dR | 3-bit checkpoint, boundaries → scan file | David |
| `heldout_check.py` | Checks that the D_sel block ranking holds on held-out problems | two scan files → printed report | David |
| `scorer.py` | Planned stopping score h_M and gap G_Q | used by `module_swap.py --gq` and `proxy_validation.py` | Tony |
| `length_probe.py` | Post hoc ridge probes on BF16 hidden states for how long the model keeps thinking (at a sentence end, and from the prompt), checked like h_M on the held-out boundaries and on MATH-500 | D_probe traces, held-out samples of `proxy_validation.py`, MATH-500 outputs → `results/probe/` | Tony |
| `proxy_validation.py` | Tests h_M against how often sampled continuations stop (it failed) and the revised score h_r | boundaries, models → scores, samples; printed reports saved in `results/proxy/` | Tony |
| `stopping/` | Continuation sampling from BF16 answer points: 4K closure gap (D_sel, held-out), layer-group swaps, layers 19–27 rescue | boundaries, BF16 + `gptq-w3-fake` → `outputs/proxy4096/` | Percy |
| `stop_score/` | Paragraph-end P(stop) on BF16 traces and its comparison with sampled closure | traces, Tony's proxy samples → `outputs/stop_hazard/` | Percy |

## Mixed-precision models

| Script | What it does | Reads → writes | Owner |
| --- | --- | --- | --- |
| `make_rankings.py` | Writes one ranking per 3.25-bit model (KL, three forms of dR, two random, last layers first) | D_sel scan → `rankings/*.json` | David |
| `make_hm_ranking.py` | Writes the ranking for `mixed-hm-3.25`: blocks by G_Q (h_M), same format as `make_rankings.py` | `module_swap.py --gq` scan on D_sel → `rankings/hm.json` | Tony |
| `bit_budget.py` | Counts bits and picks the longest prefix of a ranking that fits the budget | block ranking → blocks to upgrade | David |
| `build_mixed.py` | 3-bit everywhere, 4-bit in the chosen blocks | 3-bit and 4-bit checkpoints, ranking → `checkpoints/mixed-*/` with `allocation.json` | David |
| `compare_models.py` | Paired comparisons of all graded models and the share of the 3-bit gap each closes | `results/*_grades.jsonl` → printed tables | David |

The code is ours to answer for: the course grades human understanding of the core pieces, so
the owner of a script should be able to explain every line of it.

## Problem sets: D_sel and held-out

Module selection uses D_sel (100 MATH train problems) and confirmation uses the
held-out set (200); MATH-500 is never used for selection (midway report,
Section 2). Any script that generates on, grades or scores these sets follows
the rules below, so that `grade.py`, the scorer and the module scan can read
each other's files.

**Where they are.** `data/problem_sets/d_sel.jsonl`, `heldout.jsonl` and
`meta.json`, made by `make_problem_sets.py`. Like the calibration set they are
not in git; they are shared through the team Google Drive folder, under
`problem_sets/`. After downloading, check each file's SHA-256 against
`meta.json` (`files`), or rerun `make_problem_sets.py`: it reproduces both
files byte for byte and refuses to overwrite a file that differs.

**Format.** One problem per line with MATH-500's six fields: `problem`,
`solution`, `answer`, `subject`, `level`, `unique_id` (e.g.
`train/algebra/1030.json`). Code written for MATH-500 rows reads them
unchanged; `unique_id` is the `problem_id` everywhere else.

**Generating on a problem set.** No script here writes this layout yet
(`generate_traces.py` grades its own traces, in its own format). Output that
`grade.py --problems` should read must follow all of this:

1. Write to `{output dir}/{set}/{model_name}_seed{seed}.jsonl`, where `{set}` is
   the problem file's name without `.jsonl`: `outputs/d_sel/bf16_seed0.jsonl`,
   `outputs/heldout/bf16_seed0.jsonl`. The `.meta.json` sits next to it, as for
   MATH-500.
2. Build each prompt exactly as for MATH-500 (chat template, the problem, a
   blank line, the instruction from `configs/generation.yaml`), so traces,
   boundaries and scores all use the same prompt tokens.
3. Each row keeps exactly the six fields in `configs/generation.yaml`
   (`output.fields`). `grade.py` and `generate.py --resume` refuse a row with
   any other field, so anything else per response, such as the sampled token
   ids the boundaries file needs, goes in a separate file next to it, e.g.
   `bf16_seed0.token_ids.jsonl` with `problem_id` and `output_token_ids`.
4. The `.meta.json` keeps the fields `grade.py` reads: `smoke`,
   `max_output_tokens`, `model_name`, `seed`, `problem_ids` (exactly the set's
   `unique_id`s) and `config`, whose `model_id`, `prompt` and `sampling` equal
   `configs/generation.yaml`. `config.dataset` may name MATH-500 or the problem
   file; `grade.py` does not compare it for problem sets.

**Grading.** `python scripts/grade.py --problems data/problem_sets/d_sel.jsonl
[--models bf16] [--seeds 0]` reads `outputs/d_sel/` and writes
`results/d_sel/{model_name}_grades.jsonl` and `_summary.json`. Unlike MATH-500,
grading only some seeds still writes to `results/d_sel/`, not a `test/`
subfolder, because no seed count has been agreed for these sets; the summary's
`seeds` field records which seeds it covers. To keep only correct BF16 traces
(report Section 4.2), use `correct` in the grades file; the closing
`</think>` that Section 4.2 also requires is not checked by `grade.py`.
