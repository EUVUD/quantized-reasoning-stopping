# Scripts

Each script has one owner. All of them read their settings from `configs/`.

| Script | Owner | Input | Output | Needed by |
| --- | --- | --- | --- | --- |
| `generate.py` | Percy | model path, seed | `outputs/{model_name}_seed{seed}.jsonl` | Everyone, from Tue Nov 17 |
| `make_calibration.py` | Percy | BF16 model, NuminaMath-1.5 | `data/calib_gptq.jsonl` | Tony, Mon Nov 16 |
| `quantize_gptq.py` | Percy (4-bit), Tony (3-bit) | BF16 model, calibration file, bits | `checkpoints/gptq-w{bits}/` | Mon–Tue |
| `quantize_awq.py` | David | BF16 model, Pile sample | `checkpoints/awq-w3/` | Mon |
| `check_quantized.py` | Each model owner | checkpoint | pass/fail on the two checks in `configs/quantization.yaml` | after each build |
| `grade.py` | Tony | output JSONL files | per-output grades and `results/{model_name}_summary.json` (accuracy, mean length, truncation rate, bootstrap 95% CIs); with `--problems`, under `results/{set}/` (see below) | Everyone, Thu Nov 19 |
| `make_problem_sets.py` | Tony | PRM800K MATH train file (pinned commit), MATH-500, `data/calib_gptq.jsonl` | `data/problem_sets/{d_sel,heldout}.jsonl` (100 and 200 problems, MATH-500's fields) and `meta.json` | Percy (BF16 traces), Fri Nov 27 |
| `make_table1.py` | David | `results/*_summary.json` | `results/table1.csv` and the LaTeX table | Thu Nov 19 |

The code is ours to write: the course grades human understanding of the core
pieces, so whoever writes a script should be able to explain every line of it.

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

**Generating on a problem set** (for whoever adds `--problems` to
`generate.py`). `grade.py --problems` checks all of this:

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
