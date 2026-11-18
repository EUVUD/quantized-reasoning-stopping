# Stopping Damage in Quantized Reasoning Models

10-423/623/723 Generative AI (Fall 2026) course project — Percy, Tony, David.

Quantized reasoning models often reach the right answer and then keep thinking.
We ask whether a few modules control stopping and whether giving them extra
bits reduces overthinking at the same memory budget. The model is
DeepSeek-R1-Distill-Qwen-1.5B, evaluated on MATH-500.

## Midway goal (due Fri Nov 20)

Replicate the accuracy and length gaps that Lotfi et al. (2026) report for
quantized R1-Distill-Qwen-1.5B on MATH-500. Each person builds, generates and
grades their own model with the same `scripts/grade.py` from `main`, and commits
`results/{model}_grades.jsonl` and `results/{model}_summary.json`. Grading is
deterministic, so this gives the same numbers as grading everything together.

| Model | Owner | Calibration data |
| --- | --- | --- |
| BF16 (reference) | Percy | none |
| GPTQ 4-bit | Percy | `data/calib_gptq.jsonl`: BF16 traces on 128 NuminaMath-1.5 problems, 2,048 tokens each |
| GPTQ 3-bit | Tony | same file as GPTQ 4-bit |
| AWQ 3-bit | David | 128 × 512 tokens of Pile text |

## Agreed setup

Every model uses the settings in `configs/`. Change them only by team
agreement, and note the change in the commit message.

- `configs/generation.yaml`: sampling, token cap, seeds, prompt, output format
- `configs/quantization.yaml`: per-model quantization recipe
- `requirements.txt`: exact pinned versions; nobody upgrades before the midway

## Layout

```
configs/      agreed settings (shared, change by agreement only)
scripts/      code; see scripts/README.md for who writes what
docs/         AI-use log and GPU log (needed for report Sections 6 and 7)
data/         calibration sets           (not committed)
checkpoints/  quantized models           (not committed)
outputs/      generation JSONL files     (not committed; each owner keeps their own)
results/      per-output grades, summaries and Table 1 (committed)
```

## Workflow

- Work on your own branch (`percy/...`, `tony/...`, `david/...`) and open a
  pull request into `main`; someone else skims it before merging.
- Large files stay out of git. Checkpoints and generation outputs stay with
  their owner; keep them, since later analyses need the full outputs. The
  calibration set is the only one passed around, through the team Google Drive
  folder.
- Log every GPU job in `docs/gpu_log.md` and every substantial AI assist in
  `docs/ai_use_log.md` as you go.
