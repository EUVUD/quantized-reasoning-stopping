# Percy's Colab results

This folder preserves Percy's separate BF16 run. The shared BF16 baseline at
`../bf16_summary.json` and `../bf16_grades.jsonl` is Tony's run and is unchanged.
Percy's GPTQ W4 results are at `../gptq-w4_summary.json` and
`../gptq-w4_grades.jsonl`, so the usual four-model table can find them.

Both Colab models cover all 500 MATH-500 problems with seeds 0, 1, and 2
(1,500 graded responses per model). Files were copied unchanged from Percy's
`10723_GenAI/results` Google Drive folder on 2026-11-20.

| Model / run | Accuracy | Mean output tokens | Truncated |
| --- | ---: | ---: | ---: |
| BF16, Percy Colab | 84.3333% | 5665.106 | 43 / 1500 (2.8667%) |
| GPTQ W4, Percy Colab | 83.5333% | 5734.096 | 26 / 1500 (1.7333%) |

Use the JSON summaries for exact confidence intervals and per-seed values.
Do not combine the BF16 files here with Tony's files as though the repeated
seed labels were six distinct seeds. Keep the two runs identified separately.

## Generation records

The six saved run metadata files agree on:
- Base model ID: `deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B`.
- Dataset: `HuggingFaceH4/MATH-500`; identical 500 problem IDs.
- Temperature 0.6, top-p 0.95, one response per problem/seed, 32,768 output-token cap.
- Chat-template prompt with the shared instruction to reason step by step and box the answer.
- Prompt-token SHA-256: `b42b90883cd45d596e6f44696aebe89810fc22213ff247c7b24b23332d432086`.
- Tokenizer revision: `ad9f0ae0864d7fbcd1cd905e3c6c5b069cc8b562`.
- vLLM 0.19.0, PyTorch 2.10.0, Transformers 4.57.6, datasets 5.0.1.

BF16 metadata pins the model to revision
`ad9f0ae0864d7fbcd1cd905e3c6c5b069cc8b562`; W4 uses the local
`10723_GenAI/checkpoints/gptq-w4` checkpoint.

BF16 seed 0's original metadata records the earlier generation script with
batch size 8. BF16 seeds 1–2 and all W4 seeds record the revised script with
per-response saving. The original seed-0 metadata does not describe every
possible resumed attempt; full attempt records remain with the outputs.
The BF16 metadata also predates the explicit truncation-grading rule in the
config. Both result sets use the current rule: truncated outputs count as
incorrect, with last-box grading reported separately.

## Validation before upload

- Parsed every JSON/JSONL file; checked 1,500 unique problem/seed pairs per model,
  with the same 500 problems for each seed.
- Checked the saved run metadata for matching prompts, sampling settings, token cap,
  and problem IDs.
- Recomputed the complete summaries from the saved grades using the current
  `scripts/grade.py` summarization function (blob
  `6fd68e2db0b5d6052d395533e9f9d4000140a14e`).
  All fields matched exactly, including the 10,000-resample bootstrap confidence intervals.
- Generation and answer-equivalence grading were not rerun for this upload.

Full generated responses, original metadata/attempt logs, calibration data,
and model checkpoints remain on Drive; they are not included in this PR.
