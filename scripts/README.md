# Scripts

Each script has one owner. All of them read their settings from `configs/`.

| Script | Owner | Input | Output | Needed by |
| --- | --- | --- | --- | --- |
| `generate.py` | Percy | model path, seed | `outputs/{model_name}_seed{seed}.jsonl` | Everyone, from Tue Nov 17 |
| `make_calibration.py` | Percy | BF16 model, NuminaMath-1.5 | `data/calib_gptq.jsonl` | Tony, Mon Nov 16 |
| `quantize_gptq.py` | Percy (4-bit), Tony (3-bit) | BF16 model, calibration file, bits | `checkpoints/gptq-w{bits}/` | Mon–Tue |
| `quantize_awq.py` | David | BF16 model, Pile sample | `checkpoints/awq-w3/` | Mon |
| `check_quantized.py` | Each model owner | checkpoint | pass/fail on the two checks in `configs/quantization.yaml` | after each build |
| `grade.py` | Tony | output JSONL files | per-output grades and `results/{model_name}_summary.json` (accuracy, mean length, truncation rate, bootstrap 95% CIs) | Everyone, Thu Nov 19 |
| `make_table1.py` | David | `results/*_summary.json` | `results/table1.csv` and the LaTeX table | Thu Nov 19 |

The code is ours to write: the course grades human understanding of the core
pieces, so whoever writes a script should be able to explain every line of it.
