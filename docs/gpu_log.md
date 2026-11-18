# GPU log

Report Section 7 needs total GPU hours, GPU type and cost (course price
sheet). Add a row for every job.

| Date | Person | Job | GPU type | GPU hours | Notes |
| --- | --- | --- | --- | --- | --- |
| 2026-11-16 | David | BF16 smoke test: 5 MATH-500 problems, 4096-token cap (vLLM) | RTX 4070 Ti 12 GB (local) | 0.04 | Two runs: the first stopped at engine start (missing `__main__` guard, 37 s), the second took 1 min 55 s |
| 2026-11-16 | David | AWQ W3 quantization (`scripts/quantize_awq.py`) | RTX 4070 Ti 12 GB (local) | 0.04 | 2 min 32 s wall-clock, of which AWQ calibration 2.0 min |
| 2026-11-16 | David | Checks on `awq-w3` and `awq-w3-fake` (`scripts/check_quantized.py`) | RTX 4070 Ti 12 GB (local) | 0.03 | 23 s on `awq-w3` (vLLM refused it), 83 s on `awq-w3-fake` including 5 problems |
| 2026-11-17 | Tony | GPTQ W3 quantization, test run on 8 stand-in calibration rows (`scripts/quantize_gptq.py`) | RTX 5070 Ti Laptop 12 GB (local) | 0.13 | 7.6 min wall-clock, of which GPTQ 7.2 min; test only, not the real `gptq-w3` |
| 2026-11-17 | Tony | Checks on `gptq-w3-standin` and `gptq-w3-standin-fake` (`scripts/check_quantized.py`) | RTX 5070 Ti Laptop 12 GB (local) | 0.08 | About 1 min on `gptq-w3-standin` (vLLM refused it, as expected), about 3.5 min on `gptq-w3-standin-fake` including 5 problems |
| 2026-11-17 | Tony | GPTQ W3 smoke rerun after review changes (`--smoke`, 8 stand-in rows) | RTX 5070 Ti Laptop 12 GB (local) | 0.13 | GPTQ 7.2 min; saved under `checkpoints/smoke/`; test only, not the real `gptq-w3` |
| 2026-11-18 | Tony | BF16 smoke generation, seed 0, 5 problems, 512-token cap (`scripts/generate.py --smoke`), to test `grade.py` on real output files | RTX 5070 Ti Laptop 12 GB (local) | 0.03 | About 1.5 min including vLLM start-up; generation itself 6 s |
| 2026-11-18 | Tony | BF16 generation, seed 0, all 500 problems, 32,768-token cap (`scripts/generate.py`), to check `grade.py` on real answers | RTX 5070 Ti Laptop 12 GB (local) | 0.78 | 45.3 min of generation plus vLLM start-up; test run, outputs kept locally |
