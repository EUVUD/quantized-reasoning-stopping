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
| 2026-11-17 | David | Throughput test: `awq-w3-fake`, 50 random MATH-500 problems, seed 0, 32768-token cap (throwaway script, not an official run) | RTX 4070 Ti 12 GB (local) | 0.43 | 26 min wall-clock (32 s load, 25.3 min generation); 771,507 output tokens at 508 tok/s; used to estimate local time for 500 problems x 3 seeds |
| 2026-11-17 | David | Review of PR #3: `generate.py --smoke` on `awq-w3-fake` (5 problems, 512-token cap) | RTX 4070 Ti 12 GB (local) | 0.01 | 50 s wall-clock including model load |
| 2026-11-17 to 2026-11-18 | David | Official AWQ W3 generation: `awq-w3-fake`, all 500 MATH-500 problems, seeds 0, 1, 2, 32768-token cap (PR #3 `generate.py` at 1b76a55, `--batch-size 64`) | RTX 4070 Ti 12 GB (local) | 9.85 | Seeds run back to back, 9 h 51 min wall-clock in total: seed 0 3 h 18 min, seed 1 3 h 9 min, seed 2 3 h 24 min (each including model load) |
| 2026-11-18 | Tony | BF16 smoke generation, seed 0, 5 problems, 512-token cap (`scripts/generate.py --smoke`), to test `grade.py` on real output files | RTX 5070 Ti Laptop 12 GB (local) | 0.03 | About 1.5 min including vLLM start-up; generation itself 6 s |
| 2026-11-18 | Tony | BF16 generation, seed 0, all 500 problems, 32,768-token cap (`scripts/generate.py`) | RTX 5070 Ti Laptop 12 GB (local) | 0.78 | 45.3 min of generation plus vLLM start-up; outputs kept locally until the shared folder is set up |
| 2026-11-18 | Tony | BF16 generation, seed 1, all 500 problems, 32,768-token cap (`scripts/generate.py`) | RTX 5070 Ti Laptop 12 GB (local) | 0.82 | 47.9 min of generation plus vLLM start-up |
| 2026-11-18 | Tony | BF16 generation, seed 2, all 500 problems, 32,768-token cap (`scripts/generate.py`) | RTX 5070 Ti Laptop 12 GB (local) | 0.70 | 40.7 min of generation plus vLLM start-up |
| 2026-11-19 | Tony | GPTQ W3 quantization, production: 128 x 2048 calibration rows from `data/calib_gptq.jsonl` (`scripts/quantize_gptq.py`) | RTX 5070 Ti Laptop 12 GB (local) | 0.16 | 9.6 min wall-clock, of which GPTQ 9.2 min |
| 2026-11-19 | Tony | Checks on `gptq-w3` and `gptq-w3-fake` (`scripts/check_quantized.py`) | RTX 5070 Ti Laptop 12 GB (local) | 0.08 | About 5 min for both; vLLM refused `gptq-w3` as expected; `gptq-w3-fake` answered 5 problems |
| 2026-11-19 | Tony | GPTQ W3 generation, seed 0, all 500 problems, 32,768-token cap (`scripts/generate.py` on `gptq-w3-fake`) | RTX 5070 Ti Laptop 12 GB (local) | 1.24 | 72.8 min of generation plus vLLM start-up |
| 2026-11-19 | Tony | GPTQ W3 generation, seed 1, all 500 problems, 32,768-token cap (`scripts/generate.py` on `gptq-w3-fake`) | RTX 5070 Ti Laptop 12 GB (local) | 1.14 | 66.9 min of generation plus vLLM start-up |
| 2026-11-19 | Tony | GPTQ W3 generation, seed 2, all 500 problems, 32,768-token cap (`scripts/generate.py` on `gptq-w3-fake`) | RTX 5070 Ti Laptop 12 GB (local) | 1.10 | 64.3 min of generation plus vLLM start-up |
| 2026-11-26 | David | `scripts/module_swap.py --self-test` on `awq-w3-fake` (swap and restore all 56 blocks), plus a negative test with restoring disabled | RTX 4070 Ti 12 GB (local) | 0.02 | 32 s wall-clock for the self-test, about 30 s for the negative test; both include model load |
| 2026-11-26 | David | `scripts/module_swap.py --self-test` part 2 (log-probs, KL, all-56-swapped vs `awq-w3-fake`), a negative test without norms, and a 5k-token speed test | RTX 4070 Ti 12 GB (local) | 0.02 | One failed start (expired Hugging Face token, 19 s; rerun with `HF_HUB_OFFLINE=1`), self-test 19 s, negative and speed tests about 40 s |
| 2026-11-27 | David | `scripts/module_swap.py --self-test` on Tony's `gptq-w3-fake` (downloaded from Drive, SHA-256 checked) | RTX 4070 Ti 12 GB (local) | 0.04 | 155 s wall-clock including model load; PASS, 196 of 252 block weights differ from BF16 |
| 2026-11-27 | David | `scripts/module_swap.py` part 3 tests on `gptq-w3-fake`: `--self-test` (now including the scan) and a scan of a stand-in boundaries file (3 random-token traces of 5,000 tokens, 30 positions each) | RTX 4070 Ti 12 GB (local) | 0.04 | Self-test 40 s; stand-in scan 109 s wall-clock, 94 s for 3 traces x 57 variants (about 31 s per trace) |
