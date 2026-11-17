# AI-use log

Report Section 6 must state which parts used AI, which tools, how, what was
primarily human, and how we checked the result. Add a row whenever AI helps
with something substantial.

| Date | Person | Tool | Task | What the AI did | What we did ourselves | How we checked it |
| --- | --- | --- | --- | --- | --- | --- |
| 2026-11-15 | David | Claude | Midway work plan, kickoff checklist, repo skeleton | Drafted the plan, settings checklist and this repo's layout | Chose the scope (replication only), roles and settings at the kickoff | Team reviewed at the kickoff |
| 2026-11-16 | David | Claude Code | Build and check the AWQ 3-bit model | Read the installed llm-compressor 0.10.0.5 and vLLM 0.19.0 source; wrote `scripts/quantize_awq.py` and `scripts/check_quantized.py`; ran the BF16 smoke test, the quantization and the checks; traced why vLLM cannot load 3-bit weights | Set the recipe in `configs/` with the team; reviewed `quantize_awq.py` and its block-by-block explanation before it ran; approved keeping llm-compressor's defaults (duo scaling, no clipping search); reviewed `check_quantized.py` before commit | Checks 1–3 in `check_quantized.py` (coverage, at most 8 values per group, vLLM answers 5 problems); confirmed the vLLM error by running its config parser on the real checkpoint |
