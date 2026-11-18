# AI-use log

Report Section 6 must state which parts used AI, which tools, how, what was
primarily human, and how we checked the result. Add a row whenever AI helps
with something substantial.

| Date | Person | Tool | Task | What the AI did | What we did ourselves | How we checked it |
| --- | --- | --- | --- | --- | --- | --- |
| 2026-11-15 | David | Claude | Midway work plan, kickoff checklist, repo skeleton | Drafted the plan, settings checklist and this repo's layout | Chose the scope (replication only), roles and settings at the kickoff | Team reviewed at the kickoff |
| 2026-11-16 | David | Claude Code | Build and check the AWQ 3-bit model | Read the installed llm-compressor 0.10.0.5 and vLLM 0.19.0 source; wrote `scripts/quantize_awq.py` and `scripts/check_quantized.py`; ran the BF16 smoke test, the quantization and the checks; traced why vLLM cannot load 3-bit weights | Set the recipe in `configs/` with the team; reviewed `quantize_awq.py` and its block-by-block explanation before it ran; approved keeping llm-compressor's defaults (duo scaling, no clipping search); reviewed `check_quantized.py` before commit | Checks 1–3 in `check_quantized.py` (coverage, at most 8 values per group, vLLM answers 5 problems); confirmed the vLLM error by running its config parser on the real checkpoint |
| 2026-11-17 | Tony | Claude | Write and test the GPTQ quantization script | Read the installed llm-compressor 0.10.0.5 and compressed-tensors 0.14.0.1 source for the GPTQ defaults; wrote `scripts/quantize_gptq.py` and a temporary stand-in calibration script (not committed); explained quantization, groups, scale and zero point, symmetric vs asymmetric, and GPTQ | Ran the stand-in quantization and both checks on my GPU; went through the block-by-block explanation of the script; asymmetric scheme still to be confirmed with Percy for `gptq-w4` | 196 modules quantized; checks 1–3 in `check_quantized.py` passed on the fake-quantized copy (vLLM refused the 3-bit checkpoint, as for `awq-w3`) |
