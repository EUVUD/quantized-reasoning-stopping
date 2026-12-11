# Table 2: answer-point sampling, paragraph-end P(stop), layer-group swaps, calibration set

Percy's runs for the Table 2 rows that were not yet in the repo, plus the GPTQ calibration-set script.
Scripts were drafted by Claude (Claude Code) and run by Percy on Colab (L4, vLLM 0.19.0); see the
AI-use section of the report.

| Table 2 row | Script(s) | Output in repo | Full output (Drive `10723_GenAI/`) |
|---|---|---|---|
| 4K closure gap, D_sel (BF16 vs GPTQ-W3, 320 boundaries) | `scripts/stopping/make_dsel_prompts.py` → `launch.py` → `overnight.py` → `sample4096.py`; `summarize4096.py` | `results/stopping/summary_dsel.txt`, `results/stopping/closure/{bf16,w3}.jsonl` | `outputs/proxy4096/` |
| 4K closure gap, held-out replication (350 boundaries) | `make_heldout_prompts.py` → `followup.py` → `followup_sample.py`; `compare.py` | `results/stopping/summary_followup.txt`, `results/stopping/compare_heldout.txt`, `closure/heldout_{bf16,w3}.jsonl` | `outputs/proxy4096/followup/` |
| Layer-group swap (attn / mlp / layers 0–9, 10–18, 19–27 / L27 MLP; cap 1024) | `overnight.py` (variants) → `sample4096.py`; `summarize4096.py`. L27 MLP was a second `overnight.py` run with `VARIANTS = [("layer27_mlp", [(27, "mlp")])]` set from the Colab cell (log: `results/stopping/progress_dsel.txt`) | `results/stopping/summary_dsel.txt`, `closure/{attn,mlp,layers*,layer27_mlp}.jsonl` | `outputs/proxy4096/` |
| Layer 19–27 rescue (W3 with layers 19–27 restored to BF16) | `followup.py` (`spec_followup.json`, run `rescue_top`); `compare.py` | `results/stopping/compare_rescue.txt`, `closure/rescue_top.jsonl` | `outputs/proxy4096/followup/` |
| Paragraph-end P(stop) (Spearman with sampled closure; W3 − BF16 gap) | `scripts/stop_score/stop_hazard.py` (via `run_stop_pilot.py`); `analyze_stop_score.py` | `results/stop_score/p_stop_{bf16,w3}.jsonl`, `results/stop_score/analysis.txt` | — |
| Calibration set (128 NuminaMath-1.5 sequences × 2,048 tokens) | `scripts/make_calibration.py` (Percy's Colab copy; listed in `scripts/README.md` but never committed until now) | `results/calibration/calib_gptq.manifest.json` (count, lengths, SHA256 checked against the `.meta.json` written when the set was built; the data file itself is git-ignored) | `data/calib_gptq.jsonl` |

BF16 traces that feed the boundaries files come from `scripts/generate_traces.py` (added here if `main` does not have it yet).

## Definitions
- **Boundaries.** D_sel: the 344 boundaries Tony's `proxy_validation.py` (b38f929) sampled from the
  *original* `outputs/boundaries/d_sel.jsonl` (up to 4 per trace); `make_dsel_prompts.py` copies them
  byte-for-byte into `prompts4096.jsonl`. Held-out: from `outputs/boundaries_final/heldout.jsonl`
  (rule `final`), one trace per problem, 2 boundaries per trace. Analyses drop boundaries whose prefix
  already contains `**Final Answer**` (`after_final`), leaving 320 (D_sel) and 350 (held-out).
- **Closure at cutoff c.** A continuation emits `</think>` (token 151649) within c new tokens.
  8 continuations per boundary; temperature 0.6, top_p 0.95, seed 1, prompts passed as token IDs.
- **CIs.** 95% bootstrap over problems, all boundaries of a resampled problem kept (2,000 resamples in
  `summarize4096.py`, 1,000 in `compare.py`).
- **Layer-group swap.** BF16 weights with the group's blocks taken from Tony's `gptq-w3-fake`
  checkpoint (SHA256 `569577cb…`), using David's `module_swap.py` blocks: attention =
  `input_layernorm` + q/k/v/o, MLP = `post_attention_layernorm` + gate/up/down. Swapping all 56
  blocks equals the fake-quant checkpoint exactly.
- **Paragraph-end P(stop).** Teacher-forced on BF16's trace: at each token ending in a blank line,
  P(`</think>`) + P(`**Final Answer**`). Exploratory (defined Dec 1, after the planned score failed).

## Rerunning
- Sampling: in Colab, mount Drive, then `exec(open(".../scripts/stopping/launch.py").read())`
  (D_sel runs), then `python followup.py spec_followup.json <drive>/outputs/proxy4096`.
  Paths are Colab paths (`/content/work`, `/content/drive/MyDrive/10723_GenAI`).
- Summaries: `python summarize4096.py DIR` works on either the full or the compact outputs.
- P(stop): `run_stop_pilot.py` in Colab, then
  `python analyze_stop_score.py bf16=… w3=… boundaries=… scores=… samples_bf16=… samples_w3=… traces=…`
  with Tony's `scores.jsonl` / `samples_*.jsonl` (proxy validation) and the BF16 trace files.
  `noise_ceiling.py` (run next to Tony's files) gives the split-half reliability of 8-sample closure.

## Not included / caveats
- `w3_bias2` (logit bias +2 on `</think>`) is in the compact outputs but is a pilot: it was not
  checked that vLLM applied the bias, and the +1 run never ran.
- `heldout_top` (held-out, layers 19–27 only) was cut off by a Colab disconnect; the partial file is
  in Drive only.
- The layer-19–27 group was picked as the worst of 5 groups on D_sel, so its D_sel effect is selected.
