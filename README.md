# Stopping Damage in Quantized Reasoning Models

10-423/623/723 Generative AI (Fall 2026) course project by Percy, Tony and David.

Quantized reasoning models think longer than the full-precision model and hit the output
cap more often. We ask whether a few modules control stopping, and whether giving those
modules an extra bit helps at the same memory budget.

- **Model:** `deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B`
- **Test set:** MATH-500, all 500 problems, seeds 0, 1, 2
- **Mixed models:** GPTQ 3-bit everywhere, with chosen blocks (one layer's attention or
  MLP) restored to GPTQ 4-bit, at an average of at most 3.25 bits per weight

## Results

| Model | Name in `results/` | 4-bit blocks (of 56) | Mean output tokens | Accuracy % | Hit the cap % |
| --- | --- | ---: | ---: | ---: | ---: |
| BF16 (reference) | `bf16` | | 5,664 | 83.7 | 2.7 |
| GPTQ 4-bit | `gptq-w4` | | 5,734 | 83.5 | 1.7 |
| GPTQ 3-bit | `gptq-w3` | | 7,159 | 77.5 | 7.4 |
| AWQ 3-bit | `awq-w3` | | 15,187 | 51.7 | 33.3 |
| **3.25 bits, blocks ranked by a module scan** | | | | | |
| KL to BF16 | `mixed-kldown-3.25` | 32 | 6,345 | 81.3 | 5.0 |
| Stopping score dR (primary) | `mixed-stop-3.25` | 22 | 5,915 | 80.4 | 4.3 |
| dR with K/(C+K) | `mixed-drk-3.25` | 16 | 6,454 | 77.7 | 5.3 |
| dR as log(C/K) | `mixed-drlog-3.25` | 20 | 5,274 | 81.1 | 2.4 |
| Planned stopping score G_Q (h_M) | `mixed-hm-3.25` | 18 | 5,801 | 78.5 | 3.5 |
| **3.25 bits, controls** | | | | | |
| Last layers first | `mixed-last-3.25` | 14 | 7,171 | 77.7 | 7.5 |
| Random draw 1 | `mixed-randdev0-3.25` | 18 | 7,523 | 77.5 | 8.4 |
| Random draw 2 | `mixed-randdev1-3.25` | 12 | 7,372 | 77.7 | 7.9 |

An output that hits the 32,768-token cap counts as wrong and as 32,768 tokens. Each
`results/{name}_summary.json` has bootstrap 95% intervals.

**What the table shows**

- At the same budget, *which* blocks get the extra bit matters. The random and
  last-layers-first models are about as long and as accurate as uniform 3-bit. All five
  scan-ranked models produce shorter outputs.
- Whether a stopping score beats plain KL is **not settled**. Our planned score failed its
  validation, dR was designed afterwards, and its three formulas give different results.

**dR** is measured with one block at 3 bits and the rest at BF16, at sentence ends after the
answer has appeared. C is the next-token probability of reconsidering words (Wait, But,
Alternatively, Hmm, Perhaps, Maybe, However) and K that of concluding words (So, Therefore,
Thus, Hence, Final). dR is the mean change in log C/(C+K) from BF16, over the sentence ends
where C+K is at least 0.05 in BF16.

**Read with care**

- The 3-bit and mixed models are fake-quantized (rounded, then stored as BF16), because
  vLLM could not load our 3-bit checkpoints. "Bits" are nominal: we make no memory or speed
  claims.
- The GPTQ 4-bit row runs on vLLM's packed 4-bit format, not fake-quantized.
- `mixed-kl-3.25` and `mixed-klfinal-3.25` in `results/` are earlier KL-ranked models from a
  different scan (upgrading one block of the 3-bit model). The table above replaces them.

## Setup

Needs Linux, an NVIDIA GPU (we used 12 GB), [uv](https://docs.astral.sh/uv/) and a C compiler.

```bash
bash scripts/setup_env.sh
source .venv/bin/activate
export SHARED_DIR=$HOME/qrs_shared   # checkpoints and outputs go here
```

## Reproducing

Settings come from `configs/`. Details of every script are in
[scripts/README.md](scripts/README.md).

### 1. Baseline models

GPTQ needs the calibration file `data/calib_gptq.jsonl`, built by `scripts/make_calibration.py`
(128 BF16 traces on NuminaMath-1.5 problems, 2,048 tokens each; the file itself is in the shared folder).

python scripts/make_calibration.py --output $SHARED_DIR/data/calib_gptq.jsonl

```bash
C=$SHARED_DIR/checkpoints
python scripts/quantize_gptq.py --bits 4
python scripts/quantize_gptq.py --bits 3
python scripts/quantize_awq.py
```

Check each model, and write the fake-quantized copies that vLLM and the module scan read:

```bash
python scripts/check_quantized.py --ckpt $C/gptq-w4 --bits 4 --group-size 128 --fake-quant
python scripts/check_quantized.py --ckpt $C/gptq-w3 --bits 3 --group-size 128 --fake-quant
python scripts/check_quantized.py --ckpt $C/awq-w3 --bits 3 --group-size 128 --fake-quant
```

Generate (repeat for each model and for seeds 0, 1, 2), then grade:

```bash
python scripts/generate.py --model-name bf16 --seed 0 --resume
python scripts/generate.py --model-name gptq-w3 --model $C/gptq-w3-fake --seed 0 --resume
python scripts/grade.py
```

### 2. Module scan and rankings

Make the problem sets and the BF16 traces, then find the sentence ends after the answer:

```bash
python scripts/make_problem_sets.py
T=$SHARED_DIR/traces; O=$SHARED_DIR/outputs
for split in d_sel heldout; do
  python scripts/generate_traces.py --problems data/problem_sets/$split.jsonl --split $split \
      --seeds 0 1 2 --output-dir $T
  python scripts/make_boundaries.py --traces-dir $T --split $split --out $O/boundaries/$split.jsonl
done
```

Scan D_sel, write one ranking file per 3.25-bit model, and check the ranking on the
held-out problems:

```bash
python scripts/modscan.py --quant $C/gptq-w3-fake --boundaries $O/boundaries/d_sel.jsonl \
    --out $O/scan/d_sel.jsonl
python scripts/make_rankings.py --scan $O/scan/d_sel.jsonl --ckpt $C/gptq-w3-fake \
    --out-dir $O/rankings
python scripts/modscan.py --quant $C/gptq-w3-fake --boundaries $O/boundaries/heldout.jsonl \
    --out $O/scan/heldout.jsonl --one-trace-per-problem
python scripts/heldout_check.py --dsel $O/scan/d_sel.jsonl --heldout $O/scan/heldout.jsonl
```

The h_M ranking (`mixed-hm-3.25`) needs its own scan, because h_M's markers (`</think>`,
`**Final Answer**`, Therefore; Wait, But, Hmm) are not in the `modscan.py` file:

```bash
python scripts/module_swap.py --quant $C/gptq-w3-fake --boundaries $O/boundaries/d_sel.jsonl \
    --out $O/scan/d_sel_gq.jsonl --gq
python scripts/make_hm_ranking.py --scan $O/scan/d_sel_gq.jsonl --ckpt $C/gptq-w3-fake \
    --out $O/rankings/hm.json
```

### 3. Mixed models and the comparison

Repeat for each ranking (`stop`, `kldown`, `drk`, `drlog`, `hm`, `last`, `randdev0`, `randdev1`)
and for seeds 0, 1, 2:

```bash
python scripts/build_mixed.py --low $C/gptq-w3-fake --high $C/gptq-w4-fake \
    --benefit $O/rankings/stop.json --budget 3.25 --out $C/mixed-stop-3.25
python scripts/check_quantized.py --ckpt $C/mixed-stop-3.25 --bits 4 --group-size 128
python scripts/generate.py --model-name mixed-stop-3.25 --model $C/mixed-stop-3.25 --seed 0 --resume
python scripts/grade.py --models mixed-stop-3.25
```

Then compare all models (this also runs on the committed `results/` alone):

```bash
python scripts/compare_models.py
```

Traces and answers are sampled, so a fresh run can differ somewhat, including in which
blocks are chosen. Even from the same traces, rebuilding the D_sel boundaries changed 3 of
247 of them (the model's check of each answer sentence can come out differently). The
traces, boundaries and scan files we used are in the team's shared folder.

### 4. Length probes (post hoc)

After h_M failed its validation we fixed a pass rule (2026-12-01) and trained two ridge
probes on BF16 hidden states from 300 more MATH train problems (D_probe, in neither D_sel
nor the held-out set): a boundary probe for the thinking tokens left after a sentence end,
and a question probe for the output length from the prompt (after Sheng et al. 2025). Both
read the 3-bit model's states with the BF16 weights. On the 726 held-out boundaries, given
the distance to the `**Final Answer**` line, the boundary probe still tracks how often
sampled continuations stop (partial Spearman rho +0.30 for BF16, +0.37 for 3-bit), but its
BF16 minus 3-bit difference does not track the difference in stopping (rho +0.07,
95% interval [-0.01, +0.15]), so the pre-registered check fails. The question probe
predicts 3-bit outputs 46% shorter than BF16; they are 22% longer (geometric means).
Numbers are in `results/probe/report.json`.

The script reads fixed paths in the repository: `outputs/boundaries_final/`,
`checkpoints/gptq-w3-fake`, the MATH-500 outputs of `bf16` and `gptq-w3` in `outputs/`, and
the held-out continuations from `proxy_validation.py`:

```bash
python scripts/proxy_validation.py score --boundaries outputs/boundaries_final/heldout.jsonl \
    --quant checkpoints/gptq-w3-fake --out-dir outputs/proxy_heldout --before-final-only
python scripts/proxy_validation.py sample --out-dir outputs/proxy_heldout --model-name bf16
python scripts/proxy_validation.py sample --out-dir outputs/proxy_heldout --model-name gptq-w3 \
    --model checkpoints/gptq-w3-fake
python scripts/length_probe.py select --n 300
python scripts/length_probe.py generate
for s in d_sel probe heldout math500; do python scripts/length_probe.py features --set $s; done
python scripts/length_probe.py train
python scripts/length_probe.py report
```

### 5. Stopping from the answer point (sampling)

From the same BF16 prefix, 8 continuations per boundary (up to 4,096 tokens) for BF16, GPTQ-W3,
and BF16 with one group of blocks swapped to 3 bits; closure = the continuation writes `</think>`.
Run in Colab (paths in the scripts are Colab paths):

```bash
python scripts/stopping/make_dsel_prompts.py outputs/proxy/scores.jsonl /content/work/prompts4096.jsonl
python scripts/stopping/overnight.py $SHARED_DIR/outputs/proxy4096        # BF16, W3, attn, MLP, layer groups
python scripts/stopping/followup.py RUNS.json $SHARED_DIR/outputs/proxy4096  # held-out, layers 19-27 rescue; RUNS.json format in followup.py's docstring
python scripts/stopping/summarize4096.py $SHARED_DIR/outputs/proxy4096
```

Paragraph-end P(stop) (post hoc): `scripts/stop_score/stop_hazard.py` for each model, then
`analyze_stop_score.py`.

## Not in this repository

- **Data, checkpoints and generated outputs.** They are too large for git and live in the
  team's shared folder.
- **Exploratory scripts** for stopping scores we tried and dropped (the paragraph-end P(stop) score
  reported in Table 2 is in `scripts/stop_score/`).

## Layout

```
configs/    agreed settings: generation and quantization
scripts/    all code in this repository
results/    per-output grades, per-model summaries, the probe results and the h_M validation
docs/       GPU log and AI-use log
data/       calibration set and problem sets (not committed)
```

## Working rules

- `configs/` changes only by team agreement, noted in the commit message.
- `requirements.txt` holds exact pinned versions.
- Work on your own branch (`percy/...`, `tony/...`, `david/...`) and open a pull request.
- Log GPU jobs in [docs/gpu_log.md](docs/gpu_log.md) and AI assistance in
  [docs/ai_use_log.md](docs/ai_use_log.md). Much of the code was drafted with Claude Code;
  the log says what was drafted and how it was checked.
