"""Exploratory stop-decision score (post hoc, Dec 1): P(stop) at paragraph ends along BF16 traces.

For each D_sel trace that Tony's proxy validation used (one per problem), and for one model at a
time (BF16 or the GPTQ-W3 fake checkpoint), this computes at every paragraph end inside <think>
(a token whose text ends in a blank line) the teacher-forced probability that the model stops
there:

    P(stop | prefix) = P(</think>) + P("**Final Answer**")

"**Final Answer**" is scored as its full token string: the 3 head tokens observed in the traces
(e.g. "**", "Final", " Answer") followed by any closing variant ("**", "**\\n", "**\\n\\n").
The prefix is run once with a KV cache; each paragraph end is then probed by cropping the cache
to that position and feeding the 3 head tokens (paragraph ends are visited last to first, so
crop() never needs a copy).

Output: one JSON line per trace with the positions and log-probabilities; the analysis (hazard,
Check 1 against W3, Check 2 against Tony's sampled closure rates) is done separately.

Needs only torch + transformers (Colab's built-in Python is fine; no vLLM).

  python stop_hazard.py --model bf16 --out OUT/bf16.jsonl  --traces-dir T --scores S --limit 2   # smoke
  python stop_hazard.py --model bf16 --out OUT/bf16.jsonl  --traces-dir T --scores S
  python stop_hazard.py --model /content/w3 --out OUT/w3.jsonl --traces-dir T --scores S
"""

import argparse
import json
import math
import time
from collections import Counter
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

BASE = "deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B"
REV = "ad9f0ae0864d7fbcd1cd905e3c6c5b069cc8b562"
CHUNK = 2048


def load_traces(traces_dir, wanted):
    traces = {}
    for f in sorted(Path(traces_dir).glob("bf16_traces_d_sel_seed*.jsonl")):
        for line in f.open():
            r = json.loads(line)
            if (r["problem_id"], r["seed"]) in wanted:
                traces[(r["problem_id"], r["seed"])] = r
    missing = wanted - set(traces)
    if missing:
        raise SystemExit(f"{len(missing)} traces not found in {traces_dir}, e.g. {sorted(missing)[:2]}")
    return traces


def stop_head(tok, traces, think_id):
    """The 3 tokens the model actually writes to open '**Final Answer**', read from the traces."""
    seen = Counter()
    for r in traces.values():
        out = r["output_token_ids"]
        end = out.index(think_id)
        text_ids = out[:end]
        # find the last occurrence of a token sequence that decodes to "**Final Answer"
        for i in range(len(text_ids) - 3, -1, -1):
            if tok.decode(text_ids[i:i + 3]).strip() == "**Final Answer":
                seen[tuple(text_ids[i:i + 3])] += 1
                break
    if not seen:
        raise SystemExit("could not find '**Final Answer' in the traces")
    head, n = seen.most_common(1)[0]
    print(f"stop head {[tok.decode([t]) for t in head]} found in {n}/{len(traces)} traces; "
          f"other variants: {[(tuple(tok.decode([t]) for t in h), c) for h, c in seen.most_common()[1:4]]}")
    return list(head)


def closing_tokens(tok):
    ids = []
    for s in ["**", "**\n", "**\n\n"]:
        e = tok.encode(s, add_special_tokens=False)
        if len(e) == 1:
            ids.append(e[0])
    print("closing variants:", [tok.decode([t]) for t in ids])
    return ids


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="'bf16' or a local checkpoint dir (e.g. the W3 fake checkpoint)")
    ap.add_argument("--traces-dir", required=True)
    ap.add_argument("--scores", required=True, help="Tony's outputs/proxy/scores.jsonl (defines the traces)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--limit", type=int, default=0, help="only the first N traces (smoke test)")
    a = ap.parse_args()

    wanted = {(r["problem_id"], r["seed"]) for r in map(json.loads, open(a.scores))}
    tok = AutoTokenizer.from_pretrained(BASE, revision=REV)
    think_id = tok.convert_tokens_to_ids("</think>")
    assert tok.decode([think_id]) == "</think>"
    traces = load_traces(a.traces_dir, wanted)
    head = stop_head(tok, traces, think_id)
    closers = closing_tokens(tok)

    if a.model == "bf16":
        model = AutoModelForCausalLM.from_pretrained(BASE, revision=REV, torch_dtype=torch.bfloat16)
    else:
        model = AutoModelForCausalLM.from_pretrained(a.model, torch_dtype=torch.bfloat16)
    model = model.cuda().eval()
    print("GPU:", torch.cuda.get_device_name(0), "| model:", a.model)

    keys = sorted(traces)[: a.limit or None]
    out_path = Path(a.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if out_path.exists():
        raise SystemExit(f"{out_path} exists; delete it to rerun")
    final_stop = []
    t0 = time.time()
    with out_path.open("w") as fh, torch.no_grad():
        for n, k in enumerate(keys, 1):
            r = traces[k]
            prompt, out = r["prompt_token_ids"], r["output_token_ids"]
            P, end = len(prompt), out.index(think_id)
            ids = prompt + out[:end]                       # everything before </think>
            para = [P + i for i in range(end) if tok.decode([out[i]]).endswith("\n\n")]
            # where the trace itself starts "**Final Answer" (positions from there on are after the stop)
            starts = [i for i in range(end - 2) if out[i:i + 3] == head]
            fa_index = P + starts[-1] if starts else None
            # Prefill in chunks so attention never builds a full L x L matrix (T4: no fused bf16 kernels).
            cache, parts = None, []          # the first chunk creates the cache
            for i in range(0, len(ids), CHUNK):
                res = model.model(input_ids=torch.tensor([ids[i:i + CHUNK]], device="cuda"),
                                  past_key_values=cache, use_cache=True)
                cache = res.past_key_values
                parts.append(res.last_hidden_state[0])
            hidden = torch.cat(parts)
            lp_think, lp_fa = {}, {}
            for p in sorted(para, reverse=True):            # last to first: crop() only shortens
                first = torch.log_softmax(model.lm_head(hidden[p]).float(), -1)
                extra = cache.get_seq_length() - (p + 1)        # keep tokens 0..p
                if extra > 0:
                    cache.crop(-extra)                          # newer transformers: crop(-n) drops n tokens
                br = model(input_ids=torch.tensor([head], device="cuda"), past_key_values=cache, use_cache=True)
                lps = torch.log_softmax(br.logits[0].float(), -1)
                lp = (first[head[0]] + lps[0, head[1]] + lps[1, head[2]]
                      + torch.logsumexp(lps[2, closers], 0)).item()
                lp_think[p], lp_fa[p] = first[think_id].item(), lp
            del res, parts, hidden, cache
            torch.cuda.empty_cache()
            positions = sorted(para)
            row = {"problem_id": k[0], "seed": k[1], "prompt_len": P, "think_index": end, "final_answer_at": fa_index,
                   "positions": positions,
                   "lp_think": [lp_think[p] for p in positions], "lp_final_answer": [lp_fa[p] for p in positions]}
            fh.write(json.dumps(row) + "\n")
            if fa_index is not None and fa_index - 1 in lp_fa:   # sanity: the paragraph end where the trace really stopped
                p = fa_index - 1
                final_stop.append(math.exp(lp_fa[p]) + math.exp(lp_think[p]))
            if n % 10 == 0 or n == len(keys):
                print(f"{n}/{len(keys)} traces, {time.time() - t0:.0f}s", flush=True)
    final_stop.sort()
    if not final_stop:
        raise SystemExit("no trace had a paragraph end right before '**Final Answer' - check the paragraph rule")
    print(f"checked {len(final_stop)}/{len(keys)} traces; ", end="")
    print(f"P(stop) at the paragraph end where the trace really stops: median {final_stop[len(final_stop)//2]:.3f} "
          f"(min {final_stop[0]:.3f}); expect high for bf16")


if __name__ == "__main__":
    main()
