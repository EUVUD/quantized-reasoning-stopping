"""Stopping score at each boundary: h_M(b) and the gap G_Q (midway report, Section 4.2).

At a boundary b both models read the same BF16 prefix, so a difference between them is in the
decision to stop, not in the reasoning so far. Stop markers S are </think>, **Final Answer** and
Therefore; continuation markers C are Wait, But and Hmm. A marker's probability is the product of
its tokens' conditional probabilities; P_M(S | b) sums them over S, P_M(C | b) over C, and

    h_M(b) = P_M(S | b) / (P_M(S | b) + P_M(C | b))
    G_Q    = mean over b in B of log(h_BF16(b) / h_Q(b))       (> 0: Q is less willing to stop)

As for KL (report Section 4.3), G_Q averages over the boundaries of a problem's traces first,
then over problems (module_swap.variant_means). Everything is kept in log space: log h_M(b) =
log P(S) - log(P(S) + P(C)), so tiny probabilities do not underflow.

Tokens (checked by marker_paths, the marker-list check, on every run):
  - </think> is one added token. Therefore, Wait, But and Hmm are one token each, spelled with or
    without a leading space ("Wait" after ".\\n\\n", " Wait" after ". "). Both spellings are the
    same marker, so their probabilities add.
  - **Final Answer** is four tokens: "**" (or " **"), "Final", " Answer", "**". In the traces a
    line break follows, which the tokenizer merges into the last token, so the last factor adds
    the probabilities of "**", "**\\n" and "**\\n\\n".
  - No marker is a prefix of another in its own set and none is in both sets, so the report's
    prefix and conflict rules remove nothing. Every path also starts with a token of its own, so
    no probability is counted twice.

One forward pass per variant ("tree attention"). The probability of "Final" after "**" needs the
model to read "**" after the boundary: a plain implementation runs one more forward pass per
boundary (about 72 per trace). Instead, each boundary's forced tokens ("**", "Final", " Answer",
and the " **" spelling) are appended after the trace. Their position ids continue from their
boundary, and the attention mask lets them see only the trace up to their boundary and the
earlier tokens of their own branch. The trace's own tokens never see the branches, so one pass
gives every factor at every boundary, and the logits at the boundaries (KL reads them too) are
unaffected by the branches. They do differ from a plain pass over the trace alone in the last
bf16 digits, because the sequence is longer and the matrix kernels round differently for another
shape; ref and variants of the scan share this pass and its shapes, so G_Q and KL are still
exactly 0 with nothing swapped. --self-test checks that the branches do not
leak (bit-exact) and compares every marker with one plain pass per boundary.

BF16 traces always write "**Final Answer**", one line with the boxed answer, then </think> (1,462 of
1,462 closed MATH-500 outputs, seeds 0-2; all 260 usable D_sel traces, always with "**\\n" as the
closing token). Boundaries from that line on come after the model has already stopped: 2 per
trace in the D_sel boundaries file. final_from() gives the first of them (None if the line is
missing), so the analysis can keep or drop them without rerunning anything.

Usage:
  python scripts/scorer.py --self-test                                   # BF16 only
  python scripts/scorer.py --self-test --quant checkpoints/gptq-w3-fake  # also G_Q of the W3 model
The 56 variants are scored inside the module scan: python scripts/module_swap.py ... --gq

Tool defaults we override: as in module_swap.py (bfloat16, use_cache=False, logits_to_keep), plus
explicit position_ids and a 4D boolean attention mask (True = may attend). transformers 4.57 hands
a 4D mask to SDPA unchanged; the eager implementation would add it instead, so forward() requires
SDPA, and the self-test checks the whole construction against plain forward passes.
"""
import argparse
import os
import time

import torch
import yaml
from transformers import AutoModelForCausalLM, AutoTokenizer

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
THINK_END = "</think>"
FINAL = "**Final Answer**"
STOP = [THINK_END, FINAL, "Therefore"]     # report Section 4.2
CONTINUE = ["Wait", "But", "Hmm"]


def marker_paths(tok):
    """The marker-list check. Returns {marker: [(forced, last), ...]}, the marker's token paths.

    A path's probability is P(forced[0] | b) * P(forced[1] | b, forced[0]) * ... times the sum of
    P(t | b, forced) over t in `last`; a marker's probability is the sum over its paths. A marker
    with no forced tokens is one token, any spelling in `last`.
    """
    def one(text):
        ids = tok.encode(text, add_special_tokens=False)
        assert len(ids) == 1, f"marker check: {text!r} is {len(ids)} tokens ({ids}), expected 1"
        return ids[0]

    paths = {}
    for m in STOP + CONTINUE:
        if m == THINK_END:
            paths[m] = [((), (one(m),))]
        elif m == FINAL:
            last = (one("**"), one("**\n"), one("**\n\n"))
            paths[m] = []
            for lead in ("", " "):
                ids = tok.encode(lead + m, add_special_tokens=False)
                assert len(ids) == 4 and ids[3] == last[0], f"marker check: {lead + m!r} is {ids}"
                paths[m].append((tuple(ids[:3]), last))
        else:
            paths[m] = [((), (one(m), one(" " + m)))]

    # Report rules: within a set, a marker that extends another is dropped; markers in both sets
    # are removed. Neither happens with these lists; the asserts keep it that way if they change.
    for group in (STOP, CONTINUE):
        assert not any(a != b and b.startswith(a) for a in group for b in group), group
    assert not set(STOP) & set(CONTINUE)
    firsts = [t for ps in paths.values() for forced, last in ps for t in (forced[:1] or last)]
    assert len(firsts) == len(set(firsts)), "two marker paths start with the same token"
    return paths


def branches_of(paths):
    """The distinct forced-token sequences, in a fixed order: one branch per sequence per boundary."""
    return sorted({forced for ps in paths.values() for forced, _ in ps if forced})


def tree_inputs(input_ids, positions, branches, device):
    """The trace followed by every boundary's branches: token ids, position ids, attention mask.

    Returns (ids [T], position_ids [T], mask [1, 1, T, T] with True = may attend, where), where
    where[j] is a [len(positions), len(branches[j])] tensor holding the sequence index of each
    token of branch j, one row per boundary.
    """
    n_trace = len(input_ids)
    pos = torch.as_tensor(positions, device=device)
    total = n_trace + len(positions) * sum(map(len, branches))
    ids = torch.empty(total, dtype=torch.long, device=device)
    ids[:n_trace] = torch.as_tensor(input_ids, device=device)
    position_ids = torch.arange(total, device=device)        # the branches' entries are replaced below
    # Causal over everything, built in place (one T x T allocation: traces reach ~19.4k tokens).
    # The trace's rows are then right: they never see the branches, which come after them. The
    # branch rows are cleared and rebuilt below.
    mask = torch.ones(total, total, dtype=torch.bool, device=device).tril_()
    mask[n_trace:] = False
    trace_cols = torch.arange(n_trace, device=device)
    where, start = [], n_trace
    for branch in branches:
        n = len(branch)
        idx = start + torch.arange(len(positions) * n, device=device).view(len(positions), n)
        start += idx.numel()
        ids[idx] = torch.as_tensor(branch, device=device)                        # same tokens at every boundary
        position_ids[idx] = pos[:, None] + 1 + torch.arange(n, device=device)    # as if written right after b
        # A branch token sees the trace up to and including its boundary...
        mask[idx.reshape(-1), :n_trace] = trace_cols[None, :] <= pos.repeat_interleave(n)[:, None]
        # ...and its own branch up to itself; never another boundary's branch.
        for a in range(n):
            for c in range(a + 1):
                mask[idx[:, a], idx[:, c]] = True
        where.append(idx)
    return ids, position_ids, mask[None, None], where


def log_h(marker_logp):
    """log h_M(b) from {marker: [P] log-probabilities}: log P(S) - log(P(S) + P(C))."""
    lp_s = torch.stack([marker_logp[m] for m in STOP]).logsumexp(0)
    lp_c = torch.stack([marker_logp[m] for m in CONTINUE]).logsumexp(0)
    return lp_s - torch.logaddexp(lp_s, lp_c)


@torch.no_grad()
def tree_logits(model, input_ids, positions, branches):
    """bf16 logits at the boundaries, then at every token of every branch (in tree_inputs order)."""
    assert model.config._attn_implementation == "sdpa", \
        f"the tree mask is a boolean SDPA mask; model uses {model.config._attn_implementation}"
    ids, position_ids, mask, where = tree_inputs(input_ids, positions, branches, model.device)
    keep = torch.cat([torch.as_tensor(positions, device=model.device)] + [w.reshape(-1) for w in where])
    return model(input_ids=ids[None], position_ids=position_ids[None], attention_mask=mask,
                 logits_to_keep=keep, use_cache=False).logits[0]


@torch.no_grad()
def forward(model, input_ids, positions, paths, chunk=512):
    """One forward pass over the trace and its branches.

    Returns (logp, log_h, marker_logp):
      logp         [P, vocab] float32 next-token log-probs at the boundaries, the same quantity as
                   module_swap.next_token_logprobs (KL uses it; the longer sequence rounds
                   differently in bf16, so values differ from a plain pass in the last digits);
      log_h        [P] log h_M(b);
      marker_logp  {marker: [P] log-probability of the marker at each boundary}.
    """
    branches = branches_of(paths)
    n_pos = len(positions)
    logits = tree_logits(model, input_ids, positions, branches)
    # float32 before log_softmax, as in module_swap.next_token_logprobs.
    logp = logits[:n_pos].float().log_softmax(-1)

    # Branch rows need only a few vocabulary entries: normalize them in chunks and keep those.
    cols = sorted({t for ps in paths.values() for forced, last in ps if forced for t in forced[1:] + last})
    col = {t: i for i, t in enumerate(cols)}
    cols_t = torch.as_tensor(cols, device=logits.device)
    picked = torch.cat([c.float().log_softmax(-1)[:, cols_t] for c in logits[n_pos:].split(chunk)])
    per_branch, offset = {}, 0
    for branch in branches:
        size = n_pos * len(branch)
        # [P, len(branch), len(cols)]: row a holds the log-probs of the token after branch[a]
        per_branch[branch] = picked[offset:offset + size].view(n_pos, len(branch), len(cols))
        offset += size

    marker_logp = {}
    for m, ps in paths.items():
        terms = []
        for forced, last in ps:
            if not forced:
                terms.append(logp[:, list(last)].logsumexp(-1))
                continue
            rows = per_branch[forced]
            lp = logp[:, forced[0]]                       # P(forced[0] | b), from the boundary itself
            for a in range(1, len(forced)):
                lp = lp + rows[:, a - 1, col[forced[a]]]  # P(forced[a] | b, forced[:a])
            lp = lp + rows[:, -1, [col[t] for t in last]].logsumexp(-1)
            terms.append(lp)
        marker_logp[m] = torch.stack(terms).logsumexp(0)
    return logp, log_h(marker_logp), marker_logp


def final_from(input_ids, positions, paths):
    """Index into `positions` of the first boundary at or after the "**Final Answer**" line, or None.

    The line is the last "**Final Answer" in the sequence (the one the model went on to close
    </think> after). The boundary just before it (the end of the previous sentence) is where the
    model decided to stop, so it is not counted as after the line. It can be 0: in 15 of the 248
    D_sel traces the answer sentence is the boxed line under the header itself.
    """
    heads = {forced for forced, _ in paths[FINAL]}
    start = next((i for i in range(len(input_ids) - 3, -1, -1) if tuple(input_ids[i:i + 3]) in heads), None)
    if start is None:
        return None
    return next((k for k, p in enumerate(positions) if p >= start), None)


# ----------------------------------------------------------------------------- self-test

SAMPLE_PROBLEM = "What is $3 + 5$?"
SAMPLE_THINKING = ("Okay, so I need to add 3 and 5. 3 + 5 = 8. So the answer is 8.\n\n"
                   "Wait, let me double-check: 5 + 3 = 8. Yes, that's right.\n\n"
                   "**Final Answer**\nThe answer is \\boxed{8}.\n")


def sample_trace(tok, cfg, thinking=SAMPLE_THINKING):
    """Prompt built as in generate.py, then the thinking (no </think>, as in the boundaries file).

    Positions: the last token of each sentence, i.e. tokens ending in a period or a line break,
    from the first one on (the boundaries file starts at the answer sentence instead).
    """
    content = SAMPLE_PROBLEM + "\n\n" + cfg["prompt"]["instruction"]
    prompt = tok.apply_chat_template([{"role": "user", "content": content}], tokenize=True,
                                     add_generation_prompt=True)
    ids = prompt + tok.encode(thinking, add_special_tokens=False)
    pieces = tok.convert_ids_to_tokens(ids)
    positions = [i for i in range(len(prompt), len(ids)) if pieces[i].endswith((".", "Ċ"))]
    return ids, positions, len(prompt)


def reference(model, input_ids, positions, paths):
    """The definition, computed the slow way: for each boundary and marker path, one forward pass
    over prefix + forced tokens, no branches (tree_logits with no branches: the same code path as
    the tree pass, only without the branches). Returns {marker: [P]}."""
    out = {m: [] for m in paths}
    for p in positions:
        prefix = list(input_ids[:p + 1])
        for m, ps in paths.items():
            total = None
            for forced, last in ps:
                seq = prefix + list(forced)
                reads = list(range(p, p + len(forced) + 1))   # the boundary, then each forced token
                lp = tree_logits(model, seq, reads, []).float().log_softmax(-1)
                val = sum(lp[a, forced[a]] for a in range(len(forced))) + lp[-1, list(last)].logsumexp(-1)
                total = val if total is None else torch.logaddexp(total, val)
            out[m].append(total)
    return {m: torch.stack(v) for m, v in out.items()}


def self_test(model, tok, cfg, quant_dir=None):
    from module_swap import next_token_logprobs, kl
    paths = marker_paths(tok)
    print("PASS: marker-list check")
    for m, ps in paths.items():
        shown = [(tok.convert_ids_to_tokens(list(f)), tok.convert_ids_to_tokens(list(l))) for f, l in ps]
        print(f"  {'S' if m in STOP else 'C'} {m!r}: {shown}")

    ids, positions, n_prompt = sample_trace(tok, cfg)
    logp, lh, mlp = forward(model, ids, positions, paths)

    # 1. Deterministic, like module_swap's forward pass: otherwise every G_Q carries a noise floor.
    logp2, lh2, _ = forward(model, ids, positions, paths)
    assert torch.equal(logp, logp2) and torch.equal(lh, lh2), "tree forward pass not deterministic"

    # 2. The branches do not leak into the trace. Exact test: change every branch token and the
    #    logits at the boundaries must stay bit-for-bit the same (same shapes, same kernels; masked
    #    keys contribute exactly zero). Compared with a plain pass over the trace alone the values
    #    differ a little, because a longer sequence rounds differently in bf16 (step 3); that is
    #    reported, not asserted.
    branches = branches_of(paths)
    n = len(positions)
    real = tree_logits(model, ids, positions, branches)
    other = tree_logits(model, ids, positions, [tuple(t + 1 for t in b) for b in branches])
    assert torch.equal(real[:n], other[:n]), "branch tokens change the logits at the boundaries: the mask leaks"
    assert not torch.equal(real[n:], other[n:]), "changing the branch tokens changed nothing in the branches"
    plain = next_token_logprobs(model, ids, positions)
    k = kl(plain, logp)
    print(f"PASS: branches do not leak (boundary logits bit-identical when the branch tokens change). "
          f"Tree vs plain pass (another sequence length, bf16 rounding): max KL {k.max():.2e}, "
          f"mean {k.mean():.2e}")
    assert k.max() < 1e-2, "tree and plain passes disagree by more than bf16 rounding"

    # 3. Every marker matches the slow definition. A sequence of another length rounds differently
    #    in bf16 (the matrix kernels depend on the shape; on this model the log-probs move by up to
    #    ~0.17 nats), so the single-token markers (read from the trace's own rows, which step 2
    #    showed the branches cannot touch) measure that rounding; **Final Answer**, read from the
    #    branch rows, must stay within it. A wrong mask or position id would be off by whole nats.
    #    The scan is not affected: ref and variants run the same sequence, so the same shapes.
    ref = reference(model, ids, positions, paths)
    worst = {m: (ref[m] - mlp[m]).abs().max().item() for m in paths}
    noise = max(d for m, d in worst.items() if m != FINAL)
    print("max |log P(marker) diff| vs one forward pass per boundary: "
          + ", ".join(f"{m} {d:.3f}" for m, d in worst.items()))
    assert worst[FINAL] <= 2 * noise + 0.05, f"**Final Answer** off by {worst[FINAL]:.3f}, rounding is {noise:.3f}"
    assert max(worst.values()) < 0.5, worst
    d_h = (log_h(ref) - lh).abs()
    print(f"log h: max diff {d_h.max():.3f}, mean diff {d_h.mean():.4f}")
    assert d_h.max() < 0.5

    # 4. The "**Final Answer**" line: the boundary before it is where BF16 stops.
    k_final = final_from(ids, positions, paths)
    assert k_final is not None and k_final > 0
    print("boundary | sentence end | log P(S) | log P(C) | h")
    for i, p in enumerate(positions):
        lp_s = torch.stack([mlp[m][i] for m in STOP]).logsumexp(0).item()
        lp_c = torch.stack([mlp[m][i] for m in CONTINUE]).logsumexp(0).item()
        tag = "  <- after **Final Answer**" if i >= k_final else ""
        print(f"  {i:2d} | {tok.decode(ids[max(n_prompt, p - 5):p + 1])!r:28} | {lp_s:7.2f} | "
              f"{lp_c:7.2f} | {lh[i].exp():.3f}{tag}")
    # Not asserted (a property of the model, not of the code), but worth a look: h should be high
    # at boundary k_final - 1, where this trace writes **Final Answer** next.
    print(f"PASS: every marker matches one pass per boundary within bf16 rounding; first boundary "
          f"after **Final Answer** is {k_final}")

    # 5. Time and memory at D_sel sizes (boundaries file: median 2,445 tokens and 77 boundaries,
    #    maximum 18,675 tokens and 704 boundaries); the scan runs this 57 times per trace. If the
    #    largest case runs out of memory, SDPA fell back to its math kernel for the custom mask.
    unit = SAMPLE_THINKING.split("**Final")[0]
    for n_target, n_bound in ((2445, 77), (18675, 704)):
        reps = max(1, n_target // len(tok.encode(unit, add_special_tokens=False)))
        long_ids, long_pos, _ = sample_trace(tok, cfg, unit * reps)
        long_pos = long_pos[-n_bound:]
        torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats()
        t0 = time.time()
        forward(model, long_ids, long_pos, paths)
        torch.cuda.synchronize(); t_tree = time.time() - t0
        peak = torch.cuda.max_memory_allocated() / 2**30
        t0 = time.time()
        next_token_logprobs(model, long_ids, long_pos)
        torch.cuda.synchronize(); t_plain = time.time() - t0
        print(f"speed: {len(long_ids)} tokens, {len(long_pos)} boundaries: tree {t_tree:.2f} s "
              f"(peak {peak:.1f} GiB), plain {t_plain:.2f} s")

    # 6. G_Q of the whole quantized model on the sample, swapped in the way the scan does it.
    if quant_dir:
        from module_swap import load_quant_weights, variant
        n_layers = model.config.num_hidden_layers
        quant = load_quant_weights(quant_dir, n_layers)
        with variant(model, quant, None, "none", n_layers):
            _, lh_none, _ = forward(model, ids, positions, paths)
        assert torch.equal(lh_none, lh), "nothing swapped must give G_Q exactly 0"
        with variant(model, quant, None, "all", n_layers):
            _, lh_q, _ = forward(model, ids, positions, paths)
        g = lh - lh_q
        print(f"PASS: G_Q 0 with nothing swapped. Whole {os.path.basename(quant_dir.rstrip('/'))} on the "
              f"sample: G_Q {g.mean():.3f} over {len(positions)} boundaries "
              f"({g[:k_final].mean():.3f} before **Final Answer**)")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--self-test", action="store_true", help="marker check and tree vs plain forward passes")
    ap.add_argument("--quant", help="fake-quant checkpoint for the self-test's G_Q check")
    args = ap.parse_args()
    if not args.self_test:
        ap.error("scoring runs inside module_swap.py --gq and proxy_validation.py; use --self-test here")
    cfg = yaml.safe_load(open(os.path.join(REPO, "configs", "generation.yaml")))
    tok = AutoTokenizer.from_pretrained(cfg["model_id"])
    model = AutoModelForCausalLM.from_pretrained(cfg["model_id"], dtype=torch.bfloat16).to("cuda").eval()
    self_test(model, tok, cfg, args.quant)


if __name__ == "__main__":
    main()
