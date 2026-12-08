"""Find each BF16 trace's answer sentence and the stopping boundaries after it (report Section 4.2).

Reads Percy's BF16 traces, TRACES_DIR/bf16_traces_{split}_seed{seed}.jsonl (+ .meta.json), and
the gold answers in data/problem_sets/{split}.jsonl. Writes the boundaries file that
module_swap.py and the stopping scorer read: one JSON object per usable trace.

Rules (proposed by David to the team on 2026-11-27, not yet agreed):
 1. Usable trace: graded correct (so not truncated) and closing </think>. All three seeds are
    used; analyses average within each problem first, then over problems.
 2. Sentences: the thinking text (before the first </think>) is split after . ? ! followed by
    whitespace, and at every line break, never inside $...$, $$...$$, \\(...\\) or \\[...\\].
 3. Answer sentence: the first sentence that
    (a) contains the gold answer according to math-verify, ignoring math copied unchanged from
        the problem, and (--rule final, the default since the Nov 30 audit) the gold is the
        sentence's final stated value: the right-hand side after its last "=", "is", "equals",
        ... carries no more operators than the gold itself, so "(2/5) * 25" or "1 - 1" no longer
        count, and Unicode or plain-text math is converted to LaTeX first; and
    (b) is confirmed by a forced answer: cut the trace after the sentence, append FORCE and let
        the BF16 model fill in the box greedily; the box must hold the gold answer.
    On the first usable trace of each of 94 D_sel problems, (a) alone picks a different
    sentence than (a) + (b) in 30 traces (restatements, unevaluated expressions), and (b)
    alone would accept lucky guesses: 25 traces already answer right after their first
    sentence. Forced answers follow Caldarella et al. (2026, "Thinking Past the Answer") and
    DEER (Yang et al., 2025).
 4. Boundaries: the end of the answer sentence and of every later sentence before </think>.
    Traces without a confirmed answer sentence are skipped.
 5. A boundary's position is the index in input_ids of the sentence's last token: the last token
    that ends at or before the start of the next sentence. When the tokenizer merges the final
    punctuation with the line break after it (".\\n\\n"), that merged token is the one.

Output fields: problem_id, seed, input_ids (prompt + thinking tokens, without </think>),
positions, answer_index (sentence number of the answer sentence), answer_sentence,
n_sentences, n_probes (forced answers tried). A .meta.json next to it records inputs and counts.

Usage:
  python scripts/make_boundaries.py --self-test
  python scripts/make_boundaries.py --traces-dir DIR --split d_sel --out FILE.jsonl

Tool defaults we override: from_pretrained loads in bfloat16; generate() decodes greedily
(do_sample=False instead of the model's sampling settings) for at most MAX_ANSWER_TOKENS tokens.
"""
import argparse
import bisect
import hashlib
import json
import os
import re
import subprocess
import time

import torch
import yaml
from math_verify import parse, verify
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.models.gpt2.tokenization_gpt2 import bytes_to_unicode

from check_quantized import last_boxed  # the same "last complete \boxed{}" as grading
from grade import as_boxed               # the same parsing of a boxed answer as grading

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
THINK_END = "</think>"
FORCE = "</think>\n\n**Final Answer**\n\\boxed{"  # a "\n" goes first when the cut is mid-line
MAX_ANSWER_TOKENS = 40
MATH = {"$$": "$$", "$": "$", "\\(": "\\)", "\\[": "\\]"}  # opener -> closer; "$$" checked before "$"
INLINE = ("$", "\\)")                                        # closers of math that stays on one line
MATH_RE = re.compile(r"\$\$(.+?)\$\$|\$(.+?)\$|\\\((.+?)\\\)|\\\[(.+?)\\\]", re.S)
# Byte-level BPE writes each byte of the text as one printable character inside a token.
BYTE_OF = {ch: b for b, ch in bytes_to_unicode().items()}

# --- Nov 30 audit fix (rule 3a, --rule final) ------------------------------------------------
# The 50-trace audit found 24/50 agreement: math-verify evaluates expressions, so unevaluated
# work ("(2/3) * 6", "1 - 1") matched the gold too early, and Unicode / plain-text answers
# ("x⁴ - 16", "[ -1, 3, 2 ]") matched too late.
UNICODE = {"²": "^2", "³": "^3", "⁴": "^4", "⁵": "^5", "⁶": "^6", "⁷": "^7", "⁸": "^8", "⁹": "^9",
           "⁰": "^0", "¹": "^1", "−": "-", "–": "-", "×": " \\times ", "÷": " \\div ", "·": " \\cdot ",
           "√": "\\sqrt", "π": "\\pi", "≡": " \\equiv ", "≤": " \\le ", "≥": " \\ge "}
DELIMS = re.compile(r"\$\$|\$|\\\(|\\\)|\\\[|\\\]|\*\*")
# The last of these marks where a sentence states its value; everything after it is the value.
STATES = re.compile(r"=|\\equiv|\bis\b|\bare\b|\bbe\b|\bequals\b|\bgives\b|\bget\b|\bbecomes\b|:|"
                    r"\b(?:simplifies|reduces|comes|works out|equal|equivalent)\s+to\b")
OPS = re.compile(r"\\times|\\cdot|\\div|\\frac|\\sqrt|[*+/^]|(?<=[\w)}\]])\s*-\s*(?=[\w(\\{])")
NUMBER = re.compile(r"-?\s*\d[\d,]*(?:\.\d+)?(?:\s*/\s*\d+)?")


def to_latex(text):
    """Unicode math and plain-text vectors as LaTeX, without math delimiters or bold marks."""
    for k, v in UNICODE.items():
        text = text.replace(k, v)
    text = text.replace("\\dfrac", "\\frac").replace("\\tfrac", "\\frac")
    text = DELIMS.sub(" ", text)
    return re.sub(r"\[\s*(-?[^\[\],]+(?:\s*,\s*-?[^\[\],]+)+)\s*\]",  # [a, b, c] -> pmatrix
                  lambda m: "\\begin{pmatrix}" + "\\\\".join(x.strip() for x in m.group(1).split(","))
                  + "\\end{pmatrix}", text)


def n_ops(text):
    return len(OPS.findall(text))


def final_value(sentence, gold_text):
    """The value the sentence ends on: the text after its last '=', 'is', ..., trimmed.

    For a plain-number gold, only the first number there (so "0 coins left over" -> "0");
    otherwise up to the end, without trailing words. None when the sentence states no value or
    the value is still unevaluated work (more operators than the gold)."""
    text = to_latex(sentence).strip().rstrip(".,;:?")
    text = re.sub(r"(?<![\d)}])!+$", "", text).rstrip(".,;:?")   # "Yes!" ends; "2006!" is a factorial
    for cut in reversed(list(STATES.finditer(text))):     # the last place that states a value wins
        value = _value_after(text[cut.end():].strip(), gold_text)
        if value is not None:
            return value
    return None


def _value_after(rhs, gold_text):
    """The value at the start of rhs, or None if there is none or it is still unevaluated work."""
    if NUMBER.fullmatch(gold_text.strip()):
        m = NUMBER.match(rhs)
        rest = rhs[m.end():] if m else ""
        if (not m or re.match(r"[\w(\\{^_!]", rest)              # "5x^2", "2006!": part of a term
                or re.match(r"\\|[-+*/^]", rest.lstrip())):     # "1 - 1", "-2 \sin x": still work
            return None
        value = m.group(0).replace(",", "").replace(" ", "")
    else:
        value = re.sub(r"(\s+[A-Za-z]{3,}\b.*)$", "", rhs).strip().rstrip(".,;:")  # drop trailing words
    if not value or n_ops(value) > n_ops(to_latex(gold_text)):
        return None
    return value


def sentences(text):
    """(start, end) of each non-empty sentence; `end` includes the whitespace after it."""
    ends, closer, i = [], None, 0
    while i < len(text):
        if closer and text.startswith(closer, i):         # leaving math
            i, closer = i + len(closer), None
        elif closer in INLINE and text[i] == "\n":         # an unpaired $ (e.g. money) ends at the line
            closer = None
        elif closer:                                       # inside math: never split
            i += 1
        elif opener := next((o for o in MATH if text.startswith(o, i)), None):
            i, closer = i + len(opener), MATH[opener]
        elif text[i] == "\n" or (text[i] in ".?!" and text[i + 1:i + 2].isspace()):
            j = i + 1
            while j < len(text) and text[j].isspace():
                j += 1
            ends.append(j)
            i = j
        else:
            i += 1
    if text[(ends[-1] if ends else 0):].strip():          # a last sentence without an end mark
        ends.append(len(text))
    spans, start = [], 0
    for end in ends:
        if text[start:end].strip():
            spans.append((start, end))
        start = end
    return spans


def squash(m):
    """A math span's content without spaces or trailing punctuation: MATH writes "$x^3 + px + q = 0.$"."""
    return "".join(next(g for g in m.groups() if g).split()).rstrip(".,;:")


def problem_math(problem):
    """The problem's math spans, squashed, to spot them when a trace copies them."""
    return {squash(m) for m in MATH_RE.finditer(problem)}


def mentions_gold(sentence, gold, copied, gold_text, rule="final"):
    """Rule 3a: math-verify finds the gold answer in the sentence, ignoring math copied from the problem.

    rule "v1" is the Nov 27 rule (any match anywhere in the sentence); rule "final" also requires
    the gold to be the sentence's final stated value (see final_value)."""
    kept = MATH_RE.sub(lambda m: "" if squash(m) in copied else m.group(0), sentence)
    if rule == "v1":
        return bool(verify(gold, parse(kept)))
    value = final_value(kept, gold_text)
    return value is not None and bool(verify(gold, parse("$" + value + "$")))


@torch.no_grad()
def forced_answer(model, tok, prefix_ids, mid_line):
    """Rule 3b: cut the trace here, close the thinking, and let the model fill in \\boxed{...}."""
    force = ("\n" if mid_line else "") + FORCE
    ids = torch.tensor([prefix_ids + tok.encode(force, add_special_tokens=False)], device=model.device)
    out = model.generate(ids, attention_mask=torch.ones_like(ids), max_new_tokens=MAX_ANSWER_TOKENS,
                         do_sample=False, temperature=None, top_p=None, top_k=None,
                         pad_token_id=tok.eos_token_id)
    return last_boxed("\\boxed{" + tok.decode(out[0, ids.shape[1]:], skip_special_tokens=True))


def find_boundaries(model, tok, row, gold, copied, gold_text, rule="final"):
    """Return the output row for one trace, or None if no sentence is confirmed; also the probe count."""
    think = row["output_token_ids"][: row["output_token_ids"].index(tok.convert_tokens_to_ids(THINK_END))]
    pieces = tok.convert_ids_to_tokens(think)
    raw = bytes(BYTE_OF[c] for p in pieces for c in p)     # KeyError here = a special token in the thinking
    text = raw.decode("utf-8")
    assert row["output_text"].startswith(text + THINK_END), f"tokens and text disagree ({row['problem_id']})"
    byte_ends, n = [], 0
    for p in pieces:
        n += len(p)                                        # one character per byte
        byte_ends.append(n)

    spans = sentences(text)
    # Rule 5: the last token ending at or before the next sentence's first byte.
    last_tok = [bisect.bisect_right(byte_ends, len(text[:end].encode())) - 1 for _, end in spans]
    n_probes = 0
    for k, (start, end) in enumerate(spans):
        if not mentions_gold(text[start:end], gold, copied, gold_text, rule):
            continue
        n_probes += 1
        cut = last_tok[k] + 1
        box = forced_answer(model, tok, row["prompt_token_ids"] + think[:cut],
                            mid_line=not raw[: byte_ends[cut - 1]].endswith(b"\n"))
        if box is not None and verify(gold, as_boxed(box)):
            n_prompt = len(row["prompt_token_ids"])
            positions = list(dict.fromkeys(n_prompt + t for t in last_tok[k:]))  # drop repeats, keep order
            return {"problem_id": row["problem_id"], "seed": row["seed"],
                    "input_ids": row["prompt_token_ids"] + think, "positions": positions,
                    "answer_index": k, "answer_sentence": text[start:end].strip(),
                    "n_sentences": len(spans), "n_probes": n_probes}, n_probes
    return None, n_probes


def load_model(cfg):
    tok = AutoTokenizer.from_pretrained(cfg["model_id"])
    model = AutoModelForCausalLM.from_pretrained(cfg["model_id"], dtype=torch.bfloat16).to("cuda").eval()
    return model, tok


def sha256(path):
    return hashlib.sha256(open(path, "rb").read()).hexdigest()


def build(args, cfg):
    problems_path = os.path.join(REPO, "data", "problem_sets", f"{args.split}.jsonl")
    problems = {p["unique_id"]: p for p in map(json.loads, open(problems_path))}
    files = [os.path.join(args.traces_dir, f"bf16_traces_{args.split}_seed{s}.jsonl") for s in cfg["seeds"]]
    for seed, f in zip(cfg["seeds"], files):  # check every input before the slow model load
        meta = json.load(open(f.replace(".jsonl", ".meta.json")))
        assert (meta["model_name"], meta["split"], meta["seed"], meta["smoke"]) == ("bf16", args.split, seed, False), f
        assert meta["problems_sha256"] == sha256(problems_path), f"{f} was made from another problem set"
    model, tok = load_model(cfg)

    counts = {"traces": 0, "usable": 0, "written": 0, "no_sentence_with_gold": 0, "not_confirmed": 0}
    covered, start = set(), time.time()
    with open(args.out, "w") as out:
        for f in files:
            for row in map(json.loads, open(f)):
                counts["traces"] += 1
                if not (row["correct"] and THINK_END in row["output_text"]):  # rule 1
                    continue
                counts["usable"] += 1
                p = problems[row["problem_id"]]
                result, n_probes = find_boundaries(model, tok, row, as_boxed(p["answer"]), problem_math(p["problem"]),
                                                   p["answer"], args.rule)
                if result is None:
                    counts["not_confirmed" if n_probes else "no_sentence_with_gold"] += 1
                    continue
                out.write(json.dumps(result) + "\n")
                out.flush()
                counts["written"] += 1
                covered.add(row["problem_id"])
                if counts["written"] % 25 == 0:
                    print(f"{counts['written']} traces written, {time.time() - start:.0f} s", flush=True)
    counts["problems_covered"] = len(covered)
    commit = subprocess.run(["git", "-C", REPO, "rev-parse", "--short", "HEAD"],
                            capture_output=True, text=True).stdout.strip()
    meta = {"split": args.split, "rule": args.rule, "model_id": cfg["model_id"], "force": FORCE,
            "max_answer_tokens": MAX_ANSWER_TOKENS, "problems_sha256": sha256(problems_path),
            "traces": {os.path.basename(f): sha256(f) for f in files}, "counts": counts,
            "git_commit": commit, "finished": time.strftime("%Y-%m-%dT%H:%M:%S")}
    with open(os.path.splitext(args.out)[0] + ".meta.json", "w") as fh:
        json.dump(meta, fh, indent=2)
    print(json.dumps(counts))


def self_test(cfg):
    """Sentence splitting and token positions without the model, then two traces end to end."""
    text = "Let $x = 3.5$. Then x + 1 = 4.5.\n\nWait, is \\(a. b\\) fine? Yes!"
    assert [text[s:e] for s, e in sentences(text)] == \
        ["Let $x = 3.5$. ", "Then x + 1 = 4.5.\n\n", "Wait, is \\(a. b\\) fine? ", "Yes!"]
    text = "It costs $5.\nThen 7. Done"                      # an unpaired $ must not swallow the rest
    assert [text[s:e] for s, e in sentences(text)] == ["It costs $5.\n", "Then 7. ", "Done"]
    gold8, copied = as_boxed("8"), problem_math("Evaluate $2 + 6$.")
    assert not mentions_gold("I need to evaluate \\(2+6\\).", gold8, copied, "8")  # copied from the problem
    assert mentions_gold("Adding gives \\(8\\).", gold8, copied, "8")
    # A real D_sel case (precalculus/517, gold 0): the problem ends its math with a period.
    copied = problem_math("Let $a,$ $b,$ $c$ be the roots of $x^3 + px + q = 0.$  Compute ...")
    assert not mentions_gold("where \\(a\\) is a root of \\(x^3 + px + q = 0\\).", as_boxed("0"), copied, "0")
    assert mentions_gold("Adding gives \\(8\\).", gold8, copied, "8", rule="v1")
    assert final_value("Let me write that down: (2/5) * 25.", "10") is None          # unevaluated work
    assert final_value("So, 5 times 2 is 10.", "10") == "10"
    assert final_value("3x + 1 - 1 = 1 - 1", "0") is None
    assert final_value("So, adding 4 to both sides:", "4") is None
    assert final_value("Let me compute that: x⁴ - 16.", "x^4-16") == "x^4 - 16"
    assert final_value("So, **b** is [ -1, 3, 2 ]", "\\begin{pmatrix} -1 \\\\ 3 \\\\ 2 \\end{pmatrix}").startswith("\\begin{pmatrix}")
    assert final_value("Then solving for a, a = 16 * (6/5) = 96/5.", "\\frac{96}{5}") == "96/5"
    assert final_value("Therefore, when 28 coins are equally divided among seven people, there are 0 coins left over.", "0") == "0"
    assert final_value("Similarly, looking at the denominator: 2006!", "2006") is None
    assert final_value("(1/2)*(2x)*(5x) = (1/2)*(10x^2) = 5x^2", "5") is None
    assert final_value("That would be -4.", "-4") == "-4"
    assert final_value("Wait, 51 * 52 is 2652, so yeah, 51/2652 simplifies to 1/52.", "\\dfrac{1}{52}") == "1/52"
    print("PASS: sentence splitting, the copied-math rule and the final-value rule")

    model, tok = load_model(cfg)
    cases = [  # (problem, gold, thinking text, expected answer sentence)
        ("What is $3 + 5$?", "8",
         "Okay, so I need to add 3 and 5. 3 + 5 = 8. So the answer is 8.\n\n"
         "Wait, let me double-check: 5 + 3 = 8. Yes, that's right.\n", "3 + 5 = 8."),
        ("Evaluate $2 + 6$.", "8",
         "I need to evaluate \\(2 + 6\\). Adding the two numbers gives 8.\n\nSo the result is 8.\n",
         "Adding the two numbers gives 8."),
    ]
    for problem, gold, thinking, expected in cases:
        content = problem + "\n\n" + cfg["prompt"]["instruction"]
        prompt = tok.apply_chat_template([{"role": "user", "content": content}], tokenize=True,
                                         add_generation_prompt=True)
        output = thinking + THINK_END + "\n\nThe answer is $\\boxed{" + gold + "}$."
        row = {"problem_id": problem, "seed": 0, "prompt_token_ids": prompt, "output_text": output,
               "output_token_ids": tok.encode(output, add_special_tokens=False)}
        result, _ = find_boundaries(model, tok, row, as_boxed(gold), problem_math(problem), gold)
        assert result is not None and result["answer_sentence"] == expected, result
        ids, pos = result["input_ids"], result["positions"]
        # Rule 5: each position is a sentence's last token, so the text up to it ends a sentence...
        cuts = [tok.decode(ids[len(prompt): p + 1]) for p in pos]
        assert all(c.rstrip().endswith((".", "!", "?")) for c in cuts), cuts
        # ...and the last boundary is the token right before </think>.
        assert pos[-1] == len(ids) - 1 and cuts[-1] == thinking, (cuts[-1], thinking)
        print(f"PASS: answer sentence {expected!r}, {len(pos)} boundaries, first cut ends {cuts[0][-20:]!r}")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--traces-dir", help="folder with bf16_traces_{split}_seed{seed}.jsonl")
    ap.add_argument("--split", choices=["d_sel", "heldout"])
    ap.add_argument("--out", help="boundaries JSONL; an existing file is never overwritten")
    ap.add_argument("--rule", choices=["final", "v1"], default="final",
                    help="answer-sentence rule 3a: final (Nov 30 audit fix, default) or v1 (Nov 27)")
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args()
    cfg = yaml.safe_load(open(os.path.join(REPO, "configs", "generation.yaml")))
    if args.self_test:
        self_test(cfg)
        return
    if not (args.traces_dir and args.split and args.out):
        ap.error("--traces-dir, --split and --out are required unless --self-test is given")
    if os.path.exists(args.out):
        raise SystemExit(f"{args.out} exists; not overwriting it")
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    build(args, cfg)


if __name__ == "__main__":
    main()
