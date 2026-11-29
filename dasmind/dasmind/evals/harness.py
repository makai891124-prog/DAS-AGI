"""Batched capability evaluation on the native engine.

* Perplexity: non-overlapping windows of WikiText-2 (test), plus the per-position
  argmax so that a pruned model can be compared token by token with the dense one
  ("top-1 fidelity").
* Zero-shot multiple choice in the lm-evaluation-harness formulation: the
  log-likelihood of each continuation; ``acc`` takes the arg-max of the summed
  log-likelihood, ``acc_norm`` divides by the continuation's UTF-8 byte length.
  Choices of one item share their common token prefix: it is forwarded once and
  its KV cache copied to the other choices' sequences.
* GSM8K: greedy chat-template generation, batched across sequences.

Everything runs through :meth:`Engine.score` / :meth:`Engine.decode`, so the
active pruning profile is what gets measured.  Batched forward passes use the
masked-dense FFN path, which is bit-identical to the sparse single-token kernels.
"""
from __future__ import annotations

import math
import re
import time
from dataclasses import dataclass, field

import numpy as np

from . import data
from ..tokenizer import Tokenizer, render_chat

# lm-evaluation-harness conventions for the headline metric of each task
MAIN_METRIC = {"arc_easy": "acc", "arc_challenge": "acc_norm", "hellaswag": "acc_norm", "piqa": "acc_norm",
               "winogrande": "acc", "ceval": "acc", "gsm8k": "acc"}


@dataclass
class Suite:
    name: str
    ppl_windows: int = 24
    ppl_len: int = 512
    mc: dict = field(default_factory=dict)  # task -> number of items (0 = all)
    ceval_per_subject: int = 0
    gsm8k: int = 0
    gsm8k_max_new: int = 320
    seed: int = 1234


SUITES = {
    "smoke": Suite("smoke", ppl_windows=2, mc={"arc_easy": 16, "piqa": 16, "winogrande": 16}),
    "quick": Suite("quick", ppl_windows=24,
                   mc={"arc_easy": 250, "arc_challenge": 250, "hellaswag": 200, "piqa": 250, "winogrande": 250}),
    "full": Suite("full", ppl_windows=48,
                  mc={"arc_easy": 500, "arc_challenge": 500, "hellaswag": 400, "piqa": 500, "winogrande": 500},
                  ceval_per_subject=5, gsm8k=100),
    # knowledge (Chinese exams) + multi-step arithmetic generation; complements "quick"
    "reason": Suite("reason", ppl_windows=0, ceval_per_subject=5, gsm8k=300),
}


def subsample(n_total: int, n: int, seed: int) -> np.ndarray:
    if n <= 0 or n >= n_total:
        return np.arange(n_total)
    return np.sort(np.random.default_rng(seed).choice(n_total, n, replace=False))


# ---------------------------------------------------------------- perplexity
def perplexity(E, tok: Tokenizer, n_windows: int, win: int = 512, per_call: int = 2) -> dict:
    ids = tok.encode(data.load_wikitext("test"))
    n_windows = min(n_windows, len(ids) // win)
    nll, argmax = [], []
    for w0 in range(0, n_windows, per_call):
        ws = list(range(w0, min(n_windows, w0 + per_call)))
        seq, tk, pos, rows, tgt = [], [], [], [], []
        for s, w in enumerate(ws):
            chunk = ids[w * win:(w + 1) * win]
            base = len(tk)
            seq += [s] * win
            tk += chunk
            pos += range(win)
            rows += range(base, base + win - 1)
            tgt += chunk[1:]
        lp, am = E.score(seq, tk, pos, rows, tgt)
        nll.append(-lp.astype(np.float64))
        argmax.append(am)
    nll = np.concatenate(nll)
    am = np.concatenate(argmax)
    return {"ppl": float(math.exp(nll.mean())), "nll": float(nll.mean()), "tokens": int(len(nll)),
            "windows": n_windows, "win": win, "argmax": am}


# ---------------------------------------------------------------- multiple choice
@dataclass
class _Prepared:
    seqs: list[list[int]]   # context_enc + continuation_enc per choice
    starts: list[int]       # first continuation index per choice
    shared: int             # forwarded once and copied
    cont_bytes: list[int]
    label: int


def _prepare(tok: Tokenizer, it: data.MCItem) -> _Prepared:
    seqs, starts, nbytes = [], [], []
    for j, cont in enumerate(it.choices):
        ctx = it.contexts[j] if it.contexts else it.context
        ctx_enc = tok.encode(ctx)
        whole = tok.encode(ctx + cont)
        cont_enc = whole[len(ctx_enc):]
        if not ctx_enc or not cont_enc:
            raise ValueError(f"empty context/continuation in {it.task}")
        seqs.append(ctx_enc + cont_enc)
        starts.append(len(ctx_enc))
        nbytes.append(len(cont.encode("utf-8")))
    lcp = min(len(s) for s in seqs)
    for i in range(lcp):
        if any(s[i] != seqs[0][i] for s in seqs[1:]):
            lcp = i
            break
    return _Prepared(seqs, starts, min(lcp, min(starts) - 1), nbytes, it.label)


def multiple_choice(E, tok: Tokenizer, items: list[data.MCItem], max_tokens: int = 2048) -> dict:
    preps = [_prepare(tok, it) for it in items]
    if max(len(s) for p in preps for s in p.seqs) > E.ctx:
        raise ValueError("an item exceeds the engine context")
    if max(len(p.seqs) for p in preps) > E.n_seq:
        raise ValueError(f"an item has more choices than engine sequences (n_seq={E.n_seq})")
    lls: list[np.ndarray] = [np.zeros(len(p.seqs)) for p in preps]
    i = 0
    while i < len(preps):
        batch, seqs_used, toks = [], 0, 0
        while i < len(preps):
            p = preps[i]
            cost = p.shared + sum(len(s) - p.shared for s in p.seqs)
            if batch and (seqs_used + len(p.seqs) > E.n_seq or toks + cost > max_tokens):
                break
            batch.append((i, seqs_used))
            seqs_used += len(p.seqs)
            toks += cost
            i += 1
        # 1) shared prefixes, forwarded once into the item's first sequence
        seq, tk, pos = [], [], []
        for k, base in batch:
            p = preps[k]
            seq += [base] * p.shared
            tk += p.seqs[0][:p.shared]
            pos += range(p.shared)
        if tk:
            E.score(seq, tk, pos, [], [])
            for k, base in batch:
                for j in range(1, len(preps[k].seqs)):
                    if preps[k].shared:
                        E.kv_copy(base, base + j, preps[k].shared)
        # 2) the rest of every choice, scoring continuation tokens
        seq, tk, pos, rows, tgt, owner = [], [], [], [], [], []
        for k, base in batch:
            p = preps[k]
            for j, s in enumerate(p.seqs):
                b = len(tk)
                seq += [base + j] * (len(s) - 1 - p.shared)
                tk += s[p.shared:len(s) - 1]
                pos += range(p.shared, len(s) - 1)
                for t in range(p.starts[j], len(s)):
                    rows.append(b + (t - 1 - p.shared))
                    tgt.append(s[t])
                    owner.append((k, j))
        lp, _ = E.score(seq, tk, pos, rows, tgt)
        for (k, j), v in zip(owner, lp):
            lls[k][j] += float(v)
    pred = np.array([int(np.argmax(ll)) for ll in lls])
    pred_n = np.array([int(np.argmax(ll / np.array(p.cont_bytes))) for ll, p in zip(lls, preps)])
    label = np.array([p.label for p in preps])
    return {"n": len(preps), "acc": float((pred == label).mean()), "acc_norm": float((pred_n == label).mean()),
            "pred": pred, "pred_norm": pred_n, "label": label}


def load_items(task: str, n: int, seed: int, per_subject: int = 0) -> list[data.MCItem]:
    items = data.load_mc(task)
    if task == "ceval":
        by: dict[str, list] = {}
        for it in items:
            by.setdefault(it.task, []).append(it)
        out = []
        for s in sorted(by):
            out += [by[s][i] for i in subsample(len(by[s]), per_subject, seed)]
        return out
    return [items[i] for i in subsample(len(items), n, seed)]


# ---------------------------------------------------------------- GSM8K
GSM_INSTR = "\nSolve the problem step by step. End your answer with a line of the form '#### <number>'."
_NUM = re.compile(r"-?\d[\d,]*(?:\.\d+)?")


def gsm8k_extract(text: str) -> str | None:
    m = re.search(r"####\s*\$?\s*(-?[\d,]*\.?\d+)", text)
    if m:
        s = m.group(1)
    else:
        nums = _NUM.findall(text)
        if not nums:
            return None
        s = nums[-1]
    s = s.replace(",", "").rstrip(".")
    try:
        v = float(s)
    except ValueError:
        return None
    return str(int(v)) if v == int(v) else str(v)


def greedy_batch(E, tok: Tokenizer, prompts: list[list[int]], max_new: int) -> list[list[int]]:
    """Greedy continuation of up to ``E.n_seq`` prompts at once (prefill then batched decode)."""
    outs = []
    for b0 in range(0, len(prompts), E.n_seq):
        group = prompts[b0:b0 + E.n_seq]
        nxt = []
        for s, p in enumerate(group):
            _, am = E.decode([s] * len(p), p, list(range(len(p))), [len(p) - 1], want_logits=False)
            nxt.append(int(am[0]))
        gen = [[] for _ in group]
        live = list(range(len(group)))
        n_past = [len(p) for p in group]
        while live:
            for s in list(live):
                if nxt[s] in tok.stop_ids or len(gen[s]) >= max_new or n_past[s] + 1 >= E.ctx:
                    live.remove(s)
                else:
                    gen[s].append(nxt[s])
            if not live:
                break
            _, am = E.decode(live, [nxt[s] for s in live], [n_past[s] for s in live], list(range(len(live))),
                             want_logits=False)
            for r, s in enumerate(live):
                n_past[s] += 1
                nxt[s] = int(am[r])
        outs += gen
    return outs


def gsm8k(E, tok: Tokenizer, n: int, seed: int, max_new: int = 320) -> dict:
    rows = data.load_gsm8k("test")
    rows = [rows[i] for i in subsample(len(rows), n, seed)]
    prompts = [tok.encode(render_chat([{"role": "user", "content": r["question"] + GSM_INSTR}])) for r in rows]
    gens = greedy_batch(E, tok, prompts, max_new)
    texts = [tok.decode(g, True) for g in gens]
    pred = [gsm8k_extract(t) for t in texts]
    ok = np.array([p is not None and float(p) == float(r["answer"]) for p, r in zip(pred, rows)])
    return {"n": len(rows), "acc": float(ok.mean()), "correct": ok, "gen_tokens": int(sum(len(g) for g in gens)),
            "texts": texts}


# ---------------------------------------------------------------- driver
def evaluate(E, tok: Tokenizer, suite: Suite | str, log=None) -> dict:
    """Run a suite on the engine's active profile.  Arrays are kept for paired comparison."""
    S = SUITES[suite] if isinstance(suite, str) else suite
    res: dict = {"suite": S.name, "tasks": {}, "seconds": {}}
    if S.ppl_windows:
        t0 = time.perf_counter()
        res["ppl"] = perplexity(E, tok, S.ppl_windows, S.ppl_len)
        res["seconds"]["ppl"] = time.perf_counter() - t0
        if log:
            log(f"  ppl {res['ppl']['ppl']:.3f}  ({res['seconds']['ppl']:.0f}s)")
    tasks = dict(S.mc)
    if S.ceval_per_subject:
        tasks["ceval"] = 0
    for task, n in tasks.items():
        t0 = time.perf_counter()
        items = load_items(task, n, S.seed, S.ceval_per_subject)
        res["tasks"][task] = multiple_choice(E, tok, items)
        res["seconds"][task] = time.perf_counter() - t0
        if log:
            r = res["tasks"][task]
            log(f"  {task:14s} acc {r['acc']:.3f} acc_norm {r['acc_norm']:.3f} n={r['n']} "
                f"({res['seconds'][task]:.0f}s)")
    if S.gsm8k:
        t0 = time.perf_counter()
        res["tasks"]["gsm8k"] = gsm8k(E, tok, S.gsm8k, S.seed, S.gsm8k_max_new)
        res["seconds"]["gsm8k"] = time.perf_counter() - t0
        if log:
            log(f"  gsm8k acc {res['tasks']['gsm8k']['acc']:.3f} ({res['seconds']['gsm8k']:.0f}s)")
    res["score"] = headline(res)
    return res


def headline(res: dict) -> float:
    """Mean of the headline metric over the multiple-choice/generation tasks that were run."""
    v = [res["tasks"][t][MAIN_METRIC[t]] for t in res["tasks"]]
    return float(np.mean(v)) if v else float("nan")


def _pred(r: dict, task: str):
    if task == "gsm8k":
        return r["correct"].astype(int), None
    key = "pred_norm" if MAIN_METRIC[task] == "acc_norm" else "pred"
    return r[key], r["label"]


def compare(res: dict, ref: dict) -> dict:
    """Paired comparison with a reference run of the same suite (usually the dense model)."""
    out = {}
    if "ppl" in res and "ppl" in ref:
        out["ppl_ratio"] = res["ppl"]["ppl"] / ref["ppl"]["ppl"]
        out["top1_fidelity"] = float((res["ppl"]["argmax"] == ref["ppl"]["argmax"]).mean())
    for t, r in res["tasks"].items():
        if t not in ref["tasks"]:
            continue
        p, lab = _pred(r, t)
        q, _ = _pred(ref["tasks"][t], t)
        if lab is None:
            a, b = p.astype(float), q.astype(float)
        else:
            a, b = (p == lab).astype(float), (q == lab).astype(float)
        d = a - b
        out[t] = {"delta": float(d.mean()), "se": float(d.std(ddof=1) / math.sqrt(len(d))) if len(d) > 1 else 0.0,
                  "agree": float((p == q).mean())}
    return out


def summary(res: dict, ref: dict | None = None) -> dict:
    """JSON-serialisable digest of a result (no per-item arrays)."""
    out = {"suite": res["suite"], "score": res["score"], "seconds": res["seconds"], "tasks": {}}
    if "ppl" in res:
        out["ppl"] = {k: res["ppl"][k] for k in ("ppl", "nll", "tokens", "windows", "win")}
    for t, r in res["tasks"].items():
        out["tasks"][t] = {k: r[k] for k in ("n", "acc", "acc_norm", "gen_tokens") if k in r}
    if ref is not None:
        out["vs_ref"] = compare(res, ref)
    return out
