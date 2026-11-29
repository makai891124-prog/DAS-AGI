"""Greedy decoding helpers and lossless self-speculative decoding.

``selfspec`` drafts ``k`` tokens with a pruned engine profile (layer skips, sparse
FFN, trimmed head ...), then verifies them in one batched forward of the dense
profile 0 and keeps the longest agreeing prefix plus the verifier's own next
token.  Both profiles share the KV cache: the verify pass rewrites every position
the draft touched, so the output is exactly the dense greedy output.
"""
from __future__ import annotations

import time

import numpy as np


def prefill(E, prompt: list[int], profile: int = 0, seq: int = 0, chunk: int = 256) -> int:
    """Forward the prompt into ``seq``; returns the greedy next token."""
    prev = E.cfg_select(profile)
    try:
        nxt = None
        for i in range(0, len(prompt), chunk):
            part = prompt[i:i + chunk]
            last = i + chunk >= len(prompt)
            _, am = E.decode([seq] * len(part), part, list(range(i, i + len(part))), [len(part) - 1] if last else [],
                             want_logits=False)
            if last:
                nxt = int(am[0])
        return nxt
    finally:
        E.cfg_select(prev)


def greedy(E, prompt: list[int], max_new: int, stop_ids=(), profile: int = 0, seq: int = 0) -> dict:
    """Plain single-sequence greedy decoding with one profile (prefill included in that profile)."""
    out = [prefill(E, prompt, profile, seq)]
    prev = E.cfg_select(profile)
    n_past = len(prompt)
    t0 = time.perf_counter()
    try:
        while len(out) < max_new and out[-1] not in stop_ids and n_past + 1 < E.ctx:
            _, am = E.decode([seq], [out[-1]], [n_past], [0], want_logits=False)
            n_past += 1
            out.append(int(am[0]))
    finally:
        E.cfg_select(prev)
    dt = time.perf_counter() - t0
    steps = len(out) - 1
    return {"tokens": out, "seconds": dt, "steps": steps, "ms_per_token": dt * 1e3 / max(steps, 1)}


def selfspec(E, prompt: list[int], max_new: int, k: int = 1, stop_ids=(), draft: int = 1, seq: int = 0) -> dict:
    """Self-speculative greedy decoding (draft profile ``draft``, verifier profile 0)."""
    out = [prefill(E, prompt, 0, seq)]
    n_past = len(prompt)  # tokens with valid (verified) KV; out[-1] is not yet in the cache
    calls = drafted = accepted = 0
    t_draft = t_verify = 0.0
    prev = E.cfg_select(0)
    t0 = time.perf_counter()
    try:
        while len(out) < max_new and out[-1] not in stop_ids and n_past + k + 1 < E.ctx:
            ta = time.perf_counter()
            E.cfg_select(draft)
            d, last = [], out[-1]
            for i in range(k):
                _, am = E.decode([seq], [last], [n_past + i], [0], want_logits=False)
                last = int(am[0])
                d.append(last)
                if last in stop_ids:
                    break
            E.cfg_select(0)
            tb = time.perf_counter()
            toks = [out[-1]] + d
            _, am = E.decode([seq] * len(toks), toks, list(range(n_past, n_past + len(toks))),
                             list(range(len(toks))), want_logits=False)
            tc = time.perf_counter()
            t_draft += tb - ta
            t_verify += tc - tb
            calls += 1
            drafted += len(d)
            n_acc = 0
            while n_acc < len(d) and int(am[n_acc]) == d[n_acc]:
                n_acc += 1
            accepted += n_acc
            n_past += 1 + n_acc
            for t in d[:n_acc] + [int(am[n_acc])]:
                out.append(t)
                if t in stop_ids or len(out) >= max_new:
                    break
    finally:
        E.cfg_select(prev)
    dt = time.perf_counter() - t0
    steps = len(out) - 1
    return {"tokens": out, "seconds": dt, "steps": steps, "ms_per_token": dt * 1e3 / max(steps, 1),
            "calls": calls, "drafted": drafted, "accepted": accepted,
            "acceptance": accepted / max(drafted, 1), "tokens_per_call": steps / max(calls, 1),
            "draft_ms": t_draft * 1e3, "verify_ms": t_verify * 1e3}


def decode_speed(E, prompt: list[int], n: int = 96, profile: int = 0, reps: int = 3) -> dict:
    """Median single-stream decode latency of a profile (ms/token), on its own greedy continuation."""
    ms = []
    for _ in range(reps):
        r = greedy(E, prompt, n + 1, (), profile)
        ms.append(r["ms_per_token"])
    return {"ms_per_token": float(np.median(ms)), "min_ms": float(np.min(ms)), "tok_s": 1e3 / float(np.median(ms)),
            "runs": ms}


def crossspec(T, D, prompt: list[int], max_new: int, k: int = 2, stop_ids=(), draft_profile: int = 0,
              seq: int = 0) -> dict:
    """Lossless speculative greedy decoding of target engine ``T`` with a smaller draft engine ``D``
    (same tokenizer), whose own profile ``draft_profile`` may itself be pruned.

    ``dlen`` tracks how many positions of the draft's KV cache hold the accepted sequence; each round
    first feeds the draft whatever it has not seen (1 token, or 2 after a fully accepted round)."""
    out = [prefill(T, prompt, 0, seq)]
    prefill(D, prompt, draft_profile, seq)
    n_past = dlen = len(prompt)
    calls = drafted = accepted = 0
    t_draft = t_verify = 0.0
    prevT, prevD = T.cfg_select(0), D.cfg_select(draft_profile)
    t0 = time.perf_counter()
    try:
        while len(out) < max_new and out[-1] not in stop_ids and n_past + k + 1 < min(T.ctx, D.ctx):
            ta = time.perf_counter()
            full_tail = (prompt + out)[dlen:]
            _, am = D.decode([seq] * len(full_tail), full_tail, list(range(dlen, n_past + 1)), [len(full_tail) - 1],
                             want_logits=False)
            d = [int(am[0])]
            dlen = n_past + 1
            while len(d) < k and d[-1] not in stop_ids:
                _, am = D.decode([seq], [d[-1]], [dlen], [0], want_logits=False)
                dlen += 1
                d.append(int(am[0]))
            tb = time.perf_counter()
            toks = [out[-1]] + d
            _, am = T.decode([seq] * len(toks), toks, list(range(n_past, n_past + len(toks))), list(range(len(toks))),
                             want_logits=False)
            tc = time.perf_counter()
            t_draft += tb - ta
            t_verify += tc - tb
            calls += 1
            drafted += len(d)
            n_acc = 0
            while n_acc < len(d) and int(am[n_acc]) == d[n_acc]:
                n_acc += 1
            accepted += n_acc
            dlen = min(dlen, n_past + 1 + n_acc)
            n_past += 1 + n_acc
            for t in d[:n_acc] + [int(am[n_acc])]:
                out.append(t)
                if t in stop_ids or len(out) >= max_new:
                    break
    finally:
        T.cfg_select(prevT)
        D.cfg_select(prevD)
    dt = time.perf_counter() - t0
    steps = len(out) - 1
    return {"tokens": out, "seconds": dt, "steps": steps, "ms_per_token": dt * 1e3 / max(steps, 1),
            "calls": calls, "drafted": drafted, "accepted": accepted,
            "acceptance": accepted / max(drafted, 1), "tokens_per_call": steps / max(calls, 1),
            "draft_ms": t_draft * 1e3, "verify_ms": t_verify * 1e3}
