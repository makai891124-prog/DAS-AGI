"""Lossless speculative decoding on the native M4 engine: verify-cost curve, self-speculation with
pruned draft profiles of the target, and a smaller (optionally pruned) draft model.

Every run checks that its output equals plain greedy decoding of the dense target.

  python3 bench/prune_spec.py --target bonsai-8b --draft bonsai-1.7b --out spec_8b.json \\
      --self-drafts combo:attn:12+up:0.9 --cross-drafts dense ffn:up:0.9 --ks 1,2,3
"""
from __future__ import annotations

import argparse
import json
import platform
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dasmind.engine import Engine  # noqa: E402
from dasmind.models import ensure  # noqa: E402
from dasmind.prune import calib as CB  # noqa: E402
from dasmind.prune.plan import apply_plan, needs_token_counts, plan_from_spec  # noqa: E402
from dasmind.prune.selfspec import crossspec, greedy, prefill, selfspec  # noqa: E402
from dasmind.tokenizer import Tokenizer, render_chat  # noqa: E402

PROMPTS = [
    "Explain, step by step, why the sky looks blue during the day and red at sunset.",
    "Write a Python function that returns the n-th Fibonacci number iteratively, with a short docstring.",
    "A shop sells pencils at 3 for 1 dollar. Tom buys 27 pencils and pays with a 20 dollar bill. "
    "How much change does he get? Think step by step.",
    "Summarize the main causes of the First World War in five bullet points.",
    "请用三句话介绍一下长城的历史。",
    "一个水池有两个进水管，甲管单独注满需要6小时，乙管单独注满需要3小时。两管同时打开，几小时可以注满？请一步一步计算。",
    "Translate into French: 'The weather is nice today, so we are going to the park after lunch.'",
    "List the planets of the solar system in order from the Sun, with one fact about each.",
]


def verify_curve(E, tok, depth=256, ns=(1, 2, 3, 4, 5, 6, 8), reps=12) -> list[dict]:
    """Wall time of one forward of n new tokens on top of ``depth`` cached tokens (single sequence)."""
    ids = (tok.encode(PROMPTS[0] + " " + PROMPTS[3]) * 64)[:depth]
    prefill(E, ids, 0, 0)
    out = []
    for n in ns:
        ts = []
        for r in range(reps):
            toks = ids[r:r + n]
            t0 = time.perf_counter()
            E.decode([0] * n, toks, list(range(depth, depth + n)), list(range(n)), want_logits=False)
            ts.append(time.perf_counter() - t0)
        out.append({"n": n, "ms": 1e3 * float(np.median(ts)), "min_ms": 1e3 * float(np.min(ts))})
    base = out[0]["ms"]
    for o in out:
        o["rel"] = o["ms"] / base
    return out


def agg(rs: list[dict], base_ms: float, base: list[dict]) -> dict:
    steps = sum(r["steps"] for r in rs)
    ms = sum(r["seconds"] for r in rs) * 1e3 / max(steps, 1)
    o = {"ms_per_token": ms, "speedup": base_ms / ms, "lossless": all(r["tokens"] == b["tokens"] for r, b in zip(rs, base))}
    if "calls" in rs[0]:
        o.update(acceptance=sum(r["accepted"] for r in rs) / max(1, sum(r["drafted"] for r in rs)),
                 tokens_per_call=steps / max(1, sum(r["calls"] for r in rs)),
                 draft_ms_per_call=sum(r["draft_ms"] for r in rs) / max(1, sum(r["calls"] for r in rs)),
                 verify_ms_per_call=sum(r["verify_ms"] for r in rs) / max(1, sum(r["calls"] for r in rs)))
    return o


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", default="bonsai-1.7b")
    ap.add_argument("--draft", default="", help="smaller draft model (same tokenizer)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-new", type=int, default=128)
    ap.add_argument("--ks", default="1,2,3")
    ap.add_argument("--self-drafts", nargs="*", default=[])
    ap.add_argument("--cross-drafts", nargs="*", default=["dense"])
    ap.add_argument("--no-curve", action="store_true")
    ap.add_argument("--greedy-from", help="reuse greedy depth searches stored in a prune_eval result file")
    a = ap.parse_args()
    ks = [int(k) for k in a.ks.split(",")]
    gsrc = json.loads(Path(a.greedy_from).read_text()) if a.greedy_from else {}

    def gcache(model):  # greedy searches are model-specific
        return dict(gsrc.get("greedy", {})) if gsrc.get("meta", {}).get("model") == model else {}

    gT, tj = ensure(a.target)
    tok = Tokenizer(tj)
    T = Engine(gT, n_seq=1, ctx=2048)
    T.sparse_exec(True)
    out_path = Path(a.out)
    db = json.loads(out_path.read_text()) if out_path.exists() else {}
    db.update(meta={"target": a.target, "draft": a.draft, "machine": platform.machine(), "max_new": a.max_new,
                    "prompts": len(PROMPTS), "threads": T.n_threads})
    db.setdefault("self", {})
    db.setdefault("cross", {})

    def save():
        out_path.write_text(json.dumps(db, indent=1))

    P = [tok.encode(render_chat([{"role": "user", "content": p}])) for p in PROMPTS]
    if not a.no_curve:
        db["verify_curve"] = verify_curve(T, tok)
        print("verify curve", [(o["n"], round(o["ms"], 2)) for o in db["verify_curve"]], flush=True)
    greedy(T, P[0], 16, tok.stop_ids)  # warm-up
    base = [greedy(T, p, a.max_new, tok.stop_ids) for p in P]
    base_ms = sum(b["seconds"] for b in base) * 1e3 / sum(b["steps"] for b in base)
    db["dense"] = {"ms_per_token": base_ms, "tokens": sum(b["steps"] for b in base)}
    print(f"dense {base_ms:.2f} ms/tok over {db['dense']['tokens']} tokens", flush=True)
    save()

    if a.self_drafts:
        cal = CB.calibrate(T, tok)
        if any(map(needs_token_counts, a.self_drafts)):
            cal["token_counts"] = CB.token_counts(tok, T.n_vocab)
        for spec in a.self_drafts:
            plan = plan_from_spec(spec, cal, T, tok, gcache(a.target))
            apply_plan(T, plan, cal, profile=1)
            dr = [greedy(T, p, 64, tok.stop_ids, 1) for p in P]
            row = {"draft_ms_per_token": sum(r["seconds"] for r in dr) * 1e3 / sum(r["steps"] for r in dr)}
            for k in ks:
                row[f"k{k}"] = agg([selfspec(T, p, a.max_new, k, tok.stop_ids, 1) for p in P], base_ms, base)
                print(f"self {spec} k={k}: {row[f'k{k}']}", flush=True)
            T.cfg_reset(1)
            db["self"][spec] = row
            save()

    if a.draft:
        gD, _ = ensure(a.draft)
        D = Engine(gD, n_seq=1, ctx=2048)
        D.sparse_exec(True)
        calD = None
        for spec in a.cross_drafts:
            if spec != "dense" and calD is None:
                calD = CB.calibrate(D, tok)
                if any(map(needs_token_counts, a.cross_drafts)):
                    calD["token_counts"] = CB.token_counts(tok, D.n_vocab)
            apply_plan(D, plan_from_spec(spec, calD or {}, D, tok, gcache(a.draft)), calD or {}, profile=0)
            dr = [greedy(D, p, 64, tok.stop_ids, 0) for p in P]
            row = {"draft_ms_per_token": sum(r["seconds"] for r in dr) * 1e3 / sum(r["steps"] for r in dr)}
            for k in ks:
                row[f"k{k}"] = agg([crossspec(T, D, p, a.max_new, k, tok.stop_ids) for p in P], base_ms, base)
                print(f"cross {a.draft}[{spec}] k={k}: {row[f'k{k}']}", flush=True)
            db["cross"][spec] = row
            D.cfg_reset(0)
            save()
        D.close()
    T.close()


if __name__ == "__main__":
    main()
