"""Compare the native kernel against the PyTorch fp32 reference.

The reference file is produced once by ``python -m dasmind.reference`` (needs
torch + transformers, ~9 GB RAM for the 1.7B model).  This script only needs
numpy and the native kernel, so it is cheap to rerun after every kernel change.

Both kernel paths are checked: the batched SMMLA path (prefill of the whole
prompt) and the single-token USDOT path (token-by-token decode).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dasmind.engine import Engine  # noqa: E402


def log_softmax(x: np.ndarray) -> np.ndarray:
    x = x.astype(np.float64)
    m = x.max(-1, keepdims=True)
    return x - m - np.log(np.exp(x - m).sum(-1, keepdims=True))


def compare(ref: np.ndarray, got: np.ndarray) -> dict:
    lp, lq = log_softmax(ref), log_softmax(got)
    kl = float((np.exp(lp) * (lp - lq)).sum(-1).mean())
    return {
        "max_abs": float(np.abs(ref - got).max()),
        "top1": float((ref.argmax(-1) == got.argmax(-1)).mean()),
        "kl": kl,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("gguf")
    ap.add_argument("--ref", required=True, help="npz from dasmind.reference")
    ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--max-kl", type=float, default=0.01)
    ap.add_argument("--json", help="write results here")
    args = ap.parse_args()

    z = np.load(args.ref)
    n_prompts = len([k for k in z.files if k.startswith("ids_")])
    eng = Engine(args.gguf, n_threads=args.threads, n_seq=1, ctx=512)
    results = []
    ok = True
    for i in range(n_prompts):
        ids = [int(t) for t in z[f"ids_{i}"]]
        ref = z[f"logits_{i}"]
        n = len(ids)
        rows = list(range(n - len(ref), n))
        lg_batch, _ = eng.decode([0] * n, ids, list(range(n)), rows)
        lg_tok = []
        for p, t in enumerate(ids):
            lg, _ = eng.decode([0], [t], [p], [0] if p >= n - len(ref) else [])
            if lg is not None:
                lg_tok.append(lg[0])
        lg_tok = np.stack(lg_tok)
        greedy_ref = [int(t) for t in z[f"greedy_{i}"]]
        out, pos, tok = [], n, int(lg_tok[-1].argmax())
        for _ in range(len(greedy_ref)):
            out.append(tok)
            _, am = eng.decode([0], [tok], [pos], [0], want_logits=False)
            tok, pos = int(am[0]), pos + 1
        match = 0
        for a, b in zip(out, greedy_ref):
            if a != b:
                break
            match += 1
        r = {
            "prompt": i,
            "n_tokens": n,
            "batched": compare(ref, lg_batch),
            "single": compare(ref, lg_tok),
            "greedy_prefix_match": match,
            "greedy_len": len(greedy_ref),
        }
        ok &= r["batched"]["kl"] <= args.max_kl and r["single"]["kl"] <= args.max_kl
        results.append(r)
        print(json.dumps(r))
    if args.json:
        Path(args.json).write_text(json.dumps(results, indent=2))
    print("PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
