"""Trimmed LM heads (FR-Spec-style): token coverage of held-out text and decode speed.

A trimmed head returns exactly the full-head argmax whenever that argmax is inside the subset, so
the coverage of the dense model's own greedy tokens is the per-step agreement rate.

  python3 bench/prune_vocab.py --model bonsai-1.7b --out vocab_1p7b.json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dasmind.engine import Engine  # noqa: E402
from dasmind.evals import data  # noqa: E402
from dasmind.models import ensure  # noqa: E402
from dasmind.prune.calib import token_counts  # noqa: E402
from dasmind.prune.plan import vocab_subset  # noqa: E402
from dasmind.prune.selfspec import decode_speed, greedy  # noqa: E402
from dasmind.tokenizer import Tokenizer, render_chat  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from prune_spec import PROMPTS  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="bonsai-1.7b")
    ap.add_argument("--out", required=True)
    ap.add_argument("--sizes", default="8192,16384,32768,65536")
    ap.add_argument("--methods", default="rank,freq,mix")
    a = ap.parse_args()
    sizes = [int(x) for x in a.sizes.split(",")]

    gguf, tj = ensure(a.model)
    tok = Tokenizer(tj)
    E = Engine(gguf, n_seq=1, ctx=2048)
    E.sparse_exec(True)
    counts = token_counts(tok, E.n_vocab)
    texts = {
        "wikitext_test": tok.encode(data.load_wikitext("test")[:400_000]),
        "gsm8k_test": tok.encode("\n\n".join(f"{r['question']}\n{r['solution']}" for r in data.load_gsm8k("test")[:400])),
        "ceval_val": tok.encode("\n".join(it.context + "".join(it.choices) for it in data.load_mc("ceval"))),
    }
    P = [tok.encode(render_chat([{"role": "user", "content": p}])) for p in PROMPTS]
    gen = [greedy(E, p, 128, tok.stop_ids)["tokens"] for p in P]
    texts["dense_greedy_en"] = sum((g for g, p in zip(gen, PROMPTS) if p.isascii()), [])
    texts["dense_greedy_zh"] = sum((g for g, p in zip(gen, PROMPTS) if not p.isascii()), [])
    res = {"model": a.model, "n_vocab": E.n_vocab, "text_tokens": {k: len(v) for k, v in texts.items()},
           "coverage": {}, "speed": {}}
    for m in a.methods.split(","):
        for n in sizes:
            ids = vocab_subset(E.n_vocab, n, m, counts)
            mask = np.zeros(E.n_vocab, bool)
            mask[ids] = True
            res["coverage"][f"{m}:{n}"] = {k: float(mask[np.asarray(v)].mean()) for k, v in texts.items()}
            print(m, n, {k: round(v, 4) for k, v in res["coverage"][f"{m}:{n}"].items()}, flush=True)
    E.cfg_reset(0)
    full = decode_speed(E, P[0], 96, 0, reps=5)
    res["speed"]["full"] = full["ms_per_token"]
    for n in sizes:
        E.set_subhead(vocab_subset(E.n_vocab, n, "rank"))
        E.cfg_subhead(True)
        res["speed"][str(n)] = decode_speed(E, P[0], 96, 0, reps=5)["ms_per_token"]
        E.cfg_subhead(False)
    print("speed", res["speed"], flush=True)
    Path(a.out).write_text(json.dumps(res, indent=1))
    E.close()


if __name__ == "__main__":
    main()
