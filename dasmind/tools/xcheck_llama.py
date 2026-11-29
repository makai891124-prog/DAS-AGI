#!/usr/bin/env python3
"""Cross-check DASMind greedy output against llama.cpp's ``llama-simple``.

For models too large for the fp32 reference (``verify_kernel.py``), this checks
that the kernel computes the same model as the official PQ2_0 runtime: both
decode the prompts in ``verify_prompts.json`` greedily and the decoded texts are
compared. Both runtimes quantize activations to 8 bits (differently), so
near-tied logits can make greedy outputs diverge; matching prefixes are the
signal, not exact equality.

    python3 tools/xcheck_llama.py --llama-simple path/to/llama-simple \
        ~/.dasmind/models/Ternary-Bonsai-8B-PQ2_0.gguf --json xcheck_8b.json
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from dasmind.engine import Engine  # noqa: E402
from dasmind.models import TOKENIZER_FILES, models_dir  # noqa: E402
from dasmind.tokenizer import Tokenizer  # noqa: E402


def common_prefix(a: str, b: str) -> int:
    n = 0
    for x, y in zip(a, b):
        if x != y:
            break
        n += 1
    return n


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("gguf")
    ap.add_argument("--llama-simple", required=True, help="llama.cpp llama-simple binary")
    ap.add_argument("--prompts", default=str(Path(__file__).with_name("verify_prompts.json")))
    ap.add_argument("--tokens", type=int, default=32)
    ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--json", help="write results here")
    args = ap.parse_args()

    tok = Tokenizer(models_dir() / TOKENIZER_FILES[0].local)
    prompts = json.load(open(args.prompts))
    eng = Engine(args.gguf, n_threads=args.threads, n_seq=1, ctx=512)
    rows = []
    for i, ids in enumerate(prompts):
        n = len(ids)
        lg, _ = eng.decode([0] * n, ids, list(range(n)), [n - 1])
        pos, out, logits = n, [], []
        while len(out) < args.tokens:
            t = int(lg[0].argmax())
            if t in tok.stop_ids:
                break
            out.append(t)
            logits.append(lg[0])
            lg, _ = eng.decode([0], [t], [pos], [0])
            pos += 1
        prompt = tok.decode(ids)
        p = subprocess.run([args.llama_simple, "-m", args.gguf, "-n", str(args.tokens), "-ngl", "0", prompt],
                           capture_output=True, check=True)
        stdout = p.stdout.decode("utf-8", "replace")
        if not stdout.startswith(prompt):
            sys.exit(f"unexpected llama-simple output for prompt {i}: {stdout[:200]!r}")
        theirs = stdout[len(prompt):]
        theirs = theirs[:-1] if theirs.endswith("\n") else theirs  # llama-simple prints a final newline
        ours = tok.decode(out)
        shorter = min(len(ours), len(theirs))
        m = common_prefix(ours, theirs)
        row = {"prompt": i, "ours": ours, "llama": theirs, "common_prefix_chars": m,
               "shorter_chars": shorter, "same_up_to_shorter": m == shorter}
        if m < shorter:
            # first step where our text leaves llama.cpp's; compare our logits of both choices there
            k = next(j for j in range(len(out)) if not theirs.startswith(s := tok.decode(out[:j + 1]))
                     and not s.endswith("\ufffd"))
            alt = tok.encode(theirs[len(tok.decode(out[:k])):])[0]
            row["diverge_step"] = k
            row["logit_gap_ours_vs_llama_choice"] = round(float(logits[k][out[k]] - logits[k][alt]), 4)
        rows.append(row)
        gap = f", logit gap {row['logit_gap_ours_vs_llama_choice']}" if m < shorter else ""
        print(f"prompt {i}: common prefix {m}/{shorter} chars{gap}\n  dasmind:   {ours!r}\n  llama.cpp: {theirs!r}",
              flush=True)
    eng.close()
    if args.json:
        res = {"model": Path(args.gguf).name, "tokens": args.tokens, "rows": rows}
        Path(args.json).write_text(json.dumps(res, ensure_ascii=False, indent=1) + "\n")


if __name__ == "__main__":
    main()
