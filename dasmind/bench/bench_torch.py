"""PyTorch baseline for the same model (dequantized ternary weights in a stock HF Qwen3 graph).

Mirrors llama-bench's pp512 / tg128 methodology: prefill of N random tokens, then
greedy single-token decode with the HF KV cache, best of --reps.  Needs torch + transformers.

  python3 bench/bench_torch.py ~/.dasmind/models/Ternary-Bonsai-1.7B-PQ2_0.gguf \
      --configs cpu:float32,cpu:bfloat16,mps:float16 --out torch.json
"""
from __future__ import annotations

import argparse
import gc
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dasmind.reference import build_reference  # noqa: E402


def main():
    import torch
    from transformers import DynamicCache

    ap = argparse.ArgumentParser()
    ap.add_argument("gguf")
    ap.add_argument("--configs", default="cpu:float32,cpu:bfloat16,mps:float16")
    ap.add_argument("--pp", type=int, default=512)
    ap.add_argument("--tg", type=int, default=128)
    ap.add_argument("--depth", type=int, default=0, help="KV depth before the timed decode")
    ap.add_argument("--reps", type=int, default=2)
    ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--out")
    args = ap.parse_args()
    torch.set_grad_enabled(False)
    if args.threads:
        torch.set_num_threads(args.threads)

    def sync(dev):
        if dev == "mps":
            torch.mps.synchronize()

    res = {"torch": torch.__version__, "threads": torch.get_num_threads(), "pp": args.pp, "tg": args.tg,
           "depth": args.depth, "results": []}
    for cfg in args.configs.split(","):
        dev, dt = cfg.split(":")
        if dev == "mps" and not torch.backends.mps.is_available():
            continue
        dtype = getattr(torch, dt)
        t0 = time.perf_counter()
        model, _ = build_reference(args.gguf, dtype=dtype, device=dev)
        load_s = time.perf_counter() - t0
        g = torch.Generator().manual_seed(0)
        x = torch.randint(100, 5000, (1, args.pp), generator=g).to(dev)

        def prefill():
            sync(dev)
            t = time.perf_counter()
            model(x, use_cache=False)
            sync(dev)
            return time.perf_counter() - t

        def decode():
            cache = DynamicCache()
            ctx = torch.randint(100, 5000, (1, max(args.depth, 1)), generator=g).to(dev)
            out = model(ctx, past_key_values=cache, use_cache=True)
            tok = out.logits[:, -1:].argmax(-1)
            sync(dev)
            t = time.perf_counter()
            for _ in range(args.tg):
                out = model(tok, past_key_values=cache, use_cache=True)
                tok = out.logits[:, -1:].argmax(-1)
            sync(dev)
            return time.perf_counter() - t

        prefill()  # warm-up (MPS shader compilation, allocator)
        pp = args.pp / min(prefill() for _ in range(args.reps))
        tg = args.tg / min(decode() for _ in range(args.reps))
        row = {"device": dev, "dtype": dt, "load_s": round(load_s, 1), "pp_tok_s": round(pp, 1), "tg_tok_s": round(tg, 1)}
        print(json.dumps(row), flush=True)
        res["results"].append(row)
        del model
        gc.collect()
        if dev == "mps":
            torch.mps.empty_cache()
    if args.out:
        Path(args.out).write_text(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
