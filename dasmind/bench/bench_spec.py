"""Speculative decoding benchmark: plain greedy vs adaptive prompt-lookup drafting.

For each task the scheduler runs the same greedy request with speculation off and on;
outputs must be token-identical (lossless), and decode tok/s, drafted and accepted
counts are recorded (best of --reps).

  python3 bench/bench_spec.py ~/.dasmind/models/Ternary-Bonsai-1.7B-PQ2_0.gguf --out spec.json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dasmind import models  # noqa: E402
from dasmind.engine import Engine  # noqa: E402
from dasmind.generate import Request, SamplingParams, Scheduler  # noqa: E402
from dasmind.tokenizer import Tokenizer, render_chat  # noqa: E402

CODE = '''def moving_average(xs, k):
    out = []
    for i in range(len(xs) - k + 1):
        window = xs[i:i + k]
        out.append(sum(window) / k)
    return out


def normalise(xs):
    lo, hi = min(xs), max(xs)
    return [(x - lo) / (hi - lo) for x in xs]
'''
DOC = ("DASMind 是一个在本地运行的三值大语言模型推理引擎。它把每个权重压缩成 -1、0、+1 三种取值，"
       "每 128 个权重共享一个 FP16 缩放因子，因此 17 亿参数的模型只占 457 MB。推理内核使用 ARM 的 "
       "USDOT 与 USMMLA 整数点积指令，单 token 解码在 Apple M4 上达到每秒一百多个 token。系统还带有"
       "基于 SQLite 与二值超维向量的长期记忆，可以在不同会话之间回忆用户告诉它的事实。")
TASKS = {
    "open_zh": "写一段两百字左右的短文，介绍秋天的杭州西湖。",
    "open_en": "Write a short story (about 150 words) about a robot who learns to paint.",
    "repeat": "请把下面这句话原样重复三遍，每遍一行：今天天气很好，我们一起去公园散步吧。",
    "count": "List the numbers from 1 to 40 separated by commas, nothing else.",
    "code_edit": "Add type hints and a docstring to every function in this code, and return the full code:\n\n" + CODE,
    "summarise": "用三句话总结下面这段话，尽量使用原文中的说法：\n\n" + DOC,
    "translate": "Translate into English:\n\n" + DOC,
}


def run(sched, ids, n, spec):
    r = sched.submit(Request(prompt=ids, params=SamplingParams(temperature=0, max_new_tokens=n, speculative=spec)))
    while (ev := r.events.get())["type"] not in ("done", "error"):
        pass
    if ev["type"] == "error":
        raise RuntimeError(ev)
    return r.generated, ev["stats"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("gguf", nargs="?")
    ap.add_argument("--tokens", type=int, default=192)
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--out")
    args = ap.parse_args()
    gguf, tokp = models.ensure(args.gguf or models.DEFAULT_MODEL)
    tok = Tokenizer(tokp)
    eng = Engine(gguf, n_seq=2, ctx=2048)
    sched = Scheduler(eng, tok.stop_ids, lambda ids: tok.decode(ids, True))
    rows = []
    try:
        for name, prompt in TASKS.items():
            ids = tok.encode(render_chat([{"role": "user", "content": prompt}]))
            best = {}
            outs = {}
            for _ in range(args.reps):
                for spec in (False, True):
                    gen, st = run(sched, ids, args.tokens, spec)
                    outs.setdefault(spec, gen)
                    assert gen == outs[spec], "greedy output changed between repetitions"
                    if spec not in best or st["decode_tok_s"] > best[spec]["decode_tok_s"]:
                        best[spec] = st
            same = outs[False] == outs[True]
            row = {"task": name, "gen_tokens": len(outs[True]), "identical": same,
                   "plain_tok_s": round(best[False]["decode_tok_s"], 1), "spec_tok_s": round(best[True]["decode_tok_s"], 1),
                   "drafted": best[True].get("spec_drafted", 0), "accepted": best[True].get("spec_accepted", 0)}
            row["speedup"] = round(row["spec_tok_s"] / row["plain_tok_s"], 3)
            print(json.dumps(row, ensure_ascii=False), flush=True)
            rows.append(row)
    finally:
        sched.shutdown()
        eng.close()
    if args.out:
        Path(args.out).write_text(json.dumps({"model": Path(gguf).name, "tokens": args.tokens, "rows": rows},
                                             ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
