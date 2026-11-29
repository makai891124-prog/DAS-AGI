"""App-path speculative decoding with a small draft model (e.g. 8B target, 1.7B draft).

Runs the DASMind scheduler itself (adaptive draft length, chunked draft catch-up) on the bench_spec tasks
in three modes: ``plain`` (no speculation), ``lookup`` (prompt-lookup drafts, the app default) and ``draft``
(draft-model drafts). At temperature 0 all modes must give identical tokens; at temperature > 0 the outputs
are samples from the same distribution, so only speed is compared (median over --reps seeds).

  python3 bench/draft_spec.py --model bonsai-8b --draft bonsai-1.7b --temps 0,0.5 --out draft_8b.json
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dasmind import models  # noqa: E402
from dasmind.engine import Engine  # noqa: E402
from dasmind.generate import Request, SamplingParams, Scheduler  # noqa: E402
from dasmind.tokenizer import Tokenizer, render_chat  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from bench_spec import TASKS  # noqa: E402


def run(sched, ids, n, spec, temp, seed):
    for sl in sched.slots:  # the schedulers share the engine's sequences: never reuse another's KV prefix
        sl.tokens = []
    sched.d_tokens = []  # and the draft re-reads the prompt each run (conservative: catch-up counts as decode time)
    r = sched.submit(Request(prompt=ids, params=SamplingParams(temperature=temp, max_new_tokens=n, speculative=spec,
                                                               seed=seed)))
    while (ev := r.events.get())["type"] not in ("done", "error"):
        pass
    if ev["type"] == "error":
        raise RuntimeError(ev)
    return r.generated, ev["stats"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="bonsai-8b")
    ap.add_argument("--draft", default="bonsai-1.7b")
    ap.add_argument("--tokens", type=int, default=192)
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--temps", default="0,0.5")
    ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--tasks", default=",".join(TASKS))
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    gguf, tokp = models.ensure(a.model)
    dgguf, _ = models.ensure(a.draft)
    tok = Tokenizer(tokp)
    eng = Engine(gguf, n_threads=a.threads, n_seq=2, ctx=2048)
    D = Engine(dgguf, n_threads=a.threads, n_seq=1, ctx=2048)
    detok = lambda ids: tok.decode(ids, True)  # noqa: E731
    scheds = {"plain": Scheduler(eng, tok.stop_ids, detok), "lookup": Scheduler(eng, tok.stop_ids, detok),
              "draft": Scheduler(eng, tok.stop_ids, detok, draft=D)}
    rows = []
    try:
        for temp in [float(t) for t in a.temps.split(",")]:
            for name in a.tasks.split(","):
                prompt = TASKS[name]
                ids = tok.encode(render_chat([{"role": "user", "content": prompt}]))
                tps, outs, acc = {m: [] for m in scheds}, {}, {m: [0, 0, 0] for m in scheds}
                for rep in range(a.reps):
                    for m, s in scheds.items():
                        gen, st = run(s, ids, a.tokens, m != "plain", temp, 1000 + rep)
                        tps[m].append(st["decode_tok_s"])
                        acc[m][0] += st.get("spec_drafted", 0)
                        acc[m][1] += st.get("spec_accepted", 0)
                        acc[m][2] += len(gen)
                        outs.setdefault(m, gen)
                row = {"task": name, "temp": temp, "gen_tokens": len(outs["plain"])}
                if temp == 0:
                    row["identical"] = all(outs[m] == outs["plain"] for m in scheds)
                for m in scheds:
                    v = max(tps[m]) if temp == 0 else statistics.median(tps[m])
                    row[f"{m}_tok_s"] = round(v, 2)
                    if m != "plain":
                        row[f"{m}_acceptance"] = round(acc[m][1] / max(acc[m][0], 1), 3)
                        row[f"{m}_drafted_per_token"] = round(acc[m][0] / max(acc[m][2], 1), 3)
                        row[f"{m}_speedup"] = round(v / row["plain_tok_s"], 3)
                print(json.dumps(row, ensure_ascii=False), flush=True)
                rows.append(row)
    finally:
        for s in scheds.values():
            s.shutdown()
        D.close()
        eng.close()
    Path(a.out).write_text(json.dumps({"model": a.model, "draft": a.draft, "tokens": a.tokens, "reps": a.reps,
                                       "rows": rows}, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
