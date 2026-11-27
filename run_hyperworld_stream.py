"""Benchmark 3: streaming byte LM / code-trace rolling-horizon ablation M0-M6.

Text  : FineWeb-Edu (sample-10BT rows 0..1199 stream, 1200..1299 held out).  B parallel
        contiguous lanes, each step consumes the next T bytes of every lane.  The loss of a batch
        is recorded *before* the optimizer step on it (prequential / predict-then-learn, the
        protocol of MicroStream's rolling_horizon_eval), reported in bits per byte.  Fixed LR for
        every variant (MicroStream's UNGS A/B was LR-confounded; here all variants share one LR).
Code  : a stream of valid Python programs  a,b,c,d,e=0,1,2,3,4 / x,y=y,x;assert z==v ... .
        The asserted digit is the current value of a variable, i.e. an S5 state-tracking query.
        Training programs have 2..12 statements; tests use 8..64 statements and are preceded by
        an unrelated program, so the state must also be reset at the header.
Perm  : a reset word stream  #<letters>=d  where each letter is one of the 2 A5 generators of
        benchmark 1 (task A5_2) and d = sigma(0) for the segment's word (a 5-state automaton whose
        transition group is the simple group A5).  Training segments have 1..16 letters; tests use
        16..128 letters after an unrelated segment.  Isolates "non-solvable tracking + reset inside
        a byte stream" from the parsing/query routing of the code trace.  (An S5_8 pilot at 800
        steps left every variant at chance, so the grid uses the 2-generator A5 alphabet.)
"""

from __future__ import annotations

import argparse
import functools
import json
import math
import os
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import torch
import torch.nn.functional as F

from hyperworld.gate import bootstrap_ci, claim_gate
from hyperworld.stream import (
    VARIANT_DESC, VARIANTS, ByteLM, exec_check, make_perm_segment, make_program, program_stream,
)

OUT = "reports/hyperworld_20261127/results"
LN2 = math.log(2.0)
TEXT_B, TEXT_T, TEXT_STEPS, TEXT_LR = 16, 256, 1000, 2e-3
CODE_B, CODE_T, CODE_STEPS, CODE_LR = 32, 256, 1500, 3e-3
TEST_LENS = (8, 16, 32, 64)
# bench -> (segment maker, train lengths lo..hi, test lengths, eval sequences per length, eval seed base)
TRACE = {
    "code": (make_program, (2, 12), TEST_LENS, 64, 50_000),
    "perm": (functools.partial(make_perm_segment, group="A5_2"), (1, 16), (16, 32, 64, 128), 256, 60_000),
}
TRACE_B = {"code": CODE_B, "perm": 16}


def load_text():
    rows = [json.loads(line)["text"] for line in open("data/fineweb_edu/rows_0_1300.jsonl")]
    return "\n\n".join(rows[:1200]).encode(), "\n\n".join(rows[1200:]).encode()


def _bytes_tensor(b: bytes) -> torch.Tensor:
    return torch.frombuffer(bytearray(b), dtype=torch.uint8).long()


def _opt(model, lr):
    return torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)


def _step(model, opt, x, y, lr=None):
    if lr is not None:
        for g in opt.param_groups:
            g["lr"] = lr
    logits, aux = model(x)
    ce = F.cross_entropy(logits.reshape(-1, 256), y.reshape(-1))
    opt.zero_grad(set_to_none=True)
    (ce + aux).backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    opt.step()
    return logits.detach(), float(ce.detach()) / LN2


@torch.no_grad()
def eval_bpb(model, data: torch.Tensor, T: int, max_chunks: int = 64) -> float:
    n = min(max_chunks, (len(data) - 1) // T)
    x = data[: n * T].view(n, T)
    y = data[1 : n * T + 1].view(n, T)
    tot = 0.0
    for i in range(0, n, 16):
        logits, _ = model(x[i : i + 16])
        tot += float(F.cross_entropy(logits.reshape(-1, 256), y[i : i + 16].reshape(-1), reduction="sum"))
    return tot / (n * T) / LN2


def run_text(variant: str, seed: int, steps: int) -> dict:
    torch.set_num_threads(2)
    torch.manual_seed(seed)
    train, held = load_text()
    arr = _bytes_tensor(train)
    lane = len(arr) // TEXT_B
    assert lane >= steps * TEXT_T + 1
    lanes = arr[: TEXT_B * lane].view(TEXT_B, lane)
    model = ByteLM(variant)
    opt = _opt(model, TEXT_LR)
    preq, t0 = [], time.time()
    for i in range(steps):
        c = lanes[:, i * TEXT_T : (i + 1) * TEXT_T + 1]
        _, bpb = _step(model, opt, c[:, :-1], c[:, 1:])
        preq.append(bpb)
    sec = time.time() - t0
    model.eval()
    h = _bytes_tensor(held)
    q = len(preq) // 4
    return {
        "bench": "text", "variant": variant, "seed": seed, "steps": steps,
        "params": sum(p.numel() for p in model.parameters()),
        "preq_bpb_all": float(np.mean(preq)), "preq_bpb_last25": float(np.mean(preq[-q:])),
        "preq_curve": [float(np.mean(preq[j : j + 50])) for j in range(0, steps, 50)],
        "held_bpb_T256": eval_bpb(model, h, 256), "held_bpb_T1024": eval_bpb(model, h, 1024, 16),
        "bytes_per_s": steps * TEXT_B * TEXT_T / sec, "seconds": round(sec, 1),
    }


def _code_eval_set(seed: int, L: int, prefix: bool = True, bench: str = "code"):
    maker, (lo, hi), _, n, base = TRACE[bench]
    rng = np.random.default_rng(base + 97 * seed + L)
    seqs, pos, ans = [], [], []
    for _ in range(n):
        pre = maker(rng, int(rng.integers(lo, hi + 1)))[0] if prefix else ""
        text, a = maker(rng, L)
        seqs.append((pre + text).encode())
        pos.append([len(pre) + p for p, _ in a])
        ans.append([v for _, v in a])
    width = max(len(s) for s in seqs)
    x = torch.full((n, width), ord("\n"), dtype=torch.long)
    for i, s in enumerate(seqs):
        x[i, width - len(s):] = _bytes_tensor(s)  # left-pad with newlines so positions shift equally
        pos[i] = [p + width - len(s) for p in pos[i]]
    return x, pos, ans


@torch.no_grad()
def code_accuracy(model, seed: int, L: int, prefix: bool = True, bench: str = "code") -> dict:
    x, pos, ans = _code_eval_set(seed, L, prefix=prefix, bench=bench)
    hits, tot, by_k = 0, 0, np.zeros(L)
    for i in range(0, x.shape[0], 16):
        logits, _ = model(x[i : i + 16])
        for j in range(logits.shape[0]):
            p = torch.tensor(pos[i + j]) - 1  # logits at t predict byte t+1
            pred = logits[j, p].argmax(-1) - ord("0")
            ok = (pred == torch.tensor(ans[i + j])).numpy()
            hits += int(ok.sum()); tot += ok.size; by_k += ok
    return {"acc": hits / tot, "acc_last_quarter": float(by_k[-max(1, L // 4):].mean() / x.shape[0])}


def run_code(variant: str, seed: int, steps: int, bench: str = "code") -> dict:
    torch.set_num_threads(2)
    torch.manual_seed(seed)
    maker, (lo, hi), lens, _, _ = TRACE[bench]
    B = TRACE_B[bench]
    rng = np.random.default_rng(777 + seed + (0 if bench == "code" else 1000))
    data, mask = program_stream(rng, steps * B * CODE_T + CODE_T + 1, lo, hi, maker)
    if bench == "code":
        for t in data.decode().split("a,b,c,d,e=")[1:6]:
            exec_check("a,b,c,d,e=" + t)
    arr = _bytes_tensor(data)
    model = ByteLM(variant)
    opt = _opt(model, CODE_LR)
    preq, preq_acc, t0 = [], [], time.time()
    warm = steps // 15
    for i in range(steps):
        lr = CODE_LR * (min(1.0, (i + 1) / warm) * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * i / steps))))
        off = i * B * CODE_T
        c = arr[off : off + B * CODE_T + 1]
        x, y = c[:-1].view(B, CODE_T), c[1:].view(B, CODE_T)
        m = mask[off + 1 : off + B * CODE_T + 1].view(B, CODE_T)
        logits, bpb = _step(model, opt, x, y, lr)
        preq.append(bpb)
        if m.any():
            preq_acc.append(float((logits.argmax(-1)[m] == y[m]).float().mean()))
    sec = time.time() - t0
    model.eval()
    q = steps // 4
    res = {
        "bench": bench, "variant": variant, "seed": seed, "steps": steps,
        "params": sum(p.numel() for p in model.parameters()),
        "preq_bpb_all": float(np.mean(preq)), "preq_bpb_last25": float(np.mean(preq[-q:])),
        "preq_answer_acc_last25": float(np.mean(preq_acc[-q:])),
        "preq_curve": [float(np.mean(preq_acc[j : j + 50])) for j in range(0, len(preq_acc), 50)],
        "bytes_per_s": steps * B * CODE_T / sec, "seconds": round(sec, 1),
    }
    for L in lens:
        res[f"L{L}"] = code_accuracy(model, seed, L, prefix=True, bench=bench)
    res[f"L{lens[0]}_noprefix"] = code_accuracy(model, seed, lens[0], prefix=False, bench=bench)
    return res


def _job(args):
    bench, variant, seed, steps = args
    return run_text(variant, seed, steps) if bench == "text" else run_code(variant, seed, steps, bench)


def summarize(rows: list[dict]) -> dict:
    out = {"variants": VARIANT_DESC, "text": {}, "code": {}, "perm": {}, "gates": {}}
    by = {}
    for r in rows:
        by.setdefault((r["bench"], r["variant"]), []).append(r)
    metrics = {
        "text": [("preq_bpb_all", True), ("preq_bpb_last25", True), ("held_bpb_T256", True), ("held_bpb_T1024", True)],
    }
    for bench, (_, _, lens, _, _) in TRACE.items():
        metrics[bench] = ([("preq_bpb_last25", True), ("preq_answer_acc_last25", False)]
                          + [(f"L{L}.acc", False) for L in lens] + [(f"L{lens[0]}_noprefix.acc", False)])

    def get(r, key):
        a, *b = key.split(".")
        return r[a][b[0]] if b else r[a]

    for bench, mets in metrics.items():
        if not any(b == bench for b, _ in by):
            continue
        for v in VARIANTS:
            rs = sorted(by.get((bench, v), []), key=lambda r: r["seed"])
            if not rs:
                continue
            d = {"n": len(rs), "params": rs[0]["params"], "bytes_per_s": float(np.mean([r["bytes_per_s"] for r in rs]))}
            for key, _ in mets:
                d[key] = bootstrap_ci([get(r, key) for r in rs])
            out[bench][v] = d
        pairs = [("M0", "M1"), ("M0", "M2"), ("M0", "M3"), ("M2", "M3"), ("M3", "M4"), ("M4", "M5"), ("M5", "M6"), ("M0", "M6"), ("M2", "M6"), ("M2", "M5"), ("M5", "M5h"), ("M5", "M5o"), ("M2", "M5o"), ("M5", "M5L"), ("M5o", "M5Lo"), ("M2", "M5L"), ("M2", "M5Lo")]
        for c, v in pairs:
            rc = {r["seed"]: r for r in by.get((bench, c), [])}
            rv = {r["seed"]: r for r in by.get((bench, v), [])}
            seeds = sorted(set(rc) & set(rv))
            if not seeds:
                continue
            for key, lower in mets:
                out["gates"][f"{bench}:{v}_vs_{c}:{key}"] = claim_gate(
                    [get(rc[s], key) for s in seeds], [get(rv[s], key) for s in seeds], lower_is_better=lower
                )
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--bench", default="text,code")
    ap.add_argument("--variants", default="M0,M1,M2,M3,M4,M5,M6")  # diagnostic variants (M5h, M5o, ...) are opt-in
    ap.add_argument("--text-steps", type=int, default=TEXT_STEPS)
    ap.add_argument("--code-steps", type=int, default=CODE_STEPS)
    ap.add_argument("--perm-steps", type=int, default=CODE_STEPS)
    a = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    path = f"{OUT}/stream_runs.jsonl"
    done = set()
    if os.path.exists(path):
        for line in open(path):
            r = json.loads(line)
            done.add((r["bench"], r["variant"], r["seed"]))
    jobs = []
    for bench in a.bench.split(","):
        for seed in range(a.seeds):
            for v in a.variants.split(","):
                if (bench, v, seed) not in done:
                    jobs.append((bench, v, seed, {"text": a.text_steps, "code": a.code_steps, "perm": a.perm_steps}[bench]))
    with ProcessPoolExecutor(a.workers) as ex:
        for r in ex.map(_job, jobs):
            with open(path, "a") as f:
                f.write(json.dumps(r) + "\n")
            extra = r.get("held_bpb_T256", r.get("L64", {}).get("acc"))
            print(r["bench"], r["variant"], r["seed"], round(r["preq_bpb_last25"], 4), extra, r["seconds"], flush=True)
    rows = [json.loads(line) for line in open(path)]
    json.dump(summarize(rows), open(f"{OUT}/stream_summary.json", "w"), indent=1)


if __name__ == "__main__":
    main()
