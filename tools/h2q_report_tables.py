"""Markdown tables of the H2Q cell report, generated from the raw JSON in reports/h2q_cell_20261202/results/.

  python tools/h2q_report_tables.py            # writes reports/h2q_cell_20261202/results/tables.md and prints it

The cell-task and language-model tables come from the two existing aggregators and are appended verbatim:
  tools/aggregate_cell.py  and  tools/run_h2q_ablation.py table
"""
import glob
import json
import os
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT, "reports", "h2q_cell_20261202", "results")


def load(name):
    with open(os.path.join(RES, name), encoding="utf-8") as f:
        return json.load(f)


def table(head, rows):
    out = ["| " + " | ".join(head) + " |", "|" + "|".join("---" for _ in head) + "|"]
    out += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return "\n".join(out)


def tps(x):
    return f"{x:,.0f}"


def original_vs_port():
    rows = []
    o = load("baseline_orig.json")
    rows.append(("`main.py` unmodified (original code, original attention layout)", o["ms_per_step"], o["tokens_per_s"], o["peak_vram_gb"], "-"))
    for name, what in (
        ("torch_orig_asshipped.json", "same model in our harness (the original `main.py` classes imported unchanged)"),
        ("torch_port_einsum.json", "`hyperworld.h2q`, original dataflow (two einsums per HKL), Hamilton matrix by one gather, SDPA attention"),
        ("torch_dense_batched.json", "+ materialise W once per step, batched dense matmuls"),
        ("torch_dense_batched_fused.json", "+ fused AdamW  (= the `fast` path, original layout)"),
        ("torch_dense_heads_fused.json", "same, fixed (`heads`) attention layout"),
    ):
        r = load(name)
        rows.append((what, r["ms_per_step"], r["tokens_per_s"], r["peak_vram_gb"], f"{r['val_bpb']:.3f}"))
    return table(["configuration (1,127,968 parameters)", "ms/step", "tokens/s", "peak VRAM GB", "val BPB (400 steps)"],
                 [(a, f"{b:.1f}", tps(c), f"{d:.2f}", e) for a, b, c, d, e in rows])


def rust_original():
    r = load("rust_orig_400.json")
    return (f"Rust CPU, original configuration, 400 steps: {r['tokens_per_s']:,.0f} tokens/s "
            f"(median step {r['ms_per_step_median']:.0f} ms), val BPB {r['val_bpb']:.3f}, peak RSS {r['peak_rss_mb']:.0f} MB, {r['seconds']:.0f} s")


def torch_mixers():
    rows = load("torch_mixers.json")
    by = {}
    for r in rows:
        by.setdefault(r["mixer"], {})[r["seq"]] = r
    cells = []
    for m, d in by.items():
        row = [m]
        for seq in (128, 1024):
            r = d[seq]
            row += [tps(r["tokens_per_s"]), f"{r['peak_vram_gb']:.2f}", f"{r['params']/1e6:.2f}"]
        cells.append(row)
    return table(["mixer", "T=128 B=24 tok/s", "VRAM GB", "params M", "T=1024 B=8 tok/s", "VRAM GB", "params M"], cells)


def torch_scale():
    rows = [r for r in load("torch_scale.json") if r.get("depth") == 12]
    by = {}
    for r in rows:
        by.setdefault(r["dim"], {})[r["structure"]] = r
    cells = []
    for dim, d in sorted(by.items()):
        h, n = d["hamilton"], d["dense"]
        cells.append((dim, f"{h['params']/1e6:.2f}", f"{n['params']/1e6:.1f}", f"{h['peak_vram_gb']:.2f}", f"{n['peak_vram_gb']:.2f}",
                      f"{h['ms_per_step']:.1f}", f"{n['ms_per_step']:.1f}", tps(h["tokens_per_s"]), tps(n["tokens_per_s"])))
    return table(["dim", "params M (hamilton)", "params M (dense)", "VRAM GB (hamilton)", "VRAM GB (dense)",
                  "ms/step (hamilton)", "ms/step (dense)", "tok/s (hamilton)", "tok/s (dense)"], cells)


def torch_depth():
    rows = [r for r in load("torch_scale.json") if r.get("depth", 12) != 12]
    by = {}
    for r in rows:
        by.setdefault(r["depth"], {})[bool(r.get("checkpoint"))] = r
    cells = []
    for depth, d in sorted(by.items()):
        a, c = d[False], d[True]
        cost = f"{c['ms_per_step']/a['ms_per_step']:.2f}x" if a["peak_vram_gb"] < 15 else "n/a (no-checkpoint run thrashes at the 16 GB limit)"
        cells.append((depth, f"{a['params']/1e6:.2f}", f"{a['peak_vram_gb']:.2f}", f"{a['ms_per_step']:.0f}",
                      f"{c['peak_vram_gb']:.2f}", f"{c['ms_per_step']:.0f}", f"{a['peak_vram_gb']/c['peak_vram_gb']:.2f}x", cost))
    return table(["depth", "params M", "VRAM GB", "ms/step", "VRAM GB (checkpoint)", "ms/step (checkpoint)", "memory saved", "time cost"], cells)


def rust_instances():
    rows = load("rust_instances.json")
    by = {}
    for r in rows:
        by.setdefault(r["config"], {})[r["instances"]] = r
    cells = []
    for cfg, d in by.items():
        mixer = cfg.split("mixer: ")[1].split(",")[0]
        ks = sorted(d)
        cells.append([mixer] + [tps(d[k]["tokens_per_s_aggregate"]) for k in ks] + [f"{d[ks[-1]]['tokens_per_s_aggregate']/d[1]['tokens_per_s_aggregate']:.1f}x",
                                                                              f"{d[1]['peak_rss_mb']:.0f} -> {d[ks[-1]]['peak_rss_mb']:.0f}"])
    ks = sorted(next(iter(by.values())))
    head = ["mixer"] + [f"K={k} x {d_t} thr" for k, d_t in zip(ks, [24 // k for k in ks])] + ["K=24 / K=1", "RSS MB (K=1 -> 24)"]
    return table(head, cells)


def rust_full():
    rows = load("rust_full.json")
    return table(["instances x threads", "aggregate tok/s", "per-instance tok/s", "ms/step (slowest)", "peak RSS GB"],
                 [(f"{r['instances']} x {r['threads_per_instance']}", tps(r["tokens_per_s_aggregate"]), tps(r["tokens_per_s_per_instance"]),
                   f"{r['ms_per_step_slowest_instance']:.0f}", f"{r['peak_rss_mb']/1024:.2f}") for r in rows])


def rust_seq():
    rows = load("rust_seq.json")
    by = {}
    for r in rows:
        by.setdefault(r["mixer"], {})[r["seq"]] = r
    seqs = sorted({s for d in by.values() for s in d})
    cells = []
    for m, d in by.items():
        cells.append([m] + [f"{tps(d[s]['tokens_per_s'])} ({d[s]['peak_rss_mb']:.0f} MB)" if s in d else "not run" for s in seqs])
    return table(["mixer"] + [f"T={s}" for s in seqs], cells)


def rust_memory():
    rows = load("rust_memory.json")
    by = {}
    for r in rows:
        by.setdefault(r["depth"], {})[r["mem"]] = r
    return table(["depth", "params M", "store MB", "reversible MB", "saved", "store tok/s", "reversible tok/s", "time cost"],
                 [(dp, f"{d['store']['params']/1e6:.2f}", f"{d['store']['peak_rss_mb']:.0f}", f"{d['rev']['peak_rss_mb']:.0f}",
                   f"{d['store']['peak_rss_mb']/d['rev']['peak_rss_mb']:.2f}x", tps(d["store"]["tokens_per_s"]), tps(d["rev"]["tokens_per_s"]),
                   f"{d['store']['tokens_per_s']/d['rev']['tokens_per_s']-1:+.1%}") for dp, d in sorted(by.items())])


def words():
    cells = []
    for f in sorted(glob.glob(os.path.join(RES, "words_*.json"))):
        j = json.load(open(f, encoding="utf-8"))
        d = j["instances_detail"]
        steps = sorted(x["steps"] for x in d)
        opts = j["opts"]
        stop = opts.split("stop_acc: ")[1].split(",")[0]
        stop_len = opts.split("stop_len: ")[1].split(",")[0]
        cells.append((os.path.basename(f)[6:-5], j["task"], j["instances"], f"{stop} / {stop_len}", f"{steps[0]} / {steps[len(steps)//2]} / {steps[-1]}",
                      f"{j['solved_ge_0.99']}/{j['instances']}", f"{j['mean_test_acc']:.3f}", f"{j['selected_test_acc']:.3f}",
                      f"{j['wall_s']:.1f}", f"{j['sum_instance_s']:.0f}", f"{j['peak_rss_mb']:.0f}"))
    return table(["run", "task", "K", "stop_acc / stop_len", "steps min / median / max", "solved (>=0.99 at T=512)", "mean acc @512", "selected acc @512",
                  "wall s", "sum of instance s", "RSS MB"], cells)


def shell(cmd):
    p = subprocess.run([sys.executable, *cmd], cwd=ROOT, capture_output=True, text=True, encoding="utf-8",
                       env={**os.environ, "PYTHONPATH": ROOT, "PYTHONUTF8": "1"})
    return p.stdout.strip()


def main():
    parts = [
        ("Original vs torch fast port (GPU, fp16, B=24, T=128, 12 layers)", original_vs_port()),
        ("Rust CPU on the original configuration", rust_original()),
        ("Token mixers on the GPU (torch, 200 steps)", torch_mixers()),
        ("Model scale on one 16 GB GPU, 12 layers (torch)", torch_scale()),
        ("Depth at dim 768, hamilton (torch), with and without activation checkpointing", torch_depth()),
        ("Rust parallel instances, small cell (dim 128, depth 4): aggregate tokens/s, K instances x (24/K) threads", rust_instances()),
        ("Rust parallel instances, full scale (dim 768, depth 12, attention, B=24, T=128)", rust_full()),
        ("Rust sequence length, small cell, 16,384 tokens per step: tokens/s (peak RSS)", rust_seq()),
        ("Rust memory: stored vs reversible activations (dim 768, B=8, T=128)", rust_memory()),
        ("Rust word problems, K parallel instances (one thread each)", words()),
        ("Cell tasks (torch, restarts, mean +- sd over seeds)", shell([os.path.join("tools", "aggregate_cell.py"), os.path.join("reports", "h2q_cell_20261202", "results", "cell_runs_*.jsonl")])),
        ("Language model ablation (WikiText-2 bytes, 2000 steps, val BPB; ms/step of this table is contaminated, use the clean tables)", shell([os.path.join("tools", "run_h2q_ablation.py"), "table"])),
    ]
    text = "\n\n".join(f"### {t}\n\n{b}" for t, b in parts) + "\n"
    with open(os.path.join(RES, "tables.md"), "w", encoding="utf-8") as f:
        f.write(text)
    print(text)


if __name__ == "__main__":
    main()
