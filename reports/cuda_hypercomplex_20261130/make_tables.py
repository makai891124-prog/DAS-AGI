"""Print the markdown tables of REPORT.md from results/*.json[l].

    python reports/cuda_hypercomplex_20261130/make_tables.py
"""

import json
from pathlib import Path

RES = Path(__file__).resolve().parent / "results"


def cuda_tables():
    d = json.loads((RES / "bench_cuda.json").read_text())
    print("### primitives (fp32, median of per-iteration synchronised times)\n")
    print("| op | B | T | K | torch fwd ms | CUDA fwd ms | fwd x | torch fwd+bwd ms | CUDA fwd+bwd ms | fwd+bwd x |")
    print("|---|---|---|---|---|---|---|---|---|---|")
    for p in d["primitives"]:
        print(
            f"| {p['op']} | {p['B']} | {p['T']} | {p['K']} | {p['torch_fwd']['median_ms']:.3f} | {p['cuda_fwd']['median_ms']:.3f} "
            f"| {p['speedup_fwd']:.1f} | {p['torch_fwdbwd']['median_ms']:.3f} | {p['cuda_fwdbwd']['median_ms']:.3f} | {p['speedup_fwdbwd']:.1f} |"
        )
    print("\n### training step throughput (tokens/s, fwd+bwd+AdamW)\n")
    print("| config | CPU torch (original) | GPU torch | GPU torch+graph | GPU CUDA | GPU CUDA+graph | CUDA / torch | CUDA+graph / torch+graph | CUDA+graph / CPU |")
    print("|---|---|---|---|---|---|---|---|---|")
    for m in d["models"]:
        t = {k: v["tokens_per_s"] for k, v in m["modes"].items()}
        print(
            f"| {m['task']} | {t['cpu_torch']:,.0f} | {t['gpu_torch']:,.0f} | {t['gpu_torch+graph']:,.0f} | {t['gpu_cuda']:,.0f} "
            f"| {t['gpu_cuda+graph']:,.0f} | {t['gpu_cuda'] / t['gpu_torch']:.1f} | {t['gpu_cuda+graph'] / t['gpu_torch+graph']:.1f} "
            f"| {t['gpu_cuda+graph'] / t['cpu_torch']:.0f} |"
        )
    print("\n### kernel gate (loss delta / tps ratio / p99 regress / extra MB)\n")
    for m in d["models"]:
        for k, g in m["gates"].items():
            c = g["checks"]
            print(f"- {m['task']} {k}: {g['verdict']}  d_loss={c['loss_delta']:.2g} tps x{c['tps_ratio']:.2f} p99 {c['p99_regress']:+.2f} mem {c['extra_mem_mb']:+.0f} MB")


def group_table():
    p = RES / "experiments_summary.json"
    if not p.exists():
        return
    s = json.loads(p.read_text())
    print("\n### group tasks (test accuracy on lengths 256-1000, per seed)\n")
    print("| task | model | params | seeds solved (test>=0.99) | test mean [95% CI] | per-seed test | restarts used |")
    print("|---|---|---|---|---|---|---|")
    for task, ms in s["group"].items():
        for m, r in ms.items():
            mean, lo, hi = r["test_mean_ci"]
            print(
                f"| {task} | {m} | {r['params']} | {r['solved_seeds(test>=0.99)']}/{r['n']} | {mean:.3f} [{lo:.3f}, {hi:.3f}] "
                f"| {', '.join(f'{x:.3f}' for x in r['test'])} | {r['attempts']} |"
            )
    print("\n### stream weight modes (A5 perm stream, M5)\n")
    print("| mode | params | preq answer acc (last 25%) | L16 | L32 | L64 | L128 | train bytes/s |")
    print("|---|---|---|---|---|---|---|---|")
    for m, r in s["stream_weights"].items():
        f = lambda k: f"{r[k][0]:.3f} [{r[k][1]:.3f}, {r[k][2]:.3f}]"
        print(f"| {m} | {r['params']:,} | {f('preq_answer_acc_last25')} | {f('L16')} | {f('L32')} | {f('L64')} | {f('L128')} | {r['bytes_per_s']:,.0f} |")
    print("\n### claim gates (paired by seed, bootstrap CI of the difference)\n")
    for k, g in s["gates"].items():
        print(f"- {k}: {g.get('verdict')}  {json.dumps({a: b for a, b in g.items() if a != 'verdict'})[:220]}")


if __name__ == "__main__":
    cuda_tables()
    group_table()
