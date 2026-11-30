"""Experiments for the quaternion analysis of "Symmetry in Time" (arXiv:2611.17162).

Run from the repo root:  python run_symmetry_in_time.py            (writes reports/symmetry_in_time_20261201/)
Everything except the GPU timing block is deterministic float64 NumPy; seeds are fixed.
"""

from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path

import numpy as np

from hyperworld import qtrack as qt
from hyperworld import qubit as qb
from hyperworld.tasks import word_problem

OUT = Path(__file__).parent / "reports" / "symmetry_in_time_20261201"
RES, FIG = OUT / "results", OUT / "figures"


def e1_groups():
    out = {}
    for name in ("Q8", "2T", "2O", "2I", "Dic6"):
        G = qt.binary_group(name)
        dl, perfect = G.derived_series_lengths()
        out[name] = {
            "order": G.order,
            "abelian": G.is_abelian(),
            "center_order": G.center_order(),
            "derived_length": dl,
            "perfect": perfect,
            "involutions": int((G.orders() == 2).sum()),
            **qt.readout_margin(G),
        }
    return out


def e2_exact_tracking():
    out = {"A5": {}, "S5": {}}
    G = qt.binary_group("2I")
    L = qt.A5Lift(G)
    qmul, one_c, reps, cid = G.quotient()
    for n in (2, 4, 8, 16, 32):
        wp = word_problem("A5", n)
        perms = [tuple(int(v) for v in wp.elems[g]) for g in wp.gens]
        tok_q = np.array([G.index_of(L.lift(p)) for p in perms])
        pi_class = np.array([L.iso[tuple(int(v) for v in e)] for e in wp.elems])
        cert = qt.bfs_certificate(
            G, tok_q, wp.gens, wp.mul, wp.identity, lambda q, p: cid[q] == pi_class[p]
        )
        acc = qt.track_a5(n, lengths=(8, 64, 256, 1000, 4000), n_words=100, seed=n)
        out["A5"][f"n={n}"] = {"certificate": cert, "accuracy_by_length": acc}
    for n in (2, 8, 32):
        m = qt.S5TwoLayer(n)
        rng = np.random.default_rng(n)
        out["S5"][f"n={n}"] = {
            "certificate": qt.s5_certificate(n),
            "accuracy_by_length": {T: m.run(rng.integers(0, n, (100, T))) for T in (8, 64, 256, 1000, 4000)},
        }
    out["single_channel_no_go"] = qt.s5_not_single_quaternion()
    idx = {p: G.index_of(L.lift(p)) for p in L.iso}
    bad = sum(
        int(cid[G.mul[idx[a], idx[b]]] != L.iso[qt.pcompose(a, b)]) for a in L.iso for b in L.iso
    )
    out["controls"] = {
        "iso_image_classes": len(set(L.iso.values())),
        "projective_homomorphism_violations_over_3600_pairs": bad,
        "lifts_of_all_60_A5_elements_generate_order": len(G.subgroup_closure(list(idx.values()))),
        "chance_accuracy": 1 / 60,
        "a5_accuracy_with_per_step_noise_0.02": qt.track_a5(2, lengths=(8, 64, 256), n_words=200, noise=0.02, seed=5),
    }
    return out


def e3_ceiling():
    out = []
    for group, n in (("A5", 2), ("S5", 2)):
        for T in (8, 16, 32, 64, 128):
            out.append(qt.commutative_ceiling(group, n, T, n_samples=60000, seed=T))
    return out


def e4_dictionary():
    rng = np.random.default_rng(0)
    q = qb.haar_su2(1000, rng)
    mat_err = max(float(np.abs(qb.bloch_from_matrix(qb.su2(x)) - qb.bloch(x)).max()) for x in q[:200])
    hom_err = max(float(np.abs(qb.su2(qt.qm(a, b)) - qb.su2(a) @ qb.su2(b)).max()) for a, b in zip(q[:200], q[200:400]))
    phase_err = float(np.abs(qb.born_p0(q) - qb.born_p0(-q)).max())
    quad_err = float(np.abs(qb.born_p0(q) - (1 + qb.bloch(q)[:, 2]) / 2).max())
    G = qb.clifford_group()
    return {
        "bloch_vs_matrix_max_err": mat_err,
        "homomorphism_max_err": hom_err,
        "q_vs_minus_q_born_diff": phase_err,
        "born_equals_half_1_plus_nz": quad_err,
        "clifford_group_order_as_quaternions": G.order,
        "clifford_rotations_mod_sign": len(G.classes()[1]),
        "decoding_radius_2O_chord": qb.chord_radius(G),
        "decoding_radius_2I_chord": qb.chord_radius(qt.binary_group("2I")),
    }


def e5_horizon():
    G = qb.clifford_group()
    r = qb.chord_radius(G)
    rows = []
    for eps in (0.01, 0.02, 0.04, 0.08):
        c = qb.chord_per_gate(eps)
        Tmax = int(min(40 * (r / c) ** 2, 40000))
        row = {"eps_rad": eps, "bound_T_star": r / c, "diffusive_scale_T": (r / c) ** 2}
        for name, model, rep in (("random_iid", "iid", None), ("random_coherent_z", "coherent", None),
                                 ("worst_case_S_power_coherent", "coherent", "S")):
            first, err = qb.error_growth(G, eps, Tmax, 24, model, seed=1, repeat_gate=rep)
            bound = np.arange(1, Tmax + 1) * c
            row[name] = {
                "median_first_failure": float(np.median(first)),
                "min_first_failure": int(first.min()),
                "max_err_over_bound": float((err / bound).max()),
                "fraction_never_failed": float((first > Tmax).mean()),
                "T_max": Tmax,
            }
        rows.append(row)
    return {"radius_r": r, "rows": rows}


def e6_snap():
    G = qb.clifford_group()
    protos = G.elems[G.classes()[1]]
    rng = np.random.default_rng(7)
    gens = np.array([qb.GATES["H"], qb.GATES["S"]])
    out = []
    eps = 0.02
    r, c = qb.chord_radius(G), qb.chord_per_gate(eps)
    T, B = 1 << 16, 8
    for case in ("random_iid", "worst_case_S_power_coherent"):
        if case == "random_iid":
            ideal = gens[rng.integers(0, 2, (B, T))]
            noisy = qb.noisy_gates(ideal, eps, "iid", rng)
        else:
            ideal = np.broadcast_to(qb.GATES["S"], (B, T, 4)).copy()
            noisy = qb.noisy_gates(ideal, eps, "coherent", rng)
        for chunk in (8, 16, 32, 64, 128, 256, 512, 1024, 4096):
            wrong, first, nc = qb.chunk_snap_decode(ideal, noisy, protos, chunk)
            out.append({
                "case": case, "chunk": chunk, "T": T, "batch": B, "boundaries": B * nc,
                "wrong_boundaries": int(wrong.sum()),
                "fraction_sequences_with_any_error": float((wrong > 0).mean()),
                "guaranteed_by_theory": bool(chunk * c < r),
                "sequential_depth": nc, "parallel_depth_per_chunk": int(math.log2(chunk)),
            })
    return {"eps": eps, "bound_T_star": r / c, "rows": out}


def e7_rb_gpu():
    import torch

    from hyperworld import cuda as hwc

    from hyperworld.algebra import qconj, qmul
    from hyperworld.scan import prefix_scan, sequential_scan

    G = qb.clifford_group()
    eps, B, T = 0.05, 2048, 2048
    rng = np.random.default_rng(3)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    use_ext = dev == "cuda" and hwc.available()
    ideal = torch.as_tensor(G.elems[rng.integers(0, G.order, (B, T))], dtype=torch.float32, device=dev)

    def ext_scan(a):  # hyperworld.cuda.prefix_product wants (B, T, C, 4)
        return hwc.prefix_product(a.unsqueeze(2)).squeeze(2)

    def torch_scan(a):  # Hillis-Steele doubling in plain PyTorch ops
        return prefix_scan(a, qmul)

    def torch_loop(a):  # naive Python loop of T quaternion products
        return sequential_scan(a, qmul)

    def sync():
        if dev == "cuda":
            torch.cuda.synchronize()

    def timeit(fn, x, reps=5):
        fn(x)
        sync()
        t0 = time.perf_counter()
        for _ in range(reps):
            fn(x)
        sync()
        return (time.perf_counter() - t0) / reps

    def noise(shape):
        u = torch.randn(*shape, 3, device=dev)
        u = u / u.norm(dim=-1, keepdim=True)
        return torch.cat((torch.full((*shape, 1), math.cos(eps / 2), device=dev), math.sin(eps / 2) * u), -1)

    torch.manual_seed(3)
    scan = ext_scan if use_ext else torch_scan
    # randomized benchmarking: m noisy Cliffords + one noisy recovery gate (= conj of the ideal product), for every m at once
    P_ideal = scan(ideal)
    P_noisy = scan(qmul(noise((B, T)), ideal))
    final = qmul(qmul(noise((B, T)), qconj(P_ideal)), P_noisy)
    sync()
    p0 = (final[..., 0] ** 2 + final[..., 3] ** 2).mean(0).cpu().numpy()  # survival P(0) vs m = 1..T
    nz = 2 * p0 - 1
    f = (1 + 2 * math.cos(eps)) / 3
    ms = [1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048]
    out = {
        "device": dev, "gpu": torch.cuda.get_device_name(0) if dev == "cuda" else None,
        "eps_rad": eps, "B": B, "T": T, "dtype": "float32",
        "rows": [{"m": m, "survival_P0": float(p0[m - 1]), "Bloch_z": float(nz[m - 1]),
                  "theory_depolarising_Bloch_z": f ** (m + 1)} for m in ms],
        "theory_note": "iid isotropic rotation by eps after every gate (recovery included): the Bloch vector shrinks by (1+2cos eps)/3 per gate",
        "max_abs_dev_from_theory": float(max(abs(nz[m - 1] - f ** (m + 1)) for m in ms)),
        "binomial_stderr": float(1 / math.sqrt(B)),
    }
    # float32 scan vs float64 sequential reference on a slice
    Bs, Ts = 64, 512
    ref = qb.prefix_products(ideal[:Bs, :Ts].double().cpu().numpy())
    got = scan(ideal[:Bs, :Ts]).double().cpu().numpy()
    out["scan_vs_float64_sequential_max_abs_err"] = float(np.abs(got - ref).max())
    # throughput of the three ways to compute the same B x T prefix products (products / second)
    th = {"numpy_float64_sequential_cpu": Bs * Ts / timeit(lambda a: qb.prefix_products(a), ideal[:Bs, :Ts].double().cpu().numpy(), 2)}
    th["torch_python_loop_T=512"] = Bs * Ts / timeit(torch_loop, ideal[:Bs, :Ts], 3)
    big = ideal
    th["torch_hillis_steele_B2048_T2048"] = B * T / timeit(torch_scan, big, 3)
    if use_ext:
        th["cuda_fused_scan_B2048_T2048"] = B * T / timeit(ext_scan, big, 5)
        th["torch_loop_B2048_T2048"] = B * T / timeit(torch_loop, big, 1)
    out["throughput_products_per_s"] = th
    out["note"] = "GPU is shared with the desktop; throughput is a single-machine indication, not a benchmark suite"
    return out


def e8_compile():
    t0 = time.time()
    sizes, net = qb.eps_net(30, cap=2_500_000)
    rng = np.random.default_rng(11)
    tg = qb.haar_su2(400, rng)
    import torch

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    rows = []
    for L in range(2, len(sizes)):
        n = sizes[L]
        e = qb.net_error(net[:n], tg, dev)
        rows.append({"max_len": L, "net_size": int(n), "mean_err_deg": float(e.mean()), "max_err_deg": float(e.max())})
    Ls = np.array([r["max_len"] for r in rows if r["max_len"] >= 8], float)
    err = np.array([r["mean_err_deg"] for r in rows if r["max_len"] >= 8])
    slope = np.polyfit(Ls, np.log2(err), 1)[0]
    N = np.array([r["net_size"] for r in rows if r["max_len"] >= 8], float)
    slope_n = np.polyfit(np.log2(N), np.log2(err), 1)[0]
    return {"rows": rows, "log2_err_per_gate_slope": float(slope), "log2_err_vs_log2_N_slope": float(slope_n),
            "covering_theory_slope": -1 / 3, "seconds": time.time() - t0}


def e9_gate_fit():
    true = qb.true_imperfect_gates()
    ang, pairs = qb.gate_invariants(true)
    out = {"truth": {"angles_deg": ang, "pair_angles_deg": pairs}, "nominal_init": [], "random_init": []}
    for s in range(3):
        f = qb.fit_gates(true, "nominal", steps=1200, seed=s)
        out["nominal_init"].append({"seed": s, "angles_deg": f.angles_deg, "pair_angles_deg": f.pair_angles_deg, "loss": f.loss})
    for s in range(10):
        f = qb.fit_gates(true, "random", steps=1500, seed=100 + s)
        out["random_init"].append({"seed": 100 + s, "angles_deg": f.angles_deg, "pair_angles_deg": f.pair_angles_deg, "loss": f.loss})
    ok = [r["loss"] < 1e-6 for r in out["random_init"]]
    out["random_init_success_rate"] = float(np.mean(ok))
    out["noisy_observations"] = []
    for s in range(5):
        f = qb.fit_gates(true, "random", steps=1500, seed=200 + s, obs_noise=0.03)
        out["noisy_observations"].append({
            "seed": 200 + s, "obs_noise_sigma": 0.03, "angles_deg": f.angles_deg, "pair_angles_deg": f.pair_angles_deg,
            "max_abs_err_deg": max(
                [abs(f.angles_deg[k] - ang[k]) for k in ang] + [abs(f.pair_angles_deg[k] - pairs[k]) for k in pairs]),
        })
    return out


def plots(R):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    FIG.mkdir(parents=True, exist_ok=True)
    # 1: commutative ceiling
    fig, ax = plt.subplots(figsize=(5.2, 3.6))
    for g in ("A5", "S5"):
        rows = [r for r in R["e3_ceiling"] if r["group"] == g]
        ax.plot([r["length"] for r in rows], [r["in_sample_bayes_upper_bound"] for r in rows], "o-", label=f"{g}: best possible readout")
        ax.axhline(rows[0]["chance"], ls=":", color="gray")
    ax.set_xscale("log", base=2)
    ax.set_yscale("log")
    ax.set_xlabel("word length T")
    ax.set_ylabel("accuracy ceiling")
    ax.set_title("Commutative channel: accuracy ceiling (2 generators)", fontsize=10)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(FIG / "commutative_ceiling.png", dpi=150)
    plt.close(fig)
    # 2: horizon
    h = R["e5_horizon"]
    fig, ax = plt.subplots(figsize=(5.2, 3.8))
    eps = np.array([r["eps_rad"] for r in h["rows"]])
    for key, mk in (("worst_case_S_power_coherent", "s-"), ("random_coherent_z", "^-"), ("random_iid", "o-")):
        ax.plot(eps, [r[key]["median_first_failure"] for r in h["rows"]], mk, label=key.replace("_", " "))
    ax.plot(eps, [r["bound_T_star"] for r in h["rows"]], "k--", label="bound  T* = r / (2 sin(eps/4))")
    ax.plot(eps, [r["diffusive_scale_T"] for r in h["rows"]], "k:", label="(T*)^2")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("per-gate error eps (rad)")
    ax.set_ylabel("first decoding failure (steps)")
    ax.legend(fontsize=7)
    ax.set_title("Exactness horizon of a 2O (Clifford) channel")
    fig.tight_layout()
    fig.savefig(FIG / "horizon.png", dpi=150)
    plt.close(fig)
    # 3: snap
    s = R["e6_snap"]
    fig, ax = plt.subplots(figsize=(5.2, 3.6))
    for case, mk in (("random_iid", "o-"), ("worst_case_S_power_coherent", "s-")):
        rows = [r for r in s["rows"] if r["case"] == case]
        ax.plot([r["chunk"] for r in rows], [max(r["fraction_sequences_with_any_error"], 1e-3) for r in rows], mk, label=case.replace("_", " "))
    ax.axvline(s["bound_T_star"], color="k", ls="--", label="T* (worst-case guarantee)")
    ax.set_xscale("log", base=2)
    ax.set_xlabel("chunk length between snaps")
    ax.set_ylabel("fraction of sequences with any error (T=65536)")
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(FIG / "snap_chunk.png", dpi=150)
    plt.close(fig)
    # 4: eps-net
    c = R["e8_compile"]["rows"]
    fig, ax = plt.subplots(figsize=(5.2, 3.6))
    ax.semilogy([r["max_len"] for r in c], [r["mean_err_deg"] for r in c], "o-", label="mean error (deg)")
    ax.semilogy([r["max_len"] for r in c], [r["max_err_deg"] for r in c], "s--", label="max error (deg)")
    ax.set_xlabel("max word length in {H, T, T-dagger}")
    ax.set_ylabel("distance to random SU(2) target")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(FIG / "compile_net.png", dpi=150)
    plt.close(fig)
    # 5: RB decay
    rb = R["e7_rb_gpu"]["rows"]
    fig, ax = plt.subplots(figsize=(5.2, 3.6))
    ax.semilogx([r["m"] for r in rb], [r["Bloch_z"] for r in rb], "o", label="simulated (scan)")
    ax.semilogx([r["m"] for r in rb], [r["theory_depolarising_Bloch_z"] for r in rb], "-", label="theory ((1+2cos eps)/3)^(m+1)")
    ax.set_xlabel("Clifford sequence length m")
    ax.set_ylabel("<Bloch z> after recovery gate")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(FIG / "rb_decay.png", dpi=150)
    plt.close(fig)


def main():
    RES.mkdir(parents=True, exist_ok=True)
    if "--plots-only" in sys.argv:
        plots(json.loads((RES / "sit_results.json").read_text(encoding="utf-8")))
        print("figures regenerated ->", FIG)
        return
    R = {}
    for name, fn in (("e1_groups", e1_groups), ("e2_exact_tracking", e2_exact_tracking), ("e3_ceiling", e3_ceiling),
                     ("e4_dictionary", e4_dictionary), ("e5_horizon", e5_horizon), ("e6_snap", e6_snap),
                     ("e7_rb_gpu", e7_rb_gpu), ("e8_compile", e8_compile), ("e9_gate_fit", e9_gate_fit)):
        t0 = time.time()
        R[name] = fn()
        print(f"{name}: {time.time() - t0:.1f}s", flush=True)
        (RES / "sit_results.json").write_text(json.dumps(R, indent=1, default=float), encoding="utf-8")
    plots(R)
    print("done ->", OUT)


if __name__ == "__main__":
    main()
