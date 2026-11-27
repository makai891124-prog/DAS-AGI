"""Benchmark 2: real 6-DoF rigid-body forecasting on BROAD with dual-quaternion SE(3) scans.

Given 30 past poses (1.05 s at 28.6 Hz) predict the next 30 poses.  Models
  hold        zero motion
  cv          decoupled constant velocity (world-frame position + angular velocity)
  screw       SE(3) constant twist  T_{t+h} = T_t exp(h xi_t)
  dq          learned: GRU on body-frame twists -> 30 future twists -> se3_exp -> body-frame DQ scan
  additive    same network, rotation scan but translation summed without rotation (ablation)
  world       learned black box: GRU on world-frame poses -> world displacements + quaternions
              (residual over the cv prior, same encoder size)
Equivariance stress test: the test trials re-expressed in a randomly rotated/translated world frame.
Kernel part: float32/float64, sequential/parallel, CPU/MPS composition of full-rate trials, and the
MicroStream-style kernel gate on the trained dq model.

    PYTHONPATH=. python3 run_hyperworld_se3.py --workers 3
"""

from __future__ import annotations

import argparse
import json
import math
import os
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from hyperworld.algebra import (
    dq_conj, dq_from_rt, dq_mul, dq_translation, qconj, qexp, qlog, qmul, se3_exp,
)
from hyperworld.gate import bootstrap_ci, kernel_gate
from hyperworld.scan import prefix_scan, sequential_scan
from hyperworld.se3_data import TEST_TRIALS, TRAIN_TRIALS, body_twists, load_trial, make_windows, poses_dq, valid_runs

OUT = Path(__file__).resolve().parent / "reports" / "hyperworld_20261127" / "results"
CTX, HOR = 30, 30
HORIZONS = [3, 10, 20, 30]
LEARNED = ["dq", "additive", "world"]


def rel_future(D):
    """Future poses relative to the current pose T_t (= D[:, CTX])."""
    Tt = D[:, CTX : CTX + 1]
    return dq_mul(dq_conj(Tt), D[:, CTX + 1 :])


def pose_errors(pred_rel, true_rel):
    dt = (dq_translation(pred_rel) - dq_translation(true_rel)).norm(dim=-1)
    dot = (pred_rel[..., :4] * true_rel[..., :4]).sum(-1).abs() / (
        pred_rel[..., :4].norm(dim=-1) * true_rel[..., :4].norm(dim=-1)
    )
    ang = 2 * torch.acos(dot.clamp(max=1.0))
    return dt, ang


def qpow(q, h):
    """q^h for unit q via exp(h log q); h broadcast over a new horizon axis."""
    return qexp(h * qlog(q))


def analytic(kind, D, xi):
    B = D.shape[0]
    h = torch.arange(1, HOR + 1, dtype=D.dtype).view(1, HOR, 1)
    if kind == "hold":
        out = torch.zeros(B, HOR, 8, dtype=D.dtype)
        out[..., 0] = 1
        return out
    if kind == "screw":
        last = xi[:, CTX - 1].unsqueeze(1)
        return se3_exp(h * last[..., :3], h * last[..., 3:])
    if kind == "cv":
        qt, qp = D[:, CTX, :4], D[:, CTX - 1, :4]
        pt, pp = dq_translation(D[:, CTX]), dq_translation(D[:, CTX - 1])
        dq_w = qmul(qt, qconj(qp))
        dq_w = torch.where(dq_w[..., :1] < 0, -dq_w, dq_w)
        q_h = qmul(qpow(dq_w.unsqueeze(1), h), qt.unsqueeze(1))
        p_h = pt.unsqueeze(1) + h * (pt - pp).unsqueeze(1)
        T = dq_from_rt(q_h, p_h)
        return dq_mul(dq_conj(D[:, CTX : CTX + 1]), T)
    raise ValueError(kind)


class Forecaster(nn.Module):
    def __init__(self, kind, stats, hidden=128):
        super().__init__()
        self.kind = kind
        self.register_buffer("xi_std", stats["xi_std"])
        self.register_buffer("pos_scale", stats["pos_scale"])
        d_in = 6 if kind in ("dq", "additive") else 7
        d_out = 6 if kind in ("dq", "additive") else 7
        self.enc = nn.GRU(d_in, hidden, batch_first=True)
        self.head = nn.Sequential(nn.Linear(hidden, hidden), nn.GELU(), nn.Linear(hidden, HOR * d_out))
        nn.init.zeros_(self.head[-1].weight)
        nn.init.zeros_(self.head[-1].bias)
        self.scan_order_parallel = True

    def compose(self, E):
        if self.scan_order_parallel:
            return prefix_scan(E, dq_mul, "right")
        return sequential_scan(E, dq_mul, "right")

    def forward(self, D, xi):
        B = D.shape[0]
        if self.kind in ("dq", "additive"):
            x = xi[:, :CTX] / self.xi_std
            z = self.enc(x)[1][-1]
            res = self.head(z).view(B, HOR, 6) * self.xi_std
            fut = xi[:, CTX - 1 : CTX] + res  # residual around the constant twist
            if self.kind == "dq":
                return self.compose(se3_exp(fut[..., :3], fut[..., 3:]))
            r = prefix_scan(qexp(0.5 * fut[..., :3]), qmul, "right")
            t = torch.cumsum(fut[..., 3:], dim=1)
            return dq_from_rt(r, t)
        # world-frame black box (translation-invariant inputs, residual over the cv prior)
        qt = D[:, CTX, :4]
        pt = dq_translation(D[:, CTX])
        qs = D[:, : CTX + 1, :4]
        qs = torch.where((qs * qt.unsqueeze(1)).sum(-1, keepdim=True) < 0, -qs, qs)
        ps = (dq_translation(D[:, : CTX + 1]) - pt.unsqueeze(1)) / self.pos_scale
        z = self.enc(torch.cat((ps, qs), -1))[1][-1]
        out = self.head(z).view(B, HOR, 7)
        prior = dq_mul(D[:, CTX : CTX + 1], analytic("cv", D, xi))  # world-frame cv prediction
        q_h = torch.nn.functional.normalize(prior[..., :4] + out[..., 3:], dim=-1)
        p_h = dq_translation(prior) + out[..., :3] * self.pos_scale
        return dq_mul(dq_conj(D[:, CTX : CTX + 1]), dq_from_rt(q_h, p_h))


def loss_fn(pred, true):
    dt = torch.sqrt(((dq_translation(pred) - dq_translation(true)) ** 2).sum(-1) + 1e-10)
    dot = (pred[..., :4] * true[..., :4]).sum(-1)
    rot = 2 * torch.sqrt((1 - dot**2).clamp(min=1e-10))
    return (dt + 0.3 * rot).mean()


def summarize(dt, ang):
    return {
        f"h{h}": {"pos_cm": float(dt[:, h - 1].mean() * 100), "rot_deg": float(torch.rad2deg(ang[:, h - 1]).mean())}
        for h in HORIZONS
    }


def world_change(D, seed):
    g = torch.Generator().manual_seed(seed)
    r = torch.nn.functional.normalize(torch.randn(4, generator=g, dtype=D.dtype), dim=0)
    t = torch.randn(3, generator=g, dtype=D.dtype) * 2.0
    G = dq_from_rt(r, t)
    return dq_mul(G.expand_as(D), D)


def load_splits(ctx=CTX, hor=HOR):
    tr = make_windows(TRAIN_TRIALS, ctx, hor, 2, split="train")
    va = make_windows(TRAIN_TRIALS, ctx, hor, 2, split="val")
    te = make_windows(TEST_TRIALS, ctx, hor, 2, split="all")
    return tr, va, te


def train_one(kind: str, seed: int, frac: float, steps: int) -> dict:
    torch.set_num_threads(2)
    torch.manual_seed(seed)
    tr, va, te = load_splits()
    f32 = lambda d: {k: (v.float() if torch.is_tensor(v) else v) for k, v in d.items()}  # noqa: E731
    tr, va, te = f32(tr), f32(va), f32(te)
    rng = np.random.default_rng(seed)
    n = len(tr["D"])
    idx = rng.permutation(n)[: max(256, int(n * frac))]
    stats = {
        "xi_std": tr["xi"][idx].reshape(-1, 6).std(0) + 1e-6,
        "pos_scale": torch.tensor(0.1),
    }
    model = Forecaster(kind, stats)
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    va_true = rel_future(va["D"])
    best, best_state = float("inf"), None
    t0 = time.time()
    for step in range(steps):
        b = torch.tensor(rng.choice(idx, 256))
        D, xi = tr["D"][b], tr["xi"][b]
        loss = loss_fn(model(D, xi), rel_future(D))
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        if (step + 1) % 250 == 0:
            with torch.no_grad():
                v = float(loss_fn(model(va["D"], va["xi"]), va_true))
            if v < best:
                best, best_state = v, {k: x.clone() for k, x in model.state_dict().items()}
    model.load_state_dict(best_state)
    model.eval()
    res = {"model": kind, "seed": seed, "frac": frac, "train_windows": int(len(idx)), "val_loss": best,
           "params": sum(p.numel() for p in model.parameters()), "seconds": round(time.time() - t0, 1)}
    with torch.no_grad():
        true = rel_future(te["D"])
        pred = model(te["D"], te["xi"])
        res["test"] = summarize(*pose_errors(pred, true))
        res["test_loss"] = float(loss_fn(pred, true))
        rots = []
        for s in range(3):
            Dw = world_change(te["D"].double(), 1000 + s).float()
            xiw = te["xi"]  # body-frame twists are unchanged by a change of world frame (checked below)
            rots.append(pose_errors(model(Dw, xiw), rel_future(Dw)))
        res["test_world_changed"] = summarize(torch.cat([r[0] for r in rots]), torch.cat([r[1] for r in rots]))
        # per-window errors at the 1 s horizon for paired bootstrap across models
        dt, ang = pose_errors(pred, true)
        res["per_window_pos_h30"] = dt[:, -1].numpy().round(5).tolist()
    if kind == "dq" and frac == 1.0 and seed == 0:
        torch.save({"state": model.state_dict(), "stats": stats}, OUT / "se3_dq_seed0.pt")
    return res


def kernel_study():
    """Full-rate composition of real body-frame increments; float32 drift and backend speed."""
    torch.set_num_threads(4)
    rows = []
    for trial in [21, 23]:
        q, p, m, fs = load_trial(trial, full_rate=True)
        a, b = max(valid_runs(q, p, np.ones(len(q), bool), 1000), key=lambda r: r[1] - r[0])
        D = poses_dq(q[a:b], p[a:b])
        inc = dq_mul(dq_conj(D[:-1]), D[1:]).unsqueeze(0)  # (1, T-1, 8) float64
        truth = dq_mul(dq_conj(D[:1]), D[1:])  # poses relative to the first one
        variants = {}
        t = time.perf_counter(); ref = sequential_scan(inc, dq_mul, "right")[0]; variants["seq_f64_cpu"] = (ref, time.perf_counter() - t)
        t = time.perf_counter(); s32 = sequential_scan(inc.float(), dq_mul, "right")[0]; variants["seq_f32_cpu"] = (s32.double(), time.perf_counter() - t)
        t = time.perf_counter(); p32 = prefix_scan(inc.float(), dq_mul, "right")[0]; variants["par_f32_cpu"] = (p32.double(), time.perf_counter() - t)
        t = time.perf_counter(); p64 = prefix_scan(inc, dq_mul, "right")[0]; variants["par_f64_cpu"] = (p64, time.perf_counter() - t)
        if torch.backends.mps.is_available():
            x = inc.float().to("mps")
            prefix_scan(x[:, :1024], dq_mul, "right"); torch.mps.synchronize()
            t = time.perf_counter(); pm = prefix_scan(x, dq_mul, "right"); torch.mps.synchronize()
            variants["par_f32_mps"] = (pm[0].cpu().double(), time.perf_counter() - t)
        for name, (P, sec) in variants.items():
            dt, ang = pose_errors(P, truth)
            rows.append({"trial": trial, "steps": int(inc.shape[1]), "duration_s": round(inc.shape[1] / fs, 1),
                         "variant": name, "max_pos_err_mm": float(dt.max() * 1000),
                         "final_pos_err_mm": float(dt[-1] * 1000), "max_rot_err_deg": float(torch.rad2deg(ang).max()),
                         "seconds": round(sec, 4), "steps_per_s": round(inc.shape[1] / sec)})
    return rows


def gate_study():
    """MicroStream CUDA_EXT_DECISION-style gate on the trained dq forecaster."""
    torch.set_num_threads(4)
    ck = torch.load(OUT / "se3_dq_seed0.pt")
    te = make_windows(TEST_TRIALS, CTX, HOR, 2, split="all")
    true64 = rel_future(te["D"])

    def bench(device, dtype, parallel, reps=20, bs=512):
        m = Forecaster("dq", {k: v for k, v in ck["stats"].items()})
        m.load_state_dict(ck["state"])
        m = m.to(device=device, dtype=dtype).eval()
        m.scan_order_parallel = parallel
        D, xi = te["D"].to(device, dtype), te["xi"].to(device, dtype)
        with torch.no_grad():
            pred = torch.cat([m(D[i : i + bs], xi[i : i + bs]) for i in range(0, len(D), bs)]).cpu().double()
            loss = float(loss_fn(pred, true64))
            lat = []
            for r in range(reps):
                i = (r * bs) % (len(D) - bs)
                if device == "mps":
                    torch.mps.synchronize()
                t = time.perf_counter()
                m(D[i : i + bs], xi[i : i + bs])
                if device == "mps":
                    torch.mps.synchronize()
                lat.append(time.perf_counter() - t)
        lat = np.array(lat[2:])
        return {"loss": loss, "tps": bs / lat.mean(), "p99_ms": float(np.quantile(lat, 0.99) * 1000), "mem_mb": 0.0}

    rows = {"seq_f64_cpu": bench("cpu", torch.float64, False), "par_f32_cpu": bench("cpu", torch.float32, True),
            "seq_f32_cpu": bench("cpu", torch.float32, False)}
    if torch.backends.mps.is_available():
        rows["par_f32_mps"] = bench("mps", torch.float32, True)
    decisions = {
        "par_f32_cpu_vs_seq_f32_cpu": kernel_gate(rows["seq_f32_cpu"], rows["par_f32_cpu"]),
        "par_f32_cpu_vs_seq_f64_cpu": kernel_gate(rows["seq_f64_cpu"], rows["par_f32_cpu"]),
    }
    if "par_f32_mps" in rows:
        decisions["par_f32_mps_vs_par_f32_cpu"] = kernel_gate(rows["par_f32_cpu"], rows["par_f32_mps"])
    return {"measurements": rows, "decisions": decisions}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--from-log", action="store_true",
                    help="reuse the learned runs printed to results/se3_log.txt instead of retraining")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)

    tr, va, te = load_splits()
    # sanity: body twists are invariant to a change of world frame
    Dw = world_change(te["D"][:200], 7)
    xi_w = torch.stack([body_twists(d) for d in Dw])
    twist_invariance = float((xi_w - te["xi"][:200]).abs().max())
    summary = {"windows": {"train": len(tr["D"]), "val": len(va["D"]), "test": len(te["D"])},
               "fs_hz": tr["fs"], "ctx": CTX, "hor": HOR, "twist_world_invariance_max_abs": twist_invariance}
    true = rel_future(te["D"])
    summary["analytic"] = {}
    for kind in ("hold", "cv", "screw"):
        pred = analytic(kind, te["D"], te["xi"])
        dt, ang = pose_errors(pred, true)
        Dw = world_change(te["D"], 1000)
        dtw, angw = pose_errors(analytic(kind, Dw, te["xi"]), rel_future(Dw))
        summary["analytic"][kind] = {"test": summarize(dt, ang), "test_world_changed": summarize(dtw, angw),
                                     "test_loss": float(loss_fn(pred, true)),
                                     "per_window_pos_h30": dt[:, -1].numpy().round(5).tolist()}
    print(json.dumps({k: v["test"] for k, v in summary["analytic"].items()}, indent=1), flush=True)

    jobs = [(k, s, f) for f in (1.0, 0.1) for k in LEARNED for s in range(args.seeds)]
    runs = []
    if args.from_log:
        for line in open(OUT / "se3_log.txt"):
            if line.startswith('{"model"'):
                runs.append(json.loads(line))
        assert {(r["model"], r["seed"], r["frac"]) for r in runs} == set(jobs), "log does not cover the grid"
        jobs = []
    with ProcessPoolExecutor(args.workers) as ex:
        futs = [ex.submit(train_one, k, s, f, args.steps) for k, s, f in jobs]
        for fu in futs:
            r = fu.result()
            runs.append(r)
            print(json.dumps({k: v for k, v in r.items() if k != "per_window_pos_h30"}), flush=True)
    summary["learned"] = runs
    summary["kernel_numerics"] = kernel_study()
    summary["kernel_gate"] = gate_study()
    (OUT / "se3_results.json").write_text(json.dumps(summary))
    print(json.dumps(summary["kernel_numerics"], indent=1))
    print(json.dumps(summary["kernel_gate"], indent=1))


if __name__ == "__main__":
    os.environ.setdefault("OMP_NUM_THREADS", "2")
    main()
