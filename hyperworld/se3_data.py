"""BROAD optical-mocap 6-DoF trajectories as SE(3) pose sequences.

Data: BROAD (Laidig et al., 2021, github.com/dlaidig/broad, files pinned by git blob SHA in
``data/broad_hdf5/manifest.tsv``).  ``opt_quat`` (w, x, y, z; IMU -> ENU) and ``opt_pos`` (m)
from an 8-camera OptiTrack system at 285.7 Hz.  Poses map body to world: x_w = R(q) x_b + p.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from .algebra import dq_conj, dq_from_rt, dq_mul, se3_log

ROOT = Path(__file__).resolve().parent.parent / "data" / "broad_hdf5"
CACHE = ROOT / "broad_6dof_cache.npz"
TRAIN_TRIALS = [10, 11, 13, 15, 16, 17, 19, 20, 22]
TEST_TRIALS = [12, 14, 18, 21, 23]


def build_cache(decimate: int = 10) -> Path:
    import h5py  # only needed once to convert the HDF5 files

    arrays = {}
    for f in sorted(ROOT.glob("*.hdf5")):
        trial = int(f.name[:2])
        with h5py.File(f, "r") as h:
            arrays[f"q_{trial}"] = h["opt_quat"][()]
            arrays[f"p_{trial}"] = h["opt_pos"][()]
            arrays[f"m_{trial}"] = h["movement"][()]
            arrays[f"fs_{trial}"] = np.array(h.attrs["sampling_rate"])
    np.savez_compressed(CACHE, decimate=decimate, **arrays)
    return CACHE


def load_trial(trial: int, decimate: int = 10, full_rate: bool = False):
    z = np.load(CACHE)
    q, p, m = z[f"q_{trial}"], z[f"p_{trial}"], z[f"m_{trial}"]
    fs = float(z[f"fs_{trial}"])
    if not full_rate:
        q, p, m, fs = q[::decimate], p[::decimate], m[::decimate], fs / decimate
    return q.astype(np.float64), p.astype(np.float64), m.astype(bool), fs


def valid_runs(q, p, m, min_len: int):
    ok = ~(np.isnan(q).any(1) | np.isnan(p).any(1)) & m
    runs, start = [], None
    for i, v in enumerate(np.append(ok, False)):
        if v and start is None:
            start = i
        elif not v and start is not None:
            if i - start >= min_len:
                runs.append((start, i))
            start = None
    return runs


def poses_dq(q: np.ndarray, p: np.ndarray) -> torch.Tensor:
    qt = torch.tensor(q)
    qt = qt / qt.norm(dim=-1, keepdim=True)
    return dq_from_rt(qt, torch.tensor(p))


def body_twists(D: torch.Tensor) -> torch.Tensor:
    """xi_t = log(T_{t-1}^{-1} T_t) for t >= 1, shape (T-1, 6) = (omega, v)."""
    inc = dq_mul(dq_conj(D[:-1]), D[1:])
    w, v = se3_log(inc)
    return torch.cat((w, v), -1)


def make_windows(trials, ctx: int, hor: int, stride: int, decimate: int = 10, split: str = "all", val_frac: float = 0.15):
    """Windows of (ctx + 1 + hor) consecutive valid poses.  ``split`` in {all, train, val} cuts each trial in time."""
    out = {"D": [], "xi": [], "trial": []}
    need = ctx + 1 + hor
    for trial in trials:
        q, p, m, fs = load_trial(trial, decimate)
        n = len(q)
        cut = int(n * (1 - val_frac))
        for a, b in valid_runs(q, p, m, need):
            D = poses_dq(q[a:b], p[a:b])
            xi = body_twists(D)  # xi[k] = increment from pose k to k+1
            for s in range(0, (b - a) - need + 1, stride):
                g0 = a + s
                if split == "train" and g0 + need > cut:
                    continue
                if split == "val" and g0 < cut:
                    continue
                out["D"].append(D[s : s + need])
                out["xi"].append(xi[s : s + need - 1])
                out["trial"].append(trial)
    return {
        "D": torch.stack(out["D"]),
        "xi": torch.stack(out["xi"]),
        "trial": np.array(out["trial"]),
        "fs": fs,
    }
