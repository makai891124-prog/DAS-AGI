"""Train or replay the bounded H2Q/DAS controlled-rotation world-model experiment."""
import argparse
from pathlib import Path
import json
import platform

import numpy as np
from scipy.spatial.transform import Rotation
import torch

from das_agi.h2q_local_world import EvoStep, ResidualBank, features, rollout


SEEDS = (7, 19, 43)
METHODS = {
    "grey_box": ("physics", "off", False),
    "linear": ("linear", "off", False), "linear_hash": ("linear", "hash", False),
    "evo_flat": ("evo", "off", True), "evo": ("evo", "off", False),
    "hash_flat": ("evo", "hash", True), "joint": ("evo", "hash", False),
    "nearest": ("evo", "nearest", False), "wrong_action": ("evo", "hash", False),
}


def simulate(ctx, q0, w0, actions, gain):
    theta = np.arctan2(ctx[:, 1], ctx[:, 0])
    drift = .012 * np.stack([np.sin(5*theta), np.cos(4*theta), np.sin(3*theta+.3)], -1)
    # Independent simulator and oracle (SciPy, not the predictor's Clifford kernel).
    q = Rotation.from_quat(np.roll(q0, -1, axis=1))
    w = w0
    qs = []
    for a in actions.swapaxes(0, 1):
        w = .76*w + .052*gain*a + .009*np.cross(w/.2, a) + drift
        q = q * Rotation.from_rotvec(w)
        qs.append(np.roll(q.as_quat(), 1, axis=-1))
    return np.stack(qs, axis=1)


def dataset(seed, n, horizon, branches=1, gain=1.):
    rng = np.random.default_rng(seed)
    angle = rng.uniform(-np.pi, np.pi, n)
    ctx = np.repeat(np.stack([np.cos(angle), np.sin(angle)], -1), branches, axis=0)
    w = np.repeat(rng.normal(0, .06, (n, 3)), branches, axis=0)
    q = np.repeat(np.roll(Rotation.random(n, random_state=rng).as_quat(), 1, axis=1),
                  branches, axis=0)
    actions = rng.uniform(-1, 1, (n*branches, (horizon+3)//4, 3)).repeat(4, axis=1)[:, :horizon]
    return ctx, q, w, actions, simulate(ctx, q, w, actions, gain)


def supervised(data):
    c, q, w, a, target = data
    prev = np.concatenate((q[:, None], target[:, :-1]), axis=1)
    r0, r1 = [Rotation.from_quat(np.roll(v.reshape(-1, 4), -1, axis=1)) for v in (prev, target)]
    y = (r0.inv()*r1).as_rotvec().reshape(a.shape)
    x = features(np.concatenate((w[:, None], y[:, :-1]), 1), a,
                 np.broadcast_to(c[:, None], (*a.shape[:2], 2)))
    return x.reshape(-1, 8), y.reshape(-1, 3)


def angle_deg(q, r):
    cos = abs((q*r).sum(-1)) / (np.linalg.norm(q, axis=-1)*np.linalg.norm(r, axis=-1))
    return np.rad2deg(2*np.arccos(np.clip(cos, 0, 1)))


def linear(w, x):
    return x @ w[:-1] + w[-1]


def physics_features(x):
    w, a = x[:, :3], x[:, 3:6]
    theta = np.arctan2(x[:, 7], x[:, 6])
    return np.column_stack((w, a, np.cross(w, a), np.sin(5*theta), np.cos(4*theta),
                            np.sin(3*theta), np.cos(3*theta), np.ones(len(x))))


def train(data, val, seed, path):
    x, y = supervised(data)
    vx, vy = supervised(val)
    torch.manual_seed(seed)
    net = EvoStep()
    enc = ResidualBank.new_encoder()
    opt = torch.optim.Adam(net.head.phi.parameters(), lr=.002)
    x_t, y_t = torch.tensor(x).float(), torch.tensor(y/.2).float()
    best = float("inf")
    curve = []
    for step in range(1, 801):
        ids = torch.randint(len(x_t), (128,))
        loss = (net(x_t[ids]) - y_t[ids]).square().mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
        if step % 100 == 0:
            mse = float(np.mean((net.predict(vx)-vy)**2))
            curve.append(mse)
            if mse < best:
                best, selected = mse, {k: v.detach().numpy().copy() for k, v in net.state_dict().items()}
    net.load_state_dict({k: torch.from_numpy(v) for k, v in selected.items()})
    coef = np.linalg.lstsq(np.c_[x, np.ones(len(x))], y, rcond=None)[0]
    keys = data[0]
    physics_coef = np.linalg.lstsq(physics_features(x), y, rcond=None)[0]
    np.savez_compressed(path, **selected, coef=coef, physics_coef=physics_coef, projection=enc.proj.numpy(),
                        keys=keys, evo_r=(y-net.predict(x)).reshape(len(keys), -1, 3).mean(1),
                        linear_r=(y-linear(coef, x)).reshape(len(keys), -1, 3).mean(1),
                        val_mse=curve)


def run(path, replay=False):
    torch.set_num_threads(1)
    trainset, val = dataset(4001, 192, 16), dataset(4002, 48, 16)
    test = dataset(4003, 160, 32)
    shift = dataset(4003, 160, 32, gain=.55)
    plan = dataset(4004, 64, 16, branches=9)
    detail = {}
    for seed in SEEDS:
        ckpt = path / f"s{seed}.npz"
        if not replay:
            train(trainset, val, seed, ckpt)
        with np.load(ckpt, allow_pickle=False) as f:
            net, enc = EvoStep(), ResidualBank.new_encoder()
            net.load_state_dict({k: torch.from_numpy(f[k]) for k in net.state_dict()})
            enc.proj.copy_(torch.from_numpy(f["projection"]))
            coef, physics_coef = f["coef"], f["physics_coef"]
            banks = {kind: ResidualBank(enc, f["keys"], f[kind+"_r"]) for kind in ("linear", "evo")}
            detail[str(seed)] = row = {"val_mse": f["val_mse"].tolist(), "methods": {}}
        for method in (*METHODS, "persistence"):
            rec = {}
            for split, data in (("test", test), ("gain_shift", shift), ("planning", plan)):
                c, q, w, a, true = data
                if method == "persistence":
                    pred = np.broadcast_to(q[:, None], true.shape)
                else:
                    kind, mode, additive = METHODS[method]
                    predictions = {"evo": net.predict, "linear": lambda z: linear(coef, z),
                                   "physics": lambda z: physics_features(z) @ physics_coef}
                    correction = banks[kind].query(c, mode) if kind in banks else np.zeros_like(w)
                    pred = rollout(predictions[kind],
                                   q, w, a[:, ::-1] if method == "wrong_action" else a, c,
                                   correction, additive=additive)
                if split == "planning":
                    # Ninth independent branch supplies a reachable goal, never a selectable action.
                    tr, pr = (v[:, -1].reshape(-1, 9, 4) for v in (true, pred))
                    cost = angle_deg(tr[:, :8], tr[:, 8:])
                    chosen = angle_deg(pr[:, :8], tr[:, 8:]).argmin(1)
                    regret = cost[np.arange(len(cost)), chosen] - cost.min(1)
                    rec[split] = dict(regret=regret.tolist(), top1=int((chosen == cost.argmin(1)).sum()),
                                      random_regret=float((cost.mean(1) - cost.min(1)).mean()))
                else:
                    rec[split] = {str(h): angle_deg(pred[:, h-1], true[:, h-1]).tolist()
                                  for h in (1, 8, 32)}
            row["methods"][method] = rec
    return detail


def summarize(detail):
    means = {}
    for method in (*METHODS, "persistence"):
        rows = [s["methods"][method] for s in detail.values()]
        means[method] = {split: {h: float(np.mean([r[split][h] for r in rows]))
                                for h in ("1", "8", "32")} for split in ("test", "gain_shift")}
        means[method].update(regret=float(np.mean([r["planning"]["regret"] for r in rows])),
                             top1=float(np.mean([r["planning"]["top1"]/64 for r in rows])))
    paired = np.mean([np.array(s["methods"]["evo"]["test"]["32"]) -
                      s["methods"]["joint"]["test"]["32"] for s in detail.values()], axis=0)
    rng = np.random.default_rng(4010)
    ci = np.percentile(rng.choice(paired, (4000, len(paired))).mean(1), [2.5, 97.5])
    return dict(means=means, paired_deg=float(paired.mean()), ci=ci.tolist(),
                random_regret=detail[str(SEEDS[0])]["methods"]["joint"]["planning"]["random_regret"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--replay", action="store_true", help="read frozen weights, do not train")
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    detail = run(args.out, args.replay)
    summary = summarize(detail)
    if not args.replay:
        (args.out/"per_episode.json").write_text(json.dumps(detail, separators=(",", ":")))
        (args.out/"results.json").write_text(json.dumps(dict(summary=summary, seeds=SEEDS,
            env=[platform.python_version(), np.__version__, torch.__version__]), indent=2))
    elif detail != json.loads((args.out/"per_episode.json").read_text()):
        raise RuntimeError("Frozen-checkpoint replay differs from recorded predictions")
    print(json.dumps(summary, indent=2))
