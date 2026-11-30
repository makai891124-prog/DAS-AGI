"""Single-qubit circuits as quaternion words, and the noise / horizon / compilation questions around them.

Dictionary used throughout (all verified numerically in ``tests/test_symmetry_in_time.py``)::

    unit quaternion q = w + x i + y j + z k   <->   U(q) = w I - i (x sx + y sy + z sz)  in SU(2)
    gate = rotation by angle theta about unit axis n   <->   q = cos(theta/2) + sin(theta/2) n
    Born probability of |0> after U(q)|0>:  P0 = |U00|^2 = w^2 + z^2   (quadratic in q: a q q^T readout)
    global phase e^{i phi} of a state vector                     <->   q and -q  (kernel of SU(2) -> SO(3))

so the sign-blind quadratic readout of HyperSSM is exactly what a projective measurement can see.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from . import qtrack as qt

SQ2 = 1 / math.sqrt(2)
GATES = {
    "H": np.array([0.0, SQ2, 0.0, SQ2]),  # -i H = (X + Z)/sqrt2 -> pi rotation about (x+z)/sqrt2
    "S": np.array([math.cos(math.pi / 4), 0.0, 0.0, math.sin(math.pi / 4)]),
    "T": np.array([math.cos(math.pi / 8), 0.0, 0.0, math.sin(math.pi / 8)]),
    "Tdg": np.array([math.cos(math.pi / 8), 0.0, 0.0, -math.sin(math.pi / 8)]),
}
PAULI = (
    np.array([[0, 1], [1, 0]], complex),
    np.array([[0, -1j], [1j, 0]], complex),
    np.array([[1, 0], [0, -1]], complex),
)


def su2(q) -> np.ndarray:
    w, x, y, z = np.asarray(q, float)
    return w * np.eye(2) - 1j * (x * PAULI[0] + y * PAULI[1] + z * PAULI[2])


def born_p0(q) -> np.ndarray:
    q = np.asarray(q, float)
    return q[..., 0] ** 2 + q[..., 3] ** 2


def bloch(q) -> np.ndarray:
    """Bloch vector of U(q)|0>: third column of the rotation matrix R(q)."""
    q = np.asarray(q, float)
    w, x, y, z = np.moveaxis(q, -1, 0)
    return np.stack((2 * (x * z + w * y), 2 * (y * z - w * x), w * w + z * z - x * x - y * y), -1)


def bloch_from_matrix(U: np.ndarray) -> np.ndarray:
    psi = U @ np.array([1, 0], complex)
    return np.array([np.real(np.conj(psi) @ (P @ psi)) for P in PAULI])


def axis_angle(axis, angle_deg: float) -> np.ndarray:
    n = np.asarray(axis, float)
    n = n / np.linalg.norm(n)
    h = math.radians(angle_deg) / 2
    return np.array([math.cos(h), *(math.sin(h) * n)])


def exp_rot(v):
    """Quaternion of the rotation vector v (angle |v|, axis v/|v|); batched, exact at v = 0."""
    v = np.asarray(v, float)
    a = np.linalg.norm(v, axis=-1, keepdims=True)
    s = np.where(a < 1e-12, 0.5 - a**2 / 48, np.sin(a / 2) / np.maximum(a, 1e-300))
    return np.concatenate((np.cos(a / 2), s * v), -1)


def clifford_group() -> qt.QGroup:
    """<H, S> as unit quaternions = binary octahedral group 2O (48 elements, 24 rotations mod sign)."""
    return qt.generate("Clifford", [GATES["H"], GATES["S"]])


def chord_radius(G: qt.QGroup) -> float:
    """Half the minimal chordal distance between distinct classes mod sign = decoding radius r (unit-quaternion norm)."""
    cid, reps = G.classes()
    E = G.elems[reps]
    d = np.abs(np.einsum("id,jd->ij", E, E)) - np.eye(len(reps)) * 2
    c = d.max()  # largest |<p,q>| among distinct classes
    return float(0.5 * math.sqrt(2 - 2 * c))


def chord_per_gate(eps_rad: float) -> float:
    """Euclidean (R^4) distance between a unit quaternion and itself rotated by eps: 2 sin(eps/4)."""
    return 2 * math.sin(eps_rad / 4)


def snap(q: np.ndarray, protos: np.ndarray) -> np.ndarray:
    """Nearest group element (up to sign) for a batch of quaternions; returns the prototype index."""
    return np.abs(q @ protos.T).argmax(-1)


# ------------------------------------------------------------------ circuits and noise


def noisy_gates(ideal: np.ndarray, eps: float, model: str, rng, axis=(0.0, 0.0, 1.0)) -> np.ndarray:
    """a = exp(delta) * g with |delta| = eps rad.  model: 'iid' (random axis per gate) or 'coherent' (fixed axis)."""
    n = ideal.shape[:-1]
    if model == "iid":
        u = rng.standard_normal(n + (3,))
        u /= np.linalg.norm(u, axis=-1, keepdims=True)
    elif model == "coherent":
        u = np.broadcast_to(np.asarray(axis, float) / np.linalg.norm(axis), n + (3,))
    else:
        raise ValueError(model)
    return qt.qm(exp_rot(eps * u), ideal)


def prefix_products(a: np.ndarray) -> np.ndarray:
    """Sequential left-action prefix products P_t = a_t ... a_1 along axis 1; a: (B, T, 4)."""
    out = np.empty_like(a)
    cur = np.tile([1.0, 0, 0, 0], (a.shape[0], 1))
    for t in range(a.shape[1]):
        cur = qt.qm(a[:, t], cur)
        out[:, t] = cur
    return out


def first_failure(G: qt.QGroup, ideal: np.ndarray, noisy: np.ndarray) -> np.ndarray:
    """First time index (1-based) at which nearest-class decoding of the noisy state is wrong (T+1 if never)."""
    protos = G.elems[G.classes()[1]]
    B, T, _ = ideal.shape
    Pi, Pn = prefix_products(ideal), prefix_products(noisy)
    want = np.abs(Pi @ protos.T).argmax(-1)
    got = np.abs(Pn @ protos.T).argmax(-1)
    bad = want != got
    first = np.where(bad.any(1), bad.argmax(1) + 1, T + 1)
    err = np.linalg.norm(Pn - np.where((Pn * Pi).sum(-1, keepdims=True) < 0, -Pi, Pi), axis=-1)
    return first, err


def error_growth(G: qt.QGroup, eps: float, T: int, B: int, model: str, seed: int = 0, repeat_gate: str | None = None):
    """Mean / max chordal error ||Q - Q*|| vs time for random Clifford words (or the worst case S^T)."""
    rng = np.random.default_rng(seed)
    gens = np.array([GATES["H"], GATES["S"]])
    if repeat_gate is None:
        tok = rng.integers(0, 2, (B, T))
        ideal = gens[tok]
    else:
        ideal = np.broadcast_to(GATES[repeat_gate], (B, T, 4)).copy()
    noisy = noisy_gates(ideal, eps, model, rng)
    first, err = first_failure(G, ideal, noisy)
    return first, err


# ------------------------------------------------------------------ chunked snapping (noise-robust long horizon)


def chunk_snap_decode(ideal: np.ndarray, noisy: np.ndarray, protos: np.ndarray, chunk: int):
    """Chunked scan with a group-snap at each chunk boundary.

    Inside a chunk the product is a plain associative reduction (parallel, O(log chunk) depth); between chunks the
    state is replaced by the nearest group element.  Returns the number of chunk boundaries at which the snapped
    state differs from the ideal one, and the sequential depth T/chunk.
    """
    B, T, _ = ideal.shape
    if chunk & (chunk - 1):
        raise ValueError("chunk must be a power of two")
    nc = T // chunk

    def chunk_prods(a):
        # binary-tree reduction inside every chunk at once: log2(chunk) batched products
        x = a[:, : nc * chunk].reshape(B * nc, chunk, 4)
        while x.shape[1] > 1:
            x = qt.qm(x[:, 1::2], x[:, 0::2])
        return x[:, 0].reshape(B, nc, 4)

    Pi, Pn = chunk_prods(ideal), chunk_prods(noisy)
    si = np.tile([1.0, 0, 0, 0], (B, 1))
    sn = si.copy()
    wrong = np.zeros(B, int)
    first = np.full(B, nc + 1)
    for j in range(nc):
        si = qt.qm(Pi[:, j], si)
        sn = qt.qm(Pn[:, j], sn)
        pi_idx = np.abs(si @ protos.T).argmax(-1)
        pn_idx = np.abs(sn @ protos.T).argmax(-1)
        si = protos[pi_idx]
        sn = protos[pn_idx]
        bad = pi_idx != pn_idx
        first = np.where(bad & (first > nc), j + 1, first)
        wrong += bad
    return wrong, first, nc


# ------------------------------------------------------------------ compiling: eps-net of Clifford+T words


def eps_net(max_len: int, gens=("H", "T", "Tdg"), cap: int = 3_000_000):
    """BFS over distinct SU(2)/{+-1} elements reachable with <= L gates from {H, T, T^dagger}.

    Returns a list (one entry per length) of cumulative element arrays' sizes and the final element array.
    """
    g = np.array([GATES[x] for x in gens])
    seen: dict = {}
    frontier = np.array([[1.0, 0, 0, 0]])

    def canon(Q):
        # fix the global sign by the first coordinate that is not numerically zero
        first = (np.abs(Q) > 1e-7).argmax(1)
        return Q * np.sign(Q[np.arange(len(Q)), first])[:, None]

    allq = [canon(frontier)]
    keys = {tuple(np.rint(allq[0][0] * 1e6).astype(np.int64))}
    sizes = [1]
    for _ in range(max_len):
        nxt = qt.qm(g[:, None, :], frontier[None]).reshape(-1, 4)
        nxt = canon(nxt)
        k = np.rint(nxt * 1e6).astype(np.int64)
        _, idx = np.unique(k, axis=0, return_index=True)
        nxt, k = nxt[idx], k[idx]
        fresh = [i for i, kk in enumerate(map(tuple, k)) if kk not in keys]
        nxt = nxt[fresh]
        keys.update(tuple(kk) for kk in k[fresh])
        allq.append(nxt)
        frontier = nxt
        sizes.append(sizes[-1] + len(nxt))
        if sizes[-1] > cap:
            break
    return sizes, np.concatenate(allq)


def net_error(net: np.ndarray, targets: np.ndarray, device: str = "cpu") -> np.ndarray:
    """Rotation-angle distance (degrees) from every target to its nearest net element."""
    import torch

    N = torch.as_tensor(net, dtype=torch.float32, device=device)
    out = []
    for t in torch.as_tensor(targets, dtype=torch.float32, device=device).split(256):
        out.append((t @ N.T).abs().amax(1))
    c = torch.cat(out).clamp(max=1.0).double().cpu().numpy()
    return np.degrees(2 * np.arccos(c))


def haar_su2(n: int, rng) -> np.ndarray:
    q = rng.standard_normal((n, 4))
    return q / np.linalg.norm(q, axis=-1, keepdims=True)


# ------------------------------------------------------------------ learning imperfect gates (paper's qubit experiment)


@dataclass
class GateFit:
    angles_deg: dict
    pair_angles_deg: dict
    loss: float


def _vec_to_quat_t(v):
    import torch

    a = v.norm(dim=-1, keepdim=True)
    small = a < 1e-9
    s = torch.where(small, 0.5 - a**2 / 48, torch.sin(a / 2) / torch.where(small, torch.ones_like(a), a))
    return torch.cat((torch.cos(a / 2), s * v), -1)


def _qm_t(a, b):
    aw, ax, ay, az = a.unbind(-1)
    bw, bx, by, bz = b.unbind(-1)
    import torch

    return torch.stack(
        (
            aw * bw - ax * bx - ay * by - az * bz,
            aw * bx + ax * bw + ay * bz - az * by,
            aw * by - ax * bz + ay * bw + az * bx,
            aw * bz + ax * by - ay * bx + az * bw,
        ),
        -1,
    )


def true_imperfect_gates(under: float = 0.02, tilt_deg: float = 2.0) -> np.ndarray:
    """Nominal H, S, T with a 2% under-rotation; H axis tilted out of plane and T axis tilted off z by ``tilt_deg``."""
    t = math.radians(tilt_deg)
    h_axis = np.array([SQ2 * math.cos(t), math.sin(t), SQ2 * math.cos(t)])
    t_axis = np.array([math.sin(t), 0.0, math.cos(t)])
    return np.stack(
        [
            axis_angle(h_axis, 180 * (1 - under)),
            axis_angle([0, 0, 1], 90 * (1 - under)),
            axis_angle(t_axis, 45 * (1 - under)),
        ]
    )


def fit_gates(true_gates: np.ndarray, init: str = "nominal", steps: int = 1500, seed: int = 0, lmax: int = 24,
              batch: int = 256, device: str = "cpu", obs_noise: float = 0.0):
    """Recover three rotation vectors from Bloch-vector observations of random gate words.

    ``obs_noise`` adds N(0, obs_noise^2) to every observed Bloch component (a crude stand-in for ~1/obs_noise^2 shots).
    """
    import torch

    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    dt = torch.float64
    tg = torch.as_tensor(true_gates, dtype=dt, device=device)
    z = torch.tensor([0.0, 0.0, 1.0], dtype=dt, device=device)

    def final_bloch(gq, tok, lens):
        B, L = tok.shape
        q = torch.zeros(B, 4, dtype=dt, device=device)
        q[:, 0] = 1
        for t in range(L):
            nxt = _qm_t(gq[tok[:, t]], q)
            q = torch.where((t < lens)[:, None], nxt, q)
        w, x, y, zz = q.unbind(-1)
        return torch.stack((2 * (x * zz + w * y), 2 * (y * zz - w * x), w * w + zz * zz - x * x - y * y), -1)

    nominal = torch.stack([
        torch.tensor(math.pi * SQ2, dtype=dt) * torch.tensor([1.0, 0, 1.0], dtype=dt),
        torch.tensor([0.0, 0, math.pi / 2], dtype=dt),
        torch.tensor([0.0, 0, math.pi / 4], dtype=dt),
    ])
    if init == "nominal":
        v0 = nominal.clone()
    else:
        axes = torch.randn(3, 3, dtype=dt)
        axes = axes / axes.norm(dim=-1, keepdim=True)
        v0 = axes * torch.tensor([math.pi, math.pi / 2, math.pi / 4], dtype=dt)[:, None]
    v = v0.to(device).clone().requires_grad_(True)
    opt = torch.optim.Adam([v], lr=2e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=1e-5)
    loss_v = float("nan")
    for it in range(steps):
        L = int(min(lmax, 4 + it * (lmax - 4) / (0.6 * steps)))
        lens = torch.as_tensor(rng.integers(1, L + 1, batch), device=device)
        tok = torch.as_tensor(rng.integers(0, 3, (batch, L)), device=device)
        gq = _vec_to_quat_t(v)
        with torch.no_grad():
            target = final_bloch(tg, tok, lens)
            if obs_noise:
                target = target + obs_noise * torch.randn_like(target)
        loss = ((final_bloch(gq, tok, lens) - target) ** 2).sum(-1).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()
        loss_v = float(loss)
    with torch.no_grad():
        ang = np.degrees(v.norm(dim=-1).cpu().numpy()) % 360.0
        ang = np.minimum(ang, 360.0 - ang)  # (theta, n) and (360 - theta, -n) are the same rotation
        ax = (v / v.norm(dim=-1, keepdim=True)).cpu().numpy()
    names = ("H", "S", "T")
    pairs = {}
    for i in range(3):
        for j in range(i + 1, 3):
            pairs[f"{names[i]}-{names[j]}"] = float(np.degrees(np.arccos(np.clip(abs(ax[i] @ ax[j]), 0, 1))))
    return GateFit(dict(zip(names, map(float, ang))), pairs, loss_v)


def gate_invariants(q3: np.ndarray):
    names = ("H", "S", "T")
    ang = {n: float(np.degrees(2 * np.arccos(np.clip(abs(q[0]), 0, 1)))) for n, q in zip(names, q3)}
    ax = [q[1:] / np.linalg.norm(q[1:]) for q in q3]
    pairs = {}
    for i in range(3):
        for j in range(i + 1, 3):
            pairs[f"{names[i]}-{names[j]}"] = float(np.degrees(np.arccos(np.clip(abs(ax[i] @ ax[j]), 0, 1))))
    return ang, pairs
