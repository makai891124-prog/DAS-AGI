"""Finite quaternion groups and exact *tracking* certificates (Shikder et al., arXiv:2611.17162).

Everything here is exact up to float64 round-off on groups with at most 120 elements: elements are
identified by rounding their coordinates to 1e-6 (``_KEY``), while distinct group elements are at least
0.3 apart and round-off is ~1e-15, so the identification is unambiguous.  Statements like "this channel
tracks A5 for every word length" are therefore decided by finite enumeration, not by training.  (They are
enumerations in float64, not machine-checked proofs; the Lean files only cover the statements listed there.)

Contents
  * binary polyhedral groups Q8, 2T, 2O, 2I and binary dihedral groups as unit quaternions;
  * the quadratic sign-blind readout ``xx^T`` (kernel {+-1} of SU(2) -> SO(3));
  * Prop. 3(i) of the paper: BFS over reachable (Q, pi) pairs certifies exactness at *all* lengths;
  * an explicit A5 -> 2I/{+-1} isomorphism lift and the exact two-layer S5 construction
    (sign channel below, quaternion channel above, generator stacked on the lower state);
  * commutative-algebra ceiling (Cor. 1): the Bayes-optimal accuracy of any readout of a state that
    only depends on the token multiset.
"""

from __future__ import annotations

import itertools
import math
from collections import Counter, deque
from dataclasses import dataclass

import numpy as np

PHI = (1 + math.sqrt(5)) / 2
_KEY = 1e6


# ------------------------------------------------------------------ numpy quaternions (w, x, y, z)


def qm(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    aw, ax, ay, az = np.moveaxis(a, -1, 0)
    bw, bx, by, bz = np.moveaxis(b, -1, 0)
    return np.stack(
        (
            aw * bw - ax * bx - ay * by - az * bz,
            aw * bx + ax * bw + ay * bz - az * by,
            aw * by - ax * bz + ay * bw + az * bx,
            aw * bz + ax * by - ay * bx + az * bw,
        ),
        -1,
    )


def qc(q):
    q = np.asarray(q, float)
    return q * np.array([1.0, -1.0, -1.0, -1.0])


def quad(q):
    """Sign-blind quadratic readout: the 10 independent entries of q q^T (upper triangle)."""
    q = np.asarray(q, float)
    iu = np.triu_indices(4)
    return (q[..., :, None] * q[..., None, :])[..., iu[0], iu[1]]


def rot_angle(p, q):
    """Rotation angle (radians, in [0, pi]) between the SO(3) rotations of unit quaternions p and q."""
    d = np.abs(np.sum(np.asarray(p) * np.asarray(q), -1))
    return 2.0 * np.arccos(np.clip(d, 0.0, 1.0))


def _key(q):
    k = np.rint(np.asarray(q) * _KEY).astype(np.int64)
    return tuple(int(v) + 0 for v in k)  # +0 turns -0 into 0


# ------------------------------------------------------------------ finite subgroups of SU(2)


@dataclass
class QGroup:
    name: str
    elems: np.ndarray  # (N, 4)
    mul: np.ndarray  # (N, N): index of elems[i] * elems[j]
    inv: np.ndarray  # (N,)
    neg: np.ndarray  # (N,): index of -elems[i]
    one: int

    @property
    def order(self) -> int:
        return len(self.elems)

    def index_of(self, q) -> int:
        return self._index[_key(q)]

    def __post_init__(self):
        self._index = {_key(e): i for i, e in enumerate(self.elems)}

    # --- structure ---
    def is_abelian(self) -> bool:
        return bool((self.mul == self.mul.T).all())

    def center_order(self) -> int:
        return int((self.mul == self.mul.T).all(1).sum())

    def orders(self) -> np.ndarray:
        out = np.zeros(self.order, int)
        for i in range(self.order):
            x, n = i, 1
            while x != self.one:
                x, n = self.mul[x, i], n + 1
            out[i] = n
        return out

    def subgroup_closure(self, idx) -> set[int]:
        S = {self.one} | set(int(i) for i in idx)
        frontier = list(S)
        gens = list(S)
        while frontier:
            nxt = []
            for a in frontier:
                for g in gens:
                    c = int(self.mul[a, g])
                    if c not in S:
                        S.add(c)
                        nxt.append(c)
            frontier = nxt
        return S

    def derived_subgroup(self, subset: set[int] | None = None) -> set[int]:
        S = set(range(self.order)) if subset is None else subset
        comms = {
            int(self.mul[self.mul[a, b], self.mul[self.inv[a], self.inv[b]]]) for a in S for b in S
        }
        return self.subgroup_closure(comms)

    def derived_series_lengths(self) -> tuple[int, bool]:
        """(derived length if solvable else -1, is_perfect)."""
        S, n = set(range(self.order)), 0
        perfect = self.derived_subgroup(S) == S
        while len(S) > 1:
            D = self.derived_subgroup(S)
            if D == S:
                return -1, perfect
            S, n = D, n + 1
        return n, perfect

    # --- SO(3) quotient (global-phase / sign quotient) ---
    def classes(self):
        """Classes mod {+-1}: (class id per element, representative element per class)."""
        cid = -np.ones(self.order, int)
        reps = []
        for i in range(self.order):
            if cid[i] < 0:
                cid[i] = cid[self.neg[i]] = len(reps)
                reps.append(i)
        return cid, np.array(reps)

    def quotient(self):
        """The quotient group G/{+-1} as (mul table, identity, representatives, class ids)."""
        cid, reps = self.classes()
        m = np.array([[cid[self.mul[a, b]] for b in reps] for a in reps])
        return m, int(cid[self.one]), reps, cid


def generate(name: str, gens: list) -> QGroup:
    gens = [np.asarray(g, float) for g in gens]
    one = np.array([1.0, 0, 0, 0])
    elems = [one]
    index = {_key(one): 0}
    frontier = [0]
    while frontier:
        nxt = []
        for a in frontier:
            for g in gens:
                c = qm(g, elems[a])
                k = _key(c)
                if k not in index:
                    index[k] = len(elems)
                    elems.append(c)
                    nxt.append(index[k])
        if len(elems) > 5000:
            raise RuntimeError(f"{name}: group is not finite (or too large)")
        frontier = nxt
    E = np.array(elems)
    N = len(E)
    prod = qm(E[:, None, :], E[None, :, :])
    mul = np.array([[index[_key(prod[i, j])] for j in range(N)] for i in range(N)])
    inv = np.array([index[_key(qc(E[i]))] for i in range(N)])
    neg = np.array([index[_key(-E[i])] for i in range(N)])
    return QGroup(name, E, mul, inv, neg, 0)


def binary_group(name: str) -> QGroup:
    i, j, k = np.eye(4)[1], np.eye(4)[2], np.eye(4)[3]
    h = np.array([0.5, 0.5, 0.5, 0.5])
    if name == "Q8":
        return generate(name, [i, j])
    if name == "2T":
        return generate(name, [i, j, h])
    if name == "2O":
        return generate(name, [i, j, h, np.array([1, 1, 0, 0]) / math.sqrt(2)])
    if name == "2I":
        t = np.array([PHI, 1 / PHI, 1.0, 0.0]) / 2
        return generate(name, [h, np.array([t[0], t[1], t[2], t[3]])])
    if name.startswith("Dic"):
        n = int(name[3:])
        return generate(name, [np.array([math.cos(math.pi / n), math.sin(math.pi / n), 0, 0]), j])
    raise ValueError(name)


# ------------------------------------------------------------------ tracking certificates


def readout_margin(G: QGroup) -> dict:
    """Distances between the sign-blind readouts of distinct classes of ``G`` (the margin r)."""
    cid, reps = G.classes()
    R = quad(G.elems[reps])
    d = np.linalg.norm(R[:, None] - R[None], axis=-1) + np.eye(len(reps)) * 1e9
    ang = rot_angle(G.elems[reps][:, None], G.elems[reps][None]) + np.eye(len(reps)) * 1e9
    return {
        "classes": len(reps),
        "min_readout_dist": float(d.min()),
        "min_rotation_angle_deg": float(np.degrees(ang.min())),
        "decoding_radius_angle_deg": float(np.degrees(ang.min()) / 2),
    }


def bfs_certificate(G: QGroup, tok_q: np.ndarray, tok_target: np.ndarray, target_mul: np.ndarray,
                    target_one: int, readout_ok) -> dict:
    """Prop. 3(i): BFS over reachable (Q, pi) pairs of the product automaton.

    ``tok_q[k]`` is the element index of ``G`` used by token k, ``tok_target[k]`` the target-group element.
    The channel is exact at *every* word length iff ``readout_ok(Q_index, pi_index)`` holds on all
    reachable pairs (at most |G| * |K| of them).  Uses the left action ``state <- g * state``.
    """
    start = (G.one, target_one)
    seen = {start}
    dq = deque([start])
    bad = []
    depth = {start: 0}
    while dq:
        q, p = dq.popleft()
        if not readout_ok(q, p):
            bad.append((q, p))
        for k in range(len(tok_q)):
            nxt = (int(G.mul[tok_q[k], q]), int(target_mul[tok_target[k], p]))
            if nxt not in seen:
                seen.add(nxt)
                depth[nxt] = depth[(q, p)] + 1
                dq.append(nxt)
    return {
        "reachable_pairs": len(seen),
        "bad_pairs": len(bad),
        "exact_all_lengths": not bad,
        "max_bfs_depth": max(depth.values()),
        "pair_bound": G.order * len(set(p for _, p in seen)),
    }


# ------------------------------------------------------------------ permutation groups on 5 points


def pcompose(p, q):
    return tuple(p[q[i]] for i in range(len(p)))


def pinv(p):
    r = [0] * len(p)
    for i, v in enumerate(p):
        r[v] = i
    return tuple(r)


def parity(p) -> int:
    return sum(p[i] > p[j] for i in range(len(p)) for j in range(i + 1, len(p))) % 2


def a5_elements():
    return [p for p in itertools.permutations(range(5)) if parity(p) == 0]


def find_a5_isomorphisms(G2I: QGroup, gen_a=(1, 2, 0, 3, 4), gen_b=(1, 2, 3, 4, 0), limit: int | None = 1):
    """All isomorphisms A5 -> 2I/{+-1} sending (gen_a, gen_b) to a pair of classes.

    Search: for each class pair (x, y) the subgroup of A5 x K generated by (gen_a, x), (gen_b, y) is the
    graph of a homomorphism iff it has exactly 60 elements; it is an *isomorphism* iff its image is all of K
    (this excludes the trivial homomorphism).  Returns a list of dicts perm -> class.
    """
    qmul, one_c, reps, cid = G2I.quotient()
    n = len(reps)
    A5 = a5_elements()
    out = []
    for x in range(n):
        for y in range(n):
            gens = [(gen_a, x), (gen_b, y)]
            S = {(tuple(range(5)), one_c)}
            fr = list(S)
            ok = True
            while fr and ok:
                nxt = []
                for (p, c) in fr:
                    for (g, h) in gens:
                        e = (pcompose(g, p), int(qmul[h, c]))
                        if e not in S:
                            S.add(e)
                            nxt.append(e)
                if len(S) > n:
                    ok = False
                fr = nxt
            if ok and len(S) == n and {p for p, _ in S} == set(A5) and len({c for _, c in S}) == n:
                out.append(dict(S))
                if limit and len(out) >= limit:
                    return out
    return out


class A5Lift:
    """A5 acts on one quaternion channel through 2I (a projective representation; sign is free)."""

    def __init__(self, G2I: QGroup | None = None, which: int = 0):
        self.G = G2I or binary_group("2I")
        self.qmul, self.one_c, self.reps, self.cid = self.G.quotient()
        isos = find_a5_isomorphisms(self.G, limit=which + 1)
        self.iso = isos[which]
        self.q_of_perm = {p: self.G.elems[self.reps[c]] for p, c in self.iso.items()}

    def lift(self, p) -> np.ndarray:
        return self.q_of_perm[tuple(p)]


@dataclass
class TrackResult:
    accuracy: float
    max_len: int
    n_words: int
    min_margin_rad: float


def word_problem_stream(group: str, n_gens: int, seed: int = 12345):
    from .tasks import word_problem

    return word_problem(group, n_gens, seed)


def track_a5(n_gens: int, lengths=(8, 64, 256, 1000, 4000), n_words: int = 200, seed: int = 0, noise: float = 0.0):
    """Exact (noise=0) single-quaternion-channel tracking of an A5 word problem at long lengths."""
    wp = word_problem_stream("A5", n_gens)
    L = A5Lift()
    perms = [tuple(int(v) for v in wp.elems[g]) for g in wp.gens]
    gq = np.array([L.lift(p) for p in perms])
    protos = L.G.elems[L.reps]  # (60, 4), one prototype per class
    pi_class = np.array([L.iso[tuple(int(v) for v in e)] for e in wp.elems])
    rng = np.random.default_rng(seed)
    res = {}
    for T in lengths:
        tok = rng.integers(0, n_gens, (n_words, T))
        q = np.tile([1.0, 0, 0, 0], (n_words, 1))
        cur = np.full(n_words, wp.identity)
        for t in range(T):
            a = gq[tok[:, t]]
            if noise:
                a = a + noise * rng.standard_normal(a.shape)
                a /= np.linalg.norm(a, axis=-1, keepdims=True)
            q = qm(a, q)
            cur = wp.mul[wp.gens[tok[:, t]], cur]
        ro = quad(q)
        d = np.linalg.norm(ro[:, None] - quad(protos)[None], axis=-1)
        pred = d.argmin(1)
        res[T] = float((pred == pi_class[cur]).mean())
    return res


# ------------------------------------------------------------------ exact S5 via sign channel + quaternion


class S5TwoLayer:
    """Exact solution of the S5 word problem with a sign channel below a quaternion channel (paper S4.3).

    Write pi_k = tau^{E_k} n_k with n_k in A5 and E_k the parity of the prefix.  Then
        n_k = (tau^{E_k} g_k tau^{E_{k-1}}) n_{k-1},
    an *even* permutation that depends on the token g_k and the lower state E_{k-1} (the paper's stacking
    ``v_k = W(u_k (x) [1, chi(x_below)])``).  The quaternion layer multiplies by the 2I-lift of that A5 element.
    """

    def __init__(self, n_gens: int = 2, seed: int = 12345):
        from .tasks import word_problem

        self.wp = word_problem("S5", n_gens, seed)
        self.lift = A5Lift()
        self.tau = (1, 0, 2, 3, 4)
        self.perms = [tuple(int(v) for v in self.wp.elems[g]) for g in self.wp.gens]
        self.par = np.array([parity(p) for p in self.perms])
        # a[token, E_prev] -> quaternion
        self.table = np.zeros((n_gens, 2, 4))
        for k, g in enumerate(self.perms):
            for e in (0, 1):
                e2 = (e + self.par[k]) % 2
                a = g
                if e:
                    a = pcompose(a, self.tau)
                if e2:
                    a = pcompose(self.tau, a)
                assert parity(a) == 0
                self.table[k, e] = self.lift.lift(a)
        self.protos = self.lift.G.elems[self.lift.reps]
        self.pi_to_state = {}
        for idx, p in enumerate(self.wp.elems):
            p = tuple(int(v) for v in p)
            for e in (0, 1):
                n = p if e == 0 else pcompose(self.tau, p)  # tau^{-1} = tau
                if parity(n) == 0:
                    self.pi_to_state[idx] = (e, self.lift.iso[n])

    def run(self, tok: np.ndarray):
        """tok: (B, T) generator indices.  Returns the decoded S5 element index and the ground truth."""
        B, T = tok.shape
        wp = self.wp
        e = np.zeros(B, int)
        q = np.tile([1.0, 0, 0, 0], (B, 1))
        cur = np.full(B, wp.identity)
        for t in range(T):
            k = tok[:, t]
            q = qm(self.table[k, e], q)
            e = (e + self.par[k]) % 2
            cur = wp.mul[wp.gens[k], cur]
        pred_cls = (np.linalg.norm(quad(q)[:, None] - quad(self.protos)[None], axis=-1)).argmin(1)
        want = np.array([self.pi_to_state[int(c)] for c in cur])
        ok = (e == want[:, 0]) & (pred_cls == want[:, 1])
        return float(ok.mean())


def s5_certificate(n_gens: int = 2) -> dict:
    """BFS certificate for the S5 two-layer channel: pairs (E, Q) x S5 element."""
    m = S5TwoLayer(n_gens)
    wp, G = m.wp, m.lift.G
    start = (0, G.one, wp.identity)
    seen, dq, bad = {start}, deque([start]), 0
    while dq:
        e, q, s = dq.popleft()
        w_e, w_c = m.pi_to_state[s]
        pred = int(np.linalg.norm(quad(G.elems[q]) - quad(m.protos), axis=-1).argmin())
        if (e, pred) != (w_e, w_c):
            bad += 1
        for k in range(n_gens):
            q2 = int(G.mul[G.index_of(m.table[k, e]), q])
            nxt = ((e + int(m.par[k])) % 2, q2, int(wp.mul[wp.gens[k], s]))
            if nxt not in seen:
                seen.add(nxt)
                dq.append(nxt)
    return {"reachable_triples": len(seen), "bad": bad, "exact_all_lengths": bad == 0, "group_order": len(wp.elems)}


def s5_not_single_quaternion() -> dict:
    """No finite subgroup of SU(2) has S5 as a quotient (S5 is neither perfect nor solvable)."""
    from .tasks import word_problem

    wp = word_problem("S5", 2)
    perm_groups = {"S5_sign": parity}
    # S5 has a nontrivial abelianisation (sign), hence is not perfect; it contains A5, hence is not solvable.
    out = {"S5_has_sign_quotient": True, "S5_contains_nonabelian_simple_A5": True}
    for name in ("Q8", "2T", "2O", "2I", "Dic6", "Dic10"):
        G = binary_group(name)
        dl, perfect = G.derived_series_lengths()
        out[name] = {"order": G.order, "derived_length": dl, "perfect": perfect,
                     "S5_could_be_quotient": bool(dl == -1 and not perfect and G.order % 120 == 0)}
    out["conclusion"] = "only 2I is non-solvable; it is perfect, S5 is not, so S5 is not a quotient of any finite subgroup of SU(2)"
    return out


# ------------------------------------------------------------------ commutative ceiling (Cor. 1)


def commutative_ceiling(group: str, n_gens: int, length: int, n_samples: int = 100000, seed: int = 0) -> dict:
    """Bayes-optimal accuracy of *any* readout of a state that only depends on the token multiset.

    For a channel in a commutative algebra the state is a function of the Parikh vector of the word, so
    no readout (continuous or not) can beat  sum_P max_g #{w : Parikh(w)=P, pi(w)=g} / #words.
    """
    from .tasks import word_problem

    wp = word_problem(group, n_gens)
    rng = np.random.default_rng(seed)
    tok = rng.integers(0, n_gens, (n_samples, length))
    cur = np.full(n_samples, wp.identity)
    for t in range(length):
        cur = wp.mul[wp.gens[tok[:, t]], cur]
    parikh = np.zeros((n_samples, n_gens), np.int16)
    for k in range(n_gens):
        parikh[:, k] = (tok == k).sum(1)
    table: dict = {}
    for p, c in zip(map(bytes, parikh.astype(np.int16)), cur):
        table.setdefault(p, Counter())[int(c)] += 1
    best = sum(max(c.values()) for c in table.values())
    # the Bayes bound is optimistic with few samples per Parikh class: also report the hold-out version
    half = n_samples // 2
    train: dict = {}
    keys = list(map(bytes, parikh.astype(np.int16)))
    for p, c in zip(keys[:half], cur[:half]):
        train.setdefault(p, Counter())[int(c)] += 1
    hit = 0
    for p, c in zip(keys[half:], cur[half:]):
        if p in train and train[p].most_common(1)[0][0] == int(c):
            hit += 1
    return {
        "group": group, "n_gens": n_gens, "length": length, "samples": n_samples,
        "distinct_parikh_vectors": len(table),
        "in_sample_bayes_upper_bound": best / n_samples,
        "held_out_accuracy": hit / (n_samples - half),
        "chance": 1 / len(wp.elems),
    }
