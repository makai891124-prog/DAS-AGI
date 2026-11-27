"""NumPy inference in the (1,i,j,k) coordinates of the project's even Clifford algebra."""

from functools import lru_cache
from pathlib import Path

import numpy as np

from .clifford import CliffordAlgebra


@lru_cache(maxsize=1)
def _structure() -> np.ndarray:
    cl = CliffordAlgebra(3)
    q = cl.quaternion_basis()
    assert q is not None
    basis = np.stack([cl.basis[()], *(q[k] for k in "ijk")])
    # Project each product of blades back onto the trace-orthogonal basis.
    coeff = np.einsum("kij,abij->abk", basis.conj(), basis[:, None] @ basis[None, :])
    return coeff.real / cl.matrix_dim


def compose(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Multiply (...,4) arrays in the local Hamilton convention."""
    return np.einsum("...a,...b,abk->...k", a, b, _structure())


def rotor_product(rotors: np.ndarray, *, body_frame: bool) -> np.ndarray:
    """Reduce (batch,time,4); body frame uses q1*q2*..., token actions use ...*q2*q1."""
    if rotors.ndim != 3 or rotors.shape[-1] != 4 or rotors.shape[1] == 0:
        raise ValueError("Expected a non-empty time axis in (batch,time,4)")
    a = rotors
    while a.shape[1] > 1:
        n = a.shape[1] // 2 * 2
        left, right = a[:, :n:2], a[:, 1:n:2]
        pairs = compose(left, right) if body_frame else compose(right, left)
        a = np.concatenate((pairs, a[:, n:]), axis=1) if n < a.shape[1] else pairs
    return a[:, 0]


class RotorClassifier:
    """One learned unit-quaternion channel with a sign-invariant linear readout."""

    def __init__(self, transitions: np.ndarray, weight: np.ndarray, bias: np.ndarray):
        tr, w, b = (np.asarray(v, dtype=float) for v in (transitions, weight, bias))
        if tr.ndim != 2 or tr.shape[1] != 4 or len(tr) < 2:
            raise ValueError("Expected at least padding and one quaternion transition")
        if not np.allclose(np.linalg.norm(tr, axis=1), 1, rtol=0, atol=1e-6):
            raise ValueError("Expected unit transitions")
        if not np.array_equal(tr[0], [1, 0, 0, 0]):
            raise ValueError("Token 0 must be the identity")
        if w.ndim != 2 or w.shape[1] != 10 or b.shape != (len(w),) or not len(w):
            raise ValueError("Expected a (classes,10) readout and one bias per class")
        if not np.isfinite(w).all() or not np.isfinite(b).all():
            raise ValueError("Readout must be finite")
        self.transitions, self.weight, self.bias = tr, w, b

    @classmethod
    def load(cls, path: Path) -> "RotorClassifier":
        with np.load(path, allow_pickle=False) as f:
            return cls(f["transitions"], f["weight"], f["bias"])

    def logits(self, tokens: np.ndarray) -> np.ndarray:
        if tokens.ndim != 2 or tokens.dtype.kind not in "iu":
            raise ValueError("Expected a matrix of integer tokens")
        if np.any(tokens < 0) or np.any(tokens >= len(self.transitions)):
            raise ValueError("Token outside the transition vocabulary")
        q = rotor_product(self.transitions[tokens], body_frame=False)
        i, j = np.triu_indices(4)
        return (q[:, i] * q[:, j]) @ self.weight.T + self.bias

    def calibrate_a5_pair(self, *, joint: bool = True) -> "RotorClassifier":
        """Experimental A5-only trace constraint; leaves the trained head and frame intact."""
        if self.transitions.shape != (3, 4):
            raise ValueError("Calibration is defined for two nontrivial A5 generators only")
        a, b = self.transitions[1:]
        spectrum = [np.cos(np.pi * k / m) for m in (1, 2, 3, 5) for k in range(m + 1)]

        def nearest(w: float) -> float:
            return min(spectrum, key=lambda t: abs(t - w))

        wa, wb = nearest(a[0]), nearest(b[0])
        sa, sb = np.sqrt(1 - wa**2), np.sqrt(1 - wb**2)
        if min(sa, sb) < 1e-8:
            raise ValueError("Identity lifts have no calibration axis")
        u = a[1:] / np.linalg.norm(a[1:])
        v = b[1:] / np.linalg.norm(b[1:])
        if joint:
            c = (wa * wb - nearest(compose(b, a)[0])) / (sa * sb)
            perp = v - (v @ u) * u
            if abs(c) > 1 or np.linalg.norm(perp) < 1e-8:
                raise ValueError("Incompatible traces or collinear axes")
            v = c * u + np.sqrt(1 - c**2) * perp / np.linalg.norm(perp)
        return RotorClassifier(np.stack([self.transitions[0], np.r_[wa, sa*u], np.r_[wb, sb*v]]),
                               self.weight, self.bias)
