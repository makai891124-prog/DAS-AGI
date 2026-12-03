"""Heisenberg-Picture Bit-Packed Sparse Pauli Propagation Engine (Substrate #8).

Adapted and unified from `hyperssm_massive_qsim/pauli_propagation_engine.py` into `hyperworld.qsystem`.
Pauli strings on arbitrary `n_qubits` are bit-packed as `(x_mask: int, z_mask: int)`.
Operator L2 mass conservation & truncation partition are machine-verified in Lean 4
(`HyperWorld.FanFactoryAndPauliProofs`: `pauli_comm_symm`, `pauli_clifford_l2_preserved`,
`pauli_rot_parseval`, `pauli_truncation_conservation`, `pauli_noise_contraction_nat`).
"""

from __future__ import annotations

import math
from typing import Dict, List, Tuple

PauliKey = Tuple[int, int]
PauliOp = Tuple


class PauliPropagationEngine:
    """Bit-packed sparse Pauli propagator in the Heisenberg picture (P -> U^dagger P U)."""

    def __init__(
        self,
        n_qubits: int,
        min_coeff: float = 0.0,
        max_weight: int | None = None,
        max_terms: int | None = None,
    ):
        self.n_qubits = n_qubits
        self.min_coeff = min_coeff
        self.max_weight = max_weight
        self.max_terms = max_terms
        self.terms: Dict[PauliKey, float] = {}
        self.active_support_mask: int = 0
        self.peak_active_terms: int = 0
        self.discarded_l2_mass: float = 0.0

    def _recompute_support_mask(self) -> None:
        mask = 0
        for xm, zm in self.terms:
            mask |= xm | zm
        self.active_support_mask = mask

    def init_observable(self, obs: Dict[PauliKey, float] | Tuple[int, str]) -> None:
        if isinstance(obs, dict):
            self.terms = dict(obs)
        else:
            q, ch = obs
            ch_u = ch.upper()
            xm = (1 << q) if ch_u in ("X", "Y") else 0
            zm = (1 << q) if ch_u in ("Z", "Y") else 0
            self.terms = {(xm, zm): 1.0}
        self._recompute_support_mask()
        self.peak_active_terms = len(self.terms)
        self.discarded_l2_mass = 0.0

    @property
    def kept_l2_mass(self) -> float:
        return float(sum(c * c for c in self.terms.values()))

    @staticmethod
    def _add_term(acc: Dict[PauliKey, float], key: PauliKey, val: float) -> None:
        if val == 0.0:
            return
        new_val = acc.get(key, 0.0) + val
        if abs(new_val) < 1e-16:
            acc.pop(key, None)
        else:
            acc[key] = new_val

    def _prune_terms(self) -> None:
        if self.min_coeff > 0.0 or self.max_weight is not None:
            kept: Dict[PauliKey, float] = {}
            min_c = self.min_coeff
            max_w = self.max_weight
            dropped_l2 = 0.0
            for (xm, zm), c in self.terms.items():
                if abs(c) < min_c:
                    dropped_l2 += c * c
                    continue
                if max_w is not None and (xm | zm).bit_count() > max_w:
                    dropped_l2 += c * c
                    continue
                kept[(xm, zm)] = c
            self.discarded_l2_mass += dropped_l2
            self.terms = kept

        if self.max_terms is not None and len(self.terms) > self.max_terms:
            sorted_items = sorted(self.terms.items(), key=lambda kv: abs(kv[1]), reverse=True)
            kept_items = sorted_items[: self.max_terms]
            dropped_items = sorted_items[self.max_terms :]
            self.discarded_l2_mass += sum(c * c for _, c in dropped_items)
            self.terms = dict(kept_items)

        if len(self.terms) > self.peak_active_terms:
            self.peak_active_terms = len(self.terms)
        self._recompute_support_mask()

    def apply_h(self, q: int) -> None:
        bit = 1 << q
        if not (self.active_support_mask & bit):
            return
        out: Dict[PauliKey, float] = {}
        for (xm, zm), c in self.terms.items():
            xq = xm & bit
            zq = zm & bit
            if xq and zq:
                c = -c
            new_xm = (xm ^ xq) | zq
            new_zm = (zm ^ zq) | xq
            self._add_term(out, (new_xm, new_zm), c)
        self.terms = out

    def apply_s(self, q: int) -> None:
        bit = 1 << q
        if not (self.active_support_mask & bit):
            return
        out: Dict[PauliKey, float] = {}
        for (xm, zm), c in self.terms.items():
            xq = xm & bit
            zq = zm & bit
            if xq and not zq:
                c = -c
            self._add_term(out, (xm, zm ^ xq), c)
        self.terms = out

    def apply_sdg(self, q: int) -> None:
        bit = 1 << q
        if not (self.active_support_mask & bit):
            return
        out: Dict[PauliKey, float] = {}
        for (xm, zm), c in self.terms.items():
            xq = xm & bit
            zq = zm & bit
            if xq and zq:
                c = -c
            self._add_term(out, (xm, zm ^ xq), c)
        self.terms = out

    def apply_x(self, q: int) -> None:
        bit = 1 << q
        if not (self.active_support_mask & bit):
            return
        self.terms = {k: (-c if (k[1] & bit) else c) for k, c in self.terms.items()}

    def apply_z(self, q: int) -> None:
        bit = 1 << q
        if not (self.active_support_mask & bit):
            return
        self.terms = {k: (-c if (k[0] & bit) else c) for k, c in self.terms.items()}

    def apply_y(self, q: int) -> None:
        bit = 1 << q
        if not (self.active_support_mask & bit):
            return
        self.terms = {k: (-c if ((k[0] ^ k[1]) & bit) else c) for k, c in self.terms.items()}

    def apply_cnot(self, ctrl: int, tgt: int) -> None:
        bc = 1 << ctrl
        bt = 1 << tgt
        if not (self.active_support_mask & (bc | bt)):
            return
        out: Dict[PauliKey, float] = {}
        for (xm, zm), c in self.terms.items():
            xc = 1 if (xm & bc) else 0
            zc = 1 if (zm & bc) else 0
            xt = 1 if (xm & bt) else 0
            zt = 1 if (zm & bt) else 0
            if xc & zt & (xt ^ zc ^ 1):
                c = -c
            new_xm = xm ^ bt if xc else xm
            new_zm = zm ^ bc if zt else zm
            self._add_term(out, (new_xm, new_zm), c)
        self.terms = out
        self.active_support_mask |= bc | bt

    def apply_cz(self, a: int, b: int) -> None:
        ba = 1 << a
        bb = 1 << b
        if not (self.active_support_mask & (ba | bb)):
            return
        out: Dict[PauliKey, float] = {}
        for (xm, zm), c in self.terms.items():
            xa = 1 if (xm & ba) else 0
            za = 1 if (zm & ba) else 0
            xb = 1 if (xm & bb) else 0
            zb = 1 if (zm & bb) else 0
            if xa & xb & (za ^ zb):
                c = -c
            new_zm = zm
            if xb:
                new_zm ^= ba
            if xa:
                new_zm ^= bb
            self._add_term(out, (xm, new_zm), c)
        self.terms = out
        self.active_support_mask |= ba | bb

    def apply_swap(self, a: int, b: int) -> None:
        if a == b:
            return
        ba = 1 << a
        bb = 1 << b
        if not (self.active_support_mask & (ba | bb)):
            return
        out: Dict[PauliKey, float] = {}
        for (xm, zm), c in self.terms.items():
            xa, xb = bool(xm & ba), bool(xm & bb)
            za, zb = bool(zm & ba), bool(zm & bb)
            nx = xm ^ (ba | bb) if (xa != xb) else xm
            nz = zm ^ (ba | bb) if (za != zb) else zm
            self._add_term(out, (nx, nz), c)
        self.terms = out
        self.active_support_mask |= ba | bb

    def apply_pauli_rot(self, gx: int, gz: int, theta: float) -> None:
        if theta == 0.0:
            return
        if not (self.active_support_mask & (gx | gz)):
            return
        cos_t = math.cos(theta)
        sin_t = math.sin(theta)
        out: Dict[PauliKey, float] = {}
        not_gx = ~gx
        not_gz = ~gz
        for (xm, zm), c in self.terms.items():
            comm = ((xm & gz).bit_count() ^ (zm & gx).bit_count()) & 1
            if comm == 0:
                self._add_term(out, (xm, zm), c)
            else:
                not_xm = ~xm
                not_zm = ~zm
                pos_i = (not_gx & gz & xm & not_zm) | (gx & gz & not_xm & zm) | (gx & not_gz & xm & zm)
                neg_i = (gx & not_gz & not_xm & zm) | (not_gx & gz & xm & zm) | (gx & gz & xm & not_zm)
                e = (pos_i.bit_count() - neg_i.bit_count()) % 4
                s = -1.0 if e == 1 else 1.0
                self._add_term(out, (xm, zm), c * cos_t)
                self._add_term(out, (xm ^ gx, zm ^ gz), c * s * sin_t)
        self.terms = out
        self._prune_terms()

    def apply_rx(self, q: int, theta: float) -> None:
        self.apply_pauli_rot(1 << q, 0, theta)

    def apply_ry(self, q: int, theta: float) -> None:
        self.apply_pauli_rot(1 << q, 1 << q, theta)

    def apply_rz(self, q: int, theta: float) -> None:
        self.apply_pauli_rot(0, 1 << q, theta)

    def apply_t(self, q: int) -> None:
        self.apply_rz(q, math.pi / 4.0)

    def apply_tdg(self, q: int) -> None:
        self.apply_rz(q, -math.pi / 4.0)

    def apply_depolarizing_qubit(self, q: int, gamma: float) -> None:
        if gamma == 0.0:
            return
        bit = 1 << q
        if not (self.active_support_mask & bit):
            return
        damp = 1.0 - gamma
        out: Dict[PauliKey, float] = {}
        for (xm, zm), c in self.terms.items():
            if (xm | zm) & bit:
                c = c * damp
            if abs(c) >= self.min_coeff:
                out[(xm, zm)] = c
            else:
                self.discarded_l2_mass += c * c
        self.terms = out

    def apply_depolarizing_layer(self, gamma: float) -> None:
        if gamma == 0.0:
            return
        damp = 1.0 - gamma
        out: Dict[PauliKey, float] = {}
        min_c = self.min_coeff
        for (xm, zm), c in self.terms.items():
            w = (xm | zm).bit_count()
            c_new = c * (damp ** w)
            if abs(c_new) >= min_c:
                out[(xm, zm)] = c_new
            else:
                self.discarded_l2_mass += c_new * c_new
        self.terms = out

    @staticmethod
    def _normalize_gate(op: PauliOp) -> Tuple[str, Tuple[int, ...], float | None]:
        name = str(op[0]).lower()
        if len(op) >= 2 and isinstance(op[1], (tuple, list)):
            qs = tuple(int(x) for x in op[1])
            ang = float(op[2]) if len(op) >= 3 and op[2] is not None else None
            return name, qs, ang
        if name in ("i", "x", "y", "z", "h", "s", "sdg", "t", "tdg"):
            return name, (int(op[1]),), None
        if name in ("rx", "ry", "rz"):
            return name, (int(op[1]),), float(op[2])
        if name in ("cnot", "cz", "swap"):
            return name, (int(op[1]), int(op[2])), None
        if name in ("rxx", "ryy", "rzz"):
            return name, (int(op[1]), int(op[2])), float(op[3])
        if name == "depol_all":
            return name, (), float(op[1])
        if name == "depol_1q":
            return name, (int(op[1]),), float(op[2])
        raise ValueError(f"Unsupported Pauli op: {op}")

    def run_backprop(self, circuit_ops: List[PauliOp], observable: Tuple[int, str] | Dict[PauliKey, float]) -> float:
        self.init_observable(observable)
        for raw_op in reversed(circuit_ops):
            kind, qs, ang = self._normalize_gate(raw_op)
            if kind == "h":
                self.apply_h(qs[0])
            elif kind == "s":
                self.apply_s(qs[0])
            elif kind == "sdg":
                self.apply_sdg(qs[0])
            elif kind == "x":
                self.apply_x(qs[0])
            elif kind == "y":
                self.apply_y(qs[0])
            elif kind == "z":
                self.apply_z(qs[0])
            elif kind == "t":
                self.apply_t(qs[0])
            elif kind == "tdg":
                self.apply_tdg(qs[0])
            elif kind == "rx":
                assert ang is not None
                self.apply_rx(qs[0], ang)
            elif kind == "ry":
                assert ang is not None
                self.apply_ry(qs[0], ang)
            elif kind == "rz":
                assert ang is not None
                self.apply_rz(qs[0], ang)
            elif kind == "rxx":
                assert ang is not None
                self.apply_pauli_rot((1 << qs[0]) | (1 << qs[1]), 0, ang)
            elif kind == "ryy":
                assert ang is not None
                mask = (1 << qs[0]) | (1 << qs[1])
                self.apply_pauli_rot(mask, mask, ang)
            elif kind == "rzz":
                assert ang is not None
                self.apply_pauli_rot(0, (1 << qs[0]) | (1 << qs[1]), ang)
            elif kind == "cnot":
                self.apply_cnot(qs[0], qs[1])
            elif kind == "cz":
                self.apply_cz(qs[0], qs[1])
            elif kind == "swap":
                self.apply_swap(qs[0], qs[1])
            elif kind == "depol_1q":
                assert ang is not None
                self.apply_depolarizing_qubit(qs[0], ang)
            elif kind == "depol_all":
                assert ang is not None
                self.apply_depolarizing_layer(ang)
            elif kind == "i":
                pass
            else:
                raise ValueError(f"Unsupported Pauli op: {raw_op}")
            if len(self.terms) > self.peak_active_terms:
                self.peak_active_terms = len(self.terms)
        return self.expect_zero_state()

    def expect_zero_state(self) -> float:
        return float(sum(c for (xm, _zm), c in self.terms.items() if xm == 0))


def build_heavy_hex_127q_edges() -> List[Tuple[int, int]]:
    """Construct a 127-qubit degree-<=3 Heavy-Hex inspired hardware coupling graph."""
    edges: List[Tuple[int, int]] = []
    for q in range(126):
        if (q + 1) % 15 != 0:
            edges.append((q, q + 1))
    for row in range(8):
        base = row * 15
        nxt = (row + 1) * 15
        if nxt >= 127:
            break
        offset = 0 if (row % 2 == 0) else 2
        for col in range(offset, 15, 4):
            a, b = base + col, nxt + col
            if b < 127:
                edges.append((a, b))
    return edges
