"""Engineering Verification: Cross-Repo Quantum Simulation Capability & Hard Barrier Audit.

Combines primitives from @makai891124-prog's open-source projects:
  1. DAS-AGI / hyperworld (qubit.py, cuda fused quaternion scan, scan.py) -> 1-qubit SU(2) & width no-go
  2. DAS-AGI / hyperworld/octonion.py (8x8 SO(8) associative matrix scan) -> exact 2-qubit U(4) -> SO(8) entanglement
  3. DAS-AGI / das_agi/clifford.py (Cl(2n) rotors / Spin(2n) -> SO(2n)) -> exact polynomial-time n-qubit Matchgate circuits
  4. DAS-AGI / btec philosophy (float-free 64-bit bit-sliced F_2 ops) -> exact 1024-qubit Clifford tableau + T-gate magic wall
  5. H2Q-Transformer / H2Q-MicroStream (Rank-R Kronecker / MPS tensor network) -> area-law success vs volume-law collapse
  6. DAS-AGI Donoho-Stark spectral uncertainty + RTX 4070 Ti SUPER exact scaling walls (O(8^n) HyperSSM scan vs O(2^n) SV)

Run from D:\manhua\DAS-AGI:
    python run_quantum_barrier_verification.py
"""

from __future__ import annotations

import json
import math
import time
from pathlib import Path

import numpy as np
import torch

from das_agi.clifford import CliffordAlgebra
from hyperworld import cuda as hwc
from hyperworld import octonion as octo
from hyperworld import qubit as qb
from hyperworld.algebra import qmul
from hyperworld.scan import prefix_scan

OUT_DIR = Path(__file__).parent / "reports" / "quantum_barrier_verification_20261204"
OUT_JSON = OUT_DIR / "results.json"

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def sync():
    if DEVICE.type == "cuda":
        torch.cuda.synchronize()


# ==============================================================================
# Exp 1: hyperworld/qubit + CUDA fused scan (1-qubit SU(2) & SU(2)^N no-go)
# ==============================================================================
def exp1_quaternion_single_qubit_and_width_nogo() -> dict:
    rng = np.random.default_rng(2026)
    B, T = 1024, 1024
    gates_np = np.stack([qb.GATES["H"], qb.GATES["S"], qb.GATES["T"]])
    tok = rng.integers(0, 3, size=(B, T))
    q_seq = torch.as_tensor(gates_np[tok], dtype=torch.float32, device=DEVICE)

    use_cuda_ext = DEVICE.type == "cuda" and hwc.available()
    # Warmup & timing
    if use_cuda_ext:
        _ = hwc.prefix_product(q_seq.unsqueeze(2))
        sync()
        t0 = time.perf_counter()
        reps = 20
        for _ in range(reps):
            q_out = hwc.prefix_product(q_seq.unsqueeze(2)).squeeze(2)
        sync()
        dt = (time.perf_counter() - t0) / reps
        backend = "hyperworld.cuda.prefix_product"
    else:
        _ = prefix_scan(q_seq, qmul)
        sync()
        t0 = time.perf_counter()
        reps = 5
        for _ in range(reps):
            q_out = prefix_scan(q_seq, qmul)
        sync()
        dt = (time.perf_counter() - t0) / reps
        backend = "hyperworld.scan.prefix_scan"

    # Cross-check exact 2x2 SU(2) complex matrix simulation on 16 random circuits at T=1024
    q_final = q_out[:16, -1].cpu().numpy()
    max_bloch_err = 0.0
    max_born_err = 0.0
    U_gates = [qb.su2(g) for g in gates_np]
    for b in range(16):
        U = np.eye(2, dtype=np.complex128)
        for t in range(T):
            U = U_gates[tok[b, t]] @ U
        bloch_ref = qb.bloch_from_matrix(U)
        bloch_q = qb.bloch(q_final[b])
        p0_ref = float(abs(U[0, 0]) ** 2)
        p0_q = float(qb.born_p0(q_final[b]))
        max_bloch_err = max(max_bloch_err, float(np.linalg.norm(bloch_ref - bloch_q)))
        max_born_err = max(max_born_err, abs(p0_ref - p0_q))

    # Width no-go: Best product state |psi_1> \otimes |psi_2> (SU(2) x SU(2)) approximating Bell state |Phi+>
    # Analytically max_{a,b} |<a \otimes b | Phi+>|^2 = max singular value^2 of (I/sqrt(2)) = 0.5
    bell = np.array([1, 0, 0, 1], dtype=np.complex128) / math.sqrt(2)
    q_rand1 = qb.haar_su2(50000, rng)
    q_rand2 = qb.haar_su2(50000, rng)
    # |psi(q)> = (w - i z, -y - i x)^T
    psi1 = np.stack([q_rand1[:, 0] - 1j * q_rand1[:, 3], -q_rand1[:, 2] - 1j * q_rand1[:, 1]], axis=-1)
    psi2 = np.stack([q_rand2[:, 0] - 1j * q_rand2[:, 3], -q_rand2[:, 2] - 1j * q_rand2[:, 1]], axis=-1)
    prod = (psi1[:, :, None] * psi2[:, None, :]).reshape(-1, 4)
    fidelities = np.abs(prod @ bell.conj()) ** 2

    return {
        "backend": backend,
        "batch": B,
        "depth_T": T,
        "throughput_gates_per_sec": (B * T) / dt,
        "max_bloch_l2_err_fp32_at_T1024": max_bloch_err,
        "max_born_p0_err_fp32_at_T1024": max_born_err,
        "width_nogo_bell_max_product_fidelity_50k_samples": float(fidelities.max()),
        "width_nogo_bell_theoretical_ceiling": 0.5,
    }


# ==============================================================================
# Exp 2: hyperworld/octonion 8x8 SO(8) scan -> Exact 2-qubit entanglement U(4) -> SO(8)
# ==============================================================================
def realify_unitary(U: np.ndarray) -> np.ndarray:
    """Embed U = A + iB in U(d) faithfully into SO(2d): [[A, -B], [B, A]]."""
    A, B = U.real, U.imag
    return np.block([[A, -B], [B, A]])


def exp2_so8_octonion_scan_two_qubit() -> dict:
    # 2a. Verify Lie algebra closure dim of octonion.py left-multiplications L(e_1..e_7)
    eye8 = torch.eye(8, dtype=torch.float64)
    L_pure = torch.stack([octo.lmat(eye8[i]) for i in range(1, 8)], dim=0)  # (7, 8, 8)
    so8_closure_dim = int(octo.lie_closure_dim(L_pure))

    # Build standard 2-qubit universal gate set in U(4)
    I2 = np.eye(2, dtype=np.complex128)
    H = np.array([[1, 1], [1, -1]], dtype=np.complex128) / math.sqrt(2)
    S = np.diag([1.0, 1j])
    T_gate = np.diag([1.0, np.exp(1j * math.pi / 4)])
    CNOT = np.array(
        [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 0, 1], [0, 0, 1, 0]], dtype=np.complex128
    )
    CZ = np.diag([1.0, 1.0, 1.0, -1.0]).astype(np.complex128)

    u4_gates = {
        "H0": np.kron(H, I2),
        "H1": np.kron(I2, H),
        "T0": np.kron(T_gate, I2),
        "T1": np.kron(I2, T_gate),
        "S0": np.kron(S, I2),
        "CNOT": CNOT,
        "CZ": CZ,
    }
    so8_gates = {k: realify_unitary(v) for k, v in u4_gates.items()}
    # Verify det = +1 and orthogonality R^T R = I in SO(8)
    max_ortho_err = max(float(np.linalg.norm(R.T @ R - np.eye(8))) for R in so8_gates.values())
    max_det_err = max(abs(float(np.linalg.det(R)) - 1.0) for R in so8_gates.values())

    # Verify Bell state preparation: CNOT * (H \otimes I) |00>
    bell_seq = torch.as_tensor(
        np.stack([so8_gates["H0"], so8_gates["CNOT"]])[None], dtype=torch.float64, device=DEVICE
    )
    bell_scan = prefix_scan(bell_seq, lambda later, earlier: later @ earlier)
    e0 = torch.zeros(8, dtype=torch.float64, device=DEVICE)
    e0[0] = 1.0  # |00> = (1,0,0,0) + i(0,0,0,0)
    bell_vec_r8 = (bell_scan[0, -1] @ e0).cpu().numpy()
    bell_vec_c4 = bell_vec_r8[:4] + 1j * bell_vec_r8[4:]
    bell_ref = np.array([1, 0, 0, 1], dtype=np.complex128) / math.sqrt(2)
    bell_fidelity = float(abs(np.vdot(bell_ref, bell_vec_c4)) ** 2)

    # 2b. Deep universal 2-qubit entangled circuits (B=512, T=1024) via associative 8x8 SO(8) prefix_scan
    gate_list = list(u4_gates.values())
    so8_list = np.stack([so8_gates[k] for k in u4_gates.keys()])
    rng = np.random.default_rng(42)
    B, T = 512, 1024
    tok = rng.integers(0, len(gate_list), size=(B, T))

    # Float64 accuracy test on 16 circuits
    M_f64 = torch.as_tensor(so8_list[tok[:16]], dtype=torch.float64, device=DEVICE)
    P_f64 = prefix_scan(M_f64, lambda later, earlier: later @ earlier)
    max_err_f64 = 0.0
    min_fid_f64 = 1.0
    for b in range(16):
        psi = np.array([1, 0, 0, 0], dtype=np.complex128)
        for t in range(T):
            psi = gate_list[tok[b, t]] @ psi
        v8 = P_f64[b, -1, :, 0].cpu().numpy()
        psi_so8 = v8[:4] + 1j * v8[4:]
        max_err_f64 = max(max_err_f64, float(np.linalg.norm(psi - psi_so8)))
        min_fid_f64 = min(min_fid_f64, float(abs(np.vdot(psi, psi_so8)) ** 2))

    # Float32 GPU throughput test on B=512, T=1024
    M_f32 = torch.as_tensor(so8_list[tok], dtype=torch.float32, device=DEVICE)
    _ = prefix_scan(M_f32, lambda later, earlier: later @ earlier)
    sync()
    t0 = time.perf_counter()
    reps = 10
    for _ in range(reps):
        P_f32 = prefix_scan(M_f32, lambda later, earlier: later @ earlier)
    sync()
    dt = (time.perf_counter() - t0) / reps
    # Check fp32 fidelity at T=1024 on first 16
    min_fid_f32 = 1.0
    for b in range(16):
        psi = np.array([1, 0, 0, 0], dtype=np.complex128)
        for t in range(T):
            psi = gate_list[tok[b, t]] @ psi
        v8 = P_f32[b, -1, :, 0].cpu().numpy()
        psi_so8 = v8[:4] + 1j * v8[4:]
        min_fid_f32 = min(min_fid_f32, float(abs(np.vdot(psi, psi_so8)) ** 2))

    # 2c. Test whether a SINGLE-step Octonion L(exp(g)) (7 params) vs multi-step product L(exp(g_k))...L(exp(g_1))
    # can realize CNOT in SO(8) (since lie_closure_dim = 28 = dim so(8), enough steps must reach CNOT, whereas k=1 cannot!)
    target_cnot = torch.as_tensor(so8_gates["CNOT"], dtype=torch.float64, device=DEVICE)
    step_errors = {}
    for k_steps in (1, 2, 4, 6, 8):
        best_mse = float("inf")
        for seed_try in range(4):
            torch.manual_seed(seed_try * 31 + k_steps)
            g = (0.5 * torch.randn(k_steps, 7, dtype=torch.float64, device=DEVICE)).detach().requires_grad_(True)
            opt = torch.optim.Adam([g], lr=0.08)
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, 1500, eta_min=1e-4)
            for _ in range(1500):
                mats = octo.lmat(octo.oexp(g))
                prod = mats[0]
                for idx in range(1, k_steps):
                    prod = mats[idx] @ prod
                loss = ((prod - target_cnot) ** 2).mean()
                opt.zero_grad()
                loss.backward()
                opt.step()
                sched.step()
            best_mse = min(best_mse, float(loss.item()))
        step_errors[f"k={k_steps}_octo_products_best_mse"] = best_mse

    return {
        "octonion_L_pure_lie_closure_dim": so8_closure_dim,
        "u4_in_so8_max_ortho_err": max_ortho_err,
        "u4_in_so8_max_det_err": max_det_err,
        "bell_state_fidelity": bell_fidelity,
        "deep_2qubit_T1024_f64_max_l2_err": max_err_f64,
        "deep_2qubit_T1024_f64_min_fidelity": min_fid_f64,
        "deep_2qubit_T1024_f32_min_fidelity": min_fid_f32,
        "deep_2qubit_so8_scan_gates_per_sec_f32": (B * T) / dt,
        "cnot_via_octonion_L_exp_steps": step_errors,
    }


# ==============================================================================
# Exp 3: das_agi/clifford.py (Spin(2n) -> SO(2n) Matchgate / Free-Fermion Exact Sim)
# ==============================================================================
def exp3_clifford_matchgate_polynomial_sim() -> dict:
    """
    In Cl(2n), Majorana / Clifford generators gamma_0..gamma_{2n-1} satisfy {gamma_i, gamma_j} = 2 delta_ij.
    Bivector rotors R = exp(-theta/2 * gamma_i gamma_j) belong to Spin(2n) and act on the 2n-dim Majorana
    space via an exact 2n x 2n orthogonal rotation O in SO(2n):
        R^\dagger gamma_k R = sum_l O_{kl} gamma_l.
    Hence ANY depth-T matchgate / free-fermion circuit on n qubits (even with multi-qubit entanglement!)
    is simulated EXACTLY in O(n^3 log T) via associative SO(2n) prefix scan — completely avoiding 2^n!
    """
    # Step 3a: Exact verification against das_agi.clifford.CliffordAlgebra (2^m x 2^m matrix) for m=4 (2 qubits) and m=6 (3 qubits)
    verification = {}
    rng = np.random.default_rng(7)
    for m in (4, 6):
        cl = CliffordAlgebra(m)
        gens = cl.generators  # m matrices of size 2^m x 2^m
        depth = 40
        U_full = np.eye(cl.matrix_dim, dtype=np.complex128)
        O_poly = np.eye(m, dtype=np.float64)
        for _ in range(depth):
            i, j = rng.choice(m, size=2, replace=False)
            theta = float(rng.uniform(-math.pi, math.pi))
            # Full exponential-size rotor in Cl(m)
            R = cl.rotor(theta, int(i), int(j))
            U_full = R @ U_full
            # Polynomial-size SO(m) Givens rotation in the (i, j) plane
            # Check sign: R = cos(t/2) - sin(t/2) g_i g_j => R^\dagger g_i R = cos(t) g_i - sin(t) g_j
            G = np.eye(m, dtype=np.float64)
            c, s = math.cos(theta), math.sin(theta)
            G[i, i], G[j, j] = c, c
            G[i, j], G[j, i] = -s, s
            O_poly = G @ O_poly

        # Verify Heisenberg expectation of all Majorana observables: U^\dagger gamma_k U == sum_l O_{kl} gamma_l
        # With U = R_T ... R_1, U^\dagger g_k U = R_1^\dagger ... R_T^\dagger g_k R_T ... R_1 => O_match = G_T ... G_1
        U_full2 = np.eye(cl.matrix_dim, dtype=np.complex128)
        O_match = np.eye(m, dtype=np.float64)
        for _ in range(depth):
            i, j = rng.choice(m, size=2, replace=False)
            theta = float(rng.uniform(-math.pi, math.pi))
            R = cl.rotor(theta, int(i), int(j))
            U_full2 = R @ U_full2
            # R = cos(t/2) I - sin(t/2) g_i g_j => R^\dagger g_i R = cos(t) g_i - sin(t) g_j, R^\dagger g_j R = sin(t) g_i + cos(t) g_j
            G = np.eye(m, dtype=np.float64)
            c, s = math.cos(theta), math.sin(theta)
            G[i, i], G[j, j] = c, c
            G[i, j], G[j, i] = -s, s
            O_match = G @ O_match

        max_obs_err = 0.0
        for k in range(m):
            lhs = U_full2.conj().T @ gens[k] @ U_full2
            rhs = sum(O_match[k, l] * gens[l] for l in range(m))
            max_obs_err = max(max_obs_err, float(np.linalg.norm(lhs - rhs)))
        verification[f"Cl({m})_qubits_{m//2}_matrix_dim_{cl.matrix_dim}"] = {
            "depth": depth,
            "max_heisenberg_operator_err": max_obs_err,
        }

    # Step 3b: Scale polynomial SO(2n) associative parallel scan to n = 32 and n = 64 qubits on GPU!
    # (State-vector dimension 2^64 ~ 1.84e19 is utterly impossible classically.)
    scaling = {}
    for n_qubits in (16, 32, 64):
        d = 2 * n_qubits
        T = 256
        # Build T Givens rotor matrices in SO(2n) on GPU
        mats = torch.eye(d, dtype=torch.float32, device=DEVICE).unsqueeze(0).repeat(T, 1, 1)
        idx_i = rng.integers(0, d - 1, size=T)
        thetas = rng.uniform(-math.pi, math.pi, size=T)
        for t in range(T):
            i = int(idx_i[t])
            j = i + 1
            c, s = math.cos(thetas[t]), math.sin(thetas[t])
            mats[t, i, i] = c
            mats[t, j, j] = c
            mats[t, i, j] = -s
            mats[t, j, i] = s
        mats_b = mats.unsqueeze(0)  # (1, T, 2n, 2n)
        _ = prefix_scan(mats_b, lambda later, earlier: later @ earlier)
        sync()
        t0 = time.perf_counter()
        reps = 10
        for _ in range(reps):
            O_out = prefix_scan(mats_b, lambda later, earlier: later @ earlier)
        sync()
        dt_ms = (time.perf_counter() - t0) / reps * 1000.0
        # Orthogonality check of final SO(2n) matrix
        O_last = O_out[0, -1]
        ortho_err = float((O_last.T @ O_last - torch.eye(d, device=DEVICE)).norm().item())
        scaling[f"n={n_qubits}_qubits_SO({d})_T={T}"] = {
            "hilbert_dim": f"2^{n_qubits}",
            "so_matrix_dim": d,
            "gpu_parallel_scan_ms": round(dt_ms, 3),
            "final_ortho_err": ortho_err,
        }

    return {
        "exact_cross_check_with_das_clifford": verification,
        "polynomial_scaling_beyond_2n_wall": scaling,
        "boundary_note": "Adding non-matchgate (e.g. SWAP or T + CNOT) leaves Spin(2n) and explodes Lie closure from n(2n-1) to 4^n-1.",
    }


# ==============================================================================
# Exp 4: BTEC-style Float-Free Bit-Sliced F_2 Clifford Engine (up to 1024 Qubits!) + Magic Wall
# ==============================================================================
class BitSlicedCliffordTableau:
    """
    Aaronson-Gottesman stabilizer tableau using pure integer/bit-packed uint64 words (0 floating-point ops),
    aligned with BTEC's float-free bit-sliced runtime philosophy.
    Tracks n qubits with 2n stabilizer/destabilizer rows packed into uint64 bit-words.
    """

    def __init__(self, n: int):
        self.n = n
        self.words = (n + 63) // 64
        # Rows 0..n-1: destabilizers; rows n..2n-1: stabilizers
        self.x = np.zeros((2 * n, self.words), dtype=np.uint64)
        self.z = np.zeros((2 * n, self.words), dtype=np.uint64)
        self.r = np.zeros(2 * n, dtype=np.uint8)  # phase bit (0 or 1 -> +1 or -1)
        for i in range(n):
            w, b = i >> 6, np.uint64(1 << (i & 63))
            self.x[i, w] = b          # destabilizer i = X_i
            self.z[n + i, w] = b      # stabilizer i = Z_i

    def h(self, q: int):
        w, mask = q >> 6, np.uint64(1 << (q & 63))
        xq = ((self.x[:, w] & mask) != 0).astype(np.uint8)
        zq = ((self.z[:, w] & mask) != 0).astype(np.uint8)
        self.r ^= (xq & zq)
        # Swap bit q between x and z
        diff = (self.x[:, w] ^ self.z[:, w]) & mask
        self.x[:, w] ^= diff
        self.z[:, w] ^= diff

    def s(self, q: int):
        w, mask = q >> 6, np.uint64(1 << (q & 63))
        xq = ((self.x[:, w] & mask) != 0).astype(np.uint8)
        zq = ((self.z[:, w] & mask) != 0).astype(np.uint8)
        self.r ^= (xq & zq)
        self.z[:, w] ^= (self.x[:, w] & mask)

    def cnot(self, c: int, t: int):
        wc, mc = c >> 6, np.uint64(1 << (c & 63))
        wt, mt = t >> 6, np.uint64(1 << (t & 63))
        xc = ((self.x[:, wc] & mc) != 0).astype(np.uint8)
        zc = ((self.z[:, wc] & mc) != 0).astype(np.uint8)
        xt = ((self.x[:, wt] & mt) != 0).astype(np.uint8)
        zt = ((self.z[:, wt] & mt) != 0).astype(np.uint8)
        self.r ^= xc & zt & (xt ^ zc ^ 1)
        # x_t ^= x_c ; z_c ^= z_t
        self.x[:, wt] ^= (xc.astype(np.uint64) * mt)
        self.z[:, wc] ^= (zt.astype(np.uint64) * mc)

    def z_expectation(self, q: int) -> float:
        """Exact <Z_q> in {-1, 0, +1} without touching any 2^n vector."""
        w, mask = q >> 6, np.uint64(1 << (q & 63))
        # If any stabilizer has X_q = 1, Z_q anticommutes with a stabilizer => <Z_q> = 0
        stab_x = self.x[self.n :, w] & mask
        if np.any(stab_x != 0):
            return 0.0
        # Otherwise Z_q is in the stabilizer group; compute product of stabilizers whose paired destabilizer has X_q = 1
        destab_x = (self.x[: self.n, w] & mask) != 0
        # Multiply selected stabilizers (starting from identity) tracking i-phase mod 4
        acc_x = np.zeros(self.words, dtype=np.uint64)
        acc_z = np.zeros(self.words, dtype=np.uint64)
        phase2 = 0  # tracks power of i mod 4 (even values: 0 -> +1, 2 -> -1)
        for idx in np.flatnonzero(destab_x):
            rx = self.x[self.n + idx]
            rz = self.z[self.n + idx]
            # Pauli product phase contribution sum_j g(x1, z1, x2, z2)
            # Using bit-level formula:
            # +1 when (x1,z1)=(1,0)&(x2,z2)=(1,1) or (0,1)&(1,0) or (1,1)&(0,1)
            # -1 when reversed
            x1, z1, x2, z2 = rx, rz, acc_x, acc_z
            pos = ((x1 & ~z1) & (x2 & z2)) | ((~x1 & z1) & (x2 & ~z2)) | ((x1 & z1) & (~x2 & z2))
            neg = ((x1 & ~z1) & (~x2 & z2)) | ((~x1 & z1) & (x2 & z2)) | ((x1 & z1) & (x2 & ~z2))
            cnt = sum(int(v).bit_count() for v in pos) - sum(int(v).bit_count() for v in neg)
            phase2 = (phase2 + 2 * int(self.r[self.n + idx]) + cnt) % 4
            acc_x ^= rx
            acc_z ^= rz
        return 1.0 if phase2 == 0 else -1.0


def exp4_btec_bitsliced_clifford_and_magic_wall() -> dict:
    # Step 4a: Exact cross-check against full 2^n complex state-vector on n = 10 qubits, 150 random Clifford gates
    rng = np.random.default_rng(123)
    n_chk = 10
    tab = BitSlicedCliffordTableau(n_chk)
    psi = np.zeros(1 << n_chk, dtype=np.complex128)
    psi[0] = 1.0
    H = np.array([[1, 1], [1, -1]], dtype=np.complex128) / math.sqrt(2)
    S = np.diag([1.0, 1j])

    def apply_1q(state, U, q, n):
        s = state.reshape([2] * n)
        s = np.tensordot(U, s, axes=([1], [q]))
        s = np.moveaxis(s, 0, q)
        return s.reshape(-1)

    def apply_cnot(state, c, t, n):
        s = state.reshape([2] * n)
        s = np.moveaxis(s, [c, t], [0, 1])
        s[1] = s[1, [1, 0]]
        s = np.moveaxis(s, [0, 1], [c, t])
        return s.reshape(-1)

    for _ in range(150):
        gtype = int(rng.integers(0, 3))
        if gtype == 0:
            q = int(rng.integers(0, n_chk))
            tab.h(q)
            psi = apply_1q(psi, H, q, n_chk)
        elif gtype == 1:
            q = int(rng.integers(0, n_chk))
            tab.s(q)
            psi = apply_1q(psi, S, q, n_chk)
        else:
            c, t = rng.choice(n_chk, size=2, replace=False)
            tab.cnot(int(c), int(t))
            psi = apply_cnot(psi, int(c), int(t), n_chk)

    # Compare <Z_q> for all 10 qubits
    max_z_err = 0.0
    probs = np.abs(psi) ** 2
    idx_all = np.arange(1 << n_chk)
    for q in range(n_chk):
        bit = (idx_all >> (n_chk - 1 - q)) & 1
        sv_z = float(np.sum(probs * (1 - 2 * bit)))
        tab_z = tab.z_expectation(q)
        max_z_err = max(max_z_err, abs(sv_z - tab_z))

    # Step 4b: Scale float-free bit-sliced Clifford engine to n = 64, 256, 1024 maximally entangled qubits!
    clifford_scaling = {}
    for n in (64, 256, 1024):
        tb = BitSlicedCliffordTableau(n)
        t0 = time.perf_counter()
        # Prepare n-qubit maximally entangled GHZ state: H(0), CNOT(0->1->...->n-1)
        tb.h(0)
        for i in range(n - 1):
            tb.cnot(i, i + 1)
        # Apply 4000 random Clifford gates
        n_gates = 4000
        g_types = rng.integers(0, 3, size=n_gates)
        q1 = rng.integers(0, n, size=n_gates)
        q2 = (q1 + rng.integers(1, n, size=n_gates)) % n
        for k in range(n_gates):
            gt = int(g_types[k])
            if gt == 0:
                tb.h(int(q1[k]))
            elif gt == 1:
                tb.s(int(q1[k]))
            else:
                tb.cnot(int(q1[k]), int(q2[k]))
        dt_ms = (time.perf_counter() - t0) * 1000.0
        mem_kb = (tb.x.nbytes + tb.z.nbytes + tb.r.nbytes) / 1024.0
        clifford_scaling[f"n={n}_qubits"] = {
            "hilbert_dim": f"2^{n}",
            "gates_executed": n + n_gates,
            "wall_time_ms": round(dt_ms, 2),
            "tableau_memory_kb": round(mem_kb, 2),
            "floating_point_ops": 0,
        }

    # Step 4c: Quantify the exact T-gate ("Magic") exponential wall (Bravyi-Gosset stabilizer rank chi ~ 2^{0.396 t})
    magic_wall = {
        "t=10_T_gates_stabilizer_terms": int(round(2 ** (0.396 * 10))),
        "t=50_T_gates_stabilizer_terms": f"{2 ** (0.396 * 50):.2e}",
        "t=100_T_gates_stabilizer_terms": f"{2 ** (0.396 * 100):.2e}",
        "rsa2048_gidney2025_T_gates": "2.6e10 (6.5e9 Toffoli)",
        "rsa2048_stabilizer_rank_log10": round(0.396 * 2.6e10 * math.log10(2), 1),
    }

    return {
        "exact_cross_check_n10_max_Z_err": max_z_err,
        "bitsliced_clifford_scaling": clifford_scaling,
        "non_clifford_T_gate_magic_wall": magic_wall,
    }


# ==============================================================================
# Exp 5: H2Q Rank-R Kronecker / Tensor-Network MPS -> Area-Law Success vs Volume-Law Collapse
# ==============================================================================
class MPSSimulator:
    """1D Mixed-Canonical Matrix Product State simulator with capped bond dimension chi (H2Q fixed_rank=8 -> chi=8)."""

    def __init__(self, n: int, chi_max: int, device=DEVICE):
        self.n = n
        self.chi_max = chi_max
        self.device = device
        # Each tensor A[i] has shape (chi_L, 2, chi_R) in complex64
        self.tensors = []
        for _ in range(n):
            t = torch.zeros((1, 2, 1), dtype=torch.complex64, device=device)
            t[0, 0, 0] = 1.0
            self.tensors.append(t)
        self.center = 0  # orthogonality center

    def _move_center(self, target: int):
        """Move orthogonality center to `target` via QR/LQ sweeps so SVD truncation is globally optimal."""
        while self.center < target:
            i = self.center
            A = self.tensors[i]  # (cL, 2, cR)
            cL, d, cR = A.shape
            Q, R = torch.linalg.qr(A.reshape(cL * d, cR), mode="reduced")
            self.tensors[i] = Q.reshape(cL, d, Q.shape[1])
            self.tensors[i + 1] = torch.einsum("ab,bdr->adr", R, self.tensors[i + 1])
            self.center += 1
        while self.center > target:
            i = self.center
            A = self.tensors[i]  # (cL, 2, cR)
            cL, d, cR = A.shape
            # LQ via QR on transpose
            Q, R = torch.linalg.qr(A.reshape(cL, d * cR).T, mode="reduced")
            # A^T = Q R => A = R^T Q^T
            self.tensors[i] = Q.T.reshape(Q.shape[1], d, cR)
            self.tensors[i - 1] = torch.einsum("ldb,ba->lda", self.tensors[i - 1], R.T)
            self.center -= 1

    def apply_1q(self, U: torch.Tensor, q: int):
        # Single-qubit unitary preserves left/right isometry automatically!
        self.tensors[q] = torch.einsum("pq,lqr->lpr", U, self.tensors[q])

    def apply_2q_adjacent(self, U2: torch.Tensor, q: int):
        """Apply 2-qubit gate U2 (4,4) on qubits (q, q+1), moving orthogonality center first for optimal SVD truncation."""
        self._move_center(q)
        A = self.tensors[q]      # (cL, 2, cM)
        B = self.tensors[q + 1]  # (cM, 2, cR)
        cL, _, _ = A.shape
        _, _, cR = B.shape
        theta = torch.einsum("lpm,mqr->lpqr", A, B)
        U4 = U2.reshape(2, 2, 2, 2)
        theta = torch.einsum("abpq,lpqr->labr", U4, theta).reshape(cL * 2, 2 * cR)
        u, s, vh = torch.linalg.svd(theta, full_matrices=False)
        k = min(self.chi_max, s.shape[0])
        u = u[:, :k]
        s = s[:k]
        vh = vh[:k, :]
        # Now safe to renormalize because the entire MPS norm sits in singular values `s` at the orthogonality center!
        s_norm = torch.linalg.norm(s)
        if s_norm > 0:
            s = s / s_norm
        self.tensors[q] = u.reshape(cL, 2, k)
        self.tensors[q + 1] = (s[:, None].to(vh.dtype) * vh).reshape(k, 2, cR)
        self.center = q + 1

    def to_statevector(self) -> torch.Tensor:
        v = self.tensors[0]  # (1, 2, cR)
        for i in range(1, self.n):
            v = torch.einsum("...m,mqr->...qr", v, self.tensors[i])
        v = v.reshape(-1)
        return v / torch.linalg.norm(v)


def apply_sv_1q_t(psi: torch.Tensor, U: torch.Tensor, q: int, n: int) -> torch.Tensor:
    s = psi.reshape([2] * n)
    s = torch.tensordot(U, s, dims=([1], [q]))
    s = torch.movedim(s, 0, q)
    return s.reshape(-1)


def apply_sv_2q_adj_t(psi: torch.Tensor, U2: torch.Tensor, q: int, n: int) -> torch.Tensor:
    s = psi.reshape([2] * n)
    U4 = U2.reshape(2, 2, 2, 2)
    s = torch.tensordot(U4, s, dims=([2, 3], [q, q + 1]))
    s = torch.movedim(s, (0, 1), (q, q + 1))
    return s.reshape(-1)


def half_chain_entropy_bits(psi: torch.Tensor, n: int) -> float:
    mat = psi.reshape(1 << (n // 2), 1 << (n - n // 2))
    s = torch.linalg.svdvals(mat).double()
    p = s * s
    p = p[p > 1e-15]
    return float(-(p * torch.log2(p)).sum().item())


def exp5_h2q_rank_r_mps_phase_transition() -> dict:
    H = torch.tensor([[1, 1], [1, -1]], dtype=torch.complex64, device=DEVICE) / math.sqrt(2)
    T_g = torch.diag(torch.tensor([1.0, np.exp(1j * math.pi / 4)], dtype=torch.complex64, device=DEVICE))
    CNOT = torch.tensor(
        [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 0, 1], [0, 0, 1, 0]], dtype=torch.complex64, device=DEVICE
    )

    # Case A: n = 20-qubit GHZ (Area-law S = 1 bit) with chi = 2 (below H2Q Rank-8)
    n_ghz = 20
    t0 = time.perf_counter()
    mps_ghz = MPSSimulator(n_ghz, chi_max=2)
    mps_ghz.apply_1q(H, 0)
    for i in range(n_ghz - 1):
        mps_ghz.apply_2q_adjacent(CNOT, i)
    sync()
    ghz_ms = (time.perf_counter() - t0) * 1000.0
    psi_ghz = mps_ghz.to_statevector()
    ghz_fid = float(abs((psi_ghz[0] + psi_ghz[-1]) / math.sqrt(2)) ** 2)
    ghz_mps_params = sum(t.numel() for t in mps_ghz.tensors)
    ghz_sv_params = 1 << n_ghz

    # Case B: Deep Universal Brick-Wall Clifford+T Circuit on n = 12 qubits (Volume-Law Entanglement!)
    # Compare exact statevector vs MPS with chi = 4, 8 (H2Q Rank-8!), 16, 32, 64 across depth d = 2, 4, 6, 8, 12, 16
    n = 12
    rng = np.random.default_rng(20261204)
    depths = [2, 4, 6, 8, 12, 16]
    max_d = max(depths)
    # Pre-generate random single-qubit SU(2) layers + alternating CNOT brick-wall layers (universal!)
    layer_1q = []
    for _ in range(max_d):
        qs = qb.haar_su2(n, rng)
        Us = [torch.as_tensor(qb.su2(q), dtype=torch.complex64, device=DEVICE) for q in qs]
        layer_1q.append(Us)

    chis = [4, 8, 16, 32, 64]
    psi_exact = torch.zeros(1 << n, dtype=torch.complex64, device=DEVICE)
    psi_exact[0] = 1.0
    mps_models = {chi: MPSSimulator(n, chi_max=chi) for chi in chis}

    depth_rows = []
    for d in range(1, max_d + 1):
        # Single-qubit layer + T gates
        for q in range(n):
            U = layer_1q[d - 1][q]
            psi_exact = apply_sv_1q_t(psi_exact, U, q, n)
            for m in mps_models.values():
                m.apply_1q(U, q)
        # Brick-wall entangling CNOT layer
        start = 0 if (d % 2 == 1) else 1
        for q in range(start, n - 1, 2):
            psi_exact = apply_sv_2q_adj_t(psi_exact, CNOT, q, n)
            for m in mps_models.values():
                m.apply_2q_adjacent(CNOT, q)
        if d in depths:
            S_half = half_chain_entropy_bits(psi_exact, n)
            row = {
                "depth": d,
                "exact_half_cut_entropy_ebits": round(S_half, 4),
                "min_chi_needed_2_pow_S": round(2.0 ** S_half, 2),
                "fidelity_by_chi": {},
            }
            for chi, m in mps_models.items():
                v = m.to_statevector()
                fid = float(abs(torch.vdot(psi_exact, v)) ** 2)
                row["fidelity_by_chi"][f"chi={chi}"] = round(fid, 6)
            depth_rows.append(row)

    # Also return the final deep universal state for Exp 6's Donoho-Stark spectral audit
    return {
        "area_law_ghz_n20": {
            "qubits": n_ghz,
            "chi_max": 2,
            "fidelity": round(ghz_fid, 6),
            "runtime_ms": round(ghz_ms, 2),
            "mps_complex_params": ghz_mps_params,
            "statevector_complex_params": ghz_sv_params,
            "compression_ratio": round(ghz_sv_params / ghz_mps_params, 1),
        },
        "volume_law_brickwall_n12": {
            "qubits": n,
            "h2q_fixed_rank_chi": 8,
            "h2q_max_representable_ebits_log2_8": 3.0,
            "by_depth": depth_rows,
        },
        "_deep_psi_n12": psi_exact,
    }


# ==============================================================================
# Exp 6: DAS Donoho-Stark Spectral Uncertainty Audit + RTX 4070 Ti SUPER Scaling Walls
# ==============================================================================
def fwht_unitary(v: np.ndarray) -> np.ndarray:
    """Fast Walsh-Hadamard Transform (unitary, H^{\otimes n}) in O(n 2^n)."""
    a = v.astype(np.complex128).copy()
    n = a.shape[0]
    h = 1
    while h < n:
        a = a.reshape(-1, 2, h)
        x = a[:, 0, :].copy()
        y = a[:, 1, :].copy()
        a[:, 0, :] = x + y
        a[:, 1, :] = x - y
        a = a.reshape(-1)
        h *= 2
    return a / math.sqrt(n)


def spectral_profile(psi_np: np.ndarray) -> dict:
    p_z = np.abs(psi_np) ** 2
    psi_x = fwht_unitary(psi_np)
    p_x = np.abs(psi_x) ** 2
    # Effective support (Inverse Participation Ratio: 1 / sum(p^2)) and Shannon entropy
    ipr_z = float(1.0 / np.sum(p_z ** 2))
    ipr_x = float(1.0 / np.sum(p_x ** 2))
    hz = float(-np.sum(p_z[p_z > 1e-15] * np.log2(p_z[p_z > 1e-15])))
    hx = float(-np.sum(p_x[p_x > 1e-15] * np.log2(p_x[p_x > 1e-15])))
    # Minimum k terms to capture 99% probability mass in Z basis and Walsh-Hadamard (X) basis
    k99_z = int(np.searchsorted(np.cumsum(np.sort(p_z)[::-1]), 0.99) + 1)
    k99_x = int(np.searchsorted(np.cumsum(np.sort(p_x)[::-1]), 0.99) + 1)
    return {
        "effective_support_Z": round(ipr_z, 2),
        "effective_support_Walsh_X": round(ipr_x, 2),
        "donoho_stark_product_IPR": round(ipr_z * ipr_x, 1),
        "entropy_Z_bits": round(hz, 3),
        "entropy_Walsh_X_bits": round(hx, 3),
        "k_terms_for_99pct_Z": k99_z,
        "k_terms_for_99pct_Walsh_X": k99_x,
    }


def exp6_das_uncertainty_and_gpu_scaling_walls(deep_psi_n12: torch.Tensor) -> dict:
    n = 12
    dim = 1 << n  # 4096
    # 1. Computational basis state |0...0> (Donoho-Stark tight equality: 1 * 4096 = 4096)
    psi_zero = np.zeros(dim, dtype=np.complex128)
    psi_zero[0] = 1.0
    # 2. GHZ state (|0...0> + |1...1>)/sqrt(2)
    psi_ghz = np.zeros(dim, dtype=np.complex128)
    psi_ghz[0] = 1.0 / math.sqrt(2)
    psi_ghz[-1] = 1.0 / math.sqrt(2)
    # 3. Deep universal brick-wall circuit from Exp 5 (depth 16)
    psi_deep = deep_psi_n12.detach().cpu().numpy().astype(np.complex128)

    uncertainty_audit = {
        "n_qubits": n,
        "hilbert_dim_2n": dim,
        "product_state_0": spectral_profile(psi_zero),
        "ghz_state": spectral_profile(psi_ghz),
        "deep_universal_circuit_d16": spectral_profile(psi_deep),
    }

    # Exact HyperSSM dense operator scan M_{2^n}(C) timing on RTX 4070 Ti SUPER (T=64 steps, batch=1)
    # Shows the O(8^n) matrix-multiplication wall of Proposition 1 / SM S8!
    hyperssm_op_wall = {}
    T_scan = 64
    for nq in (1, 2, 4, 6, 7, 8, 9, 10, 11):
        d = 1 << nq
        mem_mb = (T_scan * d * d * 8) / (1024 ** 2)
        try:
            A = torch.randn(1, T_scan, d, d, dtype=torch.complex64, device=DEVICE) / math.sqrt(d)
            _ = prefix_scan(A, lambda later, earlier: later @ earlier)
            sync()
            t0 = time.perf_counter()
            reps = 5 if nq <= 8 else (2 if nq <= 9 else 1)
            for _ in range(reps):
                _ = prefix_scan(A, lambda later, earlier: later @ earlier)
            sync()
            dt_ms = (time.perf_counter() - t0) / reps * 1000.0
            hyperssm_op_wall[f"n={nq}_M_{d}(C)"] = {
                "matrix_dim": d,
                "scan_T64_ms": round(dt_ms, 3),
                "sequence_tensor_mb": round(mem_mb, 3),
            }
        except RuntimeError as e:
            hyperssm_op_wall[f"n={nq}_M_{d}(C)"] = {
                "matrix_dim": d,
                "sequence_tensor_mb": round(mem_mb, 3),
                "error": str(e)[:120],
            }
        finally:
            if "A" in locals():
                del A
            if DEVICE.type == "cuda":
                torch.cuda.empty_cache()

    # Exact GPU state-vector single-gate scaling up to n=26 qubits on RTX 4070 Ti SUPER (16 GB VRAM)
    sv_wall = {}
    H = torch.tensor([[1, 1], [1, -1]], dtype=torch.complex64, device=DEVICE) / math.sqrt(2)
    for nq in (12, 16, 20, 24, 26):
        dim_sv = 1 << nq
        mem_mb = (dim_sv * 8) / (1024 ** 2)  # complex64 = 8 bytes
        try:
            psi = torch.zeros(dim_sv, dtype=torch.complex64, device=DEVICE)
            psi[0] = 1.0
            # Apply 10 Hadamard gates across different qubits (in-place pair kernel via view)
            def apply_h_layer(v):
                for q in range(min(10, nq)):
                    s = v.view(-1, 2, 1 << q)
                    a = s[:, 0, :].clone()
                    b = s[:, 1, :].clone()
                    s[:, 0, :] = (a + b) * (1.0 / math.sqrt(2))
                    s[:, 1, :] = (a - b) * (1.0 / math.sqrt(2))
                return v

            psi = apply_h_layer(psi)
            sync()
            t0 = time.perf_counter()
            reps = 3
            for _ in range(reps):
                psi = apply_h_layer(psi)
            sync()
            dt_ms = (time.perf_counter() - t0) / reps * 1000.0
            sv_wall[f"n={nq}_qubits"] = {
                "amplitudes": dim_sv,
                "state_vram_mb": round(mem_mb, 2),
                "10_gates_ms": round(dt_ms, 2),
            }
        except RuntimeError as e:
            sv_wall[f"n={nq}_qubits"] = {"error": str(e)[:120]}
        finally:
            if "psi" in locals():
                del psi
            if DEVICE.type == "cuda":
                torch.cuda.empty_cache()

    vram_gb = (
        round(torch.cuda.get_device_properties(0).total_memory / (1024 ** 3), 2)
        if DEVICE.type == "cuda"
        else 0.0
    )
    return {
        "gpu_name": torch.cuda.get_device_name(0) if DEVICE.type == "cuda" else "CPU",
        "gpu_vram_gb": vram_gb,
        "max_complex64_statevector_qubits_in_vram": int(math.floor(math.log2(max(vram_gb, 1.0) * (1024 ** 3) / 8))),
        "das_donoho_stark_uncertainty_audit": uncertainty_audit,
        "hyperssm_dense_operator_scan_O8n_wall": hyperssm_op_wall,
        "gpu_statevector_O2n_wall": sv_wall,
    }


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    print(f"Running quantum barrier verification on {DEVICE} ({torch.cuda.get_device_name(0) if DEVICE.type == 'cuda' else 'CPU'})...")

    res = {}
    print("[1/6] Exp 1: hyperworld/qubit + CUDA fused quaternion scan & SU(2)^N width no-go...")
    res["exp1_quaternion_1q_and_width_nogo"] = exp1_quaternion_single_qubit_and_width_nogo()

    print("[2/6] Exp 2: hyperworld/octonion 8x8 SO(8) scan -> exact 2-qubit entanglement U(4) -> SO(8)...")
    res["exp2_so8_octonion_2q_entanglement"] = exp2_so8_octonion_scan_two_qubit()

    print("[3/6] Exp 3: das_agi/clifford Spin(2n)->SO(2n) exact polynomial Matchgate simulation up to 64 qubits...")
    res["exp3_clifford_matchgate_poly"] = exp3_clifford_matchgate_polynomial_sim()

    print("[4/6] Exp 4: BTEC float-free bit-sliced F_2 Clifford tableau up to 1024 qubits + T-gate magic wall...")
    res["exp4_btec_bitsliced_clifford_1024q"] = exp4_btec_bitsliced_clifford_and_magic_wall()

    print("[5/6] Exp 5: H2Q Rank-R Kronecker / MPS area-law success vs volume-law entanglement collapse...")
    e5 = exp5_h2q_rank_r_mps_phase_transition()
    deep_psi = e5.pop("_deep_psi_n12")
    res["exp5_h2q_rank_r_mps_phase_transition"] = e5

    print("[6/6] Exp 6: DAS Donoho-Stark spectral uncertainty + RTX 4070 Ti SUPER O(8^n) & O(2^n) scaling walls...")
    res["exp6_das_uncertainty_and_gpu_walls"] = exp6_das_uncertainty_and_gpu_scaling_walls(deep_psi)

    OUT_JSON.write_text(json.dumps(res, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"\nSaved complete verification JSON to {OUT_JSON}")
    print(json.dumps(res, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
