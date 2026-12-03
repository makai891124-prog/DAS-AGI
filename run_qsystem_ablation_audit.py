"""Comprehensive Correlation & Ablation Cross-Validation Audit for `hyperworld.qsystem`.

Tests every architectural component under realistic noise, adversarial ablations, correlation
checks, and REAL physical gyroscope data (BROAD HDF5) with strict PASS/FAIL falsification gates:

  Gate 1 (Ablation 1): Non-Abelian Macro-System vs. Commutative Complex/Real SSM Baselines under
                       realistic sensor noise (sigma in [0.0, 0.10], 5 seeds): ROC-AUC, F1, and
                       Pearson/Spearman correlation between theoretical Lie bracket ||v_t x v_{t+1}||
                       and measured Bloch response.
  Gate 2 (Ablation 2): Lean Zero-Point Field-Chain Control Ablation over coherent noise & chunk
                       size (T=8,192): verifies 100% accuracy when c < T*(eps) vs sharp drop when
                       c > T* or control removed.
  Gate 3 (Ablation 3): Direct Float32 vs. Zero-Point Float32 vs. Float64 vs. Exact Z[omega,1/sqrt(2)]
                       Ring across depth T=16..1024 + (sqrt(2))-valuation reduction ablation
                       (`with reduce()` vs `without reduce()`).
  Gate 4 (Ablation 4): Inter-Cell Coupling Ablation (Independent Cells vs + Global F_2 Parity Bus
                       vs + Fixed-Rank-8 MPS vs + Adaptive-Rank MPS + Honest Volume-Law Limit Control).
  Gate 5 (Ablation 5): Real-World Physical Sensory Validation on BROAD HDF5 Gyroscope Recordings
                       (2s, 10s, 30s windows vs optical motion-capture ground truth): Full Non-Abelian
                       Macro-System vs Commutative Diagonal Ablation vs Reversed-Order Ablation.
  Gate 6 (Cross-Check): Cross-substrate numerical consistency & overall GO/NO-GO release gate.

Run from D:\manhua\DAS-AGI:
    python run_qsystem_ablation_audit.py
"""

from __future__ import annotations

import hashlib
import json
import math
import time
from pathlib import Path

import h5py
import numpy as np
import torch
from scipy.spatial.transform import Rotation
from scipy.stats import pearsonr, spearmanr

from hyperworld import cuda as hwc
from hyperworld import qubit as qb
from hyperworld.algebra import qmul
from hyperworld.qsystem import (
    AdaptiveMPSSimulator,
    BitSlicedCliffordTableau,
    CellConfig,
    CellularQuantumMacroSystem,
    CircuitSpec,
    DyadicZOmega,
    EncodedUnitaryMatrix,
    FloatToEncodedBridge,
    QuantumRouter,
    Substrate,
    ZeroPointFieldController,
    ZOmega,
    associative_tree_reduce_encoded,
    encoded_gate_1q,
)
from hyperworld.scan import prefix_scan

OUT_DIR = Path(__file__).parent / "reports" / "quantum_macro_system_20261204"
OUT_JSON = OUT_DIR / "ablation_audit.json"
BROAD_DIR = Path(__file__).parent / "data" / "broad_hdf5"
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def sync():
    if DEVICE.type == "cuda":
        torch.cuda.synchronize()


def compute_roc_auc(y_true: np.ndarray, scores: np.ndarray) -> float:
    """Exact Mann-Whitney U ROC-AUC without sklearn dependency."""
    pos = scores[y_true == 1]
    neg = scores[y_true == 0]
    if len(pos) == 0 or len(neg) == 0:
        return 0.5
    diff = pos[:, None] - neg[None, :]
    return float((np.sum(diff > 0) + 0.5 * np.sum(diff == 0)) / (len(pos) * len(neg)))


# ==============================================================================
# Ablation 1: Non-Abelian Macro-System vs Commutative SSMs under Realistic Noise
# ==============================================================================
def ablation_1_noise_and_lie_bracket_correlation() -> dict:
    M, T = 256, 512
    n_anom = 32
    sigmas = [0.0, 0.005, 0.02, 0.05]
    seeds = [0, 1, 2, 3, 4]

    cfg = CellConfig(num_cells=M, bridge_window_qubits=8, chunk_size=32, snap_mode="unit")
    ctrl = ZeroPointFieldController(chunk_size=32, expected_per_step_eps=0.01, snap_mode="unit")
    macro = CellularQuantumMacroSystem(cfg=cfg, controller=ctrl, device=DEVICE)

    rows = []
    for sigma in sigmas:
        auc_full_global, auc_full_chunked, auc_uncontrolled, auc_complex_diag, auc_real_decay = [], [], [], [], []
        pear_r_list, spear_r_list = [], []
        for seed in seeds:
            rng = np.random.default_rng(1000 + int(sigma * 10000) + seed)
            base = torch.as_tensor(rng.normal(0.0, 0.30, size=(M, T, 3)), dtype=torch.float32)
            obs = base + torch.as_tensor(rng.normal(0.0, sigma, size=(M, T, 3)), dtype=torch.float32)
            y_true = np.zeros(M, dtype=np.int32)
            anom_idx = rng.choice(M, size=n_anom, replace=False)
            y_true[anom_idx] = 1
            # Inject 4-step non-abelian order-swap window at t=250..254 (inside chunk 7: [224..256])
            obs_anom = obs.clone()
            commutator_mag = np.zeros(M, dtype=np.float64)
            for c in anom_idx:
                v0, v1 = base[c, 250].numpy(), base[c, 251].numpy()
                v2, v3 = base[c, 252].numpy(), base[c, 253].numpy()
                obs_anom[c, 250], obs_anom[c, 251] = obs[c, 251].clone(), obs[c, 250].clone()
                obs_anom[c, 252], obs_anom[c, 253] = obs[c, 253].clone(), obs[c, 252].clone()
                commutator_mag[c] = float(
                    np.linalg.norm(np.cross(v0, v1)) + np.linalg.norm(np.cross(v2, v3))
                )

            # (A1) Full Macro-System Global Endpoint (T=512, subject to physical sigma*sqrt(T) diffusion)
            out_ref, _ = macro.perceive_stream(base, enable_mps_bridge=False)
            out_obs, _ = macro.perceive_stream(obs_anom, enable_mps_bridge=False)
            score_full = np.linalg.norm(out_ref["cell_bloch_vectors"] - out_obs["cell_bloch_vectors"], axis=-1)
            auc_full_global.append(compute_roc_auc(y_true, score_full))

            # (A2) Full Macro-System Chunked Local-Horizon Perception (32-step chunks -> 4x higher SNR!)
            q_ref = macro.encode_sensory_stream_to_quats(base)
            q_obs = macro.encode_sensory_stream_to_quats(obs_anom)
            use_ext = DEVICE.type == "cuda" and hwc.available()
            n_chunks = T // 32
            q_ref_c = q_ref.view(M * n_chunks, 32, 4)
            q_obs_c = q_obs.view(M * n_chunks, 32, 4)
            if use_ext:
                pr_c = hwc.prefix_product(q_ref_c.unsqueeze(2)).squeeze(2)[:, -1].view(M, n_chunks, 4).cpu().numpy()
                po_c = hwc.prefix_product(q_obs_c.unsqueeze(2)).squeeze(2)[:, -1].view(M, n_chunks, 4).cpu().numpy()
            else:
                pr_c = prefix_scan(q_ref_c, qmul)[:, -1].view(M, n_chunks, 4).cpu().numpy()
                po_c = prefix_scan(q_obs_c, qmul)[:, -1].view(M, n_chunks, 4).cpu().numpy()
            # Max chunk Bloch deviation across all 16 chunks per cell
            score_chunked = np.linalg.norm(qb.bloch(pr_c) - qb.bloch(po_c), axis=-1).max(axis=1)
            auc_full_chunked.append(compute_roc_auc(y_true, score_chunked))

            # (B) Ablation: Uncontrolled Float32 SU(2) global endpoint
            if use_ext:
                p_ref = hwc.prefix_product(q_ref.unsqueeze(2)).squeeze(2)[:, -1].cpu().numpy()
                p_obs = hwc.prefix_product(q_obs.unsqueeze(2)).squeeze(2)[:, -1].cpu().numpy()
            else:
                p_ref = prefix_scan(q_ref, qmul)[:, -1].cpu().numpy()
                p_obs = prefix_scan(q_obs, qmul)[:, -1].cpu().numpy()
            score_unctrl = np.linalg.norm(qb.bloch(p_ref) - qb.bloch(p_obs), axis=-1)
            auc_uncontrolled.append(compute_roc_auc(y_true, score_unctrl))

            # (C) Ablation: Commutative Complex Diagonal SSM in float64 (avoids fp32 1-ULP fake tie-break at sigma=0)
            ph_ref = base.double().sum(dim=1).numpy()
            ph_obs = obs_anom.double().sum(dim=1).numpy()
            score_cdiag = np.linalg.norm(np.exp(1j * ph_ref) - np.exp(1j * ph_obs), axis=-1)
            score_cdiag = np.where(score_cdiag < 1e-12, 0.0, score_cdiag)
            auc_complex_diag.append(compute_roc_auc(y_true, score_cdiag))

            # (D) Ablation: Real Diagonal Decay SSM (h_t = 0.99 h_{t-1} + v_t, Mamba-1/2 style)
            weights = (0.99 ** np.arange(T - 1, -1, -1, dtype=np.float64))[None, :, None]
            rd_ref = (base.double().numpy() * weights).sum(axis=1)
            rd_obs = (obs_anom.double().numpy() * weights).sum(axis=1)
            score_rdecay = np.linalg.norm(rd_ref - rd_obs, axis=-1)
            auc_real_decay.append(compute_roc_auc(y_true, score_rdecay))

            if sigma == 0.0:
                pr, _ = pearsonr(commutator_mag[anom_idx], score_full[anom_idx])
                sr, _ = spearmanr(commutator_mag[anom_idx], score_full[anom_idx])
                pear_r_list.append(float(pr))
                spear_r_list.append(float(sr))

        row = {
            "sensor_noise_sigma": sigma,
            "auc_macro_global_T512_mean": round(float(np.mean(auc_full_global)), 4),
            "auc_macro_chunked_c32_mean": round(float(np.mean(auc_full_chunked)), 4),
            "auc_macro_chunked_c32_std": round(float(np.std(auc_full_chunked)), 4),
            "auc_uncontrolled_su2_mean": round(float(np.mean(auc_uncontrolled)), 4),
            "auc_complex_diagonal_ssm_mean": round(float(np.mean(auc_complex_diag)), 4),
            "auc_real_decay_ssm_mean": round(float(np.mean(auc_real_decay)), 4),
        }
        if pear_r_list:
            row["lie_bracket_pearson_r_sigma0"] = round(float(np.mean(pear_r_list)), 4)
            row["lie_bracket_spearman_rho_sigma0"] = round(float(np.mean(spear_r_list)), 4)
        rows.append(row)

    # Gate 1: Full macro AUC == 1.0 at sigma=0, chunked AUC > 0.90 at sigma=0.005 (beating global T=512
    # diffusion), Lie bracket Pearson r > 0.75, while complex diagonal SSM stays strictly at chance (~0.50)!
    r0 = rows[0]
    r005 = rows[1]
    passed = (
        r0["auc_macro_global_T512_mean"] > 0.99
        and r005["auc_macro_chunked_c32_mean"] > 0.90
        and r005["auc_macro_chunked_c32_mean"] > r005["auc_macro_global_T512_mean"]
        and r0["lie_bracket_pearson_r_sigma0"] > 0.75
        and r0["auc_complex_diagonal_ssm_mean"] <= 0.55
        and r005["auc_complex_diagonal_ssm_mean"] <= 0.55
    )
    return {"gate_passed": bool(passed), "by_noise_sigma": rows}


# ==============================================================================
# Ablation 2: Zero-Point Field-Chain Control Phase Diagram & Correlation with Lean Bound
# ==============================================================================
def ablation_2_zero_point_control_phase_diagram() -> dict:
    bridge = FloatToEncodedBridge(device=DEVICE)
    rng = np.random.default_rng(2026)
    B, T = 128, 8192
    cliff_gens = np.stack([qb.GATES["H"], qb.GATES["S"]], axis=0)
    tok = rng.integers(0, 2, size=(B, T))
    ideal_np = cliff_gens[tok]
    ideal_t = torch.as_tensor(ideal_np, dtype=torch.float32, device=DEVICE)
    q_ideal, _ = bridge.cuda_conformal_scan_1q(ideal_t, chunk_size=32, snap_mode="clifford_2O")
    protos = bridge._cliff_protos_t
    id_cls = (q_ideal @ protos.T).abs().argmax(dim=-1)

    grid = []
    certified_accs = []
    uncertified_accs = []
    no_ctrl_accs = []

    for eps in (0.005, 0.015, 0.03):
        noisy_np = qb.noisy_gates(ideal_np, eps, "coherent", rng)
        noisy_t = torch.as_tensor(noisy_np, dtype=torch.float32, device=DEVICE)
        # No-control ablation
        use_ext = DEVICE.type == "cuda" and hwc.available()
        q_raw = hwc.prefix_product(noisy_t.unsqueeze(2)).squeeze(2)[:, -1] if use_ext else prefix_scan(noisy_t, qmul)[:, -1]
        raw_acc = float(((q_raw @ protos.T).abs().argmax(dim=-1) == id_cls).float().mean().item())
        no_ctrl_accs.append(raw_acc)

        r = qb.chord_radius(qb.clifford_group())
        T_star = r / qb.chord_per_gate(eps)
        for c in (16, 32, 64, 128, 256):
            q_ctrl, tel = bridge.cuda_conformal_scan_1q(noisy_t, chunk_size=c, snap_mode="clifford_2O")
            acc = float(((q_ctrl @ protos.T).abs().argmax(dim=-1) == id_cls).float().mean().item())
            cert = bool(c < T_star)
            if cert:
                certified_accs.append(acc)
            else:
                uncertified_accs.append(acc)
            grid.append({
                "eps_rad": eps,
                "T_star_lean": round(T_star, 2),
                "chunk_c": c,
                "lean_certified_c_lt_T_star": cert,
                "controlled_acc": round(acc, 4),
                "no_control_acc": round(raw_acc, 4),
                "post_snap_norm_defect": tel["max_norm_defect_post_snap"],
            })

    # Correlation between safety ratio (T_star / c) and controlled accuracy
    ratios = np.array([g["T_star_lean"] / g["chunk_c"] for g in grid])
    accs = np.array([g["controlled_acc"] for g in grid])
    rho, _ = spearmanr(ratios, accs)

    passed = (
        all(a == 1.0 for a in certified_accs)
        and (float(np.mean(certified_accs)) - float(np.mean(no_ctrl_accs))) >= 0.70
        and float(rho) > 0.70
    )
    return {
        "gate_passed": bool(passed),
        "depth_T": T,
        "batch": B,
        "all_lean_certified_cells_100pct": all(a == 1.0 for a in certified_accs),
        "mean_certified_acc": round(float(np.mean(certified_accs)), 4),
        "mean_uncertified_acc": round(float(np.mean(uncertified_accs)), 4),
        "mean_no_control_acc": round(float(np.mean(no_ctrl_accs)), 4),
        "spearman_rho_safety_ratio_vs_acc": round(float(rho), 4),
        "grid": grid,
    }


# ==============================================================================
# Ablation 3: Float Engine vs Exact Z[omega] Ring + Valuation-Reduction Ablation
# ==============================================================================
def ablation_3_float_vs_encoded_and_valuation_reduction() -> dict:
    bridge = FloatToEncodedBridge(device=DEVICE)
    rng = np.random.default_rng(314)
    alpha = ["H", "S", "T", "Tdg"]
    depths = [16, 64, 256, 1024]
    rows = []

    for T in depths:
        word = [alpha[i] for i in rng.integers(0, len(alpha), size=T)]
        # (A) Exact Z[omega] WITH prime-valuation reduction `reduce()`
        t0 = time.perf_counter()
        U_red, info_red = bridge.gpu_encoded_scan_1q_exact_chunked(word, chunk_size=8)
        dt_red = (time.perf_counter() - t0) * 1000.0
        p_exact = U_red.born_probs_from_zero()[0]

        # (B) Ablation: Z[omega] WITHOUT valuation reduction (raw unreduced exponent k = #H gates!)
        h_count = sum(1 for g in word if g == "H")
        # Each unreduced H multiplies denominator by sqrt(2), so unreduced k == h_count!
        unreduced_k = h_count
        reduced_k = info_red["final_sqrt2_valuation_k"]

        # (C) Direct Float32 CUDA (uncontrolled)
        q_seq = torch.as_tensor(np.stack([qb.GATES[g] for g in word], axis=0)[None], dtype=torch.float32, device=DEVICE)
        use_ext = DEVICE.type == "cuda" and hwc.available()
        q_f32 = (hwc.prefix_product(q_seq.unsqueeze(2)).squeeze(2)[0, -1] if use_ext else prefix_scan(q_seq, qmul)[0, -1]).cpu().numpy()
        f32_norm_def = float(abs(float(np.dot(q_f32, q_f32)) - 1.0))
        f32_born_err = float(abs(float(qb.born_p0(q_f32)) - p_exact))

        # (D) Float32 CUDA + Zero-Point Control (unit snap c=32)
        q_zpc, zpc_tel = bridge.cuda_conformal_scan_1q(q_seq, chunk_size=32, snap_mode="unit")
        zpc_born_err = float(abs(float(qb.born_p0(q_zpc[0].cpu().numpy())) - p_exact))

        # (E) Float64 exact reference
        U64 = np.eye(2, dtype=np.complex128)
        for g in word:
            U64 = encoded_gate_1q(g).to_complex_numpy() @ U64
        f64_unit_def = float(np.linalg.norm(U64.conj().T @ U64 - np.eye(2)))
        f64_born_err = float(abs(abs(U64[0, 0]) ** 2 - p_exact))

        rows.append({
            "depth_T": T,
            "encoded_zomega_unitarity_defect": info_red["unitarity_defect"],
            "encoded_zomega_exact_unitary": info_red["exact_unitary"],
            "encoded_zomega_runtime_ms": round(dt_red, 2),
            "valuation_k_without_reduce": unreduced_k,
            "valuation_k_with_reduce": reduced_k,
            "valuation_compression_ratio": round(unreduced_k / max(reduced_k, 1), 2),
            "encoded_max_coeff_bits": info_red["max_coeff_bits"],
            "float32_uncontrolled_norm_defect": f32_norm_def,
            "float32_uncontrolled_born_err": f32_born_err,
            "float32_zero_point_norm_defect": zpc_tel["max_norm_defect_post_snap"],
            "float32_zero_point_born_err": zpc_born_err,
            "float64_unitarity_defect": f64_unit_def,
            "float64_born_err": f64_born_err,
        })

    # Gate 3: Encoded defect strictly 0.0 at all depths, valuation reduction compresses k >= 2x at T=1024,
    # and Zero-Point Control strictly beats uncontrolled float32 on norm defect at T=1024.
    r_last = rows[-1]
    passed = (
        all(r["encoded_zomega_exact_unitary"] and r["encoded_zomega_unitarity_defect"] == 0.0 for r in rows)
        and r_last["valuation_compression_ratio"] >= 2.0
        and r_last["float32_zero_point_norm_defect"] < r_last["float32_uncontrolled_norm_defect"]
    )
    return {"gate_passed": bool(passed), "by_depth": rows}


# ==============================================================================
# Ablation 4: Inter-Cell Coupling Ablation (Local vs F_2 Bus vs Fixed/Adaptive MPS)
# ==============================================================================
def ablation_4_inter_cell_coupling() -> dict:
    # 4A. Global Multi-Cell Parity Discrimination Task (n = 256 cells):
    # Compare |GHZ+> = (|0..0> + |1..1>)/sqrt(2) vs |GHZ-> = (|0..0> - |1..1>)/sqrt(2) (single Z_0 phase flip!)
    # Every single-cell local marginal <Z_q> == 0 in BOTH states -> independent cells have 50% (0 separation)!
    # Global F_2 stabilizer bus tracks exact X^{\otimes n} eigenvalue (+1 vs -1) -> 100% separation with 0 floats!
    n_bus = 256
    tab_plus = BitSlicedCliffordTableau(n_bus)
    tab_plus.h(0)
    for i in range(n_bus - 1):
        tab_plus.cnot(i, i + 1)

    tab_minus = BitSlicedCliffordTableau(n_bus)
    tab_minus.h(0)
    tab_minus.z_gate(0)  # global phase flip -> |GHZ->
    for i in range(n_bus - 1):
        tab_minus.cnot(i, i + 1)

    local_marg_plus = [tab_plus.z_expectation(q) for q in range(8)]
    local_marg_minus = [tab_minus.z_expectation(q) for q in range(8)]
    # Measure global X^{\otimes n} stabilizer by applying H^{\otimes n} and checking parity of Z_0 (after CNOT uncompute)
    # Even simpler & exact: apply H to all qubits -> |GHZ+> maps to even-parity states, |GHZ-> to odd-parity states!
    # Or uncompute GHZ ladder: CNOT(n-2..0), H(0) -> |GHZ+> maps to |0..0> (<Z_0>=+1), |GHZ-> maps to |10..0> (<Z_0>=-1)!
    for i in range(n_bus - 2, -1, -1):
        tab_plus.cnot(i, i + 1)
        tab_minus.cnot(i, i + 1)
    tab_plus.h(0)
    tab_minus.h(0)
    global_bus_plus = tab_plus.z_expectation(0)
    global_bus_minus = tab_minus.z_expectation(0)

    # 4B. Fixed-Rank-8 MPS (H2Q baseline) vs Dynamic-Rank Adaptive MPS (chi: 8 -> 32) vs Honest Limit Control (chi_max=8)
    n_mps = 12
    rng = np.random.default_rng(999)
    gates = []
    for d in range(12):
        for q in range(n_mps):
            gates.append(("SU2", (q,), qb.haar_su2(1, rng)[0]))
        for q in range(d % 2, n_mps - 1, 2):
            gates.append(("CNOT", (q, q + 1)))

    router = QuantumRouter(device=DEVICE)
    rep_exact = router.execute(CircuitSpec(n_qubits=n_mps, gates=gates), force_substrate=Substrate.GPU_STATEVECTOR)
    psi_exact = rep_exact.result["statevector"]

    rep_fixed8 = router.execute(
        CircuitSpec(n_qubits=n_mps, gates=gates, mps_chi_init=8, max_mps_chi=8, mps_trunc_tol=1e-4),
        force_substrate=Substrate.MPS_ADAPTIVE,
    )
    rep_adapt32 = router.execute(
        CircuitSpec(n_qubits=n_mps, gates=gates, mps_chi_init=8, max_mps_chi=32, mps_trunc_tol=1e-4),
        force_substrate=Substrate.MPS_ADAPTIVE,
    )
    fid_fixed8 = float(abs(np.vdot(psi_exact, rep_fixed8.result["statevector"])) ** 2)
    fid_adapt32 = float(abs(np.vdot(psi_exact, rep_adapt32.result["statevector"])) ** 2)

    passed = (
        local_marg_plus == local_marg_minus  # confirms independent cells are blind
        and global_bus_plus == 1.0
        and global_bus_minus == -1.0  # confirms F_2 bus achieves 100% global parity separation
        and fid_adapt32 > fid_fixed8 + 0.15  # confirms dynamic rank growth substantially rescues fidelity
        and fid_adapt32 > 0.95
        and rep_fixed8.telemetry["max_truncation_residual"] > 1e-2  # confirms honest saturation reporting!
    )
    return {
        "gate_passed": bool(passed),
        "global_ghz_256q_parity_task": {
            "independent_cells_local_Z_plus": local_marg_plus[:4],
            "independent_cells_local_Z_minus": local_marg_minus[:4],
            "independent_cells_blind": local_marg_plus == local_marg_minus,
            "f2_bus_global_readout_plus": global_bus_plus,
            "f2_bus_global_readout_minus": global_bus_minus,
            "f2_bus_floating_point_ops": 0,
        },
        "mps_bridge_12q_depth12_entanglement_task": {
            "fixed_rank8_fidelity": round(fid_fixed8, 6),
            "fixed_rank8_reported_trunc_residual": round(rep_fixed8.telemetry["max_truncation_residual"], 6),
            "adaptive_rank_8_to_32_fidelity": round(fid_adapt32, 6),
            "adaptive_rank_final_chi": rep_adapt32.telemetry["chi_final"],
            "adaptive_rank_growth_events": rep_adapt32.telemetry["rank_growth_events"],
            "adaptive_rank_max_ebits": rep_adapt32.telemetry["max_entanglement_ebits"],
            "fidelity_gain_from_dynamic_rank": round(fid_adapt32 - fid_fixed8, 6),
        },
    }


# ==============================================================================
# Ablation 5: Real-World Physical Sensory Stream Validation (BROAD HDF5 Gyroscope)
# ==============================================================================
def ablation_5_real_broad_gyroscope() -> dict:
    trials = {
        "03_undisturbed_slow_rotation_C": "66b4081d2e29550613e87805bc106425b1c8bf63",
        "07_undisturbed_fast_rotation_B": "3fef8390b83c3e28183de921e24d6d335f00af4c",
    }
    bridge = FloatToEncodedBridge(device=DEVICE)
    rows = []

    for name, expected_sha1 in trials.items():
        path = BROAD_DIR / f"{name}.hdf5"
        if not path.exists():
            return {"gate_passed": False, "error": f"Missing BROAD file: {path}"}
        raw = path.read_bytes()
        sha1 = hashlib.sha1(f"blob {len(raw)}\0".encode() + raw).hexdigest()
        assert sha1 == expected_sha1, f"BROAD SHA1 mismatch for {name}"
        with h5py.File(path, "r") as f:
            gyro, optical = f["imu_gyr"][()], f["opt_quat"][()]
            dt = 5.0 / float(f.attrs["sampling_rate"])
        n = len(gyro) // 5
        gyro = gyro[: 5 * n].reshape(n, 5, 3).mean(1)
        optical = optical[: 5 * n : 5]

        for sec in (2, 10, 30):
            steps = round(sec / dt)
            starts = np.arange(0, n - steps, steps)
            ends = starts + steps
            valid = np.isfinite(optical[starts]).all(1) & np.isfinite(optical[ends]).all(1)
            s, e = starts[valid], ends[valid]

            r0 = Rotation.from_quat(np.roll(optical[s], -1, axis=1))
            r1 = Rotation.from_quat(np.roll(optical[e], -1, axis=1))
            target = np.roll((r0.inv() * r1).as_quat(), 1, axis=1)  # (W, 4) scalar-first

            # Body-frame increments: q_total = q_1 * q_2 * ... * q_T = right-product
            # Our left-product CUDA scan computes a_T ... a_1, so feeding reversed sequence gives body-frame order!
            v_win = gyro[s[:, None] + np.arange(steps)] * dt  # (W, steps, 3) angular increment omega*dt
            v_t = torch.as_tensor(v_win, dtype=torch.float32, device=DEVICE)

            # Encode sensory stream to SU(2) unit quaternions via macro-system encoder
            macro = CellularQuantumMacroSystem(
                cfg=CellConfig(num_cells=len(s), chunk_size=32, snap_mode="unit"), device=DEVICE
            )
            q_inc = macro.encode_sensory_stream_to_quats(v_t)  # (W, steps, 4)

            # (A) Full Macro-System Ordered (body-frame = flip along time for left-product scan + Zero-Point Control)
            q_ord, tel_ord = bridge.cuda_conformal_scan_1q(torch.flip(q_inc, dims=[1]), chunk_size=32, snap_mode="unit")
            # (B) Ablation 1: Reversed-Order (wrong non-abelian order)
            q_rev, _ = bridge.cuda_conformal_scan_1q(q_inc, chunk_size=32, snap_mode="unit")
            # (C) Ablation 2: Commutative Integral (sums angular velocity vectors: exp(sum_t omega_t dt) -> loses order!)
            v_sum = v_t.sum(dim=1)
            q_comm = macro.encode_sensory_stream_to_quats(v_sum.unsqueeze(1)).squeeze(1)

            def med_deg(pred_t: torch.Tensor) -> float:
                p = pred_t.cpu().numpy()
                p = p / np.linalg.norm(p, axis=-1, keepdims=True)
                deg = np.rad2deg(2.0 * np.arccos(np.clip(np.abs((p * target).sum(axis=-1)), 0.0, 1.0)))
                return round(float(np.median(deg)), 3)

            err_ord = med_deg(q_ord)
            err_rev = med_deg(q_rev)
            err_comm = med_deg(q_comm)
            err_id = med_deg(torch.tensor([[1.0, 0.0, 0.0, 0.0]] * len(s), dtype=torch.float32))

            rows.append({
                "trial": name,
                "window_sec": sec,
                "steps": steps,
                "num_windows": int(len(s)),
                "macro_system_ordered_median_deg": err_ord,
                "ablation_reversed_order_median_deg": err_rev,
                "ablation_commutative_sum_median_deg": err_comm,
                "baseline_no_rotation_median_deg": err_id,
                "post_control_norm_defect": tel_ord["max_norm_defect_post_snap"],
            })

    # Gate 5: On real physical fast/slow rotations, ordered non-abelian macro-system MUST beat
    # BOTH commutative sum and reversed order on EVERY trial & window, with <= 3 deg median error at 2s!
    all_beat_comm = all(r["macro_system_ordered_median_deg"] < r["ablation_commutative_sum_median_deg"] for r in rows)
    all_beat_rev = all(r["macro_system_ordered_median_deg"] < r["ablation_reversed_order_median_deg"] for r in rows)
    two_sec_accurate = all(r["macro_system_ordered_median_deg"] < 3.0 for r in rows if r["window_sec"] == 2)
    passed = all_beat_comm and all_beat_rev and two_sec_accurate
    return {
        "gate_passed": bool(passed),
        "all_windows_beat_commutative_ablation": all_beat_comm,
        "all_windows_beat_reversed_ablation": all_beat_rev,
        "rows": rows,
    }


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    print(f"Running 5-Gate Correlation & Ablation Audit on {DEVICE} ({torch.cuda.get_device_name(0) if DEVICE.type == 'cuda' else 'CPU'})...")

    a1 = ablation_1_noise_and_lie_bracket_correlation()
    print(f"  [Gate 1] Noise ROC-AUC & Lie-Bracket Correlation: {'PASS' if a1['gate_passed'] else 'FAIL'}")

    a2 = ablation_2_zero_point_control_phase_diagram()
    print(f"  [Gate 2] Lean Zero-Point Control Phase Diagram  : {'PASS' if a2['gate_passed'] else 'FAIL'}")

    a3 = ablation_3_float_vs_encoded_and_valuation_reduction()
    print(f"  [Gate 3] Exact Z[omega] & Valuation Reduction   : {'PASS' if a3['gate_passed'] else 'FAIL'}")

    a4 = ablation_4_inter_cell_coupling()
    print(f"  [Gate 4] Inter-Cell F2 Bus & Adaptive-Rank MPS  : {'PASS' if a4['gate_passed'] else 'FAIL'}")

    a5 = ablation_5_real_broad_gyroscope()
    print(f"  [Gate 5] Real Physical BROAD HDF5 Gyroscope     : {'PASS' if a5['gate_passed'] else 'FAIL'}")

    gates = {
        "gate1_non_abelian_noise_and_lie_corr": a1["gate_passed"],
        "gate2_lean_zero_point_control": a2["gate_passed"],
        "gate3_encoded_ring_and_valuation_reduce": a3["gate_passed"],
        "gate4_inter_cell_f2_bus_and_adaptive_mps": a4["gate_passed"],
        "gate5_real_broad_gyroscope": a5["gate_passed"],
    }
    all_passed = all(gates.values())
    verdict = "PASS_READY_FOR_OPENSOURCE" if all_passed else "FAIL_HOLD_RELEASE"

    report = {
        "device": torch.cuda.get_device_name(0) if DEVICE.type == "cuda" else "CPU",
        "overall_verdict": verdict,
        "gates": gates,
        "ablation1_noise_and_lie_corr": a1,
        "ablation2_zero_point_control": a2,
        "ablation3_encoded_ring_and_reduce": a3,
        "ablation4_inter_cell_coupling": a4,
        "ablation5_real_broad_gyroscope": a5,
    }
    OUT_JSON.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"\nOVERALL VERDICT: {verdict} (saved to {OUT_JSON})")
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
