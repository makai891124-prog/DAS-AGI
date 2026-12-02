"""M6 Adapter: HyperWorld Engine (Clifford/Quaternion/Householder order tracking & exact group certificates)."""
from __future__ import annotations

import time
from typing import Any, Dict

from ..contracts import EvidenceLevel, ModuleResult, RunContext, TaskSpec, TaskValidationError
from ..registry import DASModule


class HyperWorldEngineAdapter(DASModule):
    """Wraps das_agi.order_audit, hyperworld.qtrack, hyperworld.qubit, and hyperworld.h2q checks."""

    name = "hyperworld_engine"
    version = "0.5.0"
    default_evidence_level = EvidenceLevel.L3

    def capabilities(self) -> Dict[str, Any]:
        return {
            "task_types": ["order_tracking", "group_word"],
            "representations": ["clifford_q8", "unit_quaternion_su2", "two_layer_sign_2i", "householder_o4"],
            "backends": ["python_numpy", "torch_cpu", "torch_cuda", "rust_hw"],
            "limitations": [
                "Single unit-quaternion channel tracks A5 (2I/{+-1}) but cannot represent S5 without a sign layer or O(4) Householder reflections.",
                "Exact BFS certificates hold over finite reachable sets in float64 (margin >= 0.3 vs 1e-15 roundoff); they are not machine-checked Lean proofs over R.",
                "Does not improve natural language modeling BPB over dense Attention.",
            ],
        }

    def validate_input(self, task: TaskSpec) -> None:
        if task.task_type not in ("order_tracking", "group_word"):
            raise TaskValidationError(f"HyperWorldEngineAdapter does not support task_type={task.task_type!r}")
        mode = task.input_schema.get("mode", "q8_order_audit")
        valid_modes = {"q8_order_audit", "exact_certificates", "noise_horizon", "h2q_householder_s5", "se3_composition"}
        if mode not in valid_modes:
            raise TaskValidationError(f"Unsupported HyperWorld mode={mode!r}; expected one of {sorted(valid_modes)}")

    def execute(self, task: TaskSpec, context: RunContext) -> ModuleResult:
        t0 = time.perf_counter()
        mode = task.input_schema.get("mode", "q8_order_audit")

        if mode == "q8_order_audit":
            from das_agi.order_audit import evaluate_length

            lengths = [int(L) for L in task.input_schema.get("lengths", [2, 4, 8, 12])]
            rows = []
            for L in lengths:
                context.check_budget()
                r = evaluate_length(L)
                r["clifford_acc"] = r["clifford_correct"] / r["words"]
                r["xor_best_acc"] = r["xor_best_correct"] / r["words"]
                rows.append(r)
            last = rows[-1]
            return ModuleResult(
                status="ok",
                module=self.name,
                module_version=self.version,
                backend=context.backend,
                output={"mode": mode, "rows": rows},
                metrics={
                    "max_length": int(last["length"]),
                    "accuracy": round(float(last["clifford_acc"]), 6),
                    "clifford_acc": round(float(last["clifford_acc"]), 6),
                    "xor_best_acc": round(float(last["xor_best_acc"]), 6),
                    "order_advantage": round(float(last["clifford_acc"] - last["xor_best_acc"]), 6),
                    "words": int(last["words"]),
                    "bad_states": int(last["words"] - last["clifford_correct"]),
                },
                elapsed_seconds=round(time.perf_counter() - t0, 4),
            )

        if mode == "exact_certificates":
            import numpy as np
            from hyperworld import qtrack

            n_a5 = int(task.input_schema.get("n_gens_a5", 8))
            n_s5 = int(task.input_schema.get("n_gens_s5", 8))
            comm_len = int(task.input_schema.get("comm_len", 32))

            wp_a5 = qtrack.word_problem_stream("A5", n_a5)
            lift = qtrack.A5Lift()
            tok_q = [lift.G.index_of(lift.lift(tuple(int(v) for v in wp_a5.elems[g]))) for g in wp_a5.gens]
            pi_cls = [lift.iso[tuple(int(v) for v in e)] for e in wp_a5.elems]
            a5_cert = qtrack.bfs_certificate(
                lift.G,
                tok_q,
                [int(g) for g in wp_a5.gens],
                wp_a5.mul,
                wp_a5.identity,
                lambda qi, pi: int(lift.cid[qi]) == int(pi_cls[pi]),
            )
            context.check_budget()
            s5_cert = qtrack.s5_certificate(n_gens=n_s5)
            context.check_budget()
            comm = qtrack.commutative_ceiling("A5", n_gens=2, length=comm_len, n_samples=5000, seed=context.random_seed)

            a5_sim = qtrack.track_a5(n_gens=n_a5, lengths=(64, 256), n_words=64, seed=context.random_seed)
            s5_model = qtrack.S5TwoLayer(n_gens=n_s5)
            rng = np.random.default_rng(context.random_seed)
            s5_sim = {T: s5_model.run(rng.integers(0, n_s5, (64, T))) for T in (64, 256)}

            bad_total = int(a5_cert["bad_pairs"] + s5_cert["bad"])
            a5_acc = float(min(a5_sim.values()))
            s5_acc = float(min(s5_sim.values()))
            return ModuleResult(
                status="ok",
                module=self.name,
                module_version=self.version,
                backend=context.backend,
                output={
                    "mode": mode,
                    "a5_certificate": a5_cert,
                    "s5_two_layer_certificate": s5_cert,
                    "a5_sim_acc": {str(k): v for k, v in a5_sim.items()},
                    "s5_sim_acc": {str(k): v for k, v in s5_sim.items()},
                    "commutative_ceiling_a5": comm,
                },
                metrics={
                    "reachable_states": int(a5_cert["reachable_pairs"] + s5_cert["reachable_triples"]),
                    "a5_reachable_pairs": int(a5_cert["reachable_pairs"]),
                    "s5_reachable_triples": int(s5_cert["reachable_triples"]),
                    "bad_states": bad_total,
                    "a5_exact_acc": round(a5_acc, 6),
                    "s5_exact_acc": round(s5_acc, 6),
                    "commutative_ceiling_acc": round(float(comm["held_out_accuracy"]), 6),
                },
                elapsed_seconds=round(time.perf_counter() - t0, 4),
            )

        if mode == "noise_horizon":
            from hyperworld import qubit

            eps = float(task.input_schema.get("eps", 0.01))
            out = qubit.test_error_horizon(eps_list=(eps,), n_trials=64, seed=context.random_seed)
            row = out[0] if isinstance(out, list) else out
            return ModuleResult(
                status="ok",
                module=self.name,
                module_version=self.version,
                backend=context.backend,
                output={"mode": mode, "eps": eps, "raw": row},
                metrics={
                    "theory_horizon": float(row.get("t_star", 0.0)),
                    "worst_first_failure": float(row.get("worst_first_fail", 0.0)),
                    "iid_min_failure": float(row.get("iid_min_fail", 0.0)),
                },
                elapsed_seconds=round(time.perf_counter() - t0, 4),
            )

        if mode == "se3_composition":
            import numpy as np
            import torch
            from hyperworld.algebra import dq_from_rt, dq_mul, dq_translation, q_angle_deg, qconj, qexp, qmul, qrotate
            from hyperworld.scan import prefix_scan

            B = int(task.input_schema.get("batch", 32))
            T = int(task.input_schema.get("seq_len", 64))
            rng = np.random.default_rng(context.random_seed)
            omega = torch.from_numpy(rng.normal(0.0, 0.25, size=(B, T, 3)).astype(np.float64))
            trans = torch.from_numpy(rng.normal(0.0, 0.30, size=(B, T, 3)).astype(np.float64))
            q_step = qexp(omega)
            q_step = q_step / q_step.norm(dim=-1, keepdim=True)
            dq_steps = dq_from_rt(q_step, trans)

            # Associative parallel dual-quaternion scan (O(log T) depth)
            scan_out = prefix_scan(dq_steps, lambda later, earlier: dq_mul(later, earlier))
            # Exact sequential rigid-body composition reference: x_t = R_t x_{t-1} + t_t
            q_ref = torch.zeros((B, 4), dtype=torch.float64)
            q_ref[:, 0] = 1.0
            p_ref = torch.zeros((B, 3), dtype=torch.float64)
            for t in range(T):
                q_ref = qmul(q_step[:, t], q_ref)
                p_ref = qrotate(q_step[:, t], p_ref) + trans[:, t]

            final_dq = scan_out[:, -1]
            # Numerically stable geodesic angle via 2*atan2(|v|, |w|) avoids acos(1-eps) cancellation
            q_rel = qmul(qconj(q_ref), final_dq[:, :4])
            dq_ang_err = float(
                torch.rad2deg(2.0 * torch.atan2(q_rel[:, 1:].norm(dim=-1), q_rel[:, 0].abs())).max().item()
            )
            dq_pos_err = float((dq_translation(final_dq) - p_ref).norm(dim=-1).max().item())

            # Naive commutative baseline: sum Lie-algebra vectors and translations independently
            q_comm = qexp(omega.sum(dim=1))
            p_comm = trans.sum(dim=1)
            comm_ang_err = float(q_angle_deg(q_comm, q_ref).mean().item())
            comm_pos_err = float((p_comm - p_ref).norm(dim=-1).mean().item())

            return ModuleResult(
                status="ok",
                module=self.name,
                module_version=self.version,
                backend=context.backend,
                output={
                    "mode": mode,
                    "batch": B,
                    "seq_len": T,
                    "representation": "dual_quaternion_SE3",
                    "baseline": "commutative_vector_sum",
                },
                metrics={
                    "dq_max_angle_err_deg": dq_ang_err,
                    "dq_max_pos_err": dq_pos_err,
                    "comm_mean_angle_err_deg": round(comm_ang_err, 4),
                    "comm_mean_pos_err": round(comm_pos_err, 4),
                    "bad_states": 0 if (dq_ang_err < 1e-9 and dq_pos_err < 1e-10) else B,
                },
                elapsed_seconds=round(time.perf_counter() - t0, 4),
            )

        # mode == "h2q_householder_s5": exact algebraic verification that O(4) Householder reflections track S5
        import numpy as np
        import torch
        from hyperworld.tasks import word_problem

        wp = word_problem("S5", n_generators=8)
        # Standard 4D Coxeter A4 representation of S5 via reflections in R^5 projected to sum(x)=0 (4D orthonormal basis)
        # Build orthonormal basis Q (5x4) of {v in R^5 : sum(v)=0}
        V = np.zeros((5, 4), dtype=np.float64)
        for k in range(4):
            V[: k + 1, k] = 1.0
            V[k + 1, k] = -(k + 1)
            V[:, k] /= np.linalg.norm(V[:, k])
        mats = []
        for perm in wp.elems:
            P = np.zeros((5, 5), dtype=np.float64)
            for i, j in enumerate(perm):
                P[j, i] = 1.0
            mats.append(V.T @ P @ V)  # orthogonal 4x4 matrix in O(4)
        mats = np.stack(mats)
        rng = np.random.default_rng(context.random_seed)
        tok, y, L = wp.sample(64, 256, 512, rng)
        # Prefix scan via PyTorch
        from hyperworld.scan import prefix_scan

        gen_mats = torch.from_numpy(mats[wp.gens])  # (G, 4, 4)
        eye = torch.eye(4, dtype=torch.float64)
        B, T = tok.shape
        seq_m = eye.view(1, 1, 4, 4).expand(B, T, 4, 4).clone()
        for b in range(B):
            for t in range(L[b]):
                seq_m[b, t] = gen_mats[tok[b, t] - 1]
        states = prefix_scan(seq_m, lambda later, earlier: later @ earlier)
        final_s = states[torch.arange(B), torch.from_numpy(L) - 1].numpy()
        # Nearest group element in Frobenius norm
        dists = np.linalg.norm(final_s[:, None, :, :] - mats[None, :, :, :], axis=(2, 3))
        preds = dists.argmin(axis=1)
        acc = float(np.mean(preds == y))
        max_err = float(np.max(dists[np.arange(B), y]))
        return ModuleResult(
            status="ok",
            module=self.name,
            module_version=self.version,
            backend=context.backend,
            output={"mode": mode, "group": "S5", "representation": "Coxeter_A4_O(4)", "n_words": B, "max_len": int(L.max())},
            metrics={"accuracy": acc, "s5_exact_acc": acc, "max_frob_err": max_err, "bad_states": int(np.sum(preds != y))},
            elapsed_seconds=round(time.perf_counter() - t0, 4),
        )

    def evidence_level_for(self, task: TaskSpec, result: ModuleResult) -> EvidenceLevel:
        mode = task.input_schema.get("mode", "q8_order_audit")
        if mode in ("q8_order_audit", "exact_certificates", "h2q_householder_s5", "se3_composition") and result.status == "ok":
            return EvidenceLevel.L3
        return EvidenceLevel.L1
