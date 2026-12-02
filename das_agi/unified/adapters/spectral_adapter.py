"""M5 Adapter: Spectral Engine (XOR / Walsh-Fourier / OMP / MDL + honest baselines)."""
from __future__ import annotations

import time
from typing import Any, Dict

from ..contracts import EvidenceLevel, ModuleResult, RunContext, TaskSpec, TaskValidationError
from ..registry import DASModule


class SpectralEngineAdapter(DASModule):
    """Wraps das_agi.spectral (Walsh-Fourier OMP/MDL) and natural-task spectral probing."""

    name = "spectral_engine"
    version = "0.2.0"
    default_evidence_level = EvidenceLevel.L1

    def capabilities(self) -> Dict[str, Any]:
        return {
            "task_types": ["spectral_boolean", "order_tracking"],
            "representations": ["walsh_fourier", "xor_commutative"],
            "backends": ["python_numpy"],
            "limitations": [
                "Advantage holds only for low-order sparse Boolean functions; fails to beat chance on dense random spectra.",
                "Commutative XOR readout is order-blind on non-Abelian group word products.",
            ],
        }

    def validate_input(self, task: TaskSpec) -> None:
        if task.task_type == "order_tracking":
            mode = task.input_schema.get("mode", "q8_order_audit")
            if mode != "q8_order_audit":
                raise TaskValidationError(f"SpectralEngineAdapter only supports order_tracking mode='q8_order_audit' (got {mode!r})")
            lengths = task.input_schema.get("lengths", [2, 4, 8])
            if not lengths or any(int(L) < 0 or int(L) > 14 for L in lengths):
                raise TaskValidationError("order_tracking lengths must be integers in [0, 14]")
            return
        if task.task_type != "spectral_boolean":
            raise TaskValidationError(f"SpectralEngineAdapter does not support task_type={task.task_type!r}")
        mode = task.input_schema.get("mode", "synthetic")
        if mode == "natural_probe":
            return
        n = int(task.input_schema.get("n", 0))
        m = int(task.input_schema.get("m", 0))
        kind = str(task.input_schema.get("kind", ""))
        if n < 2 or n > 14:
            raise TaskValidationError(f"n must be in [2, 14] for exhaustive held-out evaluation (got {n})")
        if m < 4 or m >= (1 << n):
            raise TaskValidationError(f"m must be in [4, 2^n - 1] (got m={m}, 2^n={1 << n})")
        if not kind:
            raise TaskValidationError("input_schema.kind must be specified (e.g. parity3, and2, majority3, dense)")

    def execute(self, task: TaskSpec, context: RunContext) -> ModuleResult:
        t0 = time.perf_counter()
        if task.task_type == "order_tracking":
            # Evaluate the commutative XOR baseline side of Q8 order audit (for head-to-head vertical chain!)
            from das_agi.order_audit import evaluate_length

            lengths = [int(L) for L in task.input_schema.get("lengths", [2, 4, 8, 12])]
            rows = []
            for L in lengths:
                context.check_budget()
                r = evaluate_length(L)
                r["xor_best_acc"] = r["xor_best_correct"] / r["words"]
                rows.append(r)
            last = rows[-1]
            return ModuleResult(
                status="ok",
                module=self.name,
                module_version=self.version,
                backend=context.backend,
                output={"representation": "xor_commutative", "rows": rows},
                metrics={
                    "max_length": int(last["length"]),
                    "accuracy": round(float(last["xor_best_acc"]), 6),
                    "xor_best_acc": round(float(last["xor_best_acc"]), 6),
                    "xor_best_correct": int(last["xor_best_correct"]),
                    "words": int(last["words"]),
                },
                elapsed_seconds=round(time.perf_counter() - t0, 4),
            )

        mode = task.input_schema.get("mode", "synthetic")
        if mode == "natural_probe":
            from das_agi.spectral_natural import TASKS, analyze

            m = int(task.input_schema.get("m", 48))
            rows = []
            for kind, label in TASKS:
                context.check_budget()
                r = analyze(kind, m=m, seed=context.random_seed)
                r["label"] = label
                rows.append(r)
            sparse_pass = sum(1 for r in rows if r["omp_acc"] >= 0.85 and r["kind"] != "dense")
            dense_row = next((r for r in rows if r["kind"] == "dense"), {"omp_acc": 0.5})
            return ModuleResult(
                status="ok",
                module=self.name,
                module_version=self.version,
                backend=context.backend,
                output={"mode": "natural_probe", "rows": rows},
                metrics={
                    "sparse_tasks_ge_85": int(sparse_pass),
                    "dense_omp_acc": float(dense_row["omp_acc"]),
                    "total_tasks": len(rows),
                },
                elapsed_seconds=round(time.perf_counter() - t0, 4),
            )

        from das_agi.spectral import run_experiment, verify_spectral_theorems

        n = int(task.input_schema["n"])
        kind = str(task.input_schema["kind"])
        m = int(task.input_schema["m"])
        max_degree = int(task.input_schema.get("max_degree", 3))
        max_terms = int(task.input_schema.get("max_terms", 8))

        theorems = [(name, bool(ok), detail) for name, ok, detail in verify_spectral_theorems()]
        context.check_budget()
        res = run_experiment(n, kind, m, max_degree=max_degree, max_terms=max_terms, seed=context.random_seed)

        return ModuleResult(
            status="ok",
            module=self.name,
            module_version=self.version,
            backend=context.backend,
            output={
                "kind": kind,
                "n": n,
                "m_train": m,
                "n_test": (1 << n) - m,
                "theorems_all_pass": all(t[1] for t in theorems),
                "raw": res,
            },
            metrics={
                "accuracy": round(float(res["das_omp"]), 6),
                "das_omp_acc": round(float(res["das_omp"]), 6),
                "knn_acc": round(float(res["knn_memory"]), 6),
                "linear_acc": round(float(res["linear_bits"]), 6),
                "hash_ridge_acc": round(float(res["hash_ridge"]), 6),
                "random_acc": round(float(res["random"]), 6),
                "margin_over_knn": round(float(res["das_omp"] - res["knn_memory"]), 6),
                "theorems_passed": int(sum(1 for t in theorems if t[1])),
            },
            elapsed_seconds=round(time.perf_counter() - t0, 4),
        )

    def evidence_level_for(self, task: TaskSpec, result: ModuleResult) -> EvidenceLevel:
        if task.task_type == "order_tracking" and result.status == "ok":
            return EvidenceLevel.L3  # Exhaustive finite enumeration over {i,j}^L
        return EvidenceLevel.L1
