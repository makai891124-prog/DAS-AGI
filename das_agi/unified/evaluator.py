"""Layer 6 (Experimental Channel): DAS Evaluation Engine, BenchmarkRegistry, and BaselineRegistry."""
from __future__ import annotations

import dataclasses
import statistics
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

from .contracts import TaskSpec
from .orchestrator import UnifiedOrchestrator


@dataclasses.dataclass
class BenchmarkEntry:
    benchmark_id: str
    title: str
    description: str
    task_factory: Callable[[int], TaskSpec]
    baselines: List[str] = dataclasses.field(default_factory=list)
    tags: List[str] = dataclasses.field(default_factory=list)


class BenchmarkRegistry:
    """Registry of reproducible, falsifiable benchmark tasks with pinned splits and criteria."""

    def __init__(self) -> None:
        self._benchmarks: Dict[str, BenchmarkEntry] = {}

    def register(self, entry: BenchmarkEntry, overwrite: bool = False) -> None:
        if not overwrite and entry.benchmark_id in self._benchmarks:
            raise ValueError(f"Benchmark '{entry.benchmark_id}' already registered")
        self._benchmarks[entry.benchmark_id] = entry

    def get(self, benchmark_id: str) -> BenchmarkEntry:
        if benchmark_id not in self._benchmarks:
            raise KeyError(f"Unknown benchmark '{benchmark_id}'. Available: {sorted(self._benchmarks)}")
        return self._benchmarks[benchmark_id]

    def list_ids(self) -> List[str]:
        return sorted(self._benchmarks.keys())


class BaselineRegistry:
    """Registry documenting reference baselines for each task type (ensuring honest comparisons)."""

    def __init__(self) -> None:
        self._baselines: Dict[str, List[Dict[str, str]]] = {
            "spectral_boolean": [
                {"name": "1-NN Hamming", "role": "memorization ceiling"},
                {"name": "1st-order Linear", "role": "additive/linear baseline"},
                {"name": "Hash + Ridge", "role": "LocalAGI hash-bucket baseline"},
                {"name": "Random Majority", "role": "chance floor"},
            ],
            "order_tracking": [
                {"name": "Commutative XOR (best readout)", "role": "order-blind abelian baseline"},
                {"name": "Commutative Parikh Bayes Ceiling", "role": "information-theoretic abelian ceiling"},
            ],
            "group_word": [
                {"name": "Uniform Random Chance", "role": "1/|G| floor"},
                {"name": "Commutative Parikh Ceiling", "role": "order-blind ceiling"},
                {"name": "Attention-only Cell", "role": "TC^0 non-recurrent baseline"},
            ],
            "bitstream_circuit": [
                {"name": "Same-scale FP32 CNN/MLP", "role": "floating-point accuracy reference"},
                {"name": "hls4ml Float MLP", "role": "low-latency float reference"},
            ],
            "formal_verification": [
                {"name": "Lean 4 Standard Axioms Only", "role": "zero-sorry kernel check"},
            ],
        }

    def for_task_type(self, task_type: str) -> List[Dict[str, str]]:
        return list(self._baselines.get(task_type, []))


class EvaluationEngine:
    """Runs multi-seed benchmarks, cross-representation comparisons, ablations, and report generation."""

    def __init__(
        self,
        orchestrator: UnifiedOrchestrator,
        benchmarks: Optional[BenchmarkRegistry] = None,
        baselines: Optional[BaselineRegistry] = None,
    ) -> None:
        self.orchestrator = orchestrator
        self.benchmarks = benchmarks or build_default_benchmarks()
        self.baselines = baselines or BaselineRegistry()

    def run_benchmark(self, benchmark_id: str, *, seeds: List[int] = [0, 1, 2, 3, 4], module_override: Optional[str] = None) -> Dict[str, Any]:
        entry = self.benchmarks.get(benchmark_id)
        runs: List[Dict[str, Any]] = []
        numeric_series: Dict[str, List[float]] = {}
        passed_count = 0
        counterexamples: List[Dict[str, Any]] = []

        for seed in seeds:
            task = entry.task_factory(seed)
            rec, res, ev = self.orchestrator.run_task(task, module_override=module_override)
            runs.append(
                {
                    "seed": seed,
                    "run_id": rec.run_id,
                    "module": rec.module,
                    "backend": rec.backend,
                    "verification_status": rec.verification_status,
                    "evidence_level": rec.evidence_level,
                    "metrics": res.metrics,
                    "elapsed_seconds": res.elapsed_seconds,
                    "error": rec.error,
                }
            )
            if rec.verification_status in ("passed", "formal_verified"):
                passed_count += 1
            if rec.counterexample:
                counterexamples.append({"seed": seed, "run_id": rec.run_id, **rec.counterexample})
            for k, v in res.metrics.items():
                if isinstance(v, (int, float)) and not isinstance(v, bool):
                    numeric_series.setdefault(k, []).append(float(v))

        stats: Dict[str, Dict[str, float]] = {}
        for k, vals in numeric_series.items():
            stats[k] = {
                "mean": round(statistics.mean(vals), 6),
                "sd": round(statistics.pstdev(vals), 6) if len(vals) > 1 else 0.0,
                "min": round(min(vals), 6),
                "max": round(max(vals), 6),
                "n": len(vals),
            }

        return {
            "benchmark_id": benchmark_id,
            "title": entry.title,
            "description": entry.description,
            "seeds": list(seeds),
            "passed_seeds": passed_count,
            "total_seeds": len(seeds),
            "pass_rate": round(passed_count / max(1, len(seeds)), 4),
            "metrics_summary": stats,
            "counterexamples": counterexamples,
            "baselines": entry.baselines,
            "runs": runs,
        }

    def run_suite(self, benchmark_ids: Optional[List[str]] = None, seeds: List[int] = [0, 1, 2]) -> Dict[str, Any]:
        ids = benchmark_ids or self.benchmarks.list_ids()
        results = [self.run_benchmark(bid, seeds=seeds) for bid in ids]
        return {
            "suite_count": len(results),
            "benchmarks": results,
            "markdown_summary": self.render_markdown(results),
        }

    @staticmethod
    def render_markdown(results: List[Dict[str, Any]]) -> str:
        lines = [
            "| Benchmark | Module(s) | Seeds Passed | Key Metrics (mean ± sd) | Counterexamples |",
            "|---|---|---|---|---|",
        ]
        for r in results:
            mods = sorted({run["module"] for run in r["runs"]})
            key_metrics = []
            for mk in ("accuracy", "das_omp_acc", "clifford_acc", "xor_best_acc", "reachable_states", "bad_states", "theorem_count"):
                if mk in r["metrics_summary"]:
                    s = r["metrics_summary"][mk]
                    key_metrics.append(f"{mk}={s['mean']:.4g}" + (f"±{s['sd']:.2g}" if s["sd"] > 0 else ""))
            if not key_metrics:
                for mk, s in list(r["metrics_summary"].items())[:3]:
                    key_metrics.append(f"{mk}={s['mean']:.4g}")
            lines.append(
                f"| `{r['benchmark_id']}` | {', '.join(mods)} | {r['passed_seeds']}/{r['total_seeds']} | "
                f"{'; '.join(key_metrics)} | {len(r['counterexamples'])} |"
            )
        return "\n".join(lines)


def build_default_benchmarks() -> BenchmarkRegistry:
    """Default reproducible benchmark suite aligned with Strategic Master Plan §4.1–4.4."""
    reg = BenchmarkRegistry()

    # Exp 1: Order information — Q8 Clifford vs XOR
    reg.register(
        BenchmarkEntry(
            benchmark_id="exp1_q8_order_audit",
            title="Exp 1: Q8 Order Preservation (Clifford vs XOR)",
            description="Exhaustive evaluation over {i,j}^L comparing non-Abelian Clifford state against best commutative XOR readout.",
            baselines=["Commutative XOR best readout"],
            tags=["exp1", "vertical_chain", "exact"],
            task_factory=lambda seed: TaskSpec(
                task_id="exp1_q8_order_audit",
                objective="Compare exact Q8 left-product tracking under Clifford representation vs optimal XOR readout up to length 12.",
                task_type="order_tracking",
                input_schema={"mode": "q8_order_audit", "lengths": [2, 4, 8, 12]},
                constraints={"offline_only": True},
                success_criteria={"min_clifford_acc": 1.0, "max_xor_best_acc": 0.55},
                budget={"max_seconds": 30.0},
                train_split="none_exact",
                validation_split="none_exact",
                test_split="exhaustive_2pow12",
                random_seed=seed,
            ),
        )
    )

    # Exp 1b: Exact non-Abelian tracking certificates (A5 quaternion + S5 two-layer)
    reg.register(
        BenchmarkEntry(
            benchmark_id="exp1_group_certificates",
            title="Exp 1b: Exact A5 / S5 Tracking Certificates & Commutative Ceiling",
            description="Finite BFS reachability certificates proving A5 tracks in 2I/{+-1} and S5 in sign+2I, plus commutative Parikh ceiling.",
            baselines=["Commutative Parikh Bayes ceiling"],
            tags=["exp1", "exp3", "exact"],
            task_factory=lambda seed: TaskSpec(
                task_id="exp1_group_certificates",
                objective="Certify exact all-length tracking for A5 (single quaternion channel) and S5 (sign + quaternion) and measure commutative ceiling.",
                task_type="group_word",
                input_schema={"mode": "exact_certificates", "n_gens_a5": 8, "n_gens_s5": 8, "comm_len": 32},
                constraints={"offline_only": True},
                success_criteria={"require_exact_zero_bad": True, "min_a5_exact_acc": 1.0, "min_s5_exact_acc": 1.0},
                budget={"max_seconds": 30.0},
                train_split="none_exact",
                validation_split="none_exact",
                test_split="bfs_all_lengths",
                random_seed=seed,
            ),
        )
    )

    # Exp 2a: Sparse Boolean parity recovery (positive case)
    reg.register(
        BenchmarkEntry(
            benchmark_id="exp2_spectral_parity3",
            title="Exp 2a: Sparse Spectral Recovery (3-bit Parity, n=12, m=96)",
            description="Held-out generalization of Walsh-Fourier OMP vs 1-NN, linear, and hash-ridge baselines on sparse 3-bit parity.",
            baselines=["1-NN Hamming", "1st-order Linear", "Hash+Ridge", "Random"],
            tags=["exp2", "vertical_chain"],
            task_factory=lambda seed: TaskSpec(
                task_id="exp2_spectral_parity3",
                objective="Recover 3-bit parity on (Z2)^12 from 96 samples and generalize to 4000 held-out points.",
                task_type="spectral_boolean",
                input_schema={"n": 12, "kind": "parity3", "m": 96, "max_degree": 3, "max_terms": 1},
                constraints={"offline_only": True},
                success_criteria={"min_das_omp_acc": 0.99, "max_knn_acc": 0.75},
                budget={"max_seconds": 30.0},
                train_split="random_96",
                validation_split="none",
                test_split="heldout_4000",
                random_seed=seed,
            ),
        )
    )

    # Exp 2b: Dense random Boolean counterexample (explicit falsification boundary!)
    reg.register(
        BenchmarkEntry(
            benchmark_id="exp2_spectral_dense_counterexample",
            title="Exp 2b: Dense Spectrum Boundary Counterexample (n=10, m=64)",
            description="Deliberate falsification test verifying OMP fails to beat chance on a random dense Boolean function.",
            baselines=["Random Majority", "1-NN Hamming"],
            tags=["exp2", "counterexample", "vertical_chain"],
            task_factory=lambda seed: TaskSpec(
                task_id="exp2_spectral_dense_counterexample",
                objective="Test sparse-spectrum hypothesis against random dense Boolean function (expect falsification if claiming >=0.80).",
                task_type="spectral_boolean",
                input_schema={"n": 10, "kind": "dense", "m": 64, "max_degree": 3, "max_terms": 8},
                constraints={"offline_only": True},
                success_criteria={"min_das_omp_acc": 0.80},  # Deliberately expected to FALSIFY!
                budget={"max_seconds": 30.0},
                train_split="random_64",
                validation_split="none",
                test_split="heldout_960",
                random_seed=seed,
            ),
        )
    )

    # Exp 3a: SE(3) Dual-Quaternion Rigid Composition vs Commutative Vector Sum
    reg.register(
        BenchmarkEntry(
            benchmark_id="exp3_se3_composition",
            title="Exp 3a: SE(3) Dual-Quaternion Associative Scan vs Commutative Sum",
            description="Verifies exact O(log T) dual-quaternion rigid-body composition across 64-step SE(3) trajectories against naive commutative baselines.",
            baselines=["Commutative Lie-algebra & translation sum"],
            tags=["exp3", "se3", "exact"],
            task_factory=lambda seed: TaskSpec(
                task_id="exp3_se3_composition",
                objective="Verify dual-quaternion scan tracks exact SE(3) rigid composition to <1e-9 deg and <1e-10 position error while quantifying commutative drift.",
                task_type="order_tracking",
                input_schema={"mode": "se3_composition", "batch": 32, "seq_len": 64},
                constraints={"offline_only": True},
                success_criteria={"max_dq_max_angle_err_deg": 1e-8, "max_dq_max_pos_err": 1e-9, "require_exact_zero_bad": True},
                budget={"max_seconds": 30.0},
                train_split="none_exact",
                validation_split="none_exact",
                test_split="synthetic_se3_T64",
                random_seed=seed,
            ),
        )
    )

    # Exp 3b: Coxeter A4 O(4) Householder Scan exact S5 tracking
    reg.register(
        BenchmarkEntry(
            benchmark_id="exp3_householder_s5_exact",
            title="Exp 3b: O(4) Householder Reflection Scan Exact S5 Tracking (L=256..512)",
            description="Verifies that Coxeter A4 orthogonal 4x4 reflection products track all 120 S5 group states across length 256-512 with zero error.",
            baselines=["Single SU(2) quaternion (provably impossible without sign layer)"],
            tags=["exp3", "s5", "exact"],
            task_factory=lambda seed: TaskSpec(
                task_id="exp3_householder_s5_exact",
                objective="Verify exact O(4) reflection scan tracks S5 across fresh length 256..512 words to <1e-10 Frobenius error.",
                task_type="group_word",
                input_schema={"mode": "h2q_householder_s5"},
                constraints={"offline_only": True},
                success_criteria={"min_s5_exact_acc": 1.0, "max_max_frob_err": 1e-10, "require_exact_zero_bad": True},
                budget={"max_seconds": 30.0},
                train_split="none_exact",
                validation_split="none_exact",
                test_split="fresh_len_256_512",
                random_seed=seed,
            ),
        )
    )

    # Exp 4: BTEC committed model integrity & rule decompilation
    reg.register(
        BenchmarkEntry(
            benchmark_id="exp4_btec_committed_models",
            title="Exp 4: BTEC Bit-Stream Circuit Integrity, Accuracy & Decompiled Rules",
            description="Verify committed .btec v2 circuits (dna_f2, jet_a) via pure-NumPy reference evaluator and report honest benchmark tradeoffs.",
            baselines=["FP32 CNN (DNA)", "FP32 MLP / hls4ml MLP (Jets)"],
            tags=["exp4", "btec"],
            task_factory=lambda seed: TaskSpec(
                task_id="exp4_btec_committed_models",
                objective="Load committed .btec circuits, execute reference bit-stream inference, and verify integrity plus recorded accuracy/speed tradeoffs.",
                task_type="bitstream_circuit",
                input_schema={"models": ["dna_f2.btec", "jet_a.btec"], "probe_rows": 256},
                constraints={"offline_only": True},
                success_criteria={"min_models_loaded": 2, "min_reference_eval_ok": 1},
                budget={"max_seconds": 30.0},
                train_split="committed_artifact",
                validation_split="committed_artifact",
                test_split="synthetic_probe_and_recorded_report",
                random_seed=seed,
            ),
        )
    )

    # Formal verification channel: Lean 4 build + Axiom audit
    reg.register(
        BenchmarkEntry(
            benchmark_id="formal_lean4_hyperworld",
            title="Formal Channel: Lean 4 Build & Standard-Axiom Audit",
            description="Compile hyperworld_lean with lake build, verify 0 sorry/admit, and check HyperWorld/Axioms.lean.",
            baselines=["Lean 4.36.0 core kernel (no Mathlib)"],
            tags=["formal", "lean4"],
            task_factory=lambda seed: TaskSpec(
                task_id="formal_lean4_hyperworld",
                objective="Verify all Lean 4 algebraic and tracking proofs in hyperworld_lean build cleanly with zero sorry and standard axioms only.",
                task_type="formal_verification",
                input_schema={"project_dir": "hyperworld_lean", "check_axioms": True},
                constraints={"offline_only": True},
                success_criteria={"require_build_ok": True, "require_zero_sorry": True, "min_theorem_count": 40},
                budget={"max_seconds": 120.0},
                train_split="none_exact",
                validation_split="none_exact",
                test_split="lean4_kernel",
                random_seed=seed,
            ),
        )
    )

    return reg
