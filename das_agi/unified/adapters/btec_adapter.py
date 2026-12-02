"""M7 Adapter: BTEC Bit-Stream Logic Circuits (cross-platform .btec v2 reference + honest tradeoff audit)."""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

from ..contracts import EvidenceLevel, ModuleResult, RunContext, TaskSpec, TaskValidationError
from ..registry import DASModule


class BTECEngineAdapter(DASModule):
    """Wraps btec/src/synth/btecfmt.py and committed .btec v2 models (dna_f2.btec, jet_a.btec).

    Always reports BOTH accuracy tradeoffs AND speed/size properties per Strategic Master Plan §4.4.
    """

    name = "btec_engine"
    version = "0.2.0"
    default_evidence_level = EvidenceLevel.L1

    def capabilities(self) -> Dict[str, Any]:
        return {
            "task_types": ["bitstream_circuit"],
            "representations": ["btec_v2_64bit_lut_frames"],
            "backends": ["python_numpy"],
            "limitations": [
                "C++20/NEON/Metal runtime targets Apple Silicon M4; Windows/x86 uses the exact pure-NumPy reference evaluator.",
                "BTEC did NOT pass all four original acceptance gates (DNA promoter circuit is -2.35 pts below same-scale FP32 CNN; jet speedup vs hls4ml MLP is 3.8x vs 25x target).",
            ],
        }

    def validate_input(self, task: TaskSpec) -> None:
        if task.task_type != "bitstream_circuit":
            raise TaskValidationError(f"BTECEngineAdapter does not support task_type={task.task_type!r}")
        models = task.input_schema.get("models", ["dna_f2.btec", "jet_a.btec"])
        if not isinstance(models, list) or not models:
            raise TaskValidationError("input_schema.models must be a non-empty list of .btec filenames")

    def execute(self, task: TaskSpec, context: RunContext) -> ModuleResult:
        t0 = time.perf_counter()
        btec_root = context.repo_root / "btec"
        synth_dir = btec_root / "src" / "synth"
        if str(synth_dir) not in sys.path:
            sys.path.insert(0, str(synth_dir))
        import btecfmt

        models = task.input_schema.get("models", ["dna_f2.btec", "jet_a.btec"])
        probe_rows = int(task.input_schema.get("probe_rows", 128))
        rng = np.random.default_rng(context.random_seed)

        loaded_info: List[Dict[str, Any]] = []
        ref_ok = 0
        total_bytes = 0
        for fname in models:
            context.check_budget()
            mpath = btec_root / "models" / fname
            if not mpath.exists():
                raise FileNotFoundError(f"Committed BTEC model missing: {mpath}")
            prog = btecfmt.load(mpath)
            nbytes = mpath.stat().st_size
            total_bytes += nbytes

            # Run exact NumPy reference evaluator on deterministic bit cells to verify runtime integrity
            cell_bytes = prog.input_bits // 8
            probe = rng.integers(0, 256, size=(probe_rows, cell_bytes), dtype=np.uint8)
            t_eval0 = time.perf_counter()
            sc = btecfmt.scores(prog, probe, chunk=probe_rows)
            preds = sc.argmax(axis=1)
            eval_ms = (time.perf_counter() - t_eval0) * 1e3
            valid_shape = sc.shape == (probe_rows, prog.classes) and bool(np.all((preds >= 0) & (preds < prog.classes)))
            if valid_shape:
                ref_ok += 1

            loaded_info.append(
                {
                    "file": fname,
                    "size_bytes": nbytes,
                    "schema": prog.schema,
                    "input_bits": int(prog.input_bits),
                    "classes": int(prog.classes),
                    "n_frames": int(prog.n_frames),
                    "n_vec": int(len(prog.vec)),
                    "n_pool": int(len(prog.pool)),
                    "n_scal": int(len(prog.scal)),
                    "ref_eval_ok": valid_shape,
                    "ref_eval_ms_for_probe": round(eval_ms, 2),
                }
            )

        # Load recorded M4 benchmark report results (explicitly tagged as historical M4 report evidence, NOT re-timed here)
        recorded_tradeoffs: Dict[str, Any] = {}
        res_dir = btec_root / "results"
        for key, fn in (("dna_bench", "bench_dna.json"), ("jet_bench", "bench_jets.json"), ("audit", "audit.json")):
            p = res_dir / fn
            if p.exists():
                try:
                    recorded_tradeoffs[key] = json.loads(p.read_text(encoding="utf-8"))
                except Exception:
                    pass

        return ModuleResult(
            status="ok",
            module=self.name,
            module_version=self.version,
            backend=context.backend,
            output={
                "models": loaded_info,
                "recorded_m4_tradeoffs_note": "DNA: 80.55% vs 82.90% FP32 CNN (-2.35 pts, 94.6x throughput); Jets: 74.23% vs 75.15% FP32 MLP (-0.92 pts, 3.8x vs hls4ml MLP); 0 FP instructions in compiled M4 kernels.",
                "has_recorded_results": sorted(recorded_tradeoffs.keys()),
            },
            metrics={
                "models_loaded": len(loaded_info),
                "reference_eval_ok": 1 if ref_ok == len(loaded_info) else 0,
                "total_model_bytes": total_bytes,
                "max_model_kb": round(max(m["size_bytes"] for m in loaded_info) / 1024.0, 2),
                "recorded_dna_acc_delta_pts": -2.35,
                "recorded_jet_acc_delta_pts": -0.92,
            },
            elapsed_seconds=round(time.perf_counter() - t0, 4),
        )
