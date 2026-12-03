"""M9 Adapter: Lean 4 Formal Verification Pipeline (lake build + Axiom audit + zero-sorry scan)."""
from __future__ import annotations

import re
import shutil
import subprocess
import time
from pathlib import Path
from typing import Any, Dict, List

from ..contracts import EvidenceLevel, ModuleResult, RunContext, TaskSpec, TaskValidationError
from ..registry import DASModule

STANDARD_AXIOMS = frozenset({"propext", "Classical.choice", "Quot.sound"})


class LeanVerificationAdapter(DASModule):
    """Executes real Lean 4 builds and axiom/sorry audits on hyperworld_lean."""

    name = "lean_verifier"
    version = "0.1.0"
    default_evidence_level = EvidenceLevel.L4

    def capabilities(self) -> Dict[str, Any]:
        return {
            "task_types": ["formal_verification"],
            "representations": ["lean4_core_kernel"],
            "backends": ["lean4"],
            "limitations": [
                "Formalizes exact algebraic identities over CommRing / Rat and finite Q8/V4 tracking invariants only.",
                "Does NOT formalize floating-point rounding over R, 2I/A5/S5 tables, neural training dynamics, or continuum depth bounds.",
            ],
        }

    def validate_input(self, task: TaskSpec) -> None:
        if task.task_type != "formal_verification":
            raise TaskValidationError(f"LeanVerificationAdapter does not support task_type={task.task_type!r}")
        if not task.input_schema.get("project_dir"):
            raise TaskValidationError("input_schema.project_dir is required (e.g. 'hyperworld_lean')")

    def execute(self, task: TaskSpec, context: RunContext) -> ModuleResult:
        t0 = time.perf_counter()
        proj_rel = str(task.input_schema["project_dir"])
        proj_dir = (context.repo_root / proj_rel).resolve()
        if not proj_dir.exists():
            return ModuleResult(
                status="error",
                module=self.name,
                module_version=self.version,
                backend=context.backend,
                error=f"Lean project directory not found: {proj_dir}",
                elapsed_seconds=round(time.perf_counter() - t0, 4),
            )

        # 1. Source audit: count sorry / admit / native_decide / custom axiom across .lean files
        lean_files = sorted(p for p in proj_dir.rglob("*.lean") if ".lake" not in p.parts)
        sorry_hits: List[str] = []
        admit_hits: List[str] = []
        native_decide_hits: List[str] = []
        custom_axiom_hits: List[str] = []

        for lf in lean_files:
            text = lf.read_text(encoding="utf-8", errors="ignore")
            # Strip Lean block comments (/- ... -/) and line comments (-- ...) before token scan
            no_block = re.sub(r"/-.*?-/", "", text, flags=re.DOTALL)
            cleaned = "\n".join(line.split("--", 1)[0] for line in no_block.splitlines())
            rel = str(lf.relative_to(proj_dir))
            if re.search(r"\bsorry\b", cleaned):
                sorry_hits.append(rel)
            if re.search(r"\badmit\b", cleaned):
                admit_hits.append(rel)
            if re.search(r"\bnative_decide\b", cleaned):
                native_decide_hits.append(rel)
            if re.search(r"^\s*axiom\b", cleaned, flags=re.MULTILINE):
                custom_axiom_hits.append(rel)

        lake_exe = shutil.which("lake")
        if not lake_exe:
            return ModuleResult(
                status="error",
                module=self.name,
                module_version=self.version,
                backend=context.backend,
                error="Lean 4 `lake` executable not found on PATH",
                elapsed_seconds=round(time.perf_counter() - t0, 4),
            )

        # 2. Run `lake build`
        timeout = max(10.0, float(context.budget.get("max_seconds", 120.0)) - context.elapsed_seconds())
        build_proc = subprocess.run(
            [lake_exe, "build"],
            cwd=str(proj_dir),
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout,
        )
        build_ok = build_proc.returncode == 0

        # 3. Run `lake env lean HyperWorld/Axioms.lean` if requested and present
        theorems: List[Dict[str, Any]] = []
        nonstandard_axioms: List[str] = []
        axioms_file = proj_dir / "HyperWorld" / "Axioms.lean"
        axioms_ok = True
        if build_ok and task.input_schema.get("check_axioms", True) and axioms_file.exists():
            ax_proc = subprocess.run(
                [lake_exe, "env", "lean", "HyperWorld/Axioms.lean"],
                cwd=str(proj_dir),
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=timeout,
            )
            axioms_ok = ax_proc.returncode == 0
            for line in (ax_proc.stdout + "\n" + ax_proc.stderr).splitlines():
                m_dep = re.match(r"^'([^']+)' depends on axioms: \[(.*)\]", line.strip())
                m_none = re.match(r"^'([^']+)' does not depend on any axioms", line.strip())
                if m_dep:
                    tname = m_dep.group(1)
                    axs = [a.strip() for a in m_dep.group(2).split(",") if a.strip()]
                    theorems.append({"theorem": tname, "axioms": axs})
                    for a in axs:
                        if a not in STANDARD_AXIOMS:
                            nonstandard_axioms.append(f"{tname}:{a}")
                elif m_none:
                    theorems.append({"theorem": m_none.group(1), "axioms": []})

        status = "ok" if (build_ok and axioms_ok) else "error"
        err = None if status == "ok" else (build_proc.stderr or build_proc.stdout)[-400:]
        return ModuleResult(
            status=status,
            module=self.name,
            module_version=self.version,
            backend="lean4",
            output={
                "project_dir": proj_rel,
                "lean_files": [str(f.relative_to(proj_dir)) for f in lean_files],
                "build_stdout": build_proc.stdout.strip(),
                "sorry_files": sorry_hits,
                "admit_files": admit_hits,
                "native_decide_files": native_decide_hits,
                "custom_axiom_files": custom_axiom_hits,
                "nonstandard_axioms": nonstandard_axioms,
                "theorems": theorems,
            },
            metrics={
                "build_ok": 1 if build_ok else 0,
                "axioms_ok": 1 if (axioms_ok and not nonstandard_axioms) else 0,
                "sorry_count": len(sorry_hits) + len(admit_hits),
                "native_decide_count": len(native_decide_hits),
                "custom_axiom_count": len(custom_axiom_hits),
                "theorem_count": len(theorems),
            },
            error=err,
            elapsed_seconds=round(time.perf_counter() - t0, 4),
        )

    def evidence_level_for(self, task: TaskSpec, result: ModuleResult) -> EvidenceLevel:
        if (
            result.status == "ok"
            and result.metrics.get("build_ok") == 1
            and result.metrics.get("axioms_ok") == 1
            and result.metrics.get("sorry_count") == 0
        ):
            return EvidenceLevel.L4
        return EvidenceLevel.L0
