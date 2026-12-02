"""Layer 5: Execution Backend abstraction and cross-backend equivalence verification."""
from __future__ import annotations

import dataclasses
import shutil
import subprocess
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np


@dataclasses.dataclass
class BackendInfo:
    name: str
    available: bool
    details: Dict[str, Any] = dataclasses.field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return dataclasses.asdict(self)


class BackendRegistry:
    """Probes and manages execution backends (Python/NumPy, PyTorch CPU/CUDA, CUDA ext, Rust, Lean 4)."""

    def __init__(self, repo_root: Optional[Path] = None) -> None:
        self.repo_root = repo_root or Path(__file__).resolve().parents[2]
        self._backends: Dict[str, BackendInfo] = {}
        self.refresh()

    def refresh(self) -> Dict[str, BackendInfo]:
        self._backends = {
            "python_numpy": self._probe_numpy(),
            "torch_cpu": self._probe_torch_cpu(),
            "torch_cuda": self._probe_torch_cuda(),
            "hyperworld_cuda": self._probe_hyperworld_cuda(),
            "rust_hw": self._probe_rust_hw(),
            "lean4": self._probe_lean4(),
        }
        return dict(self._backends)

    def _probe_numpy(self) -> BackendInfo:
        return BackendInfo("python_numpy", True, {"numpy": np.__version__})

    def _probe_torch_cpu(self) -> BackendInfo:
        try:
            import torch

            return BackendInfo("torch_cpu", True, {"torch": torch.__version__})
        except Exception as e:
            return BackendInfo("torch_cpu", False, {"error": str(e)})

    def _probe_torch_cuda(self) -> BackendInfo:
        try:
            import torch

            avail = bool(torch.cuda.is_available())
            details: Dict[str, Any] = {"torch": torch.__version__}
            if avail:
                details["device"] = torch.cuda.get_device_name(0)
                details["vram_gb"] = round(torch.cuda.get_device_properties(0).total_memory / (2**30), 2)
            return BackendInfo("torch_cuda", avail, details)
        except Exception as e:
            return BackendInfo("torch_cuda", False, {"error": str(e)})

    def _probe_hyperworld_cuda(self) -> BackendInfo:
        try:
            from hyperworld import cuda as hwc

            avail = bool(hwc.available())
            return BackendInfo("hyperworld_cuda", avail, {"fused_extension": avail})
        except Exception as e:
            return BackendInfo("hyperworld_cuda", False, {"error": str(e)})

    def _probe_rust_hw(self) -> BackendInfo:
        exe_candidates = [
            self.repo_root / "rust" / "target" / "release" / "hw.exe",
            self.repo_root / "rust" / "target" / "release" / "hw",
        ]
        exe = next((p for p in exe_candidates if p.exists()), None)
        lib_avail = False
        try:
            from hyperworld import rust as hwr

            lib_avail = bool(hwr.available())
        except Exception:
            lib_avail = False
        return BackendInfo(
            "rust_hw",
            bool(exe is not None or lib_avail),
            {
                "cli_path": exe.relative_to(self.repo_root).as_posix() if exe else None,
                "cdylib_available": lib_avail,
            },
        )

    def _probe_lean4(self) -> BackendInfo:
        lake = shutil.which("lake")
        lean = shutil.which("lean")
        proj = self.repo_root / "hyperworld_lean"
        avail = bool(lake and lean and proj.exists())
        version = None
        if lean:
            try:
                version = subprocess.check_output([lean, "--version"], text=True, timeout=5).strip()
            except Exception:
                version = None
        return BackendInfo(
            "lean4",
            avail,
            {
                "lake_found": bool(lake),
                "lean_found": bool(lean),
                "version": version,
                "project": "hyperworld_lean",
            },
        )

    def get(self, name: str) -> BackendInfo:
        if name not in self._backends:
            raise KeyError(f"Unknown backend '{name}'")
        return self._backends[name]

    def summary(self) -> Dict[str, Dict[str, Any]]:
        return {k: v.to_dict() for k, v in self._backends.items()}

    def select(self, supported: List[str], preferred: Optional[str] = None) -> str:
        """Select the highest-priority available backend from a module's supported list."""
        if preferred and preferred in supported and preferred in self._backends and self._backends[preferred].available:
            return preferred
        for cand in supported:
            if cand in self._backends and self._backends[cand].available:
                return cand
        return supported[0] if supported else "python_numpy"

    def verify_quaternion_scan_parity(self, batch: int = 4, seq_len: int = 32, channels: int = 4, seed: int = 0) -> Dict[str, Any]:
        """Verify semantic invariance across available quaternion-scan backends (Python/Torch/CUDA/Rust).

        Strategic Master Plan §2.2 Layer 5: switching backends must never alter algorithm semantics.
        """
        rng = np.random.default_rng(seed)
        q = rng.standard_normal((batch, seq_len, channels, 4)).astype(np.float64)
        q /= np.linalg.norm(q, axis=-1, keepdims=True)

        # Exact sequential NumPy reference in float64
        from hyperworld.qtrack import qm

        ref = np.zeros_like(q)
        ref[:, 0] = q[:, 0]
        for t in range(1, seq_len):
            ref[:, t] = qm(q[:, t], ref[:, t - 1])

        checks: Dict[str, Any] = {"reference": "numpy_f64_sequential", "shape": [batch, seq_len, channels, 4], "backends": {}}
        all_ok = True

        if self._backends["torch_cpu"].available:
            import torch
            from hyperworld.algebra import qmul
            from hyperworld.scan import prefix_scan

            qt = torch.from_numpy(q)
            out_t = prefix_scan(qt, lambda later, earlier: qmul(later, earlier)).numpy()
            err = float(np.max(np.abs(out_t - ref)))
            ok = err < 1e-12
            checks["backends"]["torch_cpu_f64"] = {"max_abs_err": err, "passed": ok}
            all_ok = all_ok and ok

        if self._backends["torch_cuda"].available:
            import torch
            from hyperworld.algebra import qmul
            from hyperworld.scan import prefix_scan

            qt = torch.from_numpy(q.astype(np.float32)).cuda()
            out_c = prefix_scan(qt, lambda later, earlier: qmul(later, earlier)).cpu().numpy()
            err = float(np.max(np.abs(out_c - ref)))
            ok = err < 1e-4
            checks["backends"]["torch_cuda_f32"] = {"max_abs_err": err, "passed": ok}
            all_ok = all_ok and ok

        if self._backends["hyperworld_cuda"].available and self._backends["torch_cuda"].available:
            import torch
            from hyperworld import cuda as hwc

            qt = torch.from_numpy(q.astype(np.float64)).cuda().contiguous()
            out_ext = hwc.prefix_product(qt).cpu().numpy()
            err = float(np.max(np.abs(out_ext - ref)))
            ok = err < 1e-12
            checks["backends"]["hyperworld_cuda_f64"] = {"max_abs_err": err, "passed": ok}
            all_ok = all_ok and ok

        if self._backends["rust_hw"].details.get("cdylib_available"):
            from hyperworld import rust as hwr

            out_r = hwr.prefix_product(q)
            err = float(np.max(np.abs(out_r - ref)))
            ok = err < 1e-12
            checks["backends"]["rust_f64"] = {"max_abs_err": err, "passed": ok}
            all_ok = all_ok and ok

        checks["all_passed"] = all_ok
        return checks
