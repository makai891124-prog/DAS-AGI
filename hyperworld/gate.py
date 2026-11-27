"""Reality-First decision gates.

``kernel_gate`` ports the thresholds of H2Q-MicroStream's ``CUDA_EXT_DECISION`` protocol
(f5be546): a faster kernel is adopted only if it changes the loss by at most ``loss_delta_max``,
is at least ``tps_ratio_min`` times faster, regresses p99 latency by at most ``p99_regress_max``
and uses at most ``extra_mem_mb_max`` extra memory.  ``claim_gate`` is the analogous rule for an
experimental claim "variant beats control": every seed must be available and the bootstrap
confidence interval of the paired difference must exclude zero.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np


@dataclass(frozen=True)
class KernelThresholds:
    loss_delta_max: float = 0.05
    tps_ratio_min: float = 1.10
    p99_regress_max: float = 0.20
    extra_mem_mb_max: float = 50.0


def kernel_gate(baseline: dict, candidate: dict, th: KernelThresholds = KernelThresholds()) -> dict:
    checks = {
        "loss_delta": float(abs(candidate["loss"] - baseline["loss"])),
        "tps_ratio": float(candidate["tps"] / baseline["tps"]),
        "p99_regress": float(candidate["p99_ms"] / baseline["p99_ms"] - 1.0),
        "extra_mem_mb": float(candidate.get("mem_mb", 0.0) - baseline.get("mem_mb", 0.0)),
    }
    passed = {
        "loss_delta": bool(checks["loss_delta"] <= th.loss_delta_max),
        "tps_ratio": bool(checks["tps_ratio"] >= th.tps_ratio_min),
        "p99_regress": bool(checks["p99_regress"] <= th.p99_regress_max),
        "extra_mem_mb": bool(checks["extra_mem_mb"] <= th.extra_mem_mb_max),
    }
    return {
        "verdict": "SWITCH" if all(passed.values()) else "KEEP_BASELINE",
        "checks": checks,
        "passed": passed,
        "thresholds": asdict(th),
    }


def bootstrap_ci(x, n_boot: int = 10000, alpha: float = 0.05, seed: int = 0) -> tuple[float, float, float]:
    x = np.asarray(x, dtype=float)
    rng = np.random.default_rng(seed)
    means = rng.choice(x, (n_boot, x.size), replace=True).mean(1)
    return float(x.mean()), float(np.quantile(means, alpha / 2)), float(np.quantile(means, 1 - alpha / 2))


def claim_gate(control, variant, lower_is_better: bool = True, min_seeds: int = 3) -> dict:
    """Paired (by seed) claim gate: ACCEPT only if the CI of (control - variant) excludes 0 in the right direction."""
    c, v = np.asarray(control, float), np.asarray(variant, float)
    if c.size != v.size:
        raise ValueError("paired gate needs one control and one variant value per seed")
    diff = (c - v) if lower_is_better else (v - c)
    mean, lo, hi = bootstrap_ci(diff)
    if c.size < min_seeds:
        verdict = "INSUFFICIENT_SEEDS"
    elif lo > 0:
        verdict = "ACCEPT"
    elif hi < 0:
        verdict = "REJECT_WORSE"
    else:
        verdict = "INCONCLUSIVE"
    return {"verdict": verdict, "improvement_mean": mean, "ci95": [lo, hi], "n": int(c.size)}
