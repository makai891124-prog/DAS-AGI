"""Multi-substrate algebraic quantum router, exact Z[omega, 1/sqrt(2)] encoded engine,
Lean-verified field-chain zero-point controller, and cellular perception macro-system.
"""

from .encoded_ring import (
    DyadicZOmega,
    EncodedUnitaryMatrix,
    FloatToEncodedBridge,
    ZOmega,
    ZSqrt2,
    associative_tree_reduce_encoded,
    encoded_gate_1q,
    encoded_gate_2q,
)
from .macro_system import (
    CellConfig,
    CellularQuantumMacroSystem,
    PerceptionTelemetry,
    ZeroPointFieldController,
)
from .router import (
    AdaptiveMPSSimulator,
    BitSlicedCliffordTableau,
    CircuitSpec,
    ExecutionReport,
    QuantumRouter,
    Substrate,
)

__all__ = [
    "ZSqrt2",
    "ZOmega",
    "DyadicZOmega",
    "EncodedUnitaryMatrix",
    "FloatToEncodedBridge",
    "associative_tree_reduce_encoded",
    "encoded_gate_1q",
    "encoded_gate_2q",
    "Substrate",
    "CircuitSpec",
    "ExecutionReport",
    "BitSlicedCliffordTableau",
    "AdaptiveMPSSimulator",
    "QuantumRouter",
    "ZeroPointFieldController",
    "CellConfig",
    "PerceptionTelemetry",
    "CellularQuantumMacroSystem",
]
