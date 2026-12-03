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
from .fan_factory import (
    BitSlicedGF2Solver,
    FactorResult,
    FanFactoryFactorer,
    SharedRationalStem,
    generate_semiprime_batch,
    is_probable_prime,
)
from .hybrid_llm import (
    NeuroAlgebraicHybridLLM,
    StandardCausalTransformerLLM,
    build_4q_circuit_vocab,
    generate_4q_token_labels_all_t,
)
from .macro_system import (
    CellConfig,
    CellularQuantumMacroSystem,
    PerceptionTelemetry,
    ZeroPointFieldController,
)
from .pauli_propagator import PauliPropagationEngine, build_heavy_hex_127q_edges
from .router import (
    AdaptiveMPSSimulator,
    BitSlicedCliffordTableau,
    CircuitSpec,
    ExecutionReport,
    QuantumRouter,
    Substrate,
)
from .so2n_fast import (
    SO2nFastQuenchSimulator,
    apply_rxx_chain_so2n,
    apply_ryy_chain_so2n,
    apply_rz_layer_so2n,
    covariance_from_so2n,
    parallel_so2n_scan,
    readout_z_from_so2n,
    readout_zz_all_pairs_from_cov,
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
    "PauliPropagationEngine",
    "build_heavy_hex_127q_edges",
    "SO2nFastQuenchSimulator",
    "apply_rz_layer_so2n",
    "apply_rxx_chain_so2n",
    "apply_ryy_chain_so2n",
    "readout_z_from_so2n",
    "covariance_from_so2n",
    "readout_zz_all_pairs_from_cov",
    "parallel_so2n_scan",
    "NeuroAlgebraicHybridLLM",
    "StandardCausalTransformerLLM",
    "build_4q_circuit_vocab",
    "generate_4q_token_labels_all_t",
    "BitSlicedGF2Solver",
    "SharedRationalStem",
    "FanFactoryFactorer",
    "FactorResult",
    "generate_semiprime_batch",
    "is_probable_prime",
]
