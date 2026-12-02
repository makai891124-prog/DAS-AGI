"""Adapter package connecting existing DAS-AGI subsystems to the Unified Runtime."""
from .btec_adapter import BTECEngineAdapter
from .dasmind_adapter import DASMindProposalAdapter
from .hyperworld_adapter import HyperWorldEngineAdapter
from .lean_adapter import LeanVerificationAdapter
from .spectral_adapter import SpectralEngineAdapter

__all__ = [
    "SpectralEngineAdapter",
    "HyperWorldEngineAdapter",
    "BTECEngineAdapter",
    "LeanVerificationAdapter",
    "DASMindProposalAdapter",
]
