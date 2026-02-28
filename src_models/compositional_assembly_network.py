"""
Backward-compatible import shim.

The implementation has moved to src/creativity_nn/. Import from there instead:

    from creativity_nn import CompositionalAssemblyNetwork, AssemblyConfig
    from creativity_nn.nodes import CrystallineLatticeLayer, GeometricConstraintLayer
"""

from creativity_nn.config import AssemblyConfig
from creativity_nn.network import CompositionalAssemblyNetwork
from creativity_nn.nodes import (
    CrystallineLatticeLayer,
    GeometricConstraintLayer,
    QuantumSuperpositionLayer,
    RecursiveCompositionLayer,
    CrystallineVisionTransformer,
    GeometricConstraintBERT,
    RecursiveCompositionCodeBERT,
)
