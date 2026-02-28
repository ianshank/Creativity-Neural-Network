"""
Backward-compatible re-export shim.

All classes have moved to their own modules under creativity_nn.nodes and creativity_nn.network.
This file preserves the original import paths so existing code continues to work:

    from creativity_nn.models import CrystallineLatticeLayer  # still works
"""

from .config import AssemblyConfig
from .nodes.crystalline_lattice.layer import CrystallineLatticeLayer
from .nodes.geometric_constraint.layer import GeometricConstraintLayer
from .nodes.quantum_superposition.layer import QuantumSuperpositionLayer
from .nodes.recursive_composition.layer import RecursiveCompositionLayer
from .nodes.encoders.vision.encoder import CrystallineVisionTransformer
from .nodes.encoders.text.encoder import GeometricConstraintBERT
from .nodes.encoders.code.encoder import RecursiveCompositionCodeBERT
from .network import CompositionalAssemblyNetwork

__all__ = [
    "AssemblyConfig",
    "CrystallineLatticeLayer",
    "GeometricConstraintLayer",
    "QuantumSuperpositionLayer",
    "RecursiveCompositionLayer",
    "CrystallineVisionTransformer",
    "GeometricConstraintBERT",
    "RecursiveCompositionCodeBERT",
    "CompositionalAssemblyNetwork",
]
