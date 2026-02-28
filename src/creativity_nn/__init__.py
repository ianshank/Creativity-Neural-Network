"""
Creativity Neural Network - 100M Parameter Multi-modal Architecture (JAX/Flax)

A compositional assembly network for image-text-code processing with unique
mathematical principles including crystalline lattice structures, geometric
constraints, quantum superposition, and recursive composition.

Key Features:
- 100M parameter multi-modal architecture
- Crystalline lattice-based transformations
- Geometric constraint satisfaction
- Quantum superposition fusion
- Recursive compositional learning
- Cross-modal constraint transfer
- Built on JAX/Flax for high-performance computation
"""

__version__ = "0.2.0"
__author__ = "MangoMAS Team"
__email__ = "mangomas@example.com"

from .config import AssemblyConfig

from .nodes import (
    CrystallineLatticeLayer,
    GeometricConstraintLayer,
    QuantumSuperpositionLayer,
    RecursiveCompositionLayer,
    CrystallineVisionTransformer,
    GeometricConstraintBERT,
    RecursiveCompositionCodeBERT,
)

from .network import CompositionalAssemblyNetwork

from .utils import (
    load_config,
    save_model,
    load_model,
    create_sample_data,
)

__all__ = [
    "AssemblyConfig",
    "CompositionalAssemblyNetwork",
    "CrystallineLatticeLayer",
    "GeometricConstraintLayer",
    "QuantumSuperpositionLayer",
    "RecursiveCompositionLayer",
    "CrystallineVisionTransformer",
    "GeometricConstraintBERT",
    "RecursiveCompositionCodeBERT",
    "load_config",
    "save_model",
    "load_model",
    "create_sample_data",
]
