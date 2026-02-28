"""
Configuration for Compositional Assembly Network

Centralized configuration dataclass used across all nodes and encoders.
"""

from dataclasses import dataclass


@dataclass
class AssemblyConfig:
    """Configuration for Compositional Assembly Network"""
    # Overall architecture
    total_parameters: int = 100_000_000
    hidden_dim: int = 768

    # Modality-specific parameters
    image_encoder_params: int = 30_000_000
    text_encoder_params: int = 35_000_000
    code_encoder_params: int = 35_000_000

    # Crystalline structure parameters
    crystalline_lattice_type: str = "hexagonal"
    lattice_dimensions: int = 6

    # Geometric constraint parameters
    constraint_space: str = "hyperbolic"
    curvature: float = -1.0
    manifold_dimension: int = 768

    # Quantum superposition parameters
    superposition_states: int = 8
    coherence_temperature: float = 0.1

    # Recursive composition parameters
    composition_depth: int = 5
    decomposition_layers: int = 3

    # Pre-trained model names (configurable, not hard-coded)
    bert_model_name: str = "bert-base-uncased"
    codebert_model_name: str = "microsoft/codebert-base"
