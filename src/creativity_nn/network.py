"""
Compositional Assembly Network - JAX/Flax Implementation

Main network that orchestrates all modality-specific encoders, cross-modal
fusion via quantum superposition, geometric constraint alignment, and
recursive composition assembly.
"""

from typing import Dict

import jax
import jax.numpy as jnp
import flax.linen as nn

from .config import AssemblyConfig
from .nodes import (
    CrystallineVisionTransformer,
    GeometricConstraintBERT,
    RecursiveCompositionCodeBERT,
    QuantumSuperpositionLayer,
    GeometricConstraintLayer,
    RecursiveCompositionLayer,
)


class CompositionalAssemblyNetwork(nn.Module):
    """Main Compositional Assembly Network for Multi-modal Learning.

    Orchestrates image, text, and code encoders with cross-modal fusion,
    constraint alignment, and final assembly into a unified representation.

    Architecture: 100M parameters total across 3 encoders + fusion layers.
    """

    config: AssemblyConfig = None

    def setup(self):
        config = self.config or AssemblyConfig()

        # Modality-specific encoders
        self.image_encoder = CrystallineVisionTransformer(config=config, name="image_encoder")
        self.text_encoder = GeometricConstraintBERT(config=config, name="text_encoder")
        self.code_encoder = RecursiveCompositionCodeBERT(config=config, name="code_encoder")

        # Cross-modal fusion (quantum superposition on concatenated features)
        self.cross_modal_fusion = QuantumSuperpositionLayer(
            dim=config.hidden_dim * 3,
            num_states=config.superposition_states * 2,  # Double states for cross-modal
            temperature=config.coherence_temperature,
            name="cross_modal_fusion",
        )

        # Cross-modal constraint alignment
        self.constraint_alignment = GeometricConstraintLayer(
            dim=config.hidden_dim * 3,
            constraint_space=config.constraint_space,
            curvature=config.curvature,
            name="constraint_alignment",
        )

        # Final assembly layers
        self.final_recursive = RecursiveCompositionLayer(
            dim=config.hidden_dim * 3,
            depth=config.composition_depth,
            name="final_recursive",
        )
        self.final_dense = nn.Dense(config.hidden_dim, name="final_dense")
        self.final_norm = nn.LayerNorm(name="final_norm")

        # Cross-modal projection heads
        self.projection_names = [
            "image_to_text", "text_to_code", "code_to_image",
            "image_to_code", "text_to_image", "code_to_text",
        ]
        self.projections = {
            name: nn.Dense(config.hidden_dim, name=f"proj_{name}")
            for name in self.projection_names
        }

    def __call__(
        self,
        images: jnp.ndarray,
        text_input_ids: jnp.ndarray,
        text_attention_mask: jnp.ndarray,
        code_input_ids: jnp.ndarray,
        code_attention_mask: jnp.ndarray,
        deterministic: bool = True,
    ) -> Dict[str, jnp.ndarray]:
        """Forward pass through the complete network.

        Args:
            images: Image tensor [batch, H, W, C] (NHWC format for JAX).
            text_input_ids: Text token IDs [batch, text_seq_len].
            text_attention_mask: Text attention mask [batch, text_seq_len].
            code_input_ids: Code token IDs [batch, code_seq_len].
            code_attention_mask: Code attention mask [batch, code_seq_len].
            deterministic: If True, disable dropout.

        Returns:
            Dict with keys: modality_features, transfer_features, fused_features.
        """
        config = self.config or AssemblyConfig()

        # Encode modalities
        image_features = self.image_encoder(images, deterministic=deterministic)
        text_features = self.text_encoder(
            text_input_ids, text_attention_mask, deterministic=deterministic
        )
        code_features = self.code_encoder(
            code_input_ids, code_attention_mask, deterministic=deterministic
        )

        modality_features = {
            "image": image_features,
            "text": text_features,
            "code": code_features,
        }

        # Cross-modal transfer projections
        transfer_features = {}
        for proj_name in self.projection_names:
            source = proj_name.split("_to_")[0]
            if source in modality_features:
                transfer_features[proj_name] = self.projections[proj_name](
                    modality_features[source]
                )

        # Fusion: concatenate modality features
        concatenated = jnp.concatenate(
            [image_features, text_features, code_features], axis=-1
        )

        # Cross-modal fusion via quantum superposition
        fused = self.cross_modal_fusion(concatenated)

        # Geometric constraint alignment
        aligned = self.constraint_alignment(fused)

        # Final assembly
        assembled = self.final_recursive(aligned)
        assembled = self.final_dense(assembled)
        assembled = self.final_norm(assembled)

        return {
            "modality_features": modality_features,
            "transfer_features": transfer_features,
            "fused_features": assembled,
        }

    def count_parameters(self, params) -> Dict[str, int]:
        """Count parameters in each component from a params dict."""
        def _count(p):
            return sum(x.size for x in jax.tree_util.tree_leaves(p))

        counts = {}
        for key in params.get("params", params):
            counts[key] = _count(params.get("params", params)[key])
        counts["total"] = sum(counts.values())
        return counts
