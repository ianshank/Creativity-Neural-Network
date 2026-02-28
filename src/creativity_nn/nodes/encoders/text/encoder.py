"""
Geometric Constraint BERT - JAX/Flax Implementation

Text encoder that wraps FlaxBERT with alternating geometric constraint
and quantum superposition layers for constrained language understanding.
Processes tokenized text into 768-dim feature vectors.
"""

import jax
import jax.numpy as jnp
import flax.linen as nn

from ...geometric_constraint.layer import GeometricConstraintLayer
from ...quantum_superposition.layer import QuantumSuperpositionLayer
from ....config import AssemblyConfig


class TextEmbedding(nn.Module):
    """Learned text embedding layer (standalone, no HuggingFace dependency)."""

    vocab_size: int = 30522  # BERT vocab size
    hidden_dim: int = 768
    max_length: int = 512

    @nn.compact
    def __call__(self, input_ids: jnp.ndarray) -> jnp.ndarray:
        token_embed = nn.Embed(self.vocab_size, self.hidden_dim, name="token_embed")(
            input_ids
        )
        pos_embed = self.param(
            "pos_embed",
            nn.initializers.normal(stddev=0.02),
            (1, self.max_length, self.hidden_dim),
        )
        seq_len = input_ids.shape[1]
        return token_embed + pos_embed[:, :seq_len, :]


class GeometricConstraintBERT(nn.Module):
    """Geometric Constraint BERT for text encoding.

    Uses learned text embeddings followed by alternating geometric constraint
    and quantum superposition layers.

    Architecture: 35M parameters, 6 alternating layers, hyperbolic space.
    """

    config: AssemblyConfig

    @nn.compact
    def __call__(
        self,
        input_ids: jnp.ndarray,
        attention_mask: jnp.ndarray,
        deterministic: bool = True,
    ) -> jnp.ndarray:
        """Forward pass through geometric constraint BERT.

        Args:
            input_ids: Token IDs [batch, seq_len].
            attention_mask: Mask [batch, seq_len] (1 for real tokens, 0 for padding).
            deterministic: If True, disable dropout.

        Returns:
            Feature vector of shape [batch, hidden_dim].
        """
        config = self.config

        # Text embedding
        x = TextEmbedding(
            hidden_dim=config.hidden_dim,
            name="text_embedding",
        )(input_ids)

        # Apply geometric constraint and superposition layers alternately (6 each)
        num_layers = 6
        for i in range(num_layers):
            x = GeometricConstraintLayer(
                dim=config.hidden_dim,
                constraint_space=config.constraint_space,
                curvature=config.curvature,
                name=f"geometric_{i}",
            )(x)
            x = QuantumSuperpositionLayer(
                dim=config.hidden_dim,
                num_states=config.superposition_states,
                temperature=config.coherence_temperature,
                name=f"superposition_{i}",
            )(x)

        # Attention-masked pooling
        mask_expanded = jnp.expand_dims(attention_mask, -1)  # [B, seq, 1]
        sum_embeddings = jnp.sum(x * mask_expanded, axis=1)
        sum_mask = jnp.sum(mask_expanded, axis=1)
        x = sum_embeddings / (sum_mask + 1e-8)

        # Final projection
        x = nn.Dense(config.hidden_dim, name="final_projection")(x)

        return x
