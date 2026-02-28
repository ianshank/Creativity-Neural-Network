"""
Recursive Composition CodeBERT - JAX/Flax Implementation

Code encoder that wraps learned code embeddings with recursive composition layers
followed by cubic crystalline lattice layers for code structure understanding.
Processes tokenized source code into 768-dim feature vectors.
"""

import jax
import jax.numpy as jnp
import flax.linen as nn

from ...recursive_composition.layer import RecursiveCompositionLayer
from ...crystalline_lattice.layer import CrystallineLatticeLayer
from ....config import AssemblyConfig


class CodeEmbedding(nn.Module):
    """Learned code embedding layer (standalone, no HuggingFace dependency)."""

    vocab_size: int = 50265  # CodeBERT vocab size
    hidden_dim: int = 768
    max_length: int = 1024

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


class RecursiveCompositionCodeBERT(nn.Module):
    """Recursive Composition CodeBERT for code encoding.

    Uses learned code embeddings followed by recursive composition layers
    and cubic crystalline lattice layers.

    Architecture: 35M parameters, 8 recursive + 4 cubic crystalline layers.
    """

    config: AssemblyConfig

    @nn.compact
    def __call__(
        self,
        input_ids: jnp.ndarray,
        attention_mask: jnp.ndarray,
        deterministic: bool = True,
    ) -> jnp.ndarray:
        """Forward pass through recursive composition CodeBERT.

        Args:
            input_ids: Token IDs [batch, seq_len].
            attention_mask: Mask [batch, seq_len] (1 for real tokens, 0 for padding).
            deterministic: If True, disable dropout.

        Returns:
            Feature vector of shape [batch, hidden_dim].
        """
        config = self.config

        # Code embedding
        x = CodeEmbedding(
            hidden_dim=config.hidden_dim,
            name="code_embedding",
        )(input_ids)

        # Apply recursive composition layers (8 layers)
        for i in range(8):
            x = RecursiveCompositionLayer(
                dim=config.hidden_dim,
                depth=config.composition_depth,
                decomposition_layers=config.decomposition_layers,
                name=f"recursive_{i}",
            )(x)

        # Apply cubic crystalline structure layers (4 layers)
        for i in range(4):
            x = CrystallineLatticeLayer(
                dim=config.hidden_dim,
                lattice_type="cubic",
                lattice_dims=config.lattice_dimensions,
                name=f"crystalline_{i}",
            )(x)

        # Attention-masked pooling
        mask_expanded = jnp.expand_dims(attention_mask, -1)  # [B, seq, 1]
        sum_embeddings = jnp.sum(x * mask_expanded, axis=1)
        sum_mask = jnp.sum(mask_expanded, axis=1)
        x = sum_embeddings / (sum_mask + 1e-8)

        # Final projection
        x = nn.Dense(config.hidden_dim, name="final_projection")(x)

        return x
