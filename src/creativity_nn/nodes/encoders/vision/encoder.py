"""
Crystalline Vision Transformer - JAX/Flax Implementation

Image encoder using patch embeddings, positional embeddings, and alternating
crystalline lattice layers with standard transformer encoder layers.
Processes 224x224 images into 768-dim feature vectors.
"""

import jax
import jax.numpy as jnp
import flax.linen as nn

from ...crystalline_lattice.layer import CrystallineLatticeLayer
from ....config import AssemblyConfig


class TransformerEncoderLayer(nn.Module):
    """Standard transformer encoder layer (Flax equivalent of PyTorch TransformerEncoderLayer)."""

    hidden_dim: int
    num_heads: int = 12
    mlp_ratio: float = 4.0
    dropout_rate: float = 0.1

    @nn.compact
    def __call__(self, x: jnp.ndarray, deterministic: bool = True) -> jnp.ndarray:
        # Self-attention with residual
        residual = x
        x = nn.LayerNorm()(x)
        x = nn.MultiHeadDotProductAttention(
            num_heads=self.num_heads,
            qkv_features=self.hidden_dim,
            deterministic=deterministic,
        )(x, x)
        x = nn.Dropout(rate=self.dropout_rate, deterministic=deterministic)(x)
        x = x + residual

        # FFN with residual
        residual = x
        x = nn.LayerNorm()(x)
        x = nn.Dense(int(self.hidden_dim * self.mlp_ratio))(x)
        x = nn.gelu(x)
        x = nn.Dropout(rate=self.dropout_rate, deterministic=deterministic)(x)
        x = nn.Dense(self.hidden_dim)(x)
        x = nn.Dropout(rate=self.dropout_rate, deterministic=deterministic)(x)
        x = x + residual

        return x


class CrystallineVisionTransformer(nn.Module):
    """Crystalline Vision Transformer for image encoding.

    Converts images to patch embeddings, then processes through alternating
    crystalline lattice and transformer encoder layers.

    Architecture: 30M parameters, 12 alternating layers, hexagonal lattice.
    """

    config: AssemblyConfig

    @nn.compact
    def __call__(
        self, x: jnp.ndarray, deterministic: bool = True
    ) -> jnp.ndarray:
        """Forward pass through crystalline vision transformer.

        Args:
            x: Image tensor of shape [batch, height, width, channels] (NHWC).
            deterministic: If True, disable dropout.

        Returns:
            Feature vector of shape [batch, hidden_dim].
        """
        config = self.config

        # Patch embedding: [B, H, W, C] -> [B, num_patches, hidden_dim]
        x = nn.Conv(
            features=config.hidden_dim,
            kernel_size=(16, 16),
            strides=(16, 16),
            name="patch_embed",
        )(x)
        batch_size, h, w, _channels = x.shape
        num_patches = h * w
        x = x.reshape(batch_size, num_patches, config.hidden_dim)

        # Positional embedding
        pos_embed = self.param(
            "pos_embed",
            nn.initializers.normal(stddev=0.02),
            (1, 196, config.hidden_dim),  # 14x14 = 196 patches for 224x224
        )
        x = x + pos_embed[:, :num_patches, :]

        # Apply crystalline and transformer layers alternately (12 each)
        num_layers = 12
        for i in range(num_layers):
            x = CrystallineLatticeLayer(
                dim=config.hidden_dim,
                lattice_type=config.crystalline_lattice_type,
                lattice_dims=config.lattice_dimensions,
                name=f"crystalline_{i}",
            )(x)
            x = TransformerEncoderLayer(
                hidden_dim=config.hidden_dim,
                num_heads=12,
                name=f"transformer_{i}",
            )(x, deterministic=deterministic)

        # Global average pooling
        x = jnp.mean(x, axis=1)  # [B, hidden_dim]

        # Final projection
        x = nn.Dense(config.hidden_dim, name="final_projection")(x)

        return x
