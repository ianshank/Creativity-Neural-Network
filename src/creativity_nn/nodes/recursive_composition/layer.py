"""
Recursive Composition Layer - JAX/Flax Implementation

Hierarchical decomposition and recomposition through learned recursive processing.
Decomposes inputs into components at multiple depth levels, then recomposes with
learned recursive weights.
"""

from typing import List

import jax
import jax.numpy as jnp
import flax.linen as nn


class RecursiveCompositionLayer(nn.Module):
    """Recursive composition for hierarchical decomposition.

    Applies iterative decompose-then-compose steps over multiple depth levels,
    combining all levels with learned importance weights.
    """

    dim: int
    depth: int = 5
    decomposition_layers: int = 3

    @nn.compact
    def __call__(self, x: jnp.ndarray) -> jnp.ndarray:
        """Apply recursive composition.

        Args:
            x: Input tensor of shape [..., dim].

        Returns:
            Recursively composed tensor of same shape as input.
        """
        # Recursive weights for combining depth levels
        recursive_weights = self.param(
            "recursive_weights",
            lambda rng, shape: jnp.ones(shape) / shape[0],
            (self.depth,),
        )

        current = x
        recursive_outputs = []

        for depth_level in range(self.depth):
            # Decompose into components
            components = self._decompose(current, depth_level)

            # Compose back
            composed = self._compose(components, depth_level)

            recursive_outputs.append(composed)
            current = composed

        # Combine all recursive outputs with learned weights
        final_output = sum(
            output * recursive_weights[i]
            for i, output in enumerate(recursive_outputs)
        )

        return final_output

    def _decompose(self, x: jnp.ndarray, level: int) -> List[jnp.ndarray]:
        """Decompose input into components using level-specific networks."""
        components = []
        for i in range(self.decomposition_layers):
            bottleneck = max(self.dim // (2**i), 64)
            component = nn.Dense(bottleneck, name=f"decomp_{level}_{i}_down")(x)
            component = nn.relu(component)
            component = nn.Dense(self.dim, name=f"decomp_{level}_{i}_up")(component)
            components.append(component)
        return components

    def _compose(self, components: List[jnp.ndarray], level: int) -> jnp.ndarray:
        """Compose decomposed components back together."""
        concatenated = jnp.concatenate(components, axis=-1)
        composed = nn.Dense(
            self.dim * 2, name=f"compose_{level}_hidden"
        )(concatenated)
        composed = nn.relu(composed)
        composed = nn.Dense(self.dim, name=f"compose_{level}_out")(composed)
        return composed
