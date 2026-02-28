"""
Geometric Constraint Layer - JAX/Flax Implementation

Enforces geometric constraints using hyperbolic or Euclidean manifold projections.
Supports Poincare ball model for hierarchical embeddings and unit sphere for flat geometry.
"""

from typing import Optional

import jax
import jax.numpy as jnp
import flax.linen as nn


class GeometricConstraintLayer(nn.Module):
    """Geometric constraint satisfaction layer using hyperbolic/euclidean geometry.

    Projects inputs onto a geometric manifold and optionally computes
    constraint-weighted aggregation using distance-based attention.
    """

    dim: int
    constraint_space: str = "hyperbolic"
    curvature: float = -1.0

    @nn.compact
    def __call__(
        self, x: jnp.ndarray, constraints: Optional[jnp.ndarray] = None
    ) -> jnp.ndarray:
        """Apply geometric constraint layer.

        Args:
            x: Input tensor of shape [batch, dim] or [batch, seq, dim].
            constraints: Optional constraint points for distance-weighted aggregation.

        Returns:
            Constrained tensor of same shape as input.
        """
        # Constraint projection (no bias)
        projected = nn.Dense(self.dim, use_bias=False, name="constraint_projection")(x)
        constraint_bias = self.param(
            "constraint_bias", nn.initializers.zeros, (self.dim,)
        )
        projected = projected + constraint_bias

        # Apply manifold-specific constraints
        if self.constraint_space == "hyperbolic":
            norm = jnp.linalg.norm(projected, axis=-1, keepdims=True)
            projected = projected / (norm + 1e-8) * jnp.tanh(norm)
        elif self.constraint_space == "euclidean":
            norm = jnp.linalg.norm(projected, axis=-1, keepdims=True)
            projected = projected / (norm + 1e-8)

        constrained_x = projected

        if constraints is not None:
            if self.constraint_space == "hyperbolic":
                distances = self._hyperbolic_distance(
                    jnp.expand_dims(constrained_x, 1),
                    jnp.expand_dims(constraints, 0),
                )
            else:
                distances = self._euclidean_distance(
                    jnp.expand_dims(constrained_x, 1),
                    jnp.expand_dims(constraints, 0),
                )
            weights = jax.nn.softmax(-distances, axis=1)
            constrained_x = jnp.sum(
                jnp.expand_dims(constrained_x, 1) * weights, axis=1
            )

        return constrained_x

    def _hyperbolic_distance(
        self, x: jnp.ndarray, y: jnp.ndarray
    ) -> jnp.ndarray:
        """Compute hyperbolic distance in the Poincare ball model."""
        diff = x - y
        minkowski_norm = jnp.sqrt(jnp.sum(diff**2, axis=-1, keepdims=True) + 1e-8)
        x_sq = jnp.sum(x**2, axis=-1, keepdims=True)
        y_sq = jnp.sum(y**2, axis=-1, keepdims=True)
        cosh_dist = 1 + (2 * minkowski_norm**2) / (1 - x_sq) / (1 - y_sq)
        return jnp.arccosh(cosh_dist + 1e-8)

    def _euclidean_distance(
        self, x: jnp.ndarray, y: jnp.ndarray
    ) -> jnp.ndarray:
        """Compute Euclidean distance."""
        return jnp.linalg.norm(x - y, axis=-1, keepdims=True)
