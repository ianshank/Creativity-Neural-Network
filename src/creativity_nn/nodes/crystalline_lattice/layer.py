"""
Crystalline Lattice Layer - JAX/Flax Implementation

Applies crystallographic symmetry-based transformations using space group theory.
Supports hexagonal (6-fold), cubic (8-fold), and tetrahedral (12-fold) lattice types.
"""

import math
from typing import Optional

import jax
import jax.numpy as jnp
import flax.linen as nn


def _build_hexagonal_transforms(dim: int):
    """Build hexagonal lattice transformation matrices (6-fold rotational symmetry)."""
    angle = 2 * math.pi / 6  # 60 degrees
    rotation_matrices = []
    for i in range(6):
        theta = i * angle
        cos_t, sin_t = math.cos(theta), math.sin(theta)
        full_rot = jnp.eye(dim)
        rot_2d = jnp.array([[cos_t, -sin_t], [sin_t, cos_t]])
        full_rot = full_rot.at[:2, :2].set(rot_2d)
        rotation_matrices.append(full_rot)
    return jnp.stack(rotation_matrices)


def _build_cubic_transforms(dim: int):
    """Build cubic lattice transformation matrices (8-fold sign-flip symmetry)."""
    transforms = []
    for i in range(8):
        transform = jnp.eye(dim)
        for j in range(min(3, dim)):
            if (i >> j) & 1:
                transform = transform.at[j, j].set(-1.0)
        transforms.append(transform)
    return jnp.stack(transforms)


def _build_tetrahedral_transforms(dim: int):
    """Build tetrahedral lattice transformation matrices (12-element group)."""
    transforms = []
    for i in range(12):
        transform = jnp.eye(dim)
        angle = i * 2 * math.pi / 12
        cos_t, sin_t = math.cos(angle), math.sin(angle)
        transform = transform.at[0, 0].set(cos_t)
        transform = transform.at[0, 1].set(-sin_t)
        transform = transform.at[1, 0].set(sin_t)
        transform = transform.at[1, 1].set(cos_t)
        transforms.append(transform)
    return jnp.stack(transforms)


LATTICE_BUILDERS = {
    "hexagonal": _build_hexagonal_transforms,
    "cubic": _build_cubic_transforms,
    "tetrahedral": _build_tetrahedral_transforms,
}


class CrystallineLatticeLayer(nn.Module):
    """Crystalline lattice-based transformation layer.

    Applies symmetry transformations from crystallographic space groups
    to input features, then combines via learned weights.
    """

    dim: int
    lattice_type: str = "hexagonal"
    lattice_dims: int = 6

    @nn.compact
    def __call__(self, x: jnp.ndarray) -> jnp.ndarray:
        """Apply crystalline lattice transformation.

        Args:
            x: Input tensor of shape [batch, dim] or [batch, seq, dim].

        Returns:
            Transformed tensor of same shape as input.
        """
        # Handle 2D vs 3D input
        squeeze_output = False
        if x.ndim == 2:
            x = x[:, jnp.newaxis, :]  # [batch, 1, dim]
            squeeze_output = True

        # Lattice basis vectors (learnable)
        lattice_basis = self.param(
            "lattice_basis",
            nn.initializers.normal(stddev=1.0 / math.sqrt(self.dim)),
            (self.lattice_dims, self.dim),
        )

        # Build lattice transforms (fixed geometric structure)
        builder = LATTICE_BUILDERS[self.lattice_type]
        lattice_transform = builder(self.dim)

        # Learned combination weights (fixes non-deterministic torch.randn bug)
        num_transforms = lattice_transform.shape[0]
        combination_weights = self.param(
            "combination_weights",
            nn.initializers.ones,
            (num_transforms,),
        )

        # Lattice basis projection
        _lattice_projection = jnp.einsum("bsd,ld->bsl", x, lattice_basis)

        # Apply symmetry transformations
        transformed_outputs = []
        for i in range(num_transforms):
            transformed = jnp.matmul(x, lattice_transform[i].T)
            transformed_outputs.append(transformed)

        # Combine transformations with learned weights
        combined = jnp.stack(transformed_outputs, axis=-1)
        weights = jax.nn.softmax(combination_weights)
        lattice_output = jnp.sum(combined * weights, axis=-1)

        # Layer normalization
        lattice_output = nn.LayerNorm()(lattice_output)

        if squeeze_output:
            lattice_output = lattice_output[:, 0, :]

        return lattice_output
