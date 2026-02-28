"""
Unit tests for individual node layers (JAX/Flax).

Tests each core computational layer independently for correct shapes,
mathematical properties, and edge cases.
"""

import pytest
import jax
import jax.numpy as jnp
import numpy as np

from creativity_nn.nodes.crystalline_lattice.layer import CrystallineLatticeLayer
from creativity_nn.nodes.geometric_constraint.layer import GeometricConstraintLayer
from creativity_nn.nodes.quantum_superposition.layer import QuantumSuperpositionLayer
from creativity_nn.nodes.recursive_composition.layer import RecursiveCompositionLayer


class TestCrystallineLatticeLayer:
    """Tests for CrystallineLatticeLayer."""

    def test_output_shape_2d(self):
        """Test output shape for 2D input [batch, dim]."""
        layer = CrystallineLatticeLayer(dim=64, lattice_type="hexagonal")
        x = jnp.ones((2, 64))
        params = layer.init(jax.random.PRNGKey(0), x)
        out = layer.apply(params, x)
        assert out.shape == (2, 64)

    def test_output_shape_3d(self):
        """Test output shape for 3D input [batch, seq, dim]."""
        layer = CrystallineLatticeLayer(dim=64, lattice_type="hexagonal")
        x = jnp.ones((2, 10, 64))
        params = layer.init(jax.random.PRNGKey(0), x)
        out = layer.apply(params, x)
        assert out.shape == (2, 10, 64)

    @pytest.mark.parametrize("lattice_type", ["hexagonal", "cubic", "tetrahedral"])
    def test_lattice_types(self, lattice_type):
        """Test all lattice types produce correct shapes."""
        layer = CrystallineLatticeLayer(dim=32, lattice_type=lattice_type)
        x = jnp.ones((2, 32))
        params = layer.init(jax.random.PRNGKey(0), x)
        out = layer.apply(params, x)
        assert out.shape == (2, 32)

    def test_deterministic(self):
        """Test that output is deterministic (no random ops)."""
        layer = CrystallineLatticeLayer(dim=32)
        x = jax.random.normal(jax.random.PRNGKey(1), (2, 32))
        params = layer.init(jax.random.PRNGKey(0), x)
        out1 = layer.apply(params, x)
        out2 = layer.apply(params, x)
        np.testing.assert_allclose(np.asarray(out1), np.asarray(out2), atol=1e-6)


class TestGeometricConstraintLayer:
    """Tests for GeometricConstraintLayer."""

    def test_output_shape(self):
        """Test output shape matches input."""
        layer = GeometricConstraintLayer(dim=64)
        x = jnp.ones((2, 64))
        params = layer.init(jax.random.PRNGKey(0), x)
        out = layer.apply(params, x)
        assert out.shape == (2, 64)

    def test_hyperbolic_constraint(self):
        """Test that hyperbolic projection keeps norms < 1."""
        layer = GeometricConstraintLayer(dim=32, constraint_space="hyperbolic")
        x = jax.random.normal(jax.random.PRNGKey(1), (4, 32)) * 10.0
        params = layer.init(jax.random.PRNGKey(0), x)
        out = layer.apply(params, x)
        norms = jnp.linalg.norm(out, axis=-1)
        assert jnp.all(norms < 1.0 + 1e-6)

    def test_euclidean_constraint(self):
        """Test that euclidean projection produces unit norms."""
        layer = GeometricConstraintLayer(dim=32, constraint_space="euclidean")
        x = jax.random.normal(jax.random.PRNGKey(1), (4, 32)) * 5.0
        params = layer.init(jax.random.PRNGKey(0), x)
        out = layer.apply(params, x)
        norms = jnp.linalg.norm(out, axis=-1)
        np.testing.assert_allclose(np.asarray(norms), 1.0, atol=1e-5)

    def test_with_constraints(self):
        """Test forward pass with constraint points."""
        layer = GeometricConstraintLayer(dim=32, constraint_space="hyperbolic")
        x = jax.random.normal(jax.random.PRNGKey(1), (2, 32))
        constraints = jax.random.normal(jax.random.PRNGKey(2), (5, 32)) * 0.1
        params = layer.init(jax.random.PRNGKey(0), x, constraints)
        out = layer.apply(params, x, constraints)
        assert out.shape == (2, 32)


class TestQuantumSuperpositionLayer:
    """Tests for QuantumSuperpositionLayer."""

    def test_output_shape(self):
        """Test output shape matches input."""
        layer = QuantumSuperpositionLayer(dim=64, num_states=8)
        x = jnp.ones((2, 64))
        params = layer.init(jax.random.PRNGKey(0), x)
        out = layer.apply(params, x)
        assert out.shape == (2, 64)

    def test_output_shape_3d(self):
        """Test output shape for 3D input."""
        layer = QuantumSuperpositionLayer(dim=32, num_states=4)
        x = jnp.ones((2, 10, 32))
        params = layer.init(jax.random.PRNGKey(0), x)
        out = layer.apply(params, x)
        assert out.shape == (2, 10, 32)

    def test_different_state_counts(self):
        """Test with different numbers of superposition states."""
        for num_states in [2, 4, 8, 16]:
            layer = QuantumSuperpositionLayer(dim=32, num_states=num_states)
            x = jnp.ones((2, 32))
            params = layer.init(jax.random.PRNGKey(0), x)
            out = layer.apply(params, x)
            assert out.shape == (2, 32)

    def test_temperature_effect(self):
        """Test that different temperatures produce different outputs."""
        x = jax.random.normal(jax.random.PRNGKey(1), (2, 32))

        layer_low = QuantumSuperpositionLayer(dim=32, temperature=0.01)
        layer_high = QuantumSuperpositionLayer(dim=32, temperature=10.0)

        params_low = layer_low.init(jax.random.PRNGKey(0), x)
        params_high = layer_high.init(jax.random.PRNGKey(0), x)

        out_low = layer_low.apply(params_low, x)
        out_high = layer_high.apply(params_high, x)

        # Different temperatures should generally produce different outputs
        assert not np.allclose(np.asarray(out_low), np.asarray(out_high), atol=1e-3)


class TestRecursiveCompositionLayer:
    """Tests for RecursiveCompositionLayer."""

    def test_output_shape(self):
        """Test output shape matches input."""
        layer = RecursiveCompositionLayer(dim=64, depth=3)
        x = jnp.ones((2, 64))
        params = layer.init(jax.random.PRNGKey(0), x)
        out = layer.apply(params, x)
        assert out.shape == (2, 64)

    def test_output_shape_3d(self):
        """Test output shape for 3D input."""
        layer = RecursiveCompositionLayer(dim=32, depth=2)
        x = jnp.ones((2, 10, 32))
        params = layer.init(jax.random.PRNGKey(0), x)
        out = layer.apply(params, x)
        assert out.shape == (2, 10, 32)

    def test_different_depths(self):
        """Test with different recursion depths."""
        for depth in [1, 3, 5]:
            layer = RecursiveCompositionLayer(dim=32, depth=depth)
            x = jnp.ones((2, 32))
            params = layer.init(jax.random.PRNGKey(0), x)
            out = layer.apply(params, x)
            assert out.shape == (2, 32)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
