"""
JAX-specific compatibility tests.

Tests JIT compilation, gradient computation, and JAX-specific features
to ensure the network works correctly with JAX's functional paradigm.
"""

import pytest
import jax
import jax.numpy as jnp
import numpy as np

from creativity_nn.config import AssemblyConfig
from creativity_nn.nodes.crystalline_lattice.layer import CrystallineLatticeLayer
from creativity_nn.nodes.geometric_constraint.layer import GeometricConstraintLayer
from creativity_nn.nodes.quantum_superposition.layer import QuantumSuperpositionLayer
from creativity_nn.nodes.recursive_composition.layer import RecursiveCompositionLayer


class TestJITCompilation:
    """Test that layers can be JIT compiled."""

    def test_crystalline_jit(self):
        """Test CrystallineLatticeLayer works with JIT."""
        layer = CrystallineLatticeLayer(dim=32)
        x = jnp.ones((2, 32))
        params = layer.init(jax.random.PRNGKey(0), x)

        jit_apply = jax.jit(layer.apply)
        out = jit_apply(params, x)
        assert out.shape == (2, 32)

    def test_geometric_jit(self):
        """Test GeometricConstraintLayer works with JIT."""
        layer = GeometricConstraintLayer(dim=32)
        x = jnp.ones((2, 32))
        params = layer.init(jax.random.PRNGKey(0), x)

        jit_apply = jax.jit(layer.apply)
        out = jit_apply(params, x)
        assert out.shape == (2, 32)

    def test_quantum_jit(self):
        """Test QuantumSuperpositionLayer works with JIT."""
        layer = QuantumSuperpositionLayer(dim=32)
        x = jnp.ones((2, 32))
        params = layer.init(jax.random.PRNGKey(0), x)

        jit_apply = jax.jit(layer.apply)
        out = jit_apply(params, x)
        assert out.shape == (2, 32)

    def test_recursive_jit(self):
        """Test RecursiveCompositionLayer works with JIT."""
        layer = RecursiveCompositionLayer(dim=32, depth=2)
        x = jnp.ones((2, 32))
        params = layer.init(jax.random.PRNGKey(0), x)

        jit_apply = jax.jit(layer.apply)
        out = jit_apply(params, x)
        assert out.shape == (2, 32)


class TestGradients:
    """Test that gradients can be computed for all layers."""

    def _test_grad(self, layer, x):
        """Helper to test gradient computation."""
        params = layer.init(jax.random.PRNGKey(0), x)

        def loss_fn(params):
            out = layer.apply(params, x)
            return jnp.mean(out ** 2)

        grads = jax.grad(loss_fn)(params)
        # Check that gradients exist and are finite
        grad_leaves = jax.tree_util.tree_leaves(grads)
        assert len(grad_leaves) > 0
        for leaf in grad_leaves:
            assert jnp.all(jnp.isfinite(leaf)), "Non-finite gradients detected"

    def test_crystalline_grad(self):
        """Test gradients for CrystallineLatticeLayer."""
        layer = CrystallineLatticeLayer(dim=32)
        x = jax.random.normal(jax.random.PRNGKey(1), (2, 32))
        self._test_grad(layer, x)

    def test_geometric_grad(self):
        """Test gradients for GeometricConstraintLayer."""
        layer = GeometricConstraintLayer(dim=32)
        x = jax.random.normal(jax.random.PRNGKey(1), (2, 32))
        self._test_grad(layer, x)

    def test_quantum_grad(self):
        """Test gradients for QuantumSuperpositionLayer."""
        layer = QuantumSuperpositionLayer(dim=32, num_states=4)
        x = jax.random.normal(jax.random.PRNGKey(1), (2, 32))
        self._test_grad(layer, x)

    def test_recursive_grad(self):
        """Test gradients for RecursiveCompositionLayer."""
        layer = RecursiveCompositionLayer(dim=32, depth=2)
        x = jax.random.normal(jax.random.PRNGKey(1), (2, 32))
        self._test_grad(layer, x)


class TestVmap:
    """Test that layers work with vmap for batch processing."""

    def test_crystalline_vmap(self):
        """Test CrystallineLatticeLayer with vmap over batch."""
        layer = CrystallineLatticeLayer(dim=32)
        single_x = jnp.ones((1, 32))
        params = layer.init(jax.random.PRNGKey(0), single_x)

        # Use vmap to batch process
        batch_x = jnp.ones((4, 32))
        out = jax.vmap(lambda x: layer.apply(params, x[jnp.newaxis])[:, 0])(batch_x)
        # Verify we get one output per batch element
        assert out.shape[0] == 4


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
