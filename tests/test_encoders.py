"""
Unit tests for modality-specific encoders (JAX/Flax).

Tests each encoder (vision, text, code) independently for correct
output shapes, integration with node layers, and edge cases.
"""

import pytest
import jax
import jax.numpy as jnp
import numpy as np

from creativity_nn.config import AssemblyConfig
from creativity_nn.nodes.encoders.vision.encoder import CrystallineVisionTransformer
from creativity_nn.nodes.encoders.text.encoder import GeometricConstraintBERT
from creativity_nn.nodes.encoders.code.encoder import RecursiveCompositionCodeBERT


class TestCrystallineVisionTransformer:
    """Tests for CrystallineVisionTransformer."""

    def setup_method(self):
        self.config = AssemblyConfig()

    def test_output_shape(self):
        """Test output shape is [batch, hidden_dim]."""
        model = CrystallineVisionTransformer(config=self.config)
        x = jnp.ones((2, 224, 224, 3))  # NHWC
        params = model.init(jax.random.PRNGKey(0), x)
        out = model.apply(params, x)
        assert out.shape == (2, self.config.hidden_dim)

    def test_small_image(self):
        """Test with smaller image size."""
        model = CrystallineVisionTransformer(config=self.config)
        x = jnp.ones((1, 16, 16, 3))  # 1x1 patch grid
        params = model.init(jax.random.PRNGKey(0), x)
        out = model.apply(params, x)
        assert out.shape == (1, self.config.hidden_dim)


class TestGeometricConstraintBERT:
    """Tests for GeometricConstraintBERT."""

    def setup_method(self):
        self.config = AssemblyConfig()

    def test_output_shape(self):
        """Test output shape is [batch, hidden_dim]."""
        model = GeometricConstraintBERT(config=self.config)
        input_ids = jnp.ones((2, 32), dtype=jnp.int32)
        mask = jnp.ones((2, 32))
        params = model.init(jax.random.PRNGKey(0), input_ids, mask)
        out = model.apply(params, input_ids, mask)
        assert out.shape == (2, self.config.hidden_dim)

    def test_masked_input(self):
        """Test with partial attention mask."""
        model = GeometricConstraintBERT(config=self.config)
        input_ids = jnp.ones((2, 32), dtype=jnp.int32)
        mask = jnp.array([[1, 1, 1, 0, 0] + [0] * 27, [1, 1, 0, 0, 0] + [0] * 27], dtype=jnp.float32)
        params = model.init(jax.random.PRNGKey(0), input_ids, mask)
        out = model.apply(params, input_ids, mask)
        assert out.shape == (2, self.config.hidden_dim)


class TestRecursiveCompositionCodeBERT:
    """Tests for RecursiveCompositionCodeBERT."""

    def setup_method(self):
        self.config = AssemblyConfig()

    def test_output_shape(self):
        """Test output shape is [batch, hidden_dim]."""
        model = RecursiveCompositionCodeBERT(config=self.config)
        input_ids = jnp.ones((2, 64), dtype=jnp.int32)
        mask = jnp.ones((2, 64))
        params = model.init(jax.random.PRNGKey(0), input_ids, mask)
        out = model.apply(params, input_ids, mask)
        assert out.shape == (2, self.config.hidden_dim)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
