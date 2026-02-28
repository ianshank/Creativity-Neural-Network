"""
Integration and smoke tests for Creativity Neural Network (JAX version).

Tests end-to-end workflows, cross-component integration,
and system-level functionality including inference pipelines
and real-world usage scenarios.
"""

import pytest
import jax
import jax.numpy as jnp
import numpy as np
import time
import tempfile
from pathlib import Path

from creativity_nn import (
    CompositionalAssemblyNetwork,
    AssemblyConfig,
    create_sample_data,
)
from creativity_nn.utils import (
    setup_logging,
    memory_usage,
    save_model,
    load_model,
    get_model_info,
    format_size,
    get_device,
    count_parameters,
    set_seed,
)


class TestSmokeTests:
    """Smoke tests to verify basic functionality works."""

    def test_import_smoke(self):
        """Test that all imports work without errors."""
        from creativity_nn import CompositionalAssemblyNetwork, AssemblyConfig
        from creativity_nn.models import CrystallineLatticeLayer
        from creativity_nn.utils import get_device, create_sample_data

        assert CompositionalAssemblyNetwork is not None
        assert AssemblyConfig is not None

    def test_quick_inference_smoke(self):
        """Quick smoke test for inference pipeline."""
        rng = set_seed(42)

        config = AssemblyConfig()
        model = CompositionalAssemblyNetwork(config=config)

        data = create_sample_data(
            batch_size=1,
            image_size=(16, 16, 3),
            text_max_len=16,
            code_max_len=16,
            rng_key=rng,
        )

        # Initialize model
        init_rng = jax.random.PRNGKey(0)
        params = model.init(
            init_rng,
            data["image"],
            data["text"],
            data["text_attention_mask"],
            data["code"],
            data["code_attention_mask"],
        )

        # Forward pass
        outputs = model.apply(
            params,
            data["image"],
            data["text"],
            data["text_attention_mask"],
            data["code"],
            data["code_attention_mask"],
        )

        assert isinstance(outputs, dict)
        assert "fused_features" in outputs
        assert "modality_features" in outputs
        assert "transfer_features" in outputs

    def test_model_creation_smoke(self):
        """Test model can be created with different configurations."""
        configs = [
            AssemblyConfig(),
            AssemblyConfig(hidden_dim=256),
            AssemblyConfig(superposition_states=4),
        ]

        for config in configs:
            model = CompositionalAssemblyNetwork(config=config)
            assert model is not None


class TestInferencePipeline:
    """Test complete inference pipeline functionality."""

    def setup_method(self):
        """Set up for each test."""
        self.rng = set_seed(42)
        self.config = AssemblyConfig()
        self.model = CompositionalAssemblyNetwork(config=self.config)

        data = create_sample_data(
            batch_size=1,
            image_size=(16, 16, 3),
            text_max_len=16,
            code_max_len=16,
            rng_key=self.rng,
        )
        init_rng = jax.random.PRNGKey(0)
        self.params = self.model.init(
            init_rng,
            data["image"],
            data["text"],
            data["text_attention_mask"],
            data["code"],
            data["code_attention_mask"],
        )

    def test_single_sample_inference(self):
        """Test inference with single sample."""
        data = create_sample_data(
            batch_size=1,
            image_size=(16, 16, 3),
            text_max_len=16,
            code_max_len=16,
            rng_key=self.rng,
        )

        outputs = self.model.apply(
            self.params,
            data["image"],
            data["text"],
            data["text_attention_mask"],
            data["code"],
            data["code_attention_mask"],
        )

        assert isinstance(outputs, dict)
        assert outputs["fused_features"].shape == (1, self.config.hidden_dim)

    def test_batch_inference(self):
        """Test inference with multiple samples."""
        for batch_size in [1, 2, 4]:
            data = create_sample_data(
                batch_size=batch_size,
                image_size=(16, 16, 3),
                text_max_len=16,
                code_max_len=16,
                rng_key=self.rng,
            )

            outputs = self.model.apply(
                self.params,
                data["image"],
                data["text"],
                data["text_attention_mask"],
                data["code"],
                data["code_attention_mask"],
            )

            assert outputs["fused_features"].shape[0] == batch_size

    def test_inference_deterministic(self):
        """Test that inference is deterministic."""
        data = create_sample_data(
            batch_size=2,
            image_size=(16, 16, 3),
            text_max_len=16,
            code_max_len=16,
            rng_key=self.rng,
        )

        args = (
            data["image"],
            data["text"],
            data["text_attention_mask"],
            data["code"],
            data["code_attention_mask"],
        )

        outputs1 = self.model.apply(self.params, *args)
        outputs2 = self.model.apply(self.params, *args)

        np.testing.assert_allclose(
            np.asarray(outputs1["fused_features"]),
            np.asarray(outputs2["fused_features"]),
            atol=1e-5,
        )


class TestModelInfo:
    """Test model information utilities."""

    def test_model_size_reporting(self):
        """Test model size reporting utilities."""
        config = AssemblyConfig()
        model = CompositionalAssemblyNetwork(config=config)

        data = create_sample_data(batch_size=1, image_size=(16, 16, 3), text_max_len=16, code_max_len=16)
        params = model.init(
            jax.random.PRNGKey(0),
            data["image"], data["text"], data["text_attention_mask"],
            data["code"], data["code_attention_mask"],
        )

        info = get_model_info(params)
        assert "total_parameters" in info
        assert info["total_parameters"] > 0

        size_str = format_size(info["total_parameters"] * 4)
        assert "B" in size_str or "KB" in size_str or "MB" in size_str or "GB" in size_str

    def test_count_parameters(self):
        """Test parameter counting."""
        config = AssemblyConfig()
        model = CompositionalAssemblyNetwork(config=config)

        data = create_sample_data(batch_size=1, image_size=(16, 16, 3), text_max_len=16, code_max_len=16)
        params = model.init(
            jax.random.PRNGKey(0),
            data["image"], data["text"], data["text_attention_mask"],
            data["code"], data["code_attention_mask"],
        )

        param_count = count_parameters(params)
        assert isinstance(param_count, int)
        assert param_count > 0


class TestErrorRecovery:
    """Test error handling and recovery scenarios."""

    def test_device_detection(self):
        """Test device detection works."""
        device = get_device()
        assert device in ["cpu", "gpu", "tpu"]


if __name__ == "__main__":
    print("Running integration and smoke tests (JAX)...")
    pytest.main([__file__, "-v"])
