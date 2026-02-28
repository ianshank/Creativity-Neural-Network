"""
Unit tests for Creativity Neural Network utilities (JAX version).

Tests utility functions including device detection, data creation,
logging setup, memory monitoring, and helper functions.
"""

import pytest
import jax
import jax.numpy as jnp
import numpy as np
import tempfile
import logging
from pathlib import Path

from creativity_nn.utils import (
    get_device,
    count_parameters,
    create_sample_data,
    set_seed,
    setup_logging,
    memory_usage,
    save_model,
    load_model,
    validate_config,
    format_size,
    get_model_info,
    load_config,
    get_default_config,
)
from creativity_nn import CompositionalAssemblyNetwork, AssemblyConfig


class TestDeviceUtils:
    """Test device-related utilities."""

    def test_get_device(self):
        """Test device detection."""
        device = get_device()
        assert isinstance(device, str)
        assert device in ["cpu", "gpu", "tpu"]

    def test_device_consistency(self):
        """Test device detection is consistent."""
        device1 = get_device()
        device2 = get_device()
        assert device1 == device2


class TestDataUtils:
    """Test data generation utilities."""

    def test_create_sample_data_basic(self):
        """Test basic sample data creation."""
        batch_size = 3
        data = create_sample_data(
            batch_size=batch_size,
            image_size=(64, 64, 3),
            text_max_len=128,
            code_max_len=256,
        )

        assert isinstance(data, dict)

        # Check image data (NHWC format)
        assert data["image"].shape == (batch_size, 64, 64, 3)
        assert data["image"].dtype == jnp.float32

        # Check text data
        assert data["text"].shape == (batch_size, 128)
        assert data["text"].dtype == jnp.int32

        # Check code data
        assert data["code"].shape == (batch_size, 256)
        assert data["code"].dtype == jnp.int32

    def test_create_sample_data_edge_cases(self):
        """Test edge cases for sample data creation."""
        data = create_sample_data(batch_size=1, image_size=(8, 8, 3))
        assert data["image"].shape[0] == 1

        data = create_sample_data(batch_size=100, image_size=(8, 8, 3))
        assert data["image"].shape[0] == 100

    def test_create_sample_data_consistency(self):
        """Test that seeded data creation is consistent."""
        rng1 = jax.random.PRNGKey(42)
        data1 = create_sample_data(batch_size=2, image_size=(16, 16, 3), rng_key=rng1)

        rng2 = jax.random.PRNGKey(42)
        data2 = create_sample_data(batch_size=2, image_size=(16, 16, 3), rng_key=rng2)

        np.testing.assert_array_equal(np.asarray(data1["image"]), np.asarray(data2["image"]))
        np.testing.assert_array_equal(np.asarray(data1["text"]), np.asarray(data2["text"]))


class TestModelUtils:
    """Test model-related utilities."""

    def test_validate_config_valid(self):
        """Test configuration validation with valid config."""
        config = get_default_config()
        assert validate_config(config) is True

    def test_validate_config_invalid(self):
        """Test configuration validation with invalid config."""
        assert validate_config({}) is False
        assert validate_config({"training": {}}) is False

    def test_validate_config_missing_encoders(self):
        """Test validation with missing encoder modalities."""
        config = {"model": {"encoders": {"image": {}}}}
        assert validate_config(config) is False


class TestUtilityFunctions:
    """Test general utility functions."""

    def test_set_seed(self):
        """Test random seed setting returns PRNGKey."""
        key = set_seed(42)
        assert key is not None
        assert isinstance(key, jnp.ndarray)

    def test_format_size(self):
        """Test size formatting utility."""
        assert format_size(1024) == "1.0 KB"
        assert format_size(1024 * 1024) == "1.0 MB"
        assert format_size(1024 * 1024 * 1024) == "1.0 GB"
        assert format_size(500) == "500.0 B"

    def test_setup_logging(self):
        """Test logging setup."""
        for level in ["DEBUG", "INFO", "WARNING", "ERROR"]:
            setup_logging(level)

    def test_memory_usage(self):
        """Test memory usage monitoring."""
        mem_stats = memory_usage()
        assert isinstance(mem_stats, dict)

    def test_load_config_default(self):
        """Test loading default config when file not found."""
        config = load_config("/nonexistent/path.yaml")
        assert isinstance(config, dict)
        assert "model" in config


class TestErrorHandling:
    """Test error handling in utility functions."""

    def test_load_nonexistent_model(self):
        """Test loading a non-existent model file."""
        with tempfile.TemporaryDirectory() as tmp_dir:
            fake_path = Path(tmp_dir) / "nonexistent_model"
            with pytest.raises(FileNotFoundError):
                load_model(CompositionalAssemblyNetwork, str(fake_path), "cpu")

    def test_count_parameters_none(self):
        """Test parameter counting with None."""
        with pytest.raises((AttributeError, TypeError)):
            count_parameters(None)


@pytest.fixture(scope="session", autouse=True)
def setup_test_environment():
    """Set up test environment."""
    set_seed(42)
    setup_logging("WARNING")


if __name__ == "__main__":
    print("Running utility tests (JAX)...")
    pytest.main([__file__, "-v"])
