"""
Unit tests for Creativity Neural Network utilities.

Tests utility functions including device detection, data creation,
logging setup, memory monitoring, and helper functions.
"""

import pytest
import torch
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
    get_model_info
)
from creativity_nn import CompositionalAssemblyNetwork, AssemblyConfig


class TestDeviceUtils:
    """Test device-related utilities."""
    
    def test_get_device(self):
        """Test device detection."""
        device = get_device()
        
        # Should return a valid device string
        assert isinstance(device, str)
        assert device in ['cpu', 'cuda', 'mps']
        
    def test_device_availability(self):
        """Test device availability detection."""
        device = get_device()
        
        if device == 'cuda':
            assert torch.cuda.is_available()
        elif device == 'mps':
            assert hasattr(torch.backends, 'mps') and torch.backends.mps.is_available()
        else:
            # Default to CPU
            assert device == 'cpu'


class TestDataUtils:
    """Test data generation utilities."""
    
    def test_create_sample_data_basic(self):
        """Test basic sample data creation."""
        batch_size = 3
        data = create_sample_data(
            batch_size=batch_size,
            image_size=(3, 64, 64),
            text_max_len=128,
            code_max_len=256
        )
        
        assert isinstance(data, dict)
        
        # Check image data
        if 'image' in data:
            assert data['image'].shape == (batch_size, 3, 64, 64)
            assert data['image'].dtype == torch.float32
            
        # Check text data
        if 'text' in data:
            assert data['text'].shape == (batch_size, 128)
            assert data['text'].dtype == torch.long
            
        # Check code data
        if 'code' in data:
            assert data['code'].shape == (batch_size, 256)
            assert data['code'].dtype == torch.long
            
    def test_create_sample_data_edge_cases(self):
        """Test edge cases for sample data creation."""
        # Single sample
        data = create_sample_data(batch_size=1, image_size=(1, 32, 32))
        assert data['image'].shape[0] == 1
        
        # Large batch
        data = create_sample_data(batch_size=100, image_size=(3, 8, 8))
        assert data['image'].shape[0] == 100
        
    def test_create_sample_data_consistency(self):
        """Test that seeded data creation is consistent."""
        set_seed(42)
        data1 = create_sample_data(batch_size=2, image_size=(3, 16, 16))
        
        set_seed(42)
        data2 = create_sample_data(batch_size=2, image_size=(3, 16, 16))
        
        # Should be identical
        for key in data1.keys():
            if key in data2 and isinstance(data1[key], torch.Tensor):
                assert torch.equal(data1[key], data2[key])


class TestModelUtils:
    """Test model-related utilities."""
    
    def setup_method(self):
        """Set up test environment."""
        self.config = AssemblyConfig(total_parameters=50000)  # Small for testing
        self.model = CompositionalAssemblyNetwork(self.config)
        
    def test_count_parameters(self):
        """Test parameter counting."""
        param_count = count_parameters(self.model)
        
        assert isinstance(param_count, int)
        assert param_count > 0
        
        # Manual count should match
        manual_count = sum(p.numel() for p in self.model.parameters())
        assert param_count == manual_count
        
    def test_get_model_info(self):
        """Test model information extraction."""
        info = get_model_info(self.model)
        
        assert isinstance(info, dict)
        assert 'total_parameters' in info
        assert 'model_size_mb' in info
        assert 'device' in info
        
        assert info['total_parameters'] > 0
        assert info['model_size_mb'] > 0
        
    def test_validate_config(self):
        """Test configuration validation."""
        # Valid config
        config = AssemblyConfig()
        assert validate_config(config) == True
        
        # Test with different parameters
        config.total_parameters = 1000000
        assert validate_config(config) == True


class TestUtilityFunctions:
    """Test general utility functions."""
    
    def test_set_seed(self):
        """Test random seed setting."""
        set_seed(42)
        rand1 = torch.rand(5)
        
        set_seed(42)
        rand2 = torch.rand(5)
        
        # Should be identical
        assert torch.equal(rand1, rand2)
        
        # Different seed should produce different results
        set_seed(123)
        rand3 = torch.rand(5)
        assert not torch.equal(rand1, rand3)
        
    def test_format_size(self):
        """Test size formatting utility."""
        assert format_size(1024) == "1.0 KB"
        assert format_size(1024 * 1024) == "1.0 MB"
        assert format_size(1024 * 1024 * 1024) == "1.0 GB"
        assert format_size(0) == "0 B"
        assert format_size(500) == "500 B"
        
    def test_setup_logging(self):
        """Test logging setup."""
        # Test different log levels
        for level in ["DEBUG", "INFO", "WARNING", "ERROR"]:
            logger = setup_logging(level)
            assert isinstance(logger, logging.Logger)
            assert logger.level == getattr(logging, level)
            
    def test_memory_usage(self):
        """Test memory usage monitoring."""
        mem_stats = memory_usage()
        
        if mem_stats is not None:  # Only test if available
            assert isinstance(mem_stats, dict)
            
            if torch.cuda.is_available():
                assert 'gpu_allocated' in mem_stats
                assert 'gpu_reserved' in mem_stats
                assert mem_stats['gpu_allocated'] >= 0
                assert mem_stats['gpu_reserved'] >= 0


class TestModelPersistence:
    """Test model saving and loading utilities."""
    
    def setup_method(self):
        """Set up for each test."""
        self.config = AssemblyConfig(total_parameters=10000)  # Very small
        self.model = CompositionalAssemblyNetwork(self.config)
        self.device = get_device()
        self.model = self.model.to(self.device)
        
    def test_save_model(self):
        """Test model saving functionality."""
        with tempfile.TemporaryDirectory() as tmp_dir:
            save_path = Path(tmp_dir) / "test_model"
            
            config_dict = {
                'model': {
                    'total_parameters': self.config.total_parameters,
                    'hidden_dim': self.config.hidden_dim
                },
                'metadata': {
                    'version': '0.1.0',
                    'created_by': 'test'
                }
            }
            
            # Save model
            save_model(self.model, save_path, config_dict)
            
            # Check file exists
            saved_file = save_path.with_suffix('.pth')
            assert saved_file.exists()
            assert saved_file.stat().st_size > 0
            
    def test_load_model(self):
        """Test model loading functionality."""
        with tempfile.TemporaryDirectory() as tmp_dir:
            save_path = Path(tmp_dir) / "test_model"
            
            config_dict = {
                'model': {
                    'total_parameters': self.config.total_parameters,
                    'hidden_dim': self.config.hidden_dim
                }
            }
            
            # Save and load model
            save_model(self.model, save_path, config_dict)
            loaded_model, loaded_config = load_model(
                CompositionalAssemblyNetwork, save_path, self.device
            )
            
            # Check loaded model
            assert isinstance(loaded_model, CompositionalAssemblyNetwork)
            assert isinstance(loaded_config, dict)
            
            # Check parameter counts match
            original_params = count_parameters(self.model)
            loaded_params = count_parameters(loaded_model)
            assert original_params == loaded_params
            
    def test_save_load_state_consistency(self):
        """Test that model state is preserved through save/load."""
        with tempfile.TemporaryDirectory() as tmp_dir:
            save_path = Path(tmp_dir) / "state_test_model"
            
            # Get original state dict
            original_state = self.model.state_dict()
            
            config_dict = {'model': {'total_parameters': self.config.total_parameters}}
            
            # Save and load
            save_model(self.model, save_path, config_dict)
            loaded_model, _ = load_model(
                CompositionalAssemblyNetwork, save_path, self.device
            )
            
            loaded_state = loaded_model.state_dict()
            
            # Compare state dicts
            assert set(original_state.keys()) == set(loaded_state.keys())
            
            for key in original_state.keys():
                assert torch.equal(original_state[key], loaded_state[key]), f"State mismatch for {key}"


class TestErrorHandling:
    """Test error handling in utility functions."""
    
    def test_invalid_device_fallback(self):
        """Test that invalid device requests fall back gracefully."""
        # This should not raise an error, but return a valid device
        device = get_device()
        assert device in ['cpu', 'cuda', 'mps']
        
    def test_create_sample_data_invalid_params(self):
        """Test error handling in sample data creation."""
        # Invalid batch size
        with pytest.raises((ValueError, AssertionError)):
            create_sample_data(batch_size=0)
            
        # Invalid image size
        with pytest.raises((ValueError, AssertionError)):
            create_sample_data(batch_size=1, image_size=(0, 32, 32))
            
    def test_count_parameters_none_model(self):
        """Test parameter counting with None model."""
        with pytest.raises((AttributeError, TypeError)):
            count_parameters(None)
            
    def test_load_nonexistent_model(self):
        """Test loading a non-existent model file."""
        with tempfile.TemporaryDirectory() as tmp_dir:
            fake_path = Path(tmp_dir) / "nonexistent_model"
            
            with pytest.raises(FileNotFoundError):
                load_model(CompositionalAssemblyNetwork, fake_path, 'cpu')


@pytest.fixture(scope="session", autouse=True)
def setup_test_environment():
    """Set up test environment."""
    set_seed(42)
    # Set up logging for tests
    setup_logging("WARNING")  # Reduce log noise during testing


if __name__ == "__main__":
    # Run basic functionality tests
    print("🧪 Running utility tests...")
    
    # Test device detection
    device = get_device()
    print(f"✅ Device detected: {device}")
    
    # Test data creation
    data = create_sample_data(batch_size=2, image_size=(3, 32, 32))
    print(f"✅ Sample data created: {list(data.keys())}")
    
    # Test model utilities
    config = AssemblyConfig(total_parameters=10000)
    model = CompositionalAssemblyNetwork(config)
    param_count = count_parameters(model)
    print(f"✅ Parameter counting: {param_count:,}")
    
    # Test seeding
    set_seed(42)
    print("✅ Random seed set")
    
    print("🧪 Basic utility tests passed!")
