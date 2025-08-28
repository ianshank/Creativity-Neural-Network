"""
Integration and smoke tests for Creativity Neural Network.

Tests end-to-end workflows, cross-component integration,
and system-level functionality including inference pipelines,
training simulation, and real-world usage scenarios.
"""

import pytest
import torch
import numpy as np
import time
import tempfile
from pathlib import Path
from unittest.mock import patch

from creativity_nn import (
    CompositionalAssemblyNetwork,
    AssemblyConfig,
    create_sample_data,
    get_device,
    count_parameters,
    set_seed
)
from creativity_nn.utils import (
    setup_logging,
    memory_usage,
    save_model,
    load_model,
    get_model_info,
    format_size
)


class TestSmokeTests:
    """Smoke tests to verify basic functionality works."""
    
    def test_import_smoke(self):
        """Test that all imports work without errors."""
        # These imports should not raise any exceptions
        from creativity_nn import CompositionalAssemblyNetwork, AssemblyConfig
        from creativity_nn.models import CrystallineLatticeLayer
        from creativity_nn.utils import get_device, create_sample_data
        
        assert CompositionalAssemblyNetwork is not None
        assert AssemblyConfig is not None
        
    def test_quick_inference_smoke(self):
        """Quick smoke test for inference pipeline."""
        set_seed(42)
        device = get_device()
        
        # Very small model for fast testing
        config = AssemblyConfig(total_parameters=5000)
        model = CompositionalAssemblyNetwork(config).to(device)
        
        # Tiny sample data
        data = create_sample_data(
            batch_size=1,
            image_size=(3, 16, 16),
            text_max_len=16,
            code_max_len=16
        )
        data = {k: v.to(device) if isinstance(v, torch.Tensor) else v for k, v in data.items()}
        
        # Forward pass should complete without errors
        model.eval()
        with torch.no_grad():
            outputs = model(data)
            
        assert isinstance(outputs, dict)
        assert len(outputs) > 0
        
    def test_model_creation_smoke(self):
        """Test model can be created with different configurations."""
        configs = [
            AssemblyConfig(total_parameters=1000),
            AssemblyConfig(total_parameters=10000, hidden_dim=256),
            AssemblyConfig(total_parameters=50000, superposition_states=4)
        ]
        
        for config in configs:
            model = CompositionalAssemblyNetwork(config)
            assert model is not None
            assert count_parameters(model) > 0


class TestInferencePipeline:
    """Test complete inference pipeline functionality."""
    
    def setup_method(self):
        """Set up for each test."""
        set_seed(42)
        self.device = get_device()
        self.config = AssemblyConfig(total_parameters=50000)  # Small for speed
        self.model = CompositionalAssemblyNetwork(self.config).to(self.device)
        
    def test_single_sample_inference(self):
        """Test inference with single sample."""
        data = create_sample_data(
            batch_size=1,
            image_size=(3, 32, 32),
            text_max_len=64,
            code_max_len=64
        )
        data = {k: v.to(self.device) if isinstance(v, torch.Tensor) else v for k, v in data.items()}
        
        self.model.eval()
        start_time = time.time()
        
        with torch.no_grad():
            outputs = self.model(data)
            
        inference_time = time.time() - start_time
        
        assert isinstance(outputs, dict)
        assert inference_time < 5.0  # Should complete in reasonable time
        
        # Check output shapes are consistent
        batch_size = data['image'].shape[0]
        for key, tensor in outputs.items():
            if isinstance(tensor, torch.Tensor):
                assert tensor.shape[0] == batch_size
                
    def test_batch_inference(self):
        """Test inference with multiple samples."""
        batch_sizes = [1, 2, 4, 8]
        
        for batch_size in batch_sizes:
            data = create_sample_data(
                batch_size=batch_size,
                image_size=(3, 32, 32),
                text_max_len=32,
                code_max_len=32
            )
            data = {k: v.to(self.device) if isinstance(v, torch.Tensor) else v for k, v in data.items()}
            
            self.model.eval()
            with torch.no_grad():
                outputs = self.model(data)
                
            # Verify batch dimension is preserved
            for key, tensor in outputs.items():
                if isinstance(tensor, torch.Tensor):
                    assert tensor.shape[0] == batch_size
                    
    def test_inference_deterministic(self):
        """Test that inference is deterministic in eval mode."""
        data = create_sample_data(
            batch_size=2,
            image_size=(3, 32, 32),
            text_max_len=32,
            code_max_len=32
        )
        data = {k: v.to(self.device) if isinstance(v, torch.Tensor) else v for k, v in data.items()}
        
        self.model.eval()
        
        # Run inference twice
        with torch.no_grad():
            outputs1 = self.model(data)
            outputs2 = self.model(data)
            
        # Results should be identical
        for key in outputs1.keys():
            if key in outputs2 and isinstance(outputs1[key], torch.Tensor):
                assert torch.allclose(outputs1[key], outputs2[key], atol=1e-6)
                
    def test_inference_performance(self):
        """Test inference performance meets reasonable expectations."""
        data = create_sample_data(
            batch_size=4,
            image_size=(3, 64, 64),
            text_max_len=128,
            code_max_len=128
        )
        data = {k: v.to(self.device) if isinstance(v, torch.Tensor) else v for k, v in data.items()}
        
        self.model.eval()
        
        # Warmup
        with torch.no_grad():
            for _ in range(3):
                _ = self.model(data)
                
        # Time multiple runs
        num_runs = 10
        times = []
        
        for _ in range(num_runs):
            start = time.time()
            with torch.no_grad():
                _ = self.model(data)
            times.append(time.time() - start)
            
        avg_time = np.mean(times)
        std_time = np.std(times)
        
        # Performance should be reasonable
        assert avg_time < 2.0  # Less than 2 seconds per batch
        assert std_time < avg_time * 0.5  # Consistent timing


class TestTrainingSimulation:
    """Test training-like workflows without full training."""
    
    def setup_method(self):
        """Set up training simulation."""
        set_seed(42)
        self.device = get_device()
        self.config = AssemblyConfig(total_parameters=20000)
        self.model = CompositionalAssemblyNetwork(self.config).to(self.device)
        
    def test_gradient_computation(self):
        """Test that gradients can be computed."""
        self.model.train()
        optimizer = torch.optim.Adam(self.model.parameters(), lr=1e-3)
        
        data = create_sample_data(
            batch_size=2,
            image_size=(3, 32, 32),
            text_max_len=32,
            code_max_len=32
        )
        data = {k: v.to(self.device) if isinstance(v, torch.Tensor) else v for k, v in data.items()}
        
        # Forward pass
        outputs = self.model(data)
        
        # Create simple loss
        loss = sum(tensor.mean() for tensor in outputs.values() 
                  if isinstance(tensor, torch.Tensor))
        
        # Backward pass
        optimizer.zero_grad()
        loss.backward()
        
        # Check gradients exist
        grad_count = 0
        total_grad_norm = 0
        
        for param in self.model.parameters():
            if param.grad is not None:
                grad_count += 1
                total_grad_norm += param.grad.norm().item()
                
        assert grad_count > 0, "No gradients computed"
        assert total_grad_norm > 0, "Gradient norms are zero"
        
    def test_optimizer_step(self):
        """Test optimizer can update parameters."""
        self.model.train()
        optimizer = torch.optim.SGD(self.model.parameters(), lr=1e-2)
        
        # Store initial parameters
        initial_params = {name: param.clone() for name, param in self.model.named_parameters()}
        
        data = create_sample_data(
            batch_size=1,
            image_size=(3, 16, 16),
            text_max_len=16,
            code_max_len=16
        )
        data = {k: v.to(self.device) if isinstance(v, torch.Tensor) else v for k, v in data.items()}
        
        # Training step
        optimizer.zero_grad()
        outputs = self.model(data)
        loss = sum(tensor.mean() for tensor in outputs.values() 
                  if isinstance(tensor, torch.Tensor))
        loss.backward()
        optimizer.step()
        
        # Check parameters changed
        changed_count = 0
        for name, param in self.model.named_parameters():
            if not torch.equal(initial_params[name], param):
                changed_count += 1
                
        assert changed_count > 0, "No parameters were updated"
        
    def test_training_mode_switching(self):
        """Test switching between train and eval modes."""
        data = create_sample_data(
            batch_size=2,
            image_size=(3, 24, 24),
            text_max_len=24,
            code_max_len=24
        )
        data = {k: v.to(self.device) if isinstance(v, torch.Tensor) else v for k, v in data.items()}
        
        # Train mode
        self.model.train()
        assert self.model.training == True
        train_outputs = self.model(data)
        
        # Eval mode
        self.model.eval()
        assert self.model.training == False
        with torch.no_grad():
            eval_outputs = self.model(data)
            
        # Should have same structure but potentially different values
        assert set(train_outputs.keys()) == set(eval_outputs.keys())


class TestModelPersistenceIntegration:
    """Test complete model persistence workflows."""
    
    def setup_method(self):
        """Set up persistence tests."""
        set_seed(42)
        self.device = get_device()
        self.config = AssemblyConfig(total_parameters=15000)
        self.model = CompositionalAssemblyNetwork(self.config).to(self.device)
        
    def test_save_load_inference_consistency(self):
        """Test that saved/loaded models produce identical inference results."""
        with tempfile.TemporaryDirectory() as tmp_dir:
            save_path = Path(tmp_dir) / "consistency_model"
            
            # Prepare test data
            data = create_sample_data(
                batch_size=3,
                image_size=(3, 32, 32),
                text_max_len=64,
                code_max_len=64
            )
            data = {k: v.to(self.device) if isinstance(v, torch.Tensor) else v for k, v in data.items()}
            
            # Get original outputs
            self.model.eval()
            with torch.no_grad():
                original_outputs = self.model(data)
                
            # Save model
            config_dict = {
                'model': {
                    'total_parameters': self.config.total_parameters,
                    'hidden_dim': self.config.hidden_dim
                }
            }
            save_model(self.model, save_path, config_dict)
            
            # Load model
            loaded_model, _ = load_model(
                CompositionalAssemblyNetwork, save_path, self.device
            )
            
            # Get loaded outputs
            loaded_model.eval()
            with torch.no_grad():
                loaded_outputs = loaded_model(data)
                
            # Compare outputs
            for key in original_outputs.keys():
                if key in loaded_outputs:
                    torch.testing.assert_close(
                        original_outputs[key],
                        loaded_outputs[key],
                        atol=1e-6,
                        rtol=1e-6
                    )
                    
    def test_multiple_save_load_cycles(self):
        """Test multiple save/load cycles preserve model integrity."""
        with tempfile.TemporaryDirectory() as tmp_dir:
            base_path = Path(tmp_dir) / "cycle_model"
            
            config_dict = {'model': {'total_parameters': self.config.total_parameters}}
            current_model = self.model
            
            # Perform multiple save/load cycles
            for cycle in range(3):
                save_path = base_path.with_name(f"{base_path.name}_cycle_{cycle}")
                
                # Save current model
                save_model(current_model, save_path, config_dict)
                
                # Load as new model
                loaded_model, _ = load_model(
                    CompositionalAssemblyNetwork, save_path, self.device
                )
                
                # Test inference consistency
                data = create_sample_data(
                    batch_size=1,
                    image_size=(3, 16, 16),
                    text_max_len=32,
                    code_max_len=32
                )
                data = {k: v.to(self.device) if isinstance(v, torch.Tensor) else v for k, v in data.items()}
                
                current_model.eval()
                loaded_model.eval()
                
                with torch.no_grad():
                    current_outputs = current_model(data)
                    loaded_outputs = loaded_model(data)
                    
                # Verify consistency
                for key in current_outputs.keys():
                    if key in loaded_outputs:
                        assert torch.allclose(
                            current_outputs[key], loaded_outputs[key], atol=1e-6
                        )
                        
                current_model = loaded_model


class TestResourceManagement:
    """Test resource usage and management."""
    
    def setup_method(self):
        """Set up resource tests."""
        self.device = get_device()
        
    def test_memory_cleanup(self):
        """Test that models can be properly cleaned up."""
        if not torch.cuda.is_available():
            pytest.skip("CUDA not available for memory testing")
            
        torch.cuda.empty_cache()
        initial_memory = torch.cuda.memory_allocated()
        
        # Create and use model
        config = AssemblyConfig(total_parameters=100000)
        model = CompositionalAssemblyNetwork(config).to(self.device)
        
        data = create_sample_data(
            batch_size=4,
            image_size=(3, 32, 32),
            text_max_len=32,
            code_max_len=32
        )
        data = {k: v.to(self.device) if isinstance(v, torch.Tensor) else v for k, v in data.items()}
        
        model.eval()
        with torch.no_grad():
            _ = model(data)
            
        # Clean up
        del model
        del data
        torch.cuda.empty_cache()
        
        final_memory = torch.cuda.memory_allocated()
        memory_increase = final_memory - initial_memory
        
        # Memory usage should not grow significantly
        assert memory_increase < 50_000_000  # Less than 50MB permanent increase
        
    def test_model_size_reporting(self):
        """Test model size reporting utilities."""
        config = AssemblyConfig(total_parameters=25000)
        model = CompositionalAssemblyNetwork(config)
        
        info = get_model_info(model)
        
        assert 'total_parameters' in info
        assert 'model_size_mb' in info
        assert info['total_parameters'] > 0
        assert info['model_size_mb'] > 0
        
        # Test size formatting
        size_str = format_size(info['model_size_mb'] * 1024 * 1024)
        assert 'MB' in size_str or 'KB' in size_str


class TestErrorRecovery:
    """Test error handling and recovery scenarios."""
    
    def test_invalid_input_handling(self):
        """Test model behavior with invalid inputs."""
        config = AssemblyConfig(total_parameters=10000)
        model = CompositionalAssemblyNetwork(config)
        model.eval()
        
        # Test with mismatched batch sizes (this should be handled gracefully)
        # The model should either work or raise a clear error
        try:
            data = create_sample_data(batch_size=2, image_size=(3, 32, 32))
            # Modify one tensor to have wrong batch size
            data['image'] = data['image'][:1]  # Reduce batch size
            
            with torch.no_grad():
                outputs = model(data)
                
        except (RuntimeError, ValueError, AssertionError) as e:
            # Expected error for mismatched dimensions
            assert len(str(e)) > 0  # Error message should be informative
            
    def test_device_mismatch_handling(self):
        """Test handling of device mismatches."""
        config = AssemblyConfig(total_parameters=5000)
        model = CompositionalAssemblyNetwork(config)
        
        # Model on CPU, data on CPU (should work)
        data = create_sample_data(batch_size=1, image_size=(3, 16, 16))
        
        model.eval()
        with torch.no_grad():
            outputs = model(data)  # Should work
            
        assert isinstance(outputs, dict)


if __name__ == "__main__":
    print("🧪 Running integration and smoke tests...")
    
    # Run smoke tests
    print("\n🔥 Smoke Tests:")
    
    # Test imports
    try:
        from creativity_nn import CompositionalAssemblyNetwork, AssemblyConfig
        print("✅ Import smoke test passed")
    except Exception as e:
        print(f"❌ Import smoke test failed: {e}")
        
    # Test quick inference
    try:
        set_seed(42)
        config = AssemblyConfig(total_parameters=5000)
        model = CompositionalAssemblyNetwork(config)
        data = create_sample_data(batch_size=1, image_size=(3, 16, 16))
        
        model.eval()
        with torch.no_grad():
            outputs = model(data)
            
        print("✅ Quick inference smoke test passed")
    except Exception as e:
        print(f"❌ Quick inference smoke test failed: {e}")
        
    print("\n🧪 Integration tests completed!")
    print("Use 'pytest tests/test_integration.py -v' for detailed testing")
