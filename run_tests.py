#!/usr/bin/env python3
"""
Test runner for Creativity Neural Network.

This script runs the complete test suite including unit tests,
integration tests, smoke tests, and coverage reporting.

Usage:
    python run_tests.py                    # Run all tests
    python run_tests.py --fast            # Run only fast tests
    python run_tests.py --smoke           # Run only smoke tests
    python run_tests.py --coverage        # Run with coverage reporting
    python run_tests.py --gpu             # Run GPU tests (if available)
"""

import sys
import subprocess
import argparse
from pathlib import Path
import torch

def main():
    """Main test runner function."""
    parser = argparse.ArgumentParser(description="Run Creativity Neural Network tests")
    
    parser.add_argument(
        "--fast", 
        action="store_true", 
        help="Run only fast tests (exclude slow/integration tests)"
    )
    parser.add_argument(
        "--smoke", 
        action="store_true", 
        help="Run only smoke tests for quick validation"
    )
    parser.add_argument(
        "--coverage", 
        action="store_true", 
        help="Run tests with coverage reporting"
    )
    parser.add_argument(
        "--gpu", 
        action="store_true", 
        help="Include GPU-specific tests"
    )
    parser.add_argument(
        "--verbose", "-v", 
        action="store_true", 
        help="Verbose output"
    )
    parser.add_argument(
        "--parallel", "-n", 
        type=int, 
        default=1, 
        help="Number of parallel test processes"
    )
    
    args = parser.parse_args()
    
    # Base pytest command
    cmd = ["python", "-m", "pytest"]
    
    # Add test selection based on args
    if args.smoke:
        cmd.extend(["-m", "smoke", "tests/test_integration.py::TestSmokeTests"])
    elif args.fast:
        cmd.extend(["-m", "not slow", "tests/"])
    else:
        cmd.append("tests/")
    
    # Add coverage if requested
    if args.coverage:
        cmd.extend([
            "--cov=src/creativity_nn",
            "--cov-report=html",
            "--cov-report=term-missing",
            "--cov-branch"
        ])
    
    # Add GPU tests if requested and available
    if args.gpu and torch.cuda.is_available():
        cmd.extend(["-m", "gpu"])
    elif args.gpu:
        print("⚠️  GPU tests requested but CUDA not available")
        return 1
    
    # Add verbosity
    if args.verbose:
        cmd.append("-v")
    
    # Add parallel execution if requested
    if args.parallel > 1:
        cmd.extend(["-n", str(args.parallel)])
    
    # Print system info
    print("🧬 Creativity Neural Network Test Runner")
    print("=" * 50)
    print(f"Python version: {sys.version}")
    print(f"PyTorch version: {torch.__version__}")
    
    if torch.cuda.is_available():
        print(f"CUDA available: {torch.cuda.get_device_name(0)}")
    else:
        print("CUDA available: No")
    
    print(f"Test command: {' '.join(cmd)}")
    print("=" * 50)
    
    # Run tests
    try:
        result = subprocess.run(cmd, check=False)
        return result.returncode
    except KeyboardInterrupt:
        print("\n⚠️  Tests interrupted by user")
        return 130
    except Exception as e:
        print(f"❌ Error running tests: {e}")
        return 1


def run_smoke_tests():
    """Run quick smoke tests for basic validation."""
    print("🔥 Running smoke tests...")
    
    try:
        # Test basic imports
        from creativity_nn import CompositionalAssemblyNetwork, AssemblyConfig
        from creativity_nn.utils import get_device, create_sample_data, set_seed
        print("✅ Import tests passed")
        
        # Test basic functionality
        set_seed(42)
        device = get_device()
        config = AssemblyConfig(total_parameters=5000)  # Very small
        model = CompositionalAssemblyNetwork(config).to(device)
        
        data = create_sample_data(
            batch_size=1,
            image_size=(3, 16, 16),
            text_max_len=16,
            code_max_len=16
        )
        data = {k: v.to(device) if isinstance(v, torch.Tensor) else v for k, v in data.items()}
        
        model.eval()
        with torch.no_grad():
            outputs = model(data)
            
        assert isinstance(outputs, dict)
        assert len(outputs) > 0
        print("✅ Basic inference test passed")
        
        print("🔥 All smoke tests passed!")
        return 0
        
    except Exception as e:
        print(f"❌ Smoke test failed: {e}")
        import traceback
        traceback.print_exc()
        return 1


if __name__ == "__main__":
    # Quick smoke test option
    if len(sys.argv) == 2 and sys.argv[1] == "--smoke-only":
        sys.exit(run_smoke_tests())
    else:
        sys.exit(main())
