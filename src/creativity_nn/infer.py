#!/usr/bin/env python3
"""
Creativity Neural Network Inference CLI

Command-line interface for running inference with the Compositional Assembly Network.

Usage:
    python -m creativity_nn.infer --help
    python -m creativity_nn.infer --model_path weights/model.pth --config configs/config.yaml
"""

import argparse
import sys
import torch
import time
import json
from pathlib import Path
from typing import Dict, Any

from .models import CompositionalAssemblyNetwork, AssemblyConfig
from .utils import load_config, load_model, create_sample_data, setup_logging, get_device, set_seed


def parse_args():
    """Parse command line arguments"""
    parser = argparse.ArgumentParser(
        description="Creativity Neural Network Inference CLI",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Run with sample data
  python -m creativity_nn.infer --demo
  
  # Run with custom config
  python -m creativity_nn.infer --config configs/phase2_config.yaml --demo
  
  # Run inference on specific model
  python -m creativity_nn.infer --model_path weights/model.pth --demo
        """
    )
    
    parser.add_argument(
        "--model_path",
        type=str,
        default=None,
        help="Path to model weights (.pth file)"
    )
    
    parser.add_argument(
        "--config",
        type=str, 
        default="configs/phase2_config.yaml",
        help="Path to configuration file"
    )
    
    parser.add_argument(
        "--device",
        type=str,
        default="auto",
        choices=["auto", "cpu", "cuda", "mps"],
        help="Device to run inference on"
    )
    
    parser.add_argument(
        "--batch_size",
        type=int,
        default=1,
        help="Batch size for inference"
    )
    
    parser.add_argument(
        "--demo",
        action="store_true",
        help="Run demo with sample data"
    )
    
    parser.add_argument(
        "--output",
        type=str,
        default=None,
        help="Output file for results (JSON format)"
    )
    
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Enable verbose logging"
    )
    
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for reproducibility"
    )
    
    return parser.parse_args()


def initialize_model(config: Dict[str, Any], device: str) -> CompositionalAssemblyNetwork:
    """Initialize the neural network model"""
    
    # Create assembly config from loaded config
    assembly_config = AssemblyConfig()
    
    if 'model' in config:
        model_config = config['model']
        assembly_config.total_parameters = model_config.get('total_parameters', 100_000_000)
        assembly_config.hidden_dim = model_config.get('hidden_dim', 768)
        
        # Update encoder parameters if available
        if 'encoders' in model_config:
            encoders = model_config['encoders']
            if 'image' in encoders:
                assembly_config.image_encoder_params = encoders['image'].get('parameters', 30_000_000)
            if 'text' in encoders:
                assembly_config.text_encoder_params = encoders['text'].get('parameters', 35_000_000)
            if 'code' in encoders:
                assembly_config.code_encoder_params = encoders['code'].get('parameters', 35_000_000)
    
    # Create and initialize model
    model = CompositionalAssemblyNetwork(assembly_config)
    model.to(device)
    model.eval()
    
    return model


def run_inference(model: CompositionalAssemblyNetwork, 
                 input_data: Dict[str, torch.Tensor],
                 device: str) -> Dict[str, Any]:
    """Run inference on input data"""
    
    # Move data to device
    device_data = {k: v.to(device) if isinstance(v, torch.Tensor) else v 
                   for k, v in input_data.items()}
    
    # Run inference
    start_time = time.time()
    
    with torch.no_grad():
        try:
            outputs = model(device_data)
            inference_time = time.time() - start_time
            
            # Convert outputs to CPU for JSON serialization
            cpu_outputs = {}
            for key, value in outputs.items():
                if isinstance(value, torch.Tensor):
                    cpu_outputs[key] = {
                        'shape': list(value.shape),
                        'dtype': str(value.dtype),
                        'mean': float(value.mean().cpu()),
                        'std': float(value.std().cpu()),
                        'min': float(value.min().cpu()),
                        'max': float(value.max().cpu())
                    }
                else:
                    cpu_outputs[key] = value
            
            return {
                'outputs': cpu_outputs,
                'inference_time_seconds': inference_time,
                'batch_size': device_data['image'].shape[0] if 'image' in device_data else 1,
                'device': device,
                'success': True
            }
            
        except Exception as e:
            return {
                'error': str(e),
                'inference_time_seconds': time.time() - start_time,
                'device': device,
                'success': False
            }


def main():
    """Main CLI function"""
    args = parse_args()
    
    # Setup logging
    log_level = "DEBUG" if args.verbose else "INFO"
    setup_logging(log_level)
    
    # Set random seed
    set_seed(args.seed)
    
    # Determine device
    if args.device == "auto":
        device = get_device()
    else:
        device = args.device
    
    print(f"🧬 Creativity Neural Network Inference CLI")
    print(f"   Device: {device}")
    print(f"   Config: {args.config}")
    print(f"   Model: {args.model_path or 'Random initialization'}")
    print()
    
    try:
        # Load configuration
        print("📋 Loading configuration...")
        config = load_config(args.config)
        
        # Initialize model
        print("🏗️  Initializing model...")
        if args.model_path and Path(args.model_path).exists():
            model, loaded_config = load_model(CompositionalAssemblyNetwork, args.model_path, device)
            config.update(loaded_config)  # Merge configs
            print(f"   ✅ Loaded model from {args.model_path}")
        else:
            model = initialize_model(config, device)
            print(f"   ✅ Initialized model with random weights")
        
        # Count parameters
        total_params = sum(p.numel() for p in model.parameters())
        print(f"   📊 Total parameters: {total_params:,}")
        
        if args.demo:
            # Create sample data
            print("🎲 Creating sample data...")
            input_data = create_sample_data(
                batch_size=args.batch_size,
                image_size=(3, 224, 224),
                text_max_len=512,
                code_max_len=1024
            )
            print(f"   ✅ Created sample batch (size: {args.batch_size})")
            
            # Run inference
            print("🚀 Running inference...")
            results = run_inference(model, input_data, device)
            
            if results['success']:
                print(f"   ✅ Inference completed in {results['inference_time_seconds']:.3f}s")
                print(f"   📊 Output shapes:")
                for name, output_info in results['outputs'].items():
                    if isinstance(output_info, dict) and 'shape' in output_info:
                        shape_str = 'x'.join(map(str, output_info['shape']))
                        print(f"      {name}: {shape_str}")
            else:
                print(f"   ❌ Inference failed: {results['error']}")
                return 1
            
            # Save results if requested
            if args.output:
                output_path = Path(args.output)
                output_path.parent.mkdir(parents=True, exist_ok=True)
                
                with open(output_path, 'w') as f:
                    json.dump(results, f, indent=2)
                print(f"   💾 Results saved to {output_path}")
            
            # Print summary
            print("\n🎉 Demo completed successfully!")
            print(f"   Model: Compositional Assembly Network (100M parameters)")
            print(f"   Architecture: Multi-modal (image + text + code)")
            print(f"   Inference time: {results['inference_time_seconds']:.3f}s")
            print(f"   Device: {device}")
            
        else:
            print("ℹ️  Use --demo flag to run inference with sample data")
            print("   Or provide custom input data for inference")
    
    except Exception as e:
        print(f"❌ Error: {e}")
        if args.verbose:
            import traceback
            traceback.print_exc()
        return 1
    
    return 0


if __name__ == "__main__":
    sys.exit(main())
