#!/usr/bin/env python3
"""
Creativity Neural Network Inference CLI (JAX version)

Command-line interface for running inference with the Compositional Assembly Network.

Usage:
    python -m creativity_nn.infer --help
    python -m creativity_nn.infer --demo
    python -m creativity_nn.infer --config configs/phase2_config.yaml --demo
"""

import argparse
import sys
import time
import json
from pathlib import Path
from typing import Dict, Any

import jax
import jax.numpy as jnp
import numpy as np

from .config import AssemblyConfig
from .network import CompositionalAssemblyNetwork
from .utils import load_config, load_model, create_sample_data, setup_logging, get_device, set_seed


def parse_args():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(
        description="Creativity Neural Network Inference CLI (JAX)",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Run with sample data
  python -m creativity_nn.infer --demo

  # Run with custom config
  python -m creativity_nn.infer --config configs/phase2_config.yaml --demo
        """,
    )

    parser.add_argument(
        "--model_path", type=str, default=None, help="Path to model weights (.msgpack file)"
    )
    parser.add_argument(
        "--config", type=str, default="configs/phase2_config.yaml", help="Path to configuration file"
    )
    parser.add_argument(
        "--device", type=str, default="auto", choices=["auto", "cpu", "gpu", "tpu"],
        help="Device to run inference on",
    )
    parser.add_argument("--batch_size", type=int, default=1, help="Batch size for inference")
    parser.add_argument("--demo", action="store_true", help="Run demo with sample data")
    parser.add_argument("--output", type=str, default=None, help="Output file for results (JSON)")
    parser.add_argument("--verbose", action="store_true", help="Enable verbose logging")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for reproducibility")

    return parser.parse_args()


def initialize_model(config: Dict[str, Any], rng_key):
    """Initialize the neural network model and return (model, params)."""
    assembly_config = AssemblyConfig()

    if "model" in config:
        model_config = config["model"]
        assembly_config.total_parameters = model_config.get("total_parameters", 100_000_000)
        assembly_config.hidden_dim = model_config.get("hidden_dim", 768)

        if "encoders" in model_config:
            encoders = model_config["encoders"]
            if "image" in encoders:
                assembly_config.image_encoder_params = encoders["image"].get("parameters", 30_000_000)
            if "text" in encoders:
                assembly_config.text_encoder_params = encoders["text"].get("parameters", 35_000_000)
            if "code" in encoders:
                assembly_config.code_encoder_params = encoders["code"].get("parameters", 35_000_000)

    model = CompositionalAssemblyNetwork(config=assembly_config)

    # Initialize parameters with sample input
    sample_data = create_sample_data(batch_size=1, rng_key=rng_key)
    init_rng = jax.random.PRNGKey(0)
    params = model.init(
        init_rng,
        sample_data["image"],
        sample_data["text"],
        sample_data["text_attention_mask"],
        sample_data["code"],
        sample_data["code_attention_mask"],
    )

    return model, params


def run_inference(model, params, input_data: Dict[str, jnp.ndarray]) -> Dict[str, Any]:
    """Run inference on input data."""
    start_time = time.time()

    try:
        outputs = model.apply(
            params,
            input_data["image"],
            input_data["text"],
            input_data["text_attention_mask"],
            input_data["code"],
            input_data["code_attention_mask"],
        )
        inference_time = time.time() - start_time

        cpu_outputs = {}
        for key, value in outputs.items():
            if isinstance(value, (jnp.ndarray, np.ndarray)):
                arr = np.asarray(value)
                cpu_outputs[key] = {
                    "shape": list(arr.shape),
                    "dtype": str(arr.dtype),
                    "mean": float(arr.mean()),
                    "std": float(arr.std()),
                    "min": float(arr.min()),
                    "max": float(arr.max()),
                }
            elif isinstance(value, dict):
                cpu_outputs[key] = {
                    k: {"shape": list(np.asarray(v).shape)} if hasattr(v, "shape") else str(v)
                    for k, v in value.items()
                }
            else:
                cpu_outputs[key] = str(value)

        return {
            "outputs": cpu_outputs,
            "inference_time_seconds": inference_time,
            "batch_size": int(input_data["image"].shape[0]),
            "device": get_device(),
            "success": True,
        }

    except Exception as e:
        return {
            "error": str(e),
            "inference_time_seconds": time.time() - start_time,
            "device": get_device(),
            "success": False,
        }


def main():
    """Main CLI function."""
    args = parse_args()

    log_level = "DEBUG" if args.verbose else "INFO"
    setup_logging(log_level)

    rng_key = set_seed(args.seed)
    device = get_device() if args.device == "auto" else args.device

    print("Creativity Neural Network Inference CLI (JAX)")
    print(f"   Device: {device}")
    print(f"   Config: {args.config}")
    print(f"   Model: {args.model_path or 'Random initialization'}")
    print()

    try:
        print("Loading configuration...")
        config = load_config(args.config)

        print("Initializing model...")
        if args.model_path and Path(args.model_path).exists():
            params, loaded_config = load_model(
                CompositionalAssemblyNetwork, args.model_path
            )
            config.update(loaded_config)
            model = CompositionalAssemblyNetwork(config=AssemblyConfig())
            print(f"   Loaded model from {args.model_path}")
        else:
            model, params = initialize_model(config, rng_key)
            print("   Initialized model with random weights")

        from .utils import count_parameters
        total_params = count_parameters(params)
        print(f"   Total parameters: {total_params:,}")

        if args.demo:
            print("Creating sample data...")
            input_data = create_sample_data(
                batch_size=args.batch_size,
                image_size=(224, 224, 3),
                text_max_len=512,
                code_max_len=1024,
                rng_key=rng_key,
            )
            print(f"   Created sample batch (size: {args.batch_size})")

            print("Running inference...")
            results = run_inference(model, params, input_data)

            if results["success"]:
                print(f"   Inference completed in {results['inference_time_seconds']:.3f}s")
                print("   Output shapes:")
                for name, output_info in results["outputs"].items():
                    if isinstance(output_info, dict) and "shape" in output_info:
                        shape_str = "x".join(map(str, output_info["shape"]))
                        print(f"      {name}: {shape_str}")
            else:
                print(f"   Inference failed: {results['error']}")
                return 1

            if args.output:
                output_path = Path(args.output)
                output_path.parent.mkdir(parents=True, exist_ok=True)
                with open(output_path, "w") as f:
                    json.dump(results, f, indent=2)
                print(f"   Results saved to {output_path}")

            print("\nDemo completed successfully!")
            print("   Model: Compositional Assembly Network (100M parameters)")
            print("   Architecture: Multi-modal (image + text + code)")
            print(f"   Inference time: {results['inference_time_seconds']:.3f}s")
            print(f"   Device: {device}")

        else:
            print("Use --demo flag to run inference with sample data")

    except Exception as e:
        print(f"Error: {e}")
        if args.verbose:
            import traceback
            traceback.print_exc()
        return 1

    return 0


if __name__ == "__main__":
    sys.exit(main())
