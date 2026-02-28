"""
Utility functions for Creativity Neural Network (JAX version)

Provides configuration loading, model saving/loading, sample data generation,
and JAX-compatible device/memory utilities.
"""

import yaml
import jax
import jax.numpy as jnp
import numpy as np
from pathlib import Path
from typing import Dict, Any, Tuple, Optional
import logging

logger = logging.getLogger(__name__)


def load_config(config_path: str) -> Dict[str, Any]:
    """Load configuration from YAML file."""
    config_path = Path(config_path)

    if not config_path.exists():
        package_dir = Path(__file__).parent.parent.parent
        config_path = package_dir / "configs" / "phase2_config.yaml"

    if not config_path.exists():
        logger.warning(f"Config file not found: {config_path}. Using default config.")
        return get_default_config()

    try:
        with open(config_path, "r") as f:
            config = yaml.safe_load(f)
        return config
    except Exception as e:
        logger.error(f"Error loading config: {e}")
        return get_default_config()


def get_default_config() -> Dict[str, Any]:
    """Get default configuration for the model."""
    return {
        "model": {
            "total_parameters": 100000000,
            "assembly_patterns": {
                "recursive_composition": True,
                "geometric_constraints": True,
                "crystalline_structure": True,
                "quantum_superposition": True,
            },
            "encoders": {
                "image": {
                    "type": "CrystallineVisionTransformer",
                    "parameters": 30000000,
                    "embed_dim": 768,
                },
                "text": {
                    "type": "GeometricConstraintBERT",
                    "parameters": 35000000,
                    "hidden_size": 768,
                },
                "code": {
                    "type": "RecursiveCompositionCodeBERT",
                    "parameters": 35000000,
                    "hidden_size": 768,
                },
            },
        },
        "training": {
            "batch_size": 32,
            "learning_rate": 1e-4,
            "epochs": 100,
        },
    }


def save_model(params: Any, path: str, config: Optional[Dict[str, Any]] = None):
    """Save model parameters and configuration using Flax serialization."""
    import flax.serialization

    save_path = Path(path)
    save_path.parent.mkdir(parents=True, exist_ok=True)

    params_path = save_path.with_suffix(".msgpack")
    with open(params_path, "wb") as f:
        f.write(flax.serialization.to_bytes(params))

    logger.info(f"Model saved to {params_path}")

    if config:
        config_path = save_path.with_suffix(".yaml")
        with open(config_path, "w") as f:
            yaml.dump(config, f, default_flow_style=False)
        logger.info(f"Config saved to {config_path}")


def load_model(
    model_class, path: str, config=None
) -> Tuple[Any, Dict[str, Any]]:
    """Load model parameters and configuration."""
    import flax.serialization

    load_path = Path(path)

    if load_path.suffix != ".msgpack":
        load_path = load_path.with_suffix(".msgpack")

    if not load_path.exists():
        raise FileNotFoundError(f"Model file not found: {load_path}")

    with open(load_path, "rb") as f:
        params = flax.serialization.from_bytes(None, f.read())

    config_path = load_path.with_suffix(".yaml")
    if config_path.exists():
        with open(config_path, "r") as f:
            loaded_config = yaml.safe_load(f)
    else:
        loaded_config = get_default_config()

    logger.info(f"Model loaded from {load_path}")

    return params, loaded_config


def create_sample_data(
    batch_size: int = 4,
    image_size: Tuple[int, ...] = (224, 224, 3),
    text_max_len: int = 512,
    code_max_len: int = 1024,
    rng_key: Optional[jnp.ndarray] = None,
) -> Dict[str, jnp.ndarray]:
    """Create sample data for testing and demonstration.

    Returns JAX arrays in NHWC format (JAX convention for images).
    """
    if rng_key is None:
        rng_key = jax.random.PRNGKey(42)

    k1, k2, k3 = jax.random.split(rng_key, 3)

    image_data = jax.random.normal(k1, (batch_size, *image_size))
    text_data = jax.random.randint(k2, (batch_size, text_max_len), 0, 30522)
    text_attention_mask = jnp.ones((batch_size, text_max_len))
    code_data = jax.random.randint(k3, (batch_size, code_max_len), 0, 50000)
    code_attention_mask = jnp.ones((batch_size, code_max_len))

    return {
        "image": image_data,
        "text": text_data,
        "text_attention_mask": text_attention_mask,
        "code": code_data,
        "code_attention_mask": code_attention_mask,
    }


def setup_logging(log_level: str = "INFO") -> None:
    """Setup logging configuration."""
    logging.basicConfig(
        level=getattr(logging, log_level.upper()),
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
        handlers=[logging.StreamHandler()],
    )


def get_device() -> str:
    """Get the best available JAX backend device."""
    return jax.default_backend()


def count_parameters(params) -> int:
    """Count the number of parameters in a JAX parameter tree."""
    if params is None:
        raise TypeError("Cannot count parameters of None")
    return sum(x.size for x in jax.tree_util.tree_leaves(params))


def memory_usage() -> Dict[str, float]:
    """Get current memory usage statistics for JAX devices."""
    stats = {}
    devices = jax.devices()
    for i, device in enumerate(devices):
        try:
            mem_stats = device.memory_stats()
            if mem_stats:
                stats[f"{device.platform}_{i}_bytes_in_use"] = (
                    mem_stats.get("bytes_in_use", 0) / 1024**3
                )
        except Exception:
            pass
    return stats


def set_seed(seed: int = 42) -> jnp.ndarray:
    """Create a JAX PRNG key from a seed.

    Unlike PyTorch, JAX uses explicit PRNG keys rather than global state.
    Returns a JAX PRNGKey for use with jax.random functions.
    """
    np.random.seed(seed)
    return jax.random.PRNGKey(seed)


def validate_config(config: Dict[str, Any]) -> bool:
    """Validate configuration dictionary has required fields."""
    required_keys = ["model"]
    for key in required_keys:
        if key not in config:
            return False

    model_config = config.get("model", {})
    if "encoders" in model_config:
        for modality in ["image", "text", "code"]:
            if modality not in model_config["encoders"]:
                return False
    return True


def format_size(num_bytes: int) -> str:
    """Format byte count as human-readable string."""
    for unit in ["B", "KB", "MB", "GB", "TB"]:
        if abs(num_bytes) < 1024.0:
            return f"{num_bytes:.1f} {unit}"
        num_bytes /= 1024.0
    return f"{num_bytes:.1f} PB"


def get_model_info(params) -> Dict[str, Any]:
    """Get model information from parameter tree."""
    num_params = count_parameters(params)
    return {
        "total_parameters": num_params,
        "total_parameters_formatted": format_size(num_params * 4),
        "num_leaves": len(jax.tree_util.tree_leaves(params)),
    }
