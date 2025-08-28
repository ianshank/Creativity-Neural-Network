"""
Utility functions for Creativity Neural Network

Provides configuration loading, model saving/loading, and sample data generation.
"""

import os
import yaml
import torch
import numpy as np
from pathlib import Path
from typing import Dict, Any, Tuple, Optional
import logging

logger = logging.getLogger(__name__)

def load_config(config_path: str) -> Dict[str, Any]:
    """Load configuration from YAML file"""
    config_path = Path(config_path)
    
    if not config_path.exists():
        # Try relative to package
        package_dir = Path(__file__).parent.parent.parent
        config_path = package_dir / "configs" / "phase2_config.yaml"
    
    if not config_path.exists():
        logger.warning(f"Config file not found: {config_path}. Using default config.")
        return get_default_config()
    
    try:
        with open(config_path, 'r') as f:
            config = yaml.safe_load(f)
        return config
    except Exception as e:
        logger.error(f"Error loading config: {e}")
        return get_default_config()


def get_default_config() -> Dict[str, Any]:
    """Get default configuration for the model"""
    return {
        'model': {
            'total_parameters': 100000000,
            'assembly_patterns': {
                'recursive_composition': True,
                'geometric_constraints': True,
                'crystalline_structure': True,
                'quantum_superposition': True
            },
            'encoders': {
                'image': {
                    'type': 'CrystallineVisionTransformer',
                    'parameters': 30000000,
                    'embed_dim': 768
                },
                'text': {
                    'type': 'GeometricConstraintBERT',
                    'parameters': 35000000,
                    'hidden_size': 768
                },
                'code': {
                    'type': 'RecursiveCompositionCodeBERT', 
                    'parameters': 35000000,
                    'hidden_size': 768
                }
            }
        },
        'training': {
            'batch_size': 32,
            'learning_rate': 1e-4,
            'epochs': 100
        }
    }


def save_model(model: torch.nn.Module, path: str, config: Optional[Dict[str, Any]] = None):
    """Save model weights and configuration"""
    save_path = Path(path)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    
    # Save model state dict
    model_path = save_path.with_suffix('.pth')
    torch.save({
        'model_state_dict': model.state_dict(),
        'model_class': model.__class__.__name__,
        'config': config
    }, model_path)
    
    logger.info(f"Model saved to {model_path}")
    
    # Save config separately if provided
    if config:
        config_path = save_path.with_suffix('.yaml')
        with open(config_path, 'w') as f:
            yaml.dump(config, f, default_flow_style=False)
        logger.info(f"Config saved to {config_path}")


def load_model(model_class, path: str, device: str = "cpu") -> Tuple[torch.nn.Module, Dict[str, Any]]:
    """Load model weights and configuration"""
    load_path = Path(path)
    
    if load_path.suffix != '.pth':
        load_path = load_path.with_suffix('.pth')
    
    if not load_path.exists():
        raise FileNotFoundError(f"Model file not found: {load_path}")
    
    # Load checkpoint
    checkpoint = torch.load(load_path, map_location=device)
    config = checkpoint.get('config', get_default_config())
    
    # Create model instance
    from .models import AssemblyConfig
    assembly_config = AssemblyConfig()
    model = model_class(assembly_config)
    
    # Load state dict
    model.load_state_dict(checkpoint['model_state_dict'])
    model.to(device)
    model.eval()
    
    logger.info(f"Model loaded from {load_path}")
    
    return model, config


def create_sample_data(batch_size: int = 4, 
                      image_size: Tuple[int, int, int] = (3, 224, 224),
                      text_max_len: int = 512,
                      code_max_len: int = 1024) -> Dict[str, torch.Tensor]:
    """Create sample data for testing and demonstration"""
    
    # Create sample image data
    image_data = torch.randn(batch_size, *image_size)
    
    # Create sample text token IDs (simulated)
    text_data = torch.randint(0, 30522, (batch_size, text_max_len))  # BERT vocab size
    text_attention_mask = torch.ones(batch_size, text_max_len)
    
    # Create sample code token IDs (simulated) 
    code_data = torch.randint(0, 50000, (batch_size, code_max_len))  # CodeBERT vocab size
    code_attention_mask = torch.ones(batch_size, code_max_len)
    
    return {
        'image': image_data,
        'text': text_data,
        'text_attention_mask': text_attention_mask,
        'code': code_data,
        'code_attention_mask': code_attention_mask
    }


def setup_logging(log_level: str = "INFO") -> None:
    """Setup logging configuration"""
    logging.basicConfig(
        level=getattr(logging, log_level.upper()),
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        handlers=[logging.StreamHandler()]
    )


def get_device() -> str:
    """Get the best available device for computation"""
    if torch.cuda.is_available():
        return "cuda"
    elif hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
        return "mps" 
    else:
        return "cpu"


def count_parameters(model: torch.nn.Module) -> int:
    """Count the number of trainable parameters in a model"""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def memory_usage() -> Dict[str, float]:
    """Get current memory usage statistics"""
    stats = {}
    
    if torch.cuda.is_available():
        stats['cuda_allocated'] = torch.cuda.memory_allocated() / 1024**3  # GB
        stats['cuda_reserved'] = torch.cuda.memory_reserved() / 1024**3   # GB
        stats['cuda_max_allocated'] = torch.cuda.max_memory_allocated() / 1024**3  # GB
    
    return stats


def set_seed(seed: int = 42) -> None:
    """Set random seeds for reproducibility"""
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    
    # Set deterministic behavior (may impact performance)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
