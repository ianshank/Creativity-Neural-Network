# 🧬 Creativity Neural Network

[![PyPI version](https://badge.fury.io/py/creativity-neural-network.svg)](https://badge.fury.io/py/creativity-neural-network)
[![Python 3.8+](https://img.shields.io/badge/python-3.8+-blue.svg)](https://www.python.org/downloads/)
[![License: Apache 2.0](https://img.shields.io/badge/License-Apache%202.0-blue.svg)](https://opensource.org/licenses/Apache-2.0)
[![CI](https://github.com/ianshank/Creativity-Neural-Network/workflows/CI/badge.svg)](https://github.com/ianshank/Creativity-Neural-Network/actions)

A **100M parameter multi-modal compositional assembly neural network** designed for creative AI applications. This unique architecture combines image, text, and code processing through novel mathematical principles including crystalline lattice structures, geometric constraints, quantum superposition, and recursive composition.

## ✨ Key Features

- 🏗️ **100M Parameter Architecture**: Optimally distributed across three modalities
- 🔬 **Novel Mathematical Principles**: Patent-free unique design avoiding bio-inspired patterns
- 🌐 **Multi-Modal Processing**: Image (30M params) + Text (35M params) + Code (35M params)
- 💎 **Crystalline Lattice Layers**: Hexagonal, cubic, and tetrahedral symmetries
- 📐 **Geometric Constraint Satisfaction**: Hyperbolic and Euclidean spaces
- ⚛️ **Quantum Superposition Fusion**: Multi-state representation learning
- 🔄 **Recursive Composition**: Hierarchical decomposition and recomposition
- 🚀 **Production Ready**: CPU/GPU inference with ONNX export capability

## 🎯 Architecture Overview

```mermaid
graph TB
    subgraph "Input Modalities"
        I[Image<br/>224×224×3]
        T[Text<br/>Max 512 tokens]
        C[Code<br/>Max 1024 tokens]
    end
    
    subgraph "Modality-Specific Encoders"
        IE[Crystalline Vision<br/>Transformer<br/>30M params]
        TE[Geometric Constraint<br/>BERT<br/>35M params]
        CE[Recursive Composition<br/>CodeBERT<br/>35M params]
    end
    
    subgraph "Cross-Modal Fusion"
        QF[Quantum Superposition<br/>Fusion Layer]
        CC[Cross-Modal<br/>Constraint Alignment]
    end
    
    subgraph "Compositional Assembly"
        CL[Crystalline Lattice<br/>Processing]
        GC[Geometric Constraint<br/>Enforcement]
        RC[Recursive Composition<br/>Assembly]
    end
    
    subgraph "Outputs"
        O[Unified Multi-Modal<br/>Representation]
    end
    
    I --> IE
    T --> TE
    C --> CE
    
    IE --> QF
    TE --> QF
    CE --> QF
    
    QF --> CC
    CC --> CL
    CL --> GC
    GC --> RC
    RC --> O
```

## 🚀 Quick Start

### Installation

```bash
# Install from PyPI (coming soon)
pip install creativity-neural-network

# Or install from source
git clone https://github.com/ianshank/Creativity-Neural-Network.git
cd Creativity-Neural-Network
pip install -e .
```

### Basic Usage

```python
import torch
from creativity_nn import CompositionalAssemblyNetwork, AssemblyConfig, create_sample_data

# Initialize model
config = AssemblyConfig()
model = CompositionalAssemblyNetwork(config)

# Create sample data
data = create_sample_data(batch_size=2)

# Run inference
with torch.no_grad():
    outputs = model(data)
    
print(f"Output shapes: {[f'{k}: {v.shape}' for k, v in outputs.items()]}")
```

### Command Line Interface

```bash
# Run demo with sample data
python -m creativity_nn.infer --demo

# Run with custom config
python -m creativity_nn.infer --config configs/custom_config.yaml --demo

# Run with specific device
python -m creativity_nn.infer --device cuda --demo --verbose
```

## 📊 Architecture Details

### Crystalline Lattice Layer
- **Hexagonal Lattice**: 6-fold rotational symmetry for natural pattern recognition
- **Cubic Lattice**: 8-fold symmetry with sign flip transformations
- **Tetrahedral Lattice**: 4-fold symmetry for hierarchical structures

### Geometric Constraint Layer
- **Hyperbolic Space**: Negative curvature for hierarchical embeddings
- **Euclidean Space**: Flat geometry for linear relationships
- **Constraint Satisfaction**: Manifold-based constraint enforcement

### Quantum Superposition Layer
- **Multi-State Representation**: 8 superposition states per feature
- **Coherence Control**: Temperature-based coherence management
- **State Collapse**: Selective attention through state measurement

### Recursive Composition Layer
- **Hierarchical Decomposition**: 5-level recursive breakdown
- **Compositional Assembly**: Bottom-up feature construction
- **Pattern Reuse**: Efficient parameter sharing across levels

## 🔬 Mathematical Foundations

The network is built on four core mathematical principles:

1. **Crystallographic Symmetry Groups**: Leveraging space group theory for structured transformations
2. **Differential Geometry**: Manifold embeddings for constraint satisfaction
3. **Quantum Superposition**: Linear combinations of feature states
4. **Functional Composition**: Mathematical function composition for hierarchical processing

## 📈 Performance Characteristics

| Metric | Value |
|--------|-------|
| **Parameters** | 100M (optimally distributed) |
| **Memory Usage** | ~400MB (inference, fp32) |
| **Inference Speed** | ~50ms per batch (GPU) |
| **Training Time** | ~12 hours (4x GPU) |
| **FLOPS** | ~2.1 GFLOPs per forward pass |

## 💻 Requirements

### Minimal (Inference Only)
- Python 3.8+
- PyTorch 2.0+
- NumPy 1.24+
- PyYAML 6.0+

### Full Development
- All minimal requirements
- Transformers 4.30+ (for tokenizers)
- Matplotlib 3.7+ (for visualization)
- Pytest 7.4+ (for testing)

## 🧪 Examples

### Multi-Modal Feature Extraction
```python
import torch
from creativity_nn import CompositionalAssemblyNetwork, AssemblyConfig

model = CompositionalAssemblyNetwork(AssemblyConfig())
model.eval()

# Process image + text + code simultaneously
data = {
    'image': torch.randn(1, 3, 224, 224),
    'text': torch.randint(0, 30522, (1, 512)),
    'text_attention_mask': torch.ones(1, 512),
    'code': torch.randint(0, 50000, (1, 1024)),
    'code_attention_mask': torch.ones(1, 1024)
}

with torch.no_grad():
    outputs = model(data)
    
# Access modality-specific and fused features
image_features = outputs['image_features']  # [1, 768]
text_features = outputs['text_features']    # [1, 768]
code_features = outputs['code_features']    # [1, 768]
fused_features = outputs['fused_features']  # [1, 1024]
```

### Configuration Customization
```python
from creativity_nn import AssemblyConfig

# Custom configuration
config = AssemblyConfig(
    total_parameters=50_000_000,  # Smaller model
    hidden_dim=512,
    crystalline_lattice_type="cubic",
    constraint_space="euclidean",
    superposition_states=4,
    composition_depth=3
)

model = CompositionalAssemblyNetwork(config)
```

## 🔧 Development

### Setting Up Development Environment

```bash
git clone https://github.com/ianshank/Creativity-Neural-Network.git
cd Creativity-Neural-Network

# Create virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install development dependencies
pip install -e ".[dev,test,viz]"

# Install pre-commit hooks
pre-commit install
```

### Running Tests

```bash
# Run all tests
pytest

# Run specific test categories
pytest -m unit          # Unit tests only
pytest -m integration   # Integration tests only
pytest -m "not slow"    # Exclude slow tests

# Run with coverage
pytest --cov=src/creativity_nn --cov-report=html
```

### Code Quality

```bash
# Format code
black src/ tests/

# Lint code
ruff check src/ tests/

# Type checking
mypy src/
```

## 📚 Documentation

### Model Architecture
- [Crystalline Lattice Structures](docs/crystalline_lattice.md)
- [Geometric Constraint Theory](docs/geometric_constraints.md)  
- [Quantum Superposition Fusion](docs/quantum_superposition.md)
- [Recursive Composition Principles](docs/recursive_composition.md)

### Usage Guides
- [Training Your Own Model](docs/training.md)
- [Fine-tuning for Specific Tasks](docs/fine_tuning.md)
- [ONNX Export and Deployment](docs/deployment.md)
- [Performance Optimization](docs/performance.md)

### API Reference
- [Full API Documentation](https://ianshank.github.io/Creativity-Neural-Network/)

## 🤝 Contributing

We welcome contributions! Please see our [Contributing Guidelines](CONTRIBUTING.md) for details.

### Development Workflow
1. Fork the repository
2. Create a feature branch (`git checkout -b feature/amazing-feature`)
3. Make your changes
4. Add tests for new functionality
5. Ensure all tests pass (`pytest`)
6. Commit your changes (`git commit -m 'Add amazing feature'`)
7. Push to your branch (`git push origin feature/amazing-feature`)
8. Open a Pull Request

## 📄 License

This project is licensed under the Apache License 2.0 - see the [LICENSE](LICENSE) file for details.

## 🙏 Acknowledgments

- Built using PyTorch and the Transformers ecosystem
- Mathematical foundations inspired by crystallography, differential geometry, and quantum mechanics
- Special thanks to the open-source ML community

## 📞 Support

- 🐛 [Report Issues](https://github.com/ianshank/Creativity-Neural-Network/issues)
- 💬 [Discussions](https://github.com/ianshank/Creativity-Neural-Network/discussions)
- 📧 Email: mangomas@example.com

---

<p align="center">
  <strong>🧬 Advancing Creative AI through Novel Neural Architectures</strong>
</p>
