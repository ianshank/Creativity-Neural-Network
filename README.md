# Creativity Neural Network

[![Python 3.9+](https://img.shields.io/badge/python-3.9+-blue.svg)](https://www.python.org/downloads/)
[![License: Apache 2.0](https://img.shields.io/badge/License-Apache%202.0-blue.svg)](https://opensource.org/licenses/Apache-2.0)
[![JAX](https://img.shields.io/badge/framework-JAX%2FFlax-orange.svg)](https://github.com/google/jax)

A **100M parameter multi-modal compositional assembly neural network** designed for creative AI applications. Built on **JAX/Flax** for high-performance computation, this architecture combines image, text, and code processing through novel mathematical principles.

## Key Features

- **100M Parameter Architecture**: Optimally distributed across three modalities
- **JAX/Flax Backend**: High-performance functional ML framework with JIT compilation, auto-vectorization, and multi-device support
- **Novel Mathematical Principles**: Patent-free unique design using crystallographic symmetry, differential geometry, quantum superposition, and recursive composition
- **Multi-Modal Processing**: Image (30M params) + Text (35M params) + Code (35M params)
- **Per-Node Agent Documentation**: Each computational node has an AGENT.MD with persona, skills, sub-agents, tools, and coding practices
- **Agent-NN Integration**: Extensible agent framework for training loop orchestration and inference-time decision making

## Architecture Overview

```
Input Modalities          Encoders                      Fusion & Assembly

Image [B,224,224,3] --> CrystallineVisionTransformer --> \
                         (hexagonal lattice + ViT)       \
                                                          Quantum Superposition
Text  [B,512]       --> GeometricConstraintBERT --------> Fusion (16 states)
                         (hyperbolic + superposition)     /        |
                                                         /  Geometric Constraint
Code  [B,1024]      --> RecursiveCompositionCodeBERT -->/   Alignment
                         (recursive + cubic lattice)           |
                                                        Recursive Composition
                                                        Assembly --> Output [B,768]
```

## Project Structure

```
src/creativity_nn/
├── AGENT.MD                          # Orchestrator agent documentation
├── config.py                         # AssemblyConfig dataclass
├── network.py                        # CompositionalAssemblyNetwork (main model)
├── models.py                         # Backwards-compatible re-export shim
├── nodes/
│   ├── crystalline_lattice/
│   │   ├── AGENT.MD                  # Discovery Agent persona
│   │   └── layer.py                  # CrystallineLatticeLayer
│   ├── geometric_constraint/
│   │   ├── AGENT.MD                  # Synthesis Agent persona
│   │   └── layer.py                  # GeometricConstraintLayer
│   ├── quantum_superposition/
│   │   ├── AGENT.MD                  # Validation Agent persona
│   │   └── layer.py                  # QuantumSuperpositionLayer
│   ├── recursive_composition/
│   │   ├── AGENT.MD                  # Documentation Agent persona
│   │   └── layer.py                  # RecursiveCompositionLayer
│   └── encoders/
│       ├── vision/
│       │   ├── AGENT.MD              # Vision Specialist
│       │   └── encoder.py            # CrystallineVisionTransformer
│       ├── text/
│       │   ├── AGENT.MD              # Language Analyst
│       │   └── encoder.py            # GeometricConstraintBERT
│       └── code/
│           ├── AGENT.MD              # Code Architect
│           └── encoder.py            # RecursiveCompositionCodeBERT
├── agents/                           # Agent-NN integration modules
│   ├── base_agent.py                 # Abstract agent interface
│   ├── layer_controller.py           # Inference-time agents
│   └── training_monitor.py           # Training loop monitor
├── utils.py                          # JAX-compatible utilities
└── infer.py                          # CLI inference interface
```

## Quick Start

### Installation

```bash
git clone https://github.com/ianshank/Creativity-Neural-Network.git
cd Creativity-Neural-Network
pip install -e .
```

### Basic Usage (JAX/Flax)

```python
import jax
from creativity_nn import CompositionalAssemblyNetwork, AssemblyConfig, create_sample_data

# Initialize model
config = AssemblyConfig()
model = CompositionalAssemblyNetwork(config=config)

# Create sample data
data = create_sample_data(batch_size=2)

# Initialize parameters
params = model.init(
    jax.random.PRNGKey(0),
    data["image"], data["text"], data["text_attention_mask"],
    data["code"], data["code_attention_mask"],
)

# Run inference
outputs = model.apply(
    params,
    data["image"], data["text"], data["text_attention_mask"],
    data["code"], data["code_attention_mask"],
)

print(f"Fused features shape: {outputs['fused_features'].shape}")  # [2, 768]
```

### Command Line Interface

```bash
python -m creativity_nn.infer --demo
python -m creativity_nn.infer --config configs/phase2_config.yaml --demo
```

## Agent-NN Integration

The project includes an extensible agent framework documented in [docs/AGENT_NN_INTEGRATION.md](docs/AGENT_NN_INTEGRATION.md). Four integration patterns are supported:

1. **Training Orchestrators**: External agents that monitor training and suggest adjustments
2. **Inference-Time Agents**: Differentiable modules that make routing/weighting decisions during inference
3. **Internal Representation Agents**: Agents that inspect and modify hidden states between layers
4. **Architecture Search**: Meta-learning agents that search over architectural configurations

Five MangoMAS agents are defined in `configs/phase2_config.yaml`, each aligned to a computational node.

## Requirements

- Python 3.9+
- JAX >= 0.4.20
- Flax >= 0.8.0
- Optax >= 0.1.7
- NumPy >= 1.24.0

## Running Tests

```bash
pytest                            # All tests
pytest tests/test_layers.py       # Layer unit tests
pytest tests/test_jax_compat.py   # JIT/grad/vmap tests
pytest --cov=src/creativity_nn    # With coverage
```

## License

Apache License 2.0

## Acknowledgments

- Built on JAX/Flax for high-performance functional ML
- Mathematical foundations from crystallography, differential geometry, and quantum mechanics
