# Agent-Neural Network Integration Investigation

## Overview

This document investigates how AI agents can be integrated into the Creativity Neural Network's Compositional Assembly Architecture. We identify four integration patterns, ordered from simplest to most ambitious, and recommend a phased implementation approach.

The 5 MangoMAS agents defined in `configs/phase2_config.yaml` map naturally to the network's computational nodes:

| Agent | Architecture | NN Integration Point |
|-------|-------------|---------------------|
| discovery_agent | crystalline_lattice | Monitors lattice pattern quality and symmetry detection |
| synthesis_agent | geometric_constraint | Tunes constraint parameters and manifold projections |
| documentation_agent | recursive_composition | Tracks hierarchical decomposition patterns |
| validation_agent | quantum_superposition | Validates state coherence and measurement quality |
| integration_agent | compositional_assembly | Orchestrates cross-modal fusion decisions |

---

## Pattern A: Agents as Training Loop Orchestrators (External)

**Complexity**: Low | **Impact**: Medium | **Recommended Phase**: 1

Agents operate **outside** the computational graph, making decisions about the training process without modifying the forward/backward pass.

### Architecture

```
                    ┌─────────────────────┐
                    │  Training Loop       │
                    │                     │
  ┌──────────┐     │  forward pass ──────┼──► loss
  │ Discovery │────►│  backward pass      │
  │ Agent     │     │  optimizer step     │
  └──────────┘     └─────────┬───────────┘
                             │
  ┌──────────┐     ┌────────▼─────────┐
  │ Synthesis│────►│ Agent Decisions    │
  │ Agent    │     │ - adjust lr        │
  └──────────┘     │ - modify schedule  │
                   │ - suggest arch     │
  ┌──────────┐     │   changes          │
  │Validation│────►│ - quality gates    │
  │ Agent    │     └───────────────────┘
  └──────────┘
```

### Implementation

```python
class TrainingOrchestrator:
    def __init__(self, model, agents_config):
        self.model = model
        self.discovery = DiscoveryAgent(agents_config["discovery_agent"])
        self.synthesis = SynthesisAgent(agents_config["synthesis_agent"])
        self.validation = ValidationAgent(agents_config["validation_agent"])
        self.documentation = DocumentationAgent(agents_config["documentation_agent"])

    def training_step(self, params, batch, opt_state, epoch):
        # Standard forward/backward
        loss, grads = jax.value_and_grad(loss_fn)(params, batch)

        # Agent interventions (external to graph)
        if self.discovery.detect_plateau(self.loss_history):
            lr_adjustment = self.synthesis.suggest_lr(self.loss_history)

        quality = self.validation.quality_check(loss, grads)
        self.documentation.log(epoch, loss, quality)

        return updated_params, opt_state, loss
```

### Use Cases
- Learning rate scheduling based on loss landscape analysis
- Early stopping decisions based on validation quality
- Experiment logging and documentation
- Architecture search suggestions between training runs

---

## Pattern B: Agents as Inference-Time Decision Makers (Semi-Internal)

**Complexity**: Medium | **Impact**: High | **Recommended Phase**: 2

Agents make **routing and weighting decisions** during inference. Agent "decisions" are implemented as small differentiable modules within the computational graph.

### Architecture

```
  Input ──► [Image Encoder] ──► h_img ──┐
            [Text Encoder]  ──► h_txt ──┤
            [Code Encoder]  ──► h_code ─┤
                                        │
                               ┌────────▼────────┐
                               │ Transfer Agent    │
                               │ (learns which     │
                               │  transfers to     │
                               │  emphasize)       │
                               └────────┬─────────┘
                                        │
                               ┌────────▼────────┐
                               │ Fusion Agent      │
                               │ (learns which     │
                               │  states to        │
                               │  prioritize)      │
                               └────────┬─────────┘
                                        │
                                    output
```

### Implementation

```python
class TransferAgent(nn.Module):
    """Agent that learns which cross-modal transfers to emphasize."""
    hidden_dim: int
    num_transfers: int = 6

    @nn.compact
    def __call__(self, modality_features):
        # Inspect modality features
        concat = jnp.concatenate(list(modality_features.values()), axis=-1)
        inspection = nn.Dense(self.hidden_dim // 4)(concat)
        inspection = nn.relu(inspection)

        # Produce transfer weights
        weights = nn.Dense(self.num_transfers)(inspection)
        weights = jax.nn.sigmoid(weights)  # [0, 1] per transfer

        return weights


class FusionAgent(nn.Module):
    """Agent that guides which superposition states to prioritize."""
    hidden_dim: int
    num_states: int = 16

    @nn.compact
    def __call__(self, pre_fusion_features):
        inspection = nn.Dense(self.hidden_dim // 4)(pre_fusion_features)
        inspection = nn.relu(inspection)
        guidance = nn.Dense(self.num_states)(inspection)
        return jax.nn.softmax(guidance)  # State priorities
```

### Use Cases
- Dynamically emphasizing text-to-code transfer for code generation tasks
- Prioritizing vision features when processing image-heavy inputs
- Adapting fusion strategy based on input modality distribution

---

## Pattern C: Agents Operating on Internal Representations (Internal)

**Complexity**: High | **Impact**: High | **Recommended Phase**: 3

Agents **directly read and modify** the network's hidden states between layers. They inspect intermediate activations and inject modifications.

### Architecture

```
  Layer N output ──► [Agent Inspector] ──► analysis
                              │
                              ▼
                     [Agent Decision Head]
                              │
                              ▼
                     [Modify hidden state]
                              │
                              ▼
                     Layer N+1 input (modified)
```

### Implementation

```python
class CrystallineLatticeAgent(nn.Module):
    """Agent that inspects and adjusts lattice transform weights."""
    hidden_dim: int
    num_symmetry_types: int = 6

    @nn.compact
    def __call__(self, hidden_state, lattice_weights):
        # Inspect current representation
        inspection = nn.Dense(self.hidden_dim // 4)(
            jnp.mean(hidden_state, axis=1)  # Pool sequence
        )
        inspection = nn.relu(inspection)

        # Decide symmetry adjustments
        adjustments = nn.Dense(self.num_symmetry_types)(inspection)
        adjustments = jax.nn.softmax(adjustments)

        # Modify lattice weights
        return lattice_weights * adjustments


class GeometricConstraintAgent(nn.Module):
    """Agent that adjusts constraint parameters based on representation analysis."""
    hidden_dim: int

    @nn.compact
    def __call__(self, hidden_state):
        # Analyze representation geometry
        norms = jnp.linalg.norm(hidden_state, axis=-1, keepdims=True)
        curvature_signal = nn.Dense(1)(jnp.mean(norms, axis=1))

        # Suggest curvature adjustment
        return jnp.tanh(curvature_signal)  # [-1, 1] curvature range
```

### Use Cases
- Dynamically adjusting crystalline lattice symmetry based on input content
- Modifying geometric constraint curvature based on representation spread
- Controlling quantum superposition temperature based on state diversity
- Adjusting recursive composition depth based on input complexity

### JAX Implementation Note

Flax supports intermediate capture via `capture_intermediates`:

```python
# Capture all intermediate activations
output, state = model.apply(
    params, inputs,
    capture_intermediates=True,
    mutable=['intermediates']
)
intermediates = state['intermediates']
```

---

## Pattern D: Neural Architecture Search via Agents (Meta-Learning)

**Complexity**: Very High | **Impact**: Very High | **Recommended Phase**: Research

Agents **modify the architecture itself**, searching over hyperparameter spaces and structural configurations.

### Architecture

```
  ┌──────────────────┐
  │ Search Agent      │
  │ (meta-controller) │
  └────────┬─────────┘
           │ suggests config
           ▼
  ┌──────────────────┐     ┌──────────────┐
  │ Build Network     │────►│ Train & Eval  │
  │ from config       │     │ (inner loop)  │
  └──────────────────┘     └──────┬───────┘
                                  │ performance
                                  ▼
                           ┌──────────────┐
                           │ Update Agent  │
                           │ (outer loop)  │
                           └──────────────┘
```

### Implementation

```python
class ArchitectureSearchAgent:
    """synthesis_agent that evolves the network architecture."""

    def __init__(self, search_space):
        self.search_space = search_space
        self.history = []

    def suggest_config(self) -> AssemblyConfig:
        """Suggest next configuration to try."""
        config = AssemblyConfig()

        # Search over key architecture decisions
        config.crystalline_lattice_type = self._sample(
            ["hexagonal", "cubic", "tetrahedral"]
        )
        config.superposition_states = self._sample([4, 8, 16, 32])
        config.composition_depth = self._sample([3, 5, 7, 10])
        config.constraint_space = self._sample(["hyperbolic", "euclidean"])
        config.coherence_temperature = self._sample([0.01, 0.05, 0.1, 0.5])

        return config

    def update(self, config, performance):
        """Update search strategy based on results."""
        self.history.append((config, performance))
```

### Search Space

| Parameter | Range | Default | Impact |
|-----------|-------|---------|--------|
| `crystalline_lattice_type` | hexagonal, cubic, tetrahedral | hexagonal | Symmetry structure |
| `superposition_states` | 4-32 | 8 | Representational capacity |
| `composition_depth` | 3-10 | 5 | Hierarchical depth |
| `constraint_space` | hyperbolic, euclidean | hyperbolic | Geometric structure |
| `coherence_temperature` | 0.01-1.0 | 0.1 | Measurement sharpness |
| `num_layers` (per encoder) | 4-24 | 12/6/8 | Model capacity |

---

## Recommended Implementation Roadmap

### Phase 1: Training Orchestrators (External Agents)
- Implement `base_agent.py` abstract interface
- Implement `training_monitor.py` with loss tracking and plateau detection
- Wire into training loop via hooks
- **Effort**: 1-2 days | **Risk**: Low

### Phase 2: Inference-Time Agents (Semi-Internal)
- Implement `TransferAgent` for cross-modal routing
- Implement `FusionAgent` for superposition guidance
- Add agent modules to `CompositionalAssemblyNetwork`
- Train agents end-to-end with the network
- **Effort**: 3-5 days | **Risk**: Medium

### Phase 3: Internal Representation Agents
- Implement per-layer agent inspectors
- Use Flax `capture_intermediates` for activation analysis
- Add agent-modified forward passes
- **Effort**: 1-2 weeks | **Risk**: High (requires careful gradient flow management)

### Phase 4: Architecture Search (Research)
- Implement search space definition
- Build evaluation pipeline
- Run NAS experiments
- **Effort**: 2-4 weeks | **Risk**: Very High (compute-intensive, uncertain payoff)

---

## Key Design Decisions

1. **Agents are modules, not external processes**: All agent "decisions" are implemented as Flax nn.Module subclasses, making them differentiable and trainable end-to-end with the network.

2. **Explicit PRNG handling**: JAX requires explicit random keys. Agent modules that need stochasticity (e.g., exploration in NAS) must accept and manage PRNG keys.

3. **Functional purity**: All agent operations must be pure functions of their inputs and parameters — no hidden state or side effects. This is required by JAX's tracing/JIT compilation.

4. **Backward compatibility**: Agent integration is additive — the base network continues to work without agents. Agents are optional modules that can be enabled/disabled via configuration.

5. **Config-driven**: Agent configuration extends the existing `phase2_config.yaml` structure, using the `agents:` section that already defines the 5 MangoMAS agents.
