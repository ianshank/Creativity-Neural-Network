"""
Layer Controller Agents - Inference-time decision makers.

These agents make routing and weighting decisions during inference.
They are differentiable Flax modules trained end-to-end with the network.
"""

from typing import Dict

import jax
import jax.numpy as jnp
import flax.linen as nn

from .base_agent import BaseAgent


class TransferAgent(BaseAgent):
    """Agent that learns which cross-modal transfers to emphasize.

    Inspects modality features and produces per-transfer importance weights.
    Integrates into CompositionalAssemblyNetwork.cross_modal_transfer().

    Maps to: integration_agent (system_orchestration role)
    """

    hidden_dim: int
    num_transfers: int = 6

    def inspect(self, state: jnp.ndarray) -> jnp.ndarray:
        """Inspect concatenated modality features."""
        return nn.Dense(self.hidden_dim // 4, name="inspector")(state)

    def decide(self, inspection: jnp.ndarray) -> jnp.ndarray:
        """Decide transfer weights."""
        inspection = nn.relu(inspection)
        weights = nn.Dense(self.num_transfers, name="decision_head")(inspection)
        return jax.nn.sigmoid(weights)

    @nn.compact
    def __call__(self, modality_features: Dict[str, jnp.ndarray]) -> jnp.ndarray:
        """Produce transfer importance weights from modality features.

        Args:
            modality_features: Dict with 'image', 'text', 'code' feature tensors.

        Returns:
            Transfer weights of shape [batch, num_transfers] in [0, 1].
        """
        concat = jnp.concatenate(
            [modality_features[k] for k in sorted(modality_features.keys())],
            axis=-1,
        )
        inspection = self.inspect(concat)
        return self.decide(inspection)


class FusionAgent(BaseAgent):
    """Agent that guides which quantum superposition states to prioritize.

    Inspects pre-fusion features and produces state priority weights
    for the QuantumSuperpositionLayer measurement.

    Maps to: validation_agent (quality_assurance role)
    """

    hidden_dim: int
    num_states: int = 16

    def inspect(self, state: jnp.ndarray) -> jnp.ndarray:
        """Inspect pre-fusion features."""
        return nn.Dense(self.hidden_dim // 4, name="inspector")(state)

    def decide(self, inspection: jnp.ndarray) -> jnp.ndarray:
        """Decide state priorities."""
        inspection = nn.relu(inspection)
        guidance = nn.Dense(self.num_states, name="decision_head")(inspection)
        return jax.nn.softmax(guidance)

    @nn.compact
    def __call__(self, pre_fusion_features: jnp.ndarray) -> jnp.ndarray:
        """Produce state priority weights for quantum superposition measurement.

        Args:
            pre_fusion_features: Concatenated modality features [batch, dim*3].

        Returns:
            State priorities of shape [batch, num_states] summing to 1.
        """
        inspection = self.inspect(pre_fusion_features)
        return self.decide(inspection)


class LatticeAgent(BaseAgent):
    """Agent that adjusts crystalline lattice symmetry weights.

    Inspects hidden states and produces symmetry-type preferences
    for the CrystallineLatticeLayer combination weights.

    Maps to: discovery_agent (neural_network_detection role)
    """

    hidden_dim: int
    num_symmetry_types: int = 6

    def inspect(self, state: jnp.ndarray) -> jnp.ndarray:
        """Inspect current hidden representation."""
        # Pool sequence dimension if present
        if state.ndim == 3:
            state = jnp.mean(state, axis=1)
        return nn.Dense(self.hidden_dim // 4, name="inspector")(state)

    def decide(self, inspection: jnp.ndarray) -> jnp.ndarray:
        """Decide symmetry preferences."""
        inspection = nn.relu(inspection)
        preferences = nn.Dense(self.num_symmetry_types, name="decision_head")(
            inspection
        )
        return jax.nn.softmax(preferences)

    @nn.compact
    def __call__(self, hidden_state: jnp.ndarray) -> jnp.ndarray:
        """Produce symmetry-type preferences from hidden state.

        Args:
            hidden_state: Hidden representation [batch, (seq,) dim].

        Returns:
            Symmetry preferences of shape [batch, num_symmetry_types].
        """
        inspection = self.inspect(hidden_state)
        return self.decide(inspection)
