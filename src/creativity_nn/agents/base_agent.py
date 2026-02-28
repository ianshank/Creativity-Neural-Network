"""
Base Agent - Abstract interface for NN-integrated agents.

All agents follow JAX's functional paradigm: they are Flax nn.Module subclasses
with no hidden state, accepting explicit parameters and PRNG keys.
"""

from abc import abstractmethod
from typing import Any, Dict

import jax.numpy as jnp
import flax.linen as nn


class BaseAgent(nn.Module):
    """Abstract base class for neural network-integrated agents.

    All agents must implement:
    - inspect(): Analyze the current state of the network
    - decide(): Make a decision based on the inspection
    - __call__(): Full agent pipeline (inspect -> decide -> act)

    Agents are Flax modules and follow the init/apply pattern:
        params = agent.init(rng, inputs)
        output = agent.apply(params, inputs)
    """

    hidden_dim: int

    @abstractmethod
    def inspect(self, state: jnp.ndarray) -> jnp.ndarray:
        """Inspect the current network state.

        Args:
            state: Network hidden state or feature tensor.

        Returns:
            Inspection result (compressed representation of state analysis).
        """
        ...

    @abstractmethod
    def decide(self, inspection: jnp.ndarray) -> jnp.ndarray:
        """Make a decision based on the inspection.

        Args:
            inspection: Result from inspect().

        Returns:
            Decision tensor (weights, adjustments, routing signals, etc.).
        """
        ...
