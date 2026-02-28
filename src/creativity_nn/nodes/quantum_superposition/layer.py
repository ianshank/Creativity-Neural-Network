"""
Quantum Superposition Layer - JAX/Flax Implementation

Multi-state representation learning inspired by quantum superposition.
Generates parallel state representations with phase rotation and
temperature-controlled measurement collapse.
"""

import math

import jax
import jax.numpy as jnp
import flax.linen as nn


class QuantumSuperpositionLayer(nn.Module):
    """Quantum superposition-inspired multi-state representation.

    Generates num_states parallel representations from input, applies
    phase rotation, then collapses via temperature-controlled measurement.
    """

    dim: int
    num_states: int = 8
    temperature: float = 0.1

    @nn.compact
    def __call__(self, x: jnp.ndarray) -> jnp.ndarray:
        """Apply quantum superposition layer.

        Args:
            x: Input tensor of any shape [..., dim].

        Returns:
            Measured (collapsed) tensor of same shape as input.
        """
        # Generate superposition states
        superposition = self._generate_superposition_states(x)

        # Measure to collapse
        output = self._measure_superposition(superposition)

        return output

    def _generate_superposition_states(self, x: jnp.ndarray) -> jnp.ndarray:
        """Generate superposition of quantum states."""
        states = []

        # Phase parameters (learnable, initialized random * 2*pi)
        phase_parameters = self.param(
            "phase_parameters",
            lambda rng, shape: jax.random.uniform(rng, shape) * 2 * math.pi,
            (self.num_states,),
        )

        for i in range(self.num_states):
            # Generate state via learned linear projection
            state = nn.Dense(self.dim, name=f"state_generator_{i}")(x)

            # Apply quantum phase rotation (real-valued approximation)
            phase = phase_parameters[i]
            cos_phase = jnp.cos(phase)
            sin_phase = jnp.sin(phase)
            phase_rotated = state * cos_phase - state * sin_phase

            states.append(phase_rotated)

        return jnp.stack(states, axis=-2)  # [..., num_states, dim]

    def _measure_superposition(self, superposition_states: jnp.ndarray) -> jnp.ndarray:
        """Perform measurement to collapse superposition.

        Uses norm-based probabilities with temperature control.
        """
        if superposition_states.ndim >= 3:
            # Calculate measurement probabilities from state norms
            state_norms = jnp.linalg.norm(superposition_states, axis=-1)
            probabilities = jax.nn.softmax(state_norms / self.temperature, axis=-1)

            # Weighted combination of states
            measured_state = jnp.sum(
                superposition_states * jnp.expand_dims(probabilities, -1), axis=-2
            )
        else:
            measured_state = superposition_states

        return measured_state
