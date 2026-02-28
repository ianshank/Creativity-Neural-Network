"""
Agent modules for Creativity Neural Network.

Provides agents that can be integrated into the neural network at various levels:
- Training loop orchestration (external)
- Inference-time routing decisions (semi-internal)
- Internal representation modification (internal)
"""

from .base_agent import BaseAgent
from .layer_controller import TransferAgent, FusionAgent
from .training_monitor import TrainingMonitor

__all__ = [
    "BaseAgent",
    "TransferAgent",
    "FusionAgent",
    "TrainingMonitor",
]
