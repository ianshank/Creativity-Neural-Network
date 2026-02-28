"""
Training Monitor Agent - External training loop orchestrator.

Monitors training progress, detects plateaus, and suggests adjustments.
This agent operates outside the computational graph (not a Flax module).
"""

from typing import Dict, List, Optional, Any
from dataclasses import dataclass, field


@dataclass
class TrainingMetrics:
    """Container for training metrics at a single step."""
    epoch: int
    step: int
    loss: float
    learning_rate: float
    grad_norm: Optional[float] = None
    val_loss: Optional[float] = None
    metadata: Dict[str, Any] = field(default_factory=dict)


class TrainingMonitor:
    """Monitors training progress and provides recommendations.

    Maps to: documentation_agent (experiment_tracking) +
             discovery_agent (plateau detection) +
             synthesis_agent (lr suggestion)

    This is NOT a Flax module — it operates externally to the graph.
    """

    def __init__(
        self,
        patience: int = 10,
        min_delta: float = 1e-4,
        plateau_window: int = 20,
    ):
        self.patience = patience
        self.min_delta = min_delta
        self.plateau_window = plateau_window
        self.history: List[TrainingMetrics] = []
        self.best_loss: float = float("inf")
        self.steps_without_improvement: int = 0

    def log(self, metrics: TrainingMetrics) -> None:
        """Log training metrics."""
        self.history.append(metrics)

        if metrics.loss < self.best_loss - self.min_delta:
            self.best_loss = metrics.loss
            self.steps_without_improvement = 0
        else:
            self.steps_without_improvement += 1

    def detect_plateau(self) -> bool:
        """Detect if training has plateaued.

        Uses a sliding window over recent losses. If the variance
        is below threshold and no improvement for patience steps,
        declares a plateau.
        """
        if len(self.history) < self.plateau_window:
            return False

        recent_losses = [m.loss for m in self.history[-self.plateau_window:]]
        loss_variance = _variance(recent_losses)

        return (
            self.steps_without_improvement >= self.patience
            and loss_variance < self.min_delta
        )

    def suggest_lr_adjustment(self) -> float:
        """Suggest learning rate multiplier based on training dynamics.

        Returns:
            Multiplier for current learning rate (e.g., 0.5 to halve, 1.0 to keep).
        """
        if not self.history:
            return 1.0

        if self.detect_plateau():
            return 0.5  # Reduce by half on plateau

        # Check if loss is increasing (divergence)
        if len(self.history) >= 5:
            recent = [m.loss for m in self.history[-5:]]
            if all(recent[i] > recent[i - 1] for i in range(1, len(recent))):
                return 0.1  # Aggressive reduction on divergence

        return 1.0  # No adjustment needed

    def should_stop_early(self) -> bool:
        """Check if training should be stopped early."""
        return self.steps_without_improvement >= self.patience * 3

    def get_summary(self) -> Dict[str, Any]:
        """Get summary of training progress."""
        if not self.history:
            return {"status": "no_data"}

        losses = [m.loss for m in self.history]
        return {
            "total_steps": len(self.history),
            "best_loss": self.best_loss,
            "current_loss": losses[-1],
            "steps_without_improvement": self.steps_without_improvement,
            "is_plateau": self.detect_plateau(),
            "should_stop": self.should_stop_early(),
            "mean_loss": sum(losses) / len(losses),
            "loss_trend": "decreasing" if len(losses) > 1 and losses[-1] < losses[0] else "flat_or_increasing",
        }


def _variance(values: List[float]) -> float:
    """Compute variance of a list of values."""
    if not values:
        return 0.0
    mean = sum(values) / len(values)
    return sum((x - mean) ** 2 for x in values) / len(values)
