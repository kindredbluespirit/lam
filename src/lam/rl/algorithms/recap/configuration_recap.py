from __future__ import annotations

from dataclasses import dataclass

from lerobot.rl.algorithms.configs import RLAlgorithmConfig

from ..configs import LamAlgorithmConfig


@RLAlgorithmConfig.register_subclass("recap")
@dataclass
class RECAPConfig(LamAlgorithmConfig):
    """RECAP-style advantage-conditioned actor + critic configuration."""

    beta: float = 1.0
    max_weight: float | None = 20.0
    advantage_threshold: float = 0.0
    critic_loss_coef: float = 0.5
    epochs: int = 1
