from __future__ import annotations

from dataclasses import dataclass

from lerobot.rl.algorithms.configs import RLAlgorithmConfig

from ..configs import LamAlgorithmConfig


@RLAlgorithmConfig.register_subclass("awr")
@dataclass
class AWRConfig(LamAlgorithmConfig):
    """Advantage-Weighted Regression configuration."""

    beta: float = 1.0
    max_weight: float | None = 20.0
    epochs: int = 1
