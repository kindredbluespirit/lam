from __future__ import annotations

from dataclasses import dataclass

from lerobot.rl.algorithms.configs import RLAlgorithmConfig

from ..configs import LamAlgorithmConfig


@RLAlgorithmConfig.register_subclass("ppo")
@dataclass
class PPOConfig(LamAlgorithmConfig):
    """Proximal Policy Optimization configuration."""

    clip_eps: float = 0.2
    value_clip_eps: float = 0.2
    value_loss_coef: float = 0.5
    gamma: float = 0.99
    gae_lambda: float = 0.95
    epochs: int = 4
    minibatch_size: int = 64
