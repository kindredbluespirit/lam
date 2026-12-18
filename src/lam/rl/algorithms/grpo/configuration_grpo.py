from __future__ import annotations

from dataclasses import dataclass

from lerobot.rl.algorithms.configs import RLAlgorithmConfig

from ..configs import LamAlgorithmConfig


@RLAlgorithmConfig.register_subclass("grpo")
@dataclass
class GRPOConfig(LamAlgorithmConfig):
    """Group Relative Policy Optimization configuration."""

    group_size: int = 8
    clip_eps: float = 0.2
    kl_coef: float = 0.0
    group_eps: float = 1e-4
