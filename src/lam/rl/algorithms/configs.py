"""Common base config for lam RL algorithms."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from lerobot.configs import PreTrainedConfig
from lerobot.rl.algorithms.configs import RLAlgorithmConfig


@dataclass
class LamAlgorithmConfig(RLAlgorithmConfig):
    """Shared hyperparameters for lam's RL algorithms."""

    learning_rate: float = 1e-5
    weight_decay: float = 0.0
    max_grad_norm: float = 1.0
    policy_config: PreTrainedConfig | None = None

    @classmethod
    def from_policy_config(cls, policy_cfg: Any) -> "LamAlgorithmConfig":
        return cls(policy_config=policy_cfg)
