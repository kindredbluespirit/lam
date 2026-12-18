"""Adapter helpers for calling policy-specific RL hooks.

Policies can expose these methods to opt into an algorithm:

- ``action_log_prob(batch) -> Tensor`` (or ``log_prob(batch)``): per-sample
  log probability of ``batch["actions"]`` under the current policy. This is
  policy-specific, e.g. for flow-matching SmolVLA the likelihood must be
  defined/approximated by the policy implementation.
- ``value(batch) -> Tensor`` (optional): state value estimate for PPO-style
  critics, or pass a separate ``critic`` module to the algorithm.
"""

from __future__ import annotations

from typing import Any

import torch
from torch import Tensor, nn


def policy_log_prob(policy: nn.Module, batch: dict[str, Any]) -> Tensor:
    for name in ("action_log_prob", "log_prob"):
        fn = getattr(policy, name, None)
        if callable(fn):
            return fn(batch)
    raise NotImplementedError(
        f"Policy {type(policy).__name__} does not implement action_log_prob(batch) / "
        "log_prob(batch), which is required for on-policy algorithms (PPO/GRPO)."
    )


def policy_per_sample_loss(policy: nn.Module, batch: dict[str, Any]) -> tuple[Tensor, dict[str, Any]]:
    """Call ``policy(batch, reduction='none')`` and return per-sample loss + metrics."""
    result = policy(batch, reduction="none")
    info: dict[str, Any] = {}
    if isinstance(result, tuple):
        loss = result[0]
        if len(result) > 1 and isinstance(result[1], dict):
            info = result[1]
    else:
        loss = result
    if not isinstance(loss, Tensor):
        raise TypeError(f"Policy forward returned {type(loss).__name__}, expected Tensor.")
    if loss.ndim == 0:
        raise ValueError(
            f"Policy {type(policy).__name__} must support reduction='none' and return a per-sample "
            "loss with leading batch dimension for AWR/RECAP weighting."
        )
    return loss, info


def critic_values(critic: nn.Module | None, policy: nn.Module, batch: dict[str, Any]) -> Tensor | None:
    if critic is not None:
        fn = getattr(critic, "value", None)
        result = fn(batch) if callable(fn) else critic(batch)
    else:
        fn = getattr(policy, "value", None)
        result = fn(batch) if callable(fn) else None
    if result is None:
        return None
    if isinstance(result, tuple):
        result = result[0]
    if not isinstance(result, Tensor):
        raise TypeError(f"Critic value returned {type(result).__name__}, expected Tensor.")
    return result
