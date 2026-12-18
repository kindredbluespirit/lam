"""Reinforcement-learning loss and advantage helpers.

All functions are pure PyTorch and operate on batched tensors. They are
independent of the concrete policy so the same math can be reused across
modified LeRobot policies.
"""

from __future__ import annotations

import torch
from torch import Tensor


def masked_mean(values: Tensor, mask: Tensor | None = None, *, eps: float = 1e-8) -> Tensor:
    if values.dtype == torch.bool:
        values = values.to(dtype=torch.float32)
    if mask is None:
        return values.mean()
    mask = mask.to(device=values.device, dtype=values.dtype)
    return (values * mask).sum() / mask.sum().clamp_min(eps)


def _align_advantages(advantages: Tensor, log_probs: Tensor) -> Tensor:
    advantages = advantages.to(device=log_probs.device, dtype=log_probs.dtype)
    if advantages.ndim == 1 and log_probs.ndim > 1:
        advantages = advantages.reshape((advantages.shape[0],) + (1,) * (log_probs.ndim - 1))
    return torch.broadcast_to(advantages, log_probs.shape)


def group_normalize(
    rewards: Tensor,
    group_ids: Tensor | None = None,
    *,
    eps: float = 1e-4,
) -> Tensor:
    """Normalize rewards within each group for GRPO-style advantages.

    Accepts either:

    - ``rewards`` of shape ``(batch,)`` with matching 1-D ``group_ids``; or
    - ``rewards`` of shape ``(num_groups, group_size)``, where each row is one
      group and ``group_ids`` may be omitted.
    """
    if rewards.ndim == 2 and group_ids is None:
        mean = rewards.mean(dim=1, keepdim=True)
        std = rewards.std(dim=1, keepdim=True, unbiased=False)
        return (rewards - mean) / (std + eps)
    if group_ids is None:
        raise ValueError("group_ids is required when rewards is not (num_groups, group_size).")
    group_ids = group_ids.reshape(-1).to(device=rewards.device)
    flat_rewards = rewards.reshape(-1)
    if group_ids.shape[0] != flat_rewards.shape[0]:
        raise ValueError(
            f"group_ids length ({group_ids.shape[0]}) must match rewards length ({flat_rewards.shape[0]})."
        )
    normalized = torch.empty_like(flat_rewards)
    for group_id in torch.unique(group_ids):
        mask = group_ids == group_id
        group_rewards = flat_rewards[mask]
        mean = group_rewards.mean()
        std = group_rewards.std(unbiased=False)
        normalized[mask] = (group_rewards - mean) / (std + eps)
    return normalized.reshape_as(rewards)


def grpo_policy_loss(
    log_probs: Tensor,
    old_log_probs: Tensor,
    advantages: Tensor,
    *,
    clip_eps: float = 0.2,
    mask: Tensor | None = None,
) -> tuple[Tensor, dict[str, Tensor]]:
    """Clipped policy-gradient objective with group-relative advantages."""
    adv = _align_advantages(advantages, log_probs)
    log_probs = log_probs.to(dtype=torch.float32)
    old_log_probs = old_log_probs.to(device=log_probs.device, dtype=torch.float32)
    ratio = torch.exp(log_probs - old_log_probs)
    unclipped = ratio * adv
    clipped = torch.clamp(ratio, 1.0 - clip_eps, 1.0 + clip_eps) * adv
    surrogate = torch.minimum(unclipped, clipped)
    loss = -masked_mean(surrogate, mask)
    approx_kl = masked_mean(old_log_probs - log_probs, mask)
    clip_fraction = masked_mean((ratio - 1.0).abs() > clip_eps, mask)
    return loss, {"approx_kl": approx_kl, "clip_fraction": clip_fraction, "ratio_mean": masked_mean(ratio, mask)}


def ppo_policy_loss(
    log_probs: Tensor,
    old_log_probs: Tensor,
    advantages: Tensor,
    *,
    clip_eps: float = 0.2,
    mask: Tensor | None = None,
) -> tuple[Tensor, dict[str, Tensor]]:
    """PPO clipped surrogate objective (same clipped form as GRPO)."""
    loss, info = grpo_policy_loss(
        log_probs,
        old_log_probs,
        advantages,
        clip_eps=clip_eps,
        mask=mask,
    )
    info["policy_loss"] = loss.detach()
    return loss, info


def ppo_value_loss(
    values: Tensor,
    returns: Tensor,
    old_values: Tensor | None = None,
    *,
    clip_eps: float = 0.2,
    mask: Tensor | None = None,
) -> Tensor:
    values = values.to(dtype=torch.float32)
    returns = returns.to(device=values.device, dtype=torch.float32)
    if old_values is None:
        loss = (values - returns) ** 2
    else:
        old_values = old_values.to(device=values.device, dtype=torch.float32)
        clipped = old_values + (values - old_values).clamp(-clip_eps, clip_eps)
        loss = torch.maximum((values - returns) ** 2, (clipped - returns) ** 2)
    return masked_mean(loss, mask)


def awr_weights(
    advantages: Tensor,
    *,
    beta: float = 1.0,
    max_weight: float | None = 20.0,
) -> Tensor:
    """Advantage-weighted regression weights ``exp(A / beta)``."""
    if beta <= 0:
        raise ValueError("beta must be positive.")
    log_weights = advantages.to(dtype=torch.float32) / beta
    if max_weight is not None:
        if max_weight <= 0:
            raise ValueError("max_weight must be positive or None.")
        log_weights = log_weights.clamp_max(torch.log(torch.tensor(max_weight, device=log_weights.device)))
    return torch.exp(log_weights)


def compute_gae(
    rewards: Tensor,
    values: Tensor,
    dones: Tensor,
    *,
    gamma: float = 0.99,
    gae_lambda: float = 0.95,
) -> tuple[Tensor, Tensor]:
    """Generalized advantage estimation for trajectories shaped ``(steps, batch)``."""
    if rewards.shape != values.shape:
        raise ValueError(f"rewards {tuple(rewards.shape)} and values {tuple(values.shape)} must match.")
    if dones.shape != rewards.shape:
        raise ValueError(f"dones {tuple(dones.shape)} and rewards {tuple(rewards.shape)} must match.")
    advantages = torch.zeros_like(rewards, dtype=torch.float32)
    last_gae = torch.zeros(rewards.shape[1:], dtype=torch.float32, device=rewards.device)
    next_value = torch.zeros_like(last_gae)
    for step in reversed(range(rewards.shape[0])):
        non_terminal = 1.0 - dones[step].to(dtype=torch.float32)
        delta = rewards[step].to(dtype=torch.float32) + gamma * next_value * non_terminal - values[step].to(
            dtype=torch.float32
        )
        last_gae = delta + gamma * gae_lambda * non_terminal * last_gae
        advantages[step] = last_gae
        next_value = values[step].to(dtype=torch.float32)
    returns = advantages + values.to(dtype=torch.float32)
    return advantages, returns
