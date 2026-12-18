from __future__ import annotations

from collections.abc import Iterator
from typing import Any

import torch
from torch import nn

from lerobot.lerobot_types import BatchType
from lerobot.rl.algorithms.configs import TrainingStats

from ..base import LamRLAlgorithm
from ..policy_api import policy_log_prob
from ...batch import batch_size
from ...losses import group_normalize, grpo_policy_loss, masked_mean
from .configuration_grpo import GRPOConfig


class GRPOAlgorithm(LamRLAlgorithm):
    """GRPO with group-normalized rewards and an optional reference policy.

    Expected batch keys:

    - observations + ``actions`` understood by the policy's
      ``action_log_prob(batch)`` hook
    - ``old_log_probs`` from the rollout policy
    - either precomputed ``advantages`` or ``rewards`` (+ ``group_ids`` when
      rewards are a flat batch); if rewards are shaped
      ``(num_groups, group_size)`` they are grouped row-wise automatically.
    """

    def __init__(
        self,
        policy: nn.Module,
        config: GRPOConfig,
        *,
        reference_policy: nn.Module | None = None,
    ) -> None:
        super().__init__(policy, config)
        self.reference_policy = reference_policy

    def compute_loss(self, batch: dict[str, Any]) -> tuple[torch.Tensor, dict[str, float]]:
        log_probs = policy_log_prob(self.policy, batch)
        old_log_probs = batch["old_log_probs"]
        advantages = batch.get("advantages")
        if advantages is None:
            rewards = batch["rewards"]
            group_ids = batch.get("group_ids")
            if rewards.ndim == 2 and group_ids is None:
                num_groups, group_size = rewards.shape
                rewards = rewards.reshape(-1)
                group_ids = torch.arange(num_groups, device=rewards.device).repeat_interleave(group_size)
            advantages = group_normalize(rewards, group_ids, eps=self.config.group_eps)
        mask = batch.get("action_mask")
        loss, info = grpo_policy_loss(
            log_probs,
            old_log_probs,
            advantages,
            clip_eps=self.config.clip_eps,
            mask=mask,
        )
        metrics = {f"grpo_{key}": float(value.detach()) for key, value in info.items()}
        if self.config.kl_coef > 0 and self.reference_policy is not None:
            with torch.no_grad():
                ref_log_probs = policy_log_prob(self.reference_policy, batch)
            kl = masked_mean(log_probs.to(torch.float32) - ref_log_probs.to(torch.float32), mask)
            loss = loss + self.config.kl_coef * kl
            metrics["grpo_kl"] = float(kl.detach())
        metrics["grpo_loss"] = float(loss.detach())
        return loss, metrics

    def update(self, batch_iterator: Iterator[BatchType]) -> TrainingStats:
        loss_stats: list[dict[str, float]] = []
        grad_norms: list[float] = []
        num_samples = 0
        for batch in batch_iterator:
            loss, metrics = self.compute_loss(batch)
            grad_norm = self._optimize(loss)
            loss_stats.append(metrics)
            grad_norms.append(grad_norm)
            num_samples += batch_size(batch)
        if not loss_stats:
            raise ValueError("GRPOAlgorithm.update() received an empty batch iterator.")
        return TrainingStats(
            losses=self._accumulate(loss_stats),
            grad_norms={"actor": sum(grad_norms) / len(grad_norms)},
            extra={"num_samples": float(num_samples), "optimization_step": float(self.optimization_step)},
        )
