from __future__ import annotations

from collections.abc import Iterator
from typing import Any

import torch
from torch import nn

from lerobot.lerobot_types import BatchType
from lerobot.rl.algorithms.configs import TrainingStats

from ..base import LamRLAlgorithm
from ..policy_api import critic_values, policy_log_prob
from ...batch import batch_size
from ...losses import compute_gae, masked_mean, ppo_policy_loss, ppo_value_loss
from .configuration_ppo import PPOConfig


class PPOAlgorithm(LamRLAlgorithm):
    """Clipped PPO actor-critic update.

    Expected batch keys:

    - observations + ``actions`` understood by the policy's
      ``action_log_prob(batch)`` hook
    - ``old_log_probs`` from the rollout policy
    - ``advantages`` or trajectory tensors (``rewards``, ``values``,
      ``dones`` shaped ``(steps, batch)``) for GAE
    - optional ``returns`` + ``old_values`` for the value loss; values come
      from ``critic(batch)`` / ``policy.value(batch)`` when available.
    """

    def __init__(
        self,
        policy: nn.Module,
        config: PPOConfig,
        *,
        critic: nn.Module | None = None,
    ) -> None:
        super().__init__(policy, config, extra_modules={"critic": critic} if critic is not None else None)
        self.critic = critic

    def _advantages_and_returns(self, batch: dict[str, Any]) -> tuple[torch.Tensor, torch.Tensor | None]:
        advantages = batch.get("advantages")
        returns = batch.get("returns")
        if advantages is not None:
            return advantages, returns
        if not {"rewards", "values", "dones"} <= batch.keys():
            raise KeyError(
                "PPO batch must provide 'advantages' or 'rewards', 'values' and 'dones' for GAE."
            )
        advantages, returns = compute_gae(
            batch["rewards"],
            batch["values"],
            batch["dones"],
            gamma=self.config.gamma,
            gae_lambda=self.config.gae_lambda,
        )
        return advantages, returns

    def compute_loss(self, batch: dict[str, Any]) -> tuple[torch.Tensor, dict[str, float]]:
        log_probs = policy_log_prob(self.policy, batch)
        old_log_probs = batch["old_log_probs"]
        advantages, returns = self._advantages_and_returns(batch)
        mask = batch.get("action_mask")
        policy_loss, info = ppo_policy_loss(
            log_probs,
            old_log_probs,
            advantages,
            clip_eps=self.config.clip_eps,
            mask=mask,
        )
        loss = policy_loss
        metrics = {f"ppo_{key}": float(value.detach()) for key, value in info.items()}
        metrics["ppo_policy_loss"] = float(policy_loss.detach())

        if returns is not None and self.config.value_loss_coef > 0:
            values = critic_values(self.critic, self.policy, batch)
            if values is not None:
                value_loss = ppo_value_loss(
                    values,
                    returns,
                    batch.get("old_values"),
                    clip_eps=self.config.value_clip_eps,
                    mask=mask,
                )
                loss = loss + self.config.value_loss_coef * value_loss
                metrics["ppo_value_loss"] = float(value_loss.detach())
        metrics["ppo_loss"] = float(loss.detach())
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
            raise ValueError("PPOAlgorithm.update() received an empty batch iterator.")
        return TrainingStats(
            losses=self._accumulate(loss_stats),
            grad_norms={"actor": sum(grad_norms) / len(grad_norms)},
            extra={"num_samples": float(num_samples), "optimization_step": float(self.optimization_step)},
        )
