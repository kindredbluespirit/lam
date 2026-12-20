from __future__ import annotations

from collections.abc import Iterator
from typing import Any

import torch
from torch import nn

from lerobot.lerobot_types import BatchType
from lerobot.rl.algorithms.configs import TrainingStats

from ..base import LamRLAlgorithm
from ..policy_api import critic_values, policy_per_sample_loss
from ...batch import batch_size
from ...losses import awr_weights, masked_mean
from .configuration_recap import RECAPConfig


class RECAPAlgorithm(LamRLAlgorithm):
    """RECAP-style update: advantage-weighted, advantage-conditioned policy + optional critic.

    The policy receives an extra ``advantage_conditioned`` tensor in the batch
    (binary indicator of ``advantages > advantage_threshold``). Modified
    policies that consume advantage conditioning can use that key in
    ``forward``; policies that ignore it still get the advantage-weighted
    AWR-style update.
    """

    def __init__(
        self,
        policy: nn.Module,
        config: RECAPConfig,
        *,
        critic: nn.Module | None = None,
    ) -> None:
        super().__init__(policy, config, extra_modules={"critic": critic} if critic is not None else None)
        self.critic = critic

    def compute_loss(self, batch: dict[str, Any]) -> tuple[torch.Tensor, dict[str, float]]:
        advantages = batch.get("advantages")
        if advantages is None:
            raise KeyError("RECAP batch must contain 'advantages'.")
        weights = awr_weights(advantages, beta=self.config.beta, max_weight=self.config.max_weight)
        conditioned_batch = dict(batch)
        if "advantage_conditioned" in batch:
            conditioned = torch.as_tensor(batch["advantage_conditioned"])
        else:
            conditioned = (advantages > self.config.advantage_threshold).to(dtype=advantages.dtype)
            conditioned_batch["advantage_conditioned"] = conditioned
        per_sample_loss, info = policy_per_sample_loss(self.policy, conditioned_batch)
        actor_loss = masked_mean(weights.to(per_sample_loss.device) * per_sample_loss)
        loss = actor_loss
        metrics = {
            "recap_actor_loss": float(actor_loss.detach()),
            "recap_weight_mean": float(weights.mean().detach()),
            "recap_conditioned_fraction": float(conditioned.float().mean().detach()),
        }
        returns = batch.get("returns")
        value_loss_fn = getattr(self.policy, "value_loss", None)
        use_policy_value_loss = self.critic is None and callable(value_loss_fn)
        if self.config.critic_loss_coef > 0 and (
            returns is not None or (use_policy_value_loss and {"rewards", "dones"} <= batch.keys())
        ):
            if use_policy_value_loss:
                critic_loss = value_loss_fn(batch)
            else:
                values = critic_values(self.critic, self.policy, conditioned_batch)
                if values is None:
                    critic_loss = None
                else:
                    critic_loss = masked_mean(
                        (values.to(torch.float32) - returns.to(torch.float32)) ** 2
                    )
            if critic_loss is not None:
                loss = loss + self.config.critic_loss_coef * critic_loss
                metrics["recap_critic_loss"] = float(critic_loss.detach())
        metrics["recap_loss"] = float(loss.detach())
        return loss, metrics

    def update(self, batch_iterator: Iterator[BatchType]) -> TrainingStats:
        loss_stats: list[dict[str, float]] = []
        grad_norms: list[float] = []
        num_samples = 0
        for batch in batch_iterator:
            loss, metrics = self.compute_loss(batch)
            grad_norm = self._optimize(loss)
            update_target = getattr(self.policy, "update_value_target", None)
            if callable(update_target):
                update_target()
            loss_stats.append(metrics)
            grad_norms.append(grad_norm)
            num_samples += batch_size(batch)
        if not loss_stats:
            raise ValueError("RECAPAlgorithm.update() received an empty batch iterator.")
        return TrainingStats(
            losses=self._accumulate(loss_stats),
            grad_norms={"actor": sum(grad_norms) / len(grad_norms)},
            extra={"num_samples": float(num_samples), "optimization_step": float(self.optimization_step)},
        )
