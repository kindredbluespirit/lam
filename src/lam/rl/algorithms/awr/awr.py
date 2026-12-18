from __future__ import annotations

from collections.abc import Iterator
from typing import Any

import torch
from torch import nn

from lerobot.lerobot_types import BatchType
from lerobot.rl.algorithms.configs import TrainingStats

from ..base import LamRLAlgorithm
from ..policy_api import policy_per_sample_loss
from ...batch import batch_size
from ...losses import awr_weights, masked_mean
from .configuration_awr import AWRConfig


class AWRAlgorithm(LamRLAlgorithm):
    """Advantage-weighted policy update for offline demonstration batches.

    Expected batch keys: policy input/action features plus precomputed
    ``advantages`` (from a critic, reward shaping, or dataset annotations).
    """

    def __init__(self, policy: nn.Module, config: AWRConfig) -> None:
        super().__init__(policy, config)

    def compute_loss(self, batch: dict[str, Any]) -> tuple[torch.Tensor, dict[str, float]]:
        advantages = batch.get("advantages")
        if advantages is None:
            raise KeyError("AWR batch must contain 'advantages'.")
        weights = awr_weights(advantages, beta=self.config.beta, max_weight=self.config.max_weight)
        per_sample_loss, info = policy_per_sample_loss(self.policy, batch)
        loss = masked_mean(weights.to(per_sample_loss.device) * per_sample_loss)
        metrics = {
            "awr_loss": float(loss.detach()),
            "awr_weight_mean": float(weights.mean().detach()),
            "awr_weight_max": float(weights.max().detach()),
        }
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
            raise ValueError("AWRAlgorithm.update() received an empty batch iterator.")
        return TrainingStats(
            losses=self._accumulate(loss_stats),
            grad_norms={"actor": sum(grad_norms) / len(grad_norms)},
            extra={"num_samples": float(num_samples), "optimization_step": float(self.optimization_step)},
        )
