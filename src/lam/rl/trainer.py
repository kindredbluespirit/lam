"""Generic on-policy training loop for lam RL algorithms.

The caller supplies a ``rollout_fn(policy) -> batch`` that collects a batched
rollout (dict of tensors with leading batch dimension) from the environment
using the current policy. This trainer handles minibatching and multiple
update epochs; algorithm-specific math stays in the algorithm.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator
from typing import Any

import torch

from lerobot.rl.algorithms.configs import TrainingStats

from .algorithms.base import LamRLAlgorithm
from .batch import batch_size, to_device


class OnPolicyTrainer:
    def __init__(
        self,
        algorithm: LamRLAlgorithm,
        rollout_fn: Callable[[Any], dict[str, Any]],
        *,
        epochs: int = 1,
        minibatch_size: int | None = None,
        shuffle: bool = True,
        device: str | torch.device | None = None,
        generator: torch.Generator | None = None,
    ) -> None:
        self.algorithm = algorithm
        self.rollout_fn = rollout_fn
        self.epochs = epochs
        self.minibatch_size = minibatch_size
        self.shuffle = shuffle
        self.device = device
        self.generator = generator

    def _minibatches(self, batch: dict[str, Any]) -> Iterator[dict[str, Any]]:
        total = batch_size(batch)
        if self.shuffle:
            if self.generator is not None:
                order = torch.randperm(total, generator=self.generator).tolist()
            else:
                order = torch.randperm(total).tolist()
        else:
            order = list(range(total))
        size = self.minibatch_size or total
        if size <= 0:
            raise ValueError("minibatch_size must be positive.")
        for start in range(0, total, size):
            idx = order[start : start + size]
            yield _gather_batch(batch, idx)

    def train_step(self) -> TrainingStats:
        batch = self.rollout_fn(self.algorithm.policy)
        if not isinstance(batch, dict):
            raise TypeError("rollout_fn must return a dict of batched tensors.")
        if self.device is not None:
            batch = to_device(batch, self.device)
        stats: list[TrainingStats] = []
        for _ in range(self.epochs):
            stats.append(self.algorithm.update(self._minibatches(batch)))
        losses: dict[str, float] = {}
        grads: dict[str, float] = {}
        extra: dict[str, float] = {}
        for key in {k for item in stats for k in item.losses}:
            losses[key] = sum(item.losses.get(key, 0.0) for item in stats) / len(stats)
        for key in {k for item in stats for k in item.grad_norms}:
            grads[key] = sum(item.grad_norms.get(key, 0.0) for item in stats) / len(stats)
        for key in {k for item in stats for k in item.extra}:
            extra[key] = sum(item.extra.get(key, 0.0) for item in stats) / len(stats)
        return TrainingStats(losses=losses, grad_norms=grads, extra=extra)


def _gather_batch(batch: dict[str, Any], indices: list[int]) -> dict[str, Any]:
    gathered: dict[str, Any] = {}
    for key, value in batch.items():
        if isinstance(value, torch.Tensor):
            idx = torch.tensor(indices, device=value.device, dtype=torch.long)
            gathered[key] = value.index_select(0, idx)
        elif isinstance(value, dict):
            gathered[key] = _gather_batch(value, indices)
        elif isinstance(value, list):
            gathered[key] = [value[i] for i in indices]
        else:
            gathered[key] = value
    return gathered
