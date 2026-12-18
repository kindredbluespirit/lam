"""Base class for lam RL algorithms.

Reuses LeRobot's ``RLAlgorithm`` / ``RLAlgorithmConfig`` / ``TrainingStats``
contract so checkpoints and config serialization follow the same conventions
as the rest of lerobot, while staying independent of lerobot's SAC-specific
factory.
"""

from __future__ import annotations

import abc
from collections.abc import Iterator
from typing import Any

import torch
from torch import Tensor, nn

from lerobot.lerobot_types import BatchType
from lerobot.rl.algorithms.base import RLAlgorithm
from lerobot.rl.algorithms.configs import TrainingStats

from .configs import LamAlgorithmConfig


class LamRLAlgorithm(RLAlgorithm, abc.ABC):
    """Shared optimizer/checkpoint plumbing for lam algorithms."""

    config_class: type[LamAlgorithmConfig] = LamAlgorithmConfig

    def __init__(
        self,
        policy: nn.Module,
        config: LamAlgorithmConfig,
        *,
        extra_modules: dict[str, nn.Module] | None = None,
    ) -> None:
        self.policy = policy
        self.config = config
        self.extra_modules: dict[str, nn.Module] = extra_modules or {}
        self._optimizers: dict[str, torch.optim.Optimizer] = {}

    def _parameters(self) -> list[nn.Parameter]:
        params: list[nn.Parameter] = []

        def add(value: Any) -> None:
            if isinstance(value, nn.Parameter):
                if value.requires_grad:
                    params.append(value)
            elif isinstance(value, Tensor):
                return
            elif isinstance(value, dict):
                for item in value.values():
                    add(item)
            elif isinstance(value, nn.Module):
                for item in value.parameters():
                    add(item)
            elif isinstance(value, torch.optim.Optimizer):
                return
            elif isinstance(value, (str, bytes)):
                return
            else:
                try:
                    for item in value:
                        add(item)
                except TypeError:
                    return

        try:
            add(self.policy.get_optim_params())
        except AttributeError:
            add(self.policy.parameters())
        for module in self.extra_modules.values():
            add(module.parameters())
        # De-duplicate while preserving order.
        return list(dict.fromkeys(params))

    def make_optimizers_and_scheduler(self) -> dict[str, torch.optim.Optimizer]:
        if not self._optimizers:
            self._optimizers["actor"] = torch.optim.AdamW(
                self._parameters(),
                lr=self.config.learning_rate,
                weight_decay=self.config.weight_decay,
            )
        return self._optimizers

    def get_optimizers(self) -> dict[str, torch.optim.Optimizer]:
        return self._optimizers

    def _optimizer(self) -> torch.optim.Optimizer:
        if not self._optimizers:
            self.make_optimizers_and_scheduler()
        return next(iter(self._optimizers.values()))

    def _optimize(self, loss: Tensor) -> float:
        optimizer = self._optimizer()
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        params = [p for group in optimizer.param_groups for p in group["params"]]
        grad_norm = torch.nn.utils.clip_grad_norm_(params, self.config.max_grad_norm)
        optimizer.step()
        self.optimization_step += 1
        return float(grad_norm)

    def get_weights(self) -> dict[str, Any]:
        return {key: value.detach().cpu() for key, value in self.policy.state_dict().items()}

    def load_weights(self, weights: dict[str, Any], device: str | torch.device = "cpu") -> None:
        if not weights:
            return
        self.policy.load_state_dict({key: value.to(device) for key, value in weights.items()}, strict=False)

    def state_dict(self) -> dict[str, torch.Tensor]:
        tensors: dict[str, torch.Tensor] = {}
        for module_name, module in self.extra_modules.items():
            for key, value in module.state_dict().items():
                tensors[f"{module_name}.{key}"] = value.detach().cpu().contiguous()
        return tensors

    def load_state_dict(
        self,
        state_dict: dict[str, torch.Tensor],
        device: str | torch.device = "cpu",
    ) -> None:
        if not state_dict:
            return
        module_state: dict[str, dict[str, Tensor]] = {name: {} for name in self.extra_modules}
        for key, value in state_dict.items():
            if "." not in key:
                raise KeyError(f"Unexpected algorithm state key without module prefix: {key!r}")
            module_name, param_name = key.split(".", 1)
            if module_name not in module_state:
                raise KeyError(f"Unknown module {module_name!r} in algorithm state.")
            module_state[module_name][param_name] = value.to(device)
        for module_name, tensors in module_state.items():
            self.extra_modules[module_name].load_state_dict(tensors, strict=False)

    @abc.abstractmethod
    def update(self, batch_iterator: Iterator[BatchType]) -> TrainingStats:
        raise NotImplementedError

    @staticmethod
    def _accumulate(stats_list: list[dict[str, float]]) -> dict[str, float]:
        if not stats_list:
            return {}
        return {key: sum(item[key] for item in stats_list) / len(stats_list) for key in stats_list[0]}
