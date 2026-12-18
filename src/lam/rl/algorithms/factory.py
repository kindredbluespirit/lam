"""Factory for lam RL algorithms (config + class resolution)."""

from __future__ import annotations

import importlib
import inspect
from typing import Any

from lerobot.rl.algorithms.configs import RLAlgorithmConfig

from .base import LamRLAlgorithm


def make_algorithm_config(algorithm_type: str, **kwargs: Any) -> RLAlgorithmConfig:
    """Instantiate a registered algorithm config by type name (e.g. ``"grpo"``)."""
    try:
        cls = RLAlgorithmConfig.get_choice_class(algorithm_type)
    except KeyError as err:
        known = sorted(RLAlgorithmConfig.get_known_choices().keys())
        raise ValueError(f"Unknown RL algorithm '{algorithm_type}'. Registered: {known}") from err
    return cls(**kwargs)


def get_algorithm_class(name: str) -> type[LamRLAlgorithm]:
    """Resolve ``<Name>Algorithm`` from the sibling module of ``<Name>Config``."""
    if name not in RLAlgorithmConfig.get_known_choices():
        known = sorted(RLAlgorithmConfig.get_known_choices().keys())
        raise ValueError(f"Unknown RL algorithm '{name}'. Registered: {known}")
    config_cls = RLAlgorithmConfig.get_choice_class(name)
    config_name = config_cls.__name__
    base_name = config_name.removesuffix("Config")
    if base_name == config_name:
        raise ValueError(
            f"Algorithm config class '{config_name}' must end with 'Config' to follow naming conventions."
        )
    cls_name = f"{base_name}Algorithm"
    module_name = f"{config_cls.__module__.rsplit('.', 1)[0]}.{base_name.lower()}"
    module = importlib.import_module(module_name)
    cls = getattr(module, cls_name, None)
    if cls is None:
        raise ValueError(f"Algorithm class '{cls_name}' not found in '{module_name}'.")
    return cls


def make_algorithm(
    cfg: RLAlgorithmConfig,
    policy: Any,
    *,
    reference_policy: Any | None = None,
    critic: Any | None = None,
) -> LamRLAlgorithm:
    """Build an algorithm for ``policy`` from its registered config."""
    cls = get_algorithm_class(cfg.type)
    signature = inspect.signature(cls.__init__)
    kwargs: dict[str, Any] = {}
    if reference_policy is not None:
        if "reference_policy" not in signature.parameters:
            raise TypeError(f"{cls.__name__} does not accept a reference_policy.")
        kwargs["reference_policy"] = reference_policy
    if critic is not None:
        if "critic" not in signature.parameters:
            raise TypeError(f"{cls.__name__} does not accept a critic.")
        kwargs["critic"] = critic
    return cls(policy=policy, config=cfg, **kwargs)
