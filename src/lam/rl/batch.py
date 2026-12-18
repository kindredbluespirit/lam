"""Small batch utilities shared by the RL trainers."""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any

import torch
from torch import Tensor


def batch_size(batch: dict[str, Any]) -> int:
    for value in batch.values():
        if isinstance(value, Tensor):
            return int(value.shape[0])
        if isinstance(value, dict):
            try:
                return batch_size(value)
            except (ValueError, IndexError):
                continue
    raise ValueError("Could not infer a batch size from batch.")


def slice_batch(batch: dict[str, Any], start: int, end: int) -> dict[str, Any]:
    sliced: dict[str, Any] = {}
    for key, value in batch.items():
        if isinstance(value, Tensor):
            sliced[key] = value[start:end]
        elif isinstance(value, dict):
            sliced[key] = slice_batch(value, start, end)
        else:
            sliced[key] = value
    return sliced


def to_device(batch: Any, device: str | torch.device) -> Any:
    if isinstance(batch, Tensor):
        return batch.to(device)
    if isinstance(batch, dict):
        return {key: to_device(value, device) for key, value in batch.items()}
    if isinstance(batch, list):
        return [to_device(value, device) for value in batch]
    if isinstance(batch, tuple):
        return tuple(to_device(value, device) for value in batch)
    return batch


def _concat(values: list[Any]) -> Any:
    first = values[0]
    if isinstance(first, Tensor):
        return torch.cat(values, dim=0)
    if isinstance(first, dict):
        return {key: _concat([value[key] for value in values]) for key in first}
    raise TypeError(f"Cannot concatenate values of type {type(first).__name__}.")


class RolloutBuffer:
    """Collects batched rollout chunks and concatenates them into one batch."""

    def __init__(self) -> None:
        self._items: list[dict[str, Any]] = []

    def add(self, batch: dict[str, Any]) -> None:
        self._items.append(batch)

    def __len__(self) -> int:
        return len(self._items)

    def empty(self) -> bool:
        return not self._items

    def collate(self) -> dict[str, Any]:
        if not self._items:
            raise ValueError("Cannot collate an empty RolloutBuffer.")
        return _concat(self._items)

    def clear(self) -> None:
        self._items.clear()


def stack_batches(batches: Iterable[dict[str, Any]]) -> dict[str, Any]:
    items = list(batches)
    if not items:
        raise ValueError("Cannot stack an empty iterable of batches.")
    return _concat(items)
