"""Walking the tensors inside an operator's inputs or outputs."""

from __future__ import annotations

from typing import Any

import torch


def flatten(o: Any) -> list[torch.Tensor]:
    """Every tensor in o, in a fixed order (dicts by sorted key). Non-tensors are skipped."""
    if isinstance(o, torch.Tensor):
        return [o]
    if isinstance(o, (list, tuple)):
        return [t for x in o for t in flatten(x)]
    if isinstance(o, dict):
        return [t for k in sorted(o) for t in flatten(o[k])]
    return []


def nbytes(o: Any) -> int:
    """Total bytes of every tensor in o."""
    return sum(t.numel() * t.element_size() for t in flatten(o))
