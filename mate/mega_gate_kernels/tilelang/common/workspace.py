"""Per-call MegaGate scratch and argument preparation."""

from __future__ import annotations

from functools import cache
from typing import TYPE_CHECKING, Any

import torch

from mate.execution_context import is_fake_mode

if TYPE_CHECKING:
    from ..._input import _MegaGateInput


def _placeholders(device: torch.device):
    return (
        torch.empty(1, device=device, dtype=torch.float32),
        torch.empty(1, device=device, dtype=torch.bool),
        torch.empty(1, device=device, dtype=torch.int32),
        torch.empty((1, 1), device=device, dtype=torch.int64),
    )


_device_placeholders = cache(_placeholders)


def _slice_rows(
    tensor: torch.Tensor | None, start: int, end: int, fallback: torch.Tensor
) -> torch.Tensor:
    if tensor is None:
        return fallback
    if start == 0 and end == tensor.shape[0]:
        return tensor
    return tensor[start:end]


def route_arguments(
    i: _MegaGateInput, *, row_start: int = 0, row_end: int | None = None
) -> tuple[Any, ...]:
    """Pack routing arguments for a full call or a ``[row_start, row_end)`` chunk.

    Disabled routing options never access their placeholders. Only these
    unused buffers are shared across calls; fake tensors stay in their mode.
    """
    placeholders = (
        _placeholders
        if is_fake_mode() or torch.musa.is_current_stream_capturing()
        else _device_placeholders
    )
    dummy_f, dummy_b, dummy_i, dummy_l = placeholders(i.x.device)
    assert i.out is not None
    if row_end is None:
        row_end = i.x.shape[0]
    return (
        i.bias if i.bias is not None else dummy_f,
        i.image_bias if i.image_bias is not None else dummy_f,
        _slice_rows(i.image_token_mask, row_start, row_end, dummy_b),
        _slice_rows(i.mask, row_start, row_end, dummy_b),
        _slice_rows(i.fix_routing_mask, row_start, row_end, dummy_b),
        _slice_rows(i.force_random, row_start, row_end, dummy_b),
        i.to_physical_map if i.to_physical_map is not None else dummy_i.view(1, 1),
        i.logical_count if i.logical_count is not None else dummy_i,
        _slice_rows(i.unmapped_topk_idx, row_start, row_end, dummy_l),
        _slice_rows(i.out[0], row_start, row_end, dummy_l),
        _slice_rows(i.out[1], row_start, row_end, dummy_f),
        float(i.routed_scaling_factor),
        i.ep_rank,
        row_start,
    )
