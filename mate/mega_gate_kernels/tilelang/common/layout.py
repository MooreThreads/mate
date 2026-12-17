"""Immutable compile configurations and per-call argument layout."""

from __future__ import annotations

from typing import TYPE_CHECKING, NamedTuple

if TYPE_CHECKING:
    from ..._input import _MegaGateInput

EXPERT_ALIGNMENT = 128
MAX_CHUNK_ROWS = 32768
ROUTING_OPTIONS = (
    (1, "bias"),
    (2, "image_bias"),
    (4, "mask"),
    (8, "fix_routing_mask"),
    (16, "to_physical_map"),
    (32, "unmapped_topk_idx"),
    (64, "force_random"),
)


class ProjectionTile(NamedTuple):
    block_m: int
    block_n: int
    block_k: int
    math_threads: int


class MegaGateSchedule(NamedTuple):
    tile: ProjectionTile
    split_k: int
    block_rows: int
    small_top6: bool


def routing_flags(inputs: _MegaGateInput) -> int:
    return sum(
        bit for bit, name in ROUTING_OPTIONS if getattr(inputs, name) is not None
    )


def expert_capacity(experts: int) -> int:
    """Pad logical expert count up to a multiple of 128 for vectorized routing."""
    return ((experts + EXPERT_ALIGNMENT - 1) // EXPERT_ALIGNMENT) * EXPERT_ALIGNMENT
