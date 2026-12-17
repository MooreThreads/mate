"""MP31 MegaGate backend hook."""

from __future__ import annotations

from ..common.backend import MegaGateBackend
from ..common.layout import MegaGateSchedule
from .heuristics import mp31_schedule
from .projection import MP31_ROUTE_OPTIONS, mp31_projection_kernel


def _projection_key(
    experts: int, schedule: MegaGateSchedule, hidden: int
) -> tuple[object, ...]:
    del hidden
    tile = schedule.tile
    full_expert_tiles = experts % tile.block_n == 0
    return (tile, schedule.split_k, full_expert_tiles)


def _build_projection(key: tuple[object, ...]):
    tile, split_k, full_expert_tiles = key
    return mp31_projection_kernel(
        tile,
        split_k=split_k,
        full_expert_tiles=full_expert_tiles,
    )


MP31_BACKEND = MegaGateBackend(
    arch_name="mp_31",
    route_options=MP31_ROUTE_OPTIONS,
    schedule=mp31_schedule,
    projection_key=_projection_key,
    build_projection=_build_projection,
)
