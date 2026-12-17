"""MP31 MegaGate schedule selection."""

from __future__ import annotations

import torch

from mate.mate_runtime import resolve_num_mps

from ..common.layout import MegaGateSchedule, ProjectionTile

MP31_DECODE_TILE = ProjectionTile(64, 64, 64, 128)


def mp31_projection_schedule(rows: int, experts: int) -> ProjectionTile:
    """Select MP31 projection tile for warp-specialized TMA."""
    if (
        rows <= 128
        or (rows <= 256 and experts <= 256)
        or (rows <= 512 and experts <= 128)
    ):
        return MP31_DECODE_TILE
    if experts <= 64 or ((experts + 63) // 64) % 2 == 1:
        return ProjectionTile(128, 64, 64, 128)
    if (rows > 2048 and experts >= 256) or (7168 <= rows <= 14336 and experts == 128):
        return ProjectionTile(256, 128, 64, 256)
    return ProjectionTile(128, 128, 64, 256)


def _pick_split_k(
    hidden: int,
    block_k: int,
    base_ctas: int,
    candidates: tuple[int, ...],
    max_ctas: int,
    *,
    small_base_limit: int = 0,
) -> int:
    for cand in candidates:
        if (
            hidden % (cand * block_k) == 0
            and hidden // (cand * block_k) >= 4
            and (base_ctas * cand <= max_ctas or base_ctas < small_base_limit)
        ):
            return cand
    return 1


def mp31_schedule(
    rows: int,
    experts: int,
    topk: int,
    hidden: int,
    *,
    vectorized: bool = True,
    deterministic: bool | None = None,
) -> MegaGateSchedule:
    """Select MP31 projection tile, cross-CTA split-K, and route CTA shape."""
    del topk, vectorized
    if deterministic is None:
        deterministic = torch.are_deterministic_algorithms_enabled()
    mp_count = resolve_num_mps()
    half_mps = max(mp_count // 2, 1)
    tile = mp31_projection_schedule(rows, experts)
    base_ctas = ((experts + tile.block_n - 1) // tile.block_n) * (
        (rows + tile.block_m - 1) // tile.block_m
    )

    if deterministic:
        split_k = 1
    elif tile == MP31_DECODE_TILE:
        split_k = _pick_split_k(
            hidden,
            tile.block_k,
            base_ctas,
            (10, 8, 5, 4, 2),
            mp_count * 3,
            small_base_limit=half_mps,
        )
    elif base_ctas <= half_mps:
        split_k = _pick_split_k(
            hidden,
            tile.block_k,
            base_ctas,
            (10, 8, 7, 6, 5, 4, 3, 2),
            mp_count,
        )
    else:
        split_k = 1

    return MegaGateSchedule(
        tile=tile,
        split_k=split_k,
        block_rows=1 if rows <= 256 else 4,
        small_top6=False,
    )
