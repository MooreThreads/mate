"""MP31 kernel target and launch policy."""

from mate.hyperconnection_kernels.tilelang.mega_mhc.common.backend import MegaMHCBackend
from mate.hyperconnection_kernels.tilelang.mega_mhc.common.utils import (
    SUPPORTED_HIDDEN_SIZES,
)
from mate.mate_runtime import resolve_num_mps
from .post_projection import launch_post_projection

TARGET = {"kind": "musa", "arch": "mp_31"}

_SQMMA_TILE_K = 32
_MIN_SPLITS = 16


def _valid_splits(hidden: int) -> tuple[int, ...]:
    """Return power-of-two tiles-per-CTA split counts compatible with SQMMA K1."""
    k_tiles = hidden // _SQMMA_TILE_K
    return tuple(
        sorted(
            k_tiles // tiles_per_split
            for tiles_per_split in (1, 2, 4, 8)
            if k_tiles % tiles_per_split == 0
            and (k_tiles // tiles_per_split) % 4 == 0
            and (k_tiles // tiles_per_split) >= _MIN_SPLITS
        )
    )


def _split_policy(hidden: int, rows: int) -> int:
    if hidden not in SUPPORTED_HIDDEN_SIZES:
        raise ValueError("H split supports only hidden size 3072, 4096, or 5120")
    candidates = _valid_splits(hidden)
    mp_count = resolve_num_mps()
    block_m = 64 if rows >= 256 else 32
    m_blocks = (rows + block_m - 1) // block_m
    target_ctas = mp_count * (4 if block_m == 32 else 2)
    for splits in candidates:
        if m_blocks * splits >= target_ctas:
            return splits
    return candidates[-1]


def _supports_shifted_z(hidden: int, rows: int, write_fp8: bool) -> bool:
    if write_fp8:
        if hidden == 4096:
            return rows >= 256
        return rows >= 384
    if hidden == 3072:
        return rows >= 192
    if hidden == 4096:
        return rows >= 256
    return rows >= 128


def _use_compact_shifted_z(hidden: int, splits: int, write_fp8: bool) -> bool:
    if splits > 32 or hidden not in SUPPORTED_HIDDEN_SIZES:
        return False
    return not write_fp8 and hidden == 3072


MP31_BACKEND = MegaMHCBackend(
    target=TARGET,
    post_projection_launcher=launch_post_projection,
    split_policy=_split_policy,
    supports_shifted_z=_supports_shifted_z,
    use_compact_shifted_z=_use_compact_shifted_z,
    residual_cache_policy="cache_once",
)
