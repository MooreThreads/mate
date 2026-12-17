"""Internal workspace cache for the MP31 MegaMHC path."""

from functools import lru_cache

import torch


def allocate_mhc_workspace(
    device: torch.device,
    rows: int,
    splits: int,
    *,
    hidden: int = 0,
    shifted_z: bool = False,
):
    """Allocate projection partials, square sums, pre-mix scratch, and optional shifted-z buffers."""
    if rows <= 0 or splits <= 0:
        raise ValueError("rows and splits must be positive")
    ws = {
        "partials": torch.empty((splits, rows, 24), device=device, dtype=torch.float32),
        "sq": torch.empty((splits, rows), device=device, dtype=torch.float32),
        "pre": torch.empty((rows, 4), device=device, dtype=torch.float32),
    }
    if shifted_z:
        if hidden <= 0:
            raise ValueError("hidden must be positive when shifted_z is enabled")
        ws["z"] = torch.empty((rows, hidden), device=device, dtype=torch.bfloat16)
        ws["z_sq"] = torch.empty((splits, rows), device=device, dtype=torch.float32)
    return ws


EAGER_WORKSPACE_CACHE_MAXSIZE = 4


@lru_cache(maxsize=EAGER_WORKSPACE_CACHE_MAXSIZE)
def _eager_workspace(
    device: torch.device,
    stream_id: int,
    rows: int,
    splits: int,
    hidden: int,
    shifted_z: bool,
):
    return allocate_mhc_workspace(
        device, rows, splits, hidden=hidden, shifted_z=shifted_z
    )


def get_cached_mhc_workspace(
    device: torch.device,
    rows: int,
    splits: int,
    *,
    hidden: int = 0,
    shifted_z: bool = False,
):
    """Allocate in the graph's private pool during capture, never in the eager LRU."""
    if torch.musa.is_current_stream_capturing():
        return allocate_mhc_workspace(
            device, rows, splits, hidden=hidden, shifted_z=shifted_z
        )
    return _eager_workspace(
        device,
        torch.musa.current_stream(device).stream_id,
        rows,
        splits,
        hidden,
        shifted_z,
    )


__all__ = ["get_cached_mhc_workspace"]
