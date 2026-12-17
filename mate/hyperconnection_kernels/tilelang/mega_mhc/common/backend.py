"""Architecture-specific hooks used by the shared MegaMHC runner."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable


@dataclass(frozen=True)
class MegaMHCBackend:
    target: dict[str, str]
    post_projection_launcher: Callable
    split_policy: Callable[[int, int], int]
    supports_shifted_z: Callable[[int, int, bool], bool] = (
        lambda _hidden, _rows, _write_fp8: False
    )
    use_compact_shifted_z: Callable[[int, int, bool], bool] = (
        lambda _hidden, _splits, _write_fp8: False
    )
    residual_cache_policy: str = "cache_once"
