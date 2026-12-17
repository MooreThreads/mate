"""Architecture-specific backend hooks for MegaGate."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any

from .layout import MegaGateSchedule


@dataclass(frozen=True)
class MegaGateBackend:
    """Architecture-specific compile options, schedule, and projection builder."""

    arch_name: str
    route_options: Mapping[object, object]
    schedule: Callable[..., MegaGateSchedule]
    projection_key: Callable[[int, MegaGateSchedule, int], tuple[object, ...]]
    build_projection: Callable[[tuple[object, ...]], Any]
