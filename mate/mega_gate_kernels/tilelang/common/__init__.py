"""Shared MegaGate TileLang backend contracts and kernels."""

from .backend import MegaGateBackend
from .layout import (
    EXPERT_ALIGNMENT,
    MAX_CHUNK_ROWS,
    ROUTING_OPTIONS,
    MegaGateSchedule,
    ProjectionTile,
    expert_capacity,
    routing_flags,
)
from .route_kernel import route_kernel
from .workspace import route_arguments

__all__ = [
    "EXPERT_ALIGNMENT",
    "MAX_CHUNK_ROWS",
    "ROUTING_OPTIONS",
    "MegaGateBackend",
    "MegaGateSchedule",
    "ProjectionTile",
    "expert_capacity",
    "route_arguments",
    "route_kernel",
    "routing_flags",
]
