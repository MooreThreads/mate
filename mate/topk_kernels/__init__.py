"""Internal MUSA TopK selection kernels and dispatch helpers."""

from .musa import get_musa_impl
from .policy import MP31_ARCH, SUPPORTED_ARCHS, resolve_target

__all__ = [
    "MP31_ARCH",
    "SUPPORTED_ARCHS",
    "get_musa_impl",
    "resolve_target",
]
