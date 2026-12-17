"""Packed FP32 operations shared by MegaMHC kernels."""

import inspect

import tilelang.language as T

TILELANG_HAS_RN_FMA4 = (
    hasattr(T, "fma4") and "rounding_mode" in inspect.signature(T.fma4).parameters
)


def fma4(lhs, rhs, acc):
    """Use RN packed x4 FMA when supported, otherwise fall back to RNE mul+add.

    Older TileLang releases without ``T.fma4(..., rounding_mode=...)`` default
    packed FMA to round-toward-zero, which accumulates bias across long
    reductions. Falling back to ``lhs * rhs + acc`` preserves
    round-to-nearest-even semantics on those releases.
    """
    if TILELANG_HAS_RN_FMA4:
        return T.fma4(lhs, rhs, acc)
    return lhs * rhs + acc
