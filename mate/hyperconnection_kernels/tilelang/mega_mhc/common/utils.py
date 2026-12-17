"""Shared constants and validation helpers for MegaMHC."""

from __future__ import annotations

import torch

SUPPORTED_HIDDEN_SIZES: tuple[int, ...] = (3072, 4096, 5120)


def needs_wide_indices(rows: int, hidden: int) -> bool:
    """Return whether 64-bit indexing is needed, including K1's 64-row padding."""
    return ((rows + 63) // 64 * 64 * 4 * hidden) >= 2**31


def validate_fp8_outputs(
    y_fp8: torch.Tensor,
    y_gemm_sf: torch.Tensor,
    rows: int,
    hidden: int,
    device: torch.device,
) -> None:
    """Validate shapes, dtypes, strides, and device of fused FP8 outputs."""
    if (
        y_fp8.shape != (rows, hidden)
        or y_fp8.dtype != torch.float8_e4m3fn
        or not y_fp8.is_contiguous()
    ):
        raise ValueError("y_fp8 must be contiguous E4M3 [M,H]")
    expected_stride = (1, (rows + 3) // 4 * 4)
    if (
        y_gemm_sf.shape != (rows, hidden // 128)
        or y_gemm_sf.dtype != torch.int32
        or y_gemm_sf.stride() != expected_stride
    ):
        raise ValueError(
            "y_gemm_sf must be packed int32 [M,H/128] with "
            f"stride {expected_stride}; got {tuple(y_gemm_sf.stride())}"
        )
    if y_fp8.device != device or y_gemm_sf.device != device:
        raise ValueError("FP8 outputs must be on the residual device")


def view_fp8_as_uint32(y_fp8: torch.Tensor) -> torch.Tensor:
    """Zero-copy reinterpret contiguous E4M3 ``[M, H]`` as packed ``[M, H/4]`` uint32.

    Flattening before ``view(torch.uint32)`` handles degenerate single-row
    contiguous views such as shape ``[1, H]`` with stride ``(1, 1)``, where
    calling ``y_fp8.view(torch.uint32)`` directly raises ``RuntimeError``.
    """
    rows, hidden = y_fp8.shape
    return y_fp8.reshape(-1).view(torch.uint32).view(rows, hidden // 4)


__all__ = [
    "SUPPORTED_HIDDEN_SIZES",
    "needs_wide_indices",
    "validate_fp8_outputs",
    "view_fp8_as_uint32",
]
