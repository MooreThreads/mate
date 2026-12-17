"""MUSA Topk algorithm and BF16 workspace policies."""

from functools import lru_cache
from typing import Any

import torch

from ._input import _TopkInput

Arch = tuple[int, int]
MP31_ARCH: Arch = (3, 1)
_PREFIX_DECODE_ARCH: Arch = (3, 2)
SUPPORTED_ARCHS: tuple[Arch, ...] = (MP31_ARCH, _PREFIX_DECODE_ARCH)


def resolve_target(device: torch.device | str | None = None) -> Arch:
    """Resolve MUSA compute capability ``(major, minor)`` for ``device``."""
    dev = torch.device(device) if device is not None else None
    if dev is not None and dev.type not in ("musa", "privateuseone"):
        raise NotImplementedError(f"Topk requires a MUSA device, got {dev}")
    major, minor = torch.musa.get_device_capability(dev)
    return (int(major), int(minor))


def decode_suits(
    rows: int, cols: int, k: int, dtype: torch.dtype, target: Arch
) -> bool:
    """Decode with explicit prefixes and unsorted indices-only K=512."""
    return (
        target == _PREFIX_DECODE_ARCH
        and 0 < rows <= 32
        and 16384 <= cols <= 262144
        and k == 512
        and dtype in (torch.float32, torch.bfloat16)
    )


def native_indexer_suits(rows: int, cols: int, k: int) -> bool:
    """Measured MP31 BF16 region for the shared register/parallel selectors."""
    return (0 < rows <= 8 and cols > 4096) or (
        0 < rows <= 128 and cols >= 16384 and k <= 1024
    )


@lru_cache(maxsize=128)
def persistent_config(rows: int, cols: int) -> tuple[int, int] | None:
    """Return parts/threads; the launcher additionally checks actual residency."""
    if 8 < rows <= 12 and cols == 65536:
        return 4, 1024
    if not 0 < rows <= 8:
        return None
    threads = 256 if cols < 65536 else (512 if rows <= 2 and cols < 262144 else 1024)
    max_parts = 32 if rows <= 2 else 1 << ((48 // rows).bit_length() - 1)
    chunk = 1024 if threads == 256 else (4096 if threads == 512 else 8192)
    target = max(1, cols // chunk)
    parts = min(max_parts, 1 << (target.bit_length() - 1))
    while parts:
        size = (cols + parts - 1) // parts
        if size % 8 == 0 and size <= threads * 32:
            return parts, threads
        parts //= 2
    return None


def workspace_words(
    rows: int, cols: int, k: int, config: tuple[int, int] | None
) -> int:
    """Size in int32 words; each invocation owns its scratch allocation."""
    if config is not None:
        return rows * 515 + ((rows + 7) // 8) * 8 + rows * config[0] * 256
    if cols <= 16384 and k <= 1024:
        return 0
    return 2 * rows * min(128, (cols + 4095) // 4096) * 260


# Preserve the previous floor for architectures/dtypes not calibrated here.
_ROUTER_MIN_ROWS = 1024


def router_suits(inputs: Any, target: Arch) -> bool:
    """Whether the routing backend is the right auto choice for ``inputs``.

    Bias and renormalisation are router-only capabilities, so requests that ask
    for them stay on the router. MP31 thresholds account for the fused epilogue
    and BF16 indexer; see the internal Topk performance report for the same-process calibration.
    """
    if not isinstance(inputs, _TopkInput):
        return True
    if not isinstance(inputs.input, torch.Tensor) or inputs.input.dim() == 0:
        return False
    cols = inputs.input.shape[-1]
    if cols <= 0 or cols > 1024 or not isinstance(inputs.k, int) or inputs.k > 32:
        return False
    if inputs.lengths is not None:
        return False
    if inputs.correction_bias is not None or inputs.renormalize:
        return True
    rows = inputs.input.numel() // cols
    dtype = inputs.input.dtype
    if target != MP31_ARCH or dtype not in (torch.float32, torch.bfloat16):
        return rows >= _ROUTER_MIN_ROWS
    if dtype == torch.float32:
        if cols <= 128:
            return True
        if cols <= 256:
            return inputs.sorted or rows >= 128
        if cols <= 512:
            return inputs.sorted or rows >= 512
        return rows >= (512 if inputs.sorted else 1024)
    if cols <= 256:
        return inputs.sorted or rows >= 512
    if cols <= 512:
        return rows >= (512 if inputs.sorted else 1024)
    return rows >= (1024 if inputs.sorted else 8192)


# Measured on PH1: from 65536 candidates and 3 rows up, the split scan plus merge
# beats the indexer on every LLM decode/prefill shape that was measured.
MIN_COLS = 65536
MIN_ROWS = 3
MAX_K = 1024


def singlepass_suits(rows: int, cols: int, k: int, dtype: torch.dtype) -> bool:
    """Whether the single-pass kernel is the better choice for this shape.

    ``cols % 4 == 0`` is a correctness requirement, not a speed one: the kernel
    addresses rows in whole 16-byte vectors, so a row length that is not a
    multiple of four would mix two different row bases.
    """
    return (
        dtype == torch.float32
        and cols >= MIN_COLS
        and cols % 4 == 0
        and rows > MIN_ROWS - 1
        and 0 < k <= min(MAX_K, cols)
    )
