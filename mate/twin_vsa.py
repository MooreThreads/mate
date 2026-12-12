"""Dynamic, inference-only MP31 block-sparse video attention."""

from __future__ import annotations

import functools

import torch


@functools.cache
def _module():
    from .jit import env
    from .jit.core import gen_jit_spec

    return gen_jit_spec(
        "twin_vsa",
        [env.MATE_CSRC_DIR / "twin_vsa.mu"],
        extra_cuda_cflags=["-O3", "-fno-strict-aliasing", "-fno-signed-zeros"],
        extra_include_paths=[
            env.MATE_INCLUDE_DIR,
            env.MATE_CSRC_DIR,
            env.MUTLASS_INCLUDE_DIR,
        ],
    ).build_and_load()


def twin_vsa(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    block_mask: torch.Tensor,
    block_sizes: torch.Tensor,
    *,
    pair_rows: bool = True,
) -> torch.Tensor:
    """Apply a fresh mask to head-major Q/K/V on one MP31 device.

    Inputs are contiguous BF16 [heads, 64 * N, 128]. The boolean mask has
    shape [heads, N, N]. Each int32 block size gives the number of valid
    leading Q and KV tokens (0..64) in that tile. The scale is 128**-0.5.
    Empty rows and padding return zero. No gradient is implemented.

    Set pair_rows=False for a one-query-tile control with identical routing.
    """
    if q.ndim != 3 or q.shape != k.shape or q.shape != v.shape:
        raise ValueError("expected matching [heads, sequence, dim] inputs")
    heads, seq, dim = q.shape
    if not 1 <= heads <= 128 or dim != 128 or not 0 < seq <= 4096 * 64 or seq % 64:
        raise ValueError("expected 1..128 heads, 1..4096 tiles of 64 and dim 128")
    if any(t.dtype != torch.bfloat16 for t in (q, k, v)):
        raise TypeError("TwinVSA requires BF16 inputs")
    if torch.is_grad_enabled() and any(t.requires_grad for t in (q, k, v)):
        raise ValueError("TwinVSA is inference only")
    n = seq // 64
    if block_mask.dtype != torch.bool or block_mask.shape != (heads, n, n):
        raise ValueError("expected bool block_mask [heads, N, N]")
    if block_sizes.dtype != torch.int32 or block_sizes.shape != (n,):
        raise ValueError("expected int32 block_sizes [N]")
    if any(
        t.device != q.device or not t.is_contiguous()
        for t in (q, k, v, block_mask, block_sizes)
    ):
        raise ValueError("all inputs must be contiguous and on the same device")
    if q.device.type != "musa" or torch.musa.get_device_capability(q.device) != (3, 1):
        raise ValueError("TwinVSA requires MUSA MP31")

    # Per-row flags, partner and candidate, eight job fields, bitset, and
    # at most N union entries. One extra safety flag per head.
    words = (n + 31) // 32
    scratch = torch.empty(
        heads * n * (11 + words + n) + heads, dtype=torch.int32, device=q.device
    )
    output = torch.zeros_like(q)
    packed_k = torch.empty_like(k)
    with torch.musa.device(q.device):
        _module().run(
            q, k, v, block_mask, block_sizes, output, packed_k, scratch, pair_rows
        )
    return output
