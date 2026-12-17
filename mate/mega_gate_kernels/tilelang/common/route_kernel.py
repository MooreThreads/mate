"""Architecture-parameterized full-row sqrt-softplus routing kernel."""

# mypy: disable-error-code="valid-type"
from collections.abc import Mapping
from functools import cache

import tilelang
import tilelang.language as T

from .route import _route_macro


def _route_kernel_cached(
    arch_name: str,
    options_items: tuple[tuple[object, object], ...],
    capacity: int,
    topk: int,
    shared: int,
    flags: int,
    vectorized: bool,
    small_top6: bool,
    block_rows: int,
    split_k: int,
):
    rows = T.dynamic("rows")
    experts = T.dynamic("experts")
    duplicates = T.dynamic("duplicates") if flags & 16 else 1
    logical_stride = T.dynamic("logical_stride", "int64") if flags & 32 else 1
    logical_rows, logical_k = (rows, topk) if flags & 32 else (1, 1)
    threads = block_rows * 32
    route = _route_macro(
        topk,
        shared,
        flags,
        capacity,
        vectorized,
        cache_rank_keys=small_top6,
        split_k=split_k,
    )
    target = {"kind": "musa", "arch": arch_name}
    options: dict[object, object] = {}
    for k, v in options_items:
        options[k] = list(v) if isinstance(v, tuple) else v

    @tilelang.jit(target=target, pass_configs=options)
    def mega_gate_route(
        P: T.Tensor((split_k, rows, experts), T.float32),
        Bias: T.Tensor((experts if flags & 1 else 1,), T.float32),
        ImageBias: T.Tensor((experts if flags & 2 else 1,), T.float32),
        ImageMask: T.Tensor((rows if flags & 2 else 1,), T.bool),
        Mask: T.Tensor((rows if flags & 4 else 1,), T.bool),
        Fixed: T.Tensor((rows if flags & 8 else 1,), T.bool),
        Random: T.Tensor((rows if flags & 64 else 1,), T.bool),
        Map: T.Tensor((experts + shared if flags & 16 else 1, duplicates), T.int32),
        Count: T.Tensor((experts + shared if flags & 16 else 1,), T.int32),
        Logical: T.StridedTensor(
            (logical_rows, logical_k), (logical_stride, 1), T.int64
        ),
        Indices: T.Tensor((rows, topk + shared), T.int64),
        Weights: T.Tensor((rows, topk + shared), T.float32),
        scale: T.float32,
        rank: T.int32,
        row_offset: T.int32,
    ):
        T.assume(experts > 0)
        T.assume(experts <= capacity)
        T.assume(experts % 4 == 0)
        with T.Kernel(T.ceildiv(rows, block_rows), threads=threads) as block:
            raw_scores = T.alloc_shared((block_rows, capacity + 4), T.float32)
            tid = T.get_thread_binding(0)
            warp_id = tid // 32
            lane_id = tid % 32
            row = block * block_rows + warp_id
            route(
                P,
                Bias,
                ImageBias,
                ImageMask,
                Mask,
                Fixed,
                Random,
                Map,
                Count,
                Logical,
                Indices,
                Weights,
                scale,
                rank,
                rows,
                experts,
                duplicates,
                row,
                lane_id,
                raw_scores=raw_scores if vectorized else None,
                row_offset=row_offset,
            )

    return mega_gate_route


_route_kernel_cached = cache(_route_kernel_cached)


def route_kernel(
    arch_name: str,
    base_options: Mapping[object, object],
    capacity: int,
    topk: int,
    *,
    shared: int = 0,
    flags: int = 0,
    vectorized: bool = True,
    small_top6: bool = False,
    block_rows: int = 4,
    split_k: int = 1,
):
    """Build or fetch a cached route kernel for ``arch_name``."""
    options = dict(base_options)
    if not vectorized:
        options.pop(tilelang.PassConfigKey.TL_ENABLE_MUSA_BURST, None)
        options.pop(tilelang.PassConfigKey.TL_ENABLE_REDUCE_BURST, None)
    items = tuple(
        (k, tuple(v) if isinstance(v, list) else v) for k, v in options.items()
    )
    return _route_kernel_cached(
        arch_name,
        items,
        capacity,
        topk,
        shared,
        flags,
        vectorized,
        small_top6,
        block_rows,
        split_k,
    )
