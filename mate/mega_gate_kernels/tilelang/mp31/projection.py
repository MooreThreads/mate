"""MP31 BF16 projection kernel using warp-specialized 3-stage TMA SQMMA."""

# mypy: disable-error-code="valid-type"
from functools import cache

import tilelang
import tilelang.language as T

from ..common.layout import ProjectionTile

MP31_TARGET = {"kind": "musa", "arch": "mp_31"}

MP31_WS_PROJ_OPTIONS: dict[object, object] = {
    tilelang.PassConfigKey.TL_DISABLE_WARP_SPECIALIZED: False,
    tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: False,
    tilelang.PassConfigKey.TL_DEVICE_COMPILE_FLAGS: [
        "-O3",
    ],
}

MP31_ROUTE_OPTIONS: dict[object, object] = {
    tilelang.PassConfigKey.TL_DISABLE_WARP_SPECIALIZED: True,
    tilelang.PassConfigKey.TL_DISABLE_THREAD_STORAGE_SYNC: True,
    tilelang.PassConfigKey.TL_DISABLE_SAFE_MEMORY_ACCESS: True,
    tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: False,
    tilelang.PassConfigKey.TL_ENABLE_MUSA_BURST: True,
    tilelang.PassConfigKey.TL_ENABLE_REDUCE_BURST: True,
    tilelang.PassConfigKey.TL_DEVICE_COMPILE_FLAGS: [
        "-O3",
        "-mllvm",
        "-mtgpu-if-convert=1",
        "-mllvm",
        "-misched=mtgpu-max-ilp",
    ],
}


@cache
def mp31_projection_kernel(
    tile: ProjectionTile,
    *,
    split_k: int = 1,
    full_expert_tiles: bool = True,
):
    """Project one expert panel per CTA on MP31, optionally split across ``split_k`` CTAs."""
    block_m, block_n, block_k, threads = tile
    rows = T.dynamic("rows")
    experts = T.dynamic("experts")
    hidden = T.dynamic("hidden")
    warp_policy = (
        T.GemmWarpPolicy.Square
        if block_m >= 64 and block_n >= 64 and threads >= 256
        else T.GemmWarpPolicy.FullCol
    )
    use_smem_epilogue = split_k == 1 and block_m >= 256

    @tilelang.jit(target=MP31_TARGET, pass_configs=MP31_WS_PROJ_OPTIONS)
    def mega_gate_project_mp31(
        X: T.Tensor((rows, hidden), T.bfloat16),
        W: T.Tensor((experts, hidden), T.bfloat16),
        P: T.Tensor((split_k, rows, experts), T.float32),
    ):
        T.assume(hidden > 0)
        T.assume(hidden % (split_k * block_k) == 0)
        T.assume(experts > 0)
        T.assume(experts % 4 == 0)
        if full_expert_tiles:
            T.assume(experts % block_n == 0)
        k_tiles = hidden // (split_k * block_k)
        with T.Kernel(
            T.ceildiv(experts, block_n),
            T.ceildiv(rows, block_m),
            split_k,
            threads=threads,
        ) as (bn, bm, sk):
            a = T.alloc_shared((block_m, block_k), T.bfloat16)
            b = T.alloc_shared((block_n, block_k), T.bfloat16)
            acc = T.alloc_fragment((block_m, block_n), T.float32)
            T.clear(acc)

            for kb in T.Pipelined(k_tiles, num_stages=3):
                k0 = (sk * k_tiles + kb) * block_k
                T.copy(
                    X[bm * block_m : (bm + 1) * block_m, k0 : k0 + block_k],
                    a,
                )
                T.copy(
                    W[bn * block_n : (bn + 1) * block_n, k0 : k0 + block_k],
                    b,
                )
                T.gemm(
                    a,
                    b,
                    acc,
                    transpose_B=True,
                    policy=warp_policy,
                )

            if split_k == 1:
                if bm * block_m + block_m <= rows and (
                    full_expert_tiles or bn * block_n + block_n <= experts
                ):
                    if use_smem_epilogue:
                        c_s = T.alloc_shared((block_m, block_n), T.float32)
                        T.copy(acc, c_s)
                        T.copy(
                            c_s,
                            P[
                                0,
                                bm * block_m : (bm + 1) * block_m,
                                bn * block_n : (bn + 1) * block_n,
                            ],
                        )
                    else:
                        T.copy(
                            acc,
                            P[
                                0,
                                bm * block_m : (bm + 1) * block_m,
                                bn * block_n : (bn + 1) * block_n,
                            ],
                        )
                else:
                    for row, col in T.Parallel(block_m, block_n):
                        if bm * block_m + row < rows and (
                            full_expert_tiles or bn * block_n + col < experts
                        ):
                            P[0, bm * block_m + row, bn * block_n + col] = acc[row, col]
            else:
                for row, col in T.Parallel(block_m, block_n):
                    if bm * block_m + row < rows and (
                        full_expert_tiles or bn * block_n + col < experts
                    ):
                        P[sk, bm * block_m + row, bn * block_n + col] = acc[row, col]

    return mega_gate_project_mp31
