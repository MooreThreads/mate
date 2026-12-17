"""MP31 large-M post/projection with vectorized TF32 SQMMA (32x32 tile)."""

import functools

import tilelang
import tilelang.language as T

from ..common.packed_math import TILELANG_HAS_RN_FMA4
from ..common.pass_config import MHC_K1_COMPILE_FLAGS

SQMMA_TILE = 32


@functools.cache
def post_projection_sqmma(
    hidden: int,
    splits: int,
    wide: bool,
    emit_shifted_z: bool = False,
    block_m: int = SQMMA_TILE,
):
    """Vectorized TF32 SS-SQMMA K1 reusing register-cached X/R across 4 routes.

    Uses 2-stage double-buffered SMEM (``lhs[2, block_m, 32]``, ``rhs[2, 32, 32]``)
    with ``threads = block_m * 4`` (128t for ``block_m=32``, 256t for ``block_m=64``).
    For large M (``block_m=64``), two 32-row SQMMA tiles share ``rhs`` loads and
    halve grid launch overhead. When ``emit_shifted_z`` is True, also emits BF16
    ``z_out`` and split-local ``z_sq`` so K2 skips re-reading 4-route residual.
    """
    if block_m not in (32, 64):
        raise ValueError(f"MP31 SQMMA K1 requires block_m in (32, 64); got {block_m}")
    index_dtype = "int64" if wide else "int32"
    rows = T.dynamic("rows", index_dtype)
    hidden_dim = T.dynamic("hidden", index_dtype)
    fn_outputs = T.dynamic("fn_outputs", index_dtype)
    routes, outputs, tile_k = 4, 24, SQMMA_TILE
    threads = block_m * 4
    slice_h = hidden // splits
    num_steps = slice_h // tile_k
    # Overlap SQMMA across the 4 unrolled routes via wg_wait=-1 and
    # warpgroup_wait(1)/warpgroup_wait(0). Keep one-step X/R prefetch for the
    # longest H5120 slices, where hiding global-load latency wins over the
    # extra register copy.
    reg_prefetch = (
        block_m == 64 and num_steps >= 8 and hidden >= 5120 and not emit_shifted_z
    )

    route_stride = routes * hidden_dim
    split_major_grid = block_m == 64
    pass_configs = {
        tilelang.PassConfigKey.TL_DISABLE_INDEX_TYPE_PROMOTION: not wide,
        tilelang.PassConfigKey.TL_ENABLE_FMA_CONTRACTION: TILELANG_HAS_RN_FMA4,
        tilelang.PassConfigKey.TL_ENABLE_MUSA_BURST: True,
        tilelang.PassConfigKey.TL_DISABLE_THREAD_STORAGE_SYNC: True,
        tilelang.PassConfigKey.TL_DISABLE_SAFE_ROBUST_COPY_PREDICATION: True,
    }

    @T.macro
    def _load_xr_vec8(dst, x_buf, res_buf, r, col):
        if r < rows:
            for lane in T.vectorized(8):
                dst[0, lane] = x_buf[r, col + lane]
                dst[1, lane] = res_buf[r, 0, col + lane]
                dst[2, lane] = res_buf[r, 1, col + lane]
                dst[3, lane] = res_buf[r, 2, col + lane]
                dst[4, lane] = res_buf[r, 3, col + lane]

    @T.macro
    def _body(
        x,
        residual,
        post_mix,
        comb_res_mix,
        fn,
        new_residual,
        d,
        sq,
        apply_pre,
        z_out,
        z_sq,
    ):
        grid_x = splits if split_major_grid else T.ceildiv(rows, block_m)
        grid_y = T.ceildiv(rows, block_m) if split_major_grid else splits
        with T.Kernel(grid_x, grid_y, threads=threads) as (bx, by):
            block = by if split_major_grid else bx
            split = bx if split_major_grid else by
            T.assume(hidden_dim == hidden)
            tid = T.get_thread_binding(0)
            row_idx = tid // 4
            col_group = tid % 4
            row = block * block_m + row_idx
            lhs = T.alloc_shared((2, block_m, tile_k), T.tfloat32)
            rhs = T.alloc_shared((2, tile_k, tile_k), T.tfloat32)
            fn_frag = T.alloc_fragment((tile_k, tile_k), T.float32)
            fn_desc = T.make_robust_desc(
                T.address_of(fn[0, 0]), fn_outputs * route_stride * 4
            )
            comb_desc = T.make_robust_desc(
                T.address_of(comb_res_mix[0, 0, 0]), rows * routes * routes * 4
            )
            post_desc = T.make_robust_desc(
                T.address_of(post_mix[0, 0, 0]), rows * routes * 4
            )
            if emit_shifted_z:
                pre_desc = T.make_robust_desc(
                    T.address_of(apply_pre[0, 0]), rows * routes * 4
                )
            projection = T.alloc_fragment((block_m, tile_k), T.float32)
            coeffs = T.alloc_shared((block_m, routes, routes + 2), T.float32)
            comb_frag = T.alloc_fragment((block_m, routes, routes), T.float32)
            post_frag = T.alloc_fragment((block_m, routes, 1), T.float32)
            if emit_shifted_z:
                pre_frag = T.alloc_fragment((block_m, routes), T.float32)
            sq_s = T.alloc_shared((block_m, 4), T.float32)
            if emit_shifted_z:
                z_sq_s = T.alloc_shared((block_m, 4), T.float32)
            T.clear(projection)

            m0 = block * block_m
            T.copy(
                comb_res_mix[m0 : m0 + block_m, 0:routes, 0:routes],
                comb_frag,
                disable_tma=True,
                src_robust_desc=comb_desc,
            )
            T.copy(
                post_mix[m0 : m0 + block_m, 0:routes, 0:1],
                post_frag,
                disable_tma=True,
                src_robust_desc=post_desc,
            )
            if emit_shifted_z:
                T.copy(
                    apply_pre[m0 : m0 + block_m, 0:routes],
                    pre_frag,
                    disable_tma=True,
                    src_robust_desc=pre_desc,
                )
            for r_i, source, route in T.Parallel(block_m, routes, routes):
                coeffs[r_i, route, source] = comb_frag[r_i, source, route]
            for r_i, route in T.Parallel(block_m, routes):
                coeffs[r_i, route, routes] = post_frag[r_i, route, 0]
                if emit_shifted_z:
                    coeffs[r_i, route, routes + 1] = pre_frag[r_i, route]
            T.sync_threads()

            sq_acc = T.alloc_local((8,), T.float32)
            cached = T.alloc_local((5, 8), T.bfloat16)
            if reg_prefetch:
                next_cached = T.alloc_local((5, 8), T.bfloat16)
            if emit_shifted_z:
                z_acc = T.alloc_local((8,), T.float32)
                z_sq_acc = T.alloc_local((8,), T.float32)
            for lane in T.vectorized(8):
                sq_acc[lane] = 0.0
                if emit_shifted_z:
                    z_sq_acc[lane] = 0.0

            if reg_prefetch:
                _load_xr_vec8(cached, x, residual, row, split * slice_h + col_group * 8)

            for step in T.serial(num_steps):
                col0 = split * slice_h + step * tile_k + col_group * 8
                if not reg_prefetch:
                    _load_xr_vec8(cached, x, residual, row, col0)
                for route in T.unroll(routes):
                    stage = route % 2
                    k_base = route * hidden + split * slice_h + step * tile_k
                    T.copy(
                        fn[0:tile_k, k_base : k_base + tile_k],
                        fn_frag,
                        disable_tma=True,
                        src_robust_desc=fn_desc,
                    )
                    if reg_prefetch and route == 2 and step + 1 < num_steps:
                        _load_xr_vec8(
                            next_cached,
                            x,
                            residual,
                            row,
                            split * slice_h + (step + 1) * tile_k + col_group * 8,
                        )
                    if route >= 2:
                        T.warpgroup_wait(1)
                    if row < rows:
                        c0 = coeffs[row_idx, route, 0]
                        c1 = coeffs[row_idx, route, 1]
                        c2 = coeffs[row_idx, route, 2]
                        c3 = coeffs[row_idx, route, 3]
                        post_coeff = coeffs[row_idx, route, 4]
                        pre_coeff = (
                            coeffs[row_idx, route, 5]
                            if emit_shifted_z
                            else T.float32(0.0)
                        )
                        for lane in T.vectorized(8):
                            res_mix = (
                                T.cast(cached[1, lane], T.float32) * c0
                                + T.cast(cached[2, lane], T.float32) * c1
                                + T.cast(cached[3, lane], T.float32) * c2
                                + T.cast(cached[4, lane], T.float32) * c3
                            )
                            rounded = T.cast(
                                T.cast(cached[0, lane], T.float32) * post_coeff
                                + res_mix,
                                T.bfloat16,
                            )
                            new_residual[row, route, col0 + lane] = rounded
                            val_f32 = T.cast(rounded, T.float32)
                            sq_acc[lane] = sq_acc[lane] + val_f32 * val_f32
                            lhs[stage, row_idx, col_group * 8 + lane] = T.reinterpret(
                                val_f32, "custom[tfloat32]"
                            )
                            if emit_shifted_z:
                                if route == 0:
                                    z_acc[lane] = val_f32 * pre_coeff
                                elif route < routes - 1:
                                    z_acc[lane] = z_acc[lane] + val_f32 * pre_coeff
                                else:
                                    z_bf = T.cast(
                                        z_acc[lane] + val_f32 * pre_coeff,
                                        T.bfloat16,
                                    )
                                    z_out[row, col0 + lane] = z_bf
                                    z_f32 = T.cast(z_bf, T.float32)
                                    z_sq_acc[lane] = z_sq_acc[lane] + z_f32 * z_f32
                    else:
                        for lane in T.vectorized(8):
                            lhs[stage, row_idx, col_group * 8 + lane] = T.reinterpret(
                                T.float32(0.0), "custom[tfloat32]"
                            )
                    for channel, lane in T.Parallel(tile_k, tile_k):
                        # Round FP32 -> TF32 (RN) before SMEM; SQMMA truncates (RTZ).
                        tf32_val = T.call_extern(
                            "float32", "__musa_float_to_tf32", fn_frag[channel, lane]
                        )
                        rhs[stage, channel, lane] = T.reinterpret(
                            tf32_val, "custom[tfloat32]"
                        )
                    T.sync_threads()
                    T.gemm(
                        lhs[stage, :, :],
                        rhs[stage, :, :],
                        projection,
                        transpose_B=True,
                        policy=T.GemmWarpPolicy.FullRow,
                        wg_wait=-1,
                    )
                    T.warpgroup_commit_batch()
                if reg_prefetch and step + 1 < num_steps:
                    for src in T.unroll(5):
                        for lane in T.vectorized(8):
                            cached[src, lane] = next_cached[src, lane]
                T.warpgroup_wait(0)

            T.sync_threads()

            sq_s[row_idx, col_group] = (
                (sq_acc[0] + sq_acc[1]) + (sq_acc[2] + sq_acc[3])
            ) + ((sq_acc[4] + sq_acc[5]) + (sq_acc[6] + sq_acc[7]))
            if emit_shifted_z:
                z_sq_s[row_idx, col_group] = (
                    (z_sq_acc[0] + z_sq_acc[1]) + (z_sq_acc[2] + z_sq_acc[3])
                ) + ((z_sq_acc[4] + z_sq_acc[5]) + (z_sq_acc[6] + z_sq_acc[7]))
            T.sync_threads()
            if tid < block_m:
                r_g = block * block_m + tid
                if r_g < rows:
                    sq[split, r_g] = (sq_s[tid, 0] + sq_s[tid, 1]) + (
                        sq_s[tid, 2] + sq_s[tid, 3]
                    )
                    if emit_shifted_z:
                        z_sq[split, r_g] = (z_sq_s[tid, 0] + z_sq_s[tid, 1]) + (
                            z_sq_s[tid, 2] + z_sq_s[tid, 3]
                        )
            for r_i, channel in T.Parallel(block_m, tile_k):
                if block * block_m + r_i < rows and channel < outputs:
                    d[split, block * block_m + r_i, channel] = projection[r_i, channel]

    if emit_shifted_z:

        @tilelang.jit(
            target={"kind": "musa", "arch": "mp_31"},
            compile_flags=list(MHC_K1_COMPILE_FLAGS),
            pass_configs=pass_configs,
        )
        def post_projection_shifted_z(
            x: T.StridedTensor((rows, hidden_dim), (hidden_dim, 1), T.bfloat16),  # type: ignore[valid-type]
            residual: T.StridedTensor(  # type: ignore[valid-type]
                (rows, routes, hidden_dim), (route_stride, hidden_dim, 1), T.bfloat16
            ),
            post_mix: T.Tensor[(rows, routes, 1), T.float32],  # type: ignore[valid-type]
            comb_res_mix: T.Tensor[(rows, routes, routes), T.float32],  # type: ignore[valid-type]
            fn: T.StridedTensor(  # type: ignore[valid-type]
                (fn_outputs, route_stride), (route_stride, 1), T.float32
            ),
            new_residual: T.StridedTensor(  # type: ignore[valid-type]
                (rows, routes, hidden_dim), (route_stride, hidden_dim, 1), T.bfloat16
            ),
            d: T.Tensor[(splits, rows, outputs), T.float32],  # type: ignore[valid-type]
            sq: T.Tensor[(splits, rows), T.float32],  # type: ignore[valid-type]
            apply_pre: T.Tensor[(rows, routes), T.float32],  # type: ignore[valid-type]
            z_out: T.StridedTensor((rows, hidden_dim), (hidden_dim, 1), T.bfloat16),  # type: ignore[valid-type]
            z_sq: T.Tensor[(splits, rows), T.float32],  # type: ignore[valid-type]
        ):
            _body(
                x,
                residual,
                post_mix,
                comb_res_mix,
                fn,
                new_residual,
                d,
                sq,
                apply_pre,
                z_out,
                z_sq,
            )

        return post_projection_shifted_z

    @tilelang.jit(
        target={"kind": "musa", "arch": "mp_31"},
        compile_flags=list(MHC_K1_COMPILE_FLAGS),
        pass_configs=pass_configs,
    )
    def post_projection(
        x: T.StridedTensor((rows, hidden_dim), (hidden_dim, 1), T.bfloat16),  # type: ignore[valid-type]
        residual: T.StridedTensor(  # type: ignore[valid-type]
            (rows, routes, hidden_dim), (route_stride, hidden_dim, 1), T.bfloat16
        ),
        post_mix: T.Tensor[(rows, routes, 1), T.float32],  # type: ignore[valid-type]
        comb_res_mix: T.Tensor[(rows, routes, routes), T.float32],  # type: ignore[valid-type]
        fn: T.StridedTensor((fn_outputs, route_stride), (route_stride, 1), T.float32),  # type: ignore[valid-type]
        new_residual: T.StridedTensor(  # type: ignore[valid-type]
            (rows, routes, hidden_dim), (route_stride, hidden_dim, 1), T.bfloat16
        ),
        d: T.Tensor[(splits, rows, outputs), T.float32],  # type: ignore[valid-type]
        sq: T.Tensor[(splits, rows), T.float32],  # type: ignore[valid-type]
    ):
        _body(
            x,
            residual,
            post_mix,
            comb_res_mix,
            fn,
            new_residual,
            d,
            sq,
            None,
            None,
            None,
        )

    return post_projection
