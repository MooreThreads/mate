"""Shared MegaMHC mix, combine and RMSNorm with optional fused FP8 output (K2).

Non-finite values (NaN/Inf) encode as canonical E4M3FN NaN (0x7F), with
UE8M0 code 254 (scale 2**127) for their G32 group.
"""

import functools
from typing import Optional, Tuple

import tilelang
import tilelang.language as T
import torch

from .pass_config import pre_norm_replicated_pass_configs
from .pre_norm_macros import (
    _MIX_THREADS,
    _NORMAL_THREADS,
    _combine_norm,
    _compute_mix,
    _copy_k1_partials,
)
from .utils import (
    SUPPORTED_HIDDEN_SIZES,
    needs_wide_indices,
    validate_fp8_outputs,
    view_fp8_as_uint32,
)


@functools.lru_cache(maxsize=None)
def _pre_norm_kernel(
    hidden_size: int,
    rms_eps: float,
    mhc_pre_eps: float,
    mhc_sinkhorn_eps: float,
    mhc_post_mult_value: float,
    sinkhorn_repeat: int,
    n_splits: int,
    write_pre_mix: bool,
    use_apply_pre: bool,
    *,
    wide_indices: bool = False,
    write_fp8: bool = False,
    residual_cache_policy: str = "cache_normal",
    target: tuple[tuple[str, str], ...],
):
    if hidden_size not in SUPPORTED_HIDDEN_SIZES:
        raise ValueError("single-token grouped kernel supports H3072/H4096/H5120")
    if n_splits <= 0 or n_splits % 4:
        raise ValueError("K2 split count must be a positive multiple of 4")
    num_tokens = T.dynamic("num_tokens")
    # H is dynamic in the tensor ABI; hidden_size selects shared capacity and
    # the unrolled schedule. The wrapper validates H before selecting it.
    hidden_dim = T.dynamic("hidden", "int64" if wide_indices else "int32")
    h_stride = hidden_dim
    r_stride = 4 * hidden_dim
    sf_stride = T.dynamic("sf_stride", "int64")
    mhc_mult = 4
    mhc_mult3 = 24
    normal_warps = _NORMAL_THREADS // 32
    cta_threads = _MIX_THREADS + _NORMAL_THREADS
    copy_threads = min(cta_threads, n_splits * mhc_mult3)
    copy_rounds = (n_splits * mhc_mult3 + copy_threads - 1) // copy_threads
    padded_splits = (copy_rounds * copy_threads + mhc_mult3 - 1) // mhc_mult3
    coeff_mul_shape = ((padded_splits + 3) // 4, mhc_mult3, 4)
    sq_copy_rounds = (n_splits + copy_threads - 1) // copy_threads
    coeff_sq_rows = sq_copy_rounds * copy_threads

    @T.macro
    def body(
        gemm_out_mul,
        gemm_out_sqrsum,
        mhc_scale,
        mhc_base,
        residual,
        norm_weight,
        pre_mix,
        apply_pre,
        post_mix,
        comb_mix,
        layer_input,
        fp8_output,
        sf_output,
        norm_eps_value,
        norm_scale_value,
    ):
        # warp0: reduce + Pre/Post + Sinkhorn; remaining warps: Normal.
        with T.Kernel(num_tokens, threads=cta_threads) as pid:
            # Dispatch selects the exact shared-memory capacity for this H.
            # Preserve that fact for TME layout inference and vector loads.
            T.assume(hidden_dim == hidden_size)
            tid = T.get_thread_binding()
            lane = T.get_lane_idx()
            warp = T.get_warp_idx()
            is_normal = tid >= _MIX_THREADS
            normal_warp = warp - 1

            coeff_mul_s = T.alloc_shared(coeff_mul_shape, T.float32)
            # Linear views share storage; reduction keeps [S/4, 24, 4].
            coeff_mul_flat = T.reshape(
                coeff_mul_s, (coeff_mul_shape[0] * mhc_mult3 * 4,)
            )
            gemm_mul_flat = T.reshape(
                gemm_out_mul, (n_splits * num_tokens * mhc_mult3,)
            )
            coeff_sq_s = T.alloc_shared((coeff_sq_rows,), T.float32)
            pre_coeffs = T.alloc_shared((mhc_mult,), T.float32)
            apply_coeffs = T.alloc_shared((mhc_mult,), T.float32)
            warp_partial = T.alloc_shared((normal_warps,), T.float32)
            inv_rms = T.alloc_shared((normal_warps,), T.float32)
            # The residual producer warp rejoins Normal after issuing its TME.
            bar_res = T.alloc_barrier([_MIX_THREADS])
            residual_s = T.alloc_shared((mhc_mult, hidden_size), T.bfloat16)
            if tid >= _MIX_THREADS and tid < 2 * _MIX_THREADS:
                T.tma_copy(
                    residual[pid, 0:mhc_mult, 0:hidden_size],
                    residual_s[:, :],
                    barrier=bar_res,
                    inner_cache_policy=residual_cache_policy,
                    outer_cache_policy=residual_cache_policy,
                    leader_scope_threads=_MIX_THREADS,
                )
                T.barrier_arrive(bar_res)

            bar_pre_ready = T.alloc_barrier([_MIX_THREADS])
            bar_norm_partial = T.alloc_barrier([_NORMAL_THREADS])

            # Capture the old Pre before Mix can write new_prev_mix. This also
            # preserves in-place old/new Pre usage without a read/write race.
            # Stage through a scalar register instead of a direct global->shared
            # assignment so TileLang does not lower it into a divergent
            # cp_async_gs/commit/wait inside tid < 4, which can emit an
            # unfenced LSU.LDLMS on older MTCC (e.g. 5.1.0) and deadlock with
            # the subsequent _copy_k1_partials LDLMS group.
            if use_apply_pre and tid < mhc_mult:
                apply_val = T.alloc_var(T.float32, apply_pre[pid, tid])
                apply_coeffs[tid] = apply_val

            _copy_k1_partials(
                tid,
                pid,
                num_tokens,
                gemm_mul_flat,
                coeff_mul_flat,
                gemm_out_sqrsum,
                coeff_sq_s,
                None,
                None,
                n_splits=n_splits,
                copy_threads=copy_threads,
                copy_rounds=copy_rounds,
                sq_copy_rounds=sq_copy_rounds,
                copy_z_sq=False,
            )
            T.sync_threads()

            if warp == 0:
                _compute_mix(
                    lane,
                    coeff_mul_s,
                    coeff_sq_s,
                    pre_mix,
                    post_mix,
                    comb_mix,
                    pre_coeffs,
                    bar_pre_ready,
                    pid,
                    mhc_scale,
                    mhc_base,
                    n_splits=n_splits,
                    mhc_mult=mhc_mult,
                    mhc_mult3=mhc_mult3,
                    hidden_size=hidden_size,
                    rms_eps=rms_eps,
                    mhc_pre_eps=mhc_pre_eps,
                    mhc_post_mult_value=mhc_post_mult_value,
                    mhc_sinkhorn_eps=mhc_sinkhorn_eps,
                    sinkhorn_repeat=sinkhorn_repeat,
                    write_pre_mix=write_pre_mix,
                    disable_unroll=False,
                )

            if is_normal:
                if not use_apply_pre:
                    T.barrier_wait(bar_pre_ready, 0)
                T.barrier_wait(bar_res, 0)
                _combine_norm(
                    lane,
                    normal_warp,
                    pid,
                    residual_s,
                    norm_weight,
                    pre_coeffs,
                    apply_coeffs,
                    warp_partial,
                    inv_rms,
                    bar_norm_partial,
                    layer_input,
                    fp8_output,
                    sf_output,
                    norm_eps_value,
                    norm_scale_value,
                    hidden_size=hidden_size,
                    mhc_mult=mhc_mult,
                    normal_warps=normal_warps,
                    use_apply_pre=use_apply_pre,
                    route_unroll_factor=None,
                    write_fp8=write_fp8,
                )

    if write_fp8:

        @tilelang.jit(
            target=dict(target),
            pass_configs=pre_norm_replicated_pass_configs(shifted=use_apply_pre),
        )
        def pre_norm_fp8(
            gemm_out_mul: T.Tensor[(n_splits, num_tokens, mhc_mult3), T.float32],
            gemm_out_sqrsum: T.Tensor[(n_splits, num_tokens), T.float32],
            mhc_scale: T.Tensor[(3,), T.float32],
            mhc_base: T.Tensor[(mhc_mult3,), T.float32],
            residual: T.StridedTensor[
                (num_tokens, mhc_mult, hidden_dim), (r_stride, h_stride, 1), T.bfloat16
            ],
            norm_weight: T.Tensor[(hidden_dim,), T.bfloat16],
            pre_mix: T.Tensor[(num_tokens, mhc_mult), T.float32],
            apply_pre: T.Tensor[(num_tokens, mhc_mult), T.float32],
            post_mix: T.Tensor[(num_tokens, mhc_mult), T.float32],
            comb_mix: T.Tensor[(num_tokens, mhc_mult * mhc_mult), T.float32],
            layer_input: T.StridedTensor[
                (num_tokens, hidden_dim), (h_stride, 1), T.bfloat16
            ],
            fp8_output: T.StridedTensor[
                (num_tokens, hidden_dim // 4), (h_stride // 4, 1), T.uint32
            ],
            sf_output: T.StridedTensor[
                (num_tokens, hidden_dim // 128), (1, sf_stride), T.int32
            ],
            norm_eps_value: T.float32,
            norm_scale_value: T.float32,
        ) -> None:
            body(
                gemm_out_mul,
                gemm_out_sqrsum,
                mhc_scale,
                mhc_base,
                residual,
                norm_weight,
                pre_mix,
                apply_pre,
                post_mix,
                comb_mix,
                layer_input,
                fp8_output,
                sf_output,
                norm_eps_value,
                norm_scale_value,
            )

        return pre_norm_fp8

    @tilelang.jit(
        target=dict(target),
        pass_configs=pre_norm_replicated_pass_configs(shifted=use_apply_pre),
    )
    def pre_norm(
        gemm_out_mul: T.Tensor[(n_splits, num_tokens, mhc_mult3), T.float32],
        gemm_out_sqrsum: T.Tensor[(n_splits, num_tokens), T.float32],
        mhc_scale: T.Tensor[(3,), T.float32],
        mhc_base: T.Tensor[(mhc_mult3,), T.float32],
        residual: T.StridedTensor[
            (num_tokens, mhc_mult, hidden_dim), (r_stride, h_stride, 1), T.bfloat16
        ],
        norm_weight: T.Tensor[(hidden_dim,), T.bfloat16],
        pre_mix: T.Tensor[(num_tokens, mhc_mult), T.float32],
        apply_pre: T.Tensor[(num_tokens, mhc_mult), T.float32],
        post_mix: T.Tensor[(num_tokens, mhc_mult), T.float32],
        comb_mix: T.Tensor[(num_tokens, mhc_mult * mhc_mult), T.float32],
        layer_input: T.StridedTensor[
            (num_tokens, hidden_dim), (h_stride, 1), T.bfloat16
        ],
        norm_eps_value: T.float32,
        norm_scale_value: T.float32,
    ) -> None:
        body(
            gemm_out_mul,
            gemm_out_sqrsum,
            mhc_scale,
            mhc_base,
            residual,
            norm_weight,
            pre_mix,
            apply_pre,
            post_mix,
            comb_mix,
            layer_input,
            None,
            None,
            norm_eps_value,
            norm_scale_value,
        )

    return pre_norm


def _validate_pre_norm_inputs(
    gemm_out_mul: torch.Tensor,
    gemm_out_sqrsum: torch.Tensor,
    residual: torch.Tensor,
    mhc_scale: torch.Tensor,
    mhc_base: torch.Tensor,
) -> Tuple[int, int, int, int]:
    if gemm_out_mul.dtype != torch.float32 or gemm_out_sqrsum.dtype != torch.float32:
        raise ValueError("GEMM partials must be float32")
    if residual.dtype != torch.bfloat16:
        raise ValueError("residual must be bfloat16")
    if mhc_scale.dtype != torch.float32 or mhc_base.dtype != torch.float32:
        raise ValueError("mix parameters must be float32")
    if not all(
        t.is_contiguous()
        for t in (gemm_out_mul, gemm_out_sqrsum, residual, mhc_scale, mhc_base)
    ):
        raise ValueError("all K2 inputs must be contiguous")
    if residual.dim() != 3:
        raise ValueError("residual must be [M, 4, H]")
    if gemm_out_mul.dim() != 3 or gemm_out_sqrsum.dim() != 2:
        raise ValueError("GEMM partials must be [S, M, 24] and [S, M]")
    splits, rows, channels = gemm_out_mul.shape
    if splits <= 0 or splits % 4:
        raise ValueError("K2 split count must be a positive multiple of 4")
    routes, hidden = residual.shape[1], residual.shape[2]
    if routes != 4:
        raise ValueError("K2 requires mhc_mult=4")
    if residual.shape[0] != rows or channels != routes * (routes + 2):
        raise ValueError("incompatible K2 tensor shapes")
    if gemm_out_sqrsum.shape != (splits, rows):
        raise ValueError("Sq shape mismatch")
    if mhc_scale.shape != (3,) or mhc_base.shape != (channels,):
        raise ValueError("mix parameter shape mismatch")
    return splits, rows, routes, hidden


def launch_pre_norm(
    gemm_out_mul: torch.Tensor,
    gemm_out_sqrsum: torch.Tensor,
    mhc_scale: torch.Tensor,
    mhc_base: torch.Tensor,
    residual: torch.Tensor,
    norm_weight: torch.Tensor,
    pre_mix: Optional[torch.Tensor],
    post_mix: torch.Tensor,
    comb_mix: torch.Tensor,
    layer_input: torch.Tensor,
    *,
    apply_pre: Optional[torch.Tensor] = None,
    y_fp8: Optional[torch.Tensor] = None,
    y_gemm_sf: Optional[torch.Tensor] = None,
    rms_eps: float,
    mhc_pre_eps: float,
    mhc_sinkhorn_eps: float,
    mhc_post_mult_value: float,
    sinkhorn_repeat: int,
    norm_eps: float,
    norm_scale: float = 1.0,
    write_pre_mix: bool = True,
    compile_only: bool = False,
    target: dict[str, str],
    residual_cache_policy: str = "cache_normal",
    validate: bool = True,
) -> None:
    """Validate and launch the TME-backed K2 consumer with either Pre source."""
    use_apply_pre = apply_pre is not None
    write_fp8 = y_fp8 is not None
    if validate:
        if write_fp8 != (y_gemm_sf is not None):
            raise ValueError("y_fp8 and y_gemm_sf must be supplied together")
        splits, rows, routes, hidden = _validate_pre_norm_inputs(
            gemm_out_mul, gemm_out_sqrsum, residual, mhc_scale, mhc_base
        )
        if pre_mix is None:
            pre_mix = torch.empty(
                (rows, routes), device=residual.device, dtype=torch.float32
            )
        expected = {
            "norm_weight": (norm_weight, (hidden,), torch.bfloat16),
            "pre_mix": (pre_mix, (rows, routes), torch.float32),
            "post_mix": (post_mix, (rows, routes), torch.float32),
            "comb_mix": (comb_mix, (rows, routes * routes), torch.float32),
            "layer_input": (layer_input, (rows, hidden), torch.bfloat16),
        }
        if apply_pre is not None:
            expected["apply_pre"] = (apply_pre, (rows, routes), torch.float32)
        else:
            # Unused kernel argument: reuse the workspace instead of allocating it.
            apply_pre = pre_mix
        for name, (tensor, shape, dtype) in expected.items():
            if tuple(tensor.shape) != shape or tensor.dtype != dtype:
                raise ValueError(f"{name} shape/dtype mismatch")
            if not tensor.is_contiguous() or tensor.device != residual.device:
                raise ValueError(f"{name} must be contiguous on residual device")

        if y_fp8 is not None:
            assert y_gemm_sf is not None
            validate_fp8_outputs(y_fp8, y_gemm_sf, rows, hidden, residual.device)
        if sinkhorn_repeat <= 0:
            raise ValueError("sinkhorn_repeat must be positive")
    else:
        splits, rows, _ = gemm_out_mul.shape
        hidden = residual.shape[2]
        if pre_mix is None:
            pre_mix = torch.empty(
                (rows, 4), device=residual.device, dtype=torch.float32
            )
        if apply_pre is None:
            apply_pre = pre_mix

    wide_indices = needs_wide_indices(rows, hidden)
    target_key = tuple(sorted(target.items()))
    kernel = _pre_norm_kernel(
        hidden,
        float(rms_eps),
        float(mhc_pre_eps),
        float(mhc_sinkhorn_eps),
        float(mhc_post_mult_value),
        int(sinkhorn_repeat),
        n_splits=splits,
        write_pre_mix=bool(write_pre_mix),
        use_apply_pre=use_apply_pre,
        wide_indices=wide_indices,
        write_fp8=write_fp8,
        residual_cache_policy=residual_cache_policy,
        target=target_key,
    )
    args: Tuple[object, ...] = (
        gemm_out_mul,
        gemm_out_sqrsum,
        mhc_scale,
        mhc_base,
        residual,
        norm_weight,
        pre_mix,
        apply_pre,
        post_mix,
        comb_mix,
        layer_input,
        float(norm_eps),
        float(norm_scale),
    )
    if write_fp8:
        assert y_fp8 is not None
        args = (*args[:-2], view_fp8_as_uint32(y_fp8), y_gemm_sf, *args[-2:])
    if compile_only:
        kernel.compile(*args)
    else:
        kernel(*args)


__all__ = ["launch_pre_norm"]
