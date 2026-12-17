"""Shifted-z K2 consumers (1-token and 4-token coalesced-SF batched FP8)."""

import functools
from typing import Optional, Tuple

import tilelang
import tilelang.language as T
import torch

from .pass_config import pre_norm_replicated_pass_configs
from .pre_norm_macros import (
    _LOG2E,
    _MIX_THREADS,
    _NORMAL_THREADS,
    _compute_mix,
    _compute_mix_direct,
    _copy_k1_partials,
    _quantize_g32_vec4,
    _shifted_z_norm,
    _sinkhorn_and_store,
)
from .utils import (
    SUPPORTED_HIDDEN_SIZES,
    needs_wide_indices,
    validate_fp8_outputs,
    view_fp8_as_uint32,
)


@functools.lru_cache(maxsize=None)
def _shifted_z_pre_norm_kernel(
    hidden_size: int,
    rms_eps: float,
    mhc_pre_eps: float,
    mhc_sinkhorn_eps: float,
    mhc_post_mult_value: float,
    sinkhorn_repeat: int,
    n_splits: int,
    write_pre_mix: bool,
    *,
    wide_indices: bool = False,
    target: tuple[tuple[str, str], ...],
):
    """Low-SMEM BF16 K2 consumer for shifted mode when K1 emits z_bf16 and z_sq."""
    if hidden_size not in SUPPORTED_HIDDEN_SIZES:
        raise ValueError("shifted_z K2 supports H3072/H4096/H5120")
    if n_splits <= 0 or n_splits % 4:
        raise ValueError("K2 split count must be a positive multiple of 4")
    num_tokens = T.dynamic("num_tokens")
    hidden_dim = T.dynamic("hidden", "int64" if wide_indices else "int32")
    h_stride = hidden_dim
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
        z_input,
        z_sq_part,
        mhc_scale,
        mhc_base,
        norm_weight,
        pre_mix,
        post_mix,
        comb_mix,
        layer_input,
        norm_eps_value,
        norm_scale_value,
    ):
        with T.Kernel(num_tokens, threads=cta_threads) as pid:
            T.assume(hidden_dim == hidden_size)
            tid = T.get_thread_binding()
            lane = T.get_lane_idx()
            warp = T.get_warp_idx()
            is_normal = tid >= _MIX_THREADS
            normal_warp = warp - 1

            coeff_mul_s = T.alloc_shared(coeff_mul_shape, T.float32)
            coeff_mul_flat = T.reshape(
                coeff_mul_s, (coeff_mul_shape[0] * mhc_mult3 * 4,)
            )
            gemm_mul_flat = T.reshape(
                gemm_out_mul, (n_splits * num_tokens * mhc_mult3,)
            )
            coeff_sq_s = T.alloc_shared((coeff_sq_rows,), T.float32)
            z_sq_s = T.alloc_shared((coeff_sq_rows,), T.float32)
            pre_coeffs = T.alloc_shared((mhc_mult,), T.float32)
            bar_pre_ready = T.alloc_barrier([_MIX_THREADS])

            _copy_k1_partials(
                tid,
                pid,
                num_tokens,
                gemm_mul_flat,
                coeff_mul_flat,
                gemm_out_sqrsum,
                coeff_sq_s,
                z_sq_part,
                z_sq_s,
                n_splits=n_splits,
                copy_threads=copy_threads,
                copy_rounds=copy_rounds,
                sq_copy_rounds=sq_copy_rounds,
                copy_z_sq=True,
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
                _shifted_z_norm(
                    lane,
                    normal_warp,
                    pid,
                    z_input,
                    z_sq_s,
                    norm_weight,
                    layer_input,
                    norm_eps_value,
                    norm_scale_value,
                    hidden_size=hidden_size,
                    n_splits=n_splits,
                    normal_warps=normal_warps,
                )

    @tilelang.jit(
        target=dict(target),
        pass_configs=pre_norm_replicated_pass_configs(shifted=True),
    )
    def pre_norm_shifted_z(
        gemm_out_mul: T.Tensor[(n_splits, num_tokens, mhc_mult3), T.float32],
        gemm_out_sqrsum: T.Tensor[(n_splits, num_tokens), T.float32],
        z_input: T.StridedTensor[(num_tokens, hidden_dim), (h_stride, 1), T.bfloat16],
        z_sq_part: T.Tensor[(n_splits, num_tokens), T.float32],
        mhc_scale: T.Tensor[(3,), T.float32],
        mhc_base: T.Tensor[(mhc_mult3,), T.float32],
        norm_weight: T.Tensor[(hidden_dim,), T.bfloat16],
        pre_mix: T.Tensor[(num_tokens, mhc_mult), T.float32],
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
            z_input,
            z_sq_part,
            mhc_scale,
            mhc_base,
            norm_weight,
            pre_mix,
            post_mix,
            comb_mix,
            layer_input,
            norm_eps_value,
            norm_scale_value,
        )

    return pre_norm_shifted_z


@functools.lru_cache(maxsize=None)
def _shifted_z_fp8_batched_kernel(
    hidden_size: int,
    rms_eps: float,
    mhc_pre_eps: float,
    mhc_sinkhorn_eps: float,
    mhc_post_mult_value: float,
    sinkhorn_repeat: int,
    n_splits: int,
    write_pre_mix: bool,
    *,
    wide_indices: bool = False,
    target: tuple[tuple[str, str], ...],
):
    """4-token-per-CTA shifted_z FP8 K2 coalescing column-major sf_output writes."""
    if hidden_size not in SUPPORTED_HIDDEN_SIZES:
        raise ValueError("batched shifted_z FP8 K2 supports H3072/H4096/H5120")
    num_tokens = T.dynamic("num_tokens")
    hidden_dim = T.dynamic("hidden", "int64" if wide_indices else "int32")
    h_stride = hidden_dim
    sf_stride = T.dynamic("sf_stride", "int64")
    mhc_mult = 4
    mhc_mult3 = 24
    tokens_per_cta = 4
    norm_warps = 8
    threads = (tokens_per_cta + norm_warps) * 32
    packs = hidden_size // 128
    pack_rounds = packs // norm_warps

    @tilelang.jit(
        target=dict(target),
        pass_configs=pre_norm_replicated_pass_configs(shifted=True),
    )
    def pre_norm_shifted_z_fp8_batched(
        gemm_out_mul: T.Tensor[(n_splits, num_tokens, mhc_mult3), T.float32],
        gemm_out_sqrsum: T.Tensor[(n_splits, num_tokens), T.float32],
        z_input: T.StridedTensor[(num_tokens, hidden_dim), (h_stride, 1), T.bfloat16],
        z_sq_part: T.Tensor[(n_splits, num_tokens), T.float32],
        mhc_scale: T.Tensor[(3,), T.float32],
        mhc_base: T.Tensor[(mhc_mult3,), T.float32],
        norm_weight: T.Tensor[(hidden_dim,), T.bfloat16],
        pre_mix: T.Tensor[(num_tokens, mhc_mult), T.float32],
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
        with T.Kernel(T.ceildiv(num_tokens, tokens_per_cta), threads=threads) as blk:
            T.assume(hidden_dim == hidden_size)
            tid = T.get_thread_binding()
            lane = T.get_lane_idx()
            warp = T.get_warp_idx()

            z_sq_s = T.alloc_shared((tokens_per_cta, n_splits), T.float32)
            sf_s = T.alloc_shared((packs, tokens_per_cta), T.int32)
            inv_rms_s = T.alloc_shared((tokens_per_cta,), T.float32)

            total_zsq = tokens_per_cta * n_splits
            if tid < total_zsq:
                zsq_slot = tid // n_splits
                zsq_split = tid % n_splits
                zsq_token = T.min(blk * tokens_per_cta + zsq_slot, num_tokens - 1)
                z_sq_s[zsq_slot, zsq_split] = z_sq_part[zsq_split, zsq_token]
            T.sync_threads()

            if warp < tokens_per_cta:
                z_part = T.alloc_var(T.float32, 0.0)
                for split_base in T.serial(T.ceildiv(n_splits, 32)):
                    split_idx = split_base * 32 + lane
                    z_part += T.if_then_else(
                        split_idx < n_splits, z_sq_s[warp, split_idx], 0.0
                    )
                z_tot = T.warp_reduce_sum(z_part)
                if lane == 0:
                    inv_rms_s[warp] = (
                        T.ieee_frsqrt(
                            z_tot * T.ieee_frcp(T.cast(hidden_size, T.float32))
                            + norm_eps_value
                        )
                        * norm_scale_value
                    )
            T.sync_threads()

            if warp < tokens_per_cta:
                mix_token = blk * tokens_per_cta + warp
                if mix_token < num_tokens:
                    d_val = T.alloc_var(T.float32, 0.0)
                    if lane < mhc_mult3:
                        for mix_split in T.serial(n_splits):
                            d_val += gemm_out_mul[mix_split, mix_token, lane]
                    sq_part = T.alloc_var(T.float32, 0.0)
                    for split_base in T.serial(T.ceildiv(n_splits, 32)):
                        sq_split = split_base * 32 + lane
                        if sq_split < n_splits:
                            sq_part += gemm_out_sqrsum[sq_split, mix_token]
                    sq_tot = T.warp_reduce_sum(sq_part)
                    rms = T.ieee_frsqrt(
                        sq_tot * T.ieee_frcp(T.cast(mhc_mult * hidden_size, T.float32))
                        + rms_eps
                    )
                    affine = T.alloc_var(T.float32, 0.0)
                    if lane < mhc_mult3:
                        lane_u = T.cast(lane, T.uint32) & T.uint32(31)
                        scale_idx = T.min(lane_u >> T.uint32(2), T.uint32(2))
                        affine = d_val * rms * mhc_scale[scale_idx] + mhc_base[lane_u]

                    public_mix_value = T.alloc_var(T.float32, 0.0)
                    if lane < 2 * mhc_mult:
                        public_mix_value = T.ieee_frcp(1.0 + T.exp2(-affine * _LOG2E))
                        if lane < mhc_mult:
                            public_mix_value += mhc_pre_eps

                    _sinkhorn_and_store(
                        lane,
                        affine,
                        public_mix_value,
                        pre_mix,
                        post_mix,
                        comb_mix,
                        mix_token,
                        mhc_mult=mhc_mult,
                        mhc_post_mult_value=mhc_post_mult_value,
                        mhc_sinkhorn_eps=mhc_sinkhorn_eps,
                        sinkhorn_repeat=sinkhorn_repeat,
                        write_pre_mix=write_pre_mix,
                    )
            else:
                norm_warp_idx = warp - tokens_per_cta
                vec = T.Ramp(0, 1, 4)
                for pack_round in T.serial(pack_rounds):
                    pack_idx = norm_warp_idx + pack_round * norm_warps
                    hidden_base = pack_idx * 128 + lane * 4
                    weight = T.alloc_local((4,), T.float32)
                    weight[vec] = T.cast(norm_weight[hidden_base + vec], T.float32x4)
                    for slot in T.unroll(tokens_per_cta):
                        norm_token = blk * tokens_per_cta + slot
                        if norm_token < num_tokens:
                            inv_rms = inv_rms_s[slot]
                            rounded = T.cast(
                                z_input[norm_token, hidden_base + vec], T.float32x4
                            )
                            output = rounded * T.Broadcast(inv_rms, 4) * weight[vec]
                            _quantize_g32_vec4(
                                lane,
                                output,
                                layer_input,
                                fp8_output,
                                norm_token,
                                hidden_base,
                                sf_s,
                                pack_idx,
                                slot,
                            )

            T.sync_threads()
            total_sf = packs * tokens_per_cta
            if tid < total_sf:
                sf_pack = tid // tokens_per_cta
                sf_slot = tid % tokens_per_cta
                sf_token = blk * tokens_per_cta + sf_slot
                if sf_token < num_tokens:
                    sf_output[sf_token, sf_pack] = sf_s[sf_pack, sf_slot]

    return pre_norm_shifted_z_fp8_batched


@functools.lru_cache(maxsize=None)
def _shifted_z_pre_norm_compact_kernel(
    hidden_size: int,
    rms_eps: float,
    mhc_pre_eps: float,
    mhc_sinkhorn_eps: float,
    mhc_post_mult_value: float,
    sinkhorn_repeat: int,
    n_splits: int,
    write_pre_mix: bool,
    *,
    wide_indices: bool = False,
    target: tuple[tuple[str, str], ...],
):
    """Zero-SMEM, zero-barrier compact 4-round BF16 shifted-z K2.

    Uses ``normal_warps = hidden_size // 1024`` (3/4/5 warps) + 1 Mix warp
    (128/160/192 threads) with 16-byte (8-BF16) vector loads/stores so 2x more
    CTAs and Mix/Sinkhorn warps run concurrently per MP.
    """
    if hidden_size not in SUPPORTED_HIDDEN_SIZES:
        raise ValueError("compact shifted_z K2 supports H3072/H4096/H5120")
    if n_splits <= 0 or n_splits > 32:
        raise ValueError("compact shifted_z K2 requires 1 <= n_splits <= 32")
    num_tokens = T.dynamic("num_tokens")
    hidden_dim = T.dynamic("hidden", "int64" if wide_indices else "int32")
    h_stride = hidden_dim
    mhc_mult = 4
    mhc_mult3 = 24
    normal_warps = hidden_size // 1024
    cta_threads = (normal_warps + 1) * 32
    pack_size = 256
    pack_rounds = hidden_size // (pack_size * normal_warps)

    @T.macro
    def _body(
        gemm_out_mul,
        gemm_out_sqrsum,
        z_input,
        z_sq_part,
        mhc_scale,
        mhc_base,
        norm_weight,
        pre_mix,
        post_mix,
        comb_mix,
        layer_input,
        norm_eps_value,
        norm_scale_value,
    ):
        with T.Kernel(num_tokens, threads=cta_threads) as pid:
            T.assume(hidden_dim == hidden_size)
            lane = T.get_lane_idx()
            warp = T.get_warp_idx()

            if warp == 0:
                _compute_mix_direct(
                    lane,
                    gemm_out_mul,
                    gemm_out_sqrsum,
                    pre_mix,
                    post_mix,
                    comb_mix,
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
                )
            else:
                normal_warp = warp - 1
                z_part = T.alloc_var(T.float32, 0.0)
                if lane < n_splits:
                    z_part = z_sq_part[lane, pid]
                z_total = T.alloc_var(T.float32, T.warp_reduce_sum(z_part))
                inv_rms = T.alloc_var(
                    T.float32,
                    T.ieee_frsqrt(
                        z_total * T.ieee_frcp(T.cast(hidden_size, T.float32))
                        + norm_eps_value
                    )
                    * norm_scale_value,
                )
                vec8 = T.Ramp(0, 1, 8)
                for r in T.unroll(pack_rounds):
                    pack_idx = normal_warp + r * normal_warps
                    h_base = pack_idx * pack_size + lane * 8
                    zv = T.alloc_local((8,), T.bfloat16)
                    wv = T.alloc_local((8,), T.bfloat16)
                    outv = T.alloc_local((8,), T.bfloat16)
                    zv[vec8] = z_input[pid, h_base + vec8]
                    wv[vec8] = norm_weight[h_base + vec8]
                    for k in T.unroll(8):
                        outv[k] = T.cast(
                            T.cast(zv[k], T.float32)
                            * inv_rms
                            * T.cast(wv[k], T.float32),
                            T.bfloat16,
                        )
                    layer_input[pid, h_base + vec8] = outv[vec8]

    @tilelang.jit(
        target=dict(target),
        pass_configs=pre_norm_replicated_pass_configs(shifted=True),
    )
    def pre_norm_shifted_z_compact(
        gemm_out_mul: T.Tensor[(n_splits, num_tokens, mhc_mult3), T.float32],
        gemm_out_sqrsum: T.Tensor[(n_splits, num_tokens), T.float32],
        z_input: T.StridedTensor[(num_tokens, hidden_dim), (h_stride, 1), T.bfloat16],
        z_sq_part: T.Tensor[(n_splits, num_tokens), T.float32],
        mhc_scale: T.Tensor[(3,), T.float32],
        mhc_base: T.Tensor[(mhc_mult3,), T.float32],
        norm_weight: T.Tensor[(hidden_dim,), T.bfloat16],
        pre_mix: T.Tensor[(num_tokens, mhc_mult), T.float32],
        post_mix: T.Tensor[(num_tokens, mhc_mult), T.float32],
        comb_mix: T.Tensor[(num_tokens, mhc_mult * mhc_mult), T.float32],
        layer_input: T.StridedTensor[
            (num_tokens, hidden_dim), (h_stride, 1), T.bfloat16
        ],
        norm_eps_value: T.float32,
        norm_scale_value: T.float32,
    ) -> None:
        _body(
            gemm_out_mul,
            gemm_out_sqrsum,
            z_input,
            z_sq_part,
            mhc_scale,
            mhc_base,
            norm_weight,
            pre_mix,
            post_mix,
            comb_mix,
            layer_input,
            norm_eps_value,
            norm_scale_value,
        )

    return pre_norm_shifted_z_compact


def launch_shifted_z_pre_norm(
    gemm_out_mul: torch.Tensor,
    gemm_out_sqrsum: torch.Tensor,
    z_input: torch.Tensor,
    z_sq_part: torch.Tensor,
    mhc_scale: torch.Tensor,
    mhc_base: torch.Tensor,
    norm_weight: torch.Tensor,
    pre_mix: torch.Tensor,
    post_mix: torch.Tensor,
    comb_mix: torch.Tensor,
    layer_input: torch.Tensor,
    *,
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
    use_compact: bool = False,
    compile_only: bool = False,
    target: dict[str, str],
    validate: bool = True,
) -> None:
    """Launch the zero-reread shifted-z K2 consumer (BF16 or fused BF16+FP8)."""
    write_fp8 = y_fp8 is not None
    splits, rows, _ = gemm_out_mul.shape
    hidden = z_input.shape[1]
    if validate:
        if write_fp8 != (y_gemm_sf is not None):
            raise ValueError("y_fp8 and y_gemm_sf must be supplied together")
        if sinkhorn_repeat <= 0:
            raise ValueError("sinkhorn_repeat must be positive")
        if write_fp8:
            assert y_fp8 is not None and y_gemm_sf is not None
            validate_fp8_outputs(y_fp8, y_gemm_sf, rows, hidden, z_input.device)
    wide_indices = needs_wide_indices(rows, hidden)
    target_key = tuple(sorted(target.items()))
    if use_compact and not write_fp8 and splits <= 32:
        kernel = _shifted_z_pre_norm_compact_kernel(
            hidden,
            float(rms_eps),
            float(mhc_pre_eps),
            float(mhc_sinkhorn_eps),
            float(mhc_post_mult_value),
            int(sinkhorn_repeat),
            n_splits=splits,
            write_pre_mix=bool(write_pre_mix),
            wide_indices=wide_indices,
            target=target_key,
        )
    elif write_fp8:
        kernel = _shifted_z_fp8_batched_kernel(
            hidden,
            float(rms_eps),
            float(mhc_pre_eps),
            float(mhc_sinkhorn_eps),
            float(mhc_post_mult_value),
            int(sinkhorn_repeat),
            n_splits=splits,
            write_pre_mix=bool(write_pre_mix),
            wide_indices=wide_indices,
            target=target_key,
        )
    else:
        kernel = _shifted_z_pre_norm_kernel(
            hidden,
            float(rms_eps),
            float(mhc_pre_eps),
            float(mhc_sinkhorn_eps),
            float(mhc_post_mult_value),
            int(sinkhorn_repeat),
            n_splits=splits,
            write_pre_mix=bool(write_pre_mix),
            wide_indices=wide_indices,
            target=target_key,
        )
    args: Tuple[object, ...] = (
        gemm_out_mul,
        gemm_out_sqrsum,
        z_input,
        z_sq_part,
        mhc_scale,
        mhc_base,
        norm_weight,
        pre_mix,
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
