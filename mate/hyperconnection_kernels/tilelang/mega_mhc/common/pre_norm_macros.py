"""Shared TileLang macros for MegaMHC K2 mix, Sinkhorn, RMSNorm, and FP8 epilogue."""

import tilelang.language as T

from .packed_math import fma4

_LOG2E = 1.4426950408889634
_MIX_THREADS = 32
_NORMAL_THREADS = 256


@T.macro
def _sinkhorn_and_store(
    lane,
    affine,
    public_mix_value,
    pre_mix,
    post_mix,
    comb_mix,
    token_idx,
    *,
    mhc_mult: int,
    mhc_post_mult_value: float,
    mhc_sinkhorn_eps: float,
    sinkhorn_repeat: int,
    write_pre_mix: bool,
):
    """Run 4x4 Sinkhorn on lanes 8..23 and store public Mix outputs."""
    cm = T.alloc_var(T.float32, affine)
    # Row lanes are consecutive. For Comb lanes 8..23, xor(4/24) joins
    # rows in the same order as xor(4/8) did for the old lanes 0..15.
    row_max = T.alloc_var(T.float32, T.max(cm, T.shfl_xor(cm, 1)))
    row_max = T.max(row_max, T.shfl_xor(row_max, 2))
    cm = T.exp2((cm - row_max) * _LOG2E)
    row_sum = T.alloc_var(T.float32, cm + T.shfl_xor(cm, 1))
    row_sum += T.shfl_xor(row_sum, 2)
    cm = cm * T.ieee_frcp(row_sum)
    cm += mhc_sinkhorn_eps
    # Keep the three column lanes independent until the final pairwise add.
    # This exposes shuffle latency hiding without changing the reduction.
    col_4 = T.alloc_var(T.float32, T.shfl_xor(cm, 4))
    col_24 = T.alloc_var(T.float32, T.shfl_xor(cm, 24))
    col_28 = T.alloc_var(T.float32, T.shfl_xor(cm, 28))
    col_sum = T.alloc_var(T.float32, (cm + col_4) + (col_24 + col_28))
    cm = cm * T.ieee_frcp(col_sum + mhc_sinkhorn_eps)
    for _ in T.unroll(sinkhorn_repeat - 1):
        row_sum = cm + T.shfl_xor(cm, 1)
        row_sum += T.shfl_xor(row_sum, 2)
        cm = cm * T.ieee_frcp(row_sum + mhc_sinkhorn_eps)
        col_4 = T.alloc_var(T.float32, T.shfl_xor(cm, 4))
        col_24 = T.alloc_var(T.float32, T.shfl_xor(cm, 24))
        col_28 = T.alloc_var(T.float32, T.shfl_xor(cm, 28))
        col_sum = T.alloc_var(T.float32, (cm + col_4) + (col_24 + col_28))
        cm = cm * T.ieee_frcp(col_sum + mhc_sinkhorn_eps)

    if lane < mhc_mult:
        if write_pre_mix:
            pre_mix[token_idx, lane] = public_mix_value
    elif lane < 2 * mhc_mult:
        post_mix[token_idx, lane - mhc_mult] = public_mix_value * mhc_post_mult_value

    # A single unsigned range check selects lanes 8..23 and rejects 0..7.
    comb_lane = lane - 2 * mhc_mult
    if T.cast(comb_lane, T.uint32) < mhc_mult * mhc_mult:
        comb_mix[token_idx, comb_lane] = cm


@T.macro
def _quantize_g32_vec4(
    lane,
    output_vec4,
    layer_input,
    fp8_output,
    token_idx,
    hidden_base,
    sf_buf,
    sf_idx0,
    sf_idx1,
):
    """Store BF16 output and emit packed E4M3FN + UE8M0 G32 scale factor.

    Non-finite values (NaN/Inf) encode as canonical E4M3FN NaN (0x7F), with
    UE8M0 code 254 (scale 2**127) for their G32 group.
    """
    vec = T.Ramp(0, 1, 4)
    norm_bf16 = T.alloc_local((4,), T.bfloat16)
    norm_bf16[vec] = T.cast(output_vec4, "bfloat16x4")
    layer_input[token_idx, hidden_base + vec] = norm_bf16[vec]
    quant_values = T.alloc_local((4,), T.float32)
    quant_values[vec] = T.cast(norm_bf16[vec], T.float32x4)

    maximum_bits = T.alloc_var(T.int32, 0)
    for v in T.unroll(4):
        maximum_bits = T.max(
            maximum_bits,
            T.cast(T.reinterpret(quant_values[v], T.uint32) & 0x7FFFFFFF, T.int32),
        )
    # Eight adjacent lanes own 8 * 4 = 32 values (one G32 group).
    maximum_bits = T.max(maximum_bits, T.shfl_xor(maximum_bits, 1))
    maximum_bits = T.max(maximum_bits, T.shfl_xor(maximum_bits, 2))
    maximum_bits = T.max(maximum_bits, T.shfl_xor(maximum_bits, 4))
    maximum_bits = T.max(maximum_bits, 0x38D1B717)  # FP32 1e-4.

    exponent = T.alloc_var(T.int32, 254)
    packed_fp8 = T.alloc_var(T.uint32, T.uint32(0))
    if maximum_bits < 0x7F800000:
        exponent = T.min(
            254,
            T.max(
                1,
                (maximum_bits >> 23)
                - 8
                + T.cast((maximum_bits & 0x7FFFFF) > 0x600000, T.int32),
            ),
        )
        inverse_bits = T.alloc_var(T.uint32, T.uint32(0x00400000))
        if exponent != 254:
            inverse_bits = T.cast((254 - exponent) << 23, T.uint32)
        inv_scale = T.reinterpret(inverse_bits, T.float32)
        scaled = T.alloc_local((4,), T.float32)
        scaled[vec] = quant_values[vec] * T.Broadcast(inv_scale, 4)
        b0 = T.cast(
            T.reinterpret(T.cast(scaled[0], T.float8_e4m3fn), T.uint8), T.uint32
        )
        b1 = T.cast(
            T.reinterpret(T.cast(scaled[1], T.float8_e4m3fn), T.uint8), T.uint32
        )
        b2 = T.cast(
            T.reinterpret(T.cast(scaled[2], T.float8_e4m3fn), T.uint8), T.uint32
        )
        b3 = T.cast(
            T.reinterpret(T.cast(scaled[3], T.float8_e4m3fn), T.uint8), T.uint32
        )
        packed_fp8 = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24)
    else:
        inv_nf = T.reinterpret(T.uint32(0x00400000), T.float32)
        for v in T.unroll(4):
            is_nonfinite = (
                T.reinterpret(quant_values[v], T.uint32) & 0x7F800000
            ) == 0x7F800000
            fp8_val = T.if_then_else(
                is_nonfinite,
                T.reinterpret(T.cast(0x7F, T.uint8), T.float8_e4m3fn),
                T.cast(quant_values[v] * inv_nf, T.float8_e4m3fn),
            )
            packed_fp8 = packed_fp8 | (
                T.cast(T.reinterpret(fp8_val, T.uint8), T.uint32) << (v * 8)
            )
    fp8_output[token_idx, hidden_base // 4] = packed_fp8
    # Group leaders are lanes 0, 8, 16, 24. Only lane 0 stores their packed word.
    code = T.alloc_var(T.uint32, T.cast(exponent, T.uint32))
    paired = T.alloc_var(T.uint32, code | (T.shfl_xor(code, 8) << 8))
    packed = paired | (T.shfl_xor(paired, 16) << 16)
    if lane == 0:
        sf_buf[sf_idx0, sf_idx1] = T.reinterpret(packed, T.int32)

@T.macro
def _copy_k1_partials(
    tid,
    pid,
    num_tokens,
    gemm_mul_flat,
    coeff_mul_flat,
    gemm_out_sqrsum,
    coeff_sq_s,
    z_sq_part,
    z_sq_s,
    *,
    n_splits: int,
    copy_threads: int,
    copy_rounds: int,
    sq_copy_rounds: int,
    copy_z_sq: bool = False,
):
    """Asynchronously copy transposed K1 projection partials and Sq into SMEM."""
    if tid < copy_threads:
        u = T.alloc_var(T.uint32, T.cast(tid, T.uint32))
        split0 = T.alloc_var(T.uint32, u // T.uint32(24))
        channel = T.alloc_var(T.uint32, u - split0 * T.uint32(24))
        dst0 = T.alloc_var(
            T.uint32,
            (split0 >> T.uint32(2)) * T.uint32(96)
            + (channel << T.uint32(2))
            + (split0 & T.uint32(3)),
        )
        rows_u = T.alloc_var(T.uint32, T.cast(num_tokens, T.uint32))
        src0 = T.alloc_var(
            T.uint32,
            (split0 * rows_u + T.cast(pid, T.uint32)) * T.uint32(24) + channel,
        )
        src_step = T.alloc_var(T.uint32, rows_u * T.uint32(copy_threads))
        src_offset = T.alloc_var(T.uint32, 0)
        for copy_round in T.unroll(copy_rounds):
            if (copy_round + 1) * copy_threads <= n_splits * 24:
                src_offset = src0 + T.uint32(copy_round) * src_step
            else:
                src_split = T.min(
                    split0 + T.uint32(copy_round * (copy_threads // 24)),
                    T.uint32(n_splits - 1),
                )
                src_offset = (src_split * rows_u + T.cast(pid, T.uint32)) * T.uint32(
                    24
                ) + channel
            T.ptx_cp_async(
                T.access_ptr(
                    coeff_mul_flat,
                    "w",
                    1,
                    offset=dst0 + T.uint32(copy_round * copy_threads),
                ),
                T.access_ptr(gemm_mul_flat, "r", 1, offset=src_offset),
                1,
            )
        if n_splits == 48:
            T.async_copy_commit_group(0)
            for sq_copy_round in T.unroll(sq_copy_rounds):
                dst_sq = sq_copy_round * copy_threads + tid
                if dst_sq < n_splits:
                    T.ptx_cp_async(
                        T.access_ptr(coeff_sq_s[dst_sq], "w", 1),
                        T.access_ptr(gemm_out_sqrsum[dst_sq, pid], "r", 1),
                        1,
                    )
                    if copy_z_sq:
                        T.ptx_cp_async(
                            T.access_ptr(z_sq_s[dst_sq], "w", 1),
                            T.access_ptr(z_sq_part[dst_sq, pid], "r", 1),
                            1,
                        )
                    T.async_copy_commit_group(1)
            T.async_copy_wait_group(0)
            T.async_copy_wait_group(1)
        else:
            for sq_copy_round in T.unroll(sq_copy_rounds):
                dst_sq = sq_copy_round * copy_threads + tid
                clamped = T.min(dst_sq, n_splits - 1)
                T.ptx_cp_async(
                    T.access_ptr(coeff_sq_s[dst_sq], "w", 1),
                    T.access_ptr(gemm_out_sqrsum[clamped, pid], "r", 1),
                    1,
                )
                if copy_z_sq:
                    T.ptx_cp_async(
                        T.access_ptr(z_sq_s[dst_sq], "w", 1),
                        T.access_ptr(z_sq_part[clamped, pid], "r", 1),
                        1,
                    )
            T.ptx_commit_group()
            T.ptx_wait_group(0)


@T.macro
def _compute_mix(
    lane,
    coeff_mul_shared,
    coeff_sq_shared,
    pre_mix,
    post_mix,
    comb_mix,
    pre_coeffs,
    bar_pre_ready,
    pid,
    mhc_scale,
    mhc_base,
    *,
    n_splits: int,
    mhc_mult: int,
    mhc_mult3: int,
    hidden_size: int,
    rms_eps: float,
    mhc_pre_eps: float,
    mhc_post_mult_value: float,
    mhc_sinkhorn_eps: float,
    sinkhorn_repeat: int,
    write_pre_mix: bool,
    disable_unroll: bool = False,
):
    """Reduce transposed shared-memory K1 coefficients and publish Mix outputs."""
    rms_part = T.alloc_var(T.float32, 0.0)
    for i_base in (
        T.unroll(T.ceildiv(n_splits, 32), unroll_factor=1)
        if disable_unroll
        else T.serial(T.ceildiv(n_splits, 32))
    ):
        i_split = i_base * 32 + lane
        rms_part += T.if_then_else(i_split < n_splits, coeff_sq_shared[i_split], 0.0)
    rms = T.alloc_var(T.float32, T.warp_reduce_sum(rms_part))
    rms = T.ieee_frsqrt(
        rms * T.ieee_frcp(T.cast(mhc_mult * hidden_size, T.float32)) + rms_eps
    )

    mix_value = T.alloc_var(T.float32, 0.0)
    affine = T.alloc_var(T.float32, 0.0)
    if lane < mhc_mult3:
        # Four adjacent splits form one aligned FP32 vector per channel.
        vec = T.Ramp(0, 1, 4)
        acc = T.alloc_local((4,), T.float32)
        acc[vec] = coeff_mul_shared[0, lane, vec]
        for i_base in (
            T.unroll(1, n_splits // 4, unroll_factor=1)
            if disable_unroll
            else T.serial(1, n_splits // 4)
        ):
            acc[vec] = acc[vec] + coeff_mul_shared[i_base, lane, vec]
        mix_value = ((acc[0] + acc[1]) + (acc[2] + acc[3])) * rms

        # Keep affine in the reduction branch so its loads can overlap the sum.
        # MHC4 maps Pre/Post/Comb lanes to scale[0/1/2].
        lane_u = T.cast(lane, T.uint32) & T.uint32(31)
        scale_idx = T.min(lane_u >> T.uint32(2), T.uint32(2))
        scale_value = T.alloc_var(T.float32, mhc_scale[scale_idx])
        base_value = T.alloc_var(T.float32, mhc_base[lane_u])
        affine = mix_value * scale_value + base_value

    public_mix_value = T.alloc_var(T.float32, 0.0)
    if lane < 2 * mhc_mult:
        # Retain the public Pre/Post values in registers until Sinkhorn ends.
        public_mix_value = T.ieee_frcp(1.0 + T.exp2(-affine * _LOG2E))
        if lane < mhc_mult:
            public_mix_value += mhc_pre_eps
            pre_coeffs[lane] = public_mix_value
    T.lma_wait()
    T.barrier_arrive(bar_pre_ready)
    T.sched_boundary()

    _sinkhorn_and_store(
        lane,
        affine,
        public_mix_value,
        pre_mix,
        post_mix,
        comb_mix,
        pid,
        mhc_mult=mhc_mult,
        mhc_post_mult_value=mhc_post_mult_value,
        mhc_sinkhorn_eps=mhc_sinkhorn_eps,
        sinkhorn_repeat=sinkhorn_repeat,
        write_pre_mix=write_pre_mix,
    )


@T.macro
def _compute_mix_direct(
    lane,
    gemm_out_mul,
    gemm_out_sqrsum,
    pre_mix,
    post_mix,
    comb_mix,
    pid,
    mhc_scale,
    mhc_base,
    *,
    n_splits: int,
    mhc_mult: int,
    mhc_mult3: int,
    hidden_size: int,
    rms_eps: float,
    mhc_pre_eps: float,
    mhc_post_mult_value: float,
    mhc_sinkhorn_eps: float,
    sinkhorn_repeat: int,
    write_pre_mix: bool,
):
    """Zero-SMEM single-warp Mix + Sinkhorn reduction for compact shifted-z K2."""
    rms_part = T.alloc_var(T.float32, 0.0)
    if lane < n_splits:
        rms_part = gemm_out_sqrsum[lane, pid]
    rms = T.alloc_var(T.float32, T.warp_reduce_sum(rms_part))
    rms = T.ieee_frsqrt(
        rms * T.ieee_frcp(T.cast(mhc_mult * hidden_size, T.float32)) + rms_eps
    )
    affine = T.alloc_var(T.float32, 0.0)
    if lane < mhc_mult3:
        acc_m = T.alloc_var(T.float32, 0.0)
        for s in T.unroll(n_splits):
            acc_m = acc_m + gemm_out_mul[s, pid, lane]
        mix_val = acc_m * rms
        lane_u = T.cast(lane, T.uint32) & T.uint32(31)
        scale_idx = T.min(lane_u >> T.uint32(2), T.uint32(2))
        affine = mix_val * mhc_scale[scale_idx] + mhc_base[lane_u]
    pub = T.alloc_var(T.float32, 0.0)
    if lane < 2 * mhc_mult:
        pub = T.ieee_frcp(1.0 + T.exp2(-affine * _LOG2E))
        if lane < mhc_mult:
            pub = pub + mhc_pre_eps
    _sinkhorn_and_store(
        lane,
        affine,
        pub,
        pre_mix,
        post_mix,
        comb_mix,
        pid,
        mhc_mult=mhc_mult,
        mhc_post_mult_value=mhc_post_mult_value,
        mhc_sinkhorn_eps=mhc_sinkhorn_eps,
        sinkhorn_repeat=sinkhorn_repeat,
        write_pre_mix=write_pre_mix,
    )


@T.macro
def _combine_norm(
    lane,
    warp,
    pid,
    residual_shared,
    norm_weight_global,
    pre_coeffs,
    apply_coeffs,
    warp_partial,
    inv_rms_shared,
    bar_norm_partial,
    layer_input,
    fp8_output,
    sf_output,
    norm_eps_value,
    norm_scale_value,
    *,
    hidden_size: int,
    mhc_mult: int,
    normal_warps: int,
    use_apply_pre: bool,
    write_fp8: bool = False,
    route_unroll_factor: int | None = None,
):
    normal_lane = T.alloc_var(T.int32, lane)
    normal_warp_id = T.alloc_var(T.int32, warp)
    T.call_extern("void", "__builtin_assume", (normal_lane >= 0) & (normal_lane < 32))
    T.call_extern(
        "void",
        "__builtin_assume",
        (normal_warp_id >= 0) & (normal_warp_id < normal_warps),
    )
    pack_size = 128
    warps_per_token = normal_warps
    pack_rounds = hidden_size // (pack_size * warps_per_token)
    # Retain the same BF16-rounded values that the public residual exposes.
    # RMSNorm must consume the combined residual after this precision boundary.
    retained = T.alloc_local((5, 4), T.float32)
    vec = T.Ramp(0, 1, 4)
    sq_vec = T.alloc_local((4,), T.float32)
    sq_vec[vec] = T.Broadcast(0.0, 4)

    for pack_round in T.serial(pack_rounds):
        pack_idx = normal_warp_id + pack_round * warps_per_token
        hidden_base = pack_idx * pack_size + normal_lane * 4
        acc = T.alloc_local((4,), T.float32)
        T.clear(acc)
        for route in T.unroll(mhc_mult, unroll_factor=route_unroll_factor):
            value = T.cast(residual_shared[route, hidden_base + vec], T.float32x4)
            # Use the supported V-V-V overload with an explicit scalar broadcast.
            # The compiler decides whether that broadcast uses scalar or BST MOV.
            pre = apply_coeffs[route] if use_apply_pre else pre_coeffs[route]
            acc[vec] = fma4(value, T.Broadcast(pre, 4), acc[vec])
        combined_bf16 = T.cast(acc[vec], "bfloat16x4")
        combined = T.cast(combined_bf16, T.float32x4)
        retained[pack_round, T.Ramp(0, 1, 4)] = combined
        sq_vec[vec] = fma4(combined, combined, sq_vec[vec])

    sq_local = sq_vec[0] + sq_vec[1] + sq_vec[2] + sq_vec[3]

    warp_sum = T.warp_reduce_sum(sq_local)
    if normal_lane == 0:
        warp_partial[normal_warp_id] = warp_sum
    T.barrier_arrive(bar_norm_partial)
    T.barrier_wait(bar_norm_partial, 0)

    # The first barrier makes every warp_partial visible. Each warp now
    # computes the same RMS independently, removing the second CTA barrier.
    total = T.alloc_var(T.float32, 0.0)
    if normal_lane == 0:
        for w in T.serial(warps_per_token):
            total += warp_partial[w]
        inv_rms_shared[normal_warp_id] = (
            T.ieee_frsqrt(
                total * T.ieee_frcp(T.cast(hidden_size, T.float32)) + norm_eps_value
            )
            * norm_scale_value
        )
    T.sync_warp()

    inv_rms = inv_rms_shared[normal_warp_id]
    for pack_round in T.serial(pack_rounds):
        pack_idx = normal_warp_id + pack_round * warps_per_token
        hidden_base = pack_idx * pack_size + normal_lane * 4
        rounded = T.cast(retained[pack_round, T.Ramp(0, 1, 4)], T.float32x4)
        weight = T.cast(norm_weight_global[hidden_base + T.Ramp(0, 1, 4)], T.float32x4)
        output = rounded * T.Broadcast(inv_rms, 4) * weight
        if write_fp8:
            _quantize_g32_vec4(
                normal_lane,
                output,
                layer_input,
                fp8_output,
                pid,
                hidden_base,
                sf_output,
                pid,
                pack_idx,
            )
        else:
            layer_input[pid, hidden_base + T.Ramp(0, 1, 4)] = T.cast(
                output, "bfloat16x4"
            )

@T.macro
def _shifted_z_norm(
    lane,
    warp,
    pid,
    z_input,
    z_sq_shared,
    norm_weight_global,
    layer_input,
    norm_eps_value,
    norm_scale_value,
    *,
    hidden_size: int,
    n_splits: int,
    normal_warps: int,
):
    """Consume K1-produced BF16 z and partial z_sq without re-reading 4-route residual."""
    normal_lane = T.alloc_var(T.int32, lane)
    normal_warp_id = T.alloc_var(T.int32, warp)
    T.call_extern("void", "__builtin_assume", (normal_lane >= 0) & (normal_lane < 32))
    T.call_extern(
        "void",
        "__builtin_assume",
        (normal_warp_id >= 0) & (normal_warp_id < normal_warps),
    )
    z_part = T.alloc_var(T.float32, 0.0)
    for i_base in T.serial(T.ceildiv(n_splits, 32)):
        i_split = i_base * 32 + normal_lane
        z_part += T.if_then_else(i_split < n_splits, z_sq_shared[i_split], 0.0)
    z_total = T.alloc_var(T.float32, T.warp_reduce_sum(z_part))
    inv_rms = T.alloc_var(
        T.float32,
        T.ieee_frsqrt(
            z_total * T.ieee_frcp(T.cast(hidden_size, T.float32)) + norm_eps_value
        )
        * norm_scale_value,
    )

    pack_size = 128
    pack_rounds = hidden_size // (pack_size * normal_warps)
    vec = T.Ramp(0, 1, 4)
    for pack_round in T.serial(pack_rounds):
        pack_idx = normal_warp_id + pack_round * normal_warps
        hidden_base = pack_idx * pack_size + normal_lane * 4
        rounded = T.cast(z_input[pid, hidden_base + vec], T.float32x4)
        weight = T.cast(norm_weight_global[hidden_base + vec], T.float32x4)
        output = rounded * T.Broadcast(inv_rms, 4) * weight
        layer_input[pid, hidden_base + vec] = T.cast(output, "bfloat16x4")
