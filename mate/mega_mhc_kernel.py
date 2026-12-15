# SPDX-License-Identifier: Apache-2.0
"""Fused MUSA kernels for the MEGA-MHC operator family on MP31.

Three execution regimes cover single-token decode (``T = 1``) through large
prefill and multimodal diffusion workloads (``MAGI-2`` ``T = 3,702..29,616``):

1. **Decode Split-H regime** (``T <= 32``, single modality):
   Splits ``hidden_size`` across CTAs so small batches saturate all MPs. Stage 1
   fuses the 4-stream post mix, BF16 stream rounding, optional shifted pre-mix
   collapse, squared-norm partial sums, and coalesced FP32 ``fn`` dot-product
   partials in one pass over ``residual``. Stage 2 reduces the split-H partials,
   runs 4x4 Sinkhorn-Knopp in registers, and fuses output RMSNorm (plus optional
   ``1x128`` FP8 quantization) or non-shifted ``pre_mix`` contraction.

2. **Medium-T / multimodal Split-K Tensor-Core BF16x3 regime**
   (``32 < T < 256`` or ``modality_table`` present):
   Decomposes each FP32 ``fn`` (or ``(prenorm_weight + offset) * fn``) tile into
   three exact BF16 slices ``(hi, mid, lo)`` and accumulates three BF16
   Tensor-Core ``tl.dot`` terms in FP32 alongside row ``sqrsum``, using
   automatic Split-K when ``cdiv(T, 64) < 64``.

3. **Large-T single-pass + muDNN BF16x3 GEMM regime** (``T >= 256``, single modality):
   Fuses 4-stream post mix, register-resident stream collapse, RMSNorm (+ FP8),
   and ``new_residual`` row ``sqrsum`` without an intermediate ``[T, H]`` DRAM
   round-trip, pairs a 1-launch ``BF16x3`` ``fn`` split with FP32-output
   ``mate.gemm.bmm(..., backend="mudnn")``, and runs the 4x4 Sinkhorn epilogue.
"""

from __future__ import annotations

from typing import Optional, Sequence, Tuple

import torch
import triton
import triton.language as tl

from mate._mega_tilelang import (
    prewarm_mega_tilelang,
    try_tl_apply_pre_with_rmsnorm,
    try_tl_post_mix_token_sqrsum,
    try_tl_prenorm_tc_bf16x3,
    try_tl_row_sqrsum_bf16,
    try_tl_sinkhorn_mixes_epilogue,
    try_tl_split_fp32_fn_to_bf16x3,
)

__all__ = [
    "MHC_BLOCK_T",
    "build_mhc_block_table",
    "mega_mhc_fused",
    "mhc_fused_post_pre_fused",
    "mhc_logits_fused",
    "mhc_post_mix_fused",
    "mhc_pre_fused",
    "mhc_sinkhorn_fused",
    "mixes_fp32acc",
    "prewarm_mega_tilelang",
]

MHC_BLOCK_T = 64
_DECODE_MAX_TOKENS = 32
_TARGET_MPS = 64


def _choose_split_h_block(tokens: int, hidden_size: int) -> int:
    """Pick a power-of-two ``BLOCK_H`` >= 64 that keeps >= 64 CTAs active."""
    for block_h in (64, 128, 256, 512, 1024):
        if hidden_size % block_h != 0:
            continue
        splits = hidden_size // block_h
        if tokens * splits <= _TARGET_MPS * 4 and block_h >= 64:
            if tokens <= 2 and block_h == 64 and splits <= 128:
                return 64
            if tokens <= 8 and block_h == 128 and splits <= 64:
                return 128
            if block_h >= 256:
                return block_h
    for block_h in (256, 128, 64):
        if hidden_size % block_h == 0:
            return block_h
    return 64


def _choose_tc_split_k(num_t_blocks: int, k_dim: int, block_k: int) -> int:
    """Choose Split-K so ``num_t_blocks * split_k`` fills all 64 MPs."""
    total_k_tiles = triton.cdiv(k_dim, block_k)
    if num_t_blocks >= _TARGET_MPS or total_k_tiles <= 1:
        return 1
    desired = max(1, _TARGET_MPS // max(num_t_blocks, 1))
    split_k = 1
    while split_k * 2 <= min(desired, 16, total_k_tiles):
        split_k *= 2
    return split_k


@triton.jit
def _split_fp32_fn_to_bf16x3_kernel(
    fn_ptr,
    pw_ptr,
    out_ptr,
    stride_fn_j,
    stride_fn_k,
    K,
    prenorm_w_offset,
    J: tl.constexpr,
    BLOCK_K: tl.constexpr,
    HAS_PRENORM_W: tl.constexpr,
):
    """Decompose ``fn`` (with optional 1-D prenorm weight) into ``[3*J, K]`` BF16."""
    pid_j = tl.program_id(0).to(tl.int64)
    pid_k = tl.program_id(1).to(tl.int64)
    k_i64 = K + (pid_j * 0)
    k_offs = pid_k * BLOCK_K + tl.arange(0, BLOCK_K)
    k_mask = k_offs < k_i64

    w_f32 = tl.load(
        fn_ptr + pid_j * stride_fn_j + k_offs * stride_fn_k,
        mask=k_mask,
        other=0.0,
    ).to(tl.float32)
    if HAS_PRENORM_W:
        pw = tl.load(pw_ptr + k_offs, mask=k_mask, other=0.0).to(tl.float32)
        w_f32 = w_f32 * (pw + prenorm_w_offset)

    w_hi, w_mid, w_lo = _split_fp32_to_bf16x3(w_f32)
    tl.store(out_ptr + pid_j * k_i64 + k_offs, w_hi, mask=k_mask)
    tl.store(out_ptr + (J + pid_j) * k_i64 + k_offs, w_mid, mask=k_mask)
    tl.store(out_ptr + (2 * J + pid_j) * k_i64 + k_offs, w_lo, mask=k_mask)


@triton.jit
def _row_sqrsum_bf16_kernel(
    x_ptr,
    sq_out_ptr,
    stride_xt,
    K: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    """One-CTA-per-row FP32 squared-sum of a ``[T, K]`` BF16 tensor."""
    row = tl.program_id(0).to(tl.int64)
    acc = tl.zeros((), dtype=tl.float32)
    offs = tl.arange(0, BLOCK_K)
    for start in range(0, K, BLOCK_K):
        k_offs = start + offs
        k_mask = k_offs < K
        vals = tl.load(x_ptr + row * stride_xt + k_offs, mask=k_mask, other=0.0).to(
            tl.float32
        )
        acc += tl.sum(vals * vals, axis=0)
    tl.store(sq_out_ptr + row, acc)


@triton.jit
def _post_mix_token_sqrsum_kernel(
    x_ptr,
    residual_ptr,
    post_ptr,
    comb_ptr,
    out_ptr,
    sq_out_ptr,
    H: tl.constexpr,
    K: tl.constexpr,
    BLOCK_H: tl.constexpr,
    PRE_FROM_TRUNK: tl.constexpr,
):
    """Fused 4-stream post mix + row ``sqrsum`` for large-T non-shifted mHC."""
    token = tl.program_id(0).to(tl.int64)
    c_base = comb_ptr + token * 16
    p_base = post_ptr + token * 4
    c00 = tl.load(c_base + 0).to(tl.float32)
    c10 = tl.load(c_base + 4).to(tl.float32)
    c20 = tl.load(c_base + 8).to(tl.float32)
    c30 = tl.load(c_base + 12).to(tl.float32)
    c01 = tl.load(c_base + 1).to(tl.float32)
    c11 = tl.load(c_base + 5).to(tl.float32)
    c21 = tl.load(c_base + 9).to(tl.float32)
    c31 = tl.load(c_base + 13).to(tl.float32)
    c02 = tl.load(c_base + 2).to(tl.float32)
    c12 = tl.load(c_base + 6).to(tl.float32)
    c22 = tl.load(c_base + 10).to(tl.float32)
    c32 = tl.load(c_base + 14).to(tl.float32)
    c03 = tl.load(c_base + 3).to(tl.float32)
    c13 = tl.load(c_base + 7).to(tl.float32)
    c23 = tl.load(c_base + 11).to(tl.float32)
    c33 = tl.load(c_base + 15).to(tl.float32)
    p0 = tl.load(p_base + 0).to(tl.float32)
    p1 = tl.load(p_base + 1).to(tl.float32)
    p2 = tl.load(p_base + 2).to(tl.float32)
    p3 = tl.load(p_base + 3).to(tl.float32)

    sq_acc = tl.zeros((), dtype=tl.float32)
    offs = tl.arange(0, BLOCK_H)
    for start in range(0, H, BLOCK_H):
        h_offs = start + offs
        h_mask = h_offs < H
        branch = tl.load(x_ptr + token * H + h_offs, mask=h_mask, other=0.0).to(
            tl.float32
        )
        r0 = tl.load(
            residual_ptr + token * K + 0 * H + h_offs, mask=h_mask, other=0.0
        ).to(tl.float32)
        r1 = tl.load(
            residual_ptr + token * K + 1 * H + h_offs, mask=h_mask, other=0.0
        ).to(tl.float32)
        r2 = tl.load(
            residual_ptr + token * K + 2 * H + h_offs, mask=h_mask, other=0.0
        ).to(tl.float32)
        r3 = tl.load(
            residual_ptr + token * K + 3 * H + h_offs, mask=h_mask, other=0.0
        ).to(tl.float32)

        n0_bf = (
            (((c00 * r0) + (c10 * r1)) + (c20 * r2)) + (c30 * r3) + p0 * branch
        ).to(tl.bfloat16)
        n1_bf = (
            (((c01 * r0) + (c11 * r1)) + (c21 * r2)) + (c31 * r3) + p1 * branch
        ).to(tl.bfloat16)
        n2_bf = (
            (((c02 * r0) + (c12 * r1)) + (c22 * r2)) + (c32 * r3) + p2 * branch
        ).to(tl.bfloat16)
        n3_bf = (
            (((c03 * r0) + (c13 * r1)) + (c23 * r2)) + (c33 * r3) + p3 * branch
        ).to(tl.bfloat16)

        tl.store(out_ptr + token * K + 0 * H + h_offs, n0_bf, mask=h_mask)
        tl.store(out_ptr + token * K + 1 * H + h_offs, n1_bf, mask=h_mask)
        tl.store(out_ptr + token * K + 2 * H + h_offs, n2_bf, mask=h_mask)
        tl.store(out_ptr + token * K + 3 * H + h_offs, n3_bf, mask=h_mask)

        if PRE_FROM_TRUNK:
            sq_acc += tl.sum(r0 * r0 + r1 * r1 + r2 * r2 + r3 * r3, axis=0)
        else:
            f0 = n0_bf.to(tl.float32)
            f1 = n1_bf.to(tl.float32)
            f2 = n2_bf.to(tl.float32)
            f3 = n3_bf.to(tl.float32)
            sq_acc += tl.sum(f0 * f0 + f1 * f1 + f2 * f2 + f3 * f3, axis=0)

    tl.store(sq_out_ptr + token, sq_acc)


@triton.jit
def _split_fp32_to_bf16x3(w_fp32):
    """Exact 3-term BF16 decomposition ``w_fp32 == hi + mid + lo`` in FP32."""
    w_hi = w_fp32.to(tl.bfloat16)
    rem1 = w_fp32 - w_hi.to(tl.float32)
    w_mid = rem1.to(tl.bfloat16)
    rem2 = rem1 - w_mid.to(tl.float32)
    w_lo = rem2.to(tl.bfloat16)
    return w_hi, w_mid, w_lo


@triton.jit
def _sinkhorn_4x4_step(
    m00,
    m01,
    m02,
    m03,
    m10,
    m11,
    m12,
    m13,
    m20,
    m21,
    m22,
    m23,
    m30,
    m31,
    m32,
    m33,
    iters: tl.constexpr,
    sink_eps,
    MATRIX_EXP_MODE: tl.constexpr,
):
    """Run 4x4 Sinkhorn-Knopp in 16 scalar/1D registers with exact left-folds."""
    if MATRIX_EXP_MODE:
        gmax = tl.maximum(
            tl.maximum(tl.maximum(m00, m01), tl.maximum(m02, m03)),
            tl.maximum(tl.maximum(m10, m11), tl.maximum(m12, m13)),
        )
        gmax2 = tl.maximum(
            tl.maximum(tl.maximum(m20, m21), tl.maximum(m22, m23)),
            tl.maximum(tl.maximum(m30, m31), tl.maximum(m32, m33)),
        )
        gmax = tl.maximum(gmax, gmax2)
        m00 = tl.exp(m00 - gmax)
        m01 = tl.exp(m01 - gmax)
        m02 = tl.exp(m02 - gmax)
        m03 = tl.exp(m03 - gmax)
        m10 = tl.exp(m10 - gmax)
        m11 = tl.exp(m11 - gmax)
        m12 = tl.exp(m12 - gmax)
        m13 = tl.exp(m13 - gmax)
        m20 = tl.exp(m20 - gmax)
        m21 = tl.exp(m21 - gmax)
        m22 = tl.exp(m22 - gmax)
        m23 = tl.exp(m23 - gmax)
        m30 = tl.exp(m30 - gmax)
        m31 = tl.exp(m31 - gmax)
        m32 = tl.exp(m32 - gmax)
        m33 = tl.exp(m33 - gmax)
        for _ in range(iters):
            c0 = (((m00 + m10) + m20) + m30) + sink_eps
            c1 = (((m01 + m11) + m21) + m31) + sink_eps
            c2 = (((m02 + m12) + m22) + m32) + sink_eps
            c3 = (((m03 + m13) + m23) + m33) + sink_eps
            m00 = m00 / c0
            m01 = m01 / c1
            m02 = m02 / c2
            m03 = m03 / c3
            m10 = m10 / c0
            m11 = m11 / c1
            m12 = m12 / c2
            m13 = m13 / c3
            m20 = m20 / c0
            m21 = m21 / c1
            m22 = m22 / c2
            m23 = m23 / c3
            m30 = m30 / c0
            m31 = m31 / c1
            m32 = m32 / c2
            m33 = m33 / c3

            r0 = (((m00 + m01) + m02) + m03) + sink_eps
            r1 = (((m10 + m11) + m12) + m13) + sink_eps
            r2 = (((m20 + m21) + m22) + m23) + sink_eps
            r3 = (((m30 + m31) + m32) + m33) + sink_eps
            m00 = m00 / r0
            m01 = m01 / r0
            m02 = m02 / r0
            m03 = m03 / r0
            m10 = m10 / r1
            m11 = m11 / r1
            m12 = m12 / r1
            m13 = m13 / r1
            m20 = m20 / r2
            m21 = m21 / r2
            m22 = m22 / r2
            m23 = m23 / r2
            m30 = m30 / r3
            m31 = m31 / r3
            m32 = m32 / r3
            m33 = m33 / r3
    else:
        rmax0 = tl.maximum(tl.maximum(m00, m01), tl.maximum(m02, m03))
        rmax1 = tl.maximum(tl.maximum(m10, m11), tl.maximum(m12, m13))
        rmax2 = tl.maximum(tl.maximum(m20, m21), tl.maximum(m22, m23))
        rmax3 = tl.maximum(tl.maximum(m30, m31), tl.maximum(m32, m33))
        m00 = tl.exp(m00 - rmax0)
        m01 = tl.exp(m01 - rmax0)
        m02 = tl.exp(m02 - rmax0)
        m03 = tl.exp(m03 - rmax0)
        m10 = tl.exp(m10 - rmax1)
        m11 = tl.exp(m11 - rmax1)
        m12 = tl.exp(m12 - rmax1)
        m13 = tl.exp(m13 - rmax1)
        m20 = tl.exp(m20 - rmax2)
        m21 = tl.exp(m21 - rmax2)
        m22 = tl.exp(m22 - rmax2)
        m23 = tl.exp(m23 - rmax2)
        m30 = tl.exp(m30 - rmax3)
        m31 = tl.exp(m31 - rmax3)
        m32 = tl.exp(m32 - rmax3)
        m33 = tl.exp(m33 - rmax3)

        r0 = ((m00 + m01) + m02) + m03
        r1 = ((m10 + m11) + m12) + m13
        r2 = ((m20 + m21) + m22) + m23
        r3 = ((m30 + m31) + m32) + m33
        m00 = m00 / r0 + sink_eps
        m01 = m01 / r0 + sink_eps
        m02 = m02 / r0 + sink_eps
        m03 = m03 / r0 + sink_eps
        m10 = m10 / r1 + sink_eps
        m11 = m11 / r1 + sink_eps
        m12 = m12 / r1 + sink_eps
        m13 = m13 / r1 + sink_eps
        m20 = m20 / r2 + sink_eps
        m21 = m21 / r2 + sink_eps
        m22 = m22 / r2 + sink_eps
        m23 = m23 / r2 + sink_eps
        m30 = m30 / r3 + sink_eps
        m31 = m31 / r3 + sink_eps
        m32 = m32 / r3 + sink_eps
        m33 = m33 / r3 + sink_eps

        c0 = (((m00 + m10) + m20) + m30) + sink_eps
        c1 = (((m01 + m11) + m21) + m31) + sink_eps
        c2 = (((m02 + m12) + m22) + m32) + sink_eps
        c3 = (((m03 + m13) + m23) + m33) + sink_eps
        m00 = m00 / c0
        m01 = m01 / c1
        m02 = m02 / c2
        m03 = m03 / c3
        m10 = m10 / c0
        m11 = m11 / c1
        m12 = m12 / c2
        m13 = m13 / c3
        m20 = m20 / c0
        m21 = m21 / c1
        m22 = m22 / c2
        m23 = m23 / c3
        m30 = m30 / c0
        m31 = m31 / c1
        m32 = m32 / c2
        m33 = m33 / c3

        for _ in range(iters - 1):
            r0 = (((m00 + m01) + m02) + m03) + sink_eps
            r1 = (((m10 + m11) + m12) + m13) + sink_eps
            r2 = (((m20 + m21) + m22) + m23) + sink_eps
            r3 = (((m30 + m31) + m32) + m33) + sink_eps
            m00 = m00 / r0
            m01 = m01 / r0
            m02 = m02 / r0
            m03 = m03 / r0
            m10 = m10 / r1
            m11 = m11 / r1
            m12 = m12 / r1
            m13 = m13 / r1
            m20 = m20 / r2
            m21 = m21 / r2
            m22 = m22 / r2
            m23 = m23 / r2
            m30 = m30 / r3
            m31 = m31 / r3
            m32 = m32 / r3
            m33 = m33 / r3

            c0 = (((m00 + m10) + m20) + m30) + sink_eps
            c1 = (((m01 + m11) + m21) + m31) + sink_eps
            c2 = (((m02 + m12) + m22) + m32) + sink_eps
            c3 = (((m03 + m13) + m23) + m33) + sink_eps
            m00 = m00 / c0
            m01 = m01 / c1
            m02 = m02 / c2
            m03 = m03 / c3
            m10 = m10 / c0
            m11 = m11 / c1
            m12 = m12 / c2
            m13 = m13 / c3
            m20 = m20 / c0
            m21 = m21 / c1
            m22 = m22 / c2
            m23 = m23 / c3
            m30 = m30 / c0
            m31 = m31 / c1
            m32 = m32 / c2
            m33 = m33 / c3

    return (
        m00,
        m01,
        m02,
        m03,
        m10,
        m11,
        m12,
        m13,
        m20,
        m21,
        m22,
        m23,
        m30,
        m31,
        m32,
        m33,
    )


@triton.jit
def _shared_sf_row(token_id, SHARED_BLOCK_M: tl.constexpr):
    m_block_id = token_id // SHARED_BLOCK_M
    m_in_block = token_id % SHARED_BLOCK_M
    aligned_block_m: tl.constexpr = ((SHARED_BLOCK_M + 127) // 128) * 128
    transposed_m = (
        (m_in_block // 128) * 128 + (m_in_block % 32) * 4 + (m_in_block % 128) // 32
    )
    return m_block_id * aligned_block_m + transposed_m


@triton.jit
def _quantize_and_store_fp8_128(
    vals_f32,
    token_idx,
    k_block_id,
    k_offs,
    k_mask,
    fp8_ptr,
    fp8_stride_m,
    sf_ptr,
    sf_stride_m,
    sf_stride_k,
    shared_sf_ptr,
    shared_sf_stride_m,
    shared_sf_stride_k,
    HAS_SF: tl.constexpr,
    USE_UE8M0: tl.constexpr,
    HAS_SHARED_SF: tl.constexpr,
    SHARED_BLOCK_M: tl.constexpr,
):
    """Quantize a 1D ``[128]`` FP32 vector for one token and store FP8 + scales."""
    if USE_UE8M0:
        grouped = tl.reshape(vals_f32, [4, 32])
        amax = tl.maximum(tl.max(tl.abs(grouped), axis=1), 1.0e-4)
        raw_scale = amax * (1.0 / 448.0)
        scale_bits = raw_scale.to(tl.uint32, bitcast=True)
        scale_exp = ((scale_bits >> 23) & 0xFF) + ((scale_bits & 0x7FFFFF) != 0).to(
            tl.uint32
        )
        scale_exp = tl.minimum(tl.maximum(scale_exp, 1), 254)
        quant_scale = (scale_exp << 23).to(tl.float32, bitcast=True)
        scaled = tl.reshape(grouped * (1.0 / quant_scale)[:, None], [128])
        scaled = tl.minimum(tl.maximum(scaled, -448.0), 448.0)
        tl.store(
            fp8_ptr + token_idx * fp8_stride_m + k_offs,
            scaled.to(fp8_ptr.dtype.element_ty),
            mask=k_mask,
        )
        byte_shifts = tl.arange(0, 4).to(tl.uint32) * 8
        packed = tl.sum(scale_exp << byte_shifts, axis=0).to(tl.int32)
        if HAS_SF:
            tl.store(
                sf_ptr + token_idx * sf_stride_m + k_block_id * sf_stride_k,
                packed.to(sf_ptr.dtype.element_ty, bitcast=True),
            )
        if HAS_SHARED_SF:
            s_row = _shared_sf_row(token_idx, SHARED_BLOCK_M)
            tl.store(
                shared_sf_ptr
                + s_row * shared_sf_stride_m
                + k_block_id * shared_sf_stride_k,
                packed.to(shared_sf_ptr.dtype.element_ty, bitcast=True),
            )
    else:
        amax = tl.maximum(tl.max(tl.abs(vals_f32), axis=0), 1.0e-4)
        quant_scale = amax * (1.0 / 448.0)
        scaled = vals_f32 * (1.0 / quant_scale)
        scaled = tl.minimum(tl.maximum(scaled, -448.0), 448.0)
        tl.store(
            fp8_ptr + token_idx * fp8_stride_m + k_offs,
            scaled.to(fp8_ptr.dtype.element_ty),
            mask=k_mask,
        )
        if HAS_SF:
            tl.store(
                sf_ptr + token_idx * sf_stride_m + k_block_id * sf_stride_k,
                quant_scale.to(sf_ptr.dtype.element_ty, bitcast=True),
            )
        if HAS_SHARED_SF:
            s_row = _shared_sf_row(token_idx, SHARED_BLOCK_M)
            tl.store(
                shared_sf_ptr
                + s_row * shared_sf_stride_m
                + k_block_id * shared_sf_stride_k,
                quant_scale.to(shared_sf_ptr.dtype.element_ty, bitcast=True),
            )


@triton.jit
def _post_mix_split_h_kernel(
    x_ptr,
    residual_ptr,
    post_ptr,
    comb_ptr,
    out_ptr,
    stride_xt,
    stride_rt,
    stride_ot,
    H: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    """Split-H 4-stream post mix ``einsum('tij,tih->tjh', comb, res) + post * x``."""
    token = tl.program_id(0).to(tl.int64)
    pid_h = tl.program_id(1)
    h_offs = pid_h * BLOCK_H + tl.arange(0, BLOCK_H)
    h_mask = h_offs < H

    branch = tl.load(x_ptr + token * stride_xt + h_offs, mask=h_mask, other=0.0).to(
        tl.float32
    )
    r0 = tl.load(
        residual_ptr + token * stride_rt + 0 * H + h_offs, mask=h_mask, other=0.0
    ).to(tl.float32)
    r1 = tl.load(
        residual_ptr + token * stride_rt + 1 * H + h_offs, mask=h_mask, other=0.0
    ).to(tl.float32)
    r2 = tl.load(
        residual_ptr + token * stride_rt + 2 * H + h_offs, mask=h_mask, other=0.0
    ).to(tl.float32)
    r3 = tl.load(
        residual_ptr + token * stride_rt + 3 * H + h_offs, mask=h_mask, other=0.0
    ).to(tl.float32)

    c_base = comb_ptr + token * 16
    p_base = post_ptr + token * 4

    for o in tl.static_range(4):
        c0 = tl.load(c_base + 0 * 4 + o).to(tl.float32)
        c1 = tl.load(c_base + 1 * 4 + o).to(tl.float32)
        c2 = tl.load(c_base + 2 * 4 + o).to(tl.float32)
        c3 = tl.load(c_base + 3 * 4 + o).to(tl.float32)
        po = tl.load(p_base + o).to(tl.float32)
        acc = (((c0 * r0) + (c1 * r1)) + (c2 * r2)) + (c3 * r3) + po * branch
        tl.store(
            out_ptr + token * stride_ot + o * H + h_offs,
            acc.to(tl.bfloat16),
            mask=h_mask,
        )


@triton.jit
def _decode_stage1_split_h_kernel(
    x_ptr,
    residual_ptr,
    prev_mix_ptr,
    post_ptr,
    comb_ptr,
    fn_ptr,
    prenorm_w_ptr,
    new_res_ptr,
    lin_buf_ptr,
    mix_part_ptr,
    sqrsum_part_ptr,
    lin_sq_part_ptr,
    prenorm_w_offset,
    H: tl.constexpr,
    K: tl.constexpr,
    SPLIT_H: tl.constexpr,
    BLOCK_H: tl.constexpr,
    HAS_POST_STAGE: tl.constexpr,
    PRE_FROM_TRUNK: tl.constexpr,
    HAS_SHIFTED_PREV: tl.constexpr,
    HAS_PRENORM_W: tl.constexpr,
):
    """Fused Decode Stage 1 across ``(T, SPLIT_H)`` CTAs."""
    token = tl.program_id(0).to(tl.int64)
    pid_h = tl.program_id(1)
    h_offs = pid_h * BLOCK_H + tl.arange(0, BLOCK_H)
    h_mask = h_offs < H

    r0_in = tl.load(
        residual_ptr + token * K + 0 * H + h_offs, mask=h_mask, other=0.0
    ).to(tl.float32)
    r1_in = tl.load(
        residual_ptr + token * K + 1 * H + h_offs, mask=h_mask, other=0.0
    ).to(tl.float32)
    r2_in = tl.load(
        residual_ptr + token * K + 2 * H + h_offs, mask=h_mask, other=0.0
    ).to(tl.float32)
    r3_in = tl.load(
        residual_ptr + token * K + 3 * H + h_offs, mask=h_mask, other=0.0
    ).to(tl.float32)

    if HAS_POST_STAGE:
        branch = tl.load(x_ptr + token * H + h_offs, mask=h_mask, other=0.0).to(
            tl.float32
        )
        c_base = comb_ptr + token * 16
        p_base = post_ptr + token * 4

        c00 = tl.load(c_base + 0).to(tl.float32)
        c10 = tl.load(c_base + 4).to(tl.float32)
        c20 = tl.load(c_base + 8).to(tl.float32)
        c30 = tl.load(c_base + 12).to(tl.float32)
        p0 = tl.load(p_base + 0).to(tl.float32)
        n0_bf16 = (
            (((c00 * r0_in) + (c10 * r1_in)) + (c20 * r2_in))
            + (c30 * r3_in)
            + p0 * branch
        ).to(tl.bfloat16)

        c01 = tl.load(c_base + 1).to(tl.float32)
        c11 = tl.load(c_base + 5).to(tl.float32)
        c21 = tl.load(c_base + 9).to(tl.float32)
        c31 = tl.load(c_base + 13).to(tl.float32)
        p1 = tl.load(p_base + 1).to(tl.float32)
        n1_bf16 = (
            (((c01 * r0_in) + (c11 * r1_in)) + (c21 * r2_in))
            + (c31 * r3_in)
            + p1 * branch
        ).to(tl.bfloat16)

        c02 = tl.load(c_base + 2).to(tl.float32)
        c12 = tl.load(c_base + 6).to(tl.float32)
        c22 = tl.load(c_base + 10).to(tl.float32)
        c32 = tl.load(c_base + 14).to(tl.float32)
        p2 = tl.load(p_base + 2).to(tl.float32)
        n2_bf16 = (
            (((c02 * r0_in) + (c12 * r1_in)) + (c22 * r2_in))
            + (c32 * r3_in)
            + p2 * branch
        ).to(tl.bfloat16)

        c03 = tl.load(c_base + 3).to(tl.float32)
        c13 = tl.load(c_base + 7).to(tl.float32)
        c23 = tl.load(c_base + 11).to(tl.float32)
        c33 = tl.load(c_base + 15).to(tl.float32)
        p3 = tl.load(p_base + 3).to(tl.float32)
        n3_bf16 = (
            (((c03 * r0_in) + (c13 * r1_in)) + (c23 * r2_in))
            + (c33 * r3_in)
            + p3 * branch
        ).to(tl.bfloat16)

        tl.store(new_res_ptr + token * K + 0 * H + h_offs, n0_bf16, mask=h_mask)
        tl.store(new_res_ptr + token * K + 1 * H + h_offs, n1_bf16, mask=h_mask)
        tl.store(new_res_ptr + token * K + 2 * H + h_offs, n2_bf16, mask=h_mask)
        tl.store(new_res_ptr + token * K + 3 * H + h_offs, n3_bf16, mask=h_mask)

        n0 = n0_bf16.to(tl.float32)
        n1 = n1_bf16.to(tl.float32)
        n2 = n2_bf16.to(tl.float32)
        n3 = n3_bf16.to(tl.float32)
    else:
        n0 = r0_in
        n1 = r1_in
        n2 = r2_in
        n3 = r3_in

    if HAS_SHIFTED_PREV:
        pm0 = tl.load(prev_mix_ptr + token * 4 + 0).to(tl.float32)
        pm1 = tl.load(prev_mix_ptr + token * 4 + 1).to(tl.float32)
        pm2 = tl.load(prev_mix_ptr + token * 4 + 2).to(tl.float32)
        pm3 = tl.load(prev_mix_ptr + token * 4 + 3).to(tl.float32)
        lin_bf16 = (((pm0 * n0) + (pm1 * n1)) + (pm2 * n2) + (pm3 * n3)).to(tl.bfloat16)
        tl.store(lin_buf_ptr + token * H + h_offs, lin_bf16, mask=h_mask)
        lin_f = lin_bf16.to(tl.float32)
        tl.store(
            lin_sq_part_ptr + token * SPLIT_H + pid_h,
            tl.sum(lin_f * lin_f, axis=0),
        )

    if PRE_FROM_TRUNK:
        s0, s1, s2, s3 = r0_in, r1_in, r2_in, r3_in
    else:
        s0, s1, s2, s3 = n0, n1, n2, n3

    sq_part = tl.sum((s0 * s0 + s1 * s1) + (s2 * s2 + s3 * s3), axis=0)
    tl.store(sqrsum_part_ptr + token * SPLIT_H + pid_h, sq_part)

    if HAS_PRENORM_W:
        w0 = (
            tl.load(prenorm_w_ptr + 0 * H + h_offs, mask=h_mask, other=0.0).to(
                tl.float32
            )
            + prenorm_w_offset
        )
        w1 = (
            tl.load(prenorm_w_ptr + 1 * H + h_offs, mask=h_mask, other=0.0).to(
                tl.float32
            )
            + prenorm_w_offset
        )
        w2 = (
            tl.load(prenorm_w_ptr + 2 * H + h_offs, mask=h_mask, other=0.0).to(
                tl.float32
            )
            + prenorm_w_offset
        )
        w3 = (
            tl.load(prenorm_w_ptr + 3 * H + h_offs, mask=h_mask, other=0.0).to(
                tl.float32
            )
            + prenorm_w_offset
        )
        s0 = s0 * w0
        s1 = s1 * w1
        s2 = s2 * w2
        s3 = s3 * w3

    j_offs = tl.arange(0, 32)
    j_mask = j_offs < 24
    mask_2d = j_mask[:, None] & h_mask[None, :]

    f0 = tl.load(
        fn_ptr + j_offs[:, None] * K + (0 * H + h_offs)[None, :],
        mask=mask_2d,
        other=0.0,
    ).to(tl.float32)
    acc = tl.sum(f0 * s0[None, :], axis=1)

    f1 = tl.load(
        fn_ptr + j_offs[:, None] * K + (1 * H + h_offs)[None, :],
        mask=mask_2d,
        other=0.0,
    ).to(tl.float32)
    acc += tl.sum(f1 * s1[None, :], axis=1)

    f2 = tl.load(
        fn_ptr + j_offs[:, None] * K + (2 * H + h_offs)[None, :],
        mask=mask_2d,
        other=0.0,
    ).to(tl.float32)
    acc += tl.sum(f2 * s2[None, :], axis=1)

    f3 = tl.load(
        fn_ptr + j_offs[:, None] * K + (3 * H + h_offs)[None, :],
        mask=mask_2d,
        other=0.0,
    ).to(tl.float32)
    acc += tl.sum(f3 * s3[None, :], axis=1)

    tl.store(
        mix_part_ptr + (token * SPLIT_H + pid_h) * 32 + j_offs,
        acc,
        mask=j_mask,
    )


@triton.jit
def _decode_stage2_shifted_kernel(
    mix_part_ptr,
    sqrsum_part_ptr,
    lin_buf_ptr,
    lin_sq_part_ptr,
    scale_ptr,
    base_ptr,
    rmsnorm_w_ptr,
    new_prev_ptr,
    new_post_ptr,
    new_comb_ptr,
    y_bf16_ptr,
    y_fp8_ptr,
    sf_ptr,
    sf_stride_m,
    sf_stride_k,
    shared_sf_ptr,
    shared_sf_stride_m,
    shared_sf_stride_k,
    hc_norm_eps,
    hc_pre_eps,
    hc_post_scale,
    sinkhorn_eps,
    rmsnorm_eps,
    rmsnorm_scale,
    H: tl.constexpr,
    K: tl.constexpr,
    SPLIT_H: tl.constexpr,
    SPLIT_P2: tl.constexpr,
    BLOCK_H2: tl.constexpr,
    REPEAT: tl.constexpr,
    PER_COL_SCALE: tl.constexpr,
    MATRIX_EXP_MODE: tl.constexpr,
    HAS_RMSNORM: tl.constexpr,
    HAS_RMSNORM_SCALE: tl.constexpr,
    HAS_FP8: tl.constexpr,
    HAS_SF: tl.constexpr,
    USE_UE8M0: tl.constexpr,
    HAS_SHARED_SF: tl.constexpr,
    SHARED_BLOCK_M: tl.constexpr,
):
    """Fused Decode Stage 2 for Shifted ``mega_mhc`` across ``(T, SPLIT_H2)``."""
    token = tl.program_id(0).to(tl.int64)
    pid_h2 = tl.program_id(1)

    # CTA pid_h2 == 0 reduces mix partials and runs 20-iter Sinkhorn in registers.
    if pid_h2 == 0:
        s_offs = tl.arange(0, SPLIT_P2)
        s_mask = s_offs < SPLIT_H
        sq = tl.sum(
            tl.load(sqrsum_part_ptr + token * SPLIT_H + s_offs, mask=s_mask, other=0.0),
            axis=0,
        )
        rms = tl.rsqrt(sq * (1.0 / K) + hc_norm_eps)

        j_offs = tl.arange(0, 32)
        j_mask = j_offs < 24
        part_2d = tl.load(
            mix_part_ptr + (token * SPLIT_H + s_offs[:, None]) * 32 + j_offs[None, :],
            mask=s_mask[:, None] & j_mask[None, :],
            other=0.0,
        )
        mix_vec = tl.sum(part_2d, axis=0) * rms
        base_vec = tl.load(base_ptr + j_offs, mask=j_mask, other=0.0).to(tl.float32)

        if PER_COL_SCALE:
            sc_vec = tl.load(scale_ptr + j_offs, mask=j_mask, other=0.0).to(tl.float32)
            scaled = mix_vec * sc_vec + base_vec
        else:
            s0 = tl.load(scale_ptr + 0).to(tl.float32)
            s1 = tl.load(scale_ptr + 1).to(tl.float32)
            s2 = tl.load(scale_ptr + 2).to(tl.float32)
            sc_vec = tl.where(j_offs < 4, s0, tl.where(j_offs < 8, s1, s2))
            scaled = mix_vec * sc_vec + base_vec

        c4 = tl.arange(0, 4)
        pre_vals = (
            tl.sigmoid(
                tl.sum(
                    tl.where(j_offs[None, :] == c4[:, None], scaled[None, :], 0.0),
                    axis=1,
                )
            )
            + hc_pre_eps
        )
        post_vals = (
            tl.sigmoid(
                tl.sum(
                    tl.where(
                        j_offs[None, :] == (c4 + 4)[:, None], scaled[None, :], 0.0
                    ),
                    axis=1,
                )
            )
            * hc_post_scale
        )
        tl.store(new_prev_ptr + token * 4 + c4, pre_vals)
        tl.store(new_post_ptr + token * 4 + c4, post_vals)

        m00 = tl.sum(tl.where(j_offs == 8, scaled, 0.0), axis=0)
        m01 = tl.sum(tl.where(j_offs == 9, scaled, 0.0), axis=0)
        m02 = tl.sum(tl.where(j_offs == 10, scaled, 0.0), axis=0)
        m03 = tl.sum(tl.where(j_offs == 11, scaled, 0.0), axis=0)
        m10 = tl.sum(tl.where(j_offs == 12, scaled, 0.0), axis=0)
        m11 = tl.sum(tl.where(j_offs == 13, scaled, 0.0), axis=0)
        m12 = tl.sum(tl.where(j_offs == 14, scaled, 0.0), axis=0)
        m13 = tl.sum(tl.where(j_offs == 15, scaled, 0.0), axis=0)
        m20 = tl.sum(tl.where(j_offs == 16, scaled, 0.0), axis=0)
        m21 = tl.sum(tl.where(j_offs == 17, scaled, 0.0), axis=0)
        m22 = tl.sum(tl.where(j_offs == 18, scaled, 0.0), axis=0)
        m23 = tl.sum(tl.where(j_offs == 19, scaled, 0.0), axis=0)
        m30 = tl.sum(tl.where(j_offs == 20, scaled, 0.0), axis=0)
        m31 = tl.sum(tl.where(j_offs == 21, scaled, 0.0), axis=0)
        m32 = tl.sum(tl.where(j_offs == 22, scaled, 0.0), axis=0)
        m33 = tl.sum(tl.where(j_offs == 23, scaled, 0.0), axis=0)

        (
            m00,
            m01,
            m02,
            m03,
            m10,
            m11,
            m12,
            m13,
            m20,
            m21,
            m22,
            m23,
            m30,
            m31,
            m32,
            m33,
        ) = _sinkhorn_4x4_step(
            m00,
            m01,
            m02,
            m03,
            m10,
            m11,
            m12,
            m13,
            m20,
            m21,
            m22,
            m23,
            m30,
            m31,
            m32,
            m33,
            REPEAT,
            sinkhorn_eps,
            MATRIX_EXP_MODE,
        )
        dst = new_comb_ptr + token * 16
        tl.store(dst + 0, m00)
        tl.store(dst + 1, m01)
        tl.store(dst + 2, m02)
        tl.store(dst + 3, m03)
        tl.store(dst + 4, m10)
        tl.store(dst + 5, m11)
        tl.store(dst + 6, m12)
        tl.store(dst + 7, m13)
        tl.store(dst + 8, m20)
        tl.store(dst + 9, m21)
        tl.store(dst + 10, m22)
        tl.store(dst + 11, m23)
        tl.store(dst + 12, m30)
        tl.store(dst + 13, m31)
        tl.store(dst + 14, m32)
        tl.store(dst + 15, m33)

    # Every CTA normalizes its BLOCK_H2 slice (128-aligned for FP8 group scales).
    h_offs = pid_h2 * BLOCK_H2 + tl.arange(0, BLOCK_H2)
    h_mask = h_offs < H
    lin = tl.load(lin_buf_ptr + token * H + h_offs, mask=h_mask, other=0.0).to(
        tl.float32
    )

    if HAS_RMSNORM:
        s_offs = tl.arange(0, SPLIT_P2)
        s_mask = s_offs < SPLIT_H
        lin_sq = tl.sum(
            tl.load(lin_sq_part_ptr + token * SPLIT_H + s_offs, mask=s_mask, other=0.0),
            axis=0,
        )
        rstd = tl.rsqrt(lin_sq * (1.0 / H) + rmsnorm_eps)
        w = tl.load(rmsnorm_w_ptr + h_offs, mask=h_mask, other=0.0).to(tl.float32)
        y_bf16 = (lin * rstd * w).to(tl.bfloat16)
        if HAS_RMSNORM_SCALE:
            y_bf16 = (y_bf16.to(tl.float32) * rmsnorm_scale).to(tl.bfloat16)
    else:
        y_bf16 = lin.to(tl.bfloat16)

    tl.store(y_bf16_ptr + token * H + h_offs, y_bf16, mask=h_mask)

    if HAS_FP8:
        _quantize_and_store_fp8_128(
            y_bf16.to(tl.float32),
            token,
            pid_h2,
            h_offs,
            h_mask,
            y_fp8_ptr,
            H,
            sf_ptr,
            sf_stride_m,
            sf_stride_k,
            shared_sf_ptr,
            shared_sf_stride_m,
            shared_sf_stride_k,
            HAS_SF=HAS_SF,
            USE_UE8M0=USE_UE8M0,
            HAS_SHARED_SF=HAS_SHARED_SF,
            SHARED_BLOCK_M=SHARED_BLOCK_M,
        )


@triton.jit
def _decode_stage2_nonshifted_kernel(
    mix_part_ptr,
    sqrsum_part_ptr,
    res_ptr,
    scale_ptr,
    base_ptr,
    new_prev_ptr,
    new_post_ptr,
    new_comb_ptr,
    lin_out_ptr,
    fp8_out_ptr,
    hc_norm_eps,
    hc_pre_eps,
    hc_post_scale,
    sinkhorn_eps,
    fp8_scale,
    H: tl.constexpr,
    K: tl.constexpr,
    SPLIT_H: tl.constexpr,
    SPLIT_P2: tl.constexpr,
    BLOCK_H2: tl.constexpr,
    REPEAT: tl.constexpr,
    PER_COL_SCALE: tl.constexpr,
    MATRIX_EXP_MODE: tl.constexpr,
    WRITE_PREV_MIX: tl.constexpr,
    HAS_SIMPLE_FP8: tl.constexpr,
):
    """Fused Decode Stage 2 for Non-Shifted ``mhc_fused_post_pre`` / ``mhc_pre_fused``."""
    token = tl.program_id(0).to(tl.int64)
    pid_h2 = tl.program_id(1)

    s_offs = tl.arange(0, SPLIT_P2)
    s_mask = s_offs < SPLIT_H
    sq = tl.sum(
        tl.load(sqrsum_part_ptr + token * SPLIT_H + s_offs, mask=s_mask, other=0.0),
        axis=0,
    )
    rms = tl.rsqrt(sq * (1.0 / K) + hc_norm_eps)

    # Every CTA computes pre_mix[0:4] (4 columns, no Sinkhorn).
    c4 = tl.arange(0, 4)
    part_pre = tl.load(
        mix_part_ptr + (token * SPLIT_H + s_offs[:, None]) * 32 + c4[None, :],
        mask=s_mask[:, None],
        other=0.0,
    )
    pre_logits = tl.sum(part_pre, axis=0) * rms
    if PER_COL_SCALE:
        sc0 = tl.load(scale_ptr + c4).to(tl.float32)
    else:
        sc0 = tl.load(scale_ptr + 0).to(tl.float32)
    b0 = tl.load(base_ptr + c4).to(tl.float32)
    pre_vals = tl.sigmoid(pre_logits * sc0 + b0) + hc_pre_eps

    # Only pid_h2 == 0 computes post_mix and runs 20-iter Sinkhorn for comb_mix.
    if pid_h2 == 0:
        if WRITE_PREV_MIX:
            tl.store(new_prev_ptr + token * 4 + c4, pre_vals)

        j_offs = tl.arange(0, 32)
        j_mask = j_offs < 24
        part_all = tl.load(
            mix_part_ptr + (token * SPLIT_H + s_offs[:, None]) * 32 + j_offs[None, :],
            mask=s_mask[:, None] & j_mask[None, :],
            other=0.0,
        )
        mix_vec = tl.sum(part_all, axis=0) * rms
        base_vec = tl.load(base_ptr + j_offs, mask=j_mask, other=0.0).to(tl.float32)
        if PER_COL_SCALE:
            sc_vec = tl.load(scale_ptr + j_offs, mask=j_mask, other=0.0).to(tl.float32)
        else:
            s0 = tl.load(scale_ptr + 0).to(tl.float32)
            s1 = tl.load(scale_ptr + 1).to(tl.float32)
            s2 = tl.load(scale_ptr + 2).to(tl.float32)
            sc_vec = tl.where(j_offs < 4, s0, tl.where(j_offs < 8, s1, s2))
        scaled = mix_vec * sc_vec + base_vec

        post_vals = (
            tl.sigmoid(
                tl.sum(
                    tl.where(
                        j_offs[None, :] == (c4 + 4)[:, None], scaled[None, :], 0.0
                    ),
                    axis=1,
                )
            )
            * hc_post_scale
        )
        tl.store(new_post_ptr + token * 4 + c4, post_vals)

        m00 = tl.sum(tl.where(j_offs == 8, scaled, 0.0), axis=0)
        m01 = tl.sum(tl.where(j_offs == 9, scaled, 0.0), axis=0)
        m02 = tl.sum(tl.where(j_offs == 10, scaled, 0.0), axis=0)
        m03 = tl.sum(tl.where(j_offs == 11, scaled, 0.0), axis=0)
        m10 = tl.sum(tl.where(j_offs == 12, scaled, 0.0), axis=0)
        m11 = tl.sum(tl.where(j_offs == 13, scaled, 0.0), axis=0)
        m12 = tl.sum(tl.where(j_offs == 14, scaled, 0.0), axis=0)
        m13 = tl.sum(tl.where(j_offs == 15, scaled, 0.0), axis=0)
        m20 = tl.sum(tl.where(j_offs == 16, scaled, 0.0), axis=0)
        m21 = tl.sum(tl.where(j_offs == 17, scaled, 0.0), axis=0)
        m22 = tl.sum(tl.where(j_offs == 18, scaled, 0.0), axis=0)
        m23 = tl.sum(tl.where(j_offs == 19, scaled, 0.0), axis=0)
        m30 = tl.sum(tl.where(j_offs == 20, scaled, 0.0), axis=0)
        m31 = tl.sum(tl.where(j_offs == 21, scaled, 0.0), axis=0)
        m32 = tl.sum(tl.where(j_offs == 22, scaled, 0.0), axis=0)
        m33 = tl.sum(tl.where(j_offs == 23, scaled, 0.0), axis=0)

        (
            m00,
            m01,
            m02,
            m03,
            m10,
            m11,
            m12,
            m13,
            m20,
            m21,
            m22,
            m23,
            m30,
            m31,
            m32,
            m33,
        ) = _sinkhorn_4x4_step(
            m00,
            m01,
            m02,
            m03,
            m10,
            m11,
            m12,
            m13,
            m20,
            m21,
            m22,
            m23,
            m30,
            m31,
            m32,
            m33,
            REPEAT,
            sinkhorn_eps,
            MATRIX_EXP_MODE,
        )
        dst = new_comb_ptr + token * 16
        tl.store(dst + 0, m00)
        tl.store(dst + 1, m01)
        tl.store(dst + 2, m02)
        tl.store(dst + 3, m03)
        tl.store(dst + 4, m10)
        tl.store(dst + 5, m11)
        tl.store(dst + 6, m12)
        tl.store(dst + 7, m13)
        tl.store(dst + 8, m20)
        tl.store(dst + 9, m21)
        tl.store(dst + 10, m22)
        tl.store(dst + 11, m23)
        tl.store(dst + 12, m30)
        tl.store(dst + 13, m31)
        tl.store(dst + 14, m32)
        tl.store(dst + 15, m33)

    h_offs = pid_h2 * BLOCK_H2 + tl.arange(0, BLOCK_H2)
    h_mask = h_offs < H
    tile = tl.load(
        res_ptr + token * K + c4[:, None] * H + h_offs[None, :],
        mask=h_mask[None, :],
        other=0.0,
    ).to(tl.float32)
    acc = tl.sum(tile * pre_vals[:, None], axis=0)
    tl.store(lin_out_ptr + token * H + h_offs, acc.to(tl.bfloat16), mask=h_mask)
    if HAS_SIMPLE_FP8:
        scaled = tl.minimum(tl.maximum(acc * fp8_scale, -448.0), 448.0)
        tl.store(
            fp8_out_ptr + token * H + h_offs,
            scaled.to(fp8_out_ptr.dtype.element_ty),
            mask=h_mask,
        )


@triton.jit
def _post_and_shifted_rmsnorm_kernel(
    x_ptr,
    residual_ptr,
    prev_mix_ptr,
    post_ptr,
    comb_ptr,
    rmsnorm_w_ptr,
    new_res_ptr,
    res_sq_out_ptr,
    lin_buf_ptr,
    y_bf16_ptr,
    y_fp8_ptr,
    sf_ptr,
    sf_stride_m,
    sf_stride_k,
    shared_sf_ptr,
    shared_sf_stride_m,
    shared_sf_stride_k,
    rmsnorm_eps,
    rmsnorm_scale,
    H: tl.constexpr,
    K: tl.constexpr,
    BLOCK_H: tl.constexpr,
    HAS_RMSNORM: tl.constexpr,
    HAS_RMSNORM_SCALE: tl.constexpr,
    HAS_FP8: tl.constexpr,
    HAS_SF: tl.constexpr,
    USE_UE8M0: tl.constexpr,
    HAS_SHARED_SF: tl.constexpr,
    SHARED_BLOCK_M: tl.constexpr,
    HAS_RES_SQ_OUT: tl.constexpr,
    SINGLE_PASS_H: tl.constexpr,
):
    """Prefill (``T > 32``) fused Post-Mix + Shifted Collapse + RMSNorm (+ FP8)."""
    token = tl.program_id(0).to(tl.int64)

    c_base = comb_ptr + token * 16
    p_base = post_ptr + token * 4
    c00 = tl.load(c_base + 0).to(tl.float32)
    c10 = tl.load(c_base + 4).to(tl.float32)
    c20 = tl.load(c_base + 8).to(tl.float32)
    c30 = tl.load(c_base + 12).to(tl.float32)
    c01 = tl.load(c_base + 1).to(tl.float32)
    c11 = tl.load(c_base + 5).to(tl.float32)
    c21 = tl.load(c_base + 9).to(tl.float32)
    c31 = tl.load(c_base + 13).to(tl.float32)
    c02 = tl.load(c_base + 2).to(tl.float32)
    c12 = tl.load(c_base + 6).to(tl.float32)
    c22 = tl.load(c_base + 10).to(tl.float32)
    c32 = tl.load(c_base + 14).to(tl.float32)
    c03 = tl.load(c_base + 3).to(tl.float32)
    c13 = tl.load(c_base + 7).to(tl.float32)
    c23 = tl.load(c_base + 11).to(tl.float32)
    c33 = tl.load(c_base + 15).to(tl.float32)

    p0 = tl.load(p_base + 0).to(tl.float32)
    p1 = tl.load(p_base + 1).to(tl.float32)
    p2 = tl.load(p_base + 2).to(tl.float32)
    p3 = tl.load(p_base + 3).to(tl.float32)

    pm0 = tl.load(prev_mix_ptr + token * 4 + 0).to(tl.float32)
    pm1 = tl.load(prev_mix_ptr + token * 4 + 1).to(tl.float32)
    pm2 = tl.load(prev_mix_ptr + token * 4 + 2).to(tl.float32)
    pm3 = tl.load(prev_mix_ptr + token * 4 + 3).to(tl.float32)

    if SINGLE_PASS_H:
        offs_sp = tl.arange(0, BLOCK_H)
        mask_sp = offs_sp < H
        branch_sp = tl.load(x_ptr + token * H + offs_sp, mask=mask_sp, other=0.0).to(
            tl.float32
        )
        r0_sp = tl.load(
            residual_ptr + token * K + 0 * H + offs_sp, mask=mask_sp, other=0.0
        ).to(tl.float32)
        r1_sp = tl.load(
            residual_ptr + token * K + 1 * H + offs_sp, mask=mask_sp, other=0.0
        ).to(tl.float32)
        r2_sp = tl.load(
            residual_ptr + token * K + 2 * H + offs_sp, mask=mask_sp, other=0.0
        ).to(tl.float32)
        r3_sp = tl.load(
            residual_ptr + token * K + 3 * H + offs_sp, mask=mask_sp, other=0.0
        ).to(tl.float32)

        n0_sp = (
            (((c00 * r0_sp) + (c10 * r1_sp)) + (c20 * r2_sp))
            + (c30 * r3_sp)
            + p0 * branch_sp
        ).to(tl.bfloat16)
        n1_sp = (
            (((c01 * r0_sp) + (c11 * r1_sp)) + (c21 * r2_sp))
            + (c31 * r3_sp)
            + p1 * branch_sp
        ).to(tl.bfloat16)
        n2_sp = (
            (((c02 * r0_sp) + (c12 * r1_sp)) + (c22 * r2_sp))
            + (c32 * r3_sp)
            + p2 * branch_sp
        ).to(tl.bfloat16)
        n3_sp = (
            (((c03 * r0_sp) + (c13 * r1_sp)) + (c23 * r2_sp))
            + (c33 * r3_sp)
            + p3 * branch_sp
        ).to(tl.bfloat16)

        tl.store(new_res_ptr + token * K + 0 * H + offs_sp, n0_sp, mask=mask_sp)
        tl.store(new_res_ptr + token * K + 1 * H + offs_sp, n1_sp, mask=mask_sp)
        tl.store(new_res_ptr + token * K + 2 * H + offs_sp, n2_sp, mask=mask_sp)
        tl.store(new_res_ptr + token * K + 3 * H + offs_sp, n3_sp, mask=mask_sp)

        f0_sp = n0_sp.to(tl.float32)
        f1_sp = n1_sp.to(tl.float32)
        f2_sp = n2_sp.to(tl.float32)
        f3_sp = n3_sp.to(tl.float32)
        if HAS_RES_SQ_OUT:
            res_sq = tl.sum(
                f0_sp * f0_sp + f1_sp * f1_sp + f2_sp * f2_sp + f3_sp * f3_sp,
                axis=0,
            )
            tl.store(res_sq_out_ptr + token, res_sq)

        lin_sp = (((pm0 * f0_sp) + (pm1 * f1_sp)) + (pm2 * f2_sp) + (pm3 * f3_sp)).to(
            tl.bfloat16
        )
        if HAS_RMSNORM:
            lf_sp = lin_sp.to(tl.float32)
            rstd_sp = tl.rsqrt(tl.sum(lf_sp * lf_sp, axis=0) * (1.0 / H) + rmsnorm_eps)
            w_sp = tl.load(rmsnorm_w_ptr + offs_sp, mask=mask_sp, other=0.0).to(
                tl.float32
            )
            yb_sp = (lf_sp * rstd_sp * w_sp).to(tl.bfloat16)
            if HAS_RMSNORM_SCALE:
                yb_sp = (yb_sp.to(tl.float32) * rmsnorm_scale).to(tl.bfloat16)
        else:
            yb_sp = lin_sp

        tl.store(y_bf16_ptr + token * H + offs_sp, yb_sp, mask=mask_sp)
        if HAS_FP8:
            vals_2d = tl.reshape(
                tl.where(mask_sp, yb_sp.to(tl.float32), 0.0), [BLOCK_H // 128, 128]
            )
            amax_grp = tl.maximum(tl.max(tl.abs(vals_2d), axis=1), 1.0e-4)
            qscale_grp = amax_grp * (1.0 / 448.0)
            scaled_2d = vals_2d * (1.0 / qscale_grp)[:, None]
            scaled_flat = tl.reshape(
                tl.minimum(tl.maximum(scaled_2d, -448.0), 448.0), [BLOCK_H]
            )
            tl.store(
                y_fp8_ptr + token * H + offs_sp,
                scaled_flat.to(y_fp8_ptr.dtype.element_ty),
                mask=mask_sp,
            )
            if HAS_SF:
                grp_offs = tl.arange(0, BLOCK_H // 128)
                grp_mask = grp_offs < (H // 128)
                tl.store(
                    sf_ptr + token * sf_stride_m + grp_offs * sf_stride_k,
                    qscale_grp.to(sf_ptr.dtype.element_ty, bitcast=True),
                    mask=grp_mask,
                )
    else:
        lin_sq = tl.zeros((), dtype=tl.float32)
        res_sq_acc = tl.zeros((), dtype=tl.float32)
        offs = tl.arange(0, BLOCK_H)
        for start in range(0, H, BLOCK_H):
            h_offs = start + offs
            h_mask = h_offs < H
            branch = tl.load(x_ptr + token * H + h_offs, mask=h_mask, other=0.0).to(
                tl.float32
            )
            r0 = tl.load(
                residual_ptr + token * K + 0 * H + h_offs, mask=h_mask, other=0.0
            ).to(tl.float32)
            r1 = tl.load(
                residual_ptr + token * K + 1 * H + h_offs, mask=h_mask, other=0.0
            ).to(tl.float32)
            r2 = tl.load(
                residual_ptr + token * K + 2 * H + h_offs, mask=h_mask, other=0.0
            ).to(tl.float32)
            r3 = tl.load(
                residual_ptr + token * K + 3 * H + h_offs, mask=h_mask, other=0.0
            ).to(tl.float32)

            n0_bf = (
                (((c00 * r0) + (c10 * r1)) + (c20 * r2)) + (c30 * r3) + p0 * branch
            ).to(tl.bfloat16)
            n1_bf = (
                (((c01 * r0) + (c11 * r1)) + (c21 * r2)) + (c31 * r3) + p1 * branch
            ).to(tl.bfloat16)
            n2_bf = (
                (((c02 * r0) + (c12 * r1)) + (c22 * r2)) + (c32 * r3) + p2 * branch
            ).to(tl.bfloat16)
            n3_bf = (
                (((c03 * r0) + (c13 * r1)) + (c23 * r2)) + (c33 * r3) + p3 * branch
            ).to(tl.bfloat16)

            tl.store(new_res_ptr + token * K + 0 * H + h_offs, n0_bf, mask=h_mask)
            tl.store(new_res_ptr + token * K + 1 * H + h_offs, n1_bf, mask=h_mask)
            tl.store(new_res_ptr + token * K + 2 * H + h_offs, n2_bf, mask=h_mask)
            tl.store(new_res_ptr + token * K + 3 * H + h_offs, n3_bf, mask=h_mask)

            f0 = n0_bf.to(tl.float32)
            f1 = n1_bf.to(tl.float32)
            f2 = n2_bf.to(tl.float32)
            f3 = n3_bf.to(tl.float32)
            if HAS_RES_SQ_OUT:
                res_sq_acc += tl.sum(f0 * f0 + f1 * f1 + f2 * f2 + f3 * f3, axis=0)

            lin_bf = (((pm0 * f0) + (pm1 * f1)) + (pm2 * f2) + (pm3 * f3)).to(
                tl.bfloat16
            )

            if HAS_RMSNORM:
                tl.store(lin_buf_ptr + token * H + h_offs, lin_bf, mask=h_mask)
                lf = lin_bf.to(tl.float32)
                lin_sq += tl.sum(lf * lf, axis=0)
            else:
                tl.store(y_bf16_ptr + token * H + h_offs, lin_bf, mask=h_mask)

        if HAS_RES_SQ_OUT:
            tl.store(res_sq_out_ptr + token, res_sq_acc)

        if HAS_RMSNORM:
            rstd = tl.rsqrt(lin_sq * (1.0 / H) + rmsnorm_eps)
            for start in range(0, H, 128):
                g_offs = start + tl.arange(0, 128)
                g_mask = g_offs < H
                lf = tl.load(
                    lin_buf_ptr + token * H + g_offs, mask=g_mask, other=0.0
                ).to(tl.float32)
                w = tl.load(rmsnorm_w_ptr + g_offs, mask=g_mask, other=0.0).to(
                    tl.float32
                )
                yb = (lf * rstd * w).to(tl.bfloat16)
                if HAS_RMSNORM_SCALE:
                    yb = (yb.to(tl.float32) * rmsnorm_scale).to(tl.bfloat16)
                tl.store(y_bf16_ptr + token * H + g_offs, yb, mask=g_mask)
                if HAS_FP8:
                    _quantize_and_store_fp8_128(
                        yb.to(tl.float32),
                        token,
                        start // 128,
                        g_offs,
                        g_mask,
                        y_fp8_ptr,
                        H,
                        sf_ptr,
                        sf_stride_m,
                        sf_stride_k,
                        shared_sf_ptr,
                        shared_sf_stride_m,
                        shared_sf_stride_k,
                        HAS_SF=HAS_SF,
                        USE_UE8M0=USE_UE8M0,
                        HAS_SHARED_SF=HAS_SHARED_SF,
                        SHARED_BLOCK_M=SHARED_BLOCK_M,
                    )
        elif HAS_FP8:
            for start in range(0, H, 128):
                g_offs = start + tl.arange(0, 128)
                g_mask = g_offs < H
                yb = tl.load(y_bf16_ptr + token * H + g_offs, mask=g_mask, other=0.0)
                _quantize_and_store_fp8_128(
                    yb.to(tl.float32),
                    token,
                    start // 128,
                    g_offs,
                    g_mask,
                    y_fp8_ptr,
                    H,
                    sf_ptr,
                    sf_stride_m,
                    sf_stride_k,
                    shared_sf_ptr,
                    shared_sf_stride_m,
                    shared_sf_stride_k,
                    HAS_SF=HAS_SF,
                    USE_UE8M0=USE_UE8M0,
                    HAS_SHARED_SF=HAS_SHARED_SF,
                    SHARED_BLOCK_M=SHARED_BLOCK_M,
                )


@triton.jit
def _prenorm_tc_bf16x3_kernel(
    x_ptr,
    fn_ptr,
    prenorm_w_ptr,
    starts_ptr,
    ends_ptr,
    mods_ptr,
    mix_out_ptr,
    sqrsum_out_ptr,
    num_tokens,
    stride_xt,
    stride_fn_j,
    stride_fn_k,
    prenorm_w_offset,
    K: tl.constexpr,
    J: tl.constexpr,
    JP: tl.constexpr,
    BT: tl.constexpr,
    BK: tl.constexpr,
    SPLIT_K: tl.constexpr,
    EVEN_K: tl.constexpr,
    HAS_PRENORM_W: tl.constexpr,
    HAS_MOD_TABLE: tl.constexpr,
):
    """Exact BF16x3 Tensor-Core prenorm GEMM + row sqrsum (with optional Split-K)."""
    pid_t = tl.program_id(0)
    pid_s = tl.program_id(1)

    if HAS_MOD_TABLE:
        t_start = tl.load(starts_ptr + pid_t)
        t_end = tl.load(ends_ptr + pid_t)
        mod_id = tl.load(mods_ptr + pid_t).to(tl.int64)
        toff = t_start + tl.arange(0, BT)
        tmask = toff < t_end
    else:
        mod_id = tl.zeros((), dtype=tl.int64)
        toff = pid_t * BT + tl.arange(0, BT)
        tmask = toff < num_tokens

    joff = tl.arange(0, JP)
    jmask = joff < J

    total_k_tiles = (K + BK - 1) // BK
    tiles_per_split = total_k_tiles // SPLIT_K
    rem_tiles = total_k_tiles % SPLIT_K
    tile_start = pid_s * tiles_per_split + tl.minimum(pid_s, rem_tiles)
    tile_count = tiles_per_split + (pid_s < rem_tiles).to(tl.int32)

    ss = tl.zeros((BT,), dtype=tl.float32)
    acc = tl.zeros((BT, JP), dtype=tl.float32)
    row_ptrs = x_ptr + toff[:, None].to(tl.int64) * stride_xt

    for kt in range(0, tile_count):
        k0 = (tile_start + kt) * BK
        koff = k0 + tl.arange(0, BK)
        if EVEN_K:
            x = tl.load(row_ptrs + koff[None, :], mask=tmask[:, None], other=0.0)
            w_f32 = tl.load(
                fn_ptr
                + joff[:, None].to(tl.int64) * stride_fn_j
                + koff[None, :].to(tl.int64) * stride_fn_k,
                mask=jmask[:, None],
                other=0.0,
            ).to(tl.float32)
            if HAS_PRENORM_W:
                pw = (
                    tl.load(prenorm_w_ptr + mod_id * K + koff).to(tl.float32)
                    + prenorm_w_offset
                )
                w_f32 = w_f32 * pw[None, :]
        else:
            kmask = koff < K
            x = tl.load(
                row_ptrs + koff[None, :],
                mask=tmask[:, None] & kmask[None, :],
                other=0.0,
            )
            w_f32 = tl.load(
                fn_ptr
                + joff[:, None].to(tl.int64) * stride_fn_j
                + koff[None, :].to(tl.int64) * stride_fn_k,
                mask=jmask[:, None] & kmask[None, :],
                other=0.0,
            ).to(tl.float32)
            if HAS_PRENORM_W:
                pw = (
                    tl.load(
                        prenorm_w_ptr + mod_id * K + koff, mask=kmask, other=0.0
                    ).to(tl.float32)
                    + prenorm_w_offset
                )
                w_f32 = w_f32 * pw[None, :]

        xf = x.to(tl.float32)
        ss += tl.sum(xf * xf, axis=1)

        w_hi, w_mid, w_lo = _split_fp32_to_bf16x3(w_f32)
        acc = tl.dot(x, tl.trans(w_hi), acc)
        acc = tl.dot(x, tl.trans(w_mid), acc)
        acc = tl.dot(x, tl.trans(w_lo), acc)

    out_row_base = pid_s.to(tl.int64) * num_tokens + toff.to(tl.int64)
    tl.store(sqrsum_out_ptr + out_row_base, ss, mask=tmask)
    tl.store(
        mix_out_ptr + out_row_base[:, None] * J + joff[None, :],
        acc,
        mask=tmask[:, None] & jmask[None, :],
    )


@triton.jit
def _sinkhorn_mixes_epilogue_kernel(
    mix_part_ptr,
    sqrsum_part_ptr,
    scale_ptr,
    base_ptr,
    prev_out_ptr,
    post_out_ptr,
    comb_out_ptr,
    num_tokens,
    hc_norm_eps,
    hc_pre_eps,
    hc_post_scale,
    sinkhorn_eps,
    K: tl.constexpr,
    SPLIT_K: tl.constexpr,
    REPEAT: tl.constexpr,
    BLOCK_T: tl.constexpr,
    PER_COL_SCALE: tl.constexpr,
    MATRIX_EXP_MODE: tl.constexpr,
    THREE_WAY_SPLIT: tl.constexpr,
):
    """Vectorized ``[BLOCK_T]`` Sinkhorn + sigmoid mix reduction over ``SPLIT_K``."""
    pid_i64 = tl.program_id(0).to(tl.int64)
    toff = pid_i64 * BLOCK_T + tl.arange(0, BLOCK_T)
    tmask = toff < num_tokens
    n_tok = num_tokens + (pid_i64 * 0)

    if THREE_WAY_SPLIT:
        sq = tl.load(sqrsum_part_ptr + toff, mask=tmask, other=0.0)
    else:
        sq = tl.zeros((BLOCK_T,), dtype=tl.float32)
        for s in range(0, SPLIT_K):
            sq += tl.load(sqrsum_part_ptr + s * n_tok + toff, mask=tmask, other=0.0)
    rms = tl.rsqrt(sq * (1.0 / K) + hc_norm_eps)

    if not PER_COL_SCALE:
        sc_pre = tl.load(scale_ptr + 0).to(tl.float32)
        sc_post = tl.load(scale_ptr + 1).to(tl.float32)
        sc_comb = tl.load(scale_ptr + 2).to(tl.float32)

    for c in tl.static_range(4):
        if THREE_WAY_SPLIT:
            r72 = toff * 72
            acc_pre = (
                tl.load(mix_part_ptr + r72 + c, mask=tmask, other=0.0)
                + tl.load(mix_part_ptr + r72 + 24 + c, mask=tmask, other=0.0)
                + tl.load(mix_part_ptr + r72 + 48 + c, mask=tmask, other=0.0)
            )
            acc_post = (
                tl.load(mix_part_ptr + r72 + 4 + c, mask=tmask, other=0.0)
                + tl.load(mix_part_ptr + r72 + 28 + c, mask=tmask, other=0.0)
                + tl.load(mix_part_ptr + r72 + 52 + c, mask=tmask, other=0.0)
            )
        else:
            acc_pre = tl.zeros((BLOCK_T,), dtype=tl.float32)
            acc_post = tl.zeros((BLOCK_T,), dtype=tl.float32)
            for s in range(0, SPLIT_K):
                row_off = (s * n_tok + toff) * 24
                acc_pre += tl.load(mix_part_ptr + row_off + c, mask=tmask, other=0.0)
                acc_post += tl.load(
                    mix_part_ptr + row_off + 4 + c, mask=tmask, other=0.0
                )
        if PER_COL_SCALE:
            s_p = tl.load(scale_ptr + c).to(tl.float32)
            s_q = tl.load(scale_ptr + 4 + c).to(tl.float32)
        else:
            s_p = sc_pre
            s_q = sc_post
        b_p = tl.load(base_ptr + c).to(tl.float32)
        b_q = tl.load(base_ptr + 4 + c).to(tl.float32)
        pre_c = tl.sigmoid(acc_pre * rms * s_p + b_p) + hc_pre_eps
        post_c = tl.sigmoid(acc_post * rms * s_q + b_q) * hc_post_scale
        tl.store(prev_out_ptr + toff * 4 + c, pre_c, mask=tmask)
        tl.store(post_out_ptr + toff * 4 + c, post_c, mask=tmask)

    if THREE_WAY_SPLIT:
        b0 = mix_part_ptr + toff * 72 + 8
        b1 = b0 + 24
        b2 = b0 + 48
        m00 = (
            tl.load(b0 + 0, mask=tmask, other=0.0)
            + tl.load(b1 + 0, mask=tmask, other=0.0)
            + tl.load(b2 + 0, mask=tmask, other=0.0)
        )
        m01 = (
            tl.load(b0 + 1, mask=tmask, other=0.0)
            + tl.load(b1 + 1, mask=tmask, other=0.0)
            + tl.load(b2 + 1, mask=tmask, other=0.0)
        )
        m02 = (
            tl.load(b0 + 2, mask=tmask, other=0.0)
            + tl.load(b1 + 2, mask=tmask, other=0.0)
            + tl.load(b2 + 2, mask=tmask, other=0.0)
        )
        m03 = (
            tl.load(b0 + 3, mask=tmask, other=0.0)
            + tl.load(b1 + 3, mask=tmask, other=0.0)
            + tl.load(b2 + 3, mask=tmask, other=0.0)
        )
        m10 = (
            tl.load(b0 + 4, mask=tmask, other=0.0)
            + tl.load(b1 + 4, mask=tmask, other=0.0)
            + tl.load(b2 + 4, mask=tmask, other=0.0)
        )
        m11 = (
            tl.load(b0 + 5, mask=tmask, other=0.0)
            + tl.load(b1 + 5, mask=tmask, other=0.0)
            + tl.load(b2 + 5, mask=tmask, other=0.0)
        )
        m12 = (
            tl.load(b0 + 6, mask=tmask, other=0.0)
            + tl.load(b1 + 6, mask=tmask, other=0.0)
            + tl.load(b2 + 6, mask=tmask, other=0.0)
        )
        m13 = (
            tl.load(b0 + 7, mask=tmask, other=0.0)
            + tl.load(b1 + 7, mask=tmask, other=0.0)
            + tl.load(b2 + 7, mask=tmask, other=0.0)
        )
        m20 = (
            tl.load(b0 + 8, mask=tmask, other=0.0)
            + tl.load(b1 + 8, mask=tmask, other=0.0)
            + tl.load(b2 + 8, mask=tmask, other=0.0)
        )
        m21 = (
            tl.load(b0 + 9, mask=tmask, other=0.0)
            + tl.load(b1 + 9, mask=tmask, other=0.0)
            + tl.load(b2 + 9, mask=tmask, other=0.0)
        )
        m22 = (
            tl.load(b0 + 10, mask=tmask, other=0.0)
            + tl.load(b1 + 10, mask=tmask, other=0.0)
            + tl.load(b2 + 10, mask=tmask, other=0.0)
        )
        m23 = (
            tl.load(b0 + 11, mask=tmask, other=0.0)
            + tl.load(b1 + 11, mask=tmask, other=0.0)
            + tl.load(b2 + 11, mask=tmask, other=0.0)
        )
        m30 = (
            tl.load(b0 + 12, mask=tmask, other=0.0)
            + tl.load(b1 + 12, mask=tmask, other=0.0)
            + tl.load(b2 + 12, mask=tmask, other=0.0)
        )
        m31 = (
            tl.load(b0 + 13, mask=tmask, other=0.0)
            + tl.load(b1 + 13, mask=tmask, other=0.0)
            + tl.load(b2 + 13, mask=tmask, other=0.0)
        )
        m32 = (
            tl.load(b0 + 14, mask=tmask, other=0.0)
            + tl.load(b1 + 14, mask=tmask, other=0.0)
            + tl.load(b2 + 14, mask=tmask, other=0.0)
        )
        m33 = (
            tl.load(b0 + 15, mask=tmask, other=0.0)
            + tl.load(b1 + 15, mask=tmask, other=0.0)
            + tl.load(b2 + 15, mask=tmask, other=0.0)
        )
    else:
        m00 = tl.zeros((BLOCK_T,), dtype=tl.float32)
        m01 = tl.zeros((BLOCK_T,), dtype=tl.float32)
        m02 = tl.zeros((BLOCK_T,), dtype=tl.float32)
        m03 = tl.zeros((BLOCK_T,), dtype=tl.float32)
        m10 = tl.zeros((BLOCK_T,), dtype=tl.float32)
        m11 = tl.zeros((BLOCK_T,), dtype=tl.float32)
        m12 = tl.zeros((BLOCK_T,), dtype=tl.float32)
        m13 = tl.zeros((BLOCK_T,), dtype=tl.float32)
        m20 = tl.zeros((BLOCK_T,), dtype=tl.float32)
        m21 = tl.zeros((BLOCK_T,), dtype=tl.float32)
        m22 = tl.zeros((BLOCK_T,), dtype=tl.float32)
        m23 = tl.zeros((BLOCK_T,), dtype=tl.float32)
        m30 = tl.zeros((BLOCK_T,), dtype=tl.float32)
        m31 = tl.zeros((BLOCK_T,), dtype=tl.float32)
        m32 = tl.zeros((BLOCK_T,), dtype=tl.float32)
        m33 = tl.zeros((BLOCK_T,), dtype=tl.float32)

        for s in range(0, SPLIT_K):
            src = mix_part_ptr + (s * n_tok + toff) * 24 + 8
            m00 += tl.load(src + 0, mask=tmask, other=0.0)
            m01 += tl.load(src + 1, mask=tmask, other=0.0)
            m02 += tl.load(src + 2, mask=tmask, other=0.0)
            m03 += tl.load(src + 3, mask=tmask, other=0.0)
            m10 += tl.load(src + 4, mask=tmask, other=0.0)
            m11 += tl.load(src + 5, mask=tmask, other=0.0)
            m12 += tl.load(src + 6, mask=tmask, other=0.0)
            m13 += tl.load(src + 7, mask=tmask, other=0.0)
            m20 += tl.load(src + 8, mask=tmask, other=0.0)
            m21 += tl.load(src + 9, mask=tmask, other=0.0)
            m22 += tl.load(src + 10, mask=tmask, other=0.0)
            m23 += tl.load(src + 11, mask=tmask, other=0.0)
            m30 += tl.load(src + 12, mask=tmask, other=0.0)
            m31 += tl.load(src + 13, mask=tmask, other=0.0)
            m32 += tl.load(src + 14, mask=tmask, other=0.0)
            m33 += tl.load(src + 15, mask=tmask, other=0.0)

    if PER_COL_SCALE:
        s00 = tl.load(scale_ptr + 8).to(tl.float32)
        s01 = tl.load(scale_ptr + 9).to(tl.float32)
        s02 = tl.load(scale_ptr + 10).to(tl.float32)
        s03 = tl.load(scale_ptr + 11).to(tl.float32)
        s10 = tl.load(scale_ptr + 12).to(tl.float32)
        s11 = tl.load(scale_ptr + 13).to(tl.float32)
        s12 = tl.load(scale_ptr + 14).to(tl.float32)
        s13 = tl.load(scale_ptr + 15).to(tl.float32)
        s20 = tl.load(scale_ptr + 16).to(tl.float32)
        s21 = tl.load(scale_ptr + 17).to(tl.float32)
        s22 = tl.load(scale_ptr + 18).to(tl.float32)
        s23 = tl.load(scale_ptr + 19).to(tl.float32)
        s30 = tl.load(scale_ptr + 20).to(tl.float32)
        s31 = tl.load(scale_ptr + 21).to(tl.float32)
        s32 = tl.load(scale_ptr + 22).to(tl.float32)
        s33 = tl.load(scale_ptr + 23).to(tl.float32)
    else:
        s00 = sc_comb
        s01 = sc_comb
        s02 = sc_comb
        s03 = sc_comb
        s10 = sc_comb
        s11 = sc_comb
        s12 = sc_comb
        s13 = sc_comb
        s20 = sc_comb
        s21 = sc_comb
        s22 = sc_comb
        s23 = sc_comb
        s30 = sc_comb
        s31 = sc_comb
        s32 = sc_comb
        s33 = sc_comb

    m00 = m00 * rms * s00 + tl.load(base_ptr + 8).to(tl.float32)
    m01 = m01 * rms * s01 + tl.load(base_ptr + 9).to(tl.float32)
    m02 = m02 * rms * s02 + tl.load(base_ptr + 10).to(tl.float32)
    m03 = m03 * rms * s03 + tl.load(base_ptr + 11).to(tl.float32)
    m10 = m10 * rms * s10 + tl.load(base_ptr + 12).to(tl.float32)
    m11 = m11 * rms * s11 + tl.load(base_ptr + 13).to(tl.float32)
    m12 = m12 * rms * s12 + tl.load(base_ptr + 14).to(tl.float32)
    m13 = m13 * rms * s13 + tl.load(base_ptr + 15).to(tl.float32)
    m20 = m20 * rms * s20 + tl.load(base_ptr + 16).to(tl.float32)
    m21 = m21 * rms * s21 + tl.load(base_ptr + 17).to(tl.float32)
    m22 = m22 * rms * s22 + tl.load(base_ptr + 18).to(tl.float32)
    m23 = m23 * rms * s23 + tl.load(base_ptr + 19).to(tl.float32)
    m30 = m30 * rms * s30 + tl.load(base_ptr + 20).to(tl.float32)
    m31 = m31 * rms * s31 + tl.load(base_ptr + 21).to(tl.float32)
    m32 = m32 * rms * s32 + tl.load(base_ptr + 22).to(tl.float32)
    m33 = m33 * rms * s33 + tl.load(base_ptr + 23).to(tl.float32)

    (
        m00,
        m01,
        m02,
        m03,
        m10,
        m11,
        m12,
        m13,
        m20,
        m21,
        m22,
        m23,
        m30,
        m31,
        m32,
        m33,
    ) = _sinkhorn_4x4_step(
        m00,
        m01,
        m02,
        m03,
        m10,
        m11,
        m12,
        m13,
        m20,
        m21,
        m22,
        m23,
        m30,
        m31,
        m32,
        m33,
        REPEAT,
        sinkhorn_eps,
        MATRIX_EXP_MODE,
    )

    dst = comb_out_ptr + toff * 16
    tl.store(dst + 0, m00, mask=tmask)
    tl.store(dst + 1, m01, mask=tmask)
    tl.store(dst + 2, m02, mask=tmask)
    tl.store(dst + 3, m03, mask=tmask)
    tl.store(dst + 4, m10, mask=tmask)
    tl.store(dst + 5, m11, mask=tmask)
    tl.store(dst + 6, m12, mask=tmask)
    tl.store(dst + 7, m13, mask=tmask)
    tl.store(dst + 8, m20, mask=tmask)
    tl.store(dst + 9, m21, mask=tmask)
    tl.store(dst + 10, m22, mask=tmask)
    tl.store(dst + 11, m23, mask=tmask)
    tl.store(dst + 12, m30, mask=tmask)
    tl.store(dst + 13, m31, mask=tmask)
    tl.store(dst + 14, m32, mask=tmask)
    tl.store(dst + 15, m33, mask=tmask)


@triton.jit
def _apply_pre_and_norm_kernel(
    res_ptr,
    pre_mix_ptr,
    rmsnorm_w_ptr,
    lin_buf_ptr,
    y_bf16_ptr,
    y_fp8_ptr,
    sf_ptr,
    sf_stride_m,
    sf_stride_k,
    shared_sf_ptr,
    shared_sf_stride_m,
    shared_sf_stride_k,
    rmsnorm_eps,
    rmsnorm_scale,
    simple_fp8_scale,
    H: tl.constexpr,
    K: tl.constexpr,
    BLOCK_H: tl.constexpr,
    HAS_RMSNORM: tl.constexpr,
    HAS_RMSNORM_SCALE: tl.constexpr,
    HAS_GROUP_FP8: tl.constexpr,
    HAS_SIMPLE_FP8: tl.constexpr,
    HAS_SF: tl.constexpr,
    USE_UE8M0: tl.constexpr,
    HAS_SHARED_SF: tl.constexpr,
    SHARED_BLOCK_M: tl.constexpr,
    SINGLE_PASS_H: tl.constexpr,
):
    """Apply ``pre_mix`` across the 4 streams, plus optional RMSNorm and FP8 cast."""
    token = tl.program_id(0).to(tl.int64)
    pm0 = tl.load(pre_mix_ptr + token * 4 + 0).to(tl.float32)
    pm1 = tl.load(pre_mix_ptr + token * 4 + 1).to(tl.float32)
    pm2 = tl.load(pre_mix_ptr + token * 4 + 2).to(tl.float32)
    pm3 = tl.load(pre_mix_ptr + token * 4 + 3).to(tl.float32)

    if SINGLE_PASS_H:
        offs_sp = tl.arange(0, BLOCK_H)
        mask_sp = offs_sp < H
        r0_sp = tl.load(
            res_ptr + token * K + 0 * H + offs_sp, mask=mask_sp, other=0.0
        ).to(tl.float32)
        r1_sp = tl.load(
            res_ptr + token * K + 1 * H + offs_sp, mask=mask_sp, other=0.0
        ).to(tl.float32)
        r2_sp = tl.load(
            res_ptr + token * K + 2 * H + offs_sp, mask=mask_sp, other=0.0
        ).to(tl.float32)
        r3_sp = tl.load(
            res_ptr + token * K + 3 * H + offs_sp, mask=mask_sp, other=0.0
        ).to(tl.float32)
        acc_sp = ((pm0 * r0_sp) + (pm1 * r1_sp)) + (pm2 * r2_sp) + (pm3 * r3_sp)
        lin_sp = acc_sp.to(tl.bfloat16)
        if HAS_RMSNORM:
            lf_sp = lin_sp.to(tl.float32)
            rstd_sp = tl.rsqrt(tl.sum(lf_sp * lf_sp, axis=0) * (1.0 / H) + rmsnorm_eps)
            w_sp = tl.load(rmsnorm_w_ptr + offs_sp, mask=mask_sp, other=0.0).to(
                tl.float32
            )
            yb_sp = (lf_sp * rstd_sp * w_sp).to(tl.bfloat16)
            if HAS_RMSNORM_SCALE:
                yb_sp = (yb_sp.to(tl.float32) * rmsnorm_scale).to(tl.bfloat16)
        else:
            yb_sp = lin_sp
        tl.store(y_bf16_ptr + token * H + offs_sp, yb_sp, mask=mask_sp)
        if HAS_SIMPLE_FP8:
            base_f = yb_sp.to(tl.float32) if HAS_RMSNORM else acc_sp
            scaled_sp = tl.minimum(tl.maximum(base_f * simple_fp8_scale, -448.0), 448.0)
            tl.store(
                y_fp8_ptr + token * H + offs_sp,
                scaled_sp.to(y_fp8_ptr.dtype.element_ty),
                mask=mask_sp,
            )
        elif HAS_GROUP_FP8:
            vals_2d = tl.reshape(
                tl.where(mask_sp, yb_sp.to(tl.float32), 0.0), [BLOCK_H // 128, 128]
            )
            amax_grp = tl.maximum(tl.max(tl.abs(vals_2d), axis=1), 1.0e-4)
            qscale_grp = amax_grp * (1.0 / 448.0)
            scaled_2d = vals_2d * (1.0 / qscale_grp)[:, None]
            scaled_flat = tl.reshape(
                tl.minimum(tl.maximum(scaled_2d, -448.0), 448.0), [BLOCK_H]
            )
            tl.store(
                y_fp8_ptr + token * H + offs_sp,
                scaled_flat.to(y_fp8_ptr.dtype.element_ty),
                mask=mask_sp,
            )
            if HAS_SF:
                grp_offs = tl.arange(0, BLOCK_H // 128)
                grp_mask = grp_offs < (H // 128)
                tl.store(
                    sf_ptr + token * sf_stride_m + grp_offs * sf_stride_k,
                    qscale_grp.to(sf_ptr.dtype.element_ty, bitcast=True),
                    mask=grp_mask,
                )
    else:
        lin_sq = tl.zeros((), dtype=tl.float32)
        offs = tl.arange(0, BLOCK_H)
        for start in range(0, H, BLOCK_H):
            h_offs = start + offs
            h_mask = h_offs < H
            r0 = tl.load(
                res_ptr + token * K + 0 * H + h_offs, mask=h_mask, other=0.0
            ).to(tl.float32)
            r1 = tl.load(
                res_ptr + token * K + 1 * H + h_offs, mask=h_mask, other=0.0
            ).to(tl.float32)
            r2 = tl.load(
                res_ptr + token * K + 2 * H + h_offs, mask=h_mask, other=0.0
            ).to(tl.float32)
            r3 = tl.load(
                res_ptr + token * K + 3 * H + h_offs, mask=h_mask, other=0.0
            ).to(tl.float32)
            acc = ((pm0 * r0) + (pm1 * r1)) + (pm2 * r2) + (pm3 * r3)
            lin_bf = acc.to(tl.bfloat16)
            if HAS_RMSNORM:
                tl.store(lin_buf_ptr + token * H + h_offs, lin_bf, mask=h_mask)
                lf = lin_bf.to(tl.float32)
                lin_sq += tl.sum(lf * lf, axis=0)
            else:
                tl.store(y_bf16_ptr + token * H + h_offs, lin_bf, mask=h_mask)
                if HAS_SIMPLE_FP8:
                    scaled = tl.minimum(
                        tl.maximum(acc * simple_fp8_scale, -448.0), 448.0
                    )
                    tl.store(
                        y_fp8_ptr + token * H + h_offs,
                        scaled.to(y_fp8_ptr.dtype.element_ty),
                        mask=h_mask,
                    )

        if HAS_RMSNORM:
            rstd = tl.rsqrt(lin_sq * (1.0 / H) + rmsnorm_eps)
            for start in range(0, H, 128):
                g_offs = start + tl.arange(0, 128)
                g_mask = g_offs < H
                lf = tl.load(
                    lin_buf_ptr + token * H + g_offs, mask=g_mask, other=0.0
                ).to(tl.float32)
                w = tl.load(rmsnorm_w_ptr + g_offs, mask=g_mask, other=0.0).to(
                    tl.float32
                )
                yb = (lf * rstd * w).to(tl.bfloat16)
                if HAS_RMSNORM_SCALE:
                    yb = (yb.to(tl.float32) * rmsnorm_scale).to(tl.bfloat16)
                tl.store(y_bf16_ptr + token * H + g_offs, yb, mask=g_mask)
                if HAS_SIMPLE_FP8:
                    scaled = tl.minimum(
                        tl.maximum(yb.to(tl.float32) * simple_fp8_scale, -448.0), 448.0
                    )
                    tl.store(
                        y_fp8_ptr + token * H + g_offs,
                        scaled.to(y_fp8_ptr.dtype.element_ty),
                        mask=g_mask,
                    )
                elif HAS_GROUP_FP8:
                    _quantize_and_store_fp8_128(
                        yb.to(tl.float32),
                        token,
                        start // 128,
                        g_offs,
                        g_mask,
                        y_fp8_ptr,
                        H,
                        sf_ptr,
                        sf_stride_m,
                        sf_stride_k,
                        shared_sf_ptr,
                        shared_sf_stride_m,
                        shared_sf_stride_k,
                        HAS_SF=HAS_SF,
                        USE_UE8M0=USE_UE8M0,
                        HAS_SHARED_SF=HAS_SHARED_SF,
                        SHARED_BLOCK_M=SHARED_BLOCK_M,
                    )
        elif HAS_GROUP_FP8:
            for start in range(0, H, 128):
                g_offs = start + tl.arange(0, 128)
                g_mask = g_offs < H
                yb = tl.load(y_bf16_ptr + token * H + g_offs, mask=g_mask, other=0.0)
                _quantize_and_store_fp8_128(
                    yb.to(tl.float32),
                    token,
                    start // 128,
                    g_offs,
                    g_mask,
                    y_fp8_ptr,
                    H,
                    sf_ptr,
                    sf_stride_m,
                    sf_stride_k,
                    shared_sf_ptr,
                    shared_sf_stride_m,
                    shared_sf_stride_k,
                    HAS_SF=HAS_SF,
                    USE_UE8M0=USE_UE8M0,
                    HAS_SHARED_SF=HAS_SHARED_SF,
                    SHARED_BLOCK_M=SHARED_BLOCK_M,
                )


@triton.jit
def _standalone_sinkhorn_kernel(
    matrix_ptr,
    out_ptr,
    num_tokens,
    sinkhorn_eps,
    REPEAT: tl.constexpr,
    BLOCK_T: tl.constexpr,
    MATRIX_EXP_MODE: tl.constexpr,
):
    """Standalone 4x4 Sinkhorn-Knopp kernel for ``[tokens, 4, 4]`` FP32 tensors."""
    toff = tl.program_id(0).to(tl.int64) * BLOCK_T + tl.arange(0, BLOCK_T)
    tmask = toff < num_tokens
    src = matrix_ptr + toff * 16
    m00 = tl.load(src + 0, mask=tmask, other=0.0)
    m01 = tl.load(src + 1, mask=tmask, other=0.0)
    m02 = tl.load(src + 2, mask=tmask, other=0.0)
    m03 = tl.load(src + 3, mask=tmask, other=0.0)
    m10 = tl.load(src + 4, mask=tmask, other=0.0)
    m11 = tl.load(src + 5, mask=tmask, other=0.0)
    m12 = tl.load(src + 6, mask=tmask, other=0.0)
    m13 = tl.load(src + 7, mask=tmask, other=0.0)
    m20 = tl.load(src + 8, mask=tmask, other=0.0)
    m21 = tl.load(src + 9, mask=tmask, other=0.0)
    m22 = tl.load(src + 10, mask=tmask, other=0.0)
    m23 = tl.load(src + 11, mask=tmask, other=0.0)
    m30 = tl.load(src + 12, mask=tmask, other=0.0)
    m31 = tl.load(src + 13, mask=tmask, other=0.0)
    m32 = tl.load(src + 14, mask=tmask, other=0.0)
    m33 = tl.load(src + 15, mask=tmask, other=0.0)

    (
        m00,
        m01,
        m02,
        m03,
        m10,
        m11,
        m12,
        m13,
        m20,
        m21,
        m22,
        m23,
        m30,
        m31,
        m32,
        m33,
    ) = _sinkhorn_4x4_step(
        m00,
        m01,
        m02,
        m03,
        m10,
        m11,
        m12,
        m13,
        m20,
        m21,
        m22,
        m23,
        m30,
        m31,
        m32,
        m33,
        REPEAT,
        sinkhorn_eps,
        MATRIX_EXP_MODE,
    )
    dst = out_ptr + toff * 16
    tl.store(dst + 0, m00, mask=tmask)
    tl.store(dst + 1, m01, mask=tmask)
    tl.store(dst + 2, m02, mask=tmask)
    tl.store(dst + 3, m03, mask=tmask)
    tl.store(dst + 4, m10, mask=tmask)
    tl.store(dst + 5, m11, mask=tmask)
    tl.store(dst + 6, m12, mask=tmask)
    tl.store(dst + 7, m13, mask=tmask)
    tl.store(dst + 8, m20, mask=tmask)
    tl.store(dst + 9, m21, mask=tmask)
    tl.store(dst + 10, m22, mask=tmask)
    tl.store(dst + 11, m23, mask=tmask)
    tl.store(dst + 12, m30, mask=tmask)
    tl.store(dst + 13, m31, mask=tmask)
    tl.store(dst + 14, m32, mask=tmask)
    tl.store(dst + 15, m33, mask=tmask)


@triton.jit
def _mixes_split_k_kernel(
    x_ptr,
    fn_ptr,
    out_ptr,
    stride_xt,
    stride_fn_j,
    stride_fn_k,
    K: tl.constexpr,
    N: tl.constexpr,
    NP: tl.constexpr,
    SPLIT_K: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    token = tl.program_id(0).to(tl.int64)
    pid_s = tl.program_id(1)
    joff = tl.arange(0, NP)
    jmask = joff < N

    total_tiles = (K + BLOCK_K - 1) // BLOCK_K
    tiles_per_split = total_tiles // SPLIT_K
    rem = total_tiles % SPLIT_K
    t_start = pid_s * tiles_per_split + tl.minimum(pid_s, rem)
    t_count = tiles_per_split + (pid_s < rem).to(tl.int32)

    acc = tl.zeros((NP,), dtype=tl.float32)
    for kt in range(0, t_count):
        koff = (t_start + kt) * BLOCK_K + tl.arange(0, BLOCK_K)
        kmask = koff < K
        xv = tl.load(x_ptr + token * stride_xt + koff, mask=kmask, other=0.0).to(
            tl.float32
        )
        wv = tl.load(
            fn_ptr
            + joff[:, None].to(tl.int64) * stride_fn_j
            + koff[None, :].to(tl.int64) * stride_fn_k,
            mask=jmask[:, None] & kmask[None, :],
            other=0.0,
        ).to(tl.float32)
        acc += tl.sum(wv * xv[None, :], axis=1)

    tl.store(
        out_ptr + (pid_s.to(tl.int64) * tl.num_programs(0) + token) * N + joff,
        acc,
        mask=jmask,
    )


def build_mhc_block_table(
    group_sizes: Sequence[int],
    *,
    block_t: int = MHC_BLOCK_T,
    device: torch.device | str | None = None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Build ``(starts, ends, mods)`` int32 CTA tables where no CTA crosses modalities."""
    resolved = torch.device(device) if device is not None else torch.device("cpu")
    starts: list[int] = []
    ends: list[int] = []
    mods: list[int] = []
    t0 = 0
    for modality, count in enumerate(int(v) for v in group_sizes):
        for off in range(0, count, block_t):
            starts.append(t0 + off)
            ends.append(t0 + min(off + block_t, count))
            mods.append(modality)
        t0 += count
    while len(starts) < 2:
        starts.append(0)
        ends.append(0)
        mods.append(0)
    return (
        torch.tensor(starts, dtype=torch.int32, device=resolved),
        torch.tensor(ends, dtype=torch.int32, device=resolved),
        torch.tensor(mods, dtype=torch.int32, device=resolved),
    )


def mixes_fp32acc(
    x: torch.Tensor,
    fn: torch.Tensor,
    block: Optional[int] = None,
) -> torch.Tensor:
    """Compute ``x.float() @ fn.t()`` in FP32 accumulation without an FP32 GEMM call."""
    tokens, k_dim = x.shape
    n_cols = fn.shape[0]
    if tokens == 0:
        return torch.empty((0, n_cols), device=x.device, dtype=torch.float32)

    x_contig = x if x.stride(-1) == 1 else x.contiguous()
    if tokens > _DECODE_MAX_TOKENS and k_dim >= 64:
        jp = max(16, triton.next_power_of_2(n_cols))
        bk = 256 if (k_dim >= 256 and k_dim % 256 == 0) else 128
        t_blocks = triton.cdiv(tokens, MHC_BLOCK_T)
        split_k = _choose_tc_split_k(t_blocks, k_dim, bk)
        mix_part = torch.empty(
            (split_k, tokens, n_cols), device=x.device, dtype=torch.float32
        )
        sq_part = torch.empty((split_k, tokens), device=x.device, dtype=torch.float32)
        if not try_tl_prenorm_tc_bf16x3(
            x_contig,
            fn,
            mix_part,
            sq_part,
            split_k=split_k,
            has_pw=False,
            pw_tensor=None,
            prenorm_w_offset=0.0,
            modality_table=None,
            block_t=MHC_BLOCK_T,
        ):
            _prenorm_tc_bf16x3_kernel[(t_blocks, split_k)](
                x_contig,
                fn,
                fn,
                sq_part,
                sq_part,
                sq_part,
                mix_part,
                sq_part,
                tokens,
                x_contig.stride(0),
                fn.stride(0),
                fn.stride(1),
                0.0,
                K=k_dim,
                J=n_cols,
                JP=jp,
                BT=MHC_BLOCK_T,
                BK=bk,
                SPLIT_K=split_k,
                EVEN_K=(k_dim % bk == 0),
                HAS_PRENORM_W=False,
                HAS_MOD_TABLE=False,
                num_warps=8 if bk >= 256 else 4,
                num_stages=2,
            )
        return mix_part.squeeze(0) if split_k == 1 else mix_part.sum(dim=0)

    block_k = block or 256
    np2 = max(16, triton.next_power_of_2(n_cols))
    split_k = max(
        1, min(32, _TARGET_MPS // max(tokens, 1), triton.cdiv(k_dim, block_k))
    )
    part = torch.empty((split_k, tokens, n_cols), device=x.device, dtype=torch.float32)
    _mixes_split_k_kernel[(tokens, split_k)](
        x_contig,
        fn,
        part,
        x_contig.stride(0),
        fn.stride(0),
        fn.stride(1),
        K=k_dim,
        N=n_cols,
        NP=np2,
        SPLIT_K=split_k,
        BLOCK_K=block_k,
        num_warps=4,
    )
    return part.squeeze(0) if split_k == 1 else part.sum(dim=0)


def mhc_logits_fused(
    flattened: torch.Tensor,
    fn: torch.Tensor,
    *,
    rms_eps: float = 1e-6,
    prenorm_weight: Optional[torch.Tensor] = None,
    prenorm_weight_offset: float = 0.0,
    modality_table: Optional[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = None,
) -> torch.Tensor:
    """Fused RMS-normalized mHC projection ``rms_norm(flattened) @ fn.t()``.

    Supports both standard DeepSeek mHC (``fn`` shape ``[24, 4*H]``) and
    ``MAGI-2`` single-modality / multi-modality ``(prenorm_weight + offset)``
    prenorm scaling without materializing an FP32 normalized stream copy.
    """
    tokens, k_dim = flattened.shape
    if fn.ndim != 2:
        raise ValueError(f"fn must be 2D, got {tuple(fn.shape)}")
    if fn.shape[1] != k_dim and fn.shape[0] == k_dim:
        fn = fn.t()
    n_cols = fn.shape[0]
    if tokens == 0:
        return torch.empty((0, n_cols), device=flattened.device, dtype=torch.float32)

    x_contig = flattened if flattened.stride(-1) == 1 else flattened.contiguous()
    has_pw = prenorm_weight is not None
    pw_tensor = prenorm_weight.contiguous() if has_pw else fn
    has_mod = modality_table is not None

    can_use_bmm = (
        tokens >= 256
        and not has_mod
        and x_contig.dtype == torch.bfloat16
        and (not has_pw or pw_tensor.numel() == k_dim)
    )
    if can_use_bmm:
        from mate.gemm import bmm as _mate_bmm

        w_bf16x3 = torch.empty(
            (3 * n_cols, k_dim), dtype=torch.bfloat16, device=flattened.device
        )
        if not try_tl_split_fp32_fn_to_bf16x3(
            fn,
            w_bf16x3,
            has_pw=has_pw,
            pw_tensor=pw_tensor if has_pw else None,
            prenorm_w_offset=float(prenorm_weight_offset),
        ):
            _split_fp32_fn_to_bf16x3_kernel[(n_cols, triton.cdiv(k_dim, 512))](
                fn,
                pw_tensor.reshape(k_dim) if has_pw else fn,
                w_bf16x3,
                fn.stride(0),
                fn.stride(1),
                k_dim,
                float(prenorm_weight_offset),
                J=n_cols,
                BLOCK_K=512,
                HAS_PRENORM_W=has_pw,
                num_warps=4,
            )
        sq = torch.empty((tokens,), dtype=torch.float32, device=flattened.device)
        if not try_tl_row_sqrsum_bf16(x_contig, sq):
            _row_sqrsum_bf16_kernel[(tokens,)](
                x_contig,
                sq,
                x_contig.stride(0),
                K=k_dim,
                BLOCK_K=min(1024, max(64, triton.next_power_of_2(k_dim))),
                num_warps=4,
            )
        mix_3 = torch.empty(
            (1, tokens, 3 * n_cols), dtype=torch.float32, device=flattened.device
        )
        _mate_bmm(
            x_contig.unsqueeze(0),
            w_bf16x3.unsqueeze(0),
            mix_3,
            trans_a=False,
            trans_b=True,
            backend="mudnn",
        )
        mix_3_2d = mix_3.squeeze(0)
        mixes = (
            mix_3_2d[:, :n_cols]
            + mix_3_2d[:, n_cols : 2 * n_cols]
            + mix_3_2d[:, 2 * n_cols :]
        )
        inv_rms = torch.rsqrt(sq * (1.0 / float(k_dim)) + float(rms_eps))
        return mixes * inv_rms.unsqueeze(-1)

    jp = max(16, triton.next_power_of_2(n_cols))
    bk = 256 if (k_dim >= 256 and k_dim % 256 == 0) else 128
    if has_mod:
        starts, ends, mods = modality_table
        t_blocks = int(starts.numel())
    else:
        starts = ends = mods = x_contig
        t_blocks = triton.cdiv(tokens, MHC_BLOCK_T)
    split_k = _choose_tc_split_k(t_blocks, k_dim, bk)

    mix_part = torch.empty(
        (split_k, tokens, n_cols), device=flattened.device, dtype=torch.float32
    )
    sq_part = torch.empty(
        (split_k, tokens), device=flattened.device, dtype=torch.float32
    )
    tl_split_k = _choose_tc_split_k(t_blocks, k_dim, 128)
    if split_k == tl_split_k and try_tl_prenorm_tc_bf16x3(
        x_contig,
        fn,
        mix_part,
        sq_part,
        split_k=split_k,
        has_pw=has_pw,
        pw_tensor=pw_tensor if has_pw else None,
        prenorm_w_offset=float(prenorm_weight_offset),
        modality_table=modality_table,
        block_t=MHC_BLOCK_T,
    ):
        pass
    else:
        _prenorm_tc_bf16x3_kernel[(t_blocks, split_k)](
            x_contig,
            fn,
            pw_tensor,
            starts,
            ends,
            mods,
            mix_part,
            sq_part,
            tokens,
            x_contig.stride(0),
            fn.stride(0),
            fn.stride(1),
            float(prenorm_weight_offset),
            K=k_dim,
            J=n_cols,
            JP=jp,
            BT=MHC_BLOCK_T,
            BK=bk,
            SPLIT_K=split_k,
            EVEN_K=(k_dim % bk == 0),
            HAS_PRENORM_W=has_pw,
            HAS_MOD_TABLE=has_mod,
            num_warps=8 if bk >= 256 else 4,
            num_stages=2,
        )
    mixes = mix_part.squeeze(0) if split_k == 1 else mix_part.sum(dim=0)
    sq = sq_part.squeeze(0) if split_k == 1 else sq_part.sum(dim=0)
    inv_rms = torch.rsqrt(sq * (1.0 / float(k_dim)) + float(rms_eps))
    return mixes * inv_rms.unsqueeze(-1)


def mhc_sinkhorn_fused(
    logits: torch.Tensor,
    iterations: int = 20,
    epsilon: float = 1e-12,
    *,
    sinkhorn_mode: str = "row_softmax",
) -> torch.Tensor:
    """Run ``iterations`` of 4x4 Sinkhorn-Knopp in registers."""
    if sinkhorn_mode not in ("row_softmax", "matrix_exp"):
        raise ValueError(
            f"sinkhorn_mode must be 'row_softmax' or 'matrix_exp', got {sinkhorn_mode!r}"
        )
    outer_shape = logits.shape[:-2]
    if logits.shape[-2:] != (4, 4):
        raise ValueError(f"expected [..., 4, 4] logits, got {tuple(logits.shape)}")
    flat = logits.reshape(-1, 4, 4).to(torch.float32).contiguous()
    tokens = flat.shape[0]
    out = torch.empty_like(flat)
    if tokens > 0:
        _standalone_sinkhorn_kernel[(triton.cdiv(tokens, MHC_BLOCK_T),)](
            flat,
            out,
            tokens,
            float(epsilon),
            REPEAT=int(iterations),
            BLOCK_T=MHC_BLOCK_T,
            MATRIX_EXP_MODE=(sinkhorn_mode == "matrix_exp"),
            num_warps=2,
        )
    return out.reshape(*outer_shape, 4, 4)


def mhc_post_mix_fused(
    x: torch.Tensor,
    residual: torch.Tensor,
    post_layer_mix: torch.Tensor,
    comb_res_mix: torch.Tensor,
    *,
    num_streams: int = 4,
    block: Optional[int] = None,
) -> torch.Tensor:
    """Compute ``residual_cur`` across Split-H CTAs in one pass over ``residual``."""
    hc = num_streams
    hidden_size = residual.shape[-1]
    outer_shape = residual.shape[:-2]
    res_flat = residual.reshape(-1, hc * hidden_size).contiguous()
    x_flat = x.reshape(-1, hidden_size).contiguous()
    post_flat = post_layer_mix.reshape(-1, hc).contiguous()
    comb_flat = comb_res_mix.reshape(-1, hc * hc).contiguous()
    tokens = res_flat.shape[0]
    out = torch.empty_like(res_flat)
    if tokens == 0:
        return out.reshape(*outer_shape, hc, hidden_size)

    block_h = block or (
        _choose_split_h_block(tokens, hidden_size)
        if tokens <= _DECODE_MAX_TOKENS
        else 512
    )
    split_h = triton.cdiv(hidden_size, block_h)
    _post_mix_split_h_kernel[(tokens, split_h)](
        x_flat,
        res_flat,
        post_flat,
        comb_flat,
        out,
        x_flat.stride(0),
        res_flat.stride(0),
        out.stride(0),
        H=hidden_size,
        BLOCK_H=block_h,
        num_warps=4,
    )
    return out.reshape(*outer_shape, hc, hidden_size)


def _resolve_sf_args(
    fallback_buf: torch.Tensor,
    y_fp8: Optional[torch.Tensor],
    y_gemm_sf: Optional[torch.Tensor],
    y_routed_sf: Optional[torch.Tensor],
    y_shared_sf: Optional[torch.Tensor],
    shared_sf_block_m: int,
):
    has_fp8 = y_fp8 is not None
    sf_target = y_routed_sf if y_routed_sf is not None else y_gemm_sf
    has_sf = sf_target is not None
    use_ue8m0 = False
    if has_sf:
        e8_dtypes = {torch.int32, torch.uint8}
        e8_fnu = getattr(torch, "float8_e8m0fnu", None)
        if e8_fnu is not None:
            e8_dtypes.add(e8_fnu)
        use_ue8m0 = sf_target.dtype in e8_dtypes
        sf_stride_m = sf_target.stride(0)
        sf_stride_k = sf_target.stride(1)
    else:
        sf_target = fallback_buf
        sf_stride_m = 0
        sf_stride_k = 0

    has_shared = y_shared_sf is not None and shared_sf_block_m > 0
    if has_shared:
        shared_stride_m = y_shared_sf.stride(0)
        shared_stride_k = y_shared_sf.stride(1)
    else:
        y_shared_sf = fallback_buf
        shared_stride_m = 0
        shared_stride_k = 0
        shared_sf_block_m = 128

    fp8_buf = y_fp8 if has_fp8 else fallback_buf
    return (
        has_fp8,
        fp8_buf,
        has_sf,
        sf_target,
        sf_stride_m,
        sf_stride_k,
        use_ue8m0,
        has_shared,
        y_shared_sf,
        shared_stride_m,
        shared_stride_k,
        int(shared_sf_block_m),
    )


def _run_tc_prenorm_and_sinkhorn(
    source_flat: torch.Tensor,
    fn: torch.Tensor,
    mix_scales: torch.Tensor,
    mix_bases: torch.Tensor,
    prev_out: torch.Tensor,
    post_out: torch.Tensor,
    comb_out: torch.Tensor,
    *,
    hc_norm_eps: float,
    hc_pre_eps: float,
    hc_post_scale: float,
    sinkhorn_eps: float,
    num_sinkhorn_iters: int,
    sinkhorn_mode: str,
    prenorm_weight: Optional[torch.Tensor] = None,
    prenorm_weight_offset: float = 0.0,
    modality_table: Optional[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = None,
    sq_precomputed: Optional[torch.Tensor] = None,
) -> None:
    tokens, k_dim = source_flat.shape
    has_pw = prenorm_weight is not None
    pw_tensor = prenorm_weight.contiguous() if has_pw else fn
    has_mod = modality_table is not None

    can_use_bmm = (
        tokens >= 256
        and not has_mod
        and source_flat.dtype == torch.bfloat16
        and (not has_pw or pw_tensor.numel() == k_dim)
    )
    if can_use_bmm:
        from mate.gemm import bmm as _mate_bmm

        src_c = source_flat if source_flat.stride(-1) == 1 else source_flat.contiguous()
        w_bf16x3 = torch.empty(
            (72, k_dim), dtype=torch.bfloat16, device=source_flat.device
        )
        if not try_tl_split_fp32_fn_to_bf16x3(
            fn,
            w_bf16x3,
            has_pw=has_pw,
            pw_tensor=pw_tensor if has_pw else None,
            prenorm_w_offset=float(prenorm_weight_offset),
        ):
            _split_fp32_fn_to_bf16x3_kernel[(24, triton.cdiv(k_dim, 512))](
                fn,
                pw_tensor.reshape(k_dim) if has_pw else fn,
                w_bf16x3,
                fn.stride(0),
                fn.stride(1),
                k_dim,
                float(prenorm_weight_offset),
                J=24,
                BLOCK_K=512,
                HAS_PRENORM_W=has_pw,
                num_warps=4,
            )
        if sq_precomputed is not None:
            sq_buf = sq_precomputed
        else:
            sq_buf = torch.empty(
                (tokens,), dtype=torch.float32, device=source_flat.device
            )
            if not try_tl_row_sqrsum_bf16(src_c, sq_buf):
                _row_sqrsum_bf16_kernel[(tokens,)](
                    src_c,
                    sq_buf,
                    src_c.stride(0),
                    K=k_dim,
                    BLOCK_K=min(1024, max(64, triton.next_power_of_2(k_dim))),
                    num_warps=4,
                )
        mix_3 = torch.empty(
            (1, tokens, 72), dtype=torch.float32, device=source_flat.device
        )
        _mate_bmm(
            src_c.unsqueeze(0),
            w_bf16x3.unsqueeze(0),
            mix_3,
            trans_a=False,
            trans_b=True,
            backend="mudnn",
        )
        if not try_tl_sinkhorn_mixes_epilogue(
            mix_3,
            sq_buf,
            mix_scales,
            mix_bases,
            prev_out,
            post_out,
            comb_out,
            tokens=tokens,
            k_dim=k_dim,
            split_k=1,
            repeat=int(num_sinkhorn_iters),
            matrix_exp_mode=(sinkhorn_mode == "matrix_exp"),
            three_way_split=True,
            hc_norm_eps=float(hc_norm_eps),
            hc_pre_eps=float(hc_pre_eps),
            hc_post_scale=float(hc_post_scale),
            sinkhorn_eps=float(sinkhorn_eps),
        ):
            _sinkhorn_mixes_epilogue_kernel[(triton.cdiv(tokens, MHC_BLOCK_T),)](
                mix_3,
                sq_buf,
                mix_scales,
                mix_bases,
                prev_out,
                post_out,
                comb_out,
                tokens,
                float(hc_norm_eps),
                float(hc_pre_eps),
                float(hc_post_scale),
                float(sinkhorn_eps),
                K=k_dim,
                SPLIT_K=1,
                REPEAT=int(num_sinkhorn_iters),
                BLOCK_T=MHC_BLOCK_T,
                PER_COL_SCALE=(mix_scales.numel() == 24),
                MATRIX_EXP_MODE=(sinkhorn_mode == "matrix_exp"),
                THREE_WAY_SPLIT=True,
                num_warps=2,
            )
        return

    bk = 256 if (k_dim >= 256 and k_dim % 256 == 0) else 128
    if has_mod:
        starts, ends, mods = modality_table
        t_blocks = int(starts.numel())
    else:
        starts = ends = mods = source_flat
        t_blocks = triton.cdiv(tokens, MHC_BLOCK_T)
    split_k = _choose_tc_split_k(t_blocks, k_dim, bk)

    mix_part = torch.empty(
        (split_k, tokens, 24), device=source_flat.device, dtype=torch.float32
    )
    sq_part = torch.empty(
        (split_k, tokens), device=source_flat.device, dtype=torch.float32
    )
    if not try_tl_prenorm_tc_bf16x3(
        source_flat,
        fn,
        mix_part,
        sq_part,
        split_k=split_k,
        has_pw=has_pw,
        pw_tensor=pw_tensor if has_pw else None,
        prenorm_w_offset=float(prenorm_weight_offset),
        modality_table=modality_table,
        block_t=MHC_BLOCK_T,
    ):
        _prenorm_tc_bf16x3_kernel[(t_blocks, split_k)](
            source_flat,
            fn,
            pw_tensor,
            starts,
            ends,
            mods,
            mix_part,
            sq_part,
            tokens,
            source_flat.stride(0),
            fn.stride(0),
            fn.stride(1),
            float(prenorm_weight_offset),
            K=k_dim,
            J=24,
            JP=32,
            BT=MHC_BLOCK_T,
            BK=bk,
            SPLIT_K=split_k,
            EVEN_K=(k_dim % bk == 0),
            HAS_PRENORM_W=has_pw,
            HAS_MOD_TABLE=has_mod,
            num_warps=8 if bk >= 256 else 4,
            num_stages=2,
        )
    if not try_tl_sinkhorn_mixes_epilogue(
        mix_part,
        sq_part,
        mix_scales,
        mix_bases,
        prev_out,
        post_out,
        comb_out,
        tokens=tokens,
        k_dim=k_dim,
        split_k=split_k,
        repeat=int(num_sinkhorn_iters),
        matrix_exp_mode=(sinkhorn_mode == "matrix_exp"),
        three_way_split=False,
        hc_norm_eps=float(hc_norm_eps),
        hc_pre_eps=float(hc_pre_eps),
        hc_post_scale=float(hc_post_scale),
        sinkhorn_eps=float(sinkhorn_eps),
    ):
        _sinkhorn_mixes_epilogue_kernel[(triton.cdiv(tokens, MHC_BLOCK_T),)](
            mix_part,
            sq_part,
            mix_scales,
            mix_bases,
            prev_out,
            post_out,
            comb_out,
            tokens,
            float(hc_norm_eps),
            float(hc_pre_eps),
            float(hc_post_scale),
            float(sinkhorn_eps),
            K=k_dim,
            SPLIT_K=split_k,
            REPEAT=int(num_sinkhorn_iters),
            BLOCK_T=MHC_BLOCK_T,
            PER_COL_SCALE=(mix_scales.numel() == 24),
            MATRIX_EXP_MODE=(sinkhorn_mode == "matrix_exp"),
            THREE_WAY_SPLIT=False,
            num_warps=2,
        )


def mhc_pre_fused(
    residual: torch.Tensor,
    fn: torch.Tensor,
    hc_scale: torch.Tensor,
    hc_base: torch.Tensor,
    rms_eps: float,
    hc_pre_eps: float,
    hc_sinkhorn_eps: float,
    hc_post_mult_value: float,
    sinkhorn_repeat: int,
    block: int = 1024,
    fp8_scale: float | None = None,
    *,
    norm_weight: Optional[torch.Tensor] = None,
    norm_eps: float = 0.0,
    prenorm_weight: Optional[torch.Tensor] = None,
    prenorm_weight_offset: float = 0.0,
    modality_table: Optional[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = None,
    sinkhorn_mode: str = "row_softmax",
) -> (
    tuple[torch.Tensor, torch.Tensor, torch.Tensor]
    | tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]
):
    """Fused mHC pre stage across decode Split-H and prefill Tensor-Core regimes."""
    del block
    hc_mult = residual.shape[-2]
    hidden_size = residual.shape[-1]
    outer_shape = residual.shape[:-2]
    flat = residual.reshape(-1, hc_mult * hidden_size).contiguous()
    tokens = flat.shape[0]
    k_dim = hc_mult * hidden_size
    if fn.shape[1] != k_dim and fn.shape[0] == k_dim:
        fn = fn.t()
    fn_c = fn.contiguous()
    scale_c = hc_scale.contiguous()
    base_c = hc_base.contiguous()

    post = torch.empty((tokens, hc_mult), device=flat.device, dtype=torch.float32)
    comb = torch.empty(
        (tokens, hc_mult, hc_mult), device=flat.device, dtype=torch.float32
    )
    lin = torch.empty((tokens, hidden_size), device=flat.device, dtype=torch.bfloat16)
    has_fp8 = fp8_scale is not None
    fp8_out = (
        torch.empty(
            (tokens, hidden_size), device=flat.device, dtype=torch.float8_e4m3fn
        )
        if has_fp8
        else lin
    )

    if tokens == 0:
        if has_fp8:
            return (
                post.reshape(*outer_shape, hc_mult, 1),
                comb.reshape(*outer_shape, hc_mult, hc_mult),
                lin.reshape(*outer_shape, hidden_size),
                fp8_out.reshape(*outer_shape, hidden_size),
            )
        return (
            post.reshape(*outer_shape, hc_mult, 1),
            comb.reshape(*outer_shape, hc_mult, hc_mult),
            lin.reshape(*outer_shape, hidden_size),
        )

    use_decode = (
        tokens <= _DECODE_MAX_TOKENS
        and norm_weight is None
        and modality_table is None
        and (prenorm_weight is None or prenorm_weight.numel() == k_dim)
    )
    if use_decode:
        block_h1 = _choose_split_h_block(tokens, hidden_size)
        split_h = triton.cdiv(hidden_size, block_h1)
        mix_part = torch.empty(
            (tokens, split_h, 32), device=flat.device, dtype=torch.float32
        )
        sq_part = torch.empty(
            (tokens, split_h), device=flat.device, dtype=torch.float32
        )
        pw_c = (
            prenorm_weight.reshape(k_dim).contiguous()
            if prenorm_weight is not None
            else fn_c
        )
        _decode_stage1_split_h_kernel[(tokens, split_h)](
            flat,
            flat,
            post,
            post,
            comb,
            fn_c,
            pw_c,
            flat,
            lin,
            mix_part,
            sq_part,
            sq_part,
            float(prenorm_weight_offset),
            H=hidden_size,
            K=k_dim,
            SPLIT_H=split_h,
            BLOCK_H=block_h1,
            HAS_POST_STAGE=False,
            PRE_FROM_TRUNK=False,
            HAS_SHIFTED_PREV=False,
            HAS_PRENORM_W=prenorm_weight is not None,
            num_warps=4,
        )
        block_h2 = 128 if hidden_size % 128 == 0 else 64
        if (
            tokens * (hidden_size // block_h2) > _TARGET_MPS * 2
            and hidden_size % 256 == 0
        ):
            block_h2 = 256
        split_h2 = triton.cdiv(hidden_size, block_h2)
        _decode_stage2_nonshifted_kernel[(tokens, split_h2)](
            mix_part,
            sq_part,
            flat,
            scale_c,
            base_c,
            post,
            post,
            comb,
            lin,
            fp8_out,
            float(rms_eps),
            float(hc_pre_eps),
            float(hc_post_mult_value),
            float(hc_sinkhorn_eps),
            float(fp8_scale or 1.0),
            H=hidden_size,
            K=k_dim,
            SPLIT_H=split_h,
            SPLIT_P2=max(1, triton.next_power_of_2(split_h)),
            BLOCK_H2=block_h2,
            REPEAT=int(sinkhorn_repeat),
            PER_COL_SCALE=(scale_c.numel() == 24),
            MATRIX_EXP_MODE=(sinkhorn_mode == "matrix_exp"),
            WRITE_PREV_MIX=False,
            HAS_SIMPLE_FP8=has_fp8,
            num_warps=4,
        )
    else:
        pre_buf = torch.empty(
            (tokens, hc_mult), device=flat.device, dtype=torch.float32
        )
        _run_tc_prenorm_and_sinkhorn(
            flat,
            fn_c,
            scale_c,
            base_c,
            pre_buf,
            post,
            comb,
            hc_norm_eps=rms_eps,
            hc_pre_eps=hc_pre_eps,
            hc_post_scale=hc_post_mult_value,
            sinkhorn_eps=hc_sinkhorn_eps,
            num_sinkhorn_iters=sinkhorn_repeat,
            sinkhorn_mode=sinkhorn_mode,
            prenorm_weight=prenorm_weight,
            prenorm_weight_offset=prenorm_weight_offset,
            modality_table=modality_table,
        )
        single_pass_h = hidden_size <= 8192 and hidden_size % 128 == 0
        lin_scratch = (
            torch.empty((tokens, hidden_size), device=flat.device, dtype=torch.bfloat16)
            if (norm_weight is not None and not single_pass_h)
            else lin
        )
        nw_buf = norm_weight.contiguous() if norm_weight is not None else lin
        if not (
            norm_weight is not None
            and not has_fp8
            and try_tl_apply_pre_with_rmsnorm(
                flat,
                pre_buf,
                nw_buf,
                lin,
                hidden_size=hidden_size,
                eps=float(norm_eps),
            )
        ):
            apply_bh = (
                max(128, triton.next_power_of_2(hidden_size))
                if single_pass_h
                else min(512, max(64, triton.next_power_of_2(hidden_size)))
            )
            apply_warps = (16 if apply_bh >= 4096 else 8) if single_pass_h else 4
            _apply_pre_and_norm_kernel[(tokens,)](
                flat,
                pre_buf,
                nw_buf,
                lin_scratch,
                lin,
                fp8_out,
                lin,
                0,
                0,
                lin,
                0,
                0,
                float(norm_eps),
                1.0,
                float(fp8_scale or 1.0),
                H=hidden_size,
                K=k_dim,
                BLOCK_H=apply_bh,
                HAS_RMSNORM=norm_weight is not None,
                HAS_RMSNORM_SCALE=False,
                HAS_GROUP_FP8=False,
                HAS_SIMPLE_FP8=has_fp8,
                HAS_SF=False,
                USE_UE8M0=False,
                HAS_SHARED_SF=False,
                SHARED_BLOCK_M=128,
                SINGLE_PASS_H=single_pass_h,
                num_warps=apply_warps,
            )

    if has_fp8:
        return (
            post.reshape(*outer_shape, hc_mult, 1),
            comb.reshape(*outer_shape, hc_mult, hc_mult),
            lin.reshape(*outer_shape, hidden_size),
            fp8_out.reshape(*outer_shape, hidden_size),
        )
    return (
        post.reshape(*outer_shape, hc_mult, 1),
        comb.reshape(*outer_shape, hc_mult, hc_mult),
        lin.reshape(*outer_shape, hidden_size),
    )


def mhc_fused_post_pre_fused(
    x: torch.Tensor,
    residual: torch.Tensor,
    post_layer_mix: torch.Tensor,
    comb_res_mix: torch.Tensor,
    fn: torch.Tensor,
    hc_scale: torch.Tensor,
    hc_base: torch.Tensor,
    *,
    num_streams: int = 4,
    rms_eps: float = 0.0,
    hc_pre_eps: float = 0.0,
    hc_sinkhorn_eps: float = 0.0,
    hc_post_mult_value: float = 2.0,
    sinkhorn_repeat: int = 20,
    pre_from_trunk: bool = False,
    norm_weight: Optional[torch.Tensor] = None,
    norm_eps: float = 0.0,
    prenorm_weight: Optional[torch.Tensor] = None,
    prenorm_weight_offset: float = 0.0,
    modality_table: Optional[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = None,
    sinkhorn_mode: str = "row_softmax",
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Fused non-shifted ``post + pre (+ optional RMSNorm)`` stage."""
    hc_mult = num_streams
    hidden_size = residual.shape[-1]
    outer_shape = residual.shape[:-2]
    res_flat = residual.reshape(-1, hc_mult * hidden_size).contiguous()
    x_flat = x.reshape(-1, hidden_size).contiguous()
    post_in = post_layer_mix.reshape(-1, hc_mult).contiguous()
    comb_in = comb_res_mix.reshape(-1, hc_mult * hc_mult).contiguous()
    tokens = res_flat.shape[0]
    k_dim = hc_mult * hidden_size
    if fn.shape[1] != k_dim and fn.shape[0] == k_dim:
        fn = fn.t()
    fn_c = fn.contiguous()
    scale_c = hc_scale.contiguous()
    base_c = hc_base.contiguous()

    new_res = torch.empty_like(res_flat)
    post_out = torch.empty(
        (tokens, hc_mult), device=res_flat.device, dtype=torch.float32
    )
    comb_out = torch.empty(
        (tokens, hc_mult, hc_mult), device=res_flat.device, dtype=torch.float32
    )
    lin_out = torch.empty(
        (tokens, hidden_size), device=res_flat.device, dtype=torch.bfloat16
    )
    if tokens == 0:
        return (
            new_res.reshape(*outer_shape, hc_mult, hidden_size),
            post_out.reshape(*outer_shape, hc_mult, 1),
            comb_out.reshape(*outer_shape, hc_mult, hc_mult),
            lin_out.reshape(*outer_shape, hidden_size),
        )

    use_decode = (
        tokens <= _DECODE_MAX_TOKENS
        and norm_weight is None
        and modality_table is None
        and (prenorm_weight is None or prenorm_weight.numel() == k_dim)
    )
    if use_decode:
        block_h1 = _choose_split_h_block(tokens, hidden_size)
        split_h = triton.cdiv(hidden_size, block_h1)
        mix_part = torch.empty(
            (tokens, split_h, 32), device=res_flat.device, dtype=torch.float32
        )
        sq_part = torch.empty(
            (tokens, split_h), device=res_flat.device, dtype=torch.float32
        )
        pw_c = (
            prenorm_weight.reshape(k_dim).contiguous()
            if prenorm_weight is not None
            else fn_c
        )
        _decode_stage1_split_h_kernel[(tokens, split_h)](
            x_flat,
            res_flat,
            post_in,
            post_in,
            comb_in,
            fn_c,
            pw_c,
            new_res,
            lin_out,
            mix_part,
            sq_part,
            sq_part,
            float(prenorm_weight_offset),
            H=hidden_size,
            K=k_dim,
            SPLIT_H=split_h,
            BLOCK_H=block_h1,
            HAS_POST_STAGE=True,
            PRE_FROM_TRUNK=pre_from_trunk,
            HAS_SHIFTED_PREV=False,
            HAS_PRENORM_W=prenorm_weight is not None,
            num_warps=4,
        )
        block_h2 = 128 if hidden_size % 128 == 0 else 64
        if (
            tokens * (hidden_size // block_h2) > _TARGET_MPS * 2
            and hidden_size % 256 == 0
        ):
            block_h2 = 256
        split_h2 = triton.cdiv(hidden_size, block_h2)
        _decode_stage2_nonshifted_kernel[(tokens, split_h2)](
            mix_part,
            sq_part,
            new_res,
            scale_c,
            base_c,
            post_out,
            post_out,
            comb_out,
            lin_out,
            lin_out,
            float(rms_eps),
            float(hc_pre_eps),
            float(hc_post_mult_value),
            float(hc_sinkhorn_eps),
            1.0,
            H=hidden_size,
            K=k_dim,
            SPLIT_H=split_h,
            SPLIT_P2=max(1, triton.next_power_of_2(split_h)),
            BLOCK_H2=block_h2,
            REPEAT=int(sinkhorn_repeat),
            PER_COL_SCALE=(scale_c.numel() == 24),
            MATRIX_EXP_MODE=(sinkhorn_mode == "matrix_exp"),
            WRITE_PREV_MIX=False,
            HAS_SIMPLE_FP8=False,
            num_warps=4,
        )
    else:
        sq_precomputed: Optional[torch.Tensor] = None
        if tokens >= 256 and modality_table is None:
            sq_precomputed = torch.empty(
                (tokens,), device=res_flat.device, dtype=torch.float32
            )
            if not try_tl_post_mix_token_sqrsum(
                x_flat,
                res_flat,
                post_in,
                comb_in,
                new_res,
                sq_precomputed,
                hidden_size=hidden_size,
                pre_from_trunk=pre_from_trunk,
            ):
                _post_mix_token_sqrsum_kernel[(tokens,)](
                    x_flat,
                    res_flat,
                    post_in,
                    comb_in,
                    new_res,
                    sq_precomputed,
                    H=hidden_size,
                    K=k_dim,
                    BLOCK_H=min(1024, max(64, triton.next_power_of_2(hidden_size))),
                    PRE_FROM_TRUNK=pre_from_trunk,
                    num_warps=4,
                )
        else:
            residual_cur = mhc_post_mix_fused(
                x_flat,
                res_flat.reshape(tokens, hc_mult, hidden_size),
                post_in,
                comb_in,
            )
            new_res = residual_cur.reshape(tokens, k_dim)
        source_flat = res_flat if pre_from_trunk else new_res
        pre_buf = torch.empty(
            (tokens, hc_mult), device=res_flat.device, dtype=torch.float32
        )
        _run_tc_prenorm_and_sinkhorn(
            source_flat,
            fn_c,
            scale_c,
            base_c,
            pre_buf,
            post_out,
            comb_out,
            hc_norm_eps=rms_eps,
            hc_pre_eps=hc_pre_eps,
            hc_post_scale=hc_post_mult_value,
            sinkhorn_eps=hc_sinkhorn_eps,
            num_sinkhorn_iters=sinkhorn_repeat,
            sinkhorn_mode=sinkhorn_mode,
            prenorm_weight=prenorm_weight,
            prenorm_weight_offset=prenorm_weight_offset,
            modality_table=modality_table,
            sq_precomputed=sq_precomputed,
        )
        single_pass_h = hidden_size <= 8192 and hidden_size % 128 == 0
        lin_scratch = (
            torch.empty(
                (tokens, hidden_size), device=res_flat.device, dtype=torch.bfloat16
            )
            if (norm_weight is not None and not single_pass_h)
            else lin_out
        )
        nw_buf = norm_weight.contiguous() if norm_weight is not None else lin_out
        if not (
            norm_weight is not None
            and try_tl_apply_pre_with_rmsnorm(
                new_res,
                pre_buf,
                nw_buf,
                lin_out,
                hidden_size=hidden_size,
                eps=float(norm_eps),
            )
        ):
            apply_bh = (
                max(128, triton.next_power_of_2(hidden_size))
                if single_pass_h
                else min(512, max(64, triton.next_power_of_2(hidden_size)))
            )
            apply_warps = (16 if apply_bh >= 4096 else 8) if single_pass_h else 4
            _apply_pre_and_norm_kernel[(tokens,)](
                new_res,
                pre_buf,
                nw_buf,
                lin_scratch,
                lin_out,
                lin_out,
                lin_out,
                0,
                0,
                lin_out,
                0,
                0,
                float(norm_eps),
                1.0,
                1.0,
                H=hidden_size,
                K=k_dim,
                BLOCK_H=apply_bh,
                HAS_RMSNORM=norm_weight is not None,
                HAS_RMSNORM_SCALE=False,
                HAS_GROUP_FP8=False,
                HAS_SIMPLE_FP8=False,
                HAS_SF=False,
                USE_UE8M0=False,
                HAS_SHARED_SF=False,
                SHARED_BLOCK_M=128,
                SINGLE_PASS_H=single_pass_h,
                num_warps=apply_warps,
            )

    return (
        new_res.reshape(*outer_shape, hc_mult, hidden_size),
        post_out.reshape(*outer_shape, hc_mult, 1),
        comb_out.reshape(*outer_shape, hc_mult, hc_mult),
        lin_out.reshape(*outer_shape, hidden_size),
    )


def mega_mhc_fused(
    x: torch.Tensor,
    residual: torch.Tensor,
    shifted_prev_mix: Optional[torch.Tensor],
    post_mix: torch.Tensor,
    comb_res_mix: torch.Tensor,
    fn: torch.Tensor,
    mix_scales: torch.Tensor,
    mix_bases: torch.Tensor,
    *,
    hc_mult: int = 4,
    hc_norm_eps: float = 1e-6,
    hc_pre_eps: float = 0.0,
    hc_post_scale: float = 2.0,
    sinkhorn_eps: float = 1e-12,
    num_sinkhorn_iters: int = 20,
    rmsnorm_weight: Optional[torch.Tensor] = None,
    rmsnorm_eps: float = 1e-6,
    rmsnorm_scale: float = 1.0,
    new_residual: Optional[torch.Tensor] = None,
    new_prev_mix: Optional[torch.Tensor] = None,
    new_post_mix: Optional[torch.Tensor] = None,
    new_comb_res_mix: Optional[torch.Tensor] = None,
    y_bf16: Optional[torch.Tensor] = None,
    y_fp8: Optional[torch.Tensor] = None,
    y_gemm_sf: Optional[torch.Tensor] = None,
    y_routed_sf: Optional[torch.Tensor] = None,
    y_shared_sf: Optional[torch.Tensor] = None,
    shared_sf_block_m: int = 0,
    sinkhorn_mode: str = "row_softmax",
    prenorm_weight: Optional[torch.Tensor] = None,
    prenorm_weight_offset: float = 0.0,
    modality_table: Optional[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Fused DeepGEMM ``mega_mhc`` implementation for both shifted and non-shifted seams."""
    tokens, hidden_size = x.shape
    k_dim = hc_mult * hidden_size
    if fn.shape[1] != k_dim and fn.shape[0] == k_dim:
        fn = fn.t()
    fn_c = fn.contiguous()
    scale_c = mix_scales.contiguous()
    base_c = mix_bases.contiguous()
    x_c = x.contiguous()
    res_c = residual.reshape(tokens, k_dim).contiguous()
    post_c = post_mix.reshape(tokens, hc_mult).contiguous()
    comb_c = comb_res_mix.reshape(tokens, hc_mult * hc_mult).contiguous()

    res_out = (
        new_residual
        if new_residual is not None and new_residual.is_contiguous()
        else torch.empty(
            (tokens, hc_mult, hidden_size), dtype=residual.dtype, device=x.device
        )
    )
    prev_out = (
        new_prev_mix
        if new_prev_mix is not None and new_prev_mix.is_contiguous()
        else torch.empty(
            new_prev_mix.shape if new_prev_mix is not None else (tokens, hc_mult),
            dtype=torch.float32,
            device=x.device,
        )
    )
    post_out = (
        new_post_mix
        if new_post_mix is not None and new_post_mix.is_contiguous()
        else torch.empty(
            new_post_mix.shape if new_post_mix is not None else (tokens, hc_mult, 1),
            dtype=torch.float32,
            device=x.device,
        )
    )
    comb_out = (
        new_comb_res_mix
        if new_comb_res_mix is not None and new_comb_res_mix.is_contiguous()
        else torch.empty(
            (tokens, hc_mult, hc_mult), dtype=torch.float32, device=x.device
        )
    )
    y_out = (
        y_bf16
        if y_bf16 is not None and y_bf16.is_contiguous()
        else torch.empty((tokens, hidden_size), dtype=torch.bfloat16, device=x.device)
    )

    if tokens > 0:
        (
            has_fp8,
            fp8_buf,
            has_sf,
            sf_target,
            sf_stride_m,
            sf_stride_k,
            use_ue8m0,
            has_shared,
            shared_target,
            shared_stride_m,
            shared_stride_k,
            resolved_shared_bm,
        ) = _resolve_sf_args(
            y_out, y_fp8, y_gemm_sf, y_routed_sf, y_shared_sf, shared_sf_block_m
        )
        has_norm = rmsnorm_weight is not None
        nw_c = rmsnorm_weight.contiguous() if has_norm else y_out
        has_norm_scale = float(rmsnorm_scale) != 1.0

        use_decode = (
            tokens <= _DECODE_MAX_TOKENS
            and shifted_prev_mix is not None
            and hidden_size % 128 == 0
            and modality_table is None
            and (prenorm_weight is None or prenorm_weight.numel() == k_dim)
        )
        if use_decode:
            prev_in = shifted_prev_mix.reshape(tokens, hc_mult).contiguous()
            block_h1 = _choose_split_h_block(tokens, hidden_size)
            split_h = triton.cdiv(hidden_size, block_h1)
            lin_buf = torch.empty(
                (tokens, hidden_size), device=x.device, dtype=torch.bfloat16
            )
            mix_part = torch.empty(
                (tokens, split_h, 32), device=x.device, dtype=torch.float32
            )
            sq_part = torch.empty(
                (tokens, split_h), device=x.device, dtype=torch.float32
            )
            lin_sq_part = torch.empty(
                (tokens, split_h), device=x.device, dtype=torch.float32
            )
            pw_c = (
                prenorm_weight.reshape(k_dim).contiguous()
                if prenorm_weight is not None
                else fn_c
            )
            _decode_stage1_split_h_kernel[(tokens, split_h)](
                x_c,
                res_c,
                prev_in,
                post_c,
                comb_c,
                fn_c,
                pw_c,
                res_out.view(tokens, k_dim),
                lin_buf,
                mix_part,
                sq_part,
                lin_sq_part,
                float(prenorm_weight_offset),
                H=hidden_size,
                K=k_dim,
                SPLIT_H=split_h,
                BLOCK_H=block_h1,
                HAS_POST_STAGE=True,
                PRE_FROM_TRUNK=False,
                HAS_SHIFTED_PREV=True,
                HAS_PRENORM_W=prenorm_weight is not None,
                num_warps=4,
            )
            block_h2 = 128
            if (
                not has_fp8
                and tokens * (hidden_size // 128) > _TARGET_MPS * 2
                and hidden_size % 256 == 0
            ):
                block_h2 = 256
            split_h2 = hidden_size // block_h2
            _decode_stage2_shifted_kernel[(tokens, split_h2)](
                mix_part,
                sq_part,
                lin_buf,
                lin_sq_part,
                scale_c,
                base_c,
                nw_c,
                prev_out.view(tokens, hc_mult),
                post_out.view(tokens, hc_mult),
                comb_out.view(tokens, hc_mult * hc_mult),
                y_out,
                fp8_buf,
                sf_target,
                sf_stride_m,
                sf_stride_k,
                shared_target,
                shared_stride_m,
                shared_stride_k,
                float(hc_norm_eps),
                float(hc_pre_eps),
                float(hc_post_scale),
                float(sinkhorn_eps),
                float(rmsnorm_eps),
                float(rmsnorm_scale),
                H=hidden_size,
                K=k_dim,
                SPLIT_H=split_h,
                SPLIT_P2=max(1, triton.next_power_of_2(split_h)),
                BLOCK_H2=block_h2,
                REPEAT=int(num_sinkhorn_iters),
                PER_COL_SCALE=(scale_c.numel() == 24),
                MATRIX_EXP_MODE=(sinkhorn_mode == "matrix_exp"),
                HAS_RMSNORM=has_norm,
                HAS_RMSNORM_SCALE=has_norm_scale,
                HAS_FP8=has_fp8,
                HAS_SF=has_sf,
                USE_UE8M0=use_ue8m0,
                HAS_SHARED_SF=has_shared,
                SHARED_BLOCK_M=resolved_shared_bm,
                num_warps=4,
            )
        elif shifted_prev_mix is not None:
            prev_in = shifted_prev_mix.reshape(tokens, hc_mult).contiguous()
            need_res_sq = tokens >= 256 and modality_table is None
            res_sq_buf = (
                torch.empty((tokens,), device=x.device, dtype=torch.float32)
                if need_res_sq
                else prev_out
            )
            single_pass_h = (
                hidden_size <= 8192
                and hidden_size % 128 == 0
                and not use_ue8m0
                and not has_shared
            )
            lin_buf = (
                torch.empty(
                    (tokens, hidden_size), device=x.device, dtype=torch.bfloat16
                )
                if (has_norm and not single_pass_h)
                else y_out
            )
            post_bh = (
                max(128, triton.next_power_of_2(hidden_size))
                if single_pass_h
                else min(512, max(64, triton.next_power_of_2(hidden_size)))
            )
            post_warps = (16 if post_bh >= 4096 else 8) if single_pass_h else 4
            _post_and_shifted_rmsnorm_kernel[(tokens,)](
                x_c,
                res_c,
                prev_in,
                post_c,
                comb_c,
                nw_c,
                res_out.view(tokens, k_dim),
                res_sq_buf,
                lin_buf,
                y_out,
                fp8_buf,
                sf_target,
                sf_stride_m,
                sf_stride_k,
                shared_target,
                shared_stride_m,
                shared_stride_k,
                float(rmsnorm_eps),
                float(rmsnorm_scale),
                H=hidden_size,
                K=k_dim,
                BLOCK_H=post_bh,
                HAS_RMSNORM=has_norm,
                HAS_RMSNORM_SCALE=has_norm_scale,
                HAS_FP8=has_fp8,
                HAS_SF=has_sf,
                USE_UE8M0=use_ue8m0,
                HAS_SHARED_SF=has_shared,
                SHARED_BLOCK_M=resolved_shared_bm,
                HAS_RES_SQ_OUT=need_res_sq,
                SINGLE_PASS_H=single_pass_h,
                num_warps=post_warps,
            )
            _run_tc_prenorm_and_sinkhorn(
                res_out.view(tokens, k_dim),
                fn_c,
                scale_c,
                base_c,
                prev_out.view(tokens, hc_mult),
                post_out.view(tokens, hc_mult),
                comb_out.view(tokens, hc_mult * hc_mult),
                hc_norm_eps=hc_norm_eps,
                hc_pre_eps=hc_pre_eps,
                hc_post_scale=hc_post_scale,
                sinkhorn_eps=sinkhorn_eps,
                num_sinkhorn_iters=num_sinkhorn_iters,
                sinkhorn_mode=sinkhorn_mode,
                prenorm_weight=prenorm_weight,
                prenorm_weight_offset=prenorm_weight_offset,
                modality_table=modality_table,
                sq_precomputed=res_sq_buf if need_res_sq else None,
            )
        else:
            # Non-shifted mega_mhc (e.g. deepinfer with prev_pre_mix=None).
            ns_sq_buf: Optional[torch.Tensor] = None
            if tokens >= 256 and modality_table is None:
                ns_sq_buf = torch.empty((tokens,), device=x.device, dtype=torch.float32)
                if not try_tl_post_mix_token_sqrsum(
                    x_c,
                    res_c,
                    post_c,
                    comb_c,
                    res_out.view(tokens, k_dim),
                    ns_sq_buf,
                    hidden_size=hidden_size,
                    pre_from_trunk=False,
                ):
                    _post_mix_token_sqrsum_kernel[(tokens,)](
                        x_c,
                        res_c,
                        post_c,
                        comb_c,
                        res_out.view(tokens, k_dim),
                        ns_sq_buf,
                        H=hidden_size,
                        K=k_dim,
                        BLOCK_H=min(1024, max(64, triton.next_power_of_2(hidden_size))),
                        PRE_FROM_TRUNK=False,
                        num_warps=4,
                    )
            else:
                packed_res = mhc_post_mix_fused(
                    x_c, res_c.view(tokens, hc_mult, hidden_size), post_c, comb_c
                )
                res_out.copy_(packed_res)
            _run_tc_prenorm_and_sinkhorn(
                res_out.view(tokens, k_dim),
                fn_c,
                scale_c,
                base_c,
                prev_out.view(tokens, hc_mult),
                post_out.view(tokens, hc_mult),
                comb_out.view(tokens, hc_mult * hc_mult),
                hc_norm_eps=hc_norm_eps,
                hc_pre_eps=hc_pre_eps,
                hc_post_scale=hc_post_scale,
                sinkhorn_eps=sinkhorn_eps,
                num_sinkhorn_iters=num_sinkhorn_iters,
                sinkhorn_mode=sinkhorn_mode,
                prenorm_weight=prenorm_weight,
                prenorm_weight_offset=prenorm_weight_offset,
                modality_table=modality_table,
                sq_precomputed=ns_sq_buf,
            )
            single_pass_h = (
                hidden_size <= 8192
                and hidden_size % 128 == 0
                and not use_ue8m0
                and not has_shared
            )
            lin_buf = (
                torch.empty(
                    (tokens, hidden_size), device=x.device, dtype=torch.bfloat16
                )
                if (has_norm and not single_pass_h)
                else y_out
            )
            if not (
                has_norm
                and not has_norm_scale
                and not has_fp8
                and not has_sf
                and not has_shared
                and try_tl_apply_pre_with_rmsnorm(
                    res_out.view(tokens, k_dim),
                    prev_out.view(tokens, hc_mult),
                    nw_c,
                    y_out,
                    hidden_size=hidden_size,
                    eps=float(rmsnorm_eps),
                )
            ):
                apply_bh = (
                    max(128, triton.next_power_of_2(hidden_size))
                    if single_pass_h
                    else min(512, max(64, triton.next_power_of_2(hidden_size)))
                )
                apply_warps = (16 if apply_bh >= 4096 else 8) if single_pass_h else 4
                _apply_pre_and_norm_kernel[(tokens,)](
                    res_out.view(tokens, k_dim),
                    prev_out.view(tokens, hc_mult),
                    nw_c,
                    lin_buf,
                    y_out,
                    fp8_buf,
                    sf_target,
                    sf_stride_m,
                    sf_stride_k,
                    shared_target,
                    shared_stride_m,
                    shared_stride_k,
                    float(rmsnorm_eps),
                    float(rmsnorm_scale),
                    1.0,
                    H=hidden_size,
                    K=k_dim,
                    BLOCK_H=apply_bh,
                    HAS_RMSNORM=has_norm,
                    HAS_RMSNORM_SCALE=has_norm_scale,
                    HAS_GROUP_FP8=has_fp8,
                    HAS_SIMPLE_FP8=False,
                    HAS_SF=has_sf,
                    USE_UE8M0=use_ue8m0,
                    HAS_SHARED_SF=has_shared,
                    SHARED_BLOCK_M=resolved_shared_bm,
                    SINGLE_PASS_H=single_pass_h,
                    num_warps=apply_warps,
                )

    for produced, target in (
        (res_out, new_residual),
        (prev_out, new_prev_mix),
        (post_out, new_post_mix),
        (comb_out, new_comb_res_mix),
        (y_out, y_bf16),
    ):
        if target is not None and target.data_ptr() != produced.data_ptr():
            target.copy_(produced.reshape(target.shape))

    return res_out, prev_out, post_out, comb_out, y_out
