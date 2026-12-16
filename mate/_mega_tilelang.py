# SPDX-License-Identifier: Apache-2.0
"""TileLang MUSA (mp_31+) kernels for hot MEGA-MHC stages.

Replaces selected Triton kernels in ``mate.mega_mhc_kernel`` where TileLang's
explicit register/shared-memory layout and ``mcc`` scheduling flags outperform
Triton on MTT S5000 (``mp_31``) cold-L2 benchmarks while preserving a strict
1-kernel-launch wrapper budget and ``torch.musa.MUSAGraph`` capture safety:

* ``try_tl_sinkhorn_mixes_epilogue``: ``1.40x`` faster on ``matrix_exp`` (MAGI-2)
  and ``1.11x`` faster on ``row_softmax`` (DeepSeek-V4) via shared-memory
  ``scales``/``bases`` staging and 1-thread-per-token 16-register 4x4 Sinkhorn.
* ``try_tl_prenorm_tc_bf16x3``: ``1.15x`` faster on multimodal ``BF16x3``
  Tensor-Core prenorm + ``sqrsum`` via ``T.vectorized`` staging + ``T.gemm``.
* ``try_tl_split_fp32_fn_to_bf16x3``: ``1.43x`` faster exact 3-term ``BF16x3``
  weight decomposition without intermediate ``prenorm_weight`` dtype casts.
* ``try_tl_post_mix_token_sqrsum``: ``1.03x`` faster at non-power-of-two hidden
  sizes (e.g. ``H=3072``, ``7168``) by eliminating power-of-two masked padding.
* ``try_tl_row_sqrsum_bf16``: ``1.02x`` faster exact-width vectorized row reduction.
* ``try_tl_apply_pre_with_rmsnorm``: ``1.01x-1.03x`` faster single-pass stream
  collapse + RMSNorm at ``H % 512 == 0``.

Set ``MATE_MEGA_TILELANG=0`` to force the Triton path for A/B comparison.
"""

from typing import Optional, Set, Tuple
import functools
import os

import torch

try:
    import tilelang
    import tilelang.language as T

    _HAS_TILELANG = True
except Exception:  # pragma: no cover
    tilelang = None  # type: ignore[assignment]
    T = None  # type: ignore[assignment]
    _HAS_TILELANG = False

_MUSA_MP31_CACHE: dict[int, bool] = {}
_COMPILED_KEYS: Set[Tuple[object, ...]] = set()


def _env_enabled() -> bool:
    raw = os.environ.get("MATE_MEGA_TILELANG")
    if raw is None:
        return True
    return raw.strip().lower() not in {"0", "false", "no", "off", ""}


def _is_musa_mp31_or_newer(device: torch.device) -> bool:
    if device.type != "musa":
        return False
    musa = getattr(torch, "musa", None)
    if musa is None or not musa.is_available():
        return False
    idx = musa.current_device() if device.index is None else int(device.index)
    cached = _MUSA_MP31_CACHE.get(idx)
    if cached is None:
        major, minor = musa.get_device_capability(idx)
        cached = (int(major) * 10 + int(minor)) >= 31
        _MUSA_MP31_CACHE[idx] = cached
    return cached


def _is_stream_capturing() -> bool:
    musa = getattr(torch, "musa", None)
    if musa is not None:
        fn = getattr(musa, "is_current_stream_capturing", None)
        if callable(fn):
            return bool(fn())
    return False


def is_mega_tilelang_enabled(device: torch.device) -> bool:
    return _HAS_TILELANG and _env_enabled() and _is_musa_mp31_or_newer(device)


def _check_strided_row_align(tensor: torch.Tensor, align_elems: int) -> bool:
    return (
        tensor.ndim == 2
        and tensor.stride(1) == 1
        and (tensor.stride(0) % align_elems == 0)
        and (tensor.storage_offset() % align_elems == 0)
    )


def _tl_dtype_from_torch(dtype: torch.dtype):
    if dtype == torch.float32:
        return T.float32
    if dtype == torch.bfloat16:
        return T.bfloat16
    if dtype == torch.float16:
        return T.float16
    return None


def _tl_jit_kwargs(*, fast_math: bool = False) -> dict:
    pass_configs = {
        tilelang.PassConfigKey.TL_DISABLE_WARP_SPECIALIZED: True,
        tilelang.PassConfigKey.TL_DISABLE_TMA_LOWER: True,
    }
    for key, val in (
        ("TL_ENABLE_FAST_MATH", fast_math),
        ("TL_ENABLE_LOWER_LDGSTG", True),
        ("TL_DISABLE_THREAD_STORAGE_SYNC", True),
        ("TL_ENABLE_MUSA_BURST", True),
        ("TL_ENABLE_REDUCE_BURST", True),
        ("TL_DISABLE_SAFE_MEMORY_ACCESS", True),
        ("TL_DISABLE_INDEX_TYPE_PROMOTION", True),
        ("TL_DISABLE_DATA_RACE_CHECK", True),
    ):
        if hasattr(tilelang.PassConfigKey, key):
            pass_configs[getattr(tilelang.PassConfigKey, key)] = val
    compile_flags = [
        "-O3",
        "-fno-signed-zeros",
        "-mllvm",
        "-mtgpu-if-convert=1",
        "-mllvm",
        "-misched=mtgpu-max-ilp",
        "-mllvm",
        "-mtgpu-tiny-offset-hint=1",
        "-mllvm",
        "-misched-recompute-slotindex=1",
    ]
    return {"pass_configs": pass_configs, "compile_flags": compile_flags}


# ---------------------------------------------------------------------------
# 1. Fused 4-stream post mix + row sqrsum (large-T non-shifted mHC)
# ---------------------------------------------------------------------------
@functools.lru_cache(maxsize=32)
def _build_tl_post_mix_token_sqrsum(
    hidden_size: int,
    pre_from_trunk: bool = False,
    threads: int = 128,
    vec: int = 8,
):
    tile_h = threads * vec
    num_tiles = hidden_size // tile_h
    num_warps = threads // 32
    warp_shuffles = num_warps.bit_length() - 1
    num_tokens = T.dynamic("num_tokens")

    @tilelang.jit(**_tl_jit_kwargs())
    def post_mix_token_sqrsum_tl_kernel(
        x: T.Tensor((num_tokens, hidden_size), T.bfloat16),
        residual: T.Tensor((num_tokens, 4, hidden_size), T.bfloat16),
        post: T.Tensor((num_tokens, 4), T.float32),
        comb: T.Tensor((num_tokens, 16), T.float32),
        out: T.Tensor((num_tokens, 4, hidden_size), T.bfloat16),
        sq_out: T.Tensor((num_tokens,), T.float32),
    ):
        with T.Kernel(num_tokens, threads=threads) as (tok,):
            tid = T.get_thread_binding()
            warp_id = tid // 32
            lane = tid % 32

            x_loc = T.alloc_local((vec,), T.bfloat16)
            r0_loc = T.alloc_local((vec,), T.bfloat16)
            r1_loc = T.alloc_local((vec,), T.bfloat16)
            r2_loc = T.alloc_local((vec,), T.bfloat16)
            r3_loc = T.alloc_local((vec,), T.bfloat16)
            o0_loc = T.alloc_local((vec,), T.bfloat16)
            o1_loc = T.alloc_local((vec,), T.bfloat16)
            o2_loc = T.alloc_local((vec,), T.bfloat16)
            o3_loc = T.alloc_local((vec,), T.bfloat16)
            p_loc = T.alloc_local((4,), T.float32)
            c_loc = T.alloc_local((16,), T.float32)
            sq_acc = T.alloc_local((1,), T.float32)
            warp_sh = T.alloc_shared((num_warps,), T.float32)

            sq_acc[0] = 0.0
            for v in T.vectorized(4):
                p_loc[v] = post[tok, v]
            for g in T.unroll(4):
                for v in T.vectorized(4):
                    c_loc[g * 4 + v] = comb[tok, g * 4 + v]

            for t_idx in T.serial(num_tiles):
                col = t_idx * tile_h + tid * vec
                for v in T.vectorized(vec):
                    x_loc[v] = x[tok, col + v]
                    r0_loc[v] = residual[tok, 0, col + v]
                    r1_loc[v] = residual[tok, 1, col + v]
                    r2_loc[v] = residual[tok, 2, col + v]
                    r3_loc[v] = residual[tok, 3, col + v]

                for v in T.unroll(vec):
                    xf = T.cast(x_loc[v], T.float32)
                    f0 = T.cast(r0_loc[v], T.float32)
                    f1 = T.cast(r1_loc[v], T.float32)
                    f2 = T.cast(r2_loc[v], T.float32)
                    f3 = T.cast(r3_loc[v], T.float32)

                    n0 = (
                        (((c_loc[0] * f0) + (c_loc[4] * f1)) + (c_loc[8] * f2))
                        + (c_loc[12] * f3)
                        + p_loc[0] * xf
                    )
                    n1 = (
                        (((c_loc[1] * f0) + (c_loc[5] * f1)) + (c_loc[9] * f2))
                        + (c_loc[13] * f3)
                        + p_loc[1] * xf
                    )
                    n2 = (
                        (((c_loc[2] * f0) + (c_loc[6] * f1)) + (c_loc[10] * f2))
                        + (c_loc[14] * f3)
                        + p_loc[2] * xf
                    )
                    n3 = (
                        (((c_loc[3] * f0) + (c_loc[7] * f1)) + (c_loc[11] * f2))
                        + (c_loc[15] * f3)
                        + p_loc[3] * xf
                    )

                    o0_loc[v] = T.cast(n0, T.bfloat16)
                    o1_loc[v] = T.cast(n1, T.bfloat16)
                    o2_loc[v] = T.cast(n2, T.bfloat16)
                    o3_loc[v] = T.cast(n3, T.bfloat16)

                    if pre_from_trunk:
                        sq_acc[0] += f0 * f0 + f1 * f1 + f2 * f2 + f3 * f3
                    else:
                        q0 = T.cast(o0_loc[v], T.float32)
                        q1 = T.cast(o1_loc[v], T.float32)
                        q2 = T.cast(o2_loc[v], T.float32)
                        q3 = T.cast(o3_loc[v], T.float32)
                        sq_acc[0] += q0 * q0 + q1 * q1 + q2 * q2 + q3 * q3

                for v in T.vectorized(vec):
                    out[tok, 0, col + v] = o0_loc[v]
                    out[tok, 1, col + v] = o1_loc[v]
                    out[tok, 2, col + v] = o2_loc[v]
                    out[tok, 3, col + v] = o3_loc[v]

            for offset in T.unroll(5):
                sq_acc[0] += T.shfl_xor(sq_acc[0], 16 >> offset)
            if lane == 0:
                warp_sh[warp_id] = sq_acc[0]
            T.sync_threads()
            if warp_id == 0:
                val = T.alloc_local((1,), T.float32)
                val[0] = T.if_then_else(lane < num_warps, warp_sh[lane], 0.0)
                for offset in T.unroll(warp_shuffles):
                    val[0] += T.shfl_xor(val[0], (num_warps // 2) >> offset)
                if lane == 0:
                    sq_out[tok] = val[0]

    return post_mix_token_sqrsum_tl_kernel


def try_tl_post_mix_token_sqrsum(
    x: torch.Tensor,
    residual: torch.Tensor,
    post: torch.Tensor,
    comb: torch.Tensor,
    out: torch.Tensor,
    sq_out: torch.Tensor,
    *,
    hidden_size: int,
    pre_from_trunk: bool = False,
) -> bool:
    if not is_mega_tilelang_enabled(x.device):
        return False
    if (
        hidden_size % 512 != 0
        or x.dtype != torch.bfloat16
        or residual.dtype != torch.bfloat16
        or post.dtype != torch.float32
        or comb.dtype != torch.float32
        or not (
            x.is_contiguous()
            and residual.is_contiguous()
            and post.is_contiguous()
            and comb.is_contiguous()
            and out.is_contiguous()
            and sq_out.is_contiguous()
        )
    ):
        return False
    threads = 128 if hidden_size % 1024 == 0 else 64
    key = ("post_mix_sq", hidden_size, bool(pre_from_trunk), threads)
    if key not in _COMPILED_KEYS and _is_stream_capturing():
        return False
    tokens = x.shape[0]
    kern = _build_tl_post_mix_token_sqrsum(
        hidden_size, pre_from_trunk=bool(pre_from_trunk), threads=threads, vec=8
    )
    kern(
        x,
        residual.view(tokens, 4, hidden_size),
        post.view(tokens, 4),
        comb.view(tokens, 16),
        out.view(tokens, 4, hidden_size),
        sq_out,
    )
    _COMPILED_KEYS.add(key)
    return True


# ---------------------------------------------------------------------------
# 2. Fused 4-stream pre collapse + RMSNorm (single-pass shared BF16 cache)
# ---------------------------------------------------------------------------
@functools.lru_cache(maxsize=32)
def _build_tl_apply_pre_with_rmsnorm(
    hidden_size: int,
    norm_w_dtype: torch.dtype,
    threads: int = 128,
    vec: int = 8,
):
    tile_h = threads * vec
    num_tiles = hidden_size // tile_h
    num_warps = threads // 32
    warp_shuffles = num_warps.bit_length() - 1
    nw_ty = _tl_dtype_from_torch(norm_w_dtype)
    nw_vec = 4 if norm_w_dtype == torch.float32 else 8
    nw_groups = vec // nw_vec
    num_tokens = T.dynamic("num_tokens")

    @tilelang.jit(**_tl_jit_kwargs())
    def apply_pre_with_rmsnorm_tl_kernel(
        residual: T.Tensor((num_tokens, 4, hidden_size), T.bfloat16),
        pre_mix: T.Tensor((num_tokens, 4), T.float32),
        norm_w: T.Tensor((hidden_size,), nw_ty),
        y_out: T.Tensor((num_tokens, hidden_size), T.bfloat16),
        eps: T.float32,
    ):
        with T.Kernel(num_tokens, threads=threads) as (tok,):
            tid = T.get_thread_binding()
            warp_id = tid // 32
            lane = tid % 32

            pm = T.alloc_local((4,), T.float32)
            r0 = T.alloc_local((vec,), T.bfloat16)
            r1 = T.alloc_local((vec,), T.bfloat16)
            r2 = T.alloc_local((vec,), T.bfloat16)
            r3 = T.alloc_local((vec,), T.bfloat16)
            w_loc = T.alloc_local((vec,), nw_ty)
            yo = T.alloc_local((vec,), T.bfloat16)
            sq = T.alloc_local((1,), T.float32)
            lin_sh = T.alloc_shared((hidden_size,), T.bfloat16)
            warp_sh = T.alloc_shared((num_warps,), T.float32)

            sq[0] = 0.0
            for v in T.vectorized(4):
                pm[v] = pre_mix[tok, v]

            for t_idx in T.serial(num_tiles):
                col = t_idx * tile_h + tid * vec
                for v in T.vectorized(vec):
                    r0[v] = residual[tok, 0, col + v]
                    r1[v] = residual[tok, 1, col + v]
                    r2[v] = residual[tok, 2, col + v]
                    r3[v] = residual[tok, 3, col + v]
                for v in T.unroll(vec):
                    acc = (
                        (pm[0] * T.cast(r0[v], T.float32))
                        + (pm[1] * T.cast(r1[v], T.float32))
                        + (pm[2] * T.cast(r2[v], T.float32))
                        + (pm[3] * T.cast(r3[v], T.float32))
                    )
                    yo[v] = T.cast(acc, T.bfloat16)
                    lf = T.cast(yo[v], T.float32)
                    sq[0] += lf * lf
                for v in T.vectorized(vec):
                    lin_sh[col + v] = yo[v]

            for offset in T.unroll(5):
                sq[0] += T.shfl_xor(sq[0], 16 >> offset)
            if lane == 0:
                warp_sh[warp_id] = sq[0]
            T.sync_threads()
            if warp_id == 0:
                val = T.alloc_local((1,), T.float32)
                val[0] = T.if_then_else(lane < num_warps, warp_sh[lane], 0.0)
                for offset in T.unroll(warp_shuffles):
                    val[0] += T.shfl_xor(val[0], (num_warps // 2) >> offset)
                if lane == 0:
                    warp_sh[0] = T.rsqrt(val[0] * (1.0 / hidden_size) + eps)
            T.sync_threads()

            rstd = warp_sh[0]
            for t_idx in T.serial(num_tiles):
                col = t_idx * tile_h + tid * vec
                for v in T.vectorized(vec):
                    yo[v] = lin_sh[col + v]
                for g in T.unroll(nw_groups):
                    for v in T.vectorized(nw_vec):
                        w_loc[g * nw_vec + v] = norm_w[col + g * nw_vec + v]
                for v in T.unroll(vec):
                    yo[v] = T.cast(
                        T.cast(yo[v], T.float32) * rstd * T.cast(w_loc[v], T.float32),
                        T.bfloat16,
                    )
                for v in T.vectorized(vec):
                    y_out[tok, col + v] = yo[v]

    return apply_pre_with_rmsnorm_tl_kernel


def try_tl_apply_pre_with_rmsnorm(
    residual: torch.Tensor,
    pre_mix: torch.Tensor,
    norm_w: torch.Tensor,
    y_out: torch.Tensor,
    *,
    hidden_size: int,
    eps: float,
) -> bool:
    if not is_mega_tilelang_enabled(residual.device):
        return False
    if (
        hidden_size > 8192
        or hidden_size % 512 != 0
        or residual.dtype != torch.bfloat16
        or pre_mix.dtype != torch.float32
        or y_out.dtype != torch.bfloat16
        or _tl_dtype_from_torch(norm_w.dtype) is None
        or norm_w.numel() != hidden_size
        or not (
            residual.is_contiguous()
            and pre_mix.is_contiguous()
            and norm_w.is_contiguous()
            and y_out.is_contiguous()
        )
    ):
        return False
    threads = 128 if hidden_size % 1024 == 0 else 64
    key = ("apply_pre_norm", hidden_size, norm_w.dtype, threads)
    if key not in _COMPILED_KEYS and _is_stream_capturing():
        return False
    tokens = y_out.shape[0]
    kern = _build_tl_apply_pre_with_rmsnorm(
        hidden_size, norm_w.dtype, threads=threads, vec=8
    )
    kern(
        residual.view(tokens, 4, hidden_size),
        pre_mix.view(tokens, 4),
        norm_w.view(hidden_size),
        y_out,
        float(eps),
    )
    _COMPILED_KEYS.add(key)
    return True


# ---------------------------------------------------------------------------
# 3. Row squared-sum of [T, K] BF16 tensor
# ---------------------------------------------------------------------------
@functools.lru_cache(maxsize=32)
def _build_tl_row_sqrsum_bf16(k_dim: int, threads: int = 256, vec: int = 8):
    tile_k = threads * vec
    num_tiles = k_dim // tile_k
    num_warps = threads // 32
    warp_shuffles = num_warps.bit_length() - 1
    num_tokens = T.dynamic("num_tokens")
    x_stride_t = T.dynamic("x_stride_t")

    @tilelang.jit(**_tl_jit_kwargs())
    def row_sqrsum_bf16_tl_kernel(
        x: T.StridedTensor((num_tokens, k_dim), (x_stride_t, 1), T.bfloat16),
        sq_out: T.Tensor((num_tokens,), T.float32),
    ):
        with T.Kernel(num_tokens, threads=threads) as (tok,):
            T.assume(x_stride_t % vec == 0)
            tid = T.get_thread_binding()
            warp_id = tid // 32
            lane = tid % 32

            x_loc = T.alloc_local((vec,), T.bfloat16)
            acc = T.alloc_local((1,), T.float32)
            warp_sh = T.alloc_shared((num_warps,), T.float32)
            acc[0] = 0.0

            for t_idx in T.serial(num_tiles):
                col = t_idx * tile_k + tid * vec
                for v in T.vectorized(vec):
                    x_loc[v] = x[tok, col + v]
                for v in T.unroll(vec):
                    vf = T.cast(x_loc[v], T.float32)
                    acc[0] += vf * vf

            for offset in T.unroll(5):
                acc[0] += T.shfl_xor(acc[0], 16 >> offset)
            if lane == 0:
                warp_sh[warp_id] = acc[0]
            T.sync_threads()
            if warp_id == 0:
                val = T.alloc_local((1,), T.float32)
                val[0] = T.if_then_else(lane < num_warps, warp_sh[lane], 0.0)
                for offset in T.unroll(warp_shuffles):
                    val[0] += T.shfl_xor(val[0], (num_warps // 2) >> offset)
                if lane == 0:
                    sq_out[tok] = val[0]

    return row_sqrsum_bf16_tl_kernel


def try_tl_row_sqrsum_bf16(x: torch.Tensor, sq_out: torch.Tensor) -> bool:
    if not is_mega_tilelang_enabled(x.device):
        return False
    k_dim = x.shape[1]
    if (
        x.dtype != torch.bfloat16
        or sq_out.dtype != torch.float32
        or k_dim % 512 != 0
        or not _check_strided_row_align(x, 8)
        or not sq_out.is_contiguous()
    ):
        return False
    threads = 256 if k_dim % 2048 == 0 else (128 if k_dim % 1024 == 0 else 64)
    key = ("row_sqrsum", k_dim, threads)
    if key not in _COMPILED_KEYS and _is_stream_capturing():
        return False
    _build_tl_row_sqrsum_bf16(k_dim, threads=threads, vec=8)(x, sq_out)
    _COMPILED_KEYS.add(key)
    return True


# ---------------------------------------------------------------------------
# 4. Sinkhorn mixes epilogue (1.40x faster on MAGI-2 matrix_exp, 1.11x row_softmax)
# ---------------------------------------------------------------------------
@functools.lru_cache(maxsize=64)
def _build_tl_sinkhorn_mixes_epilogue(
    k_dim: int,
    split_k: int,
    repeat: int,
    per_col_scale: bool,
    matrix_exp_mode: bool,
    three_way_split: bool,
    threads: int = 128,
):
    num_tokens = T.dynamic("num_tokens")
    scale_len = 24 if per_col_scale else 3
    mix_cols = 72 if three_way_split else 24
    eff_splits = 1 if three_way_split else split_k

    @tilelang.jit(**_tl_jit_kwargs())
    def sinkhorn_mixes_tl_kernel(
        mix_part: T.Tensor((eff_splits, num_tokens, mix_cols), T.float32),
        sqrsum_part: T.Tensor((eff_splits, num_tokens), T.float32),
        scales: T.Tensor((scale_len,), T.float32),
        bases: T.Tensor((24,), T.float32),
        prev_out: T.Tensor((num_tokens, 4), T.float32),
        post_out: T.Tensor((num_tokens, 4), T.float32),
        comb_out: T.Tensor((num_tokens, 16), T.float32),
        hc_norm_eps: T.float32,
        hc_pre_eps: T.float32,
        hc_post_scale: T.float32,
        sinkhorn_eps: T.float32,
    ):
        with T.Kernel(T.ceildiv(num_tokens, threads), threads=threads) as (bx,):
            tid = T.get_thread_binding()
            tok = bx * threads + tid

            s_sh = T.alloc_shared((scale_len,), T.float32)
            b_sh = T.alloc_shared((24,), T.float32)
            if tid < scale_len:
                s_sh[tid] = scales[tid]
            if tid < 24:
                b_sh[tid] = bases[tid]
            T.sync_threads()

            if tok < num_tokens:
                sq = T.alloc_local((1,), T.float32)
                raw = T.alloc_local((24,), T.float32)
                cm = T.alloc_local((16,), T.float32)
                rsum = T.alloc_local((4,), T.float32)
                csum = T.alloc_local((4,), T.float32)

                if three_way_split:
                    sq[0] = sqrsum_part[0, tok]
                    for j in T.unroll(24):
                        raw[j] = (
                            mix_part[0, tok, j]
                            + mix_part[0, tok, 24 + j]
                            + mix_part[0, tok, 48 + j]
                        )
                else:
                    sq[0] = 0.0
                    for j in T.unroll(24):
                        raw[j] = 0.0
                    for s in T.serial(split_k):
                        sq[0] += sqrsum_part[s, tok]
                        for j in T.unroll(24):
                            raw[j] += mix_part[s, tok, j]

                rms = T.rsqrt(sq[0] * (1.0 / k_dim) + hc_norm_eps)

                for c in T.unroll(4):
                    sp = s_sh[c] if per_col_scale else s_sh[0]
                    sq_sc = s_sh[4 + c] if per_col_scale else s_sh[1]
                    prev_out[tok, c] = (
                        T.sigmoid(raw[c] * rms * sp + b_sh[c]) + hc_pre_eps
                    )
                    post_out[tok, c] = (
                        T.sigmoid(raw[4 + c] * rms * sq_sc + b_sh[4 + c])
                        * hc_post_scale
                    )

                for k in T.unroll(16):
                    sc_k = s_sh[8 + k] if per_col_scale else s_sh[2]
                    cm[k] = raw[8 + k] * rms * sc_k + b_sh[8 + k]

                if matrix_exp_mode:
                    gmax = T.alloc_local((1,), T.float32)
                    gmax[0] = cm[0]
                    for k in T.unroll(15):
                        gmax[0] = T.max(gmax[0], cm[k + 1])
                    for k in T.unroll(16):
                        cm[k] = T.exp(cm[k] - gmax[0])
                    for _ in T.serial(repeat):
                        for c in T.unroll(4):
                            csum[c] = (
                                cm[c] + cm[4 + c] + cm[8 + c] + cm[12 + c]
                            ) + sinkhorn_eps
                        for r in T.unroll(4):
                            for c in T.unroll(4):
                                cm[r * 4 + c] = cm[r * 4 + c] / csum[c]
                        for r in T.unroll(4):
                            rsum[r] = (
                                cm[r * 4 + 0]
                                + cm[r * 4 + 1]
                                + cm[r * 4 + 2]
                                + cm[r * 4 + 3]
                            ) + sinkhorn_eps
                            for c in T.unroll(4):
                                cm[r * 4 + c] = cm[r * 4 + c] / rsum[r]
                else:
                    for r in T.unroll(4):
                        rm = T.max(
                            T.max(cm[r * 4 + 0], cm[r * 4 + 1]),
                            T.max(cm[r * 4 + 2], cm[r * 4 + 3]),
                        )
                        for c in T.unroll(4):
                            cm[r * 4 + c] = T.exp(cm[r * 4 + c] - rm)
                        rs = (
                            cm[r * 4 + 0]
                            + cm[r * 4 + 1]
                            + cm[r * 4 + 2]
                            + cm[r * 4 + 3]
                        )
                        for c in T.unroll(4):
                            cm[r * 4 + c] = cm[r * 4 + c] / rs + sinkhorn_eps
                    for c in T.unroll(4):
                        csum[c] = (
                            cm[c] + cm[4 + c] + cm[8 + c] + cm[12 + c]
                        ) + sinkhorn_eps
                    for r in T.unroll(4):
                        for c in T.unroll(4):
                            cm[r * 4 + c] = cm[r * 4 + c] / csum[c]
                    for _ in T.serial(max(repeat - 1, 0)):
                        for r in T.unroll(4):
                            rsum[r] = (
                                cm[r * 4 + 0]
                                + cm[r * 4 + 1]
                                + cm[r * 4 + 2]
                                + cm[r * 4 + 3]
                            ) + sinkhorn_eps
                            for c in T.unroll(4):
                                cm[r * 4 + c] = cm[r * 4 + c] / rsum[r]
                        for c in T.unroll(4):
                            csum[c] = (
                                cm[c] + cm[4 + c] + cm[8 + c] + cm[12 + c]
                            ) + sinkhorn_eps
                        for r in T.unroll(4):
                            for c in T.unroll(4):
                                cm[r * 4 + c] = cm[r * 4 + c] / csum[c]

                for g in T.unroll(4):
                    for v in T.vectorized(4):
                        comb_out[tok, g * 4 + v] = cm[g * 4 + v]

    return sinkhorn_mixes_tl_kernel


def try_tl_sinkhorn_mixes_epilogue(
    mix_part: torch.Tensor,
    sqrsum_part: torch.Tensor,
    scales: torch.Tensor,
    bases: torch.Tensor,
    prev_out: torch.Tensor,
    post_out: torch.Tensor,
    comb_out: torch.Tensor,
    *,
    tokens: int,
    k_dim: int,
    split_k: int,
    repeat: int,
    matrix_exp_mode: bool,
    three_way_split: bool,
    hc_norm_eps: float,
    hc_pre_eps: float,
    hc_post_scale: float,
    sinkhorn_eps: float,
) -> bool:
    if not is_mega_tilelang_enabled(mix_part.device):
        return False
    scale_len = scales.numel()
    if (
        repeat < 1
        or scale_len not in (3, 24)
        or bases.numel() != 24
        or mix_part.dtype != torch.float32
        or sqrsum_part.dtype != torch.float32
        or scales.dtype != torch.float32
        or bases.dtype != torch.float32
        or prev_out.dtype != torch.float32
        or post_out.dtype != torch.float32
        or comb_out.dtype != torch.float32
        or not (
            mix_part.is_contiguous()
            and sqrsum_part.is_contiguous()
            and scales.is_contiguous()
            and bases.is_contiguous()
            and prev_out.is_contiguous()
            and post_out.is_contiguous()
            and comb_out.is_contiguous()
        )
    ):
        return False
    per_col = scale_len == 24
    key = (
        "sinkhorn_epi",
        k_dim,
        split_k,
        int(repeat),
        per_col,
        bool(matrix_exp_mode),
        bool(three_way_split),
    )
    if key not in _COMPILED_KEYS and _is_stream_capturing():
        return False
    mp_3d = (
        mix_part.view(1, tokens, 72)
        if three_way_split
        else mix_part.view(split_k, tokens, 24)
    )
    sq_2d = (
        sqrsum_part.view(1, tokens)
        if three_way_split
        else sqrsum_part.view(split_k, tokens)
    )
    kern = _build_tl_sinkhorn_mixes_epilogue(
        k_dim=k_dim,
        split_k=split_k,
        repeat=int(repeat),
        per_col_scale=per_col,
        matrix_exp_mode=bool(matrix_exp_mode),
        three_way_split=bool(three_way_split),
    )
    kern(
        mp_3d,
        sq_2d,
        scales.view(scale_len),
        bases.view(24),
        prev_out.view(tokens, 4),
        post_out.view(tokens, 4),
        comb_out.view(tokens, 16),
        float(hc_norm_eps),
        float(hc_pre_eps),
        float(hc_post_scale),
        float(sinkhorn_eps),
    )
    _COMPILED_KEYS.add(key)
    return True


# ---------------------------------------------------------------------------
# 5. Exact 3-term BF16x3 FP32 fn decomposition (zero prenorm_w dtype cast)
# ---------------------------------------------------------------------------
@functools.lru_cache(maxsize=32)
def _build_tl_split_fp32_fn_to_bf16x3(
    j_dim: int,
    k_dim: int,
    has_prenorm_w: bool,
    pw_dtype: torch.dtype = torch.float32,
    threads: int = 128,
    vec: int = 4,
):
    tile_k = threads * vec
    k_blocks = (k_dim + tile_k - 1) // tile_k
    fn_stride_j = T.dynamic("fn_stride_j")
    pw_ty = _tl_dtype_from_torch(pw_dtype)

    if has_prenorm_w:

        @tilelang.jit(**_tl_jit_kwargs())
        def split_fn_pw_tl_kernel(
            fn: T.StridedTensor((j_dim, k_dim), (fn_stride_j, 1), T.float32),
            pw: T.Tensor((k_dim,), pw_ty),
            out: T.Tensor((3 * j_dim, k_dim), T.bfloat16),
            prenorm_w_offset: T.float32,
        ):
            with T.Kernel(j_dim, k_blocks, threads=threads) as (j_idx, kb):
                T.assume(fn_stride_j % vec == 0)
                tid = T.get_thread_binding()
                col = kb * tile_k + tid * vec
                if col + vec <= k_dim:
                    w_loc = T.alloc_local((vec,), T.float32)
                    pw_loc = T.alloc_local((vec,), pw_ty)
                    hi_loc = T.alloc_local((vec,), T.bfloat16)
                    mid_loc = T.alloc_local((vec,), T.bfloat16)
                    lo_loc = T.alloc_local((vec,), T.bfloat16)

                    for v in T.vectorized(vec):
                        w_loc[v] = fn[j_idx, col + v]
                    for v in T.vectorized(vec):
                        pw_loc[v] = pw[col + v]
                    for v in T.unroll(vec):
                        wf = w_loc[v] * (T.cast(pw_loc[v], T.float32) + prenorm_w_offset)
                        hi = T.cast(wf, T.bfloat16)
                        r1 = wf - T.cast(hi, T.float32)
                        mid = T.cast(r1, T.bfloat16)
                        lo = T.cast(r1 - T.cast(mid, T.float32), T.bfloat16)
                        hi_loc[v] = hi
                        mid_loc[v] = mid
                        lo_loc[v] = lo
                    for v in T.vectorized(vec):
                        out[j_idx, col + v] = hi_loc[v]
                        out[j_dim + j_idx, col + v] = mid_loc[v]
                        out[2 * j_dim + j_idx, col + v] = lo_loc[v]
                else:
                    for v in T.unroll(vec):
                        c = col + v
                        if c < k_dim:
                            wf = fn[j_idx, c] * (
                                T.cast(pw[c], T.float32) + prenorm_w_offset
                            )
                            hi = T.cast(wf, T.bfloat16)
                            r1 = wf - T.cast(hi, T.float32)
                            mid = T.cast(r1, T.bfloat16)
                            lo = T.cast(r1 - T.cast(mid, T.float32), T.bfloat16)
                            out[j_idx, c] = hi
                            out[j_dim + j_idx, c] = mid
                            out[2 * j_dim + j_idx, c] = lo

        return split_fn_pw_tl_kernel

    @tilelang.jit(**_tl_jit_kwargs())
    def split_fn_nopw_tl_kernel(
        fn: T.StridedTensor((j_dim, k_dim), (fn_stride_j, 1), T.float32),
        out: T.Tensor((3 * j_dim, k_dim), T.bfloat16),
    ):
        with T.Kernel(j_dim, k_blocks, threads=threads) as (j_idx, kb):
            T.assume(fn_stride_j % vec == 0)
            tid = T.get_thread_binding()
            col = kb * tile_k + tid * vec
            if col + vec <= k_dim:
                w_loc = T.alloc_local((vec,), T.float32)
                hi_loc = T.alloc_local((vec,), T.bfloat16)
                mid_loc = T.alloc_local((vec,), T.bfloat16)
                lo_loc = T.alloc_local((vec,), T.bfloat16)

                for v in T.vectorized(vec):
                    w_loc[v] = fn[j_idx, col + v]
                for v in T.unroll(vec):
                    hi = T.cast(w_loc[v], T.bfloat16)
                    r1 = w_loc[v] - T.cast(hi, T.float32)
                    mid = T.cast(r1, T.bfloat16)
                    lo = T.cast(r1 - T.cast(mid, T.float32), T.bfloat16)
                    hi_loc[v] = hi
                    mid_loc[v] = mid
                    lo_loc[v] = lo
                for v in T.vectorized(vec):
                    out[j_idx, col + v] = hi_loc[v]
                    out[j_dim + j_idx, col + v] = mid_loc[v]
                    out[2 * j_dim + j_idx, col + v] = lo_loc[v]
            else:
                for v in T.unroll(vec):
                    c = col + v
                    if c < k_dim:
                        wf = fn[j_idx, c]
                        hi = T.cast(wf, T.bfloat16)
                        r1 = wf - T.cast(hi, T.float32)
                        mid = T.cast(r1, T.bfloat16)
                        lo = T.cast(r1 - T.cast(mid, T.float32), T.bfloat16)
                        out[j_idx, c] = hi
                        out[j_dim + j_idx, c] = mid
                        out[2 * j_dim + j_idx, c] = lo

    return split_fn_nopw_tl_kernel


def try_tl_split_fp32_fn_to_bf16x3(
    fn: torch.Tensor,
    out: torch.Tensor,
    *,
    has_pw: bool,
    pw_tensor: Optional[torch.Tensor],
    prenorm_w_offset: float,
) -> bool:
    if not is_mega_tilelang_enabled(fn.device):
        return False
    j_dim, k_dim = fn.shape
    if (
        fn.dtype != torch.float32
        or out.dtype != torch.bfloat16
        or k_dim % 4 != 0
        or not _check_strided_row_align(fn, 4)
        or not out.is_contiguous()
    ):
        return False
    pw_dt = torch.float32
    if has_pw:
        if (
            pw_tensor is None
            or _tl_dtype_from_torch(pw_tensor.dtype) is None
            or pw_tensor.numel() != k_dim
            or not pw_tensor.is_contiguous()
        ):
            return False
        pw_dt = pw_tensor.dtype
    key = ("split_fn_bf16x3", j_dim, k_dim, bool(has_pw), pw_dt)
    if key not in _COMPILED_KEYS and _is_stream_capturing():
        return False
    kern = _build_tl_split_fp32_fn_to_bf16x3(j_dim, k_dim, bool(has_pw), pw_dt)
    if has_pw and pw_tensor is not None:
        kern(fn, pw_tensor.view(k_dim), out, float(prenorm_w_offset))
    else:
        kern(fn, out)
    _COMPILED_KEYS.add(key)
    return True


# ---------------------------------------------------------------------------
# 6. Multimodal / Split-K Tensor-Core BF16x3 prenorm GEMM + row sqrsum (1.15x)
# ---------------------------------------------------------------------------
@functools.lru_cache(maxsize=32)
def _build_tl_prenorm_tc_bf16x3(
    k_dim: int,
    j_dim: int,
    split_k: int,
    has_prenorm_w: bool,
    pw_dtype: torch.dtype,
    has_mod_table: bool,
    num_mods: int,
    block_t: int = 64,
    block_k: int = 128,
):
    jp = 32
    total_k_tiles = k_dim // block_k
    tiles_per_split = total_k_tiles // split_k
    rem_tiles = total_k_tiles % split_k
    pw_ty = _tl_dtype_from_torch(pw_dtype)
    num_tokens = T.dynamic("num_tokens")
    t_blocks = T.dynamic("t_blocks")
    x_stride_t = T.dynamic("x_stride_t")
    fn_stride_j = T.dynamic("fn_stride_j")

    @T.macro
    def _prenorm_tc_body(
        x,
        fn,
        prenorm_w,
        mix_out,
        sqrsum_out,
        prenorm_w_offset,
        pid_s,
        t_start,
        t_end,
        mod_id,
    ):
        tile_start = pid_s * tiles_per_split + T.min(pid_s, rem_tiles)
        tile_count = tiles_per_split + T.if_then_else(pid_s < rem_tiles, 1, 0)

        x_sh = T.alloc_shared((block_t, block_k), T.bfloat16)
        wh_sh = T.alloc_shared((jp, block_k), T.bfloat16)
        wm_sh = T.alloc_shared((jp, block_k), T.bfloat16)
        wl_sh = T.alloc_shared((jp, block_k), T.bfloat16)
        acc_sh = T.alloc_shared((block_t, jp), T.float32)
        ss_sh = T.alloc_shared((block_t, 4), T.float32)
        acc = T.alloc_fragment((block_t, jp), T.float32)

        tid = T.get_thread_binding()
        r_sq = tid // 4
        c_sq = tid % 4
        part_sq = T.alloc_local((1,), T.float32)
        part_sq[0] = 0.0
        x_vec = T.alloc_local((8,), T.bfloat16)
        fn_vec = T.alloc_local((4,), T.float32)
        pw_vec = T.alloc_local((4,), pw_ty)

        for i, j in T.Parallel(block_t, jp):
            acc[i, j] = 0.0

        x_r_in_iter = tid // 16
        x_c_base = (tid % 16) * 8
        w_r_in_iter = tid // 32
        w_c_base = (tid % 32) * 4

        for it_pad in T.unroll(4):
            jr_pad = it_pad * 8 + w_r_in_iter
            if j_dim <= jr_pad and jr_pad < jp:
                for v in T.vectorized(4):
                    wh_sh[jr_pad, w_c_base + v] = T.cast(0.0, T.bfloat16)
                    wm_sh[jr_pad, w_c_base + v] = T.cast(0.0, T.bfloat16)
                    wl_sh[jr_pad, w_c_base + v] = T.cast(0.0, T.bfloat16)
        T.sync_threads()

        for kt in T.serial(tile_count):
            k0 = (tile_start + kt) * block_k
            for it_x in T.unroll(4):
                ri = it_x * 16 + x_r_in_iter
                tok = t_start + ri
                if tok < t_end:
                    for v in T.vectorized(8):
                        x_vec[v] = x[tok, k0 + x_c_base + v]
                    for v in T.vectorized(8):
                        x_sh[ri, x_c_base + v] = x_vec[v]
                else:
                    for v in T.vectorized(8):
                        x_sh[ri, x_c_base + v] = T.cast(0.0, T.bfloat16)

            for it_w in T.unroll((j_dim + 7) // 8):
                jr = it_w * 8 + w_r_in_iter
                if jr < j_dim:
                    for v in T.vectorized(4):
                        fn_vec[v] = fn[jr, k0 + w_c_base + v]
                    if has_prenorm_w:
                        for v in T.vectorized(4):
                            pw_vec[v] = prenorm_w[mod_id, k0 + w_c_base + v]
                    for v in T.unroll(4):
                        wf_scaled = fn_vec[v] * (
                            (T.cast(pw_vec[v], T.float32) + prenorm_w_offset)
                            if has_prenorm_w
                            else 1.0
                        )
                        hi = T.cast(wf_scaled, T.bfloat16)
                        r1 = wf_scaled - T.cast(hi, T.float32)
                        mid = T.cast(r1, T.bfloat16)
                        lo = T.cast(r1 - T.cast(mid, T.float32), T.bfloat16)
                        wh_sh[jr, w_c_base + v] = hi
                        wm_sh[jr, w_c_base + v] = mid
                        wl_sh[jr, w_c_base + v] = lo
            T.sync_threads()

            for c in T.unroll(32):
                xv = T.cast(x_sh[r_sq, c_sq * 32 + c], T.float32)
                part_sq[0] += xv * xv

            T.gemm(x_sh, wh_sh, acc, transpose_B=True, clear_accum=False)
            T.gemm(x_sh, wm_sh, acc, transpose_B=True, clear_accum=False)
            T.gemm(x_sh, wl_sh, acc, transpose_B=True, clear_accum=False)
            T.sync_threads()

        ss_sh[r_sq, c_sq] = part_sq[0]
        T.copy(acc, acc_sh)
        T.sync_threads()
        if tid < block_t:
            tok_o = t_start + tid
            if tok_o < t_end:
                sqrsum_out[pid_s, tok_o] = (
                    ss_sh[tid, 0] + ss_sh[tid, 1] + ss_sh[tid, 2] + ss_sh[tid, 3]
                )
        for i, j in T.Parallel(block_t, jp):
            tok_o = t_start + i
            if tok_o < t_end and j < j_dim:
                mix_out[pid_s, tok_o, j] = acc_sh[i, j]

    if has_mod_table and has_prenorm_w:

        @tilelang.jit(**_tl_jit_kwargs())
        def prenorm_tc_mod_pw_tl_kernel(
            x: T.StridedTensor((num_tokens, k_dim), (x_stride_t, 1), T.bfloat16),
            fn: T.StridedTensor((j_dim, k_dim), (fn_stride_j, 1), T.float32),
            prenorm_w: T.Tensor((num_mods, k_dim), pw_ty),
            starts: T.Tensor((t_blocks,), T.int32),
            ends: T.Tensor((t_blocks,), T.int32),
            mods: T.Tensor((t_blocks,), T.int32),
            mix_out: T.Tensor((split_k, num_tokens, j_dim), T.float32),
            sqrsum_out: T.Tensor((split_k, num_tokens), T.float32),
            prenorm_w_offset: T.float32,
        ):
            with T.Kernel(t_blocks, split_k, threads=256) as (pid_t, pid_s):
                T.assume(x_stride_t % 8 == 0)
                T.assume(fn_stride_j % 4 == 0)
                t_start = T.alloc_var(T.int32, starts[pid_t])
                t_end = T.alloc_var(T.int32, ends[pid_t])
                mod_id = T.alloc_var(T.int32, mods[pid_t])
                _prenorm_tc_body(
                    x,
                    fn,
                    prenorm_w,
                    mix_out,
                    sqrsum_out,
                    prenorm_w_offset,
                    pid_s,
                    t_start,
                    t_end,
                    mod_id,
                )

        return prenorm_tc_mod_pw_tl_kernel

    if has_mod_table and not has_prenorm_w:

        @tilelang.jit(**_tl_jit_kwargs())
        def prenorm_tc_mod_nopw_tl_kernel(
            x: T.StridedTensor((num_tokens, k_dim), (x_stride_t, 1), T.bfloat16),
            fn: T.StridedTensor((j_dim, k_dim), (fn_stride_j, 1), T.float32),
            starts: T.Tensor((t_blocks,), T.int32),
            ends: T.Tensor((t_blocks,), T.int32),
            mods: T.Tensor((t_blocks,), T.int32),
            mix_out: T.Tensor((split_k, num_tokens, j_dim), T.float32),
            sqrsum_out: T.Tensor((split_k, num_tokens), T.float32),
        ):
            with T.Kernel(t_blocks, split_k, threads=256) as (pid_t, pid_s):
                T.assume(x_stride_t % 8 == 0)
                T.assume(fn_stride_j % 4 == 0)
                t_start = T.alloc_var(T.int32, starts[pid_t])
                t_end = T.alloc_var(T.int32, ends[pid_t])
                mod_id = T.alloc_var(T.int32, mods[pid_t])
                _prenorm_tc_body(
                    x, fn, x, mix_out, sqrsum_out, 0.0, pid_s, t_start, t_end, mod_id
                )

        return prenorm_tc_mod_nopw_tl_kernel

    if not has_mod_table and has_prenorm_w:

        @tilelang.jit(**_tl_jit_kwargs())
        def prenorm_tc_nomod_pw_tl_kernel(
            x: T.StridedTensor((num_tokens, k_dim), (x_stride_t, 1), T.bfloat16),
            fn: T.StridedTensor((j_dim, k_dim), (fn_stride_j, 1), T.float32),
            prenorm_w: T.Tensor((1, k_dim), pw_ty),
            mix_out: T.Tensor((split_k, num_tokens, j_dim), T.float32),
            sqrsum_out: T.Tensor((split_k, num_tokens), T.float32),
            prenorm_w_offset: T.float32,
        ):
            with T.Kernel(T.ceildiv(num_tokens, block_t), split_k, threads=256) as (
                pid_t,
                pid_s,
            ):
                T.assume(x_stride_t % 8 == 0)
                T.assume(fn_stride_j % 4 == 0)
                t_start = T.alloc_var(T.int32, pid_t * block_t)
                t_end = T.alloc_var(T.int32, T.min(t_start + block_t, num_tokens))
                mod_id = T.alloc_var(T.int32, 0)
                _prenorm_tc_body(
                    x,
                    fn,
                    prenorm_w,
                    mix_out,
                    sqrsum_out,
                    prenorm_w_offset,
                    pid_s,
                    t_start,
                    t_end,
                    mod_id,
                )

        return prenorm_tc_nomod_pw_tl_kernel

    @tilelang.jit(**_tl_jit_kwargs())
    def prenorm_tc_nomod_nopw_tl_kernel(
        x: T.StridedTensor((num_tokens, k_dim), (x_stride_t, 1), T.bfloat16),
        fn: T.StridedTensor((j_dim, k_dim), (fn_stride_j, 1), T.float32),
        mix_out: T.Tensor((split_k, num_tokens, j_dim), T.float32),
        sqrsum_out: T.Tensor((split_k, num_tokens), T.float32),
    ):
        with T.Kernel(T.ceildiv(num_tokens, block_t), split_k, threads=256) as (
            pid_t,
            pid_s,
        ):
            T.assume(x_stride_t % 8 == 0)
            T.assume(fn_stride_j % 4 == 0)
            t_start = T.alloc_var(T.int32, pid_t * block_t)
            t_end = T.alloc_var(T.int32, T.min(t_start + block_t, num_tokens))
            mod_id = T.alloc_var(T.int32, 0)
            _prenorm_tc_body(
                x, fn, x, mix_out, sqrsum_out, 0.0, pid_s, t_start, t_end, mod_id
            )

    return prenorm_tc_nomod_nopw_tl_kernel


def try_tl_prenorm_tc_bf16x3(
    x: torch.Tensor,
    fn: torch.Tensor,
    mix_out: torch.Tensor,
    sqrsum_out: torch.Tensor,
    *,
    split_k: int,
    has_pw: bool,
    pw_tensor: Optional[torch.Tensor],
    prenorm_w_offset: float,
    modality_table: Optional[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]],
    block_t: int = 64,
) -> bool:
    if not is_mega_tilelang_enabled(x.device):
        return False
    _, k_dim = x.shape
    j_dim = fn.shape[0]
    if (
        j_dim <= 0
        or j_dim > 32
        or k_dim < 128
        or k_dim % 128 != 0
        or x.dtype != torch.bfloat16
        or fn.dtype != torch.float32
        or mix_out.dtype != torch.float32
        or sqrsum_out.dtype != torch.float32
        or not _check_strided_row_align(x, 8)
        or not _check_strided_row_align(fn, 4)
        or not (mix_out.is_contiguous() and sqrsum_out.is_contiguous())
    ):
        return False
    pw_dt = torch.float32
    num_mods = 1
    pw_2d: Optional[torch.Tensor] = None
    if has_pw:
        if (
            pw_tensor is None
            or _tl_dtype_from_torch(pw_tensor.dtype) is None
            or pw_tensor.numel() % k_dim != 0
            or not pw_tensor.is_contiguous()
        ):
            return False
        pw_dt = pw_tensor.dtype
        num_mods = pw_tensor.numel() // k_dim
        pw_2d = pw_tensor.view(num_mods, k_dim)
    has_mod = modality_table is not None
    if has_mod:
        starts, ends, mods = modality_table  # type: ignore[misc]
        if not (
            starts.dtype == torch.int32
            and ends.dtype == torch.int32
            and mods.dtype == torch.int32
            and starts.is_contiguous()
            and ends.is_contiguous()
            and mods.is_contiguous()
        ):
            return False
    key = (
        "prenorm_tc_bf16x3",
        k_dim,
        j_dim,
        split_k,
        bool(has_pw),
        pw_dt,
        bool(has_mod),
        num_mods,
        block_t,
    )
    if key not in _COMPILED_KEYS and _is_stream_capturing():
        return False
    kern = _build_tl_prenorm_tc_bf16x3(
        k_dim=k_dim,
        j_dim=j_dim,
        split_k=split_k,
        has_prenorm_w=bool(has_pw),
        pw_dtype=pw_dt,
        has_mod_table=bool(has_mod),
        num_mods=num_mods,
        block_t=block_t,
        block_k=128,
    )
    if has_mod and has_pw and pw_2d is not None:
        starts, ends, mods = modality_table  # type: ignore[misc]
        kern(
            x,
            fn,
            pw_2d,
            starts,
            ends,
            mods,
            mix_out,
            sqrsum_out,
            float(prenorm_w_offset),
        )
    elif has_mod:
        starts, ends, mods = modality_table  # type: ignore[misc]
        kern(x, fn, starts, ends, mods, mix_out, sqrsum_out)
    elif has_pw and pw_2d is not None:
        kern(x, fn, pw_2d.view(1, k_dim), mix_out, sqrsum_out, float(prenorm_w_offset))
    else:
        kern(x, fn, mix_out, sqrsum_out)
    _COMPILED_KEYS.add(key)
    return True


def prewarm_mega_tilelang(
    hidden_size: int = 3072,
    num_modalities: int = 3,
    device: Optional[torch.device] = None,
) -> None:
    """Pre-compile production MEGA-MHC TileLang specializations outside graph capture."""
    resolved = torch.device("musa") if device is None else torch.device(device)
    if not is_mega_tilelang_enabled(resolved) or _is_stream_capturing():
        return
    k_dim = 4 * hidden_size
    tokens = 256
    x = torch.zeros((tokens, hidden_size), dtype=torch.bfloat16, device=resolved)
    res = torch.zeros((tokens, k_dim), dtype=torch.bfloat16, device=resolved)
    post = torch.zeros((tokens, 4), dtype=torch.float32, device=resolved)
    comb = torch.zeros((tokens, 16), dtype=torch.float32, device=resolved)
    out_res = torch.empty_like(res)
    sq = torch.empty((tokens,), dtype=torch.float32, device=resolved)
    fn = torch.zeros((24, k_dim), dtype=torch.float32, device=resolved)
    pw_1 = torch.zeros((k_dim,), dtype=torch.float32, device=resolved)
    w_bf16x3 = torch.empty((72, k_dim), dtype=torch.bfloat16, device=resolved)
    mix_3 = torch.zeros((1, tokens, 72), dtype=torch.float32, device=resolved)
    sc3 = torch.ones((3,), dtype=torch.float32, device=resolved)
    bases = torch.zeros((24,), dtype=torch.float32, device=resolved)
    prev_o = torch.empty((tokens, 4), dtype=torch.float32, device=resolved)
    post_o = torch.empty((tokens, 4), dtype=torch.float32, device=resolved)
    comb_o = torch.empty((tokens, 16), dtype=torch.float32, device=resolved)
    nw_f32 = torch.ones((hidden_size,), dtype=torch.float32, device=resolved)
    y_out = torch.empty((tokens, hidden_size), dtype=torch.bfloat16, device=resolved)

    try_tl_post_mix_token_sqrsum(
        x, res, post, comb, out_res, sq, hidden_size=hidden_size, pre_from_trunk=False
    )
    try_tl_row_sqrsum_bf16(res, sq)
    try_tl_split_fp32_fn_to_bf16x3(
        fn, w_bf16x3, has_pw=True, pw_tensor=pw_1, prenorm_w_offset=1.0
    )
    try_tl_sinkhorn_mixes_epilogue(
        mix_3,
        sq,
        sc3,
        bases,
        prev_o,
        post_o,
        comb_o,
        tokens=tokens,
        k_dim=k_dim,
        split_k=1,
        repeat=20,
        matrix_exp_mode=True,
        three_way_split=True,
        hc_norm_eps=1e-6,
        hc_pre_eps=0.0,
        hc_post_scale=2.0,
        sinkhorn_eps=1e-12,
    )
    try_tl_apply_pre_with_rmsnorm(
        res, prev_o, nw_f32, y_out, hidden_size=hidden_size, eps=1e-6
    )

    if num_modalities > 1:
        pw_m = torch.zeros((num_modalities, k_dim), dtype=torch.float32, device=resolved)
        starts = torch.tensor([0, 64, 128, 192], dtype=torch.int32, device=resolved)
        ends = torch.tensor([64, 128, 192, 256], dtype=torch.int32, device=resolved)
        mods = torch.tensor([0, 1, 2 % num_modalities, 0], dtype=torch.int32, device=resolved)
        mix_p = torch.empty((1, tokens, 24), dtype=torch.float32, device=resolved)
        sq_p = torch.empty((1, tokens), dtype=torch.float32, device=resolved)
        try_tl_prenorm_tc_bf16x3(
            res,
            fn,
            mix_p,
            sq_p,
            split_k=1,
            has_pw=True,
            pw_tensor=pw_m,
            prenorm_w_offset=1.0,
            modality_table=(starts, ends, mods),
        )
        try_tl_sinkhorn_mixes_epilogue(
            mix_p,
            sq_p,
            sc3,
            bases,
            prev_o,
            post_o,
            comb_o,
            tokens=tokens,
            k_dim=k_dim,
            split_k=1,
            repeat=20,
            matrix_exp_mode=True,
            three_way_split=False,
            hc_norm_eps=1e-6,
            hc_pre_eps=0.0,
            hc_post_scale=2.0,
            sinkhorn_eps=1e-12,
        )
