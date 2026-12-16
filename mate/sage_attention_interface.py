"""
Low-level quantized SageAttention interface for MATE.

This module exposes only the pre-quantized entrypoints that map directly to the
low-level quantized attention interface. High-level recipe selection, input quantization, and
SageAttention-compatible packaging live in the wrapper layer.
"""

from __future__ import annotations

from enum import IntEnum
from typing import Optional, Sequence, Tuple, Union

import torch

from mate.api_logging import mate_api
from mate.jit.mubin.sage_attention import (
    sage_attn_quantized_mubin,
    sage_attn_quantized_with_kvcache_mubin,
)
from mate.jit.utils import maybe_contiguous

try:
    import triton
    import triton.language as tl

    _HAS_TRITON = True
except ImportError:  # pragma: no cover - optional runtime dependency
    triton = None
    tl = None
    _HAS_TRITON = False

try:
    from triton.language.extra import libdevice as _tl_libdevice
except ImportError:  # pragma: no cover - non-GPU Triton builds
    _tl_libdevice = None

_HAS_PRECISE_MATH = (
    _tl_libdevice is not None
    and hasattr(_tl_libdevice, "exp")
    and hasattr(_tl_libdevice, "log1p")
)


QuantRecipe = Tuple[int, int, int, int]
SageAttentionQuantizedOutput = Union[
    torch.Tensor,
    Tuple[torch.Tensor, torch.Tensor],
    Tuple[torch.Tensor, torch.Tensor, torch.Tensor],
]
SageAttentionQuantizedKVCacheOutput = Union[
    torch.Tensor,
    Tuple[torch.Tensor, torch.Tensor],
    Tuple[torch.Tensor, torch.Tensor, torch.Tensor],
]
_DEFAULT_DENSE_RECIPE: QuantRecipe = (128, 128, -1, 1)


class _SageAttentionAsmQuantMode(IntEnum):
    PER_TENSOR = 0
    PER_BLOCK = 2
    PER_THREAD = 6
    PER_BLOCK_V = 7


_ASM_QUANT_MODE_BY_RECIPE = {
    (-1, -1, -1, -1): _SageAttentionAsmQuantMode.PER_TENSOR,
    (128, 128, -1, 1): _SageAttentionAsmQuantMode.PER_BLOCK,
    (128, 16, -1, 1): _SageAttentionAsmQuantMode.PER_THREAD,
    (128, 128, -1, 128): _SageAttentionAsmQuantMode.PER_BLOCK_V,
}

_DENSE_ASM_RECIPES = set(_ASM_QUANT_MODE_BY_RECIPE)
_KVCACHE_ASM_RECIPES = {
    (-1, -1, -1, -1),
    (128, 128, -1, 1),
    (128, 16, -1, 1),
}


def _format_supported_quant_recipes(recipes: set[QuantRecipe]) -> str:
    return ", ".join(str(item) for item in sorted(recipes))


def _resolve_supported_asm_quant_mode(
    quant_recipe: QuantRecipe,
    *,
    is_kv_cache: bool,
) -> int:
    supported = _KVCACHE_ASM_RECIPES if is_kv_cache else _DENSE_ASM_RECIPES
    if quant_recipe not in supported:
        kind = "KV-cache" if is_kv_cache else "dense"
        supported_str = _format_supported_quant_recipes(supported)
        raise NotImplementedError(
            f"SageAttention {kind} ASM path does not support quant_recipe={quant_recipe}. "
            f"Supported values: {supported_str}."
        )
    return int(_ASM_QUANT_MODE_BY_RECIPE[quant_recipe])


@mate_api
def sage_attn_quantized(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    q_scale: Optional[torch.Tensor] = None,
    k_scale: Optional[torch.Tensor] = None,
    v_scale: Optional[torch.Tensor] = None,
    softmax_scale: Optional[float] = None,
    causal: bool = False,
    quant_recipe: Optional[QuantRecipe] = None,
    return_lse: bool = False,
    fp8_output: bool = False,
    backend: str = "mubin",
) -> SageAttentionQuantizedOutput:
    r"""
    Low-level pre-quantized dense SageAttention forward pass.

    This entrypoint targets the low-level dense quantized attention interface
    and does not perform any quantization internally. Use it when ``q``, ``k``,
    ``v``, and their scale tensors have already been prepared for the selected
    ``quant_recipe``.

    Parameters
    ----------
    q : Tensor
        Pre-quantized query tensor with shape
        ``(batch, seqlen_q, num_q_heads, head_dim_qk)``. The dense quantized
        path accepts FP8 query tensors and also supports INT8 queries when
        paired with INT8 keys and FP8 values.
    k : Tensor
        Pre-quantized key tensor with shape
        ``(batch, seqlen_kv, num_kv_heads, head_dim_qk)``. ``num_q_heads`` must
        be divisible by ``num_kv_heads``.
    v : Tensor
        Pre-quantized value tensor with shape
        ``(batch, seqlen_kv, num_kv_heads, head_dim_v)``. Dense quantized
        attention expects FP8 values.
    q_scale : Optional[Tensor]
        Query scale tensor matching the backend layout for ``q`` and
        ``quant_recipe``. For example, per-tensor quantization uses shape
        ``(1, 1, 1, 1)``, while the sequence-block dense recipes use
        ``(batch, q_seq_scale_num, num_q_heads, 1)``.
    k_scale : Optional[Tensor]
        Key scale tensor matching the backend layout for ``k`` and
        ``quant_recipe``. The supported dense non-tensor recipes use
        ``(batch, k_seq_scale_num, num_kv_heads, 1)``.
    v_scale : Optional[Tensor]
        Value scale tensor matching the backend layout for ``v`` and
        ``quant_recipe``. For block-V quantization ``(128, 128, -1, 128)`` the
        expected shape is ``(batch, ceil_div(seqlen_kv, 128), num_kv_heads, 1)``;
        other supported dense non-tensor recipes expect
        ``(batch, 1, num_kv_heads, head_dim_v)``.
    softmax_scale : Optional[float]
        Scale factor applied to ``QK^T`` before the softmax. Defaults to
        ``1 / sqrt(head_dim_qk)`` when not provided.
    causal : bool, optional
        Whether to apply a causal mask. Default is ``False``.
    quant_recipe : Optional[QuantRecipe]
        Quantization block-size recipe. The 4-tuple is interpreted as
        ``(seqlen_q, seqlen_kv, headdim_qk, headdim_vo)``, where each entry
        describes the quantization block size on the corresponding axis.

        The dense path currently supports the following tuples:
        ``(-1, -1, -1, -1)``, ``(128, 128, -1, 1)``, ``(128, 16, -1, 1)``,
        and ``(128, 128, -1, 128)``. ``-1`` means the
        corresponding axis is not split into smaller quantization blocks.
        Defaults to ``(128, 128, -1, 1)``.
    return_lse : bool, optional
        Whether to also return the log-sum-exp tensor produced by the kernel.
        Default is ``False``.
    fp8_output : bool, optional
        Whether to quantize the attention output to FP8. If ``False``, the
        output tensor uses ``torch.bfloat16``. If ``True``, the output tensor
        uses the same FP8 dtype as ``v`` and the function also returns an
        ``out_scale`` tensor with shape ``(batch, seqlen_q, num_q_heads, 1)``
        and dtype ``torch.float32``.
    backend : str, optional
        Backend selector. Only ``"mubin"`` is supported for this low-level
        quantized path.

    Returns
    -------
    Union[Tensor, Tuple[Tensor, Tensor], Tuple[Tensor, Tensor, Tensor]]
        The output tensor has shape
        ``(batch, seqlen_q, num_q_heads, head_dim_v)``. When
        ``fp8_output=False``, returns ``out`` or ``(out, lse)`` depending on
        ``return_lse``, where ``out`` has dtype ``torch.bfloat16``. When
        ``fp8_output=True``, returns ``(out_fp8, out_scale)`` or
        ``(out_fp8, out_scale, lse)``, where ``out_fp8.dtype == v.dtype`` and
        ``out_scale.dtype == torch.float32``. The ``lse`` tensor has shape
        ``(batch, num_q_heads, seqlen_q)`` and dtype ``torch.float32``.
    """
    resolved_quant_recipe = quant_recipe or _DEFAULT_DENSE_RECIPE
    if backend != "mubin":
        raise NotImplementedError(
            f"Unsupported SageAttention quantized backend: {backend}. "
            "mutlass does not support this path."
        )

    if softmax_scale is None:
        softmax_scale = q.shape[-1] ** -0.5

    quant_mode = _resolve_supported_asm_quant_mode(
        resolved_quant_recipe,
        is_kv_cache=False,
    )

    batch, seqlen_q, nheads, _ = q.shape
    headdim_v = v.shape[-1]

    out_dtype = v.dtype if fp8_output else torch.bfloat16
    out = torch.empty(
        (batch, seqlen_q, nheads, headdim_v), dtype=out_dtype, device=q.device
    )
    out_scale = (
        torch.empty((batch, seqlen_q, nheads, 1), dtype=torch.float32, device=q.device)
        if fp8_output
        else None
    )
    lse = torch.empty(
        (batch, nheads, seqlen_q),
        dtype=torch.float32,
        device=q.device,
    )

    sage_attn_quantized_mubin(
        out,
        maybe_contiguous(out_scale),
        lse,
        maybe_contiguous(q),
        maybe_contiguous(k),
        maybe_contiguous(v),
        softmax_scale,
        maybe_contiguous(q_scale),
        maybe_contiguous(k_scale),
        maybe_contiguous(v_scale),
        causal,
        quant_mode,
    )

    if fp8_output and return_lse:
        return out, out_scale, lse
    if fp8_output:
        return out, out_scale
    return (out, lse) if return_lse else out


@mate_api
def sage_attn_quantized_with_kvcache(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    page_table: torch.Tensor,
    cache_seqlens: torch.Tensor,
    q_scale: Optional[torch.Tensor] = None,
    k_scale: Optional[torch.Tensor] = None,
    v_scale: Optional[torch.Tensor] = None,
    softmax_scale: Optional[float] = None,
    causal: bool = False,
    quant_recipe: Optional[QuantRecipe] = None,
    return_lse: bool = False,
    fp8_output: bool = False,
    backend: str = "mubin",
) -> SageAttentionQuantizedKVCacheOutput:
    r"""
    Low-level pre-quantized SageAttention forward pass with paged KV cache.

    This entrypoint targets the low-level quantized attention interface for
    paged KV cache and does not quantize inputs internally. The current
    KV-cache path expects FP8 query, key-cache, and value-cache tensors
    together with scale tensors that follow the selected ``quant_recipe``.

    Parameters
    ----------
    q : Tensor
        Pre-quantized query tensor with shape
        ``(batch, seqlen_q, num_q_heads, head_dim_qk)``. The current KV-cache
        path expects FP8 query tensors.
    k_cache : Tensor
        Pre-quantized paged key cache with shape
        ``(num_blocks, page_block_size, num_kv_heads, head_dim_qk)``.
    v_cache : Tensor
        Pre-quantized paged value cache with shape
        ``(num_blocks, page_block_size, num_kv_heads, head_dim_v)``.
    page_table : Tensor
        Int32 page table with shape ``(batch, max_num_pages_per_seq)`` mapping
        each sequence to the physical cache blocks used by ``k_cache`` and
        ``v_cache``.
    cache_seqlens : Tensor
        Int32 tensor with shape ``(batch,)`` containing the valid KV length of
        each sequence in the paged cache.
    q_scale : Optional[Tensor]
        Query scale tensor matching the backend layout for ``q`` and
        ``quant_recipe``. Per-tensor quantization uses shape ``(1, 1, 1, 1)``,
        and the supported non-tensor recipes use
        ``(batch, q_seq_scale_num, num_q_heads, 1)``.
    k_scale : Optional[Tensor]
        Key-cache scale tensor matching the backend layout for ``k_cache`` and
        ``quant_recipe``. The supported non-tensor KV-cache recipes expect shape
        ``(num_blocks, k_seq_scale_num_per_block, num_kv_heads, 1)``.
    v_scale : Optional[Tensor]
        Value-cache scale tensor matching the backend layout for ``v_cache`` and
        ``quant_recipe``. The supported non-tensor KV-cache recipes expect shape
        ``(num_blocks, 1, num_kv_heads, head_dim_v)``.
    softmax_scale : Optional[float]
        Scale factor applied to ``QK^T`` before the softmax. Defaults to
        ``1 / sqrt(head_dim_qk)`` when not provided.
    causal : bool, optional
        Whether to apply a causal mask. Default is ``False``.
    quant_recipe : Optional[QuantRecipe]
        Quantization block-size recipe. The 4-tuple is interpreted as
        ``(seqlen_q, seqlen_kv, headdim_qk, headdim_vo)``, where each entry
        describes the quantization block size on the corresponding axis.

        The KV-cache path currently supports ``(-1, -1, -1, -1)``,
        ``(128, 128, -1, 1)``, and ``(128, 16, -1, 1)``. ``-1`` means the
        corresponding axis is not split into smaller quantization blocks.
        Defaults to ``(128, 128, -1, 1)``.
    return_lse : bool, optional
        Whether to also return the log-sum-exp tensor produced by the kernel.
        Default is ``False``.
    fp8_output : bool, optional
        Whether to quantize the attention output to FP8. If ``False``, the
        output tensor uses ``torch.bfloat16``. If ``True``, the output tensor
        uses the same FP8 dtype as ``v_cache`` and the function also returns an
        ``out_scale`` tensor with shape ``(batch, seqlen_q, num_q_heads, 1)``
        and dtype ``torch.float32``.
    backend : str, optional
        Backend selector. Only ``"mubin"`` is supported for this low-level
        quantized path.

    Returns
    -------
    Union[Tensor, Tuple[Tensor, Tensor], Tuple[Tensor, Tensor, Tensor]]
        The output tensor has shape
        ``(batch, seqlen_q, num_q_heads, head_dim_v)``. When
        ``fp8_output=False``, returns ``out`` or ``(out, lse)`` depending on
        ``return_lse``, where ``out`` has dtype ``torch.bfloat16``. When
        ``fp8_output=True``, returns ``(out_fp8, out_scale)`` or
        ``(out_fp8, out_scale, lse)``, where
        ``out_fp8.dtype == v_cache.dtype`` and
        ``out_scale.dtype == torch.float32``. The ``lse`` tensor has shape
        ``(batch, num_q_heads, seqlen_q)`` and dtype ``torch.float32``.
    """
    resolved_quant_recipe = quant_recipe or _DEFAULT_DENSE_RECIPE
    if backend != "mubin":
        raise NotImplementedError(
            f"Unsupported SageAttention quantized KV-cache backend: {backend}. "
            "mutlass does not support this path."
        )

    if softmax_scale is None:
        softmax_scale = q.shape[-1] ** -0.5

    quant_mode = _resolve_supported_asm_quant_mode(
        resolved_quant_recipe,
        is_kv_cache=True,
    )

    batch, seqlen_q, nheads, _ = q.shape
    headdim_v = v_cache.shape[-1]

    out_dtype = v_cache.dtype if fp8_output else torch.bfloat16
    out = torch.empty(
        (batch, seqlen_q, nheads, headdim_v), dtype=out_dtype, device=q.device
    )
    out_scale = (
        torch.empty((batch, seqlen_q, nheads, 1), dtype=torch.float32, device=q.device)
        if fp8_output
        else None
    )
    lse = torch.empty(
        (batch, nheads, seqlen_q),
        dtype=torch.float32,
        device=q.device,
    )

    sage_attn_quantized_with_kvcache_mubin(
        out,
        maybe_contiguous(out_scale),
        lse,
        maybe_contiguous(q),
        maybe_contiguous(k_cache),
        maybe_contiguous(v_cache),
        maybe_contiguous(page_table),
        maybe_contiguous(cache_seqlens),
        maybe_contiguous(q_scale),
        maybe_contiguous(k_scale),
        maybe_contiguous(v_scale),
        softmax_scale,
        causal,
        quant_mode,
    )

    if fp8_output and return_lse:
        return out, out_scale, lse
    if fp8_output:
        return out, out_scale
    return (out, lse) if return_lse else out


if _HAS_TRITON:

    @triton.jit
    def _sage_sink_scale_bhs_kernel(
        inp_ptr,
        out_ptr,
        lse_ptr,
        sink_lse_ptr,
        seqlen_q,
        stride_in_b,
        stride_in_s,
        stride_in_h,
        stride_out_b,
        stride_out_s,
        stride_out_h,
        stride_lse_b,
        stride_lse_h,
        stride_lse_s,
        H: tl.constexpr,
        D: tl.constexpr,
        ROWS_PER_CTA: tl.constexpr,
        WRITE_LSE: tl.constexpr,
        PRECISE_MATH: tl.constexpr,
    ):
        pid_s = tl.program_id(0)
        pid_bh = tl.program_id(1)
        pid_b = pid_bh // H
        pid_h = pid_bh % H

        toks = pid_s * ROWS_PER_CTA + tl.arange(0, ROWS_PER_CTA)
        t_mask = toks < seqlen_q

        lse_offs = (
            pid_b.to(tl.int64) * stride_lse_b
            + pid_h.to(tl.int64) * stride_lse_h
            + toks.to(tl.int64) * stride_lse_s
        )
        old = tl.load(lse_ptr + lse_offs, mask=t_mask, other=float("-inf")).to(
            tl.float32
        )
        sl = tl.load(sink_lse_ptr + pid_h).to(tl.float32)

        old_finite = (old == old) & (tl.abs(old) <= 3.4028234663852886e38)
        sl_valid = (sl == sl) & (sl <= 3.4028234663852886e38)
        valid = old_finite & sl_valid

        safe_old = tl.where(valid, old, 0.0)
        safe_sl = tl.where(valid & (sl >= -3.4028234663852886e38), sl, float("-inf"))
        m = tl.maximum(safe_old, safe_sl)
        neg_abs = tl.where(
            safe_sl == float("-inf"), float("-inf"), -tl.abs(safe_old - safe_sl)
        )
        if PRECISE_MATH:
            new_lse = m + _tl_libdevice.log1p(_tl_libdevice.exp(neg_abs))
            scale = tl.where(valid, _tl_libdevice.exp(safe_old - new_lse), 0.0)
        else:
            new_lse = m + tl.log(1.0 + tl.exp(neg_abs))
            scale = tl.where(valid, tl.exp(safe_old - new_lse), 0.0)

        if WRITE_LSE:
            final_lse = tl.where(valid, new_lse, old)
            tl.store(lse_ptr + lse_offs, final_lse, mask=t_mask)

        cols = tl.arange(0, D)
        in_base = (
            pid_b.to(tl.int64) * stride_in_b
            + toks.to(tl.int64) * stride_in_s
            + pid_h.to(tl.int64) * stride_in_h
        )
        out_base = (
            pid_b.to(tl.int64) * stride_out_b
            + toks.to(tl.int64) * stride_out_s
            + pid_h.to(tl.int64) * stride_out_h
        )
        vals = tl.load(
            inp_ptr + in_base[:, None] + cols[None, :],
            mask=t_mask[:, None],
            other=0.0,
        ).to(tl.float32)
        scaled = (vals * scale[:, None]).to(out_ptr.dtype.element_ty)
        tl.store(
            out_ptr + out_base[:, None] + cols[None, :],
            scaled,
            mask=t_mask[:, None],
        )


def _apply_sink_lse_bshd_(
    out_4d: torch.Tensor,
    lse_bhs: torch.Tensor,
    sink_lse_h: torch.Tensor,
    *,
    write_lse: bool,
) -> None:
    batch, seqlen_q, nheads, headdim_v = out_4d.shape
    if batch == 0 or seqlen_q == 0 or nheads == 0 or headdim_v == 0:
        return
    if (
        _HAS_TRITON
        and out_4d.device.type == "musa"
        and out_4d.dtype in (torch.bfloat16, torch.float16)
        and headdim_v in (32, 64, 128, 256)
        and out_4d.stride(-1) == 1
    ):
        rows_per_cta = 8
        _sage_sink_scale_bhs_kernel[
            (triton.cdiv(seqlen_q, rows_per_cta), batch * nheads)
        ](
            out_4d,
            out_4d,
            lse_bhs,
            sink_lse_h,
            seqlen_q,
            out_4d.stride(0),
            out_4d.stride(1),
            out_4d.stride(2),
            out_4d.stride(0),
            out_4d.stride(1),
            out_4d.stride(2),
            lse_bhs.stride(0),
            lse_bhs.stride(1),
            lse_bhs.stride(2),
            H=nheads,
            D=headdim_v,
            ROWS_PER_CTA=rows_per_cta,
            WRITE_LSE=write_lse,
            PRECISE_MATH=_HAS_PRECISE_MATH,
            num_warps=4,
        )
        return

    old = lse_bhs.to(torch.float32)
    sl = sink_lse_h.to(torch.float32).view(1, nheads, 1)
    new_lse = torch.logaddexp(old, sl)
    scale = torch.where(torch.isfinite(old), torch.exp(old - new_lse), 0.0)
    out_4d.copy_(
        (out_4d.to(torch.float32) * scale.transpose(1, 2).unsqueeze(-1)).to(
            out_4d.dtype
        )
    )
    if write_lse:
        lse_bhs.copy_(torch.where(torch.isfinite(old), new_lse, old))


def _resolve_seqlens(
    cu_seqlens: torch.Tensor,
    seqlens_hint: Optional[Sequence[int]],
    total_expected: int,
    name: str,
) -> tuple[int, ...]:
    if seqlens_hint is not None:
        resolved = tuple(int(v) for v in seqlens_hint)
    else:
        if cu_seqlens.ndim != 1 or cu_seqlens.numel() < 1:
            raise ValueError(f"{name} must be a non-empty 1D cumulative lengths tensor")
        cu_list = [int(v) for v in cu_seqlens.detach().cpu().tolist()]
        if cu_list[0] != 0:
            raise ValueError(f"{name}[0] must be 0, got {cu_list[0]}")
        resolved = tuple(cu_list[i + 1] - cu_list[i] for i in range(len(cu_list) - 1))
    if any(s < 0 for s in resolved):
        raise ValueError(f"{name} segment lengths must be non-negative, got {resolved}")
    if sum(resolved) != total_expected:
        raise ValueError(
            f"{name} segment sum {sum(resolved)} does not match packed length {total_expected}"
        )
    return resolved


@mate_api
def sage_attn_quantized_varlen(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    cu_seqlens_q: torch.Tensor,
    cu_seqlens_k: torch.Tensor,
    q_scale: torch.Tensor,
    k_scale: torch.Tensor,
    v_scale: torch.Tensor,
    *,
    seqlens_q: Optional[Sequence[int]] = None,
    seqlens_k: Optional[Sequence[int]] = None,
    softmax_scale: Optional[float] = None,
    causal: bool = False,
    quant_recipe: Optional[QuantRecipe] = None,
    sink_lse: Optional[torch.Tensor] = None,
    return_lse: bool = False,
    out: Optional[torch.Tensor] = None,
    backend: str = "mubin",
) -> Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
    r"""
    Low-level pre-quantized varlen SageAttention forward pass on MUSA MP31.

    Accepts packed 3D ``(total_tokens, num_heads, head_dim)`` pre-quantized Q/K/V
    tensors together with packed block-scale tensors:

    - When all batch segments in ``cu_seqlens_q`` and ``cu_seqlens_k`` have
      uniform sequence lengths, executes a single zero-copy 4D ``BSHD`` MUBIN
      launch across the entire batch.
    - When segment lengths differ, dispatches zero-copy per-segment slices over
      the packed input/output buffers with no padding overhead.
    - When ``sink_lse`` (shape ``(num_q_heads,)``, ``float32``) is provided,
      applies exact FP32 attention-sink rescaling ``exp(lse - logaddexp(lse, sink_lse))``.

    Parameters
    ----------
    q : Tensor
        Pre-quantized query tensor with shape ``(total_q, num_q_heads, head_dim_qk)``.
    k : Tensor
        Pre-quantized key tensor with shape ``(total_k, num_kv_heads, head_dim_qk)``.
    v : Tensor
        Pre-quantized value tensor with shape ``(total_k, num_kv_heads, head_dim_v)``.
    cu_seqlens_q : Tensor
        Cumulative query lengths of shape ``(batch + 1,)``, ``int32`` or ``int64``.
    cu_seqlens_k : Tensor
        Cumulative key/value lengths of shape ``(batch + 1,)``, ``int32`` or ``int64``.
    q_scale : Tensor
        Packed query scale tensor. For ``(-1, -1, -1, -1)`` shape ``(1, 1, 1, 1)``;
        otherwise ``(sum_b ceil_div(seqlen_q_b, 128), num_q_heads, 1)`` (or 4D
        ``(batch, q_blocks_per_seq, num_q_heads, 1)`` for uniform lengths).
    k_scale : Tensor
        Packed key scale tensor. For ``(-1, -1, -1, -1)`` shape ``(1, 1, 1, 1)``;
        for ``(128, 16, -1, 1)`` shape ``(sum_b ceil_div(seqlen_k_b, 128) * 8, num_kv_heads, 1)``;
        otherwise ``(sum_b ceil_div(seqlen_k_b, 128), num_kv_heads, 1)`` (or 4D uniform).
    v_scale : Tensor
        Packed value scale tensor. For ``(-1, -1, -1, -1)`` shape ``(1, 1, 1, 1)``;
        for ``(128, 128, -1, 128)`` shape ``(sum_b ceil_div(seqlen_k_b, 128), num_kv_heads, 1)``
        (or 4D uniform); otherwise ``(batch, 1, num_kv_heads, head_dim_v)`` or
        ``(batch, num_kv_heads, head_dim_v)``.
    seqlens_q : Optional[Sequence[int]], optional
        Optional host sequence lengths for ``q`` to avoid a device-to-host read of
        ``cu_seqlens_q`` (required during ``MUSAGraph`` capture when ``cu_seqlens_q``
        lives on device).
    seqlens_k : Optional[Sequence[int]], optional
        Optional host sequence lengths for ``k`` / ``v``.
    softmax_scale : Optional[float], optional
        Scale factor applied to ``QK^T`` before softmax. Defaults to ``1 / sqrt(head_dim_qk)``.
    causal : bool, optional
        Whether to apply a causal mask. Default is ``False``.
    quant_recipe : Optional[QuantRecipe], optional
        Quantization block-size recipe ``(seqlen_q, seqlen_kv, headdim_qk, headdim_vo)``.
        Defaults to ``(128, 128, -1, 128)``.
    sink_lse : Optional[Tensor], optional
        Optional per-query-head attention-sink log-sum-exp of shape ``(num_q_heads,)``.
    return_lse : bool, optional
        Whether to also return ``lse`` of shape ``(num_q_heads, total_q)`` in ``float32``.
    out : Optional[Tensor], optional
        Optional pre-allocated ``torch.bfloat16`` output tensor of shape
        ``(total_q, num_q_heads, head_dim_v)``.
    backend : str, optional
        Backend selector. Only ``"mubin"`` is supported.

    Returns
    -------
    Union[Tensor, Tuple[Tensor, Tensor]]
        ``out`` of shape ``(total_q, num_q_heads, head_dim_v)`` (``torch.bfloat16``),
        or ``(out, lse)`` where ``lse`` has shape ``(num_q_heads, total_q)`` (``torch.float32``).
    """
    resolved_quant_recipe = quant_recipe or (128, 128, -1, 128)
    if backend != "mubin":
        raise NotImplementedError(
            f"Unsupported SageAttention quantized varlen backend: {backend}."
        )
    if q.ndim != 3 or k.ndim != 3 or v.ndim != 3:
        raise ValueError(
            f"q, k, v must be 3D packed [total_tokens, heads, dim], got {q.shape}, {k.shape}, {v.shape}"
        )
    quant_mode = _resolve_supported_asm_quant_mode(
        resolved_quant_recipe,
        is_kv_cache=False,
    )
    total_q, nheads, headdim_qk = q.shape
    total_k, nheads_kv, _ = k.shape
    headdim_v = v.shape[-1]
    if softmax_scale is None:
        softmax_scale = headdim_qk**-0.5

    q_lens = _resolve_seqlens(cu_seqlens_q, seqlens_q, total_q, "cu_seqlens_q")
    k_lens = _resolve_seqlens(cu_seqlens_k, seqlens_k, total_k, "cu_seqlens_k")
    if len(q_lens) != len(k_lens):
        raise ValueError(
            f"cu_seqlens_q batch size {len(q_lens)} != cu_seqlens_k batch size {len(k_lens)}"
        )
    batch = len(q_lens)

    if out is None:
        out = torch.empty(
            (total_q, nheads, headdim_v), dtype=torch.bfloat16, device=q.device
        )
    else:
        if out.shape != (total_q, nheads, headdim_v) or out.dtype != torch.bfloat16:
            raise ValueError(
                f"out must have shape {(total_q, nheads, headdim_v)} and dtype bfloat16, "
                f"got {tuple(out.shape)} {out.dtype}"
            )
        if not out.is_contiguous():
            raise ValueError("out must be contiguous")

    if total_q == 0 or batch == 0:
        if return_lse:
            return out, torch.empty(
                (nheads, total_q), dtype=torch.float32, device=q.device
            )
        return out

    q = q if q.is_contiguous() else q.contiguous()
    k = k if k.is_contiguous() else k.contiguous()
    v = v if v.is_contiguous() else v.contiguous()
    q_scale = q_scale if q_scale.is_contiguous() else q_scale.contiguous()
    k_scale = k_scale if k_scale.is_contiguous() else k_scale.contiguous()
    v_scale = v_scale if v_scale.is_contiguous() else v_scale.contiguous()
    resolved_sink: Optional[torch.Tensor] = None
    if sink_lse is not None and sink_lse.numel() > 0:
        resolved_sink = (
            sink_lse.reshape(-1).to(device=q.device, dtype=torch.float32).contiguous()
        )
        if resolved_sink.numel() != nheads:
            raise ValueError(
                f"sink_lse must have {nheads} elements, got {resolved_sink.numel()}"
            )

    uniform_q = len(set(q_lens)) == 1
    uniform_k = len(set(k_lens)) == 1
    if uniform_q and uniform_k and q_lens[0] > 0 and k_lens[0] > 0:
        sq = q_lens[0]
        sk = k_lens[0]
        qb = (sq + 127) // 128
        kb_base = (sk + 127) // 128
        kb = (
            kb_base * 8
            if quant_mode == int(_SageAttentionAsmQuantMode.PER_THREAD)
            else kb_base
        )

        if quant_mode == int(_SageAttentionAsmQuantMode.PER_TENSOR):
            qs_4d = q_scale.reshape(1, 1, 1, 1)
            ks_4d = k_scale.reshape(1, 1, 1, 1)
            vs_4d = v_scale.reshape(1, 1, 1, 1)
        else:
            qs_4d = q_scale.reshape(batch, qb, nheads, 1)
            ks_4d = k_scale.reshape(batch, kb, nheads_kv, 1)
            if quant_mode == int(_SageAttentionAsmQuantMode.PER_BLOCK_V):
                vs_4d = v_scale.reshape(batch, kb_base, nheads_kv, 1)
            else:
                vs_4d = v_scale.reshape(batch, 1, nheads_kv, headdim_v)

        out_4d = out.view(batch, sq, nheads, headdim_v)
        lse_bhs = torch.empty((batch, nheads, sq), dtype=torch.float32, device=q.device)
        sage_attn_quantized_mubin(
            out_4d,
            None,
            lse_bhs,
            q.view(batch, sq, nheads, headdim_qk),
            k.view(batch, sk, nheads_kv, headdim_qk),
            v.view(batch, sk, nheads_kv, headdim_v),
            softmax_scale,
            qs_4d,
            ks_4d,
            vs_4d,
            causal,
            quant_mode,
        )
        if resolved_sink is not None:
            _apply_sink_lse_bshd_(out_4d, lse_bhs, resolved_sink, write_lse=return_lse)
        if return_lse:
            lse_ht = (
                lse_bhs.squeeze(0)
                if batch == 1
                else lse_bhs.transpose(0, 1).reshape(nheads, total_q)
            )
            return out, lse_ht
        return out

    need_packed_lse = return_lse or (resolved_sink is not None)
    lse_ht_out = (
        torch.empty((nheads, total_q), dtype=torch.float32, device=q.device)
        if need_packed_lse
        else None
    )
    q_tok_off = 0
    k_tok_off = 0
    q_blk_off = 0
    k_blk_off = 0
    v_blk_off = 0
    empty_kv_q_ranges: list[tuple[int, int]] = []
    for b_idx, (sq, sk) in enumerate(zip(q_lens, k_lens)):
        qb = (sq + 127) // 128
        kb_base = (sk + 127) // 128
        kb = (
            kb_base * 8
            if quant_mode == int(_SageAttentionAsmQuantMode.PER_THREAD)
            else kb_base
        )
        if sq == 0:
            k_tok_off += sk
            k_blk_off += kb
            v_blk_off += kb_base
            continue
        if sk == 0:
            out[q_tok_off : q_tok_off + sq].zero_()
            if lse_ht_out is not None:
                lse_ht_out[:, q_tok_off : q_tok_off + sq].fill_(float("-inf"))
            empty_kv_q_ranges.append((q_tok_off, q_tok_off + sq))
            q_tok_off += sq
            q_blk_off += qb
            continue

        if quant_mode == int(_SageAttentionAsmQuantMode.PER_TENSOR):
            qs_b = q_scale.reshape(1, 1, 1, 1)
            ks_b = k_scale.reshape(1, 1, 1, 1)
            vs_b = v_scale.reshape(1, 1, 1, 1)
        else:
            qs_b = (
                q_scale[b_idx : b_idx + 1, :qb]
                if q_scale.ndim == 4
                else q_scale[q_blk_off : q_blk_off + qb].unsqueeze(0)
            )
            ks_b = (
                k_scale[b_idx : b_idx + 1, :kb]
                if k_scale.ndim == 4
                else k_scale[k_blk_off : k_blk_off + kb].unsqueeze(0)
            )
            if quant_mode == int(_SageAttentionAsmQuantMode.PER_BLOCK_V):
                vs_b = (
                    v_scale[b_idx : b_idx + 1, :kb_base]
                    if v_scale.ndim == 4
                    else v_scale[v_blk_off : v_blk_off + kb_base].unsqueeze(0)
                )
            else:
                vs_b = v_scale.reshape(batch, 1, nheads_kv, headdim_v)[
                    b_idx : b_idx + 1
                ]

        out_b = out[q_tok_off : q_tok_off + sq].unsqueeze(0)
        lse_b = torch.empty((1, nheads, sq), dtype=torch.float32, device=q.device)
        sage_attn_quantized_mubin(
            out_b,
            None,
            lse_b,
            q[q_tok_off : q_tok_off + sq].unsqueeze(0),
            k[k_tok_off : k_tok_off + sk].unsqueeze(0),
            v[k_tok_off : k_tok_off + sk].unsqueeze(0),
            softmax_scale,
            qs_b,
            ks_b,
            vs_b,
            causal,
            quant_mode,
        )
        if lse_ht_out is not None:
            lse_ht_out[:, q_tok_off : q_tok_off + sq].copy_(lse_b.squeeze(0))

        q_tok_off += sq
        k_tok_off += sk
        q_blk_off += qb
        k_blk_off += kb
        v_blk_off += kb_base

    if resolved_sink is not None and lse_ht_out is not None:
        _apply_sink_lse_bshd_(
            out.unsqueeze(0),
            lse_ht_out.unsqueeze(0),
            resolved_sink,
            write_lse=return_lse,
        )
        if return_lse and empty_kv_q_ranges:
            sink_col = resolved_sink.unsqueeze(1)
            for q0, q1 in empty_kv_q_ranges:
                lse_ht_out[:, q0:q1] = sink_col.expand(nheads, q1 - q0)

    return (out, lse_ht_out) if return_lse else out


__all__ = [
    "sage_attn_quantized",
    "sage_attn_quantized_varlen",
    "sage_attn_quantized_with_kvcache",
]
