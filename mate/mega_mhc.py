# SPDX-License-Identifier: Apache-2.0
"""MEGA-MHC: fused HyperConnection post, pre, Sinkhorn, and RMSNorm (+ FP8) on MP31.

Exposes both:
1. ``mega_mhc`` — DeepGEMM's shifted/non-shifted seam contract consumed by
   upstream ``vLLM`` (``vllm.utils.deep_gemm.mega_mhc``) and ``deepinfer``,
   writing directly into caller-owned output buffers (including optional FP8
   ``y_fp8`` and ``y_routed_sf`` / ``y_gemm_sf`` / ``y_shared_sf`` scales for
   zero-copy MegaMoE staging).
2. ``mhc_fused_post_pre``, ``mhc_logits_fused``, ``mhc_sinkhorn``, and
   ``build_mhc_block_table`` — direct MATE HyperConnection entrypoints covering
   both LLM decode/prefill (``row_softmax`` Sinkhorn) and multimodal diffusion
   workloads such as ``MAGI-2`` (``matrix_exp`` global-amax Sinkhorn, per-entry
   ``hc_scale``, and single/multi-modality weighted prenorm).
"""

from __future__ import annotations

from typing import Optional, Sequence, Tuple

import torch

__all__ = [
    "MEGA_MHC_HIDDEN_ALIGNMENT",
    "MEGA_MHC_MAX_TOKENS",
    "MEGA_MHC_MIN_COMPUTE_CAPABILITY",
    "MEGA_MHC_SUPPORTED_STREAMS",
    "build_mhc_block_table",
    "check_mega_mhc_support",
    "get_mega_mhc_capabilities",
    "is_mega_mhc_available",
    "mega_mhc",
    "mhc_fused_post_pre",
    "mhc_logits_fused",
    "mhc_pre_torch",
    "mhc_sinkhorn",
]

MEGA_MHC_SUPPORTED_STREAMS = (4,)
MEGA_MHC_MIN_COMPUTE_CAPABILITY = 31
MEGA_MHC_MAX_TOKENS = 1 << 20
MEGA_MHC_HIDDEN_ALIGNMENT = 64


def _kernel_module():
    """Return ``mate.mega_mhc_kernel`` when Triton is available, else ``None``."""
    try:
        from mate import mega_mhc_kernel
    except ImportError:
        return None
    return mega_mhc_kernel


def _musa_compute_capability(device: Optional[int] = None) -> Optional[int]:
    musa = getattr(torch, "musa", None)
    if musa is None or not musa.is_available():
        return None
    if device is None:
        device = musa.current_device()
    major, minor = musa.get_device_capability(device)
    return int(major) * 10 + int(minor)


def get_mega_mhc_capabilities(device: Optional[int] = None) -> dict:
    """Describe MEGA-MHC device and shape capabilities without allocating."""
    cc = _musa_compute_capability(device)
    has_kernel = _kernel_module() is not None
    return {
        "available": (
            has_kernel and cc is not None and cc >= MEGA_MHC_MIN_COMPUTE_CAPABILITY
        ),
        "compute_capability": cc,
        "min_compute_capability": MEGA_MHC_MIN_COMPUTE_CAPABILITY,
        "supported_streams": MEGA_MHC_SUPPORTED_STREAMS,
        "max_tokens": MEGA_MHC_MAX_TOKENS,
        "hidden_alignment": MEGA_MHC_HIDDEN_ALIGNMENT,
        "sinkhorn_modes": ("row_softmax", "matrix_exp"),
        "supports_fp8_epilogue": True,
        "supports_modality_table": True,
    }


def is_mega_mhc_available(device: Optional[int] = None) -> bool:
    """Return ``True`` when the current MUSA device can run fused MEGA-MHC."""
    return bool(get_mega_mhc_capabilities(device)["available"])


def check_mega_mhc_support(
    *,
    x: torch.Tensor,
    residual: torch.Tensor,
    num_streams: int = 4,
    device: Optional[int] = None,
) -> Tuple[bool, str]:
    """Return ``(True, 'ok')`` when ``(x, residual)`` can run fused MEGA-MHC."""
    if _kernel_module() is None:
        return False, "the MEGA-MHC fused kernel is not importable in this build"
    if residual.device.type != "musa":
        return False, f"MEGA-MHC requires a musa tensor, got {residual.device.type}"
    if x.device != residual.device:
        return False, "x and residual must live on the same device"
    if residual.ndim != 3 or residual.shape[-2] not in MEGA_MHC_SUPPORTED_STREAMS:
        return False, (
            f"residual must be [tokens,{MEGA_MHC_SUPPORTED_STREAMS[0]},hidden], "
            f"got {tuple(residual.shape)}"
        )
    if num_streams != residual.shape[-2]:
        return (
            False,
            f"num_streams={num_streams} disagrees with residual.shape[-2]={residual.shape[-2]}",
        )
    if x.shape != (residual.shape[0], residual.shape[2]):
        return (
            False,
            f"x must be [{residual.shape[0]},{residual.shape[2]}], got {tuple(x.shape)}",
        )
    num_tokens = residual.shape[0]
    if not 0 < num_tokens <= MEGA_MHC_MAX_TOKENS:
        return False, f"num_tokens={num_tokens} is outside 1..{MEGA_MHC_MAX_TOKENS}"
    if residual.shape[-1] <= 0 or residual.shape[-1] % MEGA_MHC_HIDDEN_ALIGNMENT != 0:
        return (
            False,
            f"hidden={residual.shape[-1]} is not a positive multiple of {MEGA_MHC_HIDDEN_ALIGNMENT}",
        )
    if residual.dtype != torch.bfloat16 or x.dtype != torch.bfloat16:
        return (
            False,
            f"MEGA-MHC requires bf16 streams, got {residual.dtype} and {x.dtype}",
        )
    resolved_dev = residual.device.index if device is None else device
    capability = _musa_compute_capability(resolved_dev)
    if capability is None or capability < MEGA_MHC_MIN_COMPUTE_CAPABILITY:
        return (
            False,
            f"compute capability {capability} is below {MEGA_MHC_MIN_COMPUTE_CAPABILITY}",
        )
    return True, "ok"


def _sinkhorn_torch(
    comb_logits: torch.Tensor,
    sinkhorn_eps: float,
    sinkhorn_repeat: int,
    sinkhorn_mode: str = "row_softmax",
) -> torch.Tensor:
    if sinkhorn_mode == "matrix_exp":
        comb = torch.exp(comb_logits - comb_logits.amax(dim=(-2, -1), keepdim=True))
        for _ in range(sinkhorn_repeat):
            comb = comb / (comb.sum(dim=-2, keepdim=True) + sinkhorn_eps)
            comb = comb / (comb.sum(dim=-1, keepdim=True) + sinkhorn_eps)
        return comb
    if sinkhorn_mode != "row_softmax":
        raise ValueError(
            f"sinkhorn_mode must be 'row_softmax' or 'matrix_exp', got {sinkhorn_mode!r}"
        )
    comb = torch.exp(comb_logits - comb_logits.max(dim=-1, keepdim=True).values)
    comb = comb / comb.sum(dim=-1, keepdim=True) + sinkhorn_eps
    comb = comb / (comb.sum(dim=-2, keepdim=True) + sinkhorn_eps)
    for _ in range(sinkhorn_repeat - 1):
        comb = comb / (comb.sum(dim=-1, keepdim=True) + sinkhorn_eps)
        comb = comb / (comb.sum(dim=-2, keepdim=True) + sinkhorn_eps)
    return comb


def _apply_prenorm_weight_torch(
    source: torch.Tensor,
    prenorm_weight: Optional[torch.Tensor],
    prenorm_weight_offset: float,
    modality_table: Optional[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]],
) -> torch.Tensor:
    if prenorm_weight is None:
        return source
    k_dim = source.shape[-1]
    if modality_table is None:
        w = prenorm_weight.reshape(1, k_dim).to(torch.float32) + prenorm_weight_offset
        return source * w
    starts, ends, mods = modality_table
    w_all = prenorm_weight.reshape(-1, k_dim).to(torch.float32) + prenorm_weight_offset
    weighted = torch.empty_like(source)
    for s, e, m in zip(starts.tolist(), ends.tolist(), mods.tolist()):
        if e > s:
            weighted[s:e] = source[s:e] * w_all[m]
    return weighted


def _mixes_from_source(
    source: torch.Tensor,
    fn: torch.Tensor,
    hc_scale: torch.Tensor,
    hc_base: torch.Tensor,
    rms_eps: float,
    hc_pre_eps: float,
    hc_sinkhorn_eps: float,
    hc_post_mult_value: float,
    sinkhorn_repeat: int,
    hc_mult: int,
    *,
    sinkhorn_mode: str = "row_softmax",
    prenorm_weight: Optional[torch.Tensor] = None,
    prenorm_weight_offset: float = 0.0,
    modality_table: Optional[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Reference computation of ``(pre_mix, post_mix, comb_mix)`` from FP32 ``source``."""
    num_tokens = source.shape[0]
    hc_hidden_size = source.shape[-1]
    j_cols = (2 + hc_mult) * hc_mult
    fn_mat = (
        fn.t()
        if (fn.shape[1] != hc_hidden_size and fn.shape[0] == hc_hidden_size)
        else fn
    )

    weighted = _apply_prenorm_weight_torch(
        source, prenorm_weight, prenorm_weight_offset, modality_table
    )
    mixes = weighted @ fn_mat.to(torch.float32).t()
    rms = torch.rsqrt(source.square().sum(dim=-1) / float(hc_hidden_size) + rms_eps)
    mixes = mixes * rms.unsqueeze(-1)

    scale_f = hc_scale.to(torch.float32)
    base_f = hc_base.to(torch.float32)
    if scale_f.numel() == j_cols:
        pre_s = scale_f[:hc_mult]
        post_s = scale_f[hc_mult : 2 * hc_mult]
        comb_s = scale_f[2 * hc_mult :].reshape(1, hc_mult, hc_mult)
    elif scale_f.numel() == 3:
        pre_s = scale_f[0]
        post_s = scale_f[1]
        comb_s = scale_f[2]
    else:
        raise ValueError(
            f"hc_scale must have 3 or {j_cols} elements, got {scale_f.numel()}"
        )

    pre_mix = torch.sigmoid(mixes[:, :hc_mult] * pre_s + base_f[:hc_mult]) + hc_pre_eps
    post_mix = (
        torch.sigmoid(
            mixes[:, hc_mult : 2 * hc_mult] * post_s + base_f[hc_mult : 2 * hc_mult]
        )
        * hc_post_mult_value
    )
    comb_logits = mixes[:, 2 * hc_mult :].reshape(
        num_tokens, hc_mult, hc_mult
    ) * comb_s + base_f[2 * hc_mult :].reshape(hc_mult, hc_mult)
    comb_mix = _sinkhorn_torch(
        comb_logits, hc_sinkhorn_eps, sinkhorn_repeat, sinkhorn_mode
    )
    return pre_mix, post_mix, comb_mix


def mhc_pre_torch(
    residual: torch.Tensor,
    fn: torch.Tensor,
    hc_scale: torch.Tensor,
    hc_base: torch.Tensor,
    rms_eps: float,
    hc_pre_eps: float,
    hc_sinkhorn_eps: float,
    hc_post_mult_value: float,
    sinkhorn_repeat: int,
    mix_from: Optional[torch.Tensor] = None,
    *,
    norm_weight: Optional[torch.Tensor] = None,
    norm_eps: float = 0.0,
    sinkhorn_mode: str = "row_softmax",
    prenorm_weight: Optional[torch.Tensor] = None,
    prenorm_weight_offset: float = 0.0,
    modality_table: Optional[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Reference PyTorch mHC pre stage in exact eager summation order."""
    hc_mult = residual.shape[-2]
    hidden_size = residual.shape[-1]
    hc_hidden_size = hc_mult * hidden_size
    outer_shape = residual.shape[:-2]
    residual_flat = residual.reshape(-1, hc_mult, hidden_size)
    num_tokens = residual_flat.shape[0]
    source = (
        mix_from.reshape(num_tokens, hc_hidden_size).to(torch.float32)
        if mix_from is not None
        else residual_flat.reshape(num_tokens, hc_hidden_size).to(torch.float32)
    )

    pre_mix, post_mix, comb_mix = _mixes_from_source(
        source,
        fn,
        hc_scale,
        hc_base,
        rms_eps,
        hc_pre_eps,
        hc_sinkhorn_eps,
        hc_post_mult_value,
        sinkhorn_repeat,
        hc_mult,
        sinkhorn_mode=sinkhorn_mode,
        prenorm_weight=prenorm_weight,
        prenorm_weight_offset=prenorm_weight_offset,
        modality_table=modality_table,
    )

    layer_input = torch.einsum("tm,tmh->th", pre_mix.float(), residual_flat.float()).to(
        torch.bfloat16
    )
    if norm_weight is not None:
        lin_f = layer_input.float()
        rstd = torch.rsqrt(lin_f.square().mean(dim=-1, keepdim=True) + norm_eps)
        layer_input = (lin_f * rstd * norm_weight.float()).to(torch.bfloat16)

    return (
        post_mix.reshape(*outer_shape, hc_mult, 1),
        comb_mix.reshape(*outer_shape, hc_mult, hc_mult),
        layer_input.reshape(*outer_shape, hidden_size),
    )


def mhc_fused_post_pre(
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
    exact: bool = False,
    pre_from_trunk: bool = False,
    norm_weight: Optional[torch.Tensor] = None,
    norm_eps: float = 0.0,
    prenorm_weight: Optional[torch.Tensor] = None,
    prenorm_weight_offset: float = 0.0,
    modality_table: Optional[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = None,
    sinkhorn_mode: str = "row_softmax",
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Fused non-shifted post mix, pre mix, Sinkhorn, and optional RMSNorm."""
    kernel = None if exact else _kernel_module()
    hidden_size = residual.shape[-1]
    can_fuse = (
        kernel is not None
        and residual.device.type == "musa"
        and num_streams in MEGA_MHC_SUPPORTED_STREAMS
        and residual.shape[-2] == num_streams
        and residual.dtype == torch.bfloat16
        and x.dtype == torch.bfloat16
        and hidden_size > 0
        and hidden_size % MEGA_MHC_HIDDEN_ALIGNMENT == 0
        and (norm_weight is None or hidden_size % 128 == 0)
    )
    if can_fuse:
        return kernel.mhc_fused_post_pre_fused(
            x,
            residual,
            post_layer_mix,
            comb_res_mix,
            fn,
            hc_scale,
            hc_base,
            num_streams=num_streams,
            rms_eps=rms_eps,
            hc_pre_eps=hc_pre_eps,
            hc_sinkhorn_eps=hc_sinkhorn_eps,
            hc_post_mult_value=hc_post_mult_value,
            sinkhorn_repeat=sinkhorn_repeat,
            pre_from_trunk=pre_from_trunk,
            norm_weight=norm_weight,
            norm_eps=norm_eps,
            prenorm_weight=prenorm_weight,
            prenorm_weight_offset=prenorm_weight_offset,
            modality_table=modality_table,
            sinkhorn_mode=sinkhorn_mode,
        )

    hc = num_streams
    residual_flat = residual.reshape(-1, hc, hidden_size).to(torch.float32)
    x_flat = x.reshape(-1, hidden_size).to(torch.float32)
    post_flat = post_layer_mix.reshape(-1, hc, 1).to(torch.float32)
    comb_flat = comb_res_mix.reshape(-1, hc, hc).to(torch.float32)

    mixes = torch.einsum("tij,tih->tjh", comb_flat, residual_flat)
    post_mixed = (mixes + post_flat * x_flat.unsqueeze(1)).to(residual.dtype)
    residual_cur = post_mixed.reshape(residual.shape)
    post_mix, comb_out, layer_input = mhc_pre_torch(
        residual_cur,
        fn,
        hc_scale,
        hc_base,
        rms_eps,
        hc_pre_eps,
        hc_sinkhorn_eps,
        hc_post_mult_value,
        sinkhorn_repeat,
        mix_from=residual if pre_from_trunk else None,
        norm_weight=norm_weight,
        norm_eps=norm_eps,
        sinkhorn_mode=sinkhorn_mode,
        prenorm_weight=prenorm_weight,
        prenorm_weight_offset=prenorm_weight_offset,
        modality_table=modality_table,
    )
    return residual_cur, post_mix, comb_out, layer_input


def _quantize_fp8_reference(
    y_bf16: torch.Tensor,
    y_fp8: torch.Tensor,
    y_gemm_sf: Optional[torch.Tensor],
    y_routed_sf: Optional[torch.Tensor],
    y_shared_sf: Optional[torch.Tensor],
    shared_sf_block_m: int,
) -> None:
    tokens, hidden = y_bf16.shape
    if hidden % 128 != 0:
        raise ValueError(f"FP8 epilogue requires hidden % 128 == 0, got {hidden}")
    sf_target = y_routed_sf if y_routed_sf is not None else y_gemm_sf
    e8_dtypes = {torch.int32, torch.uint8}
    e8_fnu = getattr(torch, "float8_e8m0fnu", None)
    if e8_fnu is not None:
        e8_dtypes.add(e8_fnu)
    use_ue8m0 = sf_target is not None and sf_target.dtype in e8_dtypes

    yf = y_bf16.to(torch.float32)
    if use_ue8m0:
        groups = yf.reshape(tokens, hidden // 32, 32)
        amax = groups.abs().amax(dim=-1).clamp_min(1.0e-4)
        raw_scale = amax / 448.0
        bits = raw_scale.view(torch.int32)
        exp = ((bits >> 23) & 0xFF) + ((bits & 0x7FFFFF) != 0).to(torch.int32)
        exp = exp.clamp(1, 254)
        qscale = (exp << 23).view(torch.float32)
        scaled = (
            (groups / qscale.unsqueeze(-1)).clamp(-448.0, 448.0).reshape(tokens, hidden)
        )
        y_fp8.copy_(scaled.to(y_fp8.dtype))
        exp_4 = exp.reshape(tokens, hidden // 128, 4).to(torch.int64)
        packed = (
            exp_4[:, :, 0]
            | (exp_4[:, :, 1] << 8)
            | (exp_4[:, :, 2] << 16)
            | (exp_4[:, :, 3] << 24)
        ).to(torch.int32)
        if sf_target is not None:
            sf_target.copy_(packed.view(sf_target.dtype))
        sf_vals = packed
    else:
        groups = yf.reshape(tokens, hidden // 128, 128)
        qscale = groups.abs().amax(dim=-1).clamp_min(1.0e-4) / 448.0
        scaled = (
            (groups / qscale.unsqueeze(-1)).clamp(-448.0, 448.0).reshape(tokens, hidden)
        )
        y_fp8.copy_(scaled.to(y_fp8.dtype))
        if sf_target is not None:
            sf_target.copy_(qscale.view(sf_target.dtype))
        sf_vals = qscale

    if y_shared_sf is not None and shared_sf_block_m > 0:
        aligned_bm = ((shared_sf_block_m + 127) // 128) * 128
        tok = torch.arange(tokens, device=y_bf16.device, dtype=torch.int64)
        m_blk = tok // shared_sf_block_m
        m_in = tok % shared_sf_block_m
        s_rows = (
            m_blk * aligned_bm
            + (m_in // 128) * 128
            + (m_in % 32) * 4
            + (m_in % 128) // 32
        )
        y_shared_sf[s_rows] = sf_vals.view(y_shared_sf.dtype)


def mega_mhc(
    x: torch.Tensor,
    residual: torch.Tensor,
    shifted_prev_mix: Optional[torch.Tensor] = None,
    post_mix: Optional[torch.Tensor] = None,
    comb_res_mix: Optional[torch.Tensor] = None,
    *,
    prev_pre_mix: Optional[torch.Tensor] = None,
    fn: torch.Tensor,
    mix_scales: torch.Tensor,
    mix_bases: torch.Tensor,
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
    exact: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """DeepGEMM-compatible ``mega_mhc`` stage (positional or keyword call-site parity).

    Supports both ``vLLM``'s keyword call (``shifted_prev_mix=...``, 3D
    ``new_prev_mix`` of shape ``[T, 4, 1]``) and ``deepinfer``'s positional call
    (``mega_mhc(x, residual, prev_pre_mix, post_mix, comb_res_mix, ...)``,
    including ``prev_pre_mix=None`` non-shifted mode and fused FP8 ``y_fp8`` /
    ``y_routed_sf`` / ``y_gemm_sf`` / ``y_shared_sf`` scale outputs).
    """
    if post_mix is None or comb_res_mix is None:
        raise ValueError("post_mix and comb_res_mix are required")
    if shifted_prev_mix is not None and prev_pre_mix is not None:
        raise ValueError("pass at most one of shifted_prev_mix and prev_pre_mix")
    resolved_prev_mix = (
        shifted_prev_mix if shifted_prev_mix is not None else prev_pre_mix
    )

    num_tokens, hidden_size = x.shape
    kernel = None if exact else _kernel_module()
    can_fuse = (
        kernel is not None
        and x.device.type == "musa"
        and hc_mult in MEGA_MHC_SUPPORTED_STREAMS
        and x.dtype == torch.bfloat16
        and residual.dtype == torch.bfloat16
        and hidden_size > 0
        and hidden_size % MEGA_MHC_HIDDEN_ALIGNMENT == 0
        and ((rmsnorm_weight is None and y_fp8 is None) or hidden_size % 128 == 0)
    )
    if can_fuse:
        return kernel.mega_mhc_fused(
            x=x,
            residual=residual,
            shifted_prev_mix=resolved_prev_mix,
            post_mix=post_mix,
            comb_res_mix=comb_res_mix,
            fn=fn,
            mix_scales=mix_scales,
            mix_bases=mix_bases,
            hc_mult=hc_mult,
            hc_norm_eps=hc_norm_eps,
            hc_pre_eps=hc_pre_eps,
            hc_post_scale=hc_post_scale,
            sinkhorn_eps=sinkhorn_eps,
            num_sinkhorn_iters=num_sinkhorn_iters,
            rmsnorm_weight=rmsnorm_weight,
            rmsnorm_eps=rmsnorm_eps,
            rmsnorm_scale=rmsnorm_scale,
            new_residual=new_residual,
            new_prev_mix=new_prev_mix,
            new_post_mix=new_post_mix,
            new_comb_res_mix=new_comb_res_mix,
            y_bf16=y_bf16,
            y_fp8=y_fp8,
            y_gemm_sf=y_gemm_sf,
            y_routed_sf=y_routed_sf,
            y_shared_sf=y_shared_sf,
            shared_sf_block_m=shared_sf_block_m,
            sinkhorn_mode=sinkhorn_mode,
            prenorm_weight=prenorm_weight,
            prenorm_weight_offset=prenorm_weight_offset,
            modality_table=modality_table,
        )

    residual_dtype = residual.dtype
    post_f = post_mix.reshape(num_tokens, hc_mult, 1).to(torch.float32)
    comb_f = comb_res_mix.reshape(num_tokens, hc_mult, hc_mult).to(torch.float32)
    acc = torch.einsum("nio,nih->noh", comb_f, residual.float())
    acc = acc + post_f * x.float().unsqueeze(1)
    new_res = acc.to(residual_dtype)

    pre_next, post_next, comb_next = _mixes_from_source(
        new_res.reshape(num_tokens, hc_mult * hidden_size).to(torch.float32),
        fn,
        mix_scales,
        mix_bases,
        hc_norm_eps,
        hc_pre_eps,
        sinkhorn_eps,
        hc_post_scale,
        num_sinkhorn_iters,
        hc_mult,
        sinkhorn_mode=sinkhorn_mode,
        prenorm_weight=prenorm_weight,
        prenorm_weight_offset=prenorm_weight_offset,
        modality_table=modality_table,
    )

    active_prev = (
        resolved_prev_mix.reshape(num_tokens, hc_mult).to(torch.float32)
        if resolved_prev_mix is not None
        else pre_next
    )
    layer_input = torch.einsum("nm,nmh->nh", active_prev, new_res.float()).to(
        torch.bfloat16
    )

    if rmsnorm_weight is not None:
        normalized = layer_input.float()
        rstd = torch.rsqrt(normalized.square().mean(dim=-1, keepdim=True) + rmsnorm_eps)
        y = (normalized * rstd * rmsnorm_weight.float()).to(torch.bfloat16)
        if rmsnorm_scale != 1.0:
            y = (y.float() * rmsnorm_scale).to(torch.bfloat16)
    else:
        y = layer_input

    if y_fp8 is not None:
        _quantize_fp8_reference(
            y, y_fp8, y_gemm_sf, y_routed_sf, y_shared_sf, shared_sf_block_m
        )

    pre_shape = (
        new_prev_mix.shape if new_prev_mix is not None else (num_tokens, hc_mult)
    )
    post_shape = (
        new_post_mix.shape if new_post_mix is not None else (num_tokens, hc_mult, 1)
    )
    pre_out = pre_next.reshape(pre_shape)
    post_out = post_next.reshape(post_shape)
    comb_out = comb_next.reshape(num_tokens, hc_mult, hc_mult)

    outs = (new_res, pre_out, post_out, comb_out, y)
    targets = (new_residual, new_prev_mix, new_post_mix, new_comb_res_mix, y_bf16)
    for produced, target in zip(outs, targets):
        if target is not None:
            target.copy_(produced.reshape(target.shape))
    return outs


def build_mhc_block_table(
    group_sizes: Sequence[int],
    *,
    block_t: int = 64,
    device: torch.device | str | None = None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Build per-CTA ``(starts, ends, mods)`` tables for multi-modality mHC."""
    kernel = _kernel_module()
    if kernel is not None:
        return kernel.build_mhc_block_table(group_sizes, block_t=block_t, device=device)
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


def mhc_logits_fused(
    flattened: torch.Tensor,
    fn: torch.Tensor,
    *,
    rms_eps: float = 1e-6,
    prenorm_weight: Optional[torch.Tensor] = None,
    prenorm_weight_offset: float = 0.0,
    modality_table: Optional[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = None,
    exact: bool = False,
) -> torch.Tensor:
    """Compute ``rms_norm(flattened) @ fn.t()`` with optional multi-modality weights."""
    kernel = None if exact else _kernel_module()
    k_dim = flattened.shape[-1]
    if (
        kernel is not None
        and flattened.device.type == "musa"
        and flattened.dtype == torch.bfloat16
        and k_dim >= 64
        and k_dim % 16 == 0
    ):
        return kernel.mhc_logits_fused(
            flattened,
            fn,
            rms_eps=rms_eps,
            prenorm_weight=prenorm_weight,
            prenorm_weight_offset=prenorm_weight_offset,
            modality_table=modality_table,
        )
    source = flattened.to(torch.float32)
    fn_mat = fn.t() if (fn.shape[1] != k_dim and fn.shape[0] == k_dim) else fn
    weighted = _apply_prenorm_weight_torch(
        source, prenorm_weight, prenorm_weight_offset, modality_table
    )
    rms = torch.rsqrt(source.square().mean(dim=-1, keepdim=True) + rms_eps)
    return (weighted @ fn_mat.to(torch.float32).t()) * rms


def mhc_sinkhorn(
    logits: torch.Tensor,
    iterations: int = 20,
    epsilon: float = 1e-12,
    *,
    sinkhorn_mode: str = "row_softmax",
    exact: bool = False,
) -> torch.Tensor:
    """Fused 4x4 Sinkhorn-Knopp supporting ``row_softmax`` and ``matrix_exp``."""
    kernel = None if exact else _kernel_module()
    if (
        kernel is not None
        and logits.device.type == "musa"
        and logits.shape[-2:] == (4, 4)
    ):
        return kernel.mhc_sinkhorn_fused(
            logits, iterations=iterations, epsilon=epsilon, sinkhorn_mode=sinkhorn_mode
        )
    return _sinkhorn_torch(
        logits.to(torch.float32), epsilon, iterations, sinkhorn_mode=sinkhorn_mode
    )
