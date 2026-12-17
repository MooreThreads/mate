"""Private per-call MegaMHC arguments and optional FP8 outputs."""

from dataclasses import dataclass

import torch


@dataclass(kw_only=True)
class _MegaMHCInput:
    x: torch.Tensor
    residual: torch.Tensor
    shifted_prev_mix: torch.Tensor | None
    post_mix: torch.Tensor
    comb_res_mix: torch.Tensor
    fn: torch.Tensor
    mix_scales: torch.Tensor
    mix_bases: torch.Tensor
    hc_mult: int
    hc_norm_eps: float
    hc_pre_eps: float
    hc_post_scale: float
    sinkhorn_eps: float
    num_sinkhorn_iters: int
    rmsnorm_weight: torch.Tensor
    rmsnorm_eps: float
    rmsnorm_scale: float
    new_residual: torch.Tensor
    new_prev_mix: torch.Tensor | None
    new_post_mix: torch.Tensor
    new_comb_res_mix: torch.Tensor
    y_bf16: torch.Tensor
    y_fp8: torch.Tensor | None = None
    y_gemm_sf: torch.Tensor | None = None
