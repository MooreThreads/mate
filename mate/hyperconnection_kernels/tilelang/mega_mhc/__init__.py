"""MP31 two-kernel TileLang MegaMHC entry point and validation."""

from __future__ import annotations

import torch

from mate.execution_context import skip_kernel_launch_if_dry_run
from mate.jit import env as jit_env

from ._input import _MegaMHCInput
from .common.runner import run_mega_mhc
from .mp31 import MP31_BACKEND
from .validation import sanitize_inputs

Arch = tuple[int, int]
MP31_ARCH: Arch = (3, 1)


def resolve_target(device: torch.device) -> Arch:
    """Resolve MUSA compute capability ``(major, minor)`` for ``device``."""
    if device.type != "musa":
        raise ValueError("MegaMHC requires MUSA tensors")
    major, minor = torch.musa.get_device_capability(device)
    return (int(major), int(minor))


@torch.no_grad()
def execute_mega_mhc(
    x: torch.Tensor,
    residual: torch.Tensor,
    shifted_prev_mix: torch.Tensor | None,
    post_mix: torch.Tensor,
    comb_res_mix: torch.Tensor,
    fn: torch.Tensor,
    mix_scales: torch.Tensor,
    mix_bases: torch.Tensor,
    hc_mult: int,
    hc_norm_eps: float,
    hc_pre_eps: float,
    hc_post_scale: float,
    sinkhorn_eps: float,
    num_sinkhorn_iters: int,
    rmsnorm_weight: torch.Tensor,
    rmsnorm_eps: float,
    rmsnorm_scale: float,
    new_residual: torch.Tensor,
    new_prev_mix: torch.Tensor | None,
    new_post_mix: torch.Tensor,
    new_comb_res_mix: torch.Tensor,
    y_bf16: torch.Tensor,
    y_fp8: torch.Tensor | None = None,
    y_gemm_sf: torch.Tensor | None = None,
) -> None:
    """Validate, verify MP31 target, and execute MegaMHC in place."""
    inputs = _MegaMHCInput(
        x=x,
        residual=residual,
        shifted_prev_mix=shifted_prev_mix,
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
    )
    target = resolve_target(x.device)
    if target != MP31_ARCH:
        raise NotImplementedError(
            f"MegaMHC requires MP31; got MUSA compute capability {target}"
        )
    sanitize_inputs(inputs)
    if jit_env.MATE_MUSA_ARCH_LIST != ("mp31",):
        raise ValueError(
            "MP31 MegaMHC requires a single MP31 MATE_MUSA_ARCH_LIST target"
        )
    if inputs.x.shape[0]:
        run_mega_mhc(
            inputs,
            backend=MP31_BACKEND,
            compile_only=skip_kernel_launch_if_dry_run(),
        )


__all__ = ["Arch", "MP31_ARCH", "execute_mega_mhc", "resolve_target"]
