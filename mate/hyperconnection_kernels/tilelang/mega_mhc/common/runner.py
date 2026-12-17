"""Launch the shared MegaMHC post/projection and pre/Norm stages."""

from dataclasses import replace
from typing import Any

import torch

from mate.execution_context import is_fake_mode

from .backend import MegaMHCBackend
from .pre_norm import launch_pre_norm
from .pre_norm_shifted_z import launch_shifted_z_pre_norm
from .utils import SUPPORTED_HIDDEN_SIZES
from .workspace import allocate_mhc_workspace, get_cached_mhc_workspace


def _is_unaligned(tensor: torch.Tensor, *, fake: bool) -> bool:
    if fake:
        return ((tensor.storage_offset() * tensor.element_size()) & 15) != 0
    return (tensor.data_ptr() & 15) != 0


def _stage_unaligned_buffers(
    inputs: Any, *, compile_only: bool
) -> tuple[Any, list[tuple[torch.Tensor, torch.Tensor]]]:
    """Stage contiguous views whose base addresses are not 16-byte aligned.

    Aligned calls (the common case) return ``inputs`` unchanged with zero copies.
    In FakeTensor dry-run mode, alignment is inferred from ``storage_offset`` so
    unaligned views (such as 1-byte-offset ``y_fp8``) still reach kernel
    compilation cleanly.
    """
    fake = is_fake_mode()
    if fake:
        aligned_mask = (
            (inputs.x.storage_offset() * inputs.x.element_size())
            | (inputs.residual.storage_offset() * inputs.residual.element_size())
            | (
                inputs.rmsnorm_weight.storage_offset()
                * inputs.rmsnorm_weight.element_size()
            )
            | (
                inputs.new_residual.storage_offset()
                * inputs.new_residual.element_size()
            )
            | (inputs.y_bf16.storage_offset() * inputs.y_bf16.element_size())
            | (
                0
                if inputs.y_fp8 is None
                else inputs.y_fp8.storage_offset() * inputs.y_fp8.element_size()
            )
        ) & 15
    else:
        aligned_mask = (
            inputs.x.data_ptr()
            | inputs.residual.data_ptr()
            | inputs.rmsnorm_weight.data_ptr()
            | inputs.new_residual.data_ptr()
            | inputs.y_bf16.data_ptr()
            | (0 if inputs.y_fp8 is None else inputs.y_fp8.data_ptr())
        ) & 15
    if aligned_mask == 0:
        return inputs, []

    updates: dict[str, torch.Tensor] = {}
    output_copybacks: list[tuple[torch.Tensor, torch.Tensor]] = []
    for name in ("x", "residual", "rmsnorm_weight"):
        tensor = getattr(inputs, name)
        if _is_unaligned(tensor, fake=fake):
            updates[name] = (
                torch.empty_like(tensor, memory_format=torch.contiguous_format)
                if compile_only
                else tensor.clone(memory_format=torch.contiguous_format)
            )
    for name in ("new_residual", "y_bf16", "y_fp8"):
        tensor = getattr(inputs, name)
        if tensor is not None and _is_unaligned(tensor, fake=fake):
            staged = torch.empty_like(tensor, memory_format=torch.contiguous_format)
            updates[name] = staged
            output_copybacks.append((tensor, staged))
    return replace(inputs, **updates), output_copybacks


def _use_shifted_z(inputs, backend: MegaMHCBackend) -> bool:
    if inputs.shifted_prev_mix is None:
        return False
    rows, hidden = inputs.x.shape
    return backend.supports_shifted_z(hidden, rows, inputs.y_fp8 is not None)


def _run_pre_norm(
    inputs,
    workspace,
    backend: MegaMHCBackend,
    *,
    shifted_z: bool = False,
    compile_only: bool = False,
):
    rows, hidden = inputs.x.shape
    splits = workspace["partials"].shape[0]
    new_pre = workspace["pre"] if inputs.new_prev_mix is None else inputs.new_prev_mix
    if shifted_z:
        launch_shifted_z_pre_norm(
            workspace["partials"],
            workspace["sq"],
            workspace["z"],
            workspace["z_sq"],
            inputs.mix_scales,
            inputs.mix_bases,
            inputs.rmsnorm_weight,
            new_pre.view(rows, 4),
            inputs.new_post_mix.view(rows, 4),
            inputs.new_comb_res_mix.view(rows, 16),
            inputs.y_bf16,
            y_fp8=inputs.y_fp8,
            y_gemm_sf=inputs.y_gemm_sf,
            rms_eps=inputs.hc_norm_eps,
            mhc_pre_eps=inputs.hc_pre_eps,
            mhc_sinkhorn_eps=inputs.sinkhorn_eps,
            mhc_post_mult_value=inputs.hc_post_scale,
            sinkhorn_repeat=inputs.num_sinkhorn_iters,
            norm_eps=inputs.rmsnorm_eps,
            norm_scale=inputs.rmsnorm_scale,
            write_pre_mix=inputs.new_prev_mix is not None,
            use_compact=backend.use_compact_shifted_z(
                hidden, splits, inputs.y_fp8 is not None
            ),
            compile_only=compile_only,
            target=backend.target,
            validate=False,
        )
        return
    apply_pre = (
        None
        if inputs.shifted_prev_mix is None
        else inputs.shifted_prev_mix.view(rows, 4)
    )
    launch_pre_norm(
        workspace["partials"],
        workspace["sq"],
        inputs.mix_scales,
        inputs.mix_bases,
        inputs.new_residual,
        inputs.rmsnorm_weight,
        new_pre.view(rows, 4),
        inputs.new_post_mix.view(rows, 4),
        inputs.new_comb_res_mix.view(rows, 16),
        inputs.y_bf16,
        apply_pre=apply_pre,
        y_fp8=inputs.y_fp8,
        y_gemm_sf=inputs.y_gemm_sf,
        rms_eps=inputs.hc_norm_eps,
        mhc_pre_eps=inputs.hc_pre_eps,
        mhc_sinkhorn_eps=inputs.sinkhorn_eps,
        mhc_post_mult_value=inputs.hc_post_scale,
        sinkhorn_repeat=inputs.num_sinkhorn_iters,
        norm_eps=inputs.rmsnorm_eps,
        norm_scale=inputs.rmsnorm_scale,
        write_pre_mix=inputs.new_prev_mix is not None,
        compile_only=compile_only,
        target=backend.target,
        residual_cache_policy=backend.residual_cache_policy,
        validate=False,
    )


def _run_mega_mhc(inputs, backend: MegaMHCBackend, *, compile_only: bool = False):
    """Run the H-split post-projection producer and pre-norm epilogue."""
    rows, hidden = inputs.x.shape
    if rows <= 0 or hidden not in SUPPORTED_HIDDEN_SIZES:
        raise ValueError("MegaMHC requires positive M and H3072/H4096/H5120")
    staged_inputs, output_copybacks = _stage_unaligned_buffers(
        inputs, compile_only=compile_only
    )
    splits = backend.split_policy(hidden, rows)
    shifted_z = _use_shifted_z(staged_inputs, backend)
    get_workspace = allocate_mhc_workspace if compile_only else get_cached_mhc_workspace
    workspace = get_workspace(
        staged_inputs.x.device, rows, splits, hidden=hidden, shifted_z=shifted_z
    )
    post_proj_kwargs: dict[str, object] = {
        "splits": splits,
        "compile_only": compile_only,
        "validate": False,
    }
    if shifted_z:
        post_proj_kwargs["apply_pre"] = staged_inputs.shifted_prev_mix.view(rows, 4)
        post_proj_kwargs["z_out"] = workspace["z"]
        post_proj_kwargs["z_sq"] = workspace["z_sq"]
    backend.post_projection_launcher(
        staged_inputs.x,
        staged_inputs.residual,
        staged_inputs.post_mix,
        staged_inputs.comb_res_mix,
        staged_inputs.fn,
        staged_inputs.new_residual,
        workspace["partials"],
        workspace["sq"],
        **post_proj_kwargs,
    )
    _run_pre_norm(
        staged_inputs,
        workspace,
        backend,
        shifted_z=shifted_z,
        compile_only=compile_only,
    )
    if not compile_only:
        for dst, src in output_copybacks:
            dst.copy_(src)
    return inputs.y_bf16


def run_mega_mhc(inputs, *, backend: MegaMHCBackend, compile_only: bool = False):
    """Run both stages on the input tensor's device."""
    with torch.musa.device(inputs.x.device):
        return _run_mega_mhc(inputs, backend, compile_only=compile_only)
