"""MP31 K1 launcher dispatching to the TF32 SQMMA post-projection kernel."""

import torch

from ..common.utils import SUPPORTED_HIDDEN_SIZES, needs_wide_indices
from .post_projection_sqmma import post_projection_sqmma


def launch_post_projection(
    x: torch.Tensor,
    residual: torch.Tensor,
    post_mix: torch.Tensor,
    comb_res_mix: torch.Tensor,
    fn: torch.Tensor,
    new_residual: torch.Tensor,
    d: torch.Tensor,
    sq: torch.Tensor,
    *,
    splits: int,
    apply_pre: torch.Tensor | None = None,
    z_out: torch.Tensor | None = None,
    z_sq: torch.Tensor | None = None,
    compile_only: bool = False,
    validate: bool = True,
) -> None:
    """Inputs are dense by the MegaMHC sanitizer; K2 sums all K1 splits."""
    rows, hidden = x.shape
    emit_shifted_z = apply_pre is not None
    if validate:
        if emit_shifted_z != (z_out is not None and z_sq is not None):
            raise ValueError("apply_pre, z_out and z_sq must be supplied together")
        if (
            hidden not in SUPPORTED_HIDDEN_SIZES
            or splits <= 0
            or splits % 4 != 0
            or hidden % (splits * 32) != 0
        ):
            raise ValueError("MP31 K1 requires H3072/H4096/H5120 and valid split count")
    wide = needs_wide_indices(rows, hidden)
    block_m = 64 if rows >= 256 else 32
    kernel = post_projection_sqmma(hidden, splits, wide, emit_shifted_z, block_m)
    args: tuple[object, ...] = (
        x,
        residual,
        post_mix,
        comb_res_mix,
        fn,
        new_residual,
        d,
        sq,
    )
    if emit_shifted_z:
        args = (*args, apply_pre, z_out, z_sq)
    if compile_only:
        kernel.compile(*args)
    else:
        kernel(*args)
