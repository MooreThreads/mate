"""TopK operator: select the largest ``k`` scores of every row."""

from __future__ import annotations

import torch

from mate.topk_kernels import (
    MP31_ARCH,
    SUPPORTED_ARCHS,
    get_musa_impl,
    resolve_target,
)
from mate.topk_kernels._input import _TopkInput


def topk(
    input: torch.Tensor,
    k: int,
    *,
    dim: int = -1,
    sorted: bool = False,
    output: str = "both",
    values: torch.Tensor | None = None,
    indices: torch.Tensor | None = None,
    lengths: torch.Tensor | None = None,
    correction_bias: torch.Tensor | None = None,
    renormalize: bool = False,
    override_backend: str | None = "auto",
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    """Select the ``k`` largest entries of ``input`` along ``dim``.

    Scores are treated as one independent row per leading-dimension index and
    one column per candidate; equal scores resolve to the smaller index so
    results are deterministic.

    The MUSA backend automatically selects between router (MoE routing, up to
    1024 candidates and ``k <= 32``, supporting ``correction_bias`` and
    ``renormalize``), indexer (long rows, ``k <= 2048``, optional ``lengths``),
    and single-pass (eligible FP32 long rows) kernels.

    Parameters:
        input (torch.Tensor):
            Scores with the selection dimension last; fp32, bf16 and fp16 are
            supported.
        k (int):
            Number of entries to select, ``0 < k <= min(2048, input.shape[-1])``.
        dim (int):
            Selection dimension. Only the last dimension is supported.
        sorted (bool):
            If ``True``, return winners in descending score order (equal scores:
            ascending column index).
        output (str):
            ``"both"``, ``"indices"``, or ``"values"``.
        values (torch.Tensor, optional):
            Preallocated fp32 output with shape ``input.shape[:-1] + (k,)``.
        indices (torch.Tensor, optional):
            Preallocated int32 output with shape ``input.shape[:-1] + (k,)``.
        lengths (torch.Tensor, optional):
            1-D int32 valid prefix length per flattened row.
        correction_bias (torch.Tensor, optional):
            1-D per-candidate bias added during selection (router path only).
        renormalize (bool):
            Normalize selected weights per row (router path only).
        override_backend (str, optional):
            ``None``, ``"auto"``, or ``"musa"``.
    """
    if not isinstance(input, torch.Tensor):
        raise TypeError(f"input must be a torch.Tensor, got {type(input)!r}")
    target = resolve_target(input.device)
    if target not in SUPPORTED_ARCHS:
        raise NotImplementedError(
            f"Topk does not support target mp{target[0]}{target[1]}"
        )
    if override_backend not in (None, "auto", "musa"):
        raise ValueError(
            f"Unsupported Topk backend {override_backend!r} for "
            f"mp{target[0]}{target[1]}"
        )
    inputs = _TopkInput(
        input=input,
        k=k,
        dim=dim,
        sorted=sorted,
        output=output,
        values=values,
        indices=indices,
        lengths=lengths,
        correction_bias=correction_bias,
        renormalize=renormalize,
    )
    impl = get_musa_impl(target)
    out_values, out_indices = impl(inputs)
    if inputs.output == "both":
        return out_values, out_indices
    if inputs.output == "indices":
        return out_indices
    return out_values


__all__ = ["MP31_ARCH", "SUPPORTED_ARCHS", "topk"]
