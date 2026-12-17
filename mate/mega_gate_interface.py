"""Native MATE MegaGate interface with architecture and backend dispatch."""

from typing import cast

import torch

from mate.api_logging import mate_api
from mate.mega_gate_kernels import run_mega_gate


@mate_api
def mega_gate(
    x: torch.Tensor,
    weight: torch.Tensor,
    num_topk: int,
    use_shared_as_routed: bool,
    num_shared_experts: int,
    routed_scaling_factor: float,
    ep_rank: int,
    scoring_func: str = "sqrtsoftplus",
    mask: torch.Tensor | None = None,
    bias: torch.Tensor | None = None,
    image_bias: torch.Tensor | None = None,
    image_token_mask: torch.Tensor | None = None,
    fix_routing_mask: torch.Tensor | None = None,
    to_physical_map: torch.Tensor | None = None,
    logical_count: torch.Tensor | None = None,
    unmapped_topk_idx: torch.Tensor | None = None,
    force_random: torch.Tensor | None = None,
    out: tuple[torch.Tensor, torch.Tensor] | None = None,
    *,
    override_backend: str | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute BF16 gate GEMM and sqrt-softplus top-k expert routing.

    Ranking uses ``sqrt(softplus(x @ weight.T)) + bias``; output weights use
    the unbiased selected scores, normalized with a 1e-20 denominator guard.
    Image bias replaces ordinary bias. When neither bias is provided, rank
    raw logits before activation to preserve ordering through underflow.
    Ties in the ranking values prefer smaller expert IDs.

    Reuse ``out=(indices, weights)`` to avoid allocating output buffers on
    repeated calls. No caller-managed intermediate workspace is required.

    When ``unmapped_topk_idx`` is provided, it must be an ``int64[T, num_topk]``
    tensor with unit inner stride and non-overlapping rows on the input MUSA
    device (and must not overlap ``out`` or any other input buffer). It acts as
    an **in-place input/output buffer**: for active non-random rows with
    ``fix_routing_mask[row] == True``, logical expert IDs in ``[0, E)`` are read
    from ``unmapped_topk_idx`` before writing back; after execution every row is
    written in place (active ranked/fixed rows hold their logical IDs in
    ``[0, E)``, while inactive ``mask=False`` and ``force_random=True`` rows are
    overwritten with ``-1``). Callers reusing fixed-routing indices across
    repeated calls must restore ``unmapped_topk_idx`` before the next call if
    any row may be masked or forced random.
    """
    result = run_mega_gate(
        x,
        weight,
        num_topk,
        use_shared_as_routed,
        num_shared_experts,
        routed_scaling_factor,
        ep_rank,
        scoring_func,
        mask,
        bias,
        image_bias,
        image_token_mask,
        fix_routing_mask,
        to_physical_map,
        logical_count,
        unmapped_topk_idx,
        force_random,
        out,
        override_backend=override_backend,
    )
    return cast(tuple[torch.Tensor, torch.Tensor], result)
