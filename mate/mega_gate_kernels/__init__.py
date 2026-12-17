"""MegaGate TileLang kernels and architecture dispatch for MP31."""

from __future__ import annotations

import torch

from ._input import _MegaGateInput
from .tilelang.impl import Arch, MP31_ARCH, MegaGateTilelangImpl

_IMPLS: dict[Arch, MegaGateTilelangImpl] = {
    MP31_ARCH: MegaGateTilelangImpl(MP31_ARCH),
}


def resolve_target(device: torch.device) -> Arch:
    """Resolve MUSA compute capability ``(major, minor)`` for ``device``."""
    if device.type != "musa":
        raise ValueError("MegaGate inputs must be on MUSA")
    major, minor = torch.musa.get_device_capability(device)
    return (int(major), int(minor))


def get_impl(target: Arch) -> MegaGateTilelangImpl:
    """Return the cached TileLang implementation for ``target``."""
    impl = _IMPLS.get(target)
    if impl is None:
        raise NotImplementedError(
            f"MegaGate does not support MUSA compute capability {target}"
        )
    return impl


def run_mega_gate(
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
    """Validate, dispatch by MUSA arch, and execute MegaGate."""
    inputs = _MegaGateInput(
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
        override_backend,
    )
    if not isinstance(x, torch.Tensor):
        raise ValueError("x must be a MUSA bfloat16 tensor")
    target = resolve_target(x.device)
    return get_impl(target)(inputs)


__all__ = [
    "Arch",
    "MP31_ARCH",
    "MegaGateTilelangImpl",
    "_MegaGateInput",
    "get_impl",
    "resolve_target",
    "run_mega_gate",
]
