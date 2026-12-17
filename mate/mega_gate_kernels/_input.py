"""Arguments belonging to one MegaGate call."""

from dataclasses import dataclass

import torch
from torch._subclasses.fake_tensor import FakeTensor


def address_remainder(tensor: torch.Tensor) -> int:
    """Byte offset modulo 16 for a real pointer or an aligned fake storage."""
    if isinstance(tensor, FakeTensor):
        return tensor.storage_offset() * tensor.element_size() % 16
    return tensor.data_ptr() % 16


@dataclass
class _MegaGateInput:
    x: torch.Tensor
    weight: torch.Tensor
    num_topk: int
    use_shared_as_routed: bool
    num_shared_experts: int
    routed_scaling_factor: float
    ep_rank: int
    scoring_func: str = "sqrtsoftplus"
    mask: torch.Tensor | None = None
    bias: torch.Tensor | None = None
    image_bias: torch.Tensor | None = None
    image_token_mask: torch.Tensor | None = None
    fix_routing_mask: torch.Tensor | None = None
    to_physical_map: torch.Tensor | None = None
    logical_count: torch.Tensor | None = None
    unmapped_topk_idx: torch.Tensor | None = None
    force_random: torch.Tensor | None = None
    out: tuple[torch.Tensor, torch.Tensor] | None = None
    backend: str | None = None

    @property
    def aligned_biases(self) -> bool:
        return all(
            tensor is None or address_remainder(tensor) == 0
            for tensor in (self.bias, self.image_bias)
        )
