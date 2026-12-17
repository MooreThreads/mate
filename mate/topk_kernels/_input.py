"""Private TopK request shared by selection and execution."""

from dataclasses import dataclass

import torch


@dataclass(kw_only=True)
class _TopkInput:
    """Mutable arguments for one TopK call.

    ``sanitize`` may replace ``input`` with a contiguous tensor and fills the
    prepared fields (``rows``, ``cols``, ``out_shape``) plus the output tensors,
    either the caller-provided ones or newly allocated ones.
    """

    input: torch.Tensor
    k: int
    dim: int = -1
    sorted: bool = False
    output: str = "both"
    values: torch.Tensor | None = None
    indices: torch.Tensor | None = None
    lengths: torch.Tensor | None = None
    correction_bias: torch.Tensor | None = None
    renormalize: bool = False
    rows: int = 0
    cols: int = 0
    out_shape: tuple[int, ...] = ()
