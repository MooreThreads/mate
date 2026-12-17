"""Validation and output allocation shared by TopK implementations."""

import torch

from ._input import _TopkInput

_SUPPORTED_DTYPES = (torch.float32, torch.bfloat16, torch.float16)
_OUTPUT_MODES = ("both", "indices", "values")


def sanitize_topk(inputs: _TopkInput, *, max_cols: int, max_k: int) -> None:
    scores = inputs.input

    if not isinstance(scores, torch.Tensor):
        raise TypeError(f"input must be a torch.Tensor, got {type(scores)!r}")
    if scores.dim() == 0:
        raise ValueError("input must have at least one dimension")
    if not isinstance(inputs.k, int) or isinstance(inputs.k, bool):
        raise TypeError(f"k must be an int, got {type(inputs.k)!r}")

    dim = inputs.dim
    if not isinstance(dim, int) or isinstance(dim, bool):
        raise TypeError(f"dim must be an int, got {type(dim)!r}")
    if dim < 0:
        dim += scores.dim()
    if dim != scores.dim() - 1:
        raise ValueError(
            f"Topk only supports the last dimension, got dim={inputs.dim} "
            f"for a {scores.dim()}D input"
        )

    if scores.dtype not in _SUPPORTED_DTYPES:
        raise TypeError(
            f"unsupported input dtype {scores.dtype}; expected one of "
            f"{', '.join(str(dtype) for dtype in _SUPPORTED_DTYPES)}"
        )
    if not scores.is_contiguous():
        scores = scores.contiguous()

    cols = int(scores.shape[-1])
    if cols <= 0:
        raise ValueError(f"input.shape[-1] must be positive, got {cols}")
    if cols > max_cols:
        raise ValueError(
            f"Topk currently supports at most {max_cols} candidates per row, got {cols}"
        )
    if not 0 < inputs.k <= min(max_k, cols):
        raise ValueError(
            f"k must satisfy 0 < k <= min({max_k}, {cols}), got {inputs.k}"
        )

    if inputs.output not in _OUTPUT_MODES:
        raise ValueError(
            f"output must be one of {_OUTPUT_MODES}, got {inputs.output!r}"
        )

    if not isinstance(inputs.renormalize, bool):
        raise TypeError(f"renormalize must be a bool, got {type(inputs.renormalize)!r}")
    if inputs.renormalize and inputs.output == "indices":
        raise ValueError("renormalize requires the values output")

    bias = inputs.correction_bias
    if bias is not None:
        if not isinstance(bias, torch.Tensor):
            raise TypeError(
                f"correction_bias must be a torch.Tensor, got {type(bias)!r}"
            )
        if bias.device != scores.device:
            raise ValueError("correction_bias must be on the same device as input")
        if bias.dim() != 1 or int(bias.shape[0]) != cols:
            raise ValueError(
                f"correction_bias must be a 1-D tensor of length {cols}, "
                f"got shape {tuple(bias.shape)}"
            )
        if bias.dtype != torch.float32:
            bias = bias.to(torch.float32)
        if not bias.is_contiguous():
            bias = bias.contiguous()
        inputs.correction_bias = bias

    rows = scores.numel() // cols
    out_shape = tuple(scores.shape[:-1]) + (inputs.k,)
    if inputs.output != "indices":
        inputs.values = prepare_output(
            inputs.values, "values", out_shape, torch.float32, scores
        )
    else:
        inputs.values = None
    if inputs.output != "values":
        inputs.indices = prepare_output(
            inputs.indices, "indices", out_shape, torch.int32, scores
        )
    else:
        inputs.indices = None

    inputs.input = scores.view(rows, cols)
    inputs.rows = rows
    inputs.cols = cols
    inputs.out_shape = out_shape


def prepare_output(
    out: torch.Tensor | None,
    name: str,
    out_shape: tuple[int, ...],
    dtype: torch.dtype,
    scores: torch.Tensor,
) -> torch.Tensor:
    if out is None:
        return torch.empty(out_shape, dtype=dtype, device=scores.device)
    if not isinstance(out, torch.Tensor):
        raise TypeError(f"{name} must be a torch.Tensor, got {type(out)!r}")
    if out.dtype != dtype:
        raise TypeError(f"{name} must be {dtype}, got {out.dtype}")
    if tuple(out.shape) != out_shape:
        raise ValueError(f"{name} shape must be {out_shape}, got {tuple(out.shape)}")
    if out.device != scores.device:
        raise ValueError(f"{name} must be on the same device as input")
    if not out.is_contiguous():
        raise ValueError(f"{name} must be contiguous")
    return out
