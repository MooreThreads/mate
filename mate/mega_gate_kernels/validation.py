"""Shared MegaGate tensor contract and caller-buffer validation."""

import math
import torch

from mate.execution_context import is_fake_mode

from ._input import _MegaGateInput, address_remainder

_MAX_FP32 = float(torch.finfo(torch.float32).max)
_MAX_HIDDEN = 2**31 - 256


def _is_valid_fp32_scale(value: object) -> bool:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return False
    try:
        scale_f = float(value)
    except OverflowError:
        return False
    return math.isfinite(scale_f) and abs(scale_f) <= _MAX_FP32


def _contiguous_span(tensor: torch.Tensor) -> tuple[int, int]:
    start = tensor.data_ptr()
    numel = tensor.numel()
    return start, start + numel * tensor.element_size()


def _strided_2d_overlaps_interval(tensor: torch.Tensor, other: tuple[int, int]) -> bool:
    """Exact O(1) overlap check between a 2D unit-inner-stride tensor and [c, d)."""
    rows, cols = tensor.shape
    c, d = other
    if rows == 0 or cols == 0 or c >= d:
        return False
    elem = tensor.element_size()
    start = tensor.data_ptr()
    width = cols * elem
    step = tensor.stride(0) * elem
    end = start + (rows - 1) * step + width
    if start >= d or c >= end:
        return False
    if rows == 1 or step <= width:
        return True
    first = 0 if c <= start else (c - start) // step
    for cand in (first, first + 1):
        if 0 <= cand < rows:
            row_start = start + cand * step
            if row_start < d and c < row_start + width:
                return True
    return False


def _check_tensor(
    t: object,
    shape: tuple[int, ...],
    dtype: torch.dtype,
    device: torch.device,
    name: str,
    *,
    strided: bool = False,
) -> str | None:
    if not isinstance(t, torch.Tensor) or t.shape != shape or t.dtype != dtype:
        return f"{name} must have shape {shape} and dtype {dtype}"
    if t.device != device or t.device.type != "musa":
        return f"{name} must be on the input MUSA device"
    if strided:
        s0, s1 = t.stride()
        if s1 != 1 or s0 < 0 or (shape[0] > 1 and s0 < shape[1]):
            return (
                f"{name} must have unit inner stride and nonoverlapping rows; "
                f"got stride {t.stride()} for shape {shape}"
            )
    elif not t.is_contiguous():
        return f"{name} must be contiguous; got stride {t.stride()}"
    return None


def check_inputs(i: _MegaGateInput) -> str | None:
    """Validate MegaGate tensor metadata and caller buffers without mutating inputs."""
    if not isinstance(i.x, torch.Tensor) or not isinstance(i.weight, torch.Tensor):
        return "x and weight must be MUSA bfloat16 tensors"
    if i.x.ndim != 2 or i.weight.ndim != 2:
        return "x and weight must be matrices"
    rows, hidden = i.x.shape
    experts = i.weight.shape[0]
    if rows > 2**20:
        return "require T <= 2**20"
    if (
        hidden <= 0
        or hidden > _MAX_HIDDEN
        or hidden % 256
        or not 0 < experts <= 512
        or experts % 4
    ):
        return "require 0 < H < 2**31, H % 256 == 0, E in [4,512], E % 4 == 0"
    if (
        not isinstance(i.num_topk, int)
        or isinstance(i.num_topk, bool)
        or not 0 < i.num_topk <= experts
    ):
        return "num_topk must be an integer in [1,E]"
    if (
        not isinstance(i.ep_rank, int)
        or isinstance(i.ep_rank, bool)
        or not 0 <= i.ep_rank < 2**31
    ):
        return "ep_rank must be a nonnegative int32"
    if not _is_valid_fp32_scale(i.routed_scaling_factor) or (
        i.scoring_func != "sqrtsoftplus"
    ):
        return "require finite float32 scaling and scoring_func='sqrtsoftplus'"
    if not isinstance(i.use_shared_as_routed, bool):
        return "use_shared_as_routed must be a bool"
    if i.use_shared_as_routed:
        if (
            not isinstance(i.num_shared_experts, int)
            or isinstance(i.num_shared_experts, bool)
            or i.num_shared_experts not in (1, 2)
            or i.num_topk % i.num_shared_experts
            or experts % (i.num_topk // i.num_shared_experts)
        ):
            return "invalid shared-expert count or divisibility"
        shared = i.num_shared_experts
    else:
        shared = 0
    if i.num_topk + shared > 32:
        return "num_topk plus shared experts must not exceed 32"

    device = i.x.device
    err = _check_tensor(i.x, (rows, hidden), torch.bfloat16, device, "x")
    if err is not None:
        return err
    err = _check_tensor(i.weight, (experts, hidden), torch.bfloat16, device, "weight")
    if err is not None:
        return err
    if rows > 0:
        remainder = address_remainder(i.x)
        if remainder:
            return f"x must be 16-byte aligned for TME; got byte remainder {remainder}"
        remainder = address_remainder(i.weight)
        if remainder:
            return f"weight must be 16-byte aligned for TME; got byte remainder {remainder}"

    row_shape = (rows,)
    if i.mask is not None:
        err = _check_tensor(i.mask, row_shape, torch.bool, device, "mask")
        if err is not None:
            return err
    if i.image_token_mask is not None:
        err = _check_tensor(
            i.image_token_mask, row_shape, torch.bool, device, "image_token_mask"
        )
        if err is not None:
            return err
    if i.fix_routing_mask is not None:
        err = _check_tensor(
            i.fix_routing_mask, row_shape, torch.bool, device, "fix_routing_mask"
        )
        if err is not None:
            return err
    if i.force_random is not None:
        err = _check_tensor(
            i.force_random, row_shape, torch.bool, device, "force_random"
        )
        if err is not None:
            return err
    expert_shape = (experts,)
    if i.bias is not None:
        err = _check_tensor(i.bias, expert_shape, torch.float32, device, "bias")
        if err is not None:
            return err
    if i.image_bias is not None:
        err = _check_tensor(
            i.image_bias, expert_shape, torch.float32, device, "image_bias"
        )
        if err is not None:
            return err
    if (i.image_bias is None) != (i.image_token_mask is None):
        return "image_bias and image_token_mask must be provided together"
    if (i.to_physical_map is None) != (i.logical_count is None):
        return "to_physical_map and logical_count must be provided together"
    if i.to_physical_map is not None:
        if i.to_physical_map.ndim != 2 or i.to_physical_map.shape[1] <= 0:
            return "to_physical_map must be a nonempty matrix"
        if (experts + shared) * i.to_physical_map.shape[1] >= 2**31:
            return "to_physical_map capacity must be less than 2**31"
        err = _check_tensor(
            i.to_physical_map,
            (experts + shared, i.to_physical_map.shape[1]),
            torch.int32,
            device,
            "to_physical_map",
        )
        if err is not None:
            return err
        err = _check_tensor(
            i.logical_count, (experts + shared,), torch.int32, device, "logical_count"
        )
        if err is not None:
            return err
    if i.fix_routing_mask is not None and i.unmapped_topk_idx is None:
        return "fix_routing_mask requires unmapped_topk_idx"
    if i.unmapped_topk_idx is not None:
        err = _check_tensor(
            i.unmapped_topk_idx,
            (rows, i.num_topk),
            torch.int64,
            device,
            "unmapped_topk_idx",
            strided=True,
        )
        if err is not None:
            return err
    shape = (rows, i.num_topk + shared)
    if i.out is not None:
        if not isinstance(i.out, (tuple, list)) or len(i.out) != 2:
            return "out must contain indices and weights"
        err = _check_tensor(i.out[0], shape, torch.int64, device, "out indices")
        if err is not None:
            return err
        err = _check_tensor(i.out[1], shape, torch.float32, device, "out weights")
        if err is not None:
            return err
    if is_fake_mode():
        return None
    contiguous_outputs: list[torch.Tensor] = list(i.out) if i.out is not None else []
    if not contiguous_outputs and i.unmapped_topk_idx is None:
        return None
    input_spans = [_contiguous_span(i.x), _contiguous_span(i.weight)]
    for t in (
        i.mask,
        i.bias,
        i.image_bias,
        i.image_token_mask,
        i.fix_routing_mask,
        i.to_physical_map,
        i.logical_count,
        i.force_random,
    ):
        if t is not None:
            input_spans.append(_contiguous_span(t))
    output_spans: list[tuple[int, int]] = []
    for output in contiguous_outputs:
        a, b = _contiguous_span(output)
        for c, d in input_spans:
            if a < d and c < b:
                return "MegaGate output buffers must not overlap inputs or each other"
        for c, d in output_spans:
            if a < d and c < b:
                return "MegaGate output buffers must not overlap inputs or each other"
        output_spans.append((a, b))
    if i.unmapped_topk_idx is not None:
        for span in (*input_spans, *output_spans):
            if _strided_2d_overlaps_interval(i.unmapped_topk_idx, span):
                return "MegaGate output buffers must not overlap inputs or each other"
    return None


def validate_fixed_routing_indices(i: _MegaGateInput) -> None:
    """Validate active fixed logical expert IDs once inside the input device guard."""
    if (
        i.fix_routing_mask is None
        or i.unmapped_topk_idx is None
        or i.x.shape[0] == 0
        or torch.musa.is_current_stream_capturing()
    ):
        return
    experts = i.weight.shape[0]
    active_fixed = i.fix_routing_mask
    if i.mask is not None:
        active_fixed = active_fixed & i.mask
    if i.force_random is not None:
        active_fixed = active_fixed & ~i.force_random
    invalid = (i.unmapped_topk_idx < 0) | (i.unmapped_topk_idx >= experts)
    if bool((active_fixed.unsqueeze(1) & invalid).any().item()):
        raise ValueError(f"fixed expert indices must be in [0, {experts})")


def prepare_inputs(i: _MegaGateInput) -> None:
    """Allocate missing output buffers and normalize caller-provided output pairs."""
    rows = i.x.shape[0]
    shared = i.num_shared_experts if i.use_shared_as_routed else 0
    shape = (rows, i.num_topk + shared)
    if i.out is None:
        i.out = (
            torch.empty(shape, device=i.x.device, dtype=torch.int64),
            torch.empty(shape, device=i.x.device, dtype=torch.float32),
        )
    else:
        i.out = (i.out[0], i.out[1])
