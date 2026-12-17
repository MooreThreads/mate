"""Drop-in DeepSelect API backed by MATE's exact indexer TopK.

No upstream CUDA/MUSA extension is imported. Wrapper overhead, including the
GPU NaN mask, is part of the wrapper's real call path and must be benchmarked.
"""

from __future__ import annotations

from functools import lru_cache
from typing import Optional, Tuple

import torch
from torch._guards import active_fake_mode
from torch._subclasses.fake_tensor import FakeTensor

import mate
from mate.execution_context import (
    dry_run_context,
    is_dry_run_enabled,
    skip_kernel_launch_if_dry_run,
)
from mate.topk_kernels.indexer import (
    get_topk_indexer_module,
    get_topk_singlepass_module,
)
from mate.topk_kernels.policy import (
    MP31_ARCH,
    decode_suits,
    persistent_config as _persistent_config,
    resolve_target,
    singlepass_suits,
    workspace_words,
)

from ._build import get_topk_deepselect_bridge_module


@lru_cache(maxsize=1)
def get_stride_requirement() -> Tuple[int, int]:
    # Input rows need no extra alignment; output rows follow the 32-byte
    # allocation contract used by upstream callers.
    return (1, 32)


@lru_cache(maxsize=16)
def _native_device(device: torch.device) -> bool:
    # Only immutable hardware metadata is cached, always keyed by input device.
    return resolve_target(device) == MP31_ARCH


def _is_16b_aligned(tensor: torch.Tensor) -> bool:
    if isinstance(tensor, FakeTensor):
        return (tensor.storage_offset() * tensor.element_size()) % 16 == 0
    return tensor.data_ptr() % 16 == 0


def _is_direct_2d_output(
    tensor: Optional[torch.Tensor], expected_dtype: torch.dtype, width: int
) -> bool:
    return (
        tensor is not None
        and tensor.dtype == expected_dtype
        and tensor.is_contiguous()
        and tensor.stride(0) == width
    )


def _out(out, name, shape, dtype, device):
    if out is None:
        return None
    if not isinstance(out, torch.Tensor):
        raise TypeError(f"{name} must be a torch.Tensor")
    if out.dtype != dtype or out.device != device or tuple(out.shape) != shape:
        raise ValueError(
            f"{name} must have dtype {dtype}, shape {shape}, and input device"
        )
    if out.stride(1) != 1 or (out.shape[0] > 1 and out.stride(0) < shape[1]):
        raise ValueError(f"{name} columns must be contiguous and rows nonoverlapping")
    return out


def topk(
    input: torch.Tensor,
    topk: int,
    sorted: bool = False,
    begin: Optional[torch.Tensor] = None,
    end: Optional[torch.Tensor] = None,
    indices_type: torch.dtype = torch.int64,
    sorted_index: bool = False,
    hint: Optional[torch.Tensor] = None,
    output_idx: Optional[torch.Tensor] = None,
    output_idx_offset: Optional[torch.Tensor] = None,
    idx_oob_fill_value: int = 2147483647,
    value_oob_fill_value: float = float("-inf"),
    return_value: bool = True,
    abort_when_nan_found: bool = True,
    output_value: Optional[torch.Tensor] = None,
) -> Tuple[Optional[torch.Tensor], torch.Tensor]:
    """Select top-k with the upstream DeepSelect signature.

    ``end`` is a device int32 prefix length. ``begin`` and ``hint`` remain
    unsupported. NaNs are checked on device. Eligible sorted FP32 calls
    abort in their native epilogue, and generic calls use torch._assert_async.
    """
    if not isinstance(input, torch.Tensor) or input.ndim != 2:
        raise ValueError("input must be a 2-D torch.Tensor")
    device, dtype = input.device, input.dtype
    if begin is not None:
        raise NotImplementedError("begin is not supported by the MATE bridge")
    if hint is not None:
        raise NotImplementedError("hint is not supported by the MATE bridge")
    if not isinstance(topk, int) or isinstance(topk, bool) or topk <= 0 or topk > 2048:
        raise ValueError("topk must satisfy 0 < topk <= 2048")
    if (
        not isinstance(sorted, bool)
        or not isinstance(sorted_index, bool)
        or not isinstance(return_value, bool)
    ):
        raise TypeError("sorted, sorted_index, and return_value must be bool")
    if indices_type not in (torch.int32, torch.int64):
        raise TypeError("indices_type must be torch.int32 or torch.int64")
    if dtype not in (torch.float16, torch.bfloat16, torch.float32):
        raise TypeError("input must be fp16, bf16, or fp32")
    rows, cols = input.shape
    lengths = None
    if end is not None:
        if (
            not isinstance(end, torch.Tensor)
            or end.dtype != torch.int32
            or end.device != device
            or end.shape != (rows,)
            or end.stride(0) != 1
        ):
            raise ValueError("end must be contiguous int32 shape (batch,) on device")
        lengths = end
    if output_value is not None and not return_value:
        raise ValueError("output_value requires return_value=True")
    if output_value is not None:
        output_value = _out(output_value, "output_value", (rows, topk), dtype, device)
    if output_idx is not None:
        output_idx = _out(output_idx, "output_idx", (rows, topk), indices_type, device)
    if output_idx_offset is not None:
        if (
            not isinstance(output_idx_offset, torch.Tensor)
            or output_idx_offset.dtype != torch.int32
            or output_idx_offset.device != device
            or output_idx_offset.shape != (rows,)
            or output_idx_offset.stride(0) != 1
        ):
            raise ValueError(
                "output_idx_offset must be contiguous int32 shape (batch,) on device"
            )
    if not isinstance(idx_oob_fill_value, int) or not isinstance(
        value_oob_fill_value, (int, float)
    ):
        raise TypeError("fill values must be numeric")
    assert_async = getattr(torch, "_assert_async", None)
    # The FP32 selector ranks NaNs first. Checking its selected values covers
    # the whole row without materializing a second full-size scores tensor.
    if (
        device.type in ("musa", "privateuseone")
        and dtype == torch.float32
        and sorted
        and return_value
        and abort_when_nan_found is True
        and not sorted_index
        and lengths is None
        and output_idx_offset is None
        and singlepass_suits(rows, cols, topk, dtype)
        and input.is_contiguous()
        and _is_16b_aligned(input)
        and _native_device(device)
    ):
        module = get_topk_singlepass_module()
        if skip_kernel_launch_if_dry_run():
            values = (
                output_value
                if output_value is not None
                else torch.empty((rows, topk), dtype=torch.float32, device=device)
            )
            ids_out = (
                output_idx
                if output_idx is not None
                else torch.empty((rows, topk), dtype=indices_type, device=device)
            )
            return values, ids_out
        values = (
            output_value
            if _is_direct_2d_output(output_value, torch.float32, topk)
            else torch.empty((rows, topk), dtype=torch.float32, device=device)
        )
        if indices_type == torch.int32:
            ids = (
                output_idx
                if _is_direct_2d_output(output_idx, torch.int32, topk)
                else torch.empty((rows, topk), dtype=torch.int32, device=device)
            )
            converted = None
        else:
            ids = torch.empty((rows, topk), dtype=torch.int32, device=device)
            converted = (
                output_idx
                if _is_direct_2d_output(output_idx, torch.int64, topk)
                else torch.empty((rows, topk), dtype=torch.int64, device=device)
            )
        module.run(input, None, values, ids, topk, True)
        module.postprocess_sorted_fp32(values, ids, converted)
        ids_out = ids if converted is None else converted
        if output_idx is not None and ids_out is not output_idx:
            output_idx.copy_(ids_out)
            ids_out = output_idx
        if output_value is not None and values is not output_value:
            output_value.copy_(values)
            values = output_value
        return values, ids_out
    if (
        device.type in ("musa", "privateuseone")
        and lengths is not None
        and indices_type == torch.int32
        and not return_value
        and not sorted
        and not sorted_index
        and abort_when_nan_found is False
        and output_idx_offset is None
        and input.stride(1) == 1
        and input.stride(0) >= cols
        and (output_idx is None or output_idx.is_contiguous())
        and -(2**31) <= idx_oob_fill_value < 2**31
        and decode_suits(rows, cols, topk, dtype, resolve_target(device))
    ):
        module = get_topk_indexer_module()
        out = output_idx
        if out is None:
            out = torch.empty((rows, topk), dtype=torch.int32, device=device)
        if not skip_kernel_launch_if_dry_run():
            module.run_decode(input, lengths, out, idx_oob_fill_value, True)
        return None, out
    # This BF16 path reports NaNs through the output sentinel.
    if (
        device.type in ("musa", "privateuseone")
        and dtype == torch.bfloat16
        and indices_type == torch.int32
        and not return_value
        and not sorted
        and not sorted_index
        and abort_when_nan_found is False
        and topk <= cols
        and topk % 8 == 0
        and input.stride(1) == 1
        and input.stride(0) >= cols
        and (
            output_idx is None
            or (output_idx.is_contiguous() and output_idx.stride(0) == topk)
        )
        and -(2**31) <= idx_oob_fill_value < 2**31
        and _native_device(device)
    ):
        module = get_topk_deepselect_bridge_module()
        out = output_idx
        if out is None:
            out = torch.empty((rows, topk), dtype=torch.int32, device=device)
        if skip_kernel_launch_if_dry_run():
            return None, out
        persist_config = (
            _persistent_config(rows, cols)
            if cols > 16384
            and cols <= 2**31 - 1
            and cols % 8 == 0
            and end is None
            and output_idx_offset is None
            and input.is_contiguous()
            and input.stride(0) == cols
            and _is_16b_aligned(input)
            and out.is_contiguous()
            and topk <= 2048
            else None
        )
        if persist_config is not None:
            persist_parts, persist_threads = persist_config
            workspace = torch.empty(
                (workspace_words(rows, cols, topk, persist_config),),
                dtype=torch.int32,
                device=device,
            )
            if module.run_deepselect_persist(
                input, out, topk, persist_parts, persist_threads, workspace
            ):
                return None, out
        if rows <= 65535 and cols <= 2**31 - 1:
            workspace = None
            sampled = (
                (
                    rows >= 512
                    and 16384 <= cols <= 1048576
                    and cols % 4096 == 0
                    or rows <= 12
                    and 524288 <= cols <= 1048576
                    and cols % 256 == 0
                )
                and topk == 512
                and end is None
                and output_idx_offset is None
                and input.stride(0) == cols
                and _is_16b_aligned(input)
            )
            if not sampled and (cols > 16384 or topk > 1024):
                workspace = torch.empty(
                    (workspace_words(rows, cols, topk, None),),
                    dtype=torch.int32,
                    device=device,
                )
            module.run_deepselect_fast(
                input, end, out, output_idx_offset, topk, idx_oob_fill_value, workspace
            )
            return None, out
        clean_native = torch.empty((rows, cols), dtype=torch.bfloat16, device=device)
        flags_native = torch.empty((rows,), dtype=torch.int32, device=device)
        module.run_deepselect(
            input,
            end,
            out,
            output_idx_offset,
            topk,
            idx_oob_fill_value,
            0,
            clean_native,
            flags_native,
        )
        return None, out
    # k>cols is legal upstream: extend with initialized unreachable columns.
    work_cols = max(cols, topk)
    if is_dry_run_enabled():
        if abort_when_nan_found and assert_async is None:
            raise NotImplementedError(
                "torch._assert_async is required for NaN abort mode"
            )
        with dry_run_context(allow_non_fake_inputs=True):
            mode = active_fake_mode()
            assert mode is not None
            if work_cols != cols:
                work_fake = torch.empty((rows, work_cols), dtype=dtype, device=device)
                lengths_fake = (
                    torch.empty((rows,), dtype=torch.int32, device=device)
                    if lengths is None
                    else (
                        lengths
                        if isinstance(lengths, FakeTensor)
                        else mode.from_tensor(lengths)
                    )
                )
            else:
                work_fake = (
                    input if isinstance(input, FakeTensor) else mode.from_tensor(input)
                )
                lengths_fake = (
                    lengths
                    if lengths is None or isinstance(lengths, FakeTensor)
                    else mode.from_tensor(lengths)
                )
            mate.topk(
                work_fake,
                topk,
                lengths=lengths_fake,
                sorted=sorted,
                output="both",
                override_backend="musa",
            )
        ids_out = (
            output_idx
            if output_idx is not None
            else torch.empty((rows, topk), dtype=indices_type, device=device)
        )
        if return_value:
            out_values = (
                output_value
                if output_value is not None
                else torch.empty((rows, topk), dtype=dtype, device=device)
            )
        else:
            out_values = None
        return out_values, ids_out
    if work_cols != cols:
        work = torch.full(
            (rows, work_cols),
            torch.finfo(dtype).min,
            device=device,
            dtype=dtype,
        )
        work[:, :cols].copy_(input)
        if lengths is None:
            lengths = torch.full((rows,), cols, device=device, dtype=torch.int32)
    else:
        work = input
    positions = torch.arange(work_cols, device=device, dtype=torch.int64)[None, :]
    valid_prefix = positions < (lengths[:, None] if lengths is not None else cols)
    nan_rows = torch.isnan(work) & valid_prefix
    if lengths is None:
        must_check = torch.full((rows,), cols > topk, device=device, dtype=torch.bool)
    else:
        must_check = lengths > topk
    row_nan = nan_rows.any(dim=1) & must_check
    if abort_when_nan_found:
        if assert_async is None:
            raise NotImplementedError(
                "torch._assert_async is required for NaN abort mode"
            )
        assert_async(~row_nan.any(), "DeepSelect input contains NaN")
    # MATE's exact indexer must never see NaN. Affected non-abort rows receive
    # the upstream sentinel after selection; NaN positions are not candidates.
    clean = torch.where(torch.isnan(work), torch.full_like(work, -float("inf")), work)
    # Algorithm selection belongs to the shared MUSA implementation.
    values, ids = mate.topk(
        clean,
        topk,
        lengths=lengths,
        sorted=sorted,
        output="both",
        override_backend="musa",
    )
    # Re-read selected values from the original input so short rows preserve
    # NaNs exactly as upstream's direct-copy path does.
    source_values = work.gather(1, ids.clamp_min(0).to(torch.int64))
    values = torch.where((ids >= 0) & (ids < cols), source_values, values)
    if sorted_index:
        order_key = torch.where(
            ids >= 0, ids.to(torch.int64), torch.full_like(ids, work_cols)
        )
        order = order_key.argsort(dim=1, stable=True)
        ids = ids.gather(1, order)
        values = values.gather(1, order)
    valid = (ids >= 0) & (ids < cols)
    if lengths is not None:
        valid &= ids < lengths[:, None]
    # Upstream directly gathers prefix columns when a row has <= k valid
    # entries, including NaN values, then fills the remainder.
    if lengths is not None:
        short = lengths <= topk
        direct_ids = torch.arange(topk, device=device, dtype=torch.int32)[
            None, :
        ].expand(rows, -1)
        direct_values = work[:, :topk]
        direct_valid = direct_ids < lengths[:, None]
        ids = torch.where(short[:, None], direct_ids, ids)
        values = torch.where(short[:, None], direct_values, values)
        valid = torch.where(short[:, None], direct_valid, valid)
    ids64 = ids.to(torch.int64)
    if output_idx_offset is not None:
        ids64 = torch.where(
            valid, ids64 + output_idx_offset[:, None].to(torch.int64), ids64
        )
    ids64 = torch.where(valid, ids64, torch.full_like(ids64, idx_oob_fill_value))
    if not abort_when_nan_found:
        sentinel = torch.tensor(0x3F3F3F3F, device=device, dtype=torch.int64)
        ids64 = torch.where(
            row_nan[:, None] & (torch.arange(topk, device=device)[None, :] == 0),
            sentinel,
            ids64,
        )
    ids_out = ids64.to(indices_type)
    if output_idx is not None:
        output_idx.copy_(ids_out)
        ids_out = output_idx
    if return_value:
        out_values = values.to(dtype)
        out_values = torch.where(
            valid, out_values, torch.full_like(out_values, value_oob_fill_value)
        )
        if output_value is not None:
            output_value.copy_(out_values)
            out_values = output_value
    else:
        out_values = None
    return out_values, ids_out
