"""Shared tensor and scratch contract for MegaMHC implementations."""

from numbers import Integral

import torch

from mate.execution_context import is_fake_mode
from ._input import _MegaMHCInput

_SUPPORTED_HIDDEN_SIZES = (3072, 4096, 5120)
_SHIFTED_ALIAS_PAIR = frozenset(("new_prev_mix", "shifted_prev_mix"))


def _span(tensor: torch.Tensor) -> tuple[int, int]:
    start = tensor.data_ptr()
    if tensor.is_contiguous():
        return start, start + tensor.nbytes
    if tensor.numel() == 0:
        return start, start
    span = 1 + sum((n - 1) * stride for n, stride in zip(tensor.shape, tensor.stride()))
    return start, start + span * tensor.element_size()


def _check_tensor(
    name: str,
    value: object,
    shape: tuple[int, ...],
    dtype: torch.dtype,
    device: torch.device,
) -> torch.Tensor:
    if (
        not isinstance(value, torch.Tensor)
        or value.shape != shape
        or value.dtype != dtype
    ):
        raise ValueError(f"{name} must be {dtype} {shape}")
    if not value.is_contiguous() or value.device != device:
        raise ValueError(f"{name} must be contiguous on {device}")
    return value


def sanitize_inputs(inputs: _MegaMHCInput) -> None:
    i = inputs
    x = i.x
    if x.ndim != 2:
        raise ValueError("x must have shape [M,H]")
    rows, hidden = x.shape
    if hidden not in _SUPPORTED_HIDDEN_SIZES or rows > 1048576:
        raise ValueError("MegaMHC requires H3072/H4096/H5120 and M<=1048576")

    hc_mult = i.hc_mult
    if type(hc_mult) is not int:
        if not isinstance(hc_mult, Integral):
            raise ValueError("MegaMHC requires hc_mult=4")
        hc_mult = int(hc_mult)
        i.hc_mult = hc_mult
    if hc_mult != 4:
        raise ValueError("MegaMHC requires hc_mult=4")

    sinkhorn = i.num_sinkhorn_iters
    if type(sinkhorn) is not int:
        if not isinstance(sinkhorn, Integral):
            raise ValueError("num_sinkhorn_iters must be a positive integer")
        sinkhorn = int(sinkhorn)
        i.num_sinkhorn_iters = sinkhorn
    if sinkhorn < 1:
        raise ValueError("num_sinkhorn_iters must be a positive integer")

    shifted_prev_mix = i.shifted_prev_mix
    new_prev_mix = i.new_prev_mix
    if (shifted_prev_mix is None) != (new_prev_mix is None):
        raise ValueError("shifted_prev_mix and new_prev_mix must be supplied together")

    y_fp8 = i.y_fp8
    y_gemm_sf = i.y_gemm_sf
    if (y_fp8 is None) != (y_gemm_sf is None):
        raise ValueError("y_fp8 and y_gemm_sf must be supplied together")

    dev = x.device
    bf16 = torch.bfloat16
    fp32 = torch.float32
    shape_mh = (rows, hidden)
    shape_m4h = (rows, 4, hidden)
    shape_m41 = (rows, 4, 1)
    shape_m44 = (rows, 4, 4)

    _check_tensor("x", x, shape_mh, bf16, dev)
    residual = _check_tensor("residual", i.residual, shape_m4h, bf16, dev)
    post_mix = _check_tensor("post_mix", i.post_mix, shape_m41, fp32, dev)
    comb_res_mix = _check_tensor("comb_res_mix", i.comb_res_mix, shape_m44, fp32, dev)
    fn = _check_tensor("fn", i.fn, (24, 4 * hidden), fp32, dev)
    mix_scales = _check_tensor("mix_scales", i.mix_scales, (3,), fp32, dev)
    mix_bases = _check_tensor("mix_bases", i.mix_bases, (24,), fp32, dev)
    rmsnorm_weight = _check_tensor(
        "rmsnorm_weight", i.rmsnorm_weight, (hidden,), bf16, dev
    )
    new_residual = _check_tensor("new_residual", i.new_residual, shape_m4h, bf16, dev)
    new_post_mix = _check_tensor("new_post_mix", i.new_post_mix, shape_m41, fp32, dev)
    new_comb_res_mix = _check_tensor(
        "new_comb_res_mix", i.new_comb_res_mix, shape_m44, fp32, dev
    )
    y_bf16 = _check_tensor("y_bf16", i.y_bf16, shape_mh, bf16, dev)

    if shifted_prev_mix is not None:
        shifted_prev_mix = _check_tensor(
            "shifted_prev_mix", shifted_prev_mix, shape_m41, fp32, dev
        )
        new_prev_mix = _check_tensor("new_prev_mix", new_prev_mix, shape_m41, fp32, dev)

    if y_fp8 is not None:
        if (
            not isinstance(y_fp8, torch.Tensor)
            or y_fp8.shape != shape_mh
            or y_fp8.dtype != torch.float8_e4m3fn
            or not y_fp8.is_contiguous()
            or y_fp8.device != dev
        ):
            raise ValueError("y_fp8 must be contiguous E4M3 [M,H] on the input device")
        expected_stride = (1, (rows + 3) // 4 * 4)
        if (
            not isinstance(y_gemm_sf, torch.Tensor)
            or y_gemm_sf.shape != (rows, hidden // 128)
            or y_gemm_sf.dtype != torch.int32
            or y_gemm_sf.stride() != expected_stride
            or y_gemm_sf.device != dev
        ):
            actual_stride = (
                tuple(y_gemm_sf.stride())
                if isinstance(y_gemm_sf, torch.Tensor)
                else None
            )
            raise ValueError(
                "y_gemm_sf must be packed int32 [M,H/128] with "
                f"stride {expected_stride}; got {actual_stride}"
            )

    if not is_fake_mode():
        rem = fn.data_ptr() & 15
        if rem:
            raise ValueError(f"fn must be 16-byte aligned; got data_ptr()%16={rem}")

        # Build (start, end, is_output, name) spans; all tensors except y_gemm_sf
        # are already verified contiguous.
        spans: list[tuple[int, int, bool, str]] = [
            (x.data_ptr(), x.data_ptr() + x.nbytes, False, "x"),
            (
                residual.data_ptr(),
                residual.data_ptr() + residual.nbytes,
                False,
                "residual",
            ),
            (
                post_mix.data_ptr(),
                post_mix.data_ptr() + post_mix.nbytes,
                False,
                "post_mix",
            ),
            (
                comb_res_mix.data_ptr(),
                comb_res_mix.data_ptr() + comb_res_mix.nbytes,
                False,
                "comb_res_mix",
            ),
            (fn.data_ptr(), fn.data_ptr() + fn.nbytes, False, "fn"),
            (
                mix_scales.data_ptr(),
                mix_scales.data_ptr() + mix_scales.nbytes,
                False,
                "mix_scales",
            ),
            (
                mix_bases.data_ptr(),
                mix_bases.data_ptr() + mix_bases.nbytes,
                False,
                "mix_bases",
            ),
            (
                rmsnorm_weight.data_ptr(),
                rmsnorm_weight.data_ptr() + rmsnorm_weight.nbytes,
                False,
                "rmsnorm_weight",
            ),
            (
                new_residual.data_ptr(),
                new_residual.data_ptr() + new_residual.nbytes,
                True,
                "new_residual",
            ),
            (
                new_post_mix.data_ptr(),
                new_post_mix.data_ptr() + new_post_mix.nbytes,
                True,
                "new_post_mix",
            ),
            (
                new_comb_res_mix.data_ptr(),
                new_comb_res_mix.data_ptr() + new_comb_res_mix.nbytes,
                True,
                "new_comb_res_mix",
            ),
            (y_bf16.data_ptr(), y_bf16.data_ptr() + y_bf16.nbytes, True, "y_bf16"),
        ]
        if shifted_prev_mix is not None and new_prev_mix is not None:
            p0 = shifted_prev_mix.data_ptr()
            p1 = new_prev_mix.data_ptr()
            spans.append((p0, p0 + shifted_prev_mix.nbytes, False, "shifted_prev_mix"))
            spans.append((p1, p1 + new_prev_mix.nbytes, True, "new_prev_mix"))
        if y_fp8 is not None and y_gemm_sf is not None:
            pf = y_fp8.data_ptr()
            spans.append((pf, pf + y_fp8.nbytes, True, "y_fp8"))
            sf_start, sf_end = _span(y_gemm_sf)
            spans.append((sf_start, sf_end, True, "y_gemm_sf"))

        spans.sort()
        count = len(spans)
        for idx in range(count):
            a_start, a_end, a_out, a_name = spans[idx]
            if a_start == a_end:
                continue
            for jdx in range(idx + 1, count):
                b_start, b_end, b_out, b_name = spans[jdx]
                if b_start >= a_end:
                    break
                if b_start == b_end or (not a_out and not b_out):
                    continue
                if (
                    a_start == b_start
                    and a_end == b_end
                    and {a_name, b_name} == _SHIFTED_ALIAS_PAIR
                ):
                    continue
                raise ValueError(f"overlapping buffers: {a_name}, {b_name}")

    if dev.type != "musa":
        raise ValueError("MegaMHC requires MUSA tensors")
