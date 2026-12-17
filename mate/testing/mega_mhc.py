"""Reusable MegaMHC test fixtures and independent numerical references."""

from typing import Any

import torch

import mate
from mate.execution_context import (
    dry_run_context,
    is_dry_run_enabled,
    raise_complete_if_dry_run,
)


def make_case(
    rows: int,
    hidden: int,
    shifted: bool,
    device: str | torch.device = "musa",
    *,
    seed: int = 20261105,
) -> dict[str, Any]:
    """Create a public MegaMHC input dictionary without private input objects."""
    device = torch.device(device)
    generator = torch.Generator(device=device).manual_seed(seed)

    def randn(shape, dtype):
        return torch.randn(shape, device=device, dtype=dtype, generator=generator)

    inputs: dict[str, Any] = dict(
        x=randn((rows, hidden), torch.bfloat16) * 0.1,
        residual=randn((rows, 4, hidden), torch.bfloat16) * 0.1,
        shifted_prev_mix=randn((rows, 4, 1), torch.float32).sigmoid()
        if shifted
        else None,
        post_mix=randn((rows, 4, 1), torch.float32).sigmoid(),
        comb_res_mix=randn((rows, 4, 4), torch.float32).sigmoid(),
        fn=randn((24, 4 * hidden), torch.float32) * 0.01,
        mix_scales=torch.tensor((0.8, 0.7, 0.5), device=device),
        mix_bases=randn((24,), torch.float32) * 0.1,
        hc_mult=4,
        hc_norm_eps=2e-5,
        hc_pre_eps=3e-4,
        hc_post_scale=1.25,
        sinkhorn_eps=2e-6,
        num_sinkhorn_iters=20,
        rmsnorm_weight=(randn((hidden,), torch.float32) * 0.1 + 1).bfloat16(),
        rmsnorm_eps=7e-6,
        rmsnorm_scale=1.25,
    )
    inputs["comb_res_mix"] /= inputs["comb_res_mix"].sum(dim=1, keepdim=True)
    return inputs


def make_outputs(inputs: dict[str, Any]) -> dict[str, Any]:
    """Allocate the caller-owned public MegaMHC output buffers."""
    x = inputs["x"]
    residual = inputs["residual"]
    post_mix = inputs["post_mix"]
    comb_res_mix = inputs["comb_res_mix"]
    shifted_prev_mix = inputs["shifted_prev_mix"]
    return {
        "new_residual": torch.empty_like(residual),
        "new_prev_mix": torch.empty_like(post_mix)
        if shifted_prev_mix is not None
        else None,
        "new_post_mix": torch.empty_like(post_mix),
        "new_comb_res_mix": torch.empty_like(comb_res_mix),
        "y_bf16": torch.empty_like(x),
    }


def add_fp8_outputs(
    inputs: dict[str, Any],
    outputs: dict[str, Any],
    *,
    sf_stride: int | None = None,
) -> None:
    """Add optional contiguous E4M3 and packed G32 scale outputs in place."""
    x = inputs["x"]
    rows, hidden = x.shape
    stride = (rows + 3) // 4 * 4 if sf_stride is None else sf_stride
    outputs.update(
        y_fp8=torch.empty_like(x, dtype=torch.float8_e4m3fn),
        y_gemm_sf=torch.empty_strided(
            (rows, hidden // 128),
            (1, stride),
            dtype=torch.int32,
            device=x.device,
        ),
    )


def offset_view(value: torch.Tensor, offset: int) -> torch.Tensor:
    """Return a contiguous view with ``offset`` elements before its base."""
    if not offset:
        return value
    storage = torch.empty(
        value.numel() + offset, dtype=value.dtype, device=value.device
    )
    result = storage[offset:].view_as(value)
    result.copy_(value)
    return result


def cpu_case(case: dict[str, Any]) -> dict[str, Any]:
    """Clone tensor inputs to CPU for the independent BF16 oracle."""
    return {
        name: value.cpu() if isinstance(value, torch.Tensor) else value
        for name, value in case.items()
    }


def run_mega_mhc(
    case: dict[str, Any],
    outputs: dict[str, Any],
) -> None:
    """Invoke the public entry point and stop before numeric checks in dry-run."""
    assert mate.mega_mhc(**case, **outputs) is None
    raise_complete_if_dry_run()


def assert_matches_reference(
    case: dict[str, Any],
    outputs: dict[str, Any],
) -> None:
    """Check public outputs against a CPU projection and BF16-boundary oracle."""
    expected = mhc_reference(**cpu_case(case))
    for name, reference in expected.items():
        actual = outputs[name].cpu()
        assert torch.isfinite(actual.float()).all(), name
        assert normalized_error(actual, reference) < 5e-5, name


def assert_fp8_matches_bf16(outputs: dict[str, Any]) -> None:
    """Compare E4M3 bytes and packed scale codes, including non-finite bytes."""
    expected_fp8, expected_sf = quantize_mhc_reference(outputs["y_bf16"].cpu())
    assert torch.equal(
        outputs["y_fp8"].cpu().view(torch.uint8), expected_fp8.view(torch.uint8)
    )
    assert torch.equal(outputs["y_gemm_sf"].cpu(), expected_sf)


def assert_dry_run_preserves_buffers(
    case: dict[str, Any],
    outputs: dict[str, Any],
) -> None:
    """Compile a public call and compare real sentinel storage after the scope."""
    if is_dry_run_enabled():
        run_mega_mhc(case, outputs)
    tensors = [
        value
        for value in {**case, **outputs}.values()
        if isinstance(value, torch.Tensor)
    ]
    for index, value in enumerate(tensors):
        value.fill_(index + 1)
    expected = [value.clone() for value in tensors]
    with dry_run_context(allow_non_fake_inputs=True):
        assert mate.mega_mhc(**case, **outputs) is None
    torch.musa.synchronize()
    for actual, reference in zip(tensors, expected):
        if actual.dtype == torch.float8_e4m3fn:
            actual, reference = actual.view(torch.uint8), reference.view(torch.uint8)
        assert torch.equal(actual, reference)


def normalized_error(actual: torch.Tensor, expected: torch.Tensor) -> float:
    """Return the scale-independent squared relative error used by tests."""
    a, b = actual.double(), expected.double()
    denominator = (a.square() + b.square()).sum()
    return 0.0 if denominator == 0 else float(1 - 2 * (a * b).sum() / denominator)


def _sinkhorn_reference(value: torch.Tensor, repeat: int, eps: float) -> torch.Tensor:
    value = value.softmax(dim=-1) + eps
    value = value / (value.sum(dim=-2, keepdim=True) + eps)
    for _ in range(repeat - 1):
        value = value / (value.sum(dim=-1, keepdim=True) + eps)
        value = value / (value.sum(dim=-2, keepdim=True) + eps)
    return value


@torch.no_grad()
def mhc_reference(
    x: torch.Tensor,
    residual: torch.Tensor,
    post_mix: torch.Tensor,
    comb_res_mix: torch.Tensor,
    fn: torch.Tensor,
    mix_scales: torch.Tensor,
    mix_bases: torch.Tensor,
    rmsnorm_weight: torch.Tensor,
    hc_mult: int,
    hc_norm_eps: float,
    hc_pre_eps: float,
    hc_post_scale: float,
    sinkhorn_eps: float,
    num_sinkhorn_iters: int,
    rmsnorm_eps: float,
    rmsnorm_scale: float,
    shifted_prev_mix: torch.Tensor | None = None,
) -> dict[str, torch.Tensor]:
    new_residual = x.float().unsqueeze(1) * post_mix
    new_residual += torch.einsum("tij,tih->tjh", comb_res_mix, residual.float())
    new_residual = new_residual.bfloat16()
    norm_input = (
        None
        if shifted_prev_mix is None
        else (new_residual.float() * shifted_prev_mix).sum(dim=1).bfloat16()
    )

    old_allow_tf32 = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    try:
        mixes = new_residual.flatten(1).float() @ fn.mT
    finally:
        torch.backends.cuda.matmul.allow_tf32 = old_allow_tf32
    hc_sqr_sum = new_residual.float().square().sum((1, 2))
    mixes *= torch.rsqrt(hc_sqr_sum / (hc_mult * x.size(1)) + hc_norm_eps).unsqueeze(1)
    scales = torch.cat(
        (
            mix_scales[0].expand(hc_mult),
            mix_scales[1].expand(hc_mult),
            mix_scales[2].expand(hc_mult * hc_mult),
        )
    )
    mixes = mixes * scales + mix_bases
    new_prev_mix = mixes[:, :hc_mult].sigmoid().unsqueeze(2) + hc_pre_eps
    new_post_mix = (
        mixes[:, hc_mult : 2 * hc_mult].sigmoid() * hc_post_scale
    ).unsqueeze(2)
    new_comb_res_mix = _sinkhorn_reference(
        mixes[:, 2 * hc_mult :].view(-1, hc_mult, hc_mult),
        num_sinkhorn_iters,
        sinkhorn_eps,
    )
    if norm_input is None:
        norm_input = (new_residual.float() * new_prev_mix).sum(dim=1).bfloat16()

    norm_input_float = norm_input.float()
    y_bf16 = (
        norm_input_float
        * torch.rsqrt(norm_input_float.square().mean(1) + rmsnorm_eps).unsqueeze(1)
        * (rmsnorm_weight.float() * rmsnorm_scale)
    ).bfloat16()
    result = {
        "new_residual": new_residual,
        "new_post_mix": new_post_mix,
        "new_comb_res_mix": new_comb_res_mix,
        "y_bf16": y_bf16,
    }
    if shifted_prev_mix is not None:
        result["new_prev_mix"] = new_prev_mix
    return result


def quantize_mhc_reference(y_bf16: torch.Tensor):
    """Independent G32 E4M3/UE8M0 oracle, including canonical non-finites.

    A G32 group containing a non-finite value uses UE8M0 code 254 (the
    representable ``2**127`` scale).  Non-finite source elements are emitted
    with the canonical E4M3FN byte ``0x7f``; finite groups retain their own
    independently selected power-of-two scales.
    """
    if y_bf16.ndim != 2 or y_bf16.shape[1] % 128:
        raise ValueError(
            "quantize_mhc_reference requires [rows, hidden] with hidden divisible by 128"
        )
    rows, hidden = y_bf16.shape
    values = y_bf16.float().reshape(rows, hidden // 32, 32)
    finite = torch.isfinite(values)
    finite_values = values.abs().masked_fill(~finite, 0)
    scale = finite_values.amax(-1).clamp_min(1e-4) / 448.0
    finite_exponent = torch.ceil(torch.log2(scale.double())).to(torch.int64)
    has_nonfinite = ~finite.all(dim=-1)
    exponent = torch.where(
        has_nonfinite,
        torch.full_like(finite_exponent, 127),
        finite_exponent,
    )
    fp8 = (
        (values * torch.exp2(-exponent.double()).float().unsqueeze(-1))
        .reshape_as(y_bf16)
        .to(torch.float8_e4m3fn)
    )
    fp8_bytes = fp8.view(torch.uint8)
    fp8_bytes[~finite.reshape_as(fp8_bytes)] = 0x7F
    codes = exponent + 127
    shifts = torch.tensor([0, 8, 16, 24], device=y_bf16.device)
    packed = (codes.reshape(rows, hidden // 128, 4) << shifts).sum(-1).to(torch.int32)
    return fp8, packed
