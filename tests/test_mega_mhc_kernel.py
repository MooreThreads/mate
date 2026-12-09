"""MP31 accuracy tests for ``mate.mega_mhc_kernel``."""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("triton")

from mate.mega_mhc import mhc_fused_post_pre  # noqa: E402
from mate.mega_mhc_kernel import (  # noqa: E402
    mhc_fused_post_pre_fused,
    mhc_post_mix_fused,
)

_MUSA = pytest.mark.skipif(
    not (hasattr(torch, "musa") and torch.musa.is_available()),
    reason="MUSA device required",
)

_HIDDEN = 1024


def _inputs(tokens, hidden=_HIDDEN, seed=0):
    hc = 4
    generator = torch.Generator(device="cpu").manual_seed(seed)
    residual = (
        torch.randn(tokens, hc, hidden, generator=generator)
        .to("musa")
        .to(torch.bfloat16)
    )
    x = torch.randn(tokens, hidden, generator=generator).to("musa").to(torch.bfloat16)
    fn = (
        torch.randn(2 * hc + hc * hc, hc * hidden, generator=generator).to("musa")
        * 0.01
    )
    hc_scale = torch.rand(3, generator=generator).to("musa")
    hc_base = torch.randn(2 * hc + hc * hc, generator=generator).to("musa")
    comb = torch.softmax(torch.randn(tokens, hc, hc, generator=generator), -1).to(
        "musa"
    )
    post = (torch.sigmoid(torch.randn(tokens, hc, 1, generator=generator)) * 2).to(
        "musa"
    )
    return x, residual, post, comb, fn, hc_scale, hc_base


_KW = dict(
    rms_eps=1e-6,
    hc_pre_eps=1e-3,
    hc_sinkhorn_eps=1e-12,
    hc_post_mult_value=2.0,
    sinkhorn_repeat=20,
)


def _ulp(values: torch.Tensor) -> float:
    return 2.0**-8 * values.float().abs().max().item()


@_MUSA
@pytest.mark.parametrize("tokens", [1, 4, 16, 64])
def test_post_mix_matches_einsum(tokens):
    x, residual, post, comb, *_ = _inputs(tokens)
    expected = (
        torch.einsum("tij,tih->tjh", comb, residual.to(torch.float32))
        + post.to(torch.float32) * x.to(torch.float32)[:, None, :]
    )
    got = mhc_post_mix_fused(x, residual, post, comb)
    diff = (got.float() - expected).abs().max().item()
    assert diff <= _ulp(expected), f"{diff} > one ulp"


@_MUSA
def test_post_mix_identity_is_exact():
    """``comb = I`` and ``post = 0`` return the residual unchanged."""
    x, residual, _, _, *_ = _inputs(2)
    eye = torch.eye(4, device="musa").expand(2, 4, 4).contiguous()
    zeros = torch.zeros(2, 4, 1, device="musa")
    assert torch.equal(mhc_post_mix_fused(x, residual, zeros, eye), residual)


@_MUSA
@pytest.mark.parametrize("tokens", [1, 16, 64, 256])
def test_fused_stage_matches_reference(tokens):
    args = _inputs(tokens)
    expected = mhc_fused_post_pre(*args, exact=True, **_KW)
    got = mhc_fused_post_pre_fused(*args, **_KW)
    assert len(got) == len(expected) == 4
    labels = ("residual", "post_mix", "comb_mix", "layer_input")
    for label, mine, theirs in zip(labels, got, expected):
        diff = (mine.float() - theirs.float()).abs().max().item()
        assert diff <= max(1e-4, _ulp(theirs)), f"{label}: {diff} > one ulp"


@_MUSA
def test_fp8_bytes_match_the_torch_cast():
    args = _inputs(4)
    reference = mhc_fused_post_pre(*args, **_KW)
    scale = 0.5 / reference[3].float().abs().max().item()
    post_mix, comb_mix, layer_input, fp8 = mhc_pre_fused_with_fp8(args, scale)
    expected = (layer_input.float() * scale).to(torch.float8_e4m3fn)
    ours = fp8.view(torch.uint8).to(torch.int32)
    theirs = expected.view(torch.uint8).to(torch.int32)
    delta = (ours - theirs).abs()
    # Triton and torch break exact FP8 half-ULP ties differently (RNE vs RTZ/RNA).
    assert delta.max().item() <= 1, f"fp8 differs by more than one ulp: {delta.max()}"
    assert (delta != 0).float().mean().item() < 0.02, (
        "too many fp8 mismatches for tie-breaking"
    )
    # The fp8 path must not perturb the bf16 output it is computed from.
    assert torch.equal(layer_input, mhc_pre_fused_bf16(args))


def mhc_pre_fused_bf16(args):
    from mate.mega_mhc_kernel import mhc_pre_fused

    x, residual, post, comb, fn, hc_scale, hc_base = args
    residual_cur = mhc_post_mix_fused(x, residual, post, comb)
    return mhc_pre_fused(
        residual_cur,
        fn,
        hc_scale,
        hc_base,
        _KW["rms_eps"],
        _KW["hc_pre_eps"],
        _KW["hc_sinkhorn_eps"],
        _KW["hc_post_mult_value"],
        _KW["sinkhorn_repeat"],
    )[2]


def mhc_pre_fused_with_fp8(args, scale):
    from mate.mega_mhc_kernel import mhc_pre_fused

    x, residual, post, comb, fn, hc_scale, hc_base = args
    residual_cur = mhc_post_mix_fused(x, residual, post, comb)
    post_mix, comb_mix, layer_input, fp8 = mhc_pre_fused(
        residual_cur,
        fn,
        hc_scale,
        hc_base,
        *(
            _KW["rms_eps"],
            _KW["hc_pre_eps"],
            _KW["hc_sinkhorn_eps"],
            _KW["hc_post_mult_value"],
            _KW["sinkhorn_repeat"],
        ),
        fp8_scale=scale,
    )
    return post_mix, comb_mix, layer_input, fp8
