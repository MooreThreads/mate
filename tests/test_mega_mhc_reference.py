"""Bitwise parity tests between exact ``mhc_fused_post_pre`` and eager reference math."""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("triton")

from mate.mega_mhc import mhc_fused_post_pre  # noqa: E402

_MUSA_ONLY = pytest.mark.skipif(
    not (hasattr(torch, "musa") and torch.musa.is_available()),
    reason="MUSA device required",
)


def sinkhorn(comb, iters, eps):
    comb = torch.exp(comb - comb.max(dim=-1, keepdim=True).values)
    comb = comb / comb.sum(dim=-1, keepdim=True) + eps
    comb = comb / (comb.sum(dim=-2, keepdim=True) + eps)
    for _ in range(iters - 1):
        comb = comb / (comb.sum(dim=-1, keepdim=True) + eps)
        comb = comb / (comb.sum(dim=-2, keepdim=True) + eps)
    return comb


def hc_mixes(residual, fn, scale, base, eps, iters, sink_eps, streams):
    tokens = residual.shape[0]
    flat = residual.reshape(tokens, streams * residual.shape[-1])
    rstd = torch.rsqrt(flat.float().pow(2).mean(-1, keepdim=True) + eps)
    mixes = (flat.float() @ fn.float().t()) * rstd
    pre = torch.sigmoid(mixes[:, :streams] * scale[0] + base[:streams]) + eps
    post = (
        torch.sigmoid(
            mixes[:, streams : 2 * streams] * scale[1] + base[streams : 2 * streams]
        )
        * 2.0
    )
    comb = mixes[:, 2 * streams :] * scale[2] + base[2 * streams :]
    return pre, post, sinkhorn(comb.view(tokens, streams, streams), iters, sink_eps)


def hc_post(x, residual, post, comb, dtype):
    acc = torch.einsum("nio,nih->noh", comb.float(), residual.float())
    acc = acc + post.float().unsqueeze(-1) * x.float().unsqueeze(1)
    return acc.to(dtype)


def hc_pre_apply_mix(x, mix, dtype):
    return torch.einsum("nm,nmh->nh", mix.float(), x.float()).to(dtype)


@_MUSA_ONLY
@pytest.mark.parametrize("tokens", [1, 4, 16])
def test_exact_mode_is_bitwise_the_reference(tokens):
    streams, hidden = 4, 4096
    generator = torch.Generator(device="cpu").manual_seed(7)
    x = torch.randn(tokens, hidden, generator=generator).to("musa").to(torch.bfloat16)
    residual = x.unsqueeze(1).repeat(1, streams, 1)
    fn = torch.randn((2 + streams) * streams, streams * hidden, generator=generator)
    fn = fn.to("musa") * 0.01
    scale = torch.rand(3, generator=generator).to("musa")
    base = torch.randn((2 + streams) * streams, generator=generator).to("musa")

    eps, sink_eps, repeat, post_mult = 1e-6, 1e-12, 20, 2.0
    pre, post, comb = hc_mixes(
        residual, fn, scale, base, eps, repeat, sink_eps, streams
    )
    expected_rc = hc_post(x, residual, post, comb, torch.bfloat16)
    expected_lin = hc_pre_apply_mix(expected_rc, pre, torch.bfloat16)

    got = mhc_fused_post_pre(
        x,
        residual,
        post,
        comb,
        fn,
        scale,
        base,
        rms_eps=eps,
        hc_pre_eps=eps,
        hc_sinkhorn_eps=sink_eps,
        hc_post_mult_value=post_mult,
        sinkhorn_repeat=repeat,
        exact=True,
        pre_from_trunk=True,
    )
    for name, mine, theirs in zip(
        ("residual_cur", "post_mix", "comb_mix", "layer_input"),
        got,
        (expected_rc, post, comb, expected_lin),
    ):
        mine = mine.reshape(theirs.shape)
        assert torch.equal(mine.float(), theirs.float()), f"{name} is not bitwise"
