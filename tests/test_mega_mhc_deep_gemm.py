# SPDX-License-Identifier: Apache-2.0
"""DeepGEMM ``mega_mhc`` parity tests (vLLM + deepinfer + FP8 + MUSA Graph)."""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("triton")

from mate.mega_mhc import _mixes_from_source, mega_mhc  # noqa: E402

_MUSA_ONLY = pytest.mark.skipif(
    not (hasattr(torch, "musa") and torch.musa.is_available()),
    reason="MUSA device required",
)


def _reference(
    x,
    residual,
    prev_mix,
    post_mix,
    comb,
    fn,
    scales,
    bases,
    streams,
    norm_eps,
    pre_eps,
    post_scale,
    sink_eps,
    iters,
    norm_weight,
    norm_eps2,
    norm_scale=1.0,
):
    acc = torch.einsum("nio,nih->noh", comb.float(), residual.float())
    acc = acc + post_mix.reshape(-1, streams, 1).float() * x.float().unsqueeze(1)
    new_res = acc.to(torch.bfloat16)

    pre, post, comb_next = _mixes_from_source(
        new_res.reshape(new_res.shape[0], streams * new_res.shape[-1]).float(),
        fn,
        scales,
        bases,
        norm_eps,
        pre_eps,
        sink_eps,
        post_scale,
        iters,
        streams,
    )
    active_prev = prev_mix.reshape(-1, streams).float() if prev_mix is not None else pre
    layer_input = torch.einsum("nm,nmh->nh", active_prev, new_res.float()).to(
        torch.bfloat16
    )
    f = layer_input.float()
    rstd = torch.rsqrt(f.square().mean(-1, keepdim=True) + norm_eps2)
    y = (f * rstd * norm_weight.float()).to(torch.bfloat16)
    if norm_scale != 1.0:
        y = (y.float() * norm_scale).to(torch.bfloat16)
    return new_res, pre, post.reshape(-1, streams, 1), comb_next, y


def _make_case(tokens: int, hidden: int = 4096, seed: int = 11):
    streams = 4
    gen = torch.Generator().manual_seed(seed)
    x = (torch.randn(tokens, hidden, generator=gen) * 0.2).to("musa").to(torch.bfloat16)
    residual = (
        (torch.randn(tokens, streams, hidden, generator=gen) * 0.2)
        .to("musa")
        .to(torch.bfloat16)
    )
    fn = (
        torch.randn((2 + streams) * streams, hidden * streams, generator=gen) * 0.01
    ).to("musa")
    scales = torch.rand(3, generator=gen).to("musa")
    bases = torch.randn((2 + streams) * streams, generator=gen).to("musa")
    prev_mix = torch.sigmoid(torch.randn(tokens, streams, 1, generator=gen)).to("musa")
    _, post_mix, comb = _mixes_from_source(
        residual.reshape(tokens, streams * hidden).float(),
        fn,
        scales,
        bases,
        1e-6,
        1e-3,
        1e-12,
        2.0,
        20,
        streams,
    )
    weight = torch.randn(hidden, generator=gen).to("musa").to(torch.bfloat16)
    return (
        x,
        residual,
        prev_mix,
        post_mix.unsqueeze(-1),
        comb,
        fn,
        scales,
        bases,
        weight,
    )


@_MUSA_ONLY
@pytest.mark.parametrize("tokens", [1, 4, 16, 96])
def test_mega_mhc_exact_is_bitwise_and_fused_matches_within_ulp(tokens):
    hidden = 4096 if tokens <= 16 else 1024
    x, residual, prev_mix, post_mix, comb, fn, scales, bases, weight = _make_case(
        tokens, hidden=hidden
    )
    expected = _reference(
        x,
        residual,
        prev_mix,
        post_mix,
        comb,
        fn,
        scales,
        bases,
        4,
        1e-6,
        1e-3,
        2.0,
        1e-12,
        20,
        weight,
        1e-6,
    )

    exact_got = mega_mhc(
        x=x,
        residual=residual,
        shifted_prev_mix=prev_mix,
        post_mix=post_mix,
        comb_res_mix=comb,
        fn=fn,
        mix_scales=scales,
        mix_bases=bases,
        hc_mult=4,
        hc_norm_eps=1e-6,
        hc_pre_eps=1e-3,
        hc_post_scale=2.0,
        sinkhorn_eps=1e-12,
        num_sinkhorn_iters=20,
        rmsnorm_weight=weight,
        rmsnorm_eps=1e-6,
        exact=True,
    )
    for name, mine, theirs in zip(
        ("new_residual", "new_prev_mix", "new_post_mix", "new_comb_res_mix", "y_bf16"),
        exact_got,
        expected,
    ):
        assert torch.equal(mine.reshape(theirs.shape).float(), theirs.float()), (
            f"{name} exact mode is not bitwise"
        )

    # vLLM passes new_prev_mix with 3D shape (tokens, 4, 1).
    out_buffers = {
        "new_residual": torch.empty_like(residual),
        "new_prev_mix": torch.empty(tokens, 4, 1, device="musa", dtype=torch.float32),
        "new_post_mix": torch.empty(tokens, 4, 1, device="musa", dtype=torch.float32),
        "new_comb_res_mix": torch.empty(
            tokens, 4, 4, device="musa", dtype=torch.float32
        ),
        "y_bf16": torch.empty(tokens, hidden, device="musa", dtype=torch.bfloat16),
    }
    fused_got = mega_mhc(
        x=x,
        residual=residual,
        shifted_prev_mix=prev_mix,
        post_mix=post_mix,
        comb_res_mix=comb,
        fn=fn,
        mix_scales=scales,
        mix_bases=bases,
        hc_mult=4,
        hc_norm_eps=1e-6,
        hc_pre_eps=1e-3,
        hc_post_scale=2.0,
        sinkhorn_eps=1e-12,
        num_sinkhorn_iters=20,
        rmsnorm_weight=weight,
        rmsnorm_eps=1e-6,
        **out_buffers,
    )
    for (name, buf), produced, theirs in zip(out_buffers.items(), fused_got, expected):
        assert torch.equal(buf.float(), produced.reshape(buf.shape).float())
        diff = (buf.reshape(theirs.shape).float() - theirs.float()).abs().max().item()
        tol = max(1e-4, 2.0**-7 * theirs.float().abs().max().item())
        assert diff <= tol, f"{name} diff {diff} > {tol}"


@_MUSA_ONLY
@pytest.mark.parametrize("tokens", [4, 64])
@pytest.mark.parametrize("sf_dtype", [torch.float32, torch.int32])
def test_deepinfer_positional_and_fp8_epilogue_contract(tokens, sf_dtype):
    hidden = 1024
    x, residual, prev_mix, post_mix, comb, fn, scales, bases, weight = _make_case(
        tokens, hidden=hidden, seed=17
    )
    y_bf16 = torch.empty((tokens, hidden), device="musa", dtype=torch.bfloat16)
    y_fp8 = torch.empty((tokens, hidden), device="musa", dtype=torch.float8_e4m3fn)
    y_sf = torch.empty((tokens, hidden // 128), device="musa", dtype=sf_dtype)

    ref_bf16 = torch.empty_like(y_bf16)
    ref_fp8 = torch.empty_like(y_fp8)
    ref_sf = torch.empty_like(y_sf)

    # Positional 5-arg call as used by deepinfer
    mega_mhc(
        x,
        residual,
        prev_mix,
        post_mix,
        comb,
        fn=fn,
        mix_scales=scales,
        mix_bases=bases,
        hc_mult=4,
        hc_norm_eps=1e-6,
        hc_pre_eps=1e-3,
        hc_post_scale=2.0,
        sinkhorn_eps=1e-12,
        num_sinkhorn_iters=20,
        rmsnorm_weight=weight,
        rmsnorm_eps=1e-6,
        rmsnorm_scale=0.75,
        y_bf16=y_bf16,
        y_fp8=y_fp8,
        y_routed_sf=y_sf,
    )
    mega_mhc(
        x,
        residual,
        prev_mix,
        post_mix,
        comb,
        fn=fn,
        mix_scales=scales,
        mix_bases=bases,
        hc_mult=4,
        hc_norm_eps=1e-6,
        hc_pre_eps=1e-3,
        hc_post_scale=2.0,
        sinkhorn_eps=1e-12,
        num_sinkhorn_iters=20,
        rmsnorm_weight=weight,
        rmsnorm_eps=1e-6,
        rmsnorm_scale=0.75,
        y_bf16=ref_bf16,
        y_fp8=ref_fp8,
        y_routed_sf=ref_sf,
        exact=True,
    )

    if sf_dtype == torch.int32:
        assert torch.equal(y_sf, ref_sf)
    else:
        torch.testing.assert_close(y_sf, ref_sf, rtol=1e-2, atol=1e-4)

    delta_fp8 = (y_fp8.view(torch.uint8).int() - ref_fp8.view(torch.uint8).int()).abs()
    assert (delta_fp8 <= 1).float().mean().item() > 0.98


@_MUSA_ONLY
def test_nonshifted_mega_mhc_and_musa_graph_capture():
    tokens, hidden = 8, 1024
    x, residual, _, post_mix, comb, fn, scales, bases, weight = _make_case(
        tokens, hidden=hidden, seed=29
    )
    outs = {
        "new_residual": torch.empty_like(residual),
        "new_prev_mix": torch.empty(tokens, 4, 1, device="musa"),
        "new_post_mix": torch.empty(tokens, 4, 1, device="musa"),
        "new_comb_res_mix": torch.empty(tokens, 4, 4, device="musa"),
        "y_bf16": torch.empty_like(x),
    }
    kw = dict(
        fn=fn,
        mix_scales=scales,
        mix_bases=bases,
        hc_mult=4,
        hc_norm_eps=1e-6,
        hc_pre_eps=1e-3,
        hc_post_scale=2.0,
        sinkhorn_eps=1e-12,
        num_sinkhorn_iters=20,
        rmsnorm_weight=weight,
        rmsnorm_eps=1e-6,
    )
    # Non-shifted mode (shifted_prev_mix=None)
    mega_mhc(x, residual, None, post_mix, comb, **kw, **outs)
    ref = _reference(
        x,
        residual,
        None,
        post_mix,
        comb,
        fn,
        scales,
        bases,
        4,
        1e-6,
        1e-3,
        2.0,
        1e-12,
        20,
        weight,
        1e-6,
    )
    torch.testing.assert_close(outs["y_bf16"], ref[4], rtol=1e-2, atol=1e-2)

    # Shifted MUSA Graph capture
    prev = torch.sigmoid(torch.randn(tokens, 4, 1, device="musa"))
    s = torch.musa.Stream()
    s.wait_stream(torch.musa.current_stream())
    with torch.musa.stream(s):
        for _ in range(3):
            mega_mhc(x, residual, prev, post_mix, comb, **kw, **outs)
    torch.musa.current_stream().wait_stream(s)

    g = torch.musa.MUSAGraph()
    with torch.musa.graph(g):
        mega_mhc(x, residual, prev, post_mix, comb, **kw, **outs)
    g.replay()
    torch.musa.synchronize()
    ref_s = _reference(
        x,
        residual,
        prev,
        post_mix,
        comb,
        fn,
        scales,
        bases,
        4,
        1e-6,
        1e-3,
        2.0,
        1e-12,
        20,
        weight,
        1e-6,
    )
    torch.testing.assert_close(outs["y_bf16"], ref_s[4], rtol=1e-2, atol=1e-2)
