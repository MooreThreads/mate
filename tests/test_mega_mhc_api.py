# SPDX-License-Identifier: Apache-2.0
"""Contract and multi-regime tests for ``mate.mega_mhc``."""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")
mega_mhc = pytest.importorskip("mate.mega_mhc")

_MUSA = pytest.mark.skipif(
    not (hasattr(torch, "musa") and torch.musa.is_available()),
    reason="MUSA device required",
)


def _streams(tokens=4, hidden=256, dtype=torch.bfloat16, device="cpu"):
    x = torch.zeros(tokens, hidden, dtype=dtype, device=device)
    residual = torch.zeros(tokens, 4, hidden, dtype=dtype, device=device)
    return x, residual


def test_public_api_present():
    for name in (
        "check_mega_mhc_support",
        "get_mega_mhc_capabilities",
        "is_mega_mhc_available",
        "mega_mhc",
        "mhc_fused_post_pre",
        "mhc_logits_fused",
        "mhc_sinkhorn",
        "build_mhc_block_table",
    ):
        assert hasattr(mega_mhc, name)
        assert name in mega_mhc.__all__


def test_gate_rejects_a_cpu_request():
    x, residual = _streams()
    supported, why = mega_mhc.check_mega_mhc_support(x=x, residual=residual)
    assert supported is False
    assert "not importable" in why or "musa" in why


@_MUSA
@pytest.mark.parametrize(
    "tokens, hidden, streams, dtype, x_hidden, reason",
    [
        (4, 250, 4, torch.bfloat16, 250, "multiple of 64"),
        (4, 256, 8, torch.bfloat16, 256, "[tokens,4,hidden]"),
        (4, 256, 4, torch.float32, 256, "bf16"),
        (4, 256, 4, torch.bfloat16, 128, "x must be"),
    ],
)
def test_shape_rules(tokens, hidden, streams, dtype, x_hidden, reason):
    x = torch.zeros(tokens, x_hidden, dtype=dtype, device="musa")
    residual = torch.zeros(tokens, streams, hidden, dtype=dtype, device="musa")
    supported, why = mega_mhc.check_mega_mhc_support(x=x, residual=residual)
    assert supported is False
    assert reason in why, why


@_MUSA
@pytest.mark.parametrize(
    "tokens, hidden",
    [
        (1, 4096),
        (16, 7168),
        (256, 4096),
        (3702, 3072),  # MAGI-2 diffusion token count & hidden size
    ],
)
def test_gate_accepts_decode_prefill_and_magi2_shapes(tokens, hidden):
    x = torch.zeros(tokens, hidden, dtype=torch.bfloat16, device="musa")
    residual = torch.zeros(tokens, 4, hidden, dtype=torch.bfloat16, device="musa")
    assert mega_mhc.check_mega_mhc_support(x=x, residual=residual) == (True, "ok")


@_MUSA
@pytest.mark.parametrize(
    "tokens, hidden, repeat", [(4, 4096, 20), (1, 256, 20), (16, 3072, 4)]
)
def test_torch_pre_is_bitwise_the_reference(tokens, hidden, repeat):
    from tests.ref_mhc_post_pre import mhc_pre_reference

    hc = 4
    generator = torch.Generator(device="cpu").manual_seed(11)
    residual = (
        torch.randn(tokens, hc, hidden, generator=generator)
        .to("musa")
        .to(torch.bfloat16)
    )
    fn = (
        torch.randn(2 * hc + hc * hc, hc * hidden, generator=generator).to("musa")
        * 0.01
    )
    scale = torch.rand(3, generator=generator).to("musa")
    base = torch.randn(2 * hc + hc * hc, generator=generator).to("musa")
    args = (residual, fn, scale, base, 1e-6, 1e-3, 1e-12, 2.0, repeat)
    for name, mine, theirs in zip(
        ("post_mix", "comb_mix", "layer_input"),
        mega_mhc.mhc_pre_torch(*args),
        mhc_pre_reference(*args),
    ):
        assert torch.equal(mine, theirs), (
            f"{name} differs at {tokens}x{hidden}x{repeat}"
        )


@_MUSA
@pytest.mark.parametrize("tokens", [4, 96])
@pytest.mark.parametrize("sinkhorn_mode", ["row_softmax", "matrix_exp"])
@pytest.mark.parametrize("with_norm", [False, True])
def test_fused_post_pre_matches_exact_across_modes(tokens, sinkhorn_mode, with_norm):
    hc, hidden = 4, 1024
    gen = torch.Generator(device="cpu").manual_seed(23)
    residual = (
        torch.randn(tokens, hc, hidden, generator=gen).to("musa").to(torch.bfloat16)
    )
    x = torch.randn(tokens, hidden, generator=gen).to("musa").to(torch.bfloat16)
    fn = torch.randn(24, hc * hidden, generator=gen).to("musa") * 0.01
    # Exercise 24-element per-entry scale on matrix_exp (MAGI-2) and [3] on row_softmax.
    hc_scale = (
        torch.rand(24, generator=gen).to("musa")
        if sinkhorn_mode == "matrix_exp"
        else torch.rand(3, generator=gen).to("musa")
    )
    hc_base = torch.randn(24, generator=gen).to("musa")
    comb = torch.softmax(torch.randn(tokens, hc, hc, generator=gen), -1).to("musa")
    post = (torch.sigmoid(torch.randn(tokens, hc, 1, generator=gen)) * 2.0).to("musa")
    norm_w = (
        torch.randn(hidden, generator=gen).to("musa").to(torch.bfloat16)
        if with_norm
        else None
    )

    kw = dict(
        rms_eps=1e-6,
        hc_pre_eps=1e-3,
        hc_sinkhorn_eps=1e-12,
        hc_post_mult_value=2.0,
        sinkhorn_repeat=20,
        norm_weight=norm_w,
        norm_eps=1e-6,
        sinkhorn_mode=sinkhorn_mode,
    )
    exact = mega_mhc.mhc_fused_post_pre(
        x, residual, post, comb, fn, hc_scale, hc_base, exact=True, **kw
    )
    fast = mega_mhc.mhc_fused_post_pre(
        x, residual, post, comb, fn, hc_scale, hc_base, exact=False, **kw
    )
    for label, a, b in zip(("res", "post", "comb", "lin"), exact, fast):
        diff = (a.float() - b.float()).abs().max().item()
        tol = max(1e-4, 2.0**-7 * b.float().abs().max().item())
        assert diff <= tol, f"{label}: {diff} > {tol}"


@_MUSA
def test_magi2_multimodal_logits_and_sinkhorn_match_exact():
    hc, hidden = 4, 3072
    group_sizes = (120, 75, 190)
    tokens = sum(group_sizes)
    gen = torch.Generator(device="cpu").manual_seed(31)
    flattened = (
        torch.randn(tokens, hc * hidden, generator=gen).to("musa").to(torch.bfloat16)
    )
    phi_fused = torch.randn(hc * hidden, 24, generator=gen).to("musa") * 0.01
    prenorm_w = (
        torch.randn(len(group_sizes), hc * hidden, generator=gen).to("musa") * 0.1
    )
    table = mega_mhc.build_mhc_block_table(group_sizes, device="musa")

    ref_logits = mega_mhc.mhc_logits_fused(
        flattened,
        phi_fused,
        rms_eps=1e-6,
        prenorm_weight=prenorm_w,
        prenorm_weight_offset=1.0,
        modality_table=table,
        exact=True,
    )
    got_logits = mega_mhc.mhc_logits_fused(
        flattened,
        phi_fused,
        rms_eps=1e-6,
        prenorm_weight=prenorm_w,
        prenorm_weight_offset=1.0,
        modality_table=table,
        exact=False,
    )
    torch.testing.assert_close(got_logits, ref_logits, rtol=1e-4, atol=1e-5)

    res_logits = got_logits[:, 8:].reshape(tokens, 4, 4)
    ref_sink = mega_mhc.mhc_sinkhorn(
        res_logits, iterations=20, epsilon=1e-12, sinkhorn_mode="matrix_exp", exact=True
    )
    got_sink = mega_mhc.mhc_sinkhorn(
        res_logits,
        iterations=20,
        epsilon=1e-12,
        sinkhorn_mode="matrix_exp",
        exact=False,
    )
    torch.testing.assert_close(got_sink, ref_sink, rtol=1e-5, atol=1e-6)


@_MUSA
def test_tilelang_vs_triton_parity_and_musa_graph_replay(monkeypatch):
    pytest.importorskip("tilelang")
    from mate.mega_mhc_kernel import mhc_fused_post_pre_fused, prewarm_mega_tilelang

    hc, hidden, tokens = 4, 3072, 260
    gen = torch.Generator(device="cpu").manual_seed(47)
    x = torch.randn(tokens, hidden, generator=gen).to("musa").to(torch.bfloat16)
    res = torch.randn(tokens, hc, hidden, generator=gen).to("musa").to(torch.bfloat16)
    post = (torch.sigmoid(torch.randn(tokens, hc, 1, generator=gen)) * 2.0).to("musa")
    comb = torch.softmax(torch.randn(tokens, hc, hc, generator=gen), -1).to("musa")
    fn = (torch.randn(24, hc * hidden, generator=gen) * 0.01).to("musa")
    sc = torch.rand(3, generator=gen).to("musa")
    bs = torch.randn(24, generator=gen).to("musa")
    nw = (torch.randn(hidden, generator=gen) * 0.1 + 1.0).to("musa")
    pw = (torch.randn(hc * hidden, generator=gen) * 0.1).to("musa")

    kw = dict(
        rms_eps=1e-6,
        hc_pre_eps=0.0,
        hc_sinkhorn_eps=1e-12,
        hc_post_mult_value=2.0,
        sinkhorn_repeat=20,
        norm_weight=nw,
        norm_eps=1e-6,
        prenorm_weight=pw,
        prenorm_weight_offset=1.0,
        sinkhorn_mode="matrix_exp",
    )

    monkeypatch.setenv("MATE_MEGA_TILELANG", "0")
    triton_out = mhc_fused_post_pre_fused(x, res, post, comb, fn, sc, bs, **kw)

    monkeypatch.setenv("MATE_MEGA_TILELANG", "1")
    prewarm_mega_tilelang(hidden_size=hidden, num_modalities=3, device=x.device)
    tl_out = mhc_fused_post_pre_fused(x, res, post, comb, fn, sc, bs, **kw)

    for label, a, b in zip(("res", "post", "comb", "lin"), tl_out, triton_out):
        torch.testing.assert_close(a.float(), b.float(), rtol=1e-2, atol=1e-2, msg=label)

    # Verify MUSAGraph stream capture & replay of TileLang MEGA-MHC path
    static_x = x.clone()
    g = torch.musa.MUSAGraph()
    with torch.musa.graph(g):
        g_out = mhc_fused_post_pre_fused(static_x, res, post, comb, fn, sc, bs, **kw)
    static_x.mul_(0.5)
    g.replay()
    torch.musa.synchronize()
    eager_after = mhc_fused_post_pre_fused(static_x, res, post, comb, fn, sc, bs, **kw)
    for a, b in zip(g_out, eager_after):
        assert torch.equal(a, b)

