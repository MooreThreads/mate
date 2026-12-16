# SPDX-License-Identifier: Apache-2.0
"""Contract and MUSA fused-kernel tests for ``mate.mega_gate.bf16_mega_gate``."""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")

from mate.mega_gate import (  # noqa: E402
    bf16_mega_gate,
    check_mega_gate_support,
    get_bf16_mega_gate_config,
)

_MUSA_ONLY = pytest.mark.skipif(
    not (hasattr(torch, "musa") and torch.musa.is_available()),
    reason="MUSA device required",
)


def _cpu_inputs(seed: int = 0, tokens: int = 6, hidden: int = 32, experts: int = 8):
    gen = torch.Generator().manual_seed(seed)
    x = torch.randn(tokens, hidden, generator=gen, dtype=torch.bfloat16)
    weight = torch.randn(experts, hidden, generator=gen, dtype=torch.bfloat16)
    return x, weight


def test_return_order_is_indices_then_weights_and_out_is_written():
    x, weight = _cpu_inputs()
    out_idx = torch.empty((x.shape[0], 2), dtype=torch.int64)
    out_w = torch.empty((x.shape[0], 2), dtype=torch.float32)

    idx, weights = bf16_mega_gate(
        x,
        weight,
        2,
        use_shared_as_routed=False,
        num_shared_experts=0,
        routed_scaling_factor=1.5,
        ep_rank=0,
        scoring_func="sqrtsoftplus",
        out=(out_idx, out_w),
    )
    assert idx.data_ptr() == out_idx.data_ptr()
    assert weights.data_ptr() == out_w.data_ptr()
    assert idx.dtype == torch.int64
    assert weights.dtype == torch.float32

    scores = torch.nn.functional.softplus(x.float() @ weight.float().t()).sqrt()
    expected_ids = scores.topk(2, dim=-1).indices
    expected_w = scores.gather(1, expected_ids)
    expected_w *= 1.5 / expected_w.sum(dim=-1, keepdim=True)
    assert torch.equal(idx, expected_ids)
    assert torch.allclose(weights, expected_w, atol=1e-6)


def test_unnormalized_mode_returns_scaled_raw_scores():
    x, weight = _cpu_inputs()
    idx, weights = bf16_mega_gate(
        x,
        weight,
        2,
        routed_scaling_factor=2.5,
        scoring_func="sigmoid",
        renormalize=False,
    )
    scores = torch.sigmoid(x.float() @ weight.float().t())
    assert torch.allclose(weights, scores.gather(1, idx) * 2.5, atol=1e-6)


def test_image_bias_replaces_regular_bias_on_masked_tokens():
    """Upstream vLLM contract: image tokens use image_bias INSTEAD OF bias."""
    x, weight = _cpu_inputs(tokens=6, experts=8)
    bias = torch.zeros(8)
    bias[1] = 50.0  # regular text tokens strongly prefer expert 1
    image_bias = torch.zeros(8)
    image_bias[5] = 10.0  # image tokens must pick expert 5, NOT expert 1!
    image_mask = torch.tensor([False, True, True, False, False, True])

    idx, _ = bf16_mega_gate(
        x,
        weight,
        1,
        scoring_func="sqrtsoftplus",
        bias=bias,
        image_bias=image_bias,
        image_token_mask=image_mask,
    )
    assert (idx[image_mask, 0] == 5).all()
    assert (idx[~image_mask, 0] == 1).all()


def test_hash_routing_override_and_renormalize():
    x, weight = _cpu_inputs(tokens=4, experts=8)
    fix = torch.tensor([True, False, True, False])
    hashed = torch.tensor([[6, 2], [0, 0], [3, 7], [0, 0]], dtype=torch.int64)
    idx, weights = bf16_mega_gate(
        x,
        weight,
        2,
        routed_scaling_factor=1.5,
        scoring_func="sqrtsoftplus",
        fix_routing_mask=fix,
        unmapped_topk_idx=hashed,
    )
    assert torch.equal(idx[0], torch.tensor([6, 2]))
    assert torch.equal(idx[2], torch.tensor([3, 7]))
    scores = torch.nn.functional.softplus(x.float() @ weight.float().t()).sqrt()
    raw0 = scores[0, torch.tensor([6, 2])]
    assert torch.allclose(weights[0], raw0 * (1.5 / raw0.sum()), atol=1e-6)


def test_shared_experts_and_eplb_physical_mapping():
    x, weight = _cpu_inputs(tokens=4, experts=4)
    # 4 routed + 1 shared = 5 logical experts, mapped to 2 replicas each.
    to_phys = torch.arange(10, dtype=torch.int32).reshape(5, 2)
    lcnt = torch.full((5,), 2, dtype=torch.int32)
    idx, weights = bf16_mega_gate(
        x,
        weight,
        num_topk=2,
        use_shared_as_routed=True,
        num_shared_experts=1,
        routed_scaling_factor=1.0,
        ep_rank=1,
        scoring_func="sigmoid",
        to_physical_map=to_phys,
        logical_count=lcnt,
    )
    assert idx.shape == (4, 3)
    assert weights.shape == (4, 3)
    assert torch.allclose(weights[:, 2], torch.ones(4))
    # Shared logical expert 4 maps to physical slot 8 or 9
    assert ((idx[:, 2] == 8) | (idx[:, 2] == 9)).all()


def test_get_bf16_mega_gate_config_buckets():
    c1 = get_bf16_mega_gate_config(1, 7168, 384, 6)
    c8 = get_bf16_mega_gate_config(8, 7168, 384, 6)
    c512 = get_bf16_mega_gate_config(512, 7168, 384, 6)
    assert c1 == c8
    assert c512["block_m"] == 64
    assert c1["split_k"] >= 1


def test_rejects_unknown_scoring_func_and_bad_topk():
    x, weight = _cpu_inputs()
    with pytest.raises(ValueError, match="scoring_func"):
        bf16_mega_gate(x, weight, 2, scoring_func="softplus")
    supported, reason = check_mega_gate_support(x=x, weight=weight, num_topk=99)
    assert supported is False
    assert "top-k" in reason


@_MUSA_ONLY
@pytest.mark.parametrize("scoring_func", ["sqrtsoftplus", "sigmoid", "softmax"])
@pytest.mark.parametrize("w_dtype", [torch.bfloat16, torch.float32])
@pytest.mark.parametrize(
    "tokens, hidden, experts, topk",
    [
        (1, 4096, 128, 3),
        (17, 7168, 384, 6),
        (128, 3072, 256, 8),
        (512, 3072, 768, 8),
    ],
)
def test_musa_fused_mega_gate_matches_reference(
    scoring_func, w_dtype, tokens, hidden, experts, topk
):
    gen = torch.Generator(device="cpu").manual_seed(19)
    x = (torch.randn(tokens, hidden, generator=gen) * 0.1).to(
        device="musa", dtype=torch.bfloat16
    )
    weight = (torch.randn(experts, hidden, generator=gen) * 0.05).to(
        device="musa", dtype=w_dtype
    )
    bias = torch.linspace(-0.2, 0.2, experts, device="musa", dtype=torch.float32)
    img_bias = -bias
    img_mask = (torch.arange(tokens, device="musa") % 3) == 0
    fix_mask = (torch.arange(tokens, device="musa") % 5) == 1
    hashed = (
        (
            torch.arange(tokens, device="musa")[:, None] * 7
            + torch.arange(topk, device="musa")[None, :] * 13
        )
        % experts
    ).to(torch.int64)

    ok, why = check_mega_gate_support(
        x=x, weight=weight, num_topk=topk, scoring_func=scoring_func
    )
    assert ok is True, why

    ref_idx, ref_w = bf16_mega_gate(
        x,
        weight,
        topk,
        routed_scaling_factor=1.5,
        scoring_func=scoring_func,
        bias=bias,
        image_bias=img_bias,
        image_token_mask=img_mask,
        fix_routing_mask=fix_mask,
        unmapped_topk_idx=hashed,
        exact=True,
    )
    out_idx = torch.empty_like(ref_idx)
    out_w = torch.empty_like(ref_w)
    got_idx, got_w = bf16_mega_gate(
        x,
        weight,
        topk,
        routed_scaling_factor=1.5,
        scoring_func=scoring_func,
        bias=bias,
        image_bias=img_bias,
        image_token_mask=img_mask,
        fix_routing_mask=fix_mask,
        unmapped_topk_idx=hashed,
        out=(out_idx, out_w),
    )
    assert torch.equal(got_idx, ref_idx)
    torch.testing.assert_close(got_w, ref_w, rtol=1e-3, atol=1e-4)


@_MUSA_ONLY
def test_musa_mega_gate_graph_capture_and_replay():
    tokens, hidden, experts, topk = 16, 1024, 128, 6
    torch.manual_seed(7)
    x = torch.randn(tokens, hidden, device="musa", dtype=torch.bfloat16) * 0.1
    w = torch.randn(experts, hidden, device="musa", dtype=torch.bfloat16) * 0.05
    bias = torch.randn(experts, device="musa", dtype=torch.float32) * 0.01
    out_idx = torch.empty((tokens, topk), device="musa", dtype=torch.int64)
    out_w = torch.empty((tokens, topk), device="musa", dtype=torch.float32)

    s = torch.musa.Stream()
    s.wait_stream(torch.musa.current_stream())
    with torch.musa.stream(s):
        for _ in range(3):
            bf16_mega_gate(
                x, w, topk, routed_scaling_factor=1.5, bias=bias, out=(out_idx, out_w)
            )
    torch.musa.current_stream().wait_stream(s)

    g = torch.musa.MUSAGraph()
    with torch.musa.graph(g):
        bf16_mega_gate(
            x, w, topk, routed_scaling_factor=1.5, bias=bias, out=(out_idx, out_w)
        )

    x_new = torch.randn_like(x) * 0.1
    x.copy_(x_new)
    g.replay()
    torch.musa.synchronize()

    ref_idx, ref_w = bf16_mega_gate(
        x_new, w, topk, routed_scaling_factor=1.5, bias=bias, exact=True
    )
    assert torch.equal(out_idx, ref_idx)
    torch.testing.assert_close(out_w, ref_w, rtol=1e-3, atol=1e-4)
