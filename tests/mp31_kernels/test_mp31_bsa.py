"""Pytest correctness tests for MP31 pure MUSA C++ Block-Sparse Attention (BSA)."""

from __future__ import annotations

import math

import pytest
import torch

from mate.mp31_kernels.bsa import block_sparse_attention

pytestmark = pytest.mark.skipif(
    not (hasattr(torch, "musa") and torch.musa.is_available()),
    reason="Requires Moore Threads MUSA MP31 GPU",
)


def _ref_bsa(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    block_mask: torch.Tensor,
    block_size: tuple[int, int],
    causal: bool,
) -> torch.Tensor:
    B, H_q, S_q, D = q.shape
    H_kv = k.shape[1]
    S_k = k.shape[2]
    bm, bn = block_size
    rep = H_q // H_kv
    k_rep = k.repeat_interleave(rep, dim=1).float()
    v_rep = v.repeat_interleave(rep, dim=1).float()
    scores = torch.matmul(q.float(), k_rep.transpose(-2, -1)) * (1.0 / math.sqrt(D))

    q_blk = torch.arange(S_q, device=q.device) // bm
    k_blk = torch.arange(S_k, device=q.device) // bn
    allow = block_mask[:, :, q_blk][:, :, :, k_blk]
    if causal:
        qi = torch.arange(S_q, device=q.device).unsqueeze(1)
        ki = torch.arange(S_k, device=q.device).unsqueeze(0)
        allow = allow & (ki <= qi).view(1, 1, S_q, S_k)
    scores = scores.masked_fill(~allow, float("-inf"))
    probs = torch.softmax(scores, dim=-1)
    probs = torch.where(allow.any(dim=-1, keepdim=True), probs, torch.zeros_like(probs))
    return torch.matmul(probs, v_rep).to(q.dtype)


@pytest.mark.parametrize("block_size", [(64, 64), (128, 64), (128, 128)])
@pytest.mark.parametrize("causal", [False, True])
def test_bsa_fwd_bwd_mp31(block_size: tuple[int, int], causal: bool) -> None:
    torch.manual_seed(0)
    dev = torch.device("musa")
    B, H_q, H_kv, S, D = 1, 4, 2, 512, 128
    bm, bn = block_size
    nq, nk = S // bm, S // bn

    q = (
        torch.randn(B, H_q, S, D, device=dev, dtype=torch.bfloat16) * 0.3
    ).requires_grad_()
    k = (
        torch.randn(B, H_kv, S, D, device=dev, dtype=torch.bfloat16) * 0.3
    ).requires_grad_()
    v = (
        torch.randn(B, H_kv, S, D, device=dev, dtype=torch.bfloat16) * 0.3
    ).requires_grad_()

    mask = torch.rand(B, H_q, nq, nk, device=dev) > 0.35
    for qi in range(nq):
        ki = min(qi * bm // bn, nk - 1)
        mask[:, :, qi, ki] = True
    if causal:
        for qi in range(nq):
            for kj in range(nk):
                if kj * bn > (qi + 1) * bm - 1:
                    mask[:, :, qi, kj] = False

    dout = torch.randn(B, H_q, S, D, device=dev, dtype=torch.bfloat16) * 0.3

    out = block_sparse_attention(
        q, k, v, block_mask=mask, block_size=block_size, causal=causal
    )
    out.backward(dout)
    dq, dk, dv = q.grad.clone(), k.grad.clone(), v.grad.clone()

    q_r = q.detach().clone().requires_grad_()
    k_r = k.detach().clone().requires_grad_()
    v_r = v.detach().clone().requires_grad_()
    out_r = _ref_bsa(q_r, k_r, v_r, mask, block_size, causal)
    out_r.backward(dout)

    for name, a, b in (
        ("out", out, out_r),
        ("dq", dq, q_r.grad),
        ("dk", dk, k_r.grad),
        ("dv", dv, v_r.grad),
    ):
        rel = (a.float() - b.float()).norm() / b.float().norm().clamp_min(1e-6)
        assert rel.item() < 0.025, (
            f"BSA {block_size} causal={causal} {name} rel={rel.item():.5f}"
        )
