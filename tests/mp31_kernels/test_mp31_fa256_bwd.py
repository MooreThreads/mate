"""Pytest correctness tests for MP31 pure MUSA C++ FlashAttention backward (D=256)."""

from __future__ import annotations

import math

import pytest
import torch

from mate.mp31_kernels.fa256_bwd import flash_attn_bwd_d256, flash_attn_varlen_bwd_d256

pytestmark = pytest.mark.skipif(
    not (hasattr(torch, "musa") and torch.musa.is_available()),
    reason="Requires Moore Threads MUSA MP31 GPU",
)


def _ref_attn_d256(
    q_bhsd: torch.Tensor,
    k_bhsd: torch.Tensor,
    v_bhsd: torch.Tensor,
    dout_bhsd: torch.Tensor,
    causal: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    B, H_q, S_q, D = q_bhsd.shape
    H_kv = k_bhsd.shape[1]
    S_k = k_bhsd.shape[2]
    rep = H_q // H_kv
    q = q_bhsd.detach().float().requires_grad_()
    k = k_bhsd.detach().float().requires_grad_()
    v = v_bhsd.detach().float().requires_grad_()
    k_rep = k.repeat_interleave(rep, dim=1)
    v_rep = v.repeat_interleave(rep, dim=1)
    scores = torch.matmul(q, k_rep.transpose(-2, -1)) * (1.0 / math.sqrt(D))
    if causal:
        qi = torch.arange(S_q, device=q.device).unsqueeze(1)
        ki = torch.arange(S_k, device=q.device).unsqueeze(0)
        scores = scores.masked_fill(ki > qi, float("-inf"))
    lse = torch.logsumexp(scores, dim=-1)
    probs = torch.softmax(scores, dim=-1)
    out = torch.matmul(probs, v_rep)
    out.backward(dout_bhsd.float())
    return (
        out.detach().to(q_bhsd.dtype).contiguous(),
        lse.detach().float().contiguous(),
        q.grad.detach().contiguous(),
        k.grad.detach().contiguous(),
        v.grad.detach().contiguous(),
    )


@pytest.mark.parametrize("layout", ["bhsd", "bshd"])
@pytest.mark.parametrize("causal", [False, True])
@pytest.mark.parametrize("deterministic", [False, True])
def test_fa256_bwd_fixed(layout: str, causal: bool, deterministic: bool) -> None:
    torch.manual_seed(0)
    dev = torch.device("musa")
    B, H_q, H_kv, S, D = 2, 4, 2, 256, 256
    q = torch.randn(B, H_q, S, D, device=dev, dtype=torch.bfloat16) * 0.3
    k = torch.randn(B, H_kv, S, D, device=dev, dtype=torch.bfloat16) * 0.3
    v = torch.randn(B, H_kv, S, D, device=dev, dtype=torch.bfloat16) * 0.3
    dout = torch.randn(B, H_q, S, D, device=dev, dtype=torch.bfloat16) * 0.3

    out, lse, dq_ref, dk_ref, dv_ref = _ref_attn_d256(q, k, v, dout, causal)
    if layout == "bshd":
        dq, dk, dv = flash_attn_bwd_d256(
            q.transpose(1, 2).contiguous(),
            k.transpose(1, 2).contiguous(),
            v.transpose(1, 2).contiguous(),
            out.transpose(1, 2).contiguous(),
            dout.transpose(1, 2).contiguous(),
            lse,
            causal=causal,
            deterministic=deterministic,
            layout="bshd",
        )
        dq, dk, dv = dq.transpose(1, 2), dk.transpose(1, 2), dv.transpose(1, 2)
    else:
        dq, dk, dv = flash_attn_bwd_d256(
            q,
            k,
            v,
            out,
            dout,
            lse,
            causal=causal,
            deterministic=deterministic,
            layout="bhsd",
        )

    for name, a, b in (("dq", dq, dq_ref), ("dk", dk, dk_ref), ("dv", dv, dv_ref)):
        rel = (a.float() - b.float()).norm() / b.float().norm().clamp_min(1e-6)
        assert rel.item() < 0.02, (
            f"FA256 {layout} causal={causal} det={deterministic} {name} rel={rel.item():.5f}"
        )

    if deterministic and layout == "bhsd":
        dq2, dk2, dv2 = flash_attn_bwd_d256(
            q, k, v, out, dout, lse, causal=causal, deterministic=True, layout="bhsd"
        )
        assert torch.equal(dq, dq2) and torch.equal(dk, dk2) and torch.equal(dv, dv2)


def test_fa256_bwd_varlen() -> None:
    torch.manual_seed(1)
    dev = torch.device("musa")
    B, H_q, H_kv, S, D = 2, 4, 2, 256, 256
    q = torch.randn(B, H_q, S, D, device=dev, dtype=torch.bfloat16) * 0.3
    k = torch.randn(B, H_kv, S, D, device=dev, dtype=torch.bfloat16) * 0.3
    v = torch.randn(B, H_kv, S, D, device=dev, dtype=torch.bfloat16) * 0.3
    dout = torch.randn(B, H_q, S, D, device=dev, dtype=torch.bfloat16) * 0.3
    out, lse, dq_ref, dk_ref, dv_ref = _ref_attn_d256(q, k, v, dout, causal=True)

    cu = torch.tensor([0, S, 2 * S], dtype=torch.int32, device=dev)
    dq, dk, dv = flash_attn_varlen_bwd_d256(
        q.transpose(1, 2).contiguous().view(B * S, H_q, D),
        k.transpose(1, 2).contiguous().view(B * S, H_kv, D),
        v.transpose(1, 2).contiguous().view(B * S, H_kv, D),
        out.transpose(1, 2).contiguous().view(B * S, H_q, D),
        dout.transpose(1, 2).contiguous().view(B * S, H_q, D),
        lse.transpose(0, 1).contiguous().view(H_q, B * S),
        cu,
        cu,
        S,
        S,
        causal=True,
    )
    rel_dq = (
        dq.float() - dq_ref.transpose(1, 2).reshape(B * S, H_q, D)
    ).norm() / dq_ref.norm()
    assert rel_dq.item() < 0.02, f"FA256 varlen rel_dq={rel_dq.item():.5f}"
