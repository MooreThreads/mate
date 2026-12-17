"""Pytest correctness tests for MP31 pure MUSA C++ FlashAttention backward (D=128)."""

from __future__ import annotations

import math

import pytest
import torch

from mate.mp31_kernels.fa128_bwd import flash_attn_bwd_d128, flash_attn_varlen_bwd_d128

pytestmark = pytest.mark.skipif(
    not (hasattr(torch, "musa") and torch.musa.is_available()),
    reason="Requires Moore Threads MUSA MP31 GPU",
)


def _ref_attn_fwd_bwd(
    q_bshd: torch.Tensor,
    k_bshd: torch.Tensor,
    v_bshd: torch.Tensor,
    dout_bshd: torch.Tensor,
    causal: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    B, S_q, H_q, D = q_bshd.shape
    _, S_k, H_kv, _ = k_bshd.shape
    rep = H_q // H_kv
    q = q_bshd.detach().float().transpose(1, 2).requires_grad_()
    k = k_bshd.detach().float().transpose(1, 2).requires_grad_()
    v = v_bshd.detach().float().transpose(1, 2).requires_grad_()
    k_rep = k.repeat_interleave(rep, dim=1)
    v_rep = v.repeat_interleave(rep, dim=1)
    scores = torch.matmul(q, k_rep.transpose(-2, -1)) * (1.0 / math.sqrt(D))
    if causal:
        qi = torch.arange(S_q, device=q.device).unsqueeze(1)
        ki = torch.arange(S_k, device=q.device).unsqueeze(0)
        scores = scores.masked_fill(ki > qi, float("-inf"))
    lse = torch.logsumexp(scores, dim=-1)
    probs = torch.softmax(scores, dim=-1)
    out = torch.matmul(probs, v_rep).transpose(1, 2)
    out.backward(dout_bshd.float())
    return (
        out.detach().to(q_bshd.dtype).contiguous(),
        lse.detach().float().contiguous(),
        q.grad.detach().transpose(1, 2).contiguous(),
        k.grad.detach().transpose(1, 2).contiguous(),
        v.grad.detach().transpose(1, 2).contiguous(),
    )


@pytest.mark.parametrize("causal", [False, True])
@pytest.mark.parametrize("H_q,H_kv", [(8, 8), (8, 2)])
def test_fa128_bwd_fixed_and_varlen(causal: bool, H_q: int, H_kv: int) -> None:
    torch.manual_seed(0)
    dev = torch.device("musa")
    B, S, D = 2, 512, 128
    q = torch.randn(B, S, H_q, D, device=dev, dtype=torch.bfloat16) * 0.3
    k = torch.randn(B, S, H_kv, D, device=dev, dtype=torch.bfloat16) * 0.3
    v = torch.randn(B, S, H_kv, D, device=dev, dtype=torch.bfloat16) * 0.3
    dout = torch.randn(B, S, H_q, D, device=dev, dtype=torch.bfloat16) * 0.3

    out, lse, dq_ref, dk_ref, dv_ref = _ref_attn_fwd_bwd(q, k, v, dout, causal)
    dq, dk, dv = flash_attn_bwd_d128(q, k, v, out, dout, lse, causal=causal)

    for name, a, b in (("dq", dq, dq_ref), ("dk", dk, dk_ref), ("dv", dv, dv_ref)):
        cos = torch.nn.functional.cosine_similarity(
            a.float().flatten().unsqueeze(0), b.float().flatten().unsqueeze(0)
        ).item()
        assert cos > 0.999, (
            f"FA128 causal={causal} GQA={H_q}:{H_kv} {name} cos={cos:.6f}"
        )

    # Verify varlen path on packed inputs
    cu = torch.tensor([0, S, 2 * S], dtype=torch.int32, device=dev)
    lse_pack = lse.transpose(0, 1).contiguous().view(H_q, B * S)
    dq_v, dk_v, dv_v = flash_attn_varlen_bwd_d128(
        q.view(B * S, H_q, D),
        k.view(B * S, H_kv, D),
        v.view(B * S, H_kv, D),
        out.view(B * S, H_q, D),
        dout.view(B * S, H_q, D),
        lse_pack,
        cu,
        cu,
        S,
        S,
        causal=causal,
    )
    assert torch.allclose(
        dq_v.float(), dq.view(B * S, H_q, D).float(), atol=5e-2, rtol=5e-2
    )
    assert torch.allclose(
        dk_v.float(), dk.view(B * S, H_kv, D).float(), atol=5e-2, rtol=5e-2
    )
    assert torch.allclose(
        dv_v.float(), dv.view(B * S, H_kv, D).float(), atol=5e-2, rtol=5e-2
    )
