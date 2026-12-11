"""Pytest correctness tests for MP31 pure MUSA C++ MoE BF16 grouped GEMM."""

from __future__ import annotations

import pytest
import torch

from mate.mp31_kernels.grouped_gemm import (
    k_grouped_bf16_gemm_tn_mp31,
    m_grouped_bf16_gemm_nn_mp31,
    m_grouped_bf16_gemm_nt_mp31,
    moe_build_grouped_meta,
)

pytestmark = pytest.mark.skipif(
    not (hasattr(torch, "musa") and torch.musa.is_available()),
    reason="Requires Moore Threads MUSA MP31 GPU",
)


@pytest.mark.parametrize("N,K", [(1024, 2048), (2048, 512), (512, 1024)])
def test_m_grouped_bf16_nt_and_nn(N: int, K: int) -> None:
    torch.manual_seed(0)
    dev = torch.device("musa")
    counts = [128, 256, 0, 384, 128, 256]
    E = len(counts)
    M_pad = sum(counts)
    m_sizes = torch.tensor(counts, dtype=torch.int32, device=dev)
    meta = moe_build_grouped_meta(m_sizes, m_pad=M_pad)

    a = torch.randn(M_pad, K, device=dev, dtype=torch.bfloat16) * 0.2
    w_nt = torch.randn(E, N, K, device=dev, dtype=torch.bfloat16) * 0.2
    out_nt = m_grouped_bf16_gemm_nt_mp31(a, w_nt, meta=meta)

    w_nn = w_nt.transpose(1, 2).contiguous()
    out_nn = m_grouped_bf16_gemm_nn_mp31(a, w_nn, meta=meta)

    ref = torch.empty_like(out_nt, dtype=torch.float32)
    off = 0
    for e, cnt in enumerate(counts):
        if cnt > 0:
            ref[off : off + cnt] = a[off : off + cnt].float() @ w_nt[e].float().t()
        off += cnt

    rel_nt = (out_nt.float() - ref).norm() / ref.norm().clamp_min(1e-6)
    rel_nn = (out_nn.float() - ref).norm() / ref.norm().clamp_min(1e-6)
    assert rel_nt.item() < 0.01, f"M-grouped NT rel_l2={rel_nt.item():.5f}"
    assert rel_nn.item() < 0.01, f"M-grouped NN rel_l2={rel_nn.item():.5f}"


def test_k_grouped_bf16_tn() -> None:
    torch.manual_seed(1)
    dev = torch.device("musa")
    counts = [128, 256, 0, 384, 128]
    E = len(counts)
    M_pad = sum(counts)
    M_out, N_out = 512, 1024
    m_sizes = torch.tensor(counts, dtype=torch.int32, device=dev)
    meta = moe_build_grouped_meta(m_sizes, m_pad=M_pad)

    a = torch.randn(M_pad, M_out, device=dev, dtype=torch.bfloat16) * 0.1
    b = torch.randn(M_pad, N_out, device=dev, dtype=torch.bfloat16) * 0.1
    out = k_grouped_bf16_gemm_tn_mp31(a, b, meta=meta)

    ref = torch.zeros(E, M_out, N_out, device=dev, dtype=torch.float32)
    off = 0
    for e, cnt in enumerate(counts):
        if cnt > 0:
            ref[e] = a[off : off + cnt].float().t() @ b[off : off + cnt].float()
        off += cnt

    rel = (out.float() - ref).norm() / ref.norm().clamp_min(1e-6)
    assert rel.item() < 0.01, f"K-grouped TN rel_l2={rel.item():.5f}"
