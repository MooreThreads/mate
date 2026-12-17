"""Pytest correctness tests for MP31 pure MUSA C++ & LLVM IR BF16 GEMM."""

from __future__ import annotations

import pytest
import torch

from mate.mp31_kernels.bf16_gemm import bf16_dense_gemm_v2_mp31, bf16_gemm_mp31

pytestmark = pytest.mark.skipif(
    not (hasattr(torch, "musa") and torch.musa.is_available()),
    reason="Requires Moore Threads MUSA MP31 GPU",
)


@pytest.mark.parametrize("layout", ["tn", "nn", "nt"])
@pytest.mark.parametrize(
    "M,N,K",
    [
        (256, 256, 256),
        (512, 1024, 512),
        (64, 1024, 512),
        (333, 515, 259),
    ],
)
def test_bf16_gemm_mp31_layouts(layout: str, M: int, N: int, K: int) -> None:
    torch.manual_seed(0)
    dev = torch.device("musa")
    if layout == "tn":
        a = torch.randn(M, K, device=dev, dtype=torch.bfloat16) * 0.2
        b = torch.randn(N, K, device=dev, dtype=torch.bfloat16) * 0.2
        ref = a.float() @ b.float().t()
    elif layout == "nn":
        a = torch.randn(M, K, device=dev, dtype=torch.bfloat16) * 0.2
        b = torch.randn(K, N, device=dev, dtype=torch.bfloat16) * 0.2
        ref = a.float() @ b.float()
    else:
        a = torch.randn(K, M, device=dev, dtype=torch.bfloat16) * 0.2
        b = torch.randn(K, N, device=dev, dtype=torch.bfloat16) * 0.2
        ref = a.float().t() @ b.float()

    out = bf16_gemm_mp31(a, b, layout=layout)
    rel_l2 = (out.float() - ref).norm() / ref.norm().clamp_min(1e-6)
    assert rel_l2.item() < 0.01, (
        f"BF16 {layout} ({M},{N},{K}) rel_l2={rel_l2.item():.5f}"
    )


@pytest.mark.parametrize("beta", [0.0, 1.0])
def test_bf16_dense_gemm_v2_beta(beta: float) -> None:
    torch.manual_seed(1)
    dev = torch.device("musa")
    M, N, K = 1024, 2048, 2048
    a = torch.randn(M, K, device=dev, dtype=torch.bfloat16) * 0.1
    b = torch.randn(N, K, device=dev, dtype=torch.bfloat16) * 0.1
    init = torch.randn(M, N, device=dev, dtype=torch.bfloat16) * 0.1
    out = init.clone()
    bf16_dense_gemm_v2_mp31(a, b, layout="tn", beta=beta, out=out)
    ref = a.float() @ b.float().t() + (init.float() if beta == 1.0 else 0.0)
    rel_l2 = (out.float() - ref).norm() / ref.norm().clamp_min(1e-6)
    assert rel_l2.item() < 0.01, f"Dense V2 beta={beta} rel_l2={rel_l2.item():.5f}"
