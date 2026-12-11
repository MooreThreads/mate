"""Pytest correctness tests for MP31 pure MUSA C++ & LLVM IR blockwise FP8 GEMM."""

from __future__ import annotations

import pytest
import torch

from mate.mp31_kernels.fp8_gemm import (
    gemm_fp8_blockwise_1x128x128,
    gemm_fp8_wgrad_1x1x128,
)

pytestmark = pytest.mark.skipif(
    not (hasattr(torch, "musa") and torch.musa.is_available()),
    reason="Requires Moore Threads MUSA MP31 GPU",
)


def _quantize_1x128_fp8(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    M, K = x.shape
    xb = x.float().view(M, K // 128, 128)
    scale = (xb.abs().amax(dim=-1) / 448.0).clamp_min(1e-12)
    q = (xb / scale.unsqueeze(-1)).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
    return q.view(M, K).contiguous(), scale.contiguous()


def _quantize_128x128_fp8(w: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    N, K = w.shape
    wb = w.float().view(N // 128, 128, K // 128, 128)
    scale = (wb.abs().amax(dim=(1, 3)) / 448.0).clamp_min(1e-12)
    q = (wb / scale[:, None, :, None]).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
    return q.view(N, K).contiguous(), scale.contiguous()


def _dequant_1x128(q: torch.Tensor, s: torch.Tensor) -> torch.Tensor:
    M, K = q.shape
    return (q.float().view(M, K // 128, 128) * s.float().unsqueeze(-1)).view(M, K)


def _dequant_128x128(q: torch.Tensor, s: torch.Tensor) -> torch.Tensor:
    N, K = q.shape
    return (
        q.float().view(N // 128, 128, K // 128, 128) * s.float()[:, None, :, None]
    ).view(N, K)


@pytest.mark.parametrize("layout", ["nt", "nn"])
@pytest.mark.parametrize("M,N,K", [(512, 512, 512), (384, 768, 1024)])
@pytest.mark.parametrize("out_dtype", [torch.bfloat16, torch.float32])
def test_fp8_mode_a_1x128x128(
    layout: str, M: int, N: int, K: int, out_dtype: torch.dtype
) -> None:
    torch.manual_seed(0)
    dev = torch.device("musa")
    A_ref = torch.randn(M, K, device=dev, dtype=torch.bfloat16) * 0.5
    Aq, sA = _quantize_1x128_fp8(A_ref)
    if layout == "nt":
        B_ref = torch.randn(N, K, device=dev, dtype=torch.bfloat16) * 0.5
        Bq, sB = _quantize_128x128_fp8(B_ref)
        ref = _dequant_1x128(Aq, sA) @ _dequant_128x128(Bq, sB).t()
    else:
        B_ref = torch.randn(K, N, device=dev, dtype=torch.bfloat16) * 0.5
        Bq, sB_kn = _quantize_128x128_fp8(B_ref)
        sB = sB_kn.t().contiguous()
        ref = _dequant_1x128(Aq, sA) @ _dequant_128x128(Bq, sB_kn)

    out = gemm_fp8_blockwise_1x128x128(
        Aq, Bq, sA, sB, layout=layout, alpha=1.0, beta=0.0, out_dtype=out_dtype
    )
    rel_l2 = (out.float() - ref).norm() / ref.norm().clamp_min(1e-6)
    assert rel_l2.item() < 0.02, (
        f"Mode A {layout} ({M},{N},{K}) rel_l2={rel_l2.item():.5f}"
    )


@pytest.mark.parametrize("layout", ["tn", "nt"])
@pytest.mark.parametrize("beta", [0.0, 1.0])
@pytest.mark.parametrize("out_dtype", [torch.float32, torch.bfloat16])
def test_fp8_mode_b_wgrad_1x1x128(
    layout: str, beta: float, out_dtype: torch.dtype
) -> None:
    torch.manual_seed(1)
    dev = torch.device("musa")
    M, N, K = 512, 512, 512
    if layout == "tn":
        A_raw = torch.randn(K, M, device=dev, dtype=torch.bfloat16) * 0.5
        B_raw = torch.randn(K, N, device=dev, dtype=torch.bfloat16) * 0.5
        Aq_t, sA_t = _quantize_1x128_fp8(A_raw.t().contiguous())
        Bq_t, sB_t = _quantize_1x128_fp8(B_raw.t().contiguous())
        Aq = Aq_t.t().contiguous()
        Bq = Bq_t.t().contiguous()
        sA = sA_t.t().contiguous()
        sB = sB_t.t().contiguous()
        ref = _dequant_1x128(Aq_t, sA_t) @ _dequant_1x128(Bq_t, sB_t).t()
    else:
        A_raw = torch.randn(M, K, device=dev, dtype=torch.bfloat16) * 0.5
        B_raw = torch.randn(N, K, device=dev, dtype=torch.bfloat16) * 0.5
        Aq, sA = _quantize_1x128_fp8(A_raw)
        Bq, sB = _quantize_1x128_fp8(B_raw)
        ref = _dequant_1x128(Aq, sA) @ _dequant_1x128(Bq, sB).t()

    init = torch.randn(M, N, device=dev, dtype=out_dtype) * 0.1
    out = init.clone()
    gemm_fp8_wgrad_1x1x128(
        Aq,
        Bq,
        sA,
        sB,
        out=out,
        layout=layout,
        alpha=1.0,
        beta=beta,
        out_dtype=out_dtype,
    )
    expected = ref + (init.float() if beta == 1.0 else 0.0)
    rel_l2 = (out.float() - expected).norm() / expected.norm().clamp_min(1e-6)
    assert rel_l2.item() < 0.02, (
        f"Mode B {layout} beta={beta} rel_l2={rel_l2.item():.5f}"
    )
