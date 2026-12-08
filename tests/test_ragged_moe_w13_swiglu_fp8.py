# SPDX-License-Identifier: Apache-2.0
"""Unit and MUSA hardware tests for ``ragged_m_moe_gemm_swiglu_8bit``."""

from __future__ import annotations

from typing import Optional

import pytest

torch = pytest.importorskip("torch")
mate_gemm = pytest.importorskip("mate.gemm")
mate_deep_gemm = pytest.importorskip("mate.deep_gemm")
from mate.jit.gemm.deep_gemm.ragged_moe_w13_swiglu import (  # noqa: E402
    RaggedMoeW13SwigluJitConfig,
    gen_ragged_moe_w13_swiglu_spec,
    select_max_experts_bucket,
)

_HAS_MUSA_MP31 = False
if hasattr(torch, "musa") and torch.musa.is_available():
    _maj, _min = torch.musa.get_device_capability()
    _HAS_MUSA_MP31 = (_maj * 10 + _min) >= 31

_MUSA_MP31 = pytest.mark.skipif(
    not _HAS_MUSA_MP31,
    reason="MUSA MP31+ device required",
)


def _quantize_block128_2d(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    rows, cols = x.shape
    xf = x.float().reshape(rows, cols // 128, 128)
    amax = xf.abs().amax(dim=-1).clamp_min(1e-10)
    scale = (amax / 448.0).contiguous()
    q = (
        (xf / scale.unsqueeze(-1))
        .clamp(-448.0, 448.0)
        .to(torch.float8_e4m3fn)
        .reshape(rows, cols)
        .contiguous()
    )
    return q, scale


def _quantize_block128_3d(w: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    e_dim, n_dim, k_dim = w.shape
    wf = w.float().reshape(e_dim, n_dim // 128, 128, k_dim // 128, 128)
    amax = wf.abs().amax(dim=(2, 4)).clamp_min(1e-10)
    scale = (amax / 448.0).contiguous()
    q = (
        (wf / scale[:, :, None, :, None])
        .clamp(-448.0, 448.0)
        .to(torch.float8_e4m3fn)
        .reshape(e_dim, n_dim, k_dim)
        .contiguous()
    )
    return q, scale


def _dequant_2d(q: torch.Tensor, s: torch.Tensor) -> torch.Tensor:
    return (q.float().reshape(q.shape[0], -1, 128) * s.unsqueeze(-1)).reshape(q.shape)


def _dequant_3d(q: torch.Tensor, s: torch.Tensor) -> torch.Tensor:
    e_dim, n_dim, k_dim = q.shape
    return (
        q.float().reshape(e_dim, n_dim // 128, 128, k_dim // 128, 128)
        * s[:, :, None, :, None]
    ).reshape(e_dim, n_dim, k_dim)


def _reference_ragged_w13_swiglu_fp8(
    a_fp8: torch.Tensor,
    a_scale: torch.Tensor,
    w13_fp8: torch.Tensor,
    w13_scale: torch.Tensor,
    counts: torch.Tensor,
    *,
    swiglu_alpha: float = 1.0,
    swiglu_beta: float = 0.0,
    swiglu_limit: Optional[float] = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    total_m = a_fp8.shape[0]
    inter_n = w13_fp8.shape[1] // 2
    out_fp8 = torch.zeros(
        (total_m, inter_n), device=a_fp8.device, dtype=torch.float8_e4m3fn
    )
    out_scale = torch.zeros(
        (total_m, inter_n // 128), device=a_fp8.device, dtype=torch.float32
    )
    if total_m == 0:
        return out_fp8, out_scale

    a_deq = _dequant_2d(a_fp8, a_scale)
    w_deq = _dequant_3d(w13_fp8, w13_scale)
    offset = 0
    for e_idx, cnt in enumerate(counts.tolist()):
        cnt = max(0, int(cnt))
        if cnt == 0 or offset >= total_m:
            continue
        end = min(total_m, offset + cnt)
        mm1 = a_deq[offset:end] @ w_deq[e_idx].t()
        gate = mm1[:, :inter_n]
        up = mm1[:, inter_n:]
        if swiglu_limit is not None:
            gate = torch.clamp(gate, max=swiglu_limit)
            up = torch.clamp(up, min=-swiglu_limit, max=swiglu_limit)
        act = (gate * torch.sigmoid(swiglu_alpha * gate)) * (up + swiglu_beta)
        q, s = _quantize_block128_2d(act)
        out_fp8[offset:end] = q
        out_scale[offset:end] = s
        offset = end
    return out_fp8, out_scale


def test_public_symbols_and_expert_buckets():
    assert hasattr(mate_gemm, "ragged_m_moe_gemm_swiglu_8bit")
    assert hasattr(mate_deep_gemm, "m_grouped_fp8_gemm_nt_contiguous_swiglu")
    assert select_max_experts_bucket(1) == 512
    assert select_max_experts_bucket(512) == 512
    assert select_max_experts_bucket(768) == 1024
    assert select_max_experts_bucket(1536) == 2048
    assert select_max_experts_bucket(3072) == 4096
    with pytest.raises(ValueError, match="exceeds maximum supported"):
        select_max_experts_bucket(4097)

    spec = gen_ragged_moe_w13_swiglu_spec(
        RaggedMoeW13SwigluJitConfig(
            hidden=256, intermediate_hidden=1280, has_clamp=True, max_experts=1024
        )
    )
    assert "mp31_ragged_moe_w13_swiglu_fp8" in spec.name


@_MUSA_MP31
def test_input_validation_errors():
    device = torch.device("musa")
    a = torch.zeros((64, 256), device=device, dtype=torch.float8_e4m3fn)
    sfa = torch.ones((64, 2), device=device, dtype=torch.float32)
    b = torch.zeros((8, 512, 256), device=device, dtype=torch.float8_e4m3fn)
    sfb = torch.ones((8, 4, 2), device=device, dtype=torch.float32)
    counts = torch.full((8,), 8, device=device, dtype=torch.int32)

    with pytest.raises(ValueError, match="gemm_mode"):
        mate_gemm.ragged_m_moe_gemm_swiglu_8bit(
            (a, sfa),
            (b, sfb),
            counts,
            gemm_mode="per_token",  # type: ignore[arg-type]
        )

    with pytest.raises(ValueError, match="scale_granularity_mnk"):
        mate_gemm.ragged_m_moe_gemm_swiglu_8bit(
            (a, sfa), (b, sfb), counts, scale_granularity_mnk=(1, 64, 128)
        )

    with pytest.raises(ValueError, match="swiglu_limit"):
        mate_gemm.ragged_m_moe_gemm_swiglu_8bit(
            (a, sfa), (b, sfb), counts, swiglu_limit=0.0
        )

    with pytest.raises(ValueError, match="UE8M0"):
        out_fp8 = torch.empty((64, 256), device=device, dtype=torch.float8_e4m3fn)
        out_s = torch.empty((64, 2), device=device, dtype=torch.float32)
        mate_deep_gemm.m_grouped_fp8_gemm_nt_contiguous_swiglu(
            (a, sfa), (b, sfb), (out_fp8, out_s), counts, disable_ue8m0_cast=False
        )

    bad_counts = torch.full((8,), 8, device=device, dtype=torch.int64)
    with pytest.raises(ValueError, match="int32"):
        mate_gemm.ragged_m_moe_gemm_swiglu_8bit((a, sfa), (b, sfb), bad_counts)


@_MUSA_MP31
@pytest.mark.parametrize(
    "num_experts,hidden,inter,alpha,beta,limit",
    [
        (8, 256, 256, 1.0, 0.0, None),
        (12, 256, 384, 1.0, 0.0, 6.0),
        (64, 256, 1280, 1.702, 1.0, 7.0),
        (520, 384, 512, 1.702, 1.0, 7.0),
    ],
)
def test_ragged_moe_w13_swiglu_fp8_parity(
    num_experts: int,
    hidden: int,
    inter: int,
    alpha: float,
    beta: float,
    limit: Optional[float],
):
    torch.manual_seed(2026)
    device = torch.device("musa")

    # Mix zero-count, tiny-tail, and multi-tile hot experts.
    counts_cpu = torch.randint(0, 45, (num_experts,), dtype=torch.int32)
    counts_cpu[0] = 0
    counts_cpu[num_experts // 2] = 293
    counts_cpu[-1] = 0
    total_m = int(counts_cpu.sum().item())
    counts = counts_cpu.to(device)

    a_fp8, a_scale = _quantize_block128_2d(
        torch.randn((total_m, hidden), device=device, dtype=torch.bfloat16) * 1.4
    )
    w13_fp8, w13_scale = _quantize_block128_3d(
        torch.randn(
            (num_experts, 2 * inter, hidden), device=device, dtype=torch.bfloat16
        )
        * 0.35
    )

    ref_q, ref_s = _reference_ragged_w13_swiglu_fp8(
        a_fp8,
        a_scale,
        w13_fp8,
        w13_scale,
        counts,
        swiglu_alpha=alpha,
        swiglu_beta=beta,
        swiglu_limit=limit,
    )
    cand_q, cand_s = mate_gemm.ragged_m_moe_gemm_swiglu_8bit(
        (a_fp8, a_scale),
        (w13_fp8, w13_scale),
        counts,
        swiglu_alpha=alpha,
        swiglu_beta=beta,
        swiglu_limit=limit,
    )

    deq_ref = _dequant_2d(ref_q, ref_s)
    deq_cand = _dequant_2d(cand_q, cand_s)
    cos = torch.nn.functional.cosine_similarity(
        deq_ref.flatten(), deq_cand.flatten(), dim=0
    ).item()
    rel_l2 = ((deq_ref - deq_cand).norm() / deq_ref.norm()).item()
    assert cos > 0.9998, f"cosine similarity too low: {cos}"
    assert rel_l2 < 0.02, f"relative L2 error too high: {rel_l2}"


@_MUSA_MP31
def test_zero_tokens_partial_buffer_and_musa_graph():
    torch.manual_seed(77)
    device = torch.device("musa")
    num_experts, hidden, inter = 16, 256, 256

    w13_fp8, w13_scale = _quantize_block128_3d(
        torch.randn(
            (num_experts, 2 * inter, hidden), device=device, dtype=torch.bfloat16
        )
        * 0.3
    )

    # 1. total_tokens == 0 empty tensor no-op.
    empty_a = torch.empty((0, hidden), device=device, dtype=torch.float8_e4m3fn)
    empty_s = torch.empty((0, hidden // 128), device=device, dtype=torch.float32)
    zero_counts = torch.zeros((num_experts,), device=device, dtype=torch.int32)
    eq, es = mate_gemm.ragged_m_moe_gemm_swiglu_8bit(
        (empty_a, empty_s), (w13_fp8, w13_scale), zero_counts
    )
    assert eq.shape == (0, inter)
    assert es.shape == (0, inter // 128)

    # 2. Over-allocated static buffer: untouched tail rows and all-zero counts must not clobber sentinel values.
    cap_m = 512
    a_buf, s_buf = _quantize_block128_2d(
        torch.randn((cap_m, hidden), device=device, dtype=torch.bfloat16)
    )
    out_q = torch.zeros((cap_m, inter), device=device, dtype=torch.float8_e4m3fn)
    out_s = torch.full((cap_m, inter // 128), -7.5, device=device, dtype=torch.float32)

    mate_deep_gemm.m_grouped_fp8_gemm_nt_contiguous_swiglu(
        (a_buf, s_buf),
        (w13_fp8, w13_scale),
        (out_q, out_s),
        zero_counts,
        swiglu_alpha=1.702,
        swiglu_beta=1.0,
        swiglu_limit=7.0,
    )
    assert torch.all(out_s == -7.5)

    active_counts = torch.zeros((num_experts,), device=device, dtype=torch.int32)
    active_counts[2] = 135
    active_counts[9] = 65
    used_m = 200

    # 3. MUSAGraph capture and replay with updated dynamic expert counts.
    g = torch.musa.MUSAGraph()
    # Warmup stream before capture.
    mate_deep_gemm.m_grouped_fp8_gemm_nt_contiguous_swiglu(
        (a_buf, s_buf),
        (w13_fp8, w13_scale),
        (out_q, out_s),
        active_counts,
        swiglu_alpha=1.702,
        swiglu_beta=1.0,
        swiglu_limit=7.0,
    )
    torch.musa.synchronize()

    out_q.zero_()
    out_s.fill_(-3.25)
    with torch.musa.graph(g):
        mate_deep_gemm.m_grouped_fp8_gemm_nt_contiguous_swiglu(
            (a_buf, s_buf),
            (w13_fp8, w13_scale),
            (out_q, out_s),
            active_counts,
            swiglu_alpha=1.702,
            swiglu_beta=1.0,
            swiglu_limit=7.0,
        )

    # Mutate inputs & counts in-place and replay graph.
    new_a, new_s = _quantize_block128_2d(
        torch.randn((cap_m, hidden), device=device, dtype=torch.bfloat16) * 0.9
    )
    a_buf.copy_(new_a)
    s_buf.copy_(new_s)
    active_counts.zero_()
    active_counts[1] = 150
    active_counts[14] = 50
    out_q.zero_()
    out_s.fill_(-3.25)
    g.replay()
    torch.musa.synchronize()

    # Sentinel tail rows [used_m:] must remain untouched (-3.25).
    assert torch.all(out_s[used_m:] == -3.25)

    eager_q = torch.zeros_like(out_q)
    eager_s = torch.full_like(out_s, -3.25)
    mate_deep_gemm.m_grouped_fp8_gemm_nt_contiguous_swiglu(
        (a_buf, s_buf),
        (w13_fp8, w13_scale),
        (eager_q, eager_s),
        active_counts,
        swiglu_alpha=1.702,
        swiglu_beta=1.0,
        swiglu_limit=7.0,
    )
    torch.musa.synchronize()
    assert torch.equal(
        out_q[:used_m].view(torch.uint8), eager_q[:used_m].view(torch.uint8)
    )
    assert torch.equal(out_s[:used_m], eager_s[:used_m])
