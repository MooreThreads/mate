# SPDX-License-Identifier: Apache-2.0
"""Cold-cache MUSA microbenchmark for ``ragged_m_moe_gemm_swiglu_8bit``."""

from __future__ import annotations

import argparse
import statistics

import torch
import triton
import triton.language as tl

from mate.gemm import ragged_m_moe_gemm_8bit, ragged_m_moe_gemm_swiglu_8bit


@triton.jit
def _swiglu_and_fp8_group128_quant_ref_kernel(
    mm1_ptr,
    out_q_ptr,
    out_s_ptr,
    num_rows,
    half_N: tl.constexpr,
    GROUP_SIZE: tl.constexpr,
    SWIGLU_ALPHA: tl.constexpr,
    SWIGLU_BETA: tl.constexpr,
    HAS_CLAMP: tl.constexpr,
    SWIGLU_LIMIT: tl.constexpr,
    ROWS_PER_CTA: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_g = tl.program_id(1)
    rows = (pid_m * ROWS_PER_CTA + tl.arange(0, ROWS_PER_CTA)).to(tl.int64)
    row_mask = rows < num_rows
    cols = pid_g * GROUP_SIZE + tl.arange(0, GROUP_SIZE)
    gate_ptrs = mm1_ptr + rows[:, None] * (2 * half_N) + cols[None, :]
    up_ptrs = gate_ptrs + half_N
    gate = tl.load(
        gate_ptrs, mask=row_mask[:, None], other=0.0, eviction_policy="evict_first"
    ).to(tl.float32)
    up = tl.load(
        up_ptrs, mask=row_mask[:, None], other=0.0, eviction_policy="evict_first"
    ).to(tl.float32)
    if HAS_CLAMP:
        gate = tl.minimum(gate, SWIGLU_LIMIT)
        up = tl.minimum(tl.maximum(up, -SWIGLU_LIMIT), SWIGLU_LIMIT)
    act = (gate * tl.sigmoid(SWIGLU_ALPHA * gate)) * (up + SWIGLU_BETA)
    amax = tl.maximum(tl.max(tl.abs(act), axis=1), 1e-10)
    scale = amax / 448.0
    q = tl.minimum(tl.maximum(act / scale[:, None], -448.0), 448.0).to(
        out_q_ptr.dtype.element_ty
    )
    tl.store(
        out_q_ptr + rows[:, None] * half_N + cols[None, :], q, mask=row_mask[:, None]
    )
    tl.store(out_s_ptr + rows * (half_N // GROUP_SIZE) + pid_g, scale, mask=row_mask)


def _sample_skewed_counts(
    num_tokens: int,
    num_heads: int,
    top_k: int,
    experts_per_head: int,
    device: torch.device,
) -> torch.Tensor:
    m_rows = num_tokens * num_heads
    num_experts = num_heads * experts_per_head
    pop = torch.randn(num_heads, experts_per_head, device=device) * 0.9
    hot = (torch.arange(experts_per_head, device=device) % 20 == 0)[None, :]
    pop = torch.where(hot, pop + 2.6, pop)
    scores = torch.sigmoid(
        pop[:, None, :]
        + torch.randn(num_heads, num_tokens, experts_per_head, device=device) * 1.1
    )
    _, idx = torch.topk(scores, top_k, dim=-1)
    offs = (
        torch.arange(num_heads, device=device, dtype=torch.int64) * experts_per_head
    )[:, None, None]
    flat = (idx + offs).permute(1, 0, 2).reshape(m_rows * top_k)
    return torch.bincount(flat, minlength=num_experts).to(torch.int32)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--tokens", type=int, default=14808)
    parser.add_argument("--heads", type=int, default=3)
    parser.add_argument("--topk", type=int, default=6)
    parser.add_argument("--experts-per-head", type=int, default=256)
    parser.add_argument("--hidden", type=int, default=256)
    parser.add_argument("--inter", type=int, default=1280)
    parser.add_argument("--iters", type=int, default=25)
    parser.add_argument("--layers", type=int, default=36)
    args = parser.parse_args()

    torch.musa.set_device(args.device)
    device = torch.device(f"musa:{args.device}")
    torch.manual_seed(42)

    num_routes = args.tokens * args.heads * args.topk
    num_experts = args.heads * args.experts_per_head
    counts = _sample_skewed_counts(
        args.tokens, args.heads, args.topk, args.experts_per_head, device
    )

    a1 = torch.randn(num_routes, args.hidden, device=device, dtype=torch.bfloat16).to(
        torch.float8_e4m3fn
    )
    a1s = (
        torch.rand(num_routes, args.hidden // 128, device=device, dtype=torch.float32)
        * 0.05
        + 0.005
    ).contiguous()
    w13 = torch.randn(
        num_experts, 2 * args.inter, args.hidden, device=device, dtype=torch.bfloat16
    ).to(torch.float8_e4m3fn)
    w13s = (
        torch.rand(
            num_experts,
            (2 * args.inter) // 128,
            args.hidden // 128,
            device=device,
            dtype=torch.float32,
        )
        * 0.05
        + 0.005
    ).contiguous()
    w2 = torch.randn(
        num_experts, args.hidden, args.inter, device=device, dtype=torch.bfloat16
    ).to(torch.float8_e4m3fn)
    w2s = (
        torch.rand(
            num_experts,
            args.hidden // 128,
            args.inter // 128,
            device=device,
            dtype=torch.float32,
        )
        * 0.05
        + 0.005
    ).contiguous()

    mm1_ref = torch.empty(
        (num_routes, 2 * args.inter), device=device, dtype=torch.bfloat16
    )
    a2_ref = torch.empty(
        (num_routes, args.inter), device=device, dtype=torch.float8_e4m3fn
    )
    a2s_ref = torch.empty(
        (num_routes, args.inter // 128), device=device, dtype=torch.float32
    )
    mm2_ref = torch.empty(
        (num_routes, args.hidden), device=device, dtype=torch.bfloat16
    )

    a2_cand = torch.empty_like(a2_ref)
    a2s_cand = torch.empty_like(a2s_ref)
    mm2_cand = torch.empty_like(mm2_ref)

    def run_baseline_stage1():
        ragged_m_moe_gemm_8bit(
            (a1, a1s),
            (w13, w13s),
            counts,
            mm1_ref,
            gemm_mode="per_expert",
            major_a_mode="K",
            major_b_mode="K",
            scale_granularity_mnk=(1, 128, 128),
            backend="mubin",
        )
        _swiglu_and_fp8_group128_quant_ref_kernel[
            (triton.cdiv(num_routes, 8), args.inter // 128)
        ](
            mm1_ref,
            a2_ref,
            a2s_ref,
            num_routes,
            half_N=args.inter,
            GROUP_SIZE=128,
            SWIGLU_ALPHA=1.702,
            SWIGLU_BETA=1.0,
            HAS_CLAMP=True,
            SWIGLU_LIMIT=7.0,
            ROWS_PER_CTA=8,
            num_warps=4,
        )

    def run_fused_stage1():
        ragged_m_moe_gemm_swiglu_8bit(
            (a1, a1s),
            (w13, w13s),
            counts,
            (a2_cand, a2s_cand),
            swiglu_alpha=1.702,
            swiglu_beta=1.0,
            swiglu_limit=7.0,
        )

    run_baseline_stage1()
    ragged_m_moe_gemm_8bit(
        (a2_ref, a2s_ref),
        (w2, w2s),
        counts,
        mm2_ref,
        gemm_mode="per_expert",
        major_a_mode="K",
        major_b_mode="K",
        scale_granularity_mnk=(1, 128, 128),
        backend="mubin",
    )
    run_fused_stage1()
    ragged_m_moe_gemm_8bit(
        (a2_cand, a2s_cand),
        (w2, w2s),
        counts,
        mm2_cand,
        gemm_mode="per_expert",
        major_a_mode="K",
        major_b_mode="K",
        scale_granularity_mnk=(1, 128, 128),
        backend="mubin",
    )
    torch.musa.synchronize()

    deq_ref = a2_ref.float() * a2s_ref.repeat_interleave(128, dim=1)
    deq_cand = a2_cand.float() * a2s_cand.repeat_interleave(128, dim=1)
    cos_a2 = torch.nn.functional.cosine_similarity(
        deq_ref.flatten(), deq_cand.flatten(), dim=0
    ).item()
    cos_mm2 = torch.nn.functional.cosine_similarity(
        mm2_ref.float().flatten(), mm2_cand.float().flatten(), dim=0
    ).item()
    transient_mb = mm1_ref.numel() * mm1_ref.element_size() / (1024.0 * 1024.0)
    print(
        f"Shape: routes={num_routes}, E={num_experts}, K={args.hidden}, I={args.inter} | "
        f"cos_a2={cos_a2:.7f}, cos_mm2={cos_mm2:.7f} | "
        f"eliminated_mm1_bf16={transient_mb:.1f} MiB"
    )

    l2_flush = torch.empty((64 * 1024 * 1024,), dtype=torch.uint8, device=device)

    def measure(fn, label: str, cold: bool) -> float:
        for _ in range(5):
            fn()
        torch.musa.synchronize()
        times: list[float] = []
        for _ in range(args.iters):
            if cold:
                l2_flush.zero_()
            start = torch.musa.Event(enable_timing=True)
            end = torch.musa.Event(enable_timing=True)
            start.record()
            fn()
            end.record()
            end.synchronize()
            times.append(start.elapsed_time(end))
        med = statistics.median(times)
        mode = "COLD" if cold else "WARM"
        print(
            f"[{mode}] {label:32s}: median={med:.3f} ms "
            f"({args.layers}L={med * args.layers:.1f} ms), min={min(times):.3f} ms"
        )
        return med

    for cold in (True, False):
        t_base = measure(run_baseline_stage1, "Baseline (mubin W13 + SwiGLU_Q)", cold)
        t_fuse = measure(run_fused_stage1, "Fused ragged_m_moe_gemm_swiglu", cold)
        saved_layer = t_base - t_fuse
        print(
            f"  -> Stage-1 speedup: {t_base / t_fuse:.3f}x "
            f"(-{saved_layer:.3f} ms/layer, -{saved_layer * args.layers:.1f} ms/{args.layers}L)"
        )


if __name__ == "__main__":
    main()
