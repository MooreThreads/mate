# SPDX-License-Identifier: Apache-2.0
"""Cold-cache MUSA microbenchmark for ``mate.deep_gemm.bf16_mega_gate``.

Follows the MATE microbenchmark contract with L2 cache flushing between every
iteration and evaluates DeepSeek-V4/V4.1 (``sqrtsoftplus``, ``E=384, H=7168``,
``E=128, H=4096``) and ``MAGI-2`` (``sigmoid``, ``E=256/768, H=3072``) shapes.
"""

from __future__ import annotations

import argparse
import statistics

import torch

import mate.deep_gemm as deep_gemm
from mate.testing.utils import bench_gpu_time, bench_kineto

DEFAULT_TOKENS = "1,4,16,64,256,1024,3702,4096"
DEFAULT_CONFIGS = (
    # (hidden, experts, topk, scoring_func, weight_dtype_name)
    (7168, 384, 6, "sqrtsoftplus", "bf16"),
    (4096, 128, 3, "sqrtsoftplus", "bf16"),
    (3072, 256, 8, "sigmoid", "bf16"),
    (3072, 768, 8, "sigmoid", "fp32"),
)


def _median_us(fn) -> float:
    samples_ms = bench_gpu_time(
        fn,
        dry_run_iters=5,
        repeat_iters=20,
        l2_flush=True,
        l2_flush_size_mb=512,
    )
    return float(statistics.median(samples_ms)) * 1000.0


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tokens", default=DEFAULT_TOKENS)
    parser.add_argument("--no-kineto", action="store_true")
    args = parser.parse_args()

    token_list = [int(t.strip()) for t in args.tokens.split(",") if t.strip()]
    device = torch.device("musa")

    for hidden, experts, topk, scoring_func, w_dtype_name in DEFAULT_CONFIGS:
        w_dtype = torch.float32 if w_dtype_name == "fp32" else torch.bfloat16
        print(
            f"\n=== bf16_mega_gate: H={hidden}, E={experts}, topk={topk}, "
            f"score={scoring_func}, weight={w_dtype_name} (cold L2) ==="
        )
        header = (
            f"{'Tokens':>8} {'Torch (us)':>12} {'Fused (us)':>12} "
            f"{'Kineto (us)':>12} {'Speedup':>9} {'Eff GB/s':>10} {'Eff TFLOPS':>11}"
        )
        print(header)
        print("-" * len(header))

        for tokens in token_list:
            torch.manual_seed(42)
            x = torch.randn(tokens, hidden, device=device, dtype=torch.bfloat16) * 0.1
            weight = (
                torch.randn(experts, hidden, device=device, dtype=torch.float32) * 0.02
            ).to(w_dtype)
            bias = torch.linspace(
                -0.05, 0.05, experts, device=device, dtype=torch.float32
            )
            out_idx = torch.empty((tokens, topk), device=device, dtype=torch.int64)
            out_w = torch.empty((tokens, topk), device=device, dtype=torch.float32)

            ref_idx, ref_w = deep_gemm.bf16_mega_gate(
                x,
                weight,
                topk,
                routed_scaling_factor=1.5,
                scoring_func=scoring_func,
                bias=bias,
                exact=True,
            )
            got_idx, got_w = deep_gemm.bf16_mega_gate(
                x,
                weight,
                topk,
                routed_scaling_factor=1.5,
                scoring_func=scoring_func,
                bias=bias,
                out=(out_idx, out_w),
            )
            torch.musa.synchronize()
            assert torch.allclose(got_w.sum(dim=-1), ref_w.sum(dim=-1), atol=1e-4)

            def run_torch():
                deep_gemm.bf16_mega_gate(
                    x,
                    weight,
                    topk,
                    routed_scaling_factor=1.5,
                    scoring_func=scoring_func,
                    bias=bias,
                    out=(out_idx, out_w),
                    exact=True,
                )

            def run_fused():
                deep_gemm.bf16_mega_gate(
                    x,
                    weight,
                    topk,
                    routed_scaling_factor=1.5,
                    scoring_func=scoring_func,
                    bias=bias,
                    out=(out_idx, out_w),
                )

            torch_us = _median_us(run_torch)
            fused_us = _median_us(run_fused)
            kineto_us = 0.0
            if not args.no_kineto:
                k_times = bench_kineto(
                    run_fused,
                    (
                        "_mega_gate_gemm_kernel",
                        "_split_fp32_weight_",
                        "musa_asm_",
                        "_mega_gate_epilogue_kernel",
                    ),
                    num_tests=15,
                    suppress_kineto_output=True,
                    flush_l2=True,
                    with_multiple_kernels=True,
                )
                kineto_us = sum(k_times) * 1.0e6

            io_bytes = (
                tokens * hidden * 2
                + experts * hidden * weight.element_size()
                + experts * 4
                + tokens * topk * (8 + 4)
            )
            flops = 2 * tokens * experts * hidden
            eff_us = kineto_us if kineto_us > 0 else fused_us
            gbps = io_bytes / (eff_us * 1.0e-6) / 1.0e9
            tflops = flops / (eff_us * 1.0e-6) / 1.0e12
            print(
                f"{tokens:>8} {torch_us:>12.1f} {fused_us:>12.1f} {kineto_us:>12.1f} "
                f"{torch_us / fused_us:>8.2f}x {gbps:>10.1f} {tflops:>11.2f}"
            )
            torch.musa.empty_cache()


if __name__ == "__main__":
    main()
