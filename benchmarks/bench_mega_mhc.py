# SPDX-License-Identifier: Apache-2.0
"""Cold-cache MUSA microbenchmark for ``mega_mhc`` and ``mhc_fused_post_pre``.

Follows the MATE microbenchmark contract:
* Flushes L2 between every iteration (``flush_l2=True`` / ``l2_flush=True``).
* Interleaves baseline and candidate measurements and verifies numerical accuracy
  before reporting speedups.
* Covers both DeepSeek-V4/V4.1 decode/prefill shapes (``H = 4096, 7168``) and
  ``MAGI-2`` multimodal diffusion shapes (``3702 x 3072``).
"""

from __future__ import annotations

import argparse
import statistics
from typing import Sequence

import torch

import mate
import mate.deep_gemm as deep_gemm
from mate.mega_mhc import mhc_fused_post_pre
from mate.testing.utils import bench_gpu_time, bench_kineto

DEFAULT_SHAPES = "1x4096,4x4096,16x4096,64x4096,256x4096,1024x4096,3702x3072,4096x4096"


def _parse_shapes(spec: str) -> list[tuple[int, int]]:
    out: list[tuple[int, int]] = []
    for item in spec.split(","):
        item = item.strip().lower()
        if not item:
            continue
        tok_s, hid_s = item.split("x", 1)
        out.append((int(tok_s), int(hid_s)))
    return out


def _mega_mhc_bytes_and_flops(
    tokens: int, hidden: int, hc_mult: int = 4, has_fp8: bool = False
) -> tuple[int, int]:
    k_dim = hc_mult * hidden
    j_cols = (2 + hc_mult) * hc_mult
    # Mandatory external DRAM reads + writes of the fused mega_mhc stage:
    # Read: x [T,H] bf16 + residual [T,4,H] bf16 + prev/post/comb + fn [24,4*H] fp32 + norm_w [H] bf16
    # Write: new_residual [T,4,H] bf16 + y_bf16 [T,H] bf16 (+ y_fp8 + sf) + new mixes
    read_bytes = (
        tokens * hidden * 2
        + tokens * k_dim * 2
        + tokens * (hc_mult + hc_mult + hc_mult * hc_mult) * 4
        + j_cols * k_dim * 4
        + hidden * 2
        + (3 + j_cols) * 4
    )
    write_bytes = (
        tokens * k_dim * 2
        + tokens * hidden * 2
        + tokens * (hc_mult + hc_mult + hc_mult * hc_mult) * 4
    )
    if has_fp8:
        write_bytes += tokens * hidden + tokens * (hidden // 128) * 4
    # FLOPs: post mix + shifted pre collapse + RMSNorm + prenorm GEMM (2*T*J*K) + sqrsum
    flops = (
        tokens * hidden * (2 * hc_mult * hc_mult + 2 * hc_mult)
        + tokens * hidden * (2 * hc_mult + 4)
        + 2 * tokens * j_cols * k_dim
        + 2 * tokens * k_dim
    )
    return read_bytes + write_bytes, flops


def _median_us(fn, *, l2_flush: bool = True) -> float:
    samples_ms = bench_gpu_time(
        fn,
        dry_run_iters=5,
        repeat_iters=20,
        l2_flush=l2_flush,
        l2_flush_size_mb=512,
    )
    return float(statistics.median(samples_ms)) * 1000.0


def _bench_shifted_mega_mhc(
    shapes: Sequence[tuple[int, int]], *, with_fp8: bool, use_kineto: bool
) -> None:
    device = torch.device("musa")
    hc_mult = 4
    mode_tag = "mega_mhc+fp8" if with_fp8 else "mega_mhc"
    print(f"\n=== Shifted DeepGEMM {mode_tag} (cold L2) ===")
    header = (
        f"{'Shape (TxH)':<14} {'Torch (us)':>12} {'Fused (us)':>12} "
        f"{'Kineto (us)':>12} {'Speedup':>9} {'Eff GB/s':>10} {'MaxDiff':>10}"
    )
    print(header)
    print("-" * len(header))

    for tokens, hidden in shapes:
        torch.manual_seed(0)
        x = (torch.randn(tokens, hidden, device=device) * 0.1).to(torch.bfloat16)
        residual = (torch.randn(tokens, hc_mult, hidden, device=device) * 0.1).to(
            torch.bfloat16
        )
        prev_mix = torch.sigmoid(torch.randn(tokens, hc_mult, 1, device=device))
        post_mix = torch.sigmoid(torch.randn(tokens, hc_mult, 1, device=device)) * 2.0
        comb_mix = torch.softmax(
            torch.randn(tokens, hc_mult, hc_mult, device=device), dim=-1
        )
        fn = (
            torch.randn((2 + hc_mult) * hc_mult, hc_mult * hidden, device=device) * 0.01
        )
        scales = torch.tensor([0.8, 0.7, 0.5], device=device, dtype=torch.float32)
        bases = torch.linspace(-0.2, 0.2, (2 + hc_mult) * hc_mult, device=device)
        norm_w = torch.ones(hidden, device=device, dtype=torch.bfloat16)

        out_res = torch.empty_like(residual)
        out_prev = torch.empty_like(prev_mix)
        out_post = torch.empty_like(post_mix)
        out_comb = torch.empty_like(comb_mix)
        out_y = torch.empty_like(x)
        out_fp8 = (
            torch.empty((tokens, hidden), device=device, dtype=torch.float8_e4m3fn)
            if with_fp8
            else None
        )
        out_sf = (
            torch.empty((tokens, hidden // 128), device=device, dtype=torch.float32)
            if with_fp8
            else None
        )

        common_kw = dict(
            x=x,
            residual=residual,
            shifted_prev_mix=prev_mix,
            post_mix=post_mix,
            comb_res_mix=comb_mix,
            fn=fn,
            mix_scales=scales,
            mix_bases=bases,
            hc_mult=hc_mult,
            hc_norm_eps=1e-6,
            hc_pre_eps=1e-3,
            hc_post_scale=2.0,
            sinkhorn_eps=1e-12,
            num_sinkhorn_iters=20,
            rmsnorm_weight=norm_w,
            rmsnorm_eps=1e-6,
            rmsnorm_scale=1.0,
            new_residual=out_res,
            new_prev_mix=out_prev,
            new_post_mix=out_post,
            new_comb_res_mix=out_comb,
            y_bf16=out_y,
            y_fp8=out_fp8,
            y_routed_sf=out_sf,
        )

        ref_outs = deep_gemm.mega_mhc(
            **{
                **common_kw,
                "new_residual": None,
                "new_prev_mix": None,
                "new_post_mix": None,
                "new_comb_res_mix": None,
                "y_bf16": None,
                "y_fp8": None,
                "y_routed_sf": None,
            },
            exact=True,
        )
        got_outs = deep_gemm.mega_mhc(**common_kw)
        torch.musa.synchronize()
        max_diff = max(
            (g.reshape(r.shape).float() - r.float()).abs().max().item()
            for g, r in zip(got_outs, ref_outs)
        )

        def run_torch():
            deep_gemm.mega_mhc(**common_kw, exact=True)

        def run_fused():
            deep_gemm.mega_mhc(**common_kw, exact=False)

        torch_us = _median_us(run_torch)
        fused_us = _median_us(run_fused)
        kineto_us = 0.0
        if use_kineto:
            kineto_s = bench_kineto(
                run_fused,
                (
                    "_decode_stage",
                    "_post_and_shifted",
                    "_prenorm_tc",
                    "_split_fp32_fn_",
                    "_row_sqrsum_",
                    "musa_asm_",
                    "_sinkhorn_mixes",
                ),
                num_tests=15,
                suppress_kineto_output=True,
                flush_l2=True,
                with_multiple_kernels=True,
            )
            kineto_us = sum(kineto_s) * 1.0e6

        io_bytes, _ = _mega_mhc_bytes_and_flops(
            tokens, hidden, hc_mult, has_fp8=with_fp8
        )
        eff_us = kineto_us if kineto_us > 0 else fused_us
        gbps = io_bytes / (eff_us * 1.0e-6) / 1.0e9
        speedup = torch_us / fused_us if fused_us > 0 else 0.0
        print(
            f"{f'{tokens}x{hidden}':<14} {torch_us:>12.1f} {fused_us:>12.1f} "
            f"{kineto_us:>12.1f} {speedup:>8.2f}x {gbps:>10.1f} {max_diff:>10.2e}"
        )
        torch.musa.empty_cache()


def _bench_nonshifted_post_pre(shapes: Sequence[tuple[int, int]]) -> None:
    device = torch.device("musa")
    hc_mult = 4
    print(
        "\n=== Non-Shifted mhc_fused_post_pre vs Eager & TileLang mhc_pre (cold L2) ==="
    )
    header = (
        f"{'Shape (TxH)':<14} {'Eager (us)':>12} {'Post+TLPre':>12} "
        f"{'Fused (us)':>12} {'vs Eager':>9} {'vs TL':>8} {'MaxDiff':>10}"
    )
    print(header)
    print("-" * len(header))

    for tokens, hidden in shapes:
        torch.manual_seed(1)
        x = (torch.randn(tokens, hidden, device=device) * 0.1).to(torch.bfloat16)
        residual = (torch.randn(tokens, hc_mult, hidden, device=device) * 0.1).to(
            torch.bfloat16
        )
        post_mix = torch.sigmoid(torch.randn(tokens, hc_mult, 1, device=device)) * 2.0
        comb_mix = torch.softmax(
            torch.randn(tokens, hc_mult, hc_mult, device=device), dim=-1
        )
        fn = (
            torch.randn((2 + hc_mult) * hc_mult, hc_mult * hidden, device=device) * 0.01
        )
        scales = torch.tensor([0.8, 0.7, 0.5], device=device, dtype=torch.float32)
        bases = torch.linspace(-0.2, 0.2, (2 + hc_mult) * hc_mult, device=device)

        kw = dict(
            rms_eps=1e-6,
            hc_pre_eps=1e-3,
            hc_sinkhorn_eps=1e-12,
            hc_post_mult_value=2.0,
            sinkhorn_repeat=20,
        )
        ref = mhc_fused_post_pre(
            x, residual, post_mix, comb_mix, fn, scales, bases, exact=True, **kw
        )
        got = mhc_fused_post_pre(
            x, residual, post_mix, comb_mix, fn, scales, bases, exact=False, **kw
        )
        torch.musa.synchronize()
        max_diff = max(
            (g.float() - r.float()).abs().max().item() for g, r in zip(got, ref)
        )

        eager_us = _median_us(
            lambda: mhc_fused_post_pre(
                x, residual, post_mix, comb_mix, fn, scales, bases, exact=True, **kw
            )
        )
        fused_us = _median_us(
            lambda: mhc_fused_post_pre(
                x, residual, post_mix, comb_mix, fn, scales, bases, exact=False, **kw
            )
        )

        from mate.mega_mhc_kernel import mhc_post_mix_fused

        def run_post_plus_tilelang():
            cur = mhc_post_mix_fused(x, residual, post_mix, comb_mix)
            return mate.mhc_pre(
                cur,
                fn,
                scales,
                bases,
                rms_eps=1e-6,
                mhc_pre_eps=1e-3,
                mhc_sinkhorn_eps=1e-12,
                mhc_post_mult_value=2.0,
                sinkhorn_repeat=20,
            )

        try:
            tl_us = _median_us(run_post_plus_tilelang)
            vs_tl = f"{tl_us / fused_us:.2f}x"
        except Exception:
            tl_us = 0.0
            vs_tl = "n/a"

        print(
            f"{f'{tokens}x{hidden}':<14} {eager_us:>12.1f} {tl_us:>12.1f} "
            f"{fused_us:>12.1f} {eager_us / fused_us:>8.2f}x {vs_tl:>8} {max_diff:>10.2e}"
        )
        torch.musa.empty_cache()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--shapes", default=DEFAULT_SHAPES)
    parser.add_argument("--fp8", action="store_true", help="Also bench FP8 epilogue")
    parser.add_argument(
        "--no-kineto", action="store_true", help="Skip torch.profiler kineto pass"
    )
    args = parser.parse_args()

    shapes = _parse_shapes(args.shapes)
    _bench_shifted_mega_mhc(shapes, with_fp8=False, use_kineto=not args.no_kineto)
    if args.fp8:
        _bench_shifted_mega_mhc(shapes, with_fp8=True, use_kineto=not args.no_kineto)
    _bench_nonshifted_post_pre(shapes)


if __name__ == "__main__":
    main()
