"""Standalone benchmark for MegaGate BF16 projection and sqrt-softplus routing."""

from __future__ import annotations

import argparse
import statistics

import torch

import mate
from mate.testing.mega_gate import check_mega_gate


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Benchmark mate.mega_gate.")
    parser.add_argument("--num-tokens", type=int, default=48)
    parser.add_argument("--experts", type=int, choices=(128, 384), default=128)
    parser.add_argument("--hidden", type=int, default=5120)
    parser.add_argument("--mode", choices=("ranked", "mixed"), default="ranked")
    parser.add_argument("--backend", choices=("auto", "tilelang"), default="auto")
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--num-tests", type=int, default=50)
    parser.add_argument("--l2-flush-mb", type=int, default=512)
    parser.add_argument(
        "--kineto",
        action="store_true",
        help="Measure full-call MUSA device time (projection + route) via torch.profiler Kineto.",
    )
    args = parser.parse_args()
    if (
        not 1 <= args.num_tokens <= 32768
        or args.hidden <= 0
        or args.hidden % 256
        or args.num_tests < 1
    ):
        parser.error(
            "require num-tokens in [1, 32768], positive hidden divisible by 256, "
            "and positive num-tests"
        )
    return args


def _logical_metrics(
    x: torch.Tensor,
    weight: torch.Tensor,
    indices: torch.Tensor,
    weights: torch.Tensor,
    metadata: tuple[torch.Tensor, ...],
) -> tuple[int, int]:
    read_bytes = (
        x.numel() * x.element_size()
        + weight.numel() * weight.element_size()
        + sum(t.numel() * t.element_size() for t in metadata)
    )
    write_bytes = (
        indices.numel() * indices.element_size()
        + weights.numel() * weights.element_size()
    )
    flops = 2 * x.shape[0] * x.shape[1] * weight.shape[0]
    return read_bytes + write_bytes, flops


def main() -> None:
    args = _parse_args()
    device = torch.device("musa")
    rows, experts, hidden = args.num_tokens, args.experts, args.hidden
    topk = 3 if experts == 128 else 6

    torch.manual_seed(42)
    x = torch.randn(rows, hidden, device=device, dtype=torch.bfloat16)
    weight = torch.randn(experts, hidden, device=device, dtype=x.dtype) * hidden**-0.5
    bias = torch.randn(experts, device=device)
    mask = torch.ones(rows, dtype=torch.bool, device=device)
    force = torch.zeros_like(mask)
    if args.mode == "mixed":
        mask[::7] = False
        force[1::3] = True
    mapping = torch.arange(experts, device=device, dtype=torch.int32)[:, None]
    counts = torch.ones_like(mapping[:, 0])
    out = (
        torch.empty(rows, topk, device=device, dtype=torch.int64),
        torch.empty(rows, topk, device=device),
    )

    def run_fn():
        return mate.mega_gate(
            x,
            weight,
            topk,
            False,
            0,
            1.5,
            0,
            mask=mask,
            bias=bias,
            force_random=force,
            to_physical_map=mapping,
            logical_count=counts,
            out=out,
            override_backend=args.backend,
        )

    run_fn()
    check_mega_gate(
        x,
        weight,
        *out,
        topk,
        bias=bias,
        mask=mask,
        force_random=force,
        physical_map=mapping,
        logical_count=counts,
    )
    for _ in range(args.warmup):
        run_fn()
    torch.musa.synchronize()

    l2_flush_buf = (
        torch.empty(
            args.l2_flush_mb * 1024 * 1024 // 4, dtype=torch.int32, device=device
        )
        if args.l2_flush_mb > 0
        else None
    )
    times_ms: list[float] = []
    if args.kineto:
        for _ in range(args.num_tests):
            if l2_flush_buf is not None:
                l2_flush_buf.zero_()
            torch.musa.synchronize()
            with torch.profiler.profile(
                activities=[torch.profiler.ProfilerActivity.MUSA]
            ) as prof:
                run_fn()
                torch.musa.synchronize()
            device_us = sum(
                evt.device_time_total
                for evt in prof.key_averages()
                if evt.key.startswith("mega_gate_") and evt.device_time_total > 0
            )
            times_ms.append(device_us / 1e3)
        timer_label = "kineto"
    else:
        for _ in range(args.num_tests):
            if l2_flush_buf is not None:
                l2_flush_buf.zero_()
            start = torch.musa.Event(enable_timing=True)
            end = torch.musa.Event(enable_timing=True)
            start.record()
            run_fn()
            end.record()
            torch.musa.synchronize()
            times_ms.append(start.elapsed_time(end))
        timer_label = "event"

    median_ms = statistics.median(times_ms)
    std_ms = statistics.stdev(times_ms) if len(times_ms) > 1 else 0.0
    total_bytes, flops = _logical_metrics(
        x, weight, *out, metadata=(bias, mask, force, mapping, counts)
    )
    tflops = flops / (median_ms * 1e9) if median_ms > 0 else 0.0
    tb_per_s = total_bytes / (median_ms * 1e9) if median_ms > 0 else 0.0
    print(
        f"[mega_gate] timer={timer_label} backend={args.backend} T={rows} H={hidden} "
        f"E={experts} k={topk} mode={args.mode} | median={median_ms * 1e3:.2f} us "
        f"(std={std_ms * 1e3:.2f} us) | {tflops:.3f} TFLOPS | {tb_per_s:.3f} TB/s"
    )


if __name__ == "__main__":
    main()
