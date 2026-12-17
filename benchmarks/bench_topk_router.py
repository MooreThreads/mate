"""Benchmark the MoE routing TopK operator against ``torch.topk``.

Covers the routed-expert selection shapes used by current MoE models (Qwen,
Kimi, DeepSeek) plus wider 894/1024-expert configurations, and reports per-call
time, ``torch.topk`` time, speedup, and effective read bandwidth. Timing uses
the shared MUSA benchmark harness (``mate.testing.utils.bench_gpu_time``) so the
numbers are comparable with the routine benchmark suite.

Usage::

    python benchmarks/bench_topk_router.py
    python benchmarks/bench_topk_router.py --rows 16384,65536 --markdown
    python benchmarks/bench_topk_router.py --patterns tie_heavy --fusion bias_renorm
"""

from __future__ import annotations

import argparse
import statistics
from dataclasses import dataclass
from typing import Callable, Optional

import torch

import mate
from mate.testing.utils import bench_gpu_time

DEFAULT_SHAPES = "60:4,128:8,256:8,384:8,512:10,894:16,1024:16"
DEFAULT_ROWS = "1024,16384,65536"
PATTERNS = (
    "random",
    "quantized_random",
    "relu_quantized",
    "tie_heavy",
    "all_equal",
    "all_negative",
)
FUSIONS = ("none", "bias", "renorm", "bias_renorm")
RENORM_EPS = 1e-20


@dataclass(frozen=True)
class BenchResult:
    """One timed case: operator call versus the equivalent torch baseline."""

    name: str
    ms: float
    torch_ms: float
    bytes_rw: int

    @property
    def speedup(self) -> float:
        return self.torch_ms / self.ms if self.ms > 0 else float("inf")

    @property
    def bandwidth_gbps(self) -> float:
        return self.bytes_rw / (self.ms * 1.0e-3) / 1.0e9 if self.ms > 0 else 0.0


def _bench_ms(
    fn: Callable[[], object], *, warmup: int, iters: int, l2_flush: bool
) -> float:
    """Median per-call time in ms using the shared MUSA benchmark harness."""
    times = bench_gpu_time(
        fn,
        dry_run_iters=warmup,
        repeat_iters=iters,
        l2_flush=l2_flush,
    )
    return statistics.median(times)


def _make_scores(
    rows: int,
    cols: int,
    pattern: str,
    dtype: torch.dtype,
    device: torch.device,
) -> torch.Tensor:
    base = torch.randn(rows, cols, dtype=torch.float32, device=device)
    if pattern == "random":
        scores = base
    elif pattern == "quantized_random":
        scores = torch.round(base * 32.0) / 32.0
    elif pattern == "relu_quantized":
        scores = torch.round(torch.relu(base) * 32.0) / 32.0
    elif pattern == "tie_heavy":
        scores = ((torch.arange(cols, device=device) % 64).float() / 64.0).expand(
            rows, cols
        )
    elif pattern == "all_equal":
        scores = torch.ones(rows, cols, device=device)
    elif pattern == "all_negative":
        scores = -torch.abs(base) - 1.0
    else:
        raise ValueError(f"Unsupported input pattern: {pattern}")
    return scores.to(dtype).contiguous()


def _ref_ids(
    scores: torch.Tensor, k: int, bias: Optional[torch.Tensor]
) -> torch.Tensor:
    ranking = scores.float() + (bias if bias is not None else 0.0)
    ids = torch.argsort(ranking, dim=-1, descending=True, stable=True)[..., :k]
    return ids.to(torch.int32)


def _check(
    scores: torch.Tensor,
    k: int,
    ids: torch.Tensor,
    bias: Optional[torch.Tensor],
) -> None:
    """Selected sets are deterministic; unsorted calls may emit different orders."""
    ref = _ref_ids(scores, k, bias)
    assert torch.equal(torch.sort(ids, dim=-1).values, torch.sort(ref, dim=-1).values)
    again = mate.topk(scores, k, output="indices", correction_bias=bias)
    assert torch.equal(torch.sort(again, dim=-1).values, torch.sort(ids, dim=-1).values)


def _torch_baseline(
    scores: torch.Tensor,
    k: int,
    bias: Optional[torch.Tensor],
    need_values: bool,
) -> Callable[[], object]:
    def run() -> object:
        choice = scores.float()
        if bias is not None:
            choice = choice + bias
        _, ids = torch.topk(choice, k, dim=-1, sorted=False)
        if need_values:
            picked = torch.gather(scores, -1, ids).float()
            weights = picked / (picked.sum(dim=-1, keepdim=True) + RENORM_EPS)
            return weights, ids.to(torch.int32)
        return ids.to(torch.int32)

    return run


def bench_case(
    *,
    rows: int,
    cols: int,
    k: int,
    dtype: torch.dtype,
    pattern: str,
    fusion: str,
    warmup: int,
    iters: int,
    l2_flush: bool,
    check: bool,
) -> BenchResult:
    device = torch.device("musa")
    scores = _make_scores(rows, cols, pattern, dtype, device)
    bias = None
    if fusion in ("bias", "bias_renorm"):
        bias = (
            torch.randn(cols, dtype=torch.float32, device=device) * 0.05
        ).contiguous()
    need_values = fusion in ("renorm", "bias_renorm")

    def run_op() -> object:
        if need_values:
            return mate.topk(
                scores,
                k,
                correction_bias=bias,
                renormalize=True,
            )
        return mate.topk(scores, k, output="indices", correction_bias=bias)

    if check:
        output = run_op()
        ids = output[1] if isinstance(output, tuple) else output
        _check(scores, k, ids, bias)
        if need_values:
            picked = torch.gather(scores.float(), -1, ids.long())
            expected = picked / (picked.sum(dim=-1, keepdim=True) + RENORM_EPS)
            torch.testing.assert_close(output[0], expected, rtol=1e-5, atol=1e-5)

    bytes_rw = rows * cols * scores.element_size() + rows * k * 4
    if need_values:
        bytes_rw += rows * k * 4

    name = (
        f"{pattern}_rows{rows}_experts{cols}_k{k}_{str(dtype).split('.')[-1]}_{fusion}"
    )
    return BenchResult(
        name=name,
        ms=_bench_ms(run_op, warmup=warmup, iters=iters, l2_flush=l2_flush),
        torch_ms=_bench_ms(
            _torch_baseline(scores, k, bias, need_values),
            warmup=warmup,
            iters=iters,
            l2_flush=l2_flush,
        ),
        bytes_rw=bytes_rw,
    )


def _print_result(result: BenchResult, markdown: bool) -> None:
    if markdown:
        print(
            f"| {result.name} | {result.ms * 1e3:.2f} | "
            f"{result.torch_ms * 1e3:.2f} | {result.speedup:.1f}x |"
        )
        return
    print(
        f"{result.name:<52s} "
        f"{result.ms * 1e3:>9.2f} us "
        f"{result.torch_ms * 1e3:>10.2f} us "
        f"{result.speedup:>7.2f}x "
        f"{result.bandwidth_gbps:>8.1f} GB/s"
    )


def _parse_shapes(text: str) -> list[tuple[int, int]]:
    shapes: list[tuple[int, int]] = []
    for item in text.split(","):
        item = item.strip()
        if not item:
            continue
        experts, k = item.split(":")
        shapes.append((int(experts), int(k)))
    return shapes


def _parse_rows(text: str) -> list[int]:
    return [int(item) for item in text.split(",") if item.strip()]


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Benchmark MATE MoE routing TopK against torch.topk."
    )
    parser.add_argument(
        "--rows", default=DEFAULT_ROWS, help="Comma-separated token counts."
    )
    parser.add_argument(
        "--shapes",
        default=DEFAULT_SHAPES,
        help="Comma-separated <experts>:<k> routing shapes.",
    )
    parser.add_argument(
        "--patterns",
        default="random",
        help=f"Comma-separated input patterns, any of: {', '.join(PATTERNS)}.",
    )
    parser.add_argument(
        "--fusion",
        default="none",
        choices=FUSIONS,
        help="Optional fused correction bias and renormalization.",
    )
    parser.add_argument("--dtype", default="fp32", choices=("fp32", "bf16", "fp16"))
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--iters", type=int, default=100)
    parser.add_argument(
        "--no-l2-flush",
        action="store_true",
        help="Skip the per-iteration L2 flush (steady-state cache-hot numbers).",
    )
    parser.add_argument(
        "--no-check", action="store_true", help="Skip correctness verification."
    )
    parser.add_argument(
        "--markdown", action="store_true", help="Emit markdown table rows."
    )
    args = parser.parse_args()

    dtype_map = {"fp32": torch.float32, "bf16": torch.bfloat16, "fp16": torch.float16}
    dtype = dtype_map[args.dtype]
    patterns = [item.strip() for item in args.patterns.split(",") if item.strip()]
    rows_list = _parse_rows(args.rows)
    shapes = _parse_shapes(args.shapes)

    props = torch.musa.get_device_properties(torch.musa.current_device())
    print(
        f"device={torch.musa.get_device_name(torch.musa.current_device())} "
        f"sms={props.multi_processor_count} torch={torch.__version__} "
        f"l2_flush={not args.no_l2_flush}"
    )
    if args.markdown:
        print("| case | mate (us) | torch (us) | speedup |")
        print("| --- | ---: | ---: | ---: |")

    for pattern in patterns:
        for experts, k in shapes:
            for rows in rows_list:
                result = bench_case(
                    rows=rows,
                    cols=experts,
                    k=k,
                    dtype=dtype,
                    pattern=pattern,
                    fusion=args.fusion,
                    warmup=args.warmup,
                    iters=args.iters,
                    l2_flush=not args.no_l2_flush,
                    check=not args.no_check,
                )
                _print_result(result, args.markdown)


if __name__ == "__main__":
    main()
