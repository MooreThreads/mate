"""Benchmark standalone precomputed-score indexer TopK (no score fusion).

Example: python benchmarks/bench_topk_indexer.py --rows 32,128 --cols 32768
"""

from __future__ import annotations

import argparse
import json
import statistics

import torch

from mate import topk
from mate.testing.utils import bench_gpu_time


def _ints(text):
    return [int(value) for value in text.split(",")]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rows", default="1,32,128")
    parser.add_argument("--cols", default="8192,32768,131072")
    parser.add_argument("--k", default="512,1024,2048")
    parser.add_argument("--dtype", choices=("fp32", "bf16", "fp16"), default="fp32")
    parser.add_argument(
        "--pattern", choices=("random", "ties", "equal"), default="random"
    )
    parser.add_argument("--sorted", action="store_true")
    parser.add_argument("--ragged", action="store_true")
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--iters", type=int, default=50)
    args = parser.parse_args()
    dtype = {"fp32": torch.float32, "bf16": torch.bfloat16, "fp16": torch.float16}[
        args.dtype
    ]
    torch.manual_seed(123)
    print(
        json.dumps(
            {
                "environment": str(torch.musa.get_device_properties(0)),
                "torch": torch.__version__,
                "warmup": args.warmup,
                "repeat": args.iters,
                "flush_mb": 512,
                "scope": "precomputed scores -> values+indices, no scoring or page transform",
                "policy": "event median, ABBA, cache flush outside timing",
            }
        ),
        flush=True,
    )

    def timing(fn):
        return (
            statistics.median(
                bench_gpu_time(
                    fn,
                    dry_run_iters=args.warmup,
                    repeat_iters=args.iters,
                    l2_flush=True,
                )
            )
            * 1000.0
        )

    for rows in _ints(args.rows):
        for cols in _ints(args.cols):
            x = torch.randn(rows, cols, device="musa", dtype=dtype)
            if args.pattern == "ties":
                x = (x.float() * 4).round().to(dtype)
            elif args.pattern == "equal":
                x.fill_(1)
            lengths = None
            mask = None
            if args.ragged:
                lengths = torch.linspace(0, cols, rows, device="musa").to(torch.int32)
                mask = torch.arange(cols, device="musa")[None, :] >= lengths[:, None]
            for k in _ints(args.k):
                if k > cols:
                    continue

                def ours():
                    return topk(
                        x,
                        k,
                        sorted=args.sorted,
                        lengths=lengths,
                        override_backend="musa",
                    )

                def reference():
                    scores = x if mask is None else x.masked_fill(mask, -torch.inf)
                    v, ids = torch.topk(scores, k, dim=-1, sorted=args.sorted)
                    if lengths is not None:
                        invalid = ids >= lengths[:, None]
                        ids = ids.masked_fill(invalid, -1)
                        v = v.masked_fill(invalid, -torch.inf)
                    return v.float(), ids

                # Stable oracle also excludes invalid columns from -inf ties.
                scores = (
                    x.float()
                    if mask is None
                    else x.float().masked_fill(mask, -torch.inf)
                )
                ref_ids = torch.argsort(scores, dim=-1, descending=True, stable=True)[
                    :, :k
                ]
                ref_v = torch.gather(scores, -1, ref_ids)
                if lengths is not None:
                    invalid = ref_ids >= lengths[:, None]
                    ref_ids = ref_ids.masked_fill(invalid, -1)
                    ref_v = ref_v.masked_fill(invalid, -torch.inf)
                v, ids = ours()
                torch.musa.synchronize()
                if args.sorted:
                    assert torch.equal(ids, ref_ids.to(torch.int32))
                    torch.testing.assert_close(v, ref_v, rtol=0, atol=0)
                else:
                    assert torch.equal(
                        ids.sort(-1).values, ref_ids.to(torch.int32).sort(-1).values
                    )
                    expected = torch.gather(x.float(), -1, ids.long().clamp_min(0))
                    expected = expected.masked_fill(ids < 0, -torch.inf)
                    torch.testing.assert_close(v, expected, rtol=0, atol=0)
                a1, b1, b2, a2 = (
                    timing(ours),
                    timing(reference),
                    timing(reference),
                    timing(ours),
                )
                a, b = statistics.median((a1, a2)), statistics.median((b1, b2))
                print(
                    json.dumps(
                        {
                            "rows": rows,
                            "cols": cols,
                            "k": k,
                            "dtype": args.dtype,
                            "pattern": args.pattern,
                            "sorted": args.sorted,
                            "ragged": args.ragged,
                            "correctness": "passed",
                            "mate_us": a,
                            "torch_us": b,
                            "speedup": b / a,
                            "mate_blocks": [a1, a2],
                            "torch_blocks": [b1, b2],
                        }
                    ),
                    flush=True,
                )


if __name__ == "__main__":
    main()
