"""Interleaved, same-mask TwinVSA ablation on an MTT S5000."""

import argparse
import statistics

import torch
import torch_musa  # noqa: F401

from mate.twin_vsa import twin_vsa


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--heads", type=int, default=7)
    parser.add_argument("--blocks", type=int, default=512)
    parser.add_argument("--topk", type=int, default=64)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--repeat", type=int, default=20)
    parser.add_argument(
        "--prefix-blocks",
        type=int,
        default=0,
        help="Dense query and key tiles at the start",
    )
    parser.add_argument(
        "--mixed",
        action="store_true",
        help="Vary the video-only budget from 8 to 192 tiles",
    )
    parser.add_argument(
        "--flush", action="store_true", help="Touch 512 MiB before each measurement"
    )
    args = parser.parse_args()
    h, n, k = args.heads, args.blocks, args.topk
    p = args.prefix_blocks
    if not 0 <= p < n or not 0 < k <= n - p or args.repeat < 2 or args.warmup < 1:
        parser.error(
            "require 0 <= prefix-blocks < blocks, 0 < topk <= blocks - prefix-blocks, repeat >= 2, warmup >= 1"
        )
    if args.mixed and n - p < 192:
        parser.error("--mixed requires at least 192 video blocks")
    flush = (
        torch.zeros(512 * 1024 * 1024, dtype=torch.int8, device="musa")
        if args.flush
        else None
    )
    torch.manual_seed(31)
    inputs = [
        torch.randn(h, n * 64, 128, dtype=torch.bfloat16, device="musa")
        for _ in range(3)
    ]
    sizes = torch.full((n,), 64, dtype=torch.int32, device="musa")
    print(torch.musa.get_device_name(), torch.__version__, args)
    for shared in (False, True):
        # Give adjacent queries identical keys in one regime and
        # independent random keys in the other. Alternate two routings.
        masks = []
        for _ in range(2):
            mask = torch.zeros(h, n, n, dtype=torch.bool, device="musa")
            scores = torch.rand(h, n - p, n - p, device="musa")
            if shared:
                scores[:, 1::2] = scores[:, : n - p - 1 : 2].clone()
            mask[:, :p] = True
            mask[:, :, :p] = True
            video = mask[:, p:, p:]
            if args.mixed:
                budgets = (8, 16, 32, 64, 128, 192)
                counts = torch.tensor(
                    [budgets[(i // 2) % len(budgets)] for i in range(n - p)],
                    device="musa",
                )
                video.copy_(scores.argsort(-1).argsort(-1) < counts[None, :, None])
            else:
                video.scatter_(-1, scores.topk(k, -1).indices, True)
            masks.append(mask)
        times = {False: [], True: []}
        for i in range(-args.warmup, args.repeat):
            runs = {}
            for pair in (False, True) if (i // 2) % 2 else (True, False):
                start, end = (torch.musa.Event(enable_timing=True) for _ in range(2))
                if flush is not None:
                    flush.add_(1)
                    torch.musa.synchronize()
                start.record()
                runs[pair] = twin_vsa(*inputs, masks[i % 2], sizes, pair_rows=pair)
                end.record()
                end.synchronize()
                if i >= 0:
                    times[pair].append(start.elapsed_time(end))
            if i in (-1, 0):
                torch.testing.assert_close(
                    runs[True].cpu(), runs[False].cpu(), atol=0.02, rtol=0.02
                )
        for pair, samples in times.items():
            print(
                f"{shared=} {pair=} ms median={statistics.median(samples):.3f} "
                f"min={min(samples):.3f} max={max(samples):.3f} samples={samples}"
            )


if __name__ == "__main__":
    main()
