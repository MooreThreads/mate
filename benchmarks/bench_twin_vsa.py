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
    args = parser.parse_args()
    h, n, k = args.heads, args.blocks, args.topk
    if not 0 < k <= n or args.repeat < 2 or args.warmup < 1:
        parser.error("require 0 < topk <= blocks, repeat >= 2, warmup >= 1")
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
            indices = torch.rand(h, n, n, device="musa").topk(k, -1).indices
            if shared:
                indices[:, 1::2] = indices[:, : n - 1 : 2]
            masks.append(mask.scatter_(-1, indices, True))
        times = {False: [], True: []}
        for i in range(-args.warmup, args.repeat):
            runs = {}
            for pair in (False, True) if i % 2 else (True, False):
                start, end = (torch.musa.Event(enable_timing=True) for _ in range(2))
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
