# SPDX-License-Identifier: Apache-2.0
"""Cold-cache MUSA microbenchmark for ``sage_attn_quantized_varlen`` vs BF16 FA3."""

from __future__ import annotations

import argparse

import torch

import mate
from mate.mha_interface import flash_attn_varlen_func
from mate.testing import quantize_sage_attention_tensor


def _bench_cold(fn, l2_buf: torch.Tensor, *, warmup: int = 8, iters: int = 25) -> float:
    for _ in range(warmup):
        fn()
    torch.musa.synchronize()
    starts = [torch.musa.Event(enable_timing=True) for _ in range(iters)]
    ends = [torch.musa.Event(enable_timing=True) for _ in range(iters)]
    for idx in range(iters):
        l2_buf.add_(1)
        starts[idx].record()
        fn()
        ends[idx].record()
    torch.musa.synchronize()
    times = sorted(float(s.elapsed_time(e)) for s, e in zip(starts, ends))
    return times[len(times) // 2]


def _pack_fp8_varlen(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    seqlens: tuple[int, ...],
    recipe: tuple[int, int, int, int],
):
    qqs, kks, vvs = [], [], []
    qss, kss, vss = [], [], []
    off = 0
    for s in seqlens:
        qb = q[off : off + s].unsqueeze(0)
        kb = k[off : off + s].unsqueeze(0)
        vb = v[off : off + s].unsqueeze(0)
        qq, qs = quantize_sage_attention_tensor(
            qb, operand="q", quant_recipe=recipe, quant_dtype=torch.float8_e4m3fn
        )
        kk, ks = quantize_sage_attention_tensor(
            kb, operand="k", quant_recipe=recipe, quant_dtype=torch.float8_e4m3fn
        )
        vv, vs = quantize_sage_attention_tensor(
            vb, operand="v", quant_recipe=recipe, quant_dtype=torch.float8_e4m3fn
        )
        qqs.append(qq.squeeze(0))
        kks.append(kk.squeeze(0))
        vvs.append(vv.squeeze(0))
        qss.append(qs.squeeze(0))
        kss.append(ks.squeeze(0))
        vss.append(vs.squeeze(0) if recipe == (128, 128, -1, 128) else vs)
        off += s
    return (
        torch.cat(qqs, dim=0).contiguous(),
        torch.cat(kks, dim=0).contiguous(),
        torch.cat(vvs, dim=0).contiguous(),
        torch.cat(qss, dim=0).contiguous(),
        torch.cat(kss, dim=0).contiguous(),
        torch.cat(vss, dim=0).contiguous(),
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--heads", type=int, default=3)
    parser.add_argument("--headdim", type=int, default=128)
    parser.add_argument("--iters", type=int, default=25)
    parser.add_argument("--layers", type=int, default=40)
    args = parser.parse_args()

    torch.musa.set_device(args.device)
    device = torch.device(f"musa:{args.device}")
    torch.manual_seed(42)
    l2_buf = torch.zeros((32 * 1024 * 1024,), device=device, dtype=torch.int32)
    recipe = (128, 128, -1, 128)

    for label, seqlens in [
        ("uniform_cfg_2x14808", (14808, 14808)),
        ("varlen_cfg_14825_14791", (14825, 14791)),
    ]:
        total = sum(seqlens)
        max_s = max(seqlens)
        q = torch.randn(
            total, args.heads, args.headdim, device=device, dtype=torch.bfloat16
        )
        k = torch.randn(
            total, args.heads, args.headdim, device=device, dtype=torch.bfloat16
        )
        v = torch.randn(
            total, args.heads, args.headdim, device=device, dtype=torch.bfloat16
        )
        cu = torch.tensor(
            [0] + [sum(seqlens[: i + 1]) for i in range(len(seqlens))],
            device=device,
            dtype=torch.int32,
        )
        sink_lse = torch.randn(args.heads, device=device, dtype=torch.float32)
        q_fp8, k_fp8, v_fp8, qs, ks, vs = _pack_fp8_varlen(q, k, v, seqlens, recipe)

        t_bf16 = _bench_cold(
            lambda: flash_attn_varlen_func(
                q,
                k,
                v,
                cu_seqlens_q=cu,
                cu_seqlens_k=cu,
                max_seqlen_q=max_s,
                max_seqlen_k=max_s,
                causal=False,
                return_softmax_lse=True,
                backend="mubin",
            ),
            l2_buf,
            iters=args.iters,
        )
        t_fp8_nosink = _bench_cold(
            lambda: mate.sage_attn_quantized_varlen(
                q_fp8,
                k_fp8,
                v_fp8,
                cu,
                cu,
                qs,
                ks,
                vs,
                seqlens_q=seqlens,
                seqlens_k=seqlens,
                quant_recipe=recipe,
            ),
            l2_buf,
            iters=args.iters,
        )
        t_fp8_sink = _bench_cold(
            lambda: mate.sage_attn_quantized_varlen(
                q_fp8,
                k_fp8,
                v_fp8,
                cu,
                cu,
                qs,
                ks,
                vs,
                seqlens_q=seqlens,
                seqlens_k=seqlens,
                quant_recipe=recipe,
                sink_lse=sink_lse,
            ),
            l2_buf,
            iters=args.iters,
        )
        print(
            f"[{label}] H={args.heads} D={args.headdim} | "
            f"BF16 FA3+LSE: {t_bf16:.4f} ms (x{args.layers}={t_bf16 * args.layers:.2f} ms) | "
            f"FP8 SageVarlen: {t_fp8_nosink:.4f} ms ({t_bf16 / t_fp8_nosink:.2f}x) | "
            f"FP8 SageVarlen+Sink: {t_fp8_sink:.4f} ms (x{args.layers}={t_fp8_sink * args.layers:.2f} ms, "
            f"{t_bf16 / t_fp8_sink:.2f}x)"
        )


if __name__ == "__main__":
    main()
