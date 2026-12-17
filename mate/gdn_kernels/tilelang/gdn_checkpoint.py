"""State-checkpoint addressing shared by the GDN prefill kernels.

``checkpoint_every_n_tokens=N`` follows the cuDNN frontend GDN op: every
sequence stores the recurrent state *before* its tokens ``0, N, 2N, ...``,
which is ``ceil(seq_len / N)`` rows per sequence, packed back to back in
sequence order.

The offsets come from a one-warp scan on the device rather than
``torch.cumsum``: on MUSA every ``aten::cumsum`` (int32, int64, or fp32)
queries a muDNN workspace and synchronizes the host, which leaves the GPU idle
while the rest of the call is launched.
"""

import torch
import tilelang
import tilelang.language as T

from mate.execution_context import skip_kernel_launch_if_dry_run

__all__ = [
    "checkpoint_rows",
    "checkpoint_offsets",
    "dense_checkpoint_offsets",
]


_PASS_CONFIGS = {
    tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: False,
    tilelang.PassConfigKey.TL_DISABLE_WARP_SPECIALIZED: True,
    tilelang.PassConfigKey.TL_DISABLE_THREAD_STORAGE_SYNC: True,
    tilelang.PassConfigKey.TL_ENABLE_MUSA_BURST: True,
    tilelang.PassConfigKey.TL_ENABLE_REDUCE_BURST: True,
    tilelang.PassConfigKey.TL_DISABLE_SAFE_MEMORY_ACCESS: True,
    tilelang.PassConfigKey.TL_DISABLE_INDEX_TYPE_PROMOTION: True,
    tilelang.PassConfigKey.TL_DISABLE_DATA_RACE_CHECK: True,
}


def checkpoint_rows(
    *, num_tokens: int, num_seqs: int, every_n_tokens: int, is_varlen: bool
) -> int:
    """Rows a checkpoint pool for this call must hold.

    A varlen call cannot know its row count without reading ``cu_seqlens`` on
    the host, so it uses the upper bound ``total // N + num_seqs``: every
    sequence emits at most ``len // N + 1`` rows and the surplus rows stay
    unwritten.  Fixed-length inputs are exact.
    """
    if is_varlen:
        return max(num_tokens // every_n_tokens + num_seqs, 1)
    per_seq = (num_tokens + every_n_tokens - 1) // every_n_tokens
    return num_seqs * per_seq


def dense_checkpoint_offsets(
    num_seqs: int, num_tokens: int, every_n_tokens: int, device: torch.device
) -> torch.Tensor:
    """First checkpoint row of every fixed-length sequence, without a host read."""
    per_seq = (num_tokens + every_n_tokens - 1) // every_n_tokens
    return torch.arange(0, num_seqs + 1, dtype=torch.int32, device=device) * per_seq


def _checkpoint_offsets_builder(seqlen_dtype):
    """offsets[0] = 0, offsets[b + 1] = sum_{j <= b} ceil(len_j / N): one warp scans 32 sequences per step."""
    n_cu = T.dynamic("n_cu")

    @T.prim_func
    def tilelang_gdn_checkpoint_offsets_kernel(
        cu_seqlens: T.Tensor((n_cu,), dtype=seqlen_dtype),
        offsets: T.Tensor((n_cu,), dtype=seqlen_dtype),
        every_n_tokens: T.int32,
    ):
        with T.Kernel(1, threads=32) as (_,):
            lane = T.get_thread_binding()
            # int32 accumulation: this only overflows past 2**31 checkpoint rows,
            # which would need ~68 TB of fp16 state, so it is out of reach.
            carry = T.alloc_var("int32")
            count = T.alloc_var("int32")
            peer = T.alloc_var("int32")
            carry = 0
            if lane == 0:
                offsets[0] = T.cast(0, seqlen_dtype)
            for tile in T.serial(T.ceildiv(n_cu - 1, 32)):
                seq = tile * 32 + lane
                count = 0
                if seq < n_cu - 1:
                    count = (
                        T.cast(cu_seqlens[seq + 1] - cu_seqlens[seq], "int32")
                        + every_n_tokens
                        - 1
                    ) // every_n_tokens
                for shift in T.unroll(5):
                    peer = T.shfl_up(count, 1 << shift)
                    if lane >= (1 << shift):
                        count += peer
                if seq < n_cu - 1:
                    offsets[seq + 1] = T.cast(carry + count, seqlen_dtype)
                carry += T.shfl_sync(0xFFFFFFFF, count, 31, 32)

    symbol = (
        f"tilelang_gdn_checkpoint_offsets_{str(seqlen_dtype).replace('torch.', '')}"
    )
    return tilelang_gdn_checkpoint_offsets_kernel.with_attr("global_symbol", symbol)


tilelang_gdn_checkpoint_offsets = tilelang.jit(
    pass_configs=_PASS_CONFIGS,
    compile_flags=["-O3"],
)(_checkpoint_offsets_builder)


def checkpoint_offsets(cu_seqlens: torch.Tensor, every_n_tokens: int) -> torch.Tensor:
    # First checkpoint row of every sequence: ceil(len / N) rows each, packed back
    # to back. Computed on the device, so no host read of cu_seqlens.
    #
    # The specialization is compiled before the launch guard, so a build pass still
    # warms this kernel.
    kernel = tilelang_gdn_checkpoint_offsets(cu_seqlens.dtype)
    offsets = torch.empty_like(cu_seqlens)
    if not skip_kernel_launch_if_dry_run():
        kernel(cu_seqlens, offsets, every_n_tokens)
    return offsets
