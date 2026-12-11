"""Pure MUSA C++ FlashAttention Backward (head_dim=128) for MTT S5000 (MP31).

Implements the V4.38 decoupled async WS2 (`DO32`/`Q32`) TME + SQMMA pipeline for
packed varlen and fixed-length BF16/FP16 MHA & GQA backward (`head_dim = 128`).
"""

from __future__ import annotations

import ctypes
import functools
import math
from typing import Dict, Optional, Tuple

import torch

from mate.api_logging import mate_api

from ._toolchain import compile_mcc_shared, find_csrc_root

# Verified K7_mega single-wave Max-ILP backend flags for 192 KiB SMEM FA128 Bwd
_FA128_MCC_FLAGS = (
    "-O3",
    "-mllvm",
    "--mtgpu-alloc-shared-memory-from-zero",
    "-mllvm",
    "--mtgpu-enable-max-ilp-scheduling-strategy",
    "-mllvm",
    "--mtgpu-control-flow-mode=0",
    "-mllvm",
    "--mtgpu-combine-fop-instr",
    "-mllvm",
    "--mtgpu-enable-load-hidden",
    "-mllvm",
    "--mtgpu-enable-int-hidden",
    "-mllvm",
    "--mtgpu-enable-lsu-imm-offset",
    "-mllvm",
    "--mtgpu-use-sl",
    "-mllvm",
    "--mtgpu-sqmma-sl-opt",
)

_WORKSPACES: Dict[int, Tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}


@functools.lru_cache(maxsize=1)
def _get_lib() -> ctypes.CDLL:
    csrc_dir = find_csrc_root() / "fa128_bwd"
    so = compile_mcc_shared(
        "mp31_fa128_bwd_v4_38",
        [csrc_dir / "fa128_bwd_v4_38.mu"],
        include_dirs=[csrc_dir],
        extra_flags=_FA128_MCC_FLAGS,
        cache_subdir="fa128_bwd",
        use_mutlass=True,
    )
    lib = ctypes.CDLL(str(so))
    lib.fa128_bwd_v1_launch.argtypes = [
        ctypes.c_void_p,  # q
        ctypes.c_void_p,  # k
        ctypes.c_void_p,  # v
        ctypes.c_void_p,  # out
        ctypes.c_void_p,  # dout
        ctypes.c_void_p,  # lse
        ctypes.c_void_p,  # cu_seqlens_q
        ctypes.c_void_p,  # cu_seqlens_k
        ctypes.c_void_p,  # dq_out
        ctypes.c_void_p,  # dk_out
        ctypes.c_void_p,  # dv_out
        ctypes.c_void_p,  # dq_accum
        ctypes.c_void_p,  # ld_buf
        ctypes.c_void_p,  # work_buf
        ctypes.c_int64,  # total_q
        ctypes.c_int64,  # total_k
        ctypes.c_int32,  # batch
        ctypes.c_int32,  # H
        ctypes.c_int32,  # H_k
        ctypes.c_int32,  # max_seqlen_q
        ctypes.c_int32,  # max_seqlen_k
        ctypes.c_float,  # sm_scale
        ctypes.c_int32,  # causal
        ctypes.c_void_p,  # stream
    ]
    lib.fa128_bwd_v1_launch.restype = ctypes.c_int
    return lib


def warmup_fa128_bwd() -> None:
    """Pre-compile and cache the MP31 FlashAttention backward (`head_dim=128`) kernel."""
    _get_lib()


def _get_workspaces(
    total_q: int, total_k: int, batch: int, num_heads: int, device: torch.device
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    dev_idx = device.index if device.index is not None else 0
    need_dq = max(1, total_q * num_heads * 128)
    need_ld = max(16, total_q * num_heads * 2)
    need_work = max(64, ((total_k // 128) + batch + 4) * num_heads * 4 + 16)
    cur = _WORKSPACES.get(dev_idx)
    if (
        cur is None
        or cur[0].numel() < need_dq
        or cur[1].numel() < need_ld
        or cur[2].numel() < need_work
    ):
        dq_accum = torch.empty(need_dq, dtype=torch.float32, device=device)
        ld_buf = torch.empty(need_ld, dtype=torch.float32, device=device)
        work_buf = torch.empty(need_work, dtype=torch.int32, device=device)
        cur = (dq_accum, ld_buf, work_buf)
        _WORKSPACES[dev_idx] = cur
    return cur


@mate_api
def flash_attn_varlen_bwd_d128(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    out: torch.Tensor,
    dout: torch.Tensor,
    softmax_lse: torch.Tensor,
    cu_seqlens_q: torch.Tensor,
    cu_seqlens_k: torch.Tensor,
    max_seqlen_q: int,
    max_seqlen_k: int,
    softmax_scale: Optional[float] = None,
    causal: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Packed varlen FlashAttention backward for ``head_dim = 128`` on MP31.

    Shapes:
      - ``q, out, dout``: ``[total_q, H_q, 128]`` (contiguous BF16)
      - ``k, v``: ``[total_k, H_kv, 128]`` (contiguous BF16, ``H_q % H_kv == 0``)
      - ``softmax_lse``: ``[H_q, total_q]`` (contiguous FP32)
      - ``cu_seqlens_q, cu_seqlens_k``: ``[batch + 1]`` (contiguous int32)
    """
    q = q.contiguous()
    k = k.contiguous()
    v = v.contiguous()
    out = out.contiguous()
    dout = dout.contiguous()
    softmax_lse = softmax_lse.contiguous()
    cu_seqlens_q = cu_seqlens_q.to(dtype=torch.int32).contiguous()
    cu_seqlens_k = cu_seqlens_k.to(dtype=torch.int32).contiguous()

    total_q, H, D = int(q.shape[0]), int(q.shape[1]), int(q.shape[2])
    total_k, H_k = int(k.shape[0]), int(k.shape[1])
    if D != 128:
        raise ValueError(f"Expected head_dim=128, got {D}")
    if H % H_k != 0:
        raise ValueError(f"H_q ({H}) must be divisible by H_kv ({H_k})")
    batch = int(cu_seqlens_q.numel()) - 1
    if softmax_scale is None:
        softmax_scale = 1.0 / math.sqrt(128.0)

    dq = torch.empty_like(q)
    dk = torch.empty_like(k)
    dv = torch.empty_like(v)
    if total_q == 0 or total_k == 0 or batch <= 0:
        if total_q > 0:
            dq.zero_()
        if total_k > 0:
            dk.zero_()
            dv.zero_()
        return dq, dk, dv

    dq_accum, ld_buf, work_buf = _get_workspaces(total_q, total_k, batch, H, q.device)
    stream = torch.musa.current_stream(q.device).musa_stream
    rc = _get_lib().fa128_bwd_v1_launch(
        q.data_ptr(),
        k.data_ptr(),
        v.data_ptr(),
        out.data_ptr(),
        dout.data_ptr(),
        softmax_lse.data_ptr(),
        cu_seqlens_q.data_ptr(),
        cu_seqlens_k.data_ptr(),
        dq.data_ptr(),
        dk.data_ptr(),
        dv.data_ptr(),
        dq_accum.data_ptr(),
        ld_buf.data_ptr(),
        work_buf.data_ptr(),
        total_q,
        total_k,
        batch,
        H,
        H_k,
        int(max_seqlen_q),
        int(max_seqlen_k),
        float(softmax_scale),
        1 if causal else 0,
        ctypes.c_void_p(int(stream)),
    )
    if rc != 0:
        raise RuntimeError(f"fa128_bwd_v1_launch failed with musaError={rc}")
    return dq, dk, dv


@mate_api
def flash_attn_bwd_d128(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    out: torch.Tensor,
    dout: torch.Tensor,
    softmax_lse: torch.Tensor,
    *,
    softmax_scale: Optional[float] = None,
    causal: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Fixed-length BSHD FlashAttention backward for ``head_dim = 128`` on MP31.

    Shapes:
      - ``q, out, dout``: ``[B, S_q, H_q, 128]``
      - ``k, v``: ``[B, S_k, H_kv, 128]``
      - ``softmax_lse``: ``[B, H_q, S_q]`` (FP32)
    """
    B, S_q, H_q, D = q.shape
    _, S_k, H_kv, _ = k.shape
    cu_q = torch.arange(0, (B + 1) * S_q, S_q, dtype=torch.int32, device=q.device)
    cu_k = torch.arange(0, (B + 1) * S_k, S_k, dtype=torch.int32, device=q.device)
    lse_pack = softmax_lse.transpose(0, 1).contiguous().view(H_q, B * S_q)
    dq, dk, dv = flash_attn_varlen_bwd_d128(
        q.reshape(B * S_q, H_q, D),
        k.reshape(B * S_k, H_kv, D),
        v.reshape(B * S_k, H_kv, D),
        out.reshape(B * S_q, H_q, D),
        dout.reshape(B * S_q, H_q, D),
        lse_pack,
        cu_q,
        cu_k,
        S_q,
        S_k,
        softmax_scale=softmax_scale,
        causal=causal,
    )
    return (
        dq.view(B, S_q, H_q, D),
        dk.view(B, S_k, H_kv, D),
        dv.view(B, S_k, H_kv, D),
    )


__all__ = [
    "flash_attn_bwd_d128",
    "flash_attn_varlen_bwd_d128",
    "warmup_fa128_bwd",
]
