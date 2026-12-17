"""Pure MUSA C++ MP31 Block-Sparse Attention (BSA) public API.

Aligned with NVIDIA cuDNN BSA (`cudnn.BSA`) and FastVideo (`fastvideo-kernel`
`block_sparse_attn`) while also supporting ragged CSR routing and exact
token-level `valid_bits` for Video Sparse Attention (VSA / Direct64).

Supported configurations (Phase 1):
  - Architecture : Moore Threads MTT S5000 (MP31, TME + SQMMA + Warp Specialization)
  - Block sizes  : (64, 64), (128, 128), (128, 64)
  - Head dim     : D = 128
  - Dtypes       : torch.bfloat16, torch.float16 (FP32 accumulators & softmax)
  - Attention    : MHA and GQA (H_q % H_kv == 0), causal and non-causal
"""

from __future__ import annotations

import ctypes
import functools
import os
from typing import Optional, Tuple, Union

import torch

from mate.api_logging import mate_api

from ._toolchain import compile_mcc_shared, find_csrc_root

_BSA_EXTRA_FLAGS = (
    "-Od3",
    "-O2",
    "-mllvm",
    "-mtgpu-load-cluster-mutation=1",
    "-mllvm",
    "--num-dwords-of-load-in-mutation=64",
)


def compile_and_load(
    name: str,
    sources,
    *,
    headers=("bsa_common.muh",),
    extra_flags=(),
    use_mutlass: bool = True,
) -> ctypes.CDLL:
    csrc = find_csrc_root() / "bsa"
    src_paths = [csrc / s for s in sources]
    hdr_paths = [csrc / h for h in headers]
    so = compile_mcc_shared(
        name,
        src_paths,
        headers=hdr_paths,
        include_dirs=[csrc],
        extra_flags=(*_BSA_EXTRA_FLAGS, *extra_flags),
        cache_subdir="bsa",
        use_mutlass=use_mutlass,
    )
    return ctypes.CDLL(str(so))


@functools.lru_cache(maxsize=1)
def _get_meta_lib() -> ctypes.CDLL:
    return compile_and_load(
        "bsa_meta_mp31", ["bsa_meta.mu"], headers=(), use_mutlass=False
    )


@functools.lru_cache(maxsize=1)
def _get_fwd_lib() -> ctypes.CDLL:
    lib = compile_and_load(
        "bsa_fwd_mp31",
        ["bsa_fwd_mp31.mu"],
        headers=("bsa_common.muh",),
        use_mutlass=True,
    )
    vp, i32, f32 = ctypes.c_void_p, ctypes.c_int32, ctypes.c_float
    lib.bsa_fwd_mp31_launch.argtypes = (
        [vp] * 6 + [vp, vp, vp, i32, vp, vp, vp] + [i32] * 7 + [f32, i32, i32, vp]
    )
    lib.bsa_fwd_mp31_launch.restype = i32
    return lib


@functools.lru_cache(maxsize=1)
def _get_bwd_lib() -> ctypes.CDLL:
    lib = compile_and_load(
        "bsa_bwd_mp31",
        ["bsa_bwd_mp31.mu"],
        headers=("bsa_common.muh", "bsa_bwd_128x64.muh", "bsa_bwd_128x64_qouter.muh"),
        extra_flags=("-O3",),
        use_mutlass=True,
    )
    vp, i32, f32 = ctypes.c_void_p, ctypes.c_int32, ctypes.c_float
    lib.bsa_bwd_mp31_launch.argtypes = (
        [vp] * 11
        + [vp, vp, vp, i32, vp, vp, vp, i32, vp, vp, vp, vp]
        + [i32] * 7
        + [f32, i32, i32, vp]
    )
    lib.bsa_bwd_mp31_launch.restype = i32
    return lib


def _stream_ptr() -> ctypes.c_void_p:
    return ctypes.c_void_p(torch.musa.current_stream().musa_stream)


def _ptr(t: Optional[torch.Tensor]) -> ctypes.c_void_p:
    return ctypes.c_void_p(0 if t is None else t.data_ptr())


def _dtype_id(dt: torch.dtype) -> int:
    if dt is torch.bfloat16:
        return 0
    if dt is torch.float16:
        return 1
    raise TypeError(f"bsa_mp31 supports torch.bfloat16 and torch.float16, got {dt}")


def _parse_block_size(block_size: Union[int, Tuple[int, int]]) -> Tuple[int, int]:
    if isinstance(block_size, int):
        bm, bn = block_size, block_size
    else:
        bm, bn = int(block_size[0]), int(block_size[1])
    if (bm, bn) not in ((64, 64), (128, 128), (128, 64)):
        raise ValueError(
            f"Unsupported block_size={(bm, bn)}; supported: (64,64), (128,128), (128,64)"
        )
    return bm, bn


@torch.no_grad()
def pack_valid_bits(valid: torch.Tensor) -> torch.Tensor:
    """Pack boolean token validity `[B, S]` (or `[B, N, T]`) into `int32[B, ceil(S/64), 2]` bitmask."""
    if valid.ndim == 3:
        B, N, T = valid.shape
        valid_2d = valid.reshape(B, N * T)
    elif valid.ndim == 2:
        B = valid.shape[0]
        valid_2d = valid
    else:
        raise ValueError(
            f"valid must have shape [B, S] or [B, N, T], got {tuple(valid.shape)}"
        )
    S = valid_2d.shape[1]
    v_u8 = valid_2d.to(torch.uint8).contiguous()
    num_sub64 = (S + 63) // 64
    bits = torch.empty((B, num_sub64, 2), device=valid.device, dtype=torch.int32)
    rc = _get_meta_lib().bsa_pack_valid_bits(
        _ptr(v_u8), _ptr(bits), ctypes.c_int32(B), ctypes.c_int32(S), _stream_ptr()
    )
    if rc != 0:
        raise RuntimeError(f"bsa_pack_valid_bits failed: musaError={rc}")
    return bits


@torch.no_grad()
def block_sizes_to_valid_bits(
    block_sizes: torch.Tensor, batch_size: int, block_size: int
) -> torch.Tensor:
    """Convert cuDNN/FastVideo `block_sizes` (`[N_blk]` or `[B, N_blk]` int32) into 64-token valid bitmasks."""
    bs = block_sizes.to(torch.int32).contiguous()
    if bs.ndim == 1:
        N_blk = bs.shape[0]
        bcast = 1
    elif bs.ndim == 2:
        assert bs.shape[0] == batch_size
        N_blk = bs.shape[1]
        bcast = 0
    else:
        raise ValueError(
            f"block_sizes must be 1D [N_blk] or 2D [B, N_blk], got {tuple(bs.shape)}"
        )
    num_sub64 = N_blk * (block_size // 64)
    bits = torch.empty((batch_size, num_sub64, 2), device=bs.device, dtype=torch.int32)
    rc = _get_meta_lib().bsa_block_sizes_to_bits(
        _ptr(bs),
        _ptr(bits),
        ctypes.c_int32(batch_size),
        ctypes.c_int32(N_blk),
        ctypes.c_int32(block_size),
        ctypes.c_int32(bcast),
        _stream_ptr(),
    )
    if rc != 0:
        raise RuntimeError(f"bsa_block_sizes_to_bits failed: musaError={rc}")
    return bits


@torch.no_grad()
def build_csr_csc_from_mask(
    block_mask: torch.Tensor,
    *,
    need_csc: bool = True,
    sort_work_order: bool = True,
    sort_kv_work_order: bool = False,
    block_types: Optional[torch.Tensor] = None,
    kv_valid_bits: Optional[torch.Tensor] = None,
):
    """Build CSR (`q2k`), CSC (`k2q`), and descending load-balanced work orders from bool `[B, H, N_q, N_kv]`."""
    B, H, N_q, N_kv = block_mask.shape
    BH = B * H
    dev = block_mask.device
    sel_u8 = block_mask.to(torch.uint8).contiguous()

    q_cnt = torch.empty(BH * N_q, device=dev, dtype=torch.int32)
    k_cnt = torch.empty(BH * N_kv, device=dev, dtype=torch.int32)
    q_indptr = torch.empty(BH * N_q + 1, device=dev, dtype=torch.int32)
    k_indptr = torch.empty(BH * N_kv + 1, device=dev, dtype=torch.int32)
    q_ord = (
        torch.empty(BH * N_q, device=dev, dtype=torch.int32)
        if sort_work_order
        else None
    )
    k_ord = (
        torch.empty(BH * N_kv, device=dev, dtype=torch.int32)
        if (sort_kv_work_order and need_csc)
        else None
    )
    scratch_len = max(
        4096 + 2 * BH + 16, 2 * ((max(BH * N_q, BH * N_kv) + 511) // 512) + 4
    )
    scratch = torch.empty(scratch_len, device=dev, dtype=torch.int32)

    meta = _get_meta_lib()
    stream = _stream_ptr()
    bt_i8 = block_types.to(torch.int8).contiguous() if block_types is not None else None
    if bt_i8 is not None:
        rc = meta.bsa_mask_count_and_scan_bt(
            _ptr(sel_u8),
            _ptr(bt_i8),
            _ptr(q_cnt),
            _ptr(k_cnt),
            _ptr(q_indptr),
            _ptr(k_indptr),
            _ptr(q_ord),
            _ptr(k_ord),
            _ptr(scratch),
            ctypes.c_int32(BH),
            ctypes.c_int32(H),
            ctypes.c_int32(N_q),
            ctypes.c_int32(N_kv),
            stream,
        )
    else:
        rc = meta.bsa_mask_count_and_scan(
            _ptr(sel_u8),
            _ptr(q_cnt),
            _ptr(k_cnt),
            _ptr(q_indptr),
            _ptr(k_indptr),
            _ptr(q_ord),
            _ptr(k_ord),
            _ptr(scratch),
            ctypes.c_int32(BH),
            ctypes.c_int32(N_q),
            ctypes.c_int32(N_kv),
            stream,
        )
    if rc != 0:
        raise RuntimeError(f"bsa_mask_count_and_scan failed: musaError={rc}")

    nnz = int(q_indptr[-1].item())
    q_indices = torch.empty(max(1, nnz), device=dev, dtype=torch.int32)
    k_indices = (
        torch.empty(max(1, nnz), device=dev, dtype=torch.int32) if need_csc else None
    )
    if nnz > 0:
        if bt_i8 is not None or kv_valid_bits is not None:
            kv_vb = kv_valid_bits.contiguous() if kv_valid_bits is not None else None
            rc = meta.bsa_mask_fill_csr_csc_bt_vb(
                _ptr(sel_u8),
                _ptr(bt_i8),
                _ptr(kv_vb),
                _ptr(q_indptr),
                _ptr(q_indices),
                _ptr(k_indptr),
                _ptr(k_indices),
                ctypes.c_int32(BH),
                ctypes.c_int32(H),
                ctypes.c_int32(N_q),
                ctypes.c_int32(N_kv),
                stream,
            )
        else:
            rc = meta.bsa_mask_fill_csr_csc(
                _ptr(sel_u8),
                _ptr(q_indptr),
                _ptr(q_indices),
                _ptr(k_indptr),
                _ptr(k_indices),
                ctypes.c_int32(BH),
                ctypes.c_int32(N_q),
                ctypes.c_int32(N_kv),
                stream,
            )
        if rc != 0:
            raise RuntimeError(f"bsa_mask_fill_csr_csc failed: musaError={rc}")

    return q_indptr, q_indices, k_indptr, k_indices, q_ord, k_ord


@torch.no_grad()
def build_k2q_from_q2k(
    q2k_indices: torch.Tensor,
    N_q: int,
    N_kv: int,
    BH: int,
    *,
    q2k_indptr: Optional[torch.Tensor] = None,
    q2k_num: Optional[torch.Tensor] = None,
    max_sel: int = 0,
    sort_work_order: bool = True,
):
    """Transpose forward `q2k` (dense table or CSR) into reverse `k2q` CSR + descending `kv_work_order`."""
    dev = q2k_indices.device
    k_cnt = torch.empty(BH * N_kv, device=dev, dtype=torch.int32)
    k_indptr = torch.empty(BH * N_kv + 1, device=dev, dtype=torch.int32)
    k_ord = (
        torch.empty(BH * N_kv, device=dev, dtype=torch.int32)
        if sort_work_order
        else None
    )
    scratch_len = max(4096 + 2 * BH + 16, 2 * ((BH * N_kv + 511) // 512) + 4)
    scratch = torch.empty(scratch_len, device=dev, dtype=torch.int32)

    meta = _get_meta_lib()
    stream = _stream_ptr()
    rc = meta.bsa_q2k_to_k2q_count_and_scan(
        _ptr(q2k_indices),
        _ptr(q2k_indptr),
        _ptr(q2k_num),
        ctypes.c_int32(max_sel),
        _ptr(k_cnt),
        _ptr(k_indptr),
        _ptr(k_ord),
        _ptr(scratch),
        ctypes.c_int32(BH),
        ctypes.c_int32(N_q),
        ctypes.c_int32(N_kv),
        stream,
    )
    if rc != 0:
        raise RuntimeError(f"bsa_q2k_to_k2q_count_and_scan failed: musaError={rc}")

    nnz = int(k_indptr[-1].item())
    k_indices = torch.empty(max(1, nnz), device=dev, dtype=torch.int32)
    if nnz > 0:
        cursors = torch.empty(BH * N_kv, device=dev, dtype=torch.int32)
        rc = meta.bsa_q2k_to_k2q_fill(
            _ptr(q2k_indices),
            _ptr(q2k_indptr),
            _ptr(q2k_num),
            ctypes.c_int32(max_sel),
            _ptr(k_indptr),
            _ptr(cursors),
            _ptr(k_indices),
            ctypes.c_int32(BH),
            ctypes.c_int32(N_q),
            ctypes.c_int32(N_kv),
            stream,
        )
        if rc != 0:
            raise RuntimeError(f"bsa_q2k_to_k2q_fill failed: musaError={rc}")
    return k_indptr, k_indices, k_ord


class _BlockSparseAttentionMP31Fn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        q2k_indices: torch.Tensor,
        q2k_indptr: Optional[torch.Tensor],
        q2k_num: Optional[torch.Tensor],
        k2q_indices: Optional[torch.Tensor],
        k2q_indptr: Optional[torch.Tensor],
        k2q_num: Optional[torch.Tensor],
        q_work_order: Optional[torch.Tensor],
        kv_work_order: Optional[torch.Tensor],
        q_valid_bits: Optional[torch.Tensor],
        kv_valid_bits: Optional[torch.Tensor],
        q2k_max_sel: int,
        k2q_max_sel: int,
        block_m: int,
        block_n: int,
        softmax_scale: float,
        causal: bool,
        want_lse_log2: bool,
    ):
        B, H_q, S_q, D = q.shape
        _, H_kv, S_kv, _ = k.shape
        dtype_id = _dtype_id(q.dtype)
        q_c = q.contiguous()
        k_c = k.contiguous()
        v_c = v.contiguous()

        out = torch.empty_like(q_c)
        lse = torch.empty((B, H_q, S_q), device=q.device, dtype=torch.float32)
        lse_log2 = (
            torch.empty((B, H_q, S_q), device=q.device, dtype=torch.float32)
            if want_lse_log2
            else None
        )

        rc = _get_fwd_lib().bsa_fwd_mp31_launch(
            _ptr(q_c),
            _ptr(k_c),
            _ptr(v_c),
            _ptr(out),
            _ptr(lse),
            _ptr(lse_log2),
            _ptr(q2k_indices),
            _ptr(q2k_indptr),
            _ptr(q2k_num),
            ctypes.c_int32(q2k_max_sel),
            _ptr(q_work_order),
            _ptr(q_valid_bits),
            _ptr(kv_valid_bits),
            ctypes.c_int32(B),
            ctypes.c_int32(H_q),
            ctypes.c_int32(H_kv),
            ctypes.c_int32(S_q),
            ctypes.c_int32(S_kv),
            ctypes.c_int32(block_m),
            ctypes.c_int32(block_n),
            ctypes.c_float(softmax_scale),
            ctypes.c_int32(1 if causal else 0),
            ctypes.c_int32(dtype_id),
            _stream_ptr(),
        )
        if rc != 0:
            raise RuntimeError(f"bsa_fwd_mp31_launch failed: error={rc}")

        ctx.save_for_backward(
            q_c,
            k_c,
            v_c,
            out,
            lse,
            q2k_indices,
            q2k_indptr,
            q2k_num,
            k2q_indices,
            k2q_indptr,
            k2q_num,
            q_work_order,
            kv_work_order,
            q_valid_bits,
            kv_valid_bits,
        )
        ctx.meta = (
            q2k_max_sel,
            k2q_max_sel,
            block_m,
            block_n,
            softmax_scale,
            causal,
            dtype_id,
        )
        ctx.mark_non_differentiable(lse)
        if lse_log2 is not None:
            ctx.mark_non_differentiable(lse_log2)
            return out, lse, lse_log2
        return out, lse

    @staticmethod
    def backward(ctx, dout, *unused_grads):
        (
            q_c,
            k_c,
            v_c,
            out,
            lse,
            q2k_indices,
            q2k_indptr,
            q2k_num,
            k2q_indices,
            k2q_indptr,
            k2q_num,
            q_work_order,
            kv_work_order,
            q_valid_bits,
            kv_valid_bits,
        ) = ctx.saved_tensors
        q2k_max_sel, k2q_max_sel, block_m, block_n, softmax_scale, causal, dtype_id = (
            ctx.meta
        )
        B, H_q, S_q, D = q_c.shape
        _, H_kv, S_kv, _ = k_c.shape
        N_q = (S_q + block_m - 1) // block_m
        N_kv = (S_kv + block_n - 1) // block_n

        # Auto-derive k2q CSR only when KV-Outer is used (block_m == 64 or forced sub64);
        # native (128, 64) / (128, 128) Q-Outer consumes q2k directly with zero transpose!
        if k2q_indices is None and (
            block_m == 64 or os.environ.get("BSA_MP31_BWD_FORCE_SUB64") == "1"
        ):
            k2q_indptr, k2q_indices, kv_work_order = build_k2q_from_q2k(
                q2k_indices,
                N_q,
                N_kv,
                B * H_q,
                q2k_indptr=q2k_indptr,
                q2k_num=q2k_num,
                max_sel=q2k_max_sel,
                sort_work_order=False,
            )
            k2q_num = None
            k2q_max_sel = 0

        dout_c = dout.to(q_c.dtype).contiguous()
        dq = torch.empty_like(q_c)
        dk = torch.empty_like(k_c)
        dv = torch.empty_like(v_c)

        rc = _get_bwd_lib().bsa_bwd_mp31_launch(
            _ptr(q_c),
            _ptr(k_c),
            _ptr(v_c),
            _ptr(out),
            _ptr(dout_c),
            _ptr(lse),
            ctypes.c_void_p(0),
            _ptr(dq),
            _ptr(dk),
            _ptr(dv),
            ctypes.c_void_p(0),
            _ptr(q2k_indices),
            _ptr(q2k_indptr),
            _ptr(q2k_num),
            ctypes.c_int32(q2k_max_sel),
            _ptr(k2q_indices),
            _ptr(k2q_indptr),
            _ptr(k2q_num),
            ctypes.c_int32(k2q_max_sel),
            _ptr(kv_work_order),
            _ptr(q_work_order),
            _ptr(q_valid_bits),
            _ptr(kv_valid_bits),
            ctypes.c_int32(B),
            ctypes.c_int32(H_q),
            ctypes.c_int32(H_kv),
            ctypes.c_int32(S_q),
            ctypes.c_int32(S_kv),
            ctypes.c_int32(block_m),
            ctypes.c_int32(block_n),
            ctypes.c_float(softmax_scale),
            ctypes.c_int32(1 if causal else 0),
            ctypes.c_int32(dtype_id),
            _stream_ptr(),
        )
        if rc != 0:
            raise RuntimeError(f"bsa_bwd_mp31_launch failed: error={rc}")

        return (dq, dk, dv) + (None,) * 17


@mate_api
def block_sparse_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    q2k_block_index: Optional[torch.Tensor] = None,
    q2k_block_num: Optional[torch.Tensor] = None,
    *,
    k2q_block_index: Optional[torch.Tensor] = None,
    k2q_block_num: Optional[torch.Tensor] = None,
    q2k_indptr: Optional[torch.Tensor] = None,
    q2k_indices: Optional[torch.Tensor] = None,
    k2q_indptr: Optional[torch.Tensor] = None,
    k2q_indices: Optional[torch.Tensor] = None,
    block_mask: Optional[torch.Tensor] = None,
    block_size: Union[int, Tuple[int, int]] = 64,
    block_sizes: Optional[torch.Tensor] = None,
    variable_block_sizes: Optional[torch.Tensor] = None,
    q_block_sizes: Optional[torch.Tensor] = None,
    q_valid_bits: Optional[torch.Tensor] = None,
    kv_valid_bits: Optional[torch.Tensor] = None,
    q_work_order: Optional[torch.Tensor] = None,
    kv_work_order: Optional[torch.Tensor] = None,
    causal: bool = False,
    softmax_scale: Optional[float] = None,
    return_lse: bool = False,
    return_lse_log2: bool = False,
):
    """MP31 Block-Sparse Attention (compatible with NVIDIA cuDNN BSA & FastVideo `block_sparse_attn`).

    Args:
        q: `[B, H_q, S_q, 128]` (or 5D `[B, H_q, N_q, block_m, 128]`), BF16 or FP16.
        k: `[B, H_kv, S_kv, 128]` (or 5D `[B, H_kv, N_kv, block_n, 128]`), same dtype as `q`.
        v: Same shape & dtype as `k`.
        q2k_block_index: Dense FastVideo/cuDNN routing table `[B, H_q, N_q, max_sel]` (int32).
        q2k_block_num: Optional active count per Q block `[B, H_q, N_q]` (int32).
        k2q_block_index: Optional reverse routing table `[B, H_q, N_kv, max_q]` (int32) for backward.
        k2q_block_num: Optional active count per KV block `[B, H_q, N_kv]` (int32) for backward.
        q2k_indptr / q2k_indices: Ragged CSR forward routing alternative to `q2k_block_index`.
        k2q_indptr / k2q_indices: Ragged CSR reverse routing alternative to `k2q_block_index`.
        block_mask: Boolean block mask `[B, H_q, N_q, N_kv]` alternative (builds CSR+CSC automatically).
        block_size: `64`, `128`, or `(block_m, block_n)` in `{(64,64), (128,128), (128,64)}`.
        block_sizes / variable_block_sizes: cuDNN/FastVideo prefix valid token count per KV block (`[N_kv]` or `[B, N_kv]`).
        q_block_sizes: Optional prefix valid token count per Q block (`[N_q]` or `[B, N_q]`).
        q_valid_bits / kv_valid_bits: Optional exact bitmasks `int32[B, ceil(S/64), 2]` (Direct64 VSA).
        causal: Apply token-level causal mask `kv_pos <= q_pos`.
        softmax_scale: Defaults to `1 / sqrt(128)`.
        return_lse: If True, return `(out, lse)` where `lse` is natural-log FP32 `[B, H_q, S_q]`.
        return_lse_log2: If True, return `(out, lse_log2)`.
    """
    bm, bn = _parse_block_size(block_size)
    is_5d = q.ndim == 5
    orig_q_shape = q.shape
    if is_5d:
        B, H_q, N_q_in, T_q, D = q.shape
        assert T_q == bm, f"5D Q block dim {T_q} != block_m {bm}"
        q = q.reshape(B, H_q, N_q_in * T_q, D)
        k = k.reshape(k.shape[0], k.shape[1], k.shape[2] * k.shape[3], k.shape[4])
        v = v.reshape(v.shape[0], v.shape[1], v.shape[2] * v.shape[3], v.shape[4])
    B, H_q, S_q, D = q.shape
    _, H_kv, S_kv, Dk = k.shape
    if D != 128 or Dk != 128 or v.shape != k.shape:
        raise ValueError(
            f"Expected D=128 and matching K/V shapes; got Q={tuple(q.shape)}, K={tuple(k.shape)}, V={tuple(v.shape)}"
        )
    if H_q % H_kv != 0:
        raise ValueError(f"H_q ({H_q}) must be divisible by H_kv ({H_kv})")

    if softmax_scale is None:
        softmax_scale = D**-0.5

    # Convert block_sizes / variable_block_sizes to kv_valid_bits if provided
    kv_bs = block_sizes if block_sizes is not None else variable_block_sizes
    if kv_bs is not None and kv_valid_bits is None:
        kv_valid_bits = block_sizes_to_valid_bits(kv_bs, B, bn)[
            :, : ((S_kv + 63) // 64), :
        ].contiguous()
    if q_block_sizes is not None and q_valid_bits is None:
        q_valid_bits = block_sizes_to_valid_bits(q_block_sizes, B, bm)[
            :, : ((S_q + 63) // 64), :
        ].contiguous()

    q2k_max_sel = 0
    k2q_max_sel = 0
    q2k_num = None
    k2q_num = None
    need_grad = torch.is_grad_enabled() and (
        q.requires_grad or k.requires_grad or v.requires_grad
    )

    if block_mask is not None:
        need_csc_eff = need_grad and (
            bm == 64 or os.environ.get("BSA_MP31_BWD_FORCE_SUB64") == "1"
        )
        (
            q2k_indptr,
            q2k_indices,
            k2q_indptr,
            k2q_indices,
            q_work_order,
            kv_work_order,
        ) = build_csr_csc_from_mask(
            block_mask, need_csc=need_csc_eff, sort_work_order=True
        )
        q2k_num = None
        k2q_num = None
    elif q2k_indptr is not None and q2k_indices is not None:
        q2k_indptr = q2k_indptr.to(torch.int32).contiguous()
        q2k_indices = q2k_indices.to(torch.int32).contiguous()
        q2k_num = None
        if k2q_indptr is not None and k2q_indices is not None:
            k2q_indptr = k2q_indptr.to(torch.int32).contiguous()
            k2q_indices = k2q_indices.to(torch.int32).contiguous()
            k2q_num = None
    elif q2k_block_index is not None:
        q2k_indices = q2k_block_index.to(torch.int32).contiguous()
        q2k_max_sel = int(q2k_indices.shape[-1])
        q2k_indptr = None
        q2k_num = (
            q2k_block_num.to(torch.int32).contiguous()
            if q2k_block_num is not None
            else None
        )
        if k2q_block_index is not None:
            k2q_indices = k2q_block_index.to(torch.int32).contiguous()
            k2q_max_sel = int(k2q_indices.shape[-1])
            k2q_indptr = None
            k2q_num = (
                k2q_block_num.to(torch.int32).contiguous()
                if k2q_block_num is not None
                else None
            )
    else:
        raise ValueError(
            "Provide one of: q2k_block_index, (q2k_indptr, q2k_indices), or block_mask"
        )

    res = _BlockSparseAttentionMP31Fn.apply(
        q,
        k,
        v,
        q2k_indices,
        q2k_indptr,
        q2k_num,
        k2q_indices,
        k2q_indptr,
        k2q_num,
        q_work_order,
        kv_work_order,
        q_valid_bits,
        kv_valid_bits,
        q2k_max_sel,
        k2q_max_sel,
        bm,
        bn,
        float(softmax_scale),
        bool(causal),
        bool(return_lse_log2),
    )

    if return_lse_log2:
        out, lse, lse_log2 = res
        if is_5d:
            out = out.reshape(orig_q_shape)
            lse_log2 = lse_log2.reshape(orig_q_shape[:-1])
        return out, lse_log2

    out, lse = res
    if is_5d:
        out = out.reshape(orig_q_shape)
        lse = lse.reshape(orig_q_shape[:-1])
    if return_lse:
        return out, lse
    return out


# cuDNN-style callable alias: `from bsa_mp31 import BSA`
BSA = block_sparse_attention


@mate_api
def fine_attention_bsa_mp31(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    valid: torch.Tensor,
    block_types: torch.Tensor,
    selected: torch.Tensor,
    *,
    return_lse_log2: bool = False,
):
    """Drop-in pure MUSA C++ replacement for Direct64 `fine_attention_mp31_tilelang`."""
    need_grad = torch.is_grad_enabled() and (
        q.requires_grad or k.requires_grad or v.requires_grad
    )
    bits = pack_valid_bits(valid)
    q_ind, q_idx, k_ind, k_idx, q_wo, k_wo = build_csr_csc_from_mask(
        selected.detach(),
        need_csc=need_grad,
        sort_work_order=True,
        block_types=block_types,
        kv_valid_bits=bits,
    )
    return block_sparse_attention(
        q,
        k,
        v,
        q2k_indptr=q_ind,
        q2k_indices=q_idx,
        k2q_indptr=k_ind,
        k2q_indices=k_idx,
        q_work_order=q_wo,
        kv_work_order=k_wo,
        block_size=64,
        q_valid_bits=bits,
        kv_valid_bits=bits,
        causal=False,
        softmax_scale=128**-0.5,
        return_lse_log2=return_lse_log2,
    )
