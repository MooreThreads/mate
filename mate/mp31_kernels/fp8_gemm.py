"""Pure MUSA C++ & LLVM IR Blockwise FP8 GEMM kernels for MTT S5000 (MP31).

Supports both Blockwise FP8 GEMM granularities used in FP8 training and inference:
  - Mode A ``(1, 128, 128)`` (:func:`gemm_fp8_blockwise_1x128x128`):
    Forward (``NT``) and native ``dX`` (``NN``, eliminating offline weight transpose),
    with in-kernel ``alpha``/``beta``, BF16 & FP32 outputs, and scale-underflow safety
    down to ``1e-18``.
  - Mode B ``(1, 1, 128)`` (:func:`gemm_fp8_wgrad_1x1x128`):
    1D x 1D Wgrad ``dW`` (native ``TN`` and ``NT``), FP32 ``+=`` (``beta=1.0``),
    FP32 overwrite (``beta=0.0``), BF16 RNE output, and unaligned fallback.

All 26 kernels are compiled from source via the MP31 LLVM IR backend with strict
``0 B`` register spill and ``0 B`` static SMEM gates.
"""

from __future__ import annotations

import ctypes
import functools
from typing import Optional

import torch

from mate.api_logging import mate_api

from ._toolchain import build_llvm_single_tu, find_csrc_root

_OPT_LITE = "-passes=function(sccp,instcombine,adce)"

_LLC_MODE_A = (
    "--mtgpu-alloc-shared-memory-from-zero "
    "--mtgpu-combine-fop-instr=true "
    "--mtgpu-enable-postra-sched=true "
    "--mtgpu-memory-sched-mutation=false "
    "--mtgpu-enable-hg-fence-opt=true "
    "--mtgpu-enable-load-hidden=true "
    "--mtgpu-tiny-offset-hint=true "
    "--mtgpu-enable-lsu-imm-offset=true "
    "--mtgpu-control-flow-mode=0 "
    "--mtgpu-fastmath=true "
    "--mtgpu-tme-load-opt=true "
    "--mtgpu-sqmma-sl-opt=false "
    "--mtgpu-postra-sched-max-look-ahead=128"
)

_LLC_MODE_B = (
    "--mtgpu-alloc-shared-memory-from-zero "
    "--mtgpu-combine-fop-instr=true "
    "--mtgpu-combine-instr-with-burst=true "
    "--mtgpu-enable-postra-sched=true "
    "--mtgpu-memory-sched-mutation=false "
    "--mtgpu-enable-hg-fence-opt=true "
    "--mtgpu-enable-load-hidden=true "
    "--mtgpu-tiny-offset-hint=true "
    "--mtgpu-enable-lsu-imm-offset=true "
    "--mtgpu-control-flow-mode=0 "
    "--mtgpu-fastmath=true "
    "--mtgpu-tme-load-opt=true "
    "--mtgpu-sqmma-sl-opt=false "
    "--mtgpu-use-sl=true "
    "--mtgpu-prera-internal-opt=true "
    "--mtgpu-enable-internal-regs-ra=true "
    "--mtgpu-inst-move-limit=false "
    "--enable-misched=false "
    "--mtgpu-latency-hidden-mutation=true "
    "--mtgpu-expand-fast-div32=true "
    "--mtgpu-use-fast-div32=true"
)


@functools.lru_cache(maxsize=1)
def _get_lib_a() -> ctypes.CDLL:
    src = find_csrc_root() / "fp8_gemm" / "fp8_blockwise_mode_a.mu"
    so = build_llvm_single_tu(
        "mp31_fp8_mode_a",
        src,
        opt_flags=_OPT_LITE,
        llc_flags=_LLC_MODE_A,
        require_zero_spill=True,
        require_zero_smem=True,
        cache_subdir="fp8_gemm",
    )
    lib = ctypes.CDLL(str(so))
    lib.run_fp8_mode_a.argtypes = [
        ctypes.c_int,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_float,
        ctypes.c_float,
        ctypes.c_void_p,
    ]
    lib.run_fp8_mode_a.restype = ctypes.c_int
    return lib


@functools.lru_cache(maxsize=1)
def _get_lib_b() -> ctypes.CDLL:
    src = find_csrc_root() / "fp8_gemm" / "fp8_blockwise_mode_b.mu"
    so = build_llvm_single_tu(
        "mp31_fp8_mode_b",
        src,
        opt_flags=_OPT_LITE,
        llc_flags=_LLC_MODE_B,
        require_zero_spill=True,
        require_zero_smem=True,
        cache_subdir="fp8_gemm",
    )
    lib = ctypes.CDLL(str(so))
    lib.run_fp8_mode_b.argtypes = [
        ctypes.c_int,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_float,
        ctypes.c_float,
        ctypes.c_void_p,
    ]
    lib.run_fp8_mode_b.restype = ctypes.c_int
    return lib


def warmup_fp8_gemm() -> None:
    """Pre-compile and cache both Mode A and Mode B FP8 GEMM libraries on MP31."""
    _get_lib_a()
    _get_lib_b()


@mate_api
def gemm_fp8_blockwise_1x128x128(
    A: torch.Tensor,
    B: torch.Tensor,
    sA_rm: torch.Tensor,
    sB_rm: torch.Tensor,
    out: Optional[torch.Tensor] = None,
    layout: str = "nt",
    alpha: float = 1.0,
    beta: float = 0.0,
    out_dtype: torch.dtype = torch.bfloat16,
    zero_spill_only: bool = False,
) -> torch.Tensor:
    """Mode A ``(1, 128, 128)`` blockwise FP8 GEMM (NT forward and native NN dX)."""
    if not (
        A.is_contiguous()
        and B.is_contiguous()
        and sA_rm.is_contiguous()
        and sB_rm.is_contiguous()
    ):
        raise ValueError("A, B, sA_rm, and sB_rm must be contiguous tensors")
    M, K = int(A.shape[0]), int(A.shape[1])
    if K % 128 != 0:
        raise ValueError(f"K must be a multiple of 128, got {K}")
    if layout == "nt":
        N, Kb = int(B.shape[0]), int(B.shape[1])
        if Kb != K:
            raise ValueError(f"Shape mismatch: A={tuple(A.shape)}, B={tuple(B.shape)}")
    elif layout == "nn":
        Kb, N = int(B.shape[0]), int(B.shape[1])
        if Kb != K:
            raise ValueError(f"Shape mismatch: A={tuple(A.shape)}, B={tuple(B.shape)}")
    else:
        raise ValueError(f"Unsupported layout: {layout!r}; expected 'nt' or 'nn'")

    if out is None:
        out = torch.empty((M, N), device=A.device, dtype=out_dtype)
    else:
        out_dtype = out.dtype

    if zero_spill_only and out_dtype == torch.bfloat16:
        mode = 8 if layout == "nn" else 7
    elif layout == "nn":
        if out_dtype == torch.float32:
            mode = 6
        elif beta != 0.0:
            mode = 5
        else:
            mode = 4
    else:
        if out_dtype == torch.float32:
            mode = 3
        elif beta != 0.0:
            mode = 2
        elif N <= 5376 and K >= 20480:
            mode = 1
        else:
            mode = 0

    stream = torch.musa.current_stream(A.device).musa_stream
    rc = _get_lib_a().run_fp8_mode_a(
        mode,
        A.data_ptr(),
        B.data_ptr(),
        sA_rm.data_ptr(),
        sB_rm.data_ptr(),
        out.data_ptr(),
        M,
        N,
        K,
        float(alpha),
        float(beta),
        ctypes.c_void_p(stream),
    )
    if rc != 0:
        raise RuntimeError(f"run_fp8_mode_a(mode={mode}) failed with rc={rc}")
    return out


@mate_api
def gemm_fp8_wgrad_1x1x128(
    A: torch.Tensor,
    B: torch.Tensor,
    sA_km: torch.Tensor,
    sB_km: torch.Tensor,
    out: Optional[torch.Tensor] = None,
    layout: str = "tn",
    alpha: float = 1.0,
    beta: float = 1.0,
    out_dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Mode B ``(1, 1, 128)`` 1D x 1D Wgrad FP8 GEMM (native TN and NT)."""
    if not (
        A.is_contiguous()
        and B.is_contiguous()
        and sA_km.is_contiguous()
        and sB_km.is_contiguous()
    ):
        raise ValueError("A, B, sA_km, and sB_km must be contiguous tensors")
    if layout == "tn":
        K, M = int(A.shape[0]), int(A.shape[1])
        Kb, N = int(B.shape[0]), int(B.shape[1])
        if Kb != K:
            raise ValueError(f"Shape mismatch: A={tuple(A.shape)}, B={tuple(B.shape)}")
    elif layout == "nt":
        M, K = int(A.shape[0]), int(A.shape[1])
        N, Kb = int(B.shape[0]), int(B.shape[1])
        if Kb != K:
            raise ValueError(f"Shape mismatch: A={tuple(A.shape)}, B={tuple(B.shape)}")
    else:
        raise ValueError(f"Unsupported layout: {layout!r}; expected 'tn' or 'nt'")
    if K % 128 != 0:
        raise ValueError(f"K must be a multiple of 128, got {K}")

    if out is None:
        out = (
            torch.zeros((M, N), device=A.device, dtype=out_dtype)
            if beta != 0.0
            else torch.empty((M, N), device=A.device, dtype=out_dtype)
        )
    else:
        out_dtype = out.dtype

    if layout == "tn":
        if out_dtype == torch.float32:
            mode = 0
        elif out_dtype == torch.bfloat16:
            mode = 1
        else:
            raise ValueError(f"Unsupported out_dtype: {out_dtype}")
    else:
        if out_dtype == torch.float32:
            mode = 2
        elif out_dtype == torch.bfloat16:
            mode = 3
        else:
            raise ValueError(f"Unsupported out_dtype: {out_dtype}")

    stream = torch.musa.current_stream(A.device).musa_stream
    rc = _get_lib_b().run_fp8_mode_b(
        mode,
        A.data_ptr(),
        B.data_ptr(),
        sA_km.data_ptr(),
        sB_km.data_ptr(),
        out.data_ptr(),
        M,
        N,
        K,
        float(alpha),
        float(beta),
        ctypes.c_void_p(stream),
    )
    if rc != 0:
        raise RuntimeError(f"run_fp8_mode_b(mode={mode}) failed with rc={rc}")
    return out


__all__ = [
    "gemm_fp8_blockwise_1x128x128",
    "gemm_fp8_wgrad_1x1x128",
    "warmup_fp8_gemm",
]
