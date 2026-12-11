"""Pure MUSA C++ & LLVM IR MP31 (MTT S5000) custom kernel suite.

This subpackage collects zero-spill, pure-source MUSA C++ / MTGPU LLVM IR kernels
for Moore Threads MTT S5000 (``mp_31``) across five operator families:

  - Blockwise FP8 GEMM (:mod:`mate.mp31_kernels.fp8_gemm`)
  - Dense BF16 GEMM (:mod:`mate.mp31_kernels.bf16_gemm`)
  - MoE BF16 Grouped GEMM (:mod:`mate.mp31_kernels.grouped_gemm`)
  - Block-Sparse Attention Fwd/Bwd (:mod:`mate.mp31_kernels.bsa`)
  - FlashAttention Backward for ``head_dim=128`` & ``256``
    (:mod:`mate.mp31_kernels.fa128_bwd`, :mod:`mate.mp31_kernels.fa256_bwd`)
"""

from __future__ import annotations

from importlib import import_module
from typing import Any

_LAZY_SUBMODULES = {
    "bf16_gemm",
    "bsa",
    "fa128_bwd",
    "fa256_bwd",
    "fp8_gemm",
    "grouped_gemm",
}

_LAZY_ATTRS = {
    # FP8 Blockwise GEMM
    "gemm_fp8_blockwise_1x128x128": "fp8_gemm",
    "gemm_fp8_wgrad_1x1x128": "fp8_gemm",
    "warmup_fp8_gemm": "fp8_gemm",
    # BF16 Dense GEMM
    "bf16_gemm_mp31": "bf16_gemm",
    "bf16_dense_gemm_v2_mp31": "bf16_gemm",
    "warmup_bf16_gemm": "bf16_gemm",
    # MoE BF16 Grouped GEMM
    "moe_build_grouped_meta": "grouped_gemm",
    "m_grouped_bf16_gemm_nt_mp31": "grouped_gemm",
    "m_grouped_bf16_gemm_nn_mp31": "grouped_gemm",
    "k_grouped_bf16_gemm_tn_mp31": "grouped_gemm",
    "set_moe_grid_sms": "grouped_gemm",
    "warmup_grouped_gemm": "grouped_gemm",
    # Block-Sparse Attention (BSA)
    "BSA": "bsa",
    "block_sparse_attention": "bsa",
    "fine_attention_bsa_mp31": "bsa",
    "pack_valid_bits": "bsa",
    "build_csr_csc_from_mask": "bsa",
    "build_k2q_from_q2k": "bsa",
    # FlashAttention Backward (head_dim=128 & 256)
    "flash_attn_varlen_bwd_d128": "fa128_bwd",
    "flash_attn_bwd_d128": "fa128_bwd",
    "warmup_fa128_bwd": "fa128_bwd",
    "flash_attn_bwd_d256": "fa256_bwd",
    "flash_attn_varlen_bwd_d256": "fa256_bwd",
    "flash_attn_d256_func": "fa256_bwd",
    "flash_attn_d256_varlen_func": "fa256_bwd",
    "patch_mate_d256_bwd": "fa256_bwd",
    "unpatch_mate_d256_bwd": "fa256_bwd",
    "warmup_fa256_bwd": "fa256_bwd",
}

__all__ = sorted(_LAZY_SUBMODULES | set(_LAZY_ATTRS))


def __getattr__(name: str) -> Any:
    if name in _LAZY_SUBMODULES:
        mod = import_module(f".{name}", __name__)
        globals()[name] = mod
        return mod
    if name in _LAZY_ATTRS:
        mod = import_module(f".{_LAZY_ATTRS[name]}", __name__)
        val = getattr(mod, name)
        globals()[name] = val
        return val
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))
