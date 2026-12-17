.. _apimp31kernels:

MP31 Custom Kernels
===================

.. currentmodule:: mate.mp31_kernels

``mate.mp31_kernels`` provides standalone, zero-spill pure MUSA C++ and MTGPU
LLVM IR kernels targeting Moore Threads MTT S5000 (``mp_31``) across five
operator families. All kernels compile on demand from source under
``csrc/mp31_kernels/`` into a node-local SHA-256 cache without shipping
prebuilt binaries or altering existing default MATE dispatch paths.

Blockwise FP8 GEMM
------------------

.. autofunction:: mate.mp31_kernels.fp8_gemm.gemm_fp8_blockwise_1x128x128
.. autofunction:: mate.mp31_kernels.fp8_gemm.gemm_fp8_wgrad_1x1x128

BF16 Dense GEMM
---------------

.. autofunction:: mate.mp31_kernels.bf16_gemm.bf16_gemm_mp31
.. autofunction:: mate.mp31_kernels.bf16_gemm.bf16_dense_gemm_v2_mp31

MoE BF16 Grouped GEMM
---------------------

.. autofunction:: mate.mp31_kernels.grouped_gemm.moe_build_grouped_meta
.. autofunction:: mate.mp31_kernels.grouped_gemm.m_grouped_bf16_gemm_nt_mp31
.. autofunction:: mate.mp31_kernels.grouped_gemm.m_grouped_bf16_gemm_nn_mp31
.. autofunction:: mate.mp31_kernels.grouped_gemm.k_grouped_bf16_gemm_tn_mp31

Block-Sparse Attention (BSA)
----------------------------

.. autofunction:: mate.mp31_kernels.bsa.block_sparse_attention
.. autofunction:: mate.mp31_kernels.bsa.fine_attention_bsa_mp31

FlashAttention Backward (``head_dim=128`` & ``256``)
----------------------------------------------------

.. autofunction:: mate.mp31_kernels.fa128_bwd.flash_attn_varlen_bwd_d128
.. autofunction:: mate.mp31_kernels.fa128_bwd.flash_attn_bwd_d128
.. autofunction:: mate.mp31_kernels.fa256_bwd.flash_attn_bwd_d256
.. autofunction:: mate.mp31_kernels.fa256_bwd.flash_attn_varlen_bwd_d256
.. autofunction:: mate.mp31_kernels.fa256_bwd.flash_attn_d256_func
.. autofunction:: mate.mp31_kernels.fa256_bwd.flash_attn_d256_varlen_func
