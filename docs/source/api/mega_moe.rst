.. _apimega_moe:

Mega MoE, Mega Gate & Mega mHC
==============================

The Mega family exposes MATE's DeepGEMM-aligned mega kernels on MP31:

1. **Mega MoE** (``fp8_fp8_mega_moe`` / ``fp8_fp4_mega_moe``) — distributed FP8
   Mixture-of-Experts dispatch, grouped GEMMs, gated activation, and combine
   across intranode process groups.
2. **Mega Gate** (``bf16_mega_gate``) — fused gate projection, scoring
   (``sqrtsoftplus`` / ``sigmoid`` / ``softmax``), vision-bias override,
   deterministic top-k, hash-routing override, renormalization, and EPLB
   replica mapping.
3. **Mega mHC** (``mega_mhc`` / ``mhc_fused_post_pre``) — fused 4-stream
   HyperConnection post mix, prenorm projection, Sinkhorn-Knopp normalization,
   stream collapse, and RMSNorm (plus optional FP8 scale output).

All entrypoints are exported identically by ``mate.deep_gemm`` and the
``deep_gemm`` compatibility wrapper so upstream ``vLLM`` and ``deepinfer``
wire into them without platform-specific forks.

Activations
-----------

``activation="swiglu"`` is the default (``gate * sigmoid(alpha * gate) * (up + beta)``):

- ``activation_clamp`` applies to both decode and split-prefill SwiGLU paths
  (clamping ``gate <= clamp`` and ``up`` into ``[-clamp, clamp]``).
- ``activation_alpha`` (default ``1.0``) and ``activation_beta`` (default
  ``0.0``) support generalized SwiGLU variants such as ``SwiGLU7`` / ``GPT-OSS``
  (``clamp=7.0, alpha=1.702, beta=1.0``).

``activation="situ"`` supports both ``(activation_alpha, activation_beta)``
(upstream ``vLLM`` ``MegaMoEActivation`` convention) and
``(activation_beta, activation_linear_beta)`` (direct MATE convention).

Prefill memory options
----------------------

``get_symm_buffer_for_mega_moe`` accepts two mutually exclusive prefill
memory-saving modes:

- ``prefill_pool_capacity_ratio`` (default ``1.0``) scales the 256-row-aligned
  L1/L2 activation pools.
- ``prefill_l1_ring`` (default ``False``) recycles the routed L1 activation pool
  through an automatically sized power-of-two ring while keeping routing
  metadata at worst-case capacity.

.. warning::
   A ``prefill_pool_capacity_ratio`` below ``1.0`` is an unsafe capacity hint.
   Keep the default ``1.0`` unless you have verified the routing distribution.

Current Limits
--------------

- Intranode process groups only, with up to ``8`` ranks.
- ``num_experts`` must be positive, divisible by the process-group size, and at
  most ``1024`` local experts per rank.
- ``activation`` must be ``"swiglu"`` or ``"situ"``.
- ``use_fp8_dispatch=True`` and ``num_shared_experts=0`` (unfused shared MLP).
- ``hidden`` must be divisible by ``256``.
- ``intermediate_hidden`` must be divisible by ``256`` and no greater than
  ``8192``.
- Symmetric-buffer token capacity is rounded up to a multiple of ``256`` (up to
  ``65536`` tokens per rank).

API
---

.. py:function:: mate.deep_gemm.get_symm_buffer_for_mega_moe(group, num_experts, num_max_tokens_per_rank, num_topk, hidden, intermediate_hidden, use_fp8_dispatch=True, activation="swiglu", prefill_pool_capacity_ratio=1.0, prefill_l1_ring=False, num_shared_experts=0, mma_type=None)

   Allocate the shared IPC symmetric workspace used by Mega MoE execution.

.. py:function:: mate.deep_gemm.get_token_alignment_for_mega_moe()

   Return the split-prefill token-capacity alignment (``256``).

.. py:function:: mate.deep_gemm.get_block_m_for_mega_moe(num_ranks, num_experts, num_max_tokens_per_rank, num_tokens_or_topk, num_topk_or_mma_type=None, mma_type=None)

   Return the active Mega MoE ``BLOCK_M`` tile (``32`` for decode ``<= 128``
   tokens, ``256`` for split-prefill ``> 128`` tokens).

.. py:function:: mate.deep_gemm.transform_weights_for_mega_moe(l1_weights, l2_weights=None)

   Transform grouped FP8 expert weights (including ``int8`` bit-views) into the
   interleaved gate/up layout expected by Mega MoE.

.. py:function:: mate.deep_gemm.fp8_fp8_mega_moe(y, l1_weights, l2_weights, sym_buffer, cumulative_local_expert_recv_stats=None, recipe=(1, 1, 32), activation="swiglu", activation_clamp=None, fast_math=True, activation_beta=None, activation_linear_beta=None, activation_alpha=None, num_tokens_for_block_m=None)

   Run M32 decode for ``<= 128`` tokens or split-prefill Stage 1/2/3 for larger
   batches, writing BF16 results into ``y``.

.. py:function:: mate.deep_gemm.fp8_fp4_mega_moe(y, l1_weights, l2_weights, sym_buffer, cumulative_local_expert_recv_stats=None, recipe=(1, 1, 32), activation="swiglu", activation_clamp=None, fast_math=True, activation_beta=None, activation_linear_beta=None, activation_alpha=None, num_tokens_for_block_m=None)

   Unified DeepGEMM Mega MoE entrypoint for ``MEGA_MOE_MXFP8`` callers; forwards
   FP8 routed weights to ``fp8_fp8_mega_moe`` and rejects packed FP4 weights.

.. py:function:: mate.deep_gemm.get_mega_moe_capabilities(device=None)

   Return device and shape capability metadata for Mega MoE without allocating.

.. py:function:: mate.deep_gemm.is_mega_moe_available(device=None)

   Return ``True`` when the current MUSA device supports Mega MoE.

.. py:function:: mate.deep_gemm.check_mega_moe_support(*, num_ranks, num_experts, num_topk, num_max_tokens_per_rank, hidden, intermediate_hidden, activation="swiglu", use_fp8_dispatch=True, num_shared_experts=0, mma_type=None, device=None)

   Validate whether a Mega MoE configuration is supported, returning
   ``(supported, reason)``.

.. py:function:: mate.deep_gemm.bf16_mega_gate(x, weight, num_topk, use_shared_as_routed=False, num_shared_experts=0, routed_scaling_factor=1.0, ep_rank=0, scoring_func="sqrtsoftplus", *, mask=None, bias=None, image_bias=None, image_token_mask=None, fix_routing_mask=None, to_physical_map=None, logical_count=None, unmapped_topk_idx=None, force_random=None, renormalize=True, norm_eps=1e-20, out=None, scores=None, exact=False)

   Fused MoE router projection, scoring, vision/hash override, and top-k
   normalization returning ``(topk_idx, topk_weights)`` (and writing into
   ``out=(topk_idx, topk_weights)`` when supplied).

.. py:function:: mate.deep_gemm.get_bf16_mega_gate_config(num_tokens, hidden_size, num_experts, num_topk)

   Return the bucketed Mega Gate launch configuration for warmup deduplication.

.. py:function:: mate.deep_gemm.get_mega_gate_capabilities(device=None)

   Return capability metadata for ``bf16_mega_gate``.

.. py:function:: mate.deep_gemm.is_mega_gate_available(device=None)

   Return ``True`` when the fused MUSA Mega Gate path is available.

.. py:function:: mate.deep_gemm.check_mega_gate_support(*, x, weight, num_topk, scoring_func="sqrtsoftplus", num_shared_experts=0, use_shared_as_routed=False, device=None)

   Validate whether ``bf16_mega_gate`` can execute on the fused MUSA kernel.

.. py:function:: mate.deep_gemm.mega_mhc(x, residual, shifted_prev_mix=None, post_mix=None, comb_res_mix=None, *, prev_pre_mix=None, fn, mix_scales, mix_bases, hc_mult=4, hc_norm_eps=1e-6, hc_pre_eps=0.0, hc_post_scale=2.0, sinkhorn_eps=1e-12, num_sinkhorn_iters=20, rmsnorm_weight=None, rmsnorm_eps=1e-6, rmsnorm_scale=1.0, new_residual=None, new_prev_mix=None, new_post_mix=None, new_comb_res_mix=None, y_bf16=None, y_fp8=None, y_gemm_sf=None, y_routed_sf=None, y_shared_sf=None, shared_sf_block_m=0, sinkhorn_mode="row_softmax", prenorm_weight=None, prenorm_weight_offset=0.0, modality_table=None, exact=False)

   Fused DeepGEMM ``mega_mhc`` seam stage supporting shifted and non-shifted
   pre-mixes, BF16 RMSNorm, and optional FP8 scale output.

.. py:function:: mate.deep_gemm.mhc_fused_post_pre(x, residual, post_layer_mix, comb_res_mix, fn, hc_scale, hc_base, *, num_streams=4, rms_eps=0.0, hc_pre_eps=0.0, hc_sinkhorn_eps=0.0, hc_post_mult_value=2.0, sinkhorn_repeat=20, exact=False, pre_from_trunk=False, norm_weight=None, norm_eps=0.0, prenorm_weight=None, prenorm_weight_offset=0.0, modality_table=None, sinkhorn_mode="row_softmax")

   Fused non-shifted HyperConnection post + pre + Sinkhorn (+ optional RMSNorm)
   stage.

.. py:function:: mate.deep_gemm.get_mega_mhc_capabilities(device=None)

   Return capability metadata for MEGA-MHC.

.. py:function:: mate.deep_gemm.is_mega_mhc_available(device=None)

   Return ``True`` when fused MEGA-MHC is available on the current MUSA device.

.. py:function:: mate.deep_gemm.check_mega_mhc_support(*, x, residual, num_streams=4, device=None)

   Validate whether ``(x, residual)`` fits the fused MEGA-MHC kernel contract.
