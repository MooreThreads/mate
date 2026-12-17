MegaGate
========

On MP31, the MATE DeepGEMM compatibility package exports
``deep_gemm.bf16_mega_gate(x, weight, **gate_kwargs)``. This is the model-facing
entry point; it selects the implementation from the input device and does not
accept a backend selector. ``force_random`` is a per-token mask, not a backend.

The underlying ``mate.mega_gate`` projects BF16 tokens against gate weights, then performs
sqrt-softplus scoring and top-k expert routing on MP31. It returns int64
indices and float32 weights, with optional masks, ranking and image biases,
fixed routes, shared experts, physical mapping and caller-provided outputs.

For framework integration, pass contiguous BF16 ``x[T,H]`` and ``weight[E,H]``
on the same MP31 device, both with 16-byte-aligned base addresses. All
auxiliary input tensors (``mask``, ``bias``, ``image_bias``,
``image_token_mask``, ``fix_routing_mask``, ``force_random``,
``to_physical_map``, ``logical_count``) and caller-provided output buffers
(``out=(indices, weights)``) must also be **contiguous** on the
input MUSA device; ``unmapped_topk_idx`` is the sole exception and accepts a
non-overlapping row stride. Supported input ranges are ``0 <= T <= 2**20`` (batches above 32768 rows are chunked
automatically), ``0 < H < 2**31`` with ``H % 256 == 0``, ``4 <= E <= 512`` with
``E % 4 == 0``, ``1 <= num_topk <= E``, ``num_topk + S <= 32`` (where
``S = num_shared_experts`` in ``{1, 2}`` with ``num_topk % S == 0`` and
``E % (num_topk // S) == 0`` when ``use_shared_as_routed`` is enabled,
otherwise ``0``), ``0 <= ep_rank < 2**31``, finite float32-representable
``routed_scaling_factor`` (``abs(routed_scaling_factor) <= finfo(float32).max``),
and ``(E + S) * D < 2**31`` for a physical map of shape ``[E + S, D]``. Callers
must also ensure ``logical_count`` entries lie in
``[1, D]`` (with ``sum(logical_count)`` in ``[num_topk + S, 2**31 - 1]`` when
``force_random`` is active) and active non-random ``fix_routing_mask`` entries
supply logical expert IDs in ``[0, E)`` (validated eagerly on non-capturing
streams). The returned
pair is ``(indices, weights)``. On active, nonrandom rows, routed weights
already include ``routed_scaling_factor`` and appended shared experts have
weight 1. Forced random routing fills all slots with sampled physical IDs
and positive random weights; it does not apply that normalization or scale.
It uses Philox4x32-10 with seed ``ep_rank``, subsequence ``token * 32 + lane``
and offset zero. The first word supplies the cuRAND uniform weight and the
second selects a physical ID.

Use contiguous ``out=(indices, weights)`` to reuse output buffers across calls.
``unmapped_topk_idx`` may be supplied as an
``int64[T, num_topk]`` tensor on the input MUSA device with unit inner stride
and non-overlapping rows (non-overlapping with ``out`` and all inputs). It is
updated **in place**: active non-random rows with ``fix_routing_mask[row] == True``
read their logical expert IDs in ``[0, E)`` from ``unmapped_topk_idx``, and all
rows are written back on exit (active ranked/fixed rows receive their logical
IDs in ``[0, E)``; inactive ``mask=False`` and ``force_random=True`` rows are
overwritten with ``-1``). Restore ``unmapped_topk_idx`` before reusing it across
calls when fixed routing is combined with masked or forced-random rows.

.. code-block:: python

   import deep_gemm
   import torch

   indices, weights = deep_gemm.bf16_mega_gate(
       x, gate_weight, num_topk=6,
       use_shared_as_routed=False, num_shared_experts=0,
       routed_scaling_factor=1.5, ep_rank=0, bias=ranking_bias,
   )

.. currentmodule:: mate.mega_gate_interface

MP31 uses a unified two-kernel TileLang implementation (tiled BF16
projection followed by full-row sqrt-softplus routing on the current stream)
across all supported shapes, routing options, and backends (``auto`` and
``tilelang``). Each call allocates a temporary FP32 logits buffer bounded to at
most 32768 rows per chunk; large batches above 32768 rows are chunked
automatically.

.. autofunction:: mega_gate

To benchmark H5120 text decode on MP31, run for example:

.. code-block:: shell

   python benchmarks/bench_mega_gate.py --num-tokens 48 --experts 384 --mode mixed --backend tilelang

The benchmark uses top-3 for 128 experts and top-6 for 384. Bandwidth denotes
logical input and output bytes, not measured HBM traffic.
