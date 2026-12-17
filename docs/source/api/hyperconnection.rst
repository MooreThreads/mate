.. _apihyperconnection:

HyperConnection
===============

Use these MATE HyperConnection APIs when wrapper coverage is not enough.
For DeepGEMM-style prenorm GEMM flows, prefer the ``deep-gemm`` wrapper when it
matches your framework surface.

.. currentmodule:: mate.hyperconnection

MHC Pre
-------

.. autofunction:: mhc_pre
.. autofunction:: mhc_prenorm_gemm_sqrsum
.. autofunction:: mhc_pre_big_fuse

MegaMHC
-------

Use ``deep_gemm.mega_mhc`` for the supported DeepGEMM-style calls. The caller
allocates the outputs; the operation writes them in place and returns ``None``:

* MP31 runs a two-stage TileLang pipeline (K1 post/projection and K2
  mix/combine/RMSNorm) with optional fused FP8 E4M3 + UE8M0 G32 scale output.
  MP31 requires a single MP31 ``MATE_MUSA_ARCH_LIST`` target.
* ``fn`` must have a 16-byte-aligned base address. Other contiguous views with
  16-byte-aligned base addresses run directly without copying; unaligned
  contiguous views fall back to aligned staging buffers transparently. In
  shifted mode, ``new_prev_mix`` may alias ``shifted_prev_mix`` in place.

This is a subset of the `upstream DeepGEMM interface
<https://github.com/deepseek-ai/DeepGEMM/blob/09e7d8e7edfb12b84042526bff814844b2c1dbbf/csrc/apis/mega_mhc_inference.hpp>`_.
MATE requires ``y_bf16`` and supports H=3072, 4096, or 5120. Pass ``y_fp8``
and column-major ``y_gemm_sf`` together as keywords. FP8-only output and
routed/shared expert scale layouts are not supported. Normal mode (no shifted
pre-mix) is a MATE extension. The intermediate partials, squared sums, and
pre-mix scratch are internal. Eager calls reuse a bounded cache keyed by
device, stream, row count, and split count. Graph capture allocates scratch
in the graph's memory pool instead of sharing it with eager calls. The output
arguments follow the upstream order: ``y_bf16``, ``y_fp8``, then ``y_gemm_sf``.

Run functional tests with ``pytest tests/test_mega_mhc.py``.

.. autofunction:: mega_mhc
