"""Dense standalone TopK indexer backend."""

from __future__ import annotations

import functools
from typing import Any

import torch

from mate.execution_context import skip_kernel_launch_if_dry_run
from mate.jit import env as jit_env
from mate.jit.core import JitSpec, gen_jit_spec

from ._input import _TopkInput
from .utils import sanitize_topk
from .policy import (
    Arch,
    MP31_ARCH,
    SUPPORTED_ARCHS,
    MAX_K,
    decode_suits,
    native_indexer_suits,
    persistent_config,
    singlepass_suits,
    workspace_words,
)


class TopkIndexerImpl:
    """Select precomputed dense scores, with optional valid-prefix lengths."""

    def __init__(self, target: Arch):
        if target not in SUPPORTED_ARCHS:
            raise ValueError(f"indexer TopK backend does not support target {target}")
        self.target = target
        self._module: Any = None
        self._singlepass = TopkSinglepassImpl(target)

    def sanitize(self, inputs: _TopkInput) -> None:
        if inputs.correction_bias is not None:
            raise ValueError("indexer TopK backend does not support correction_bias")
        if not isinstance(inputs.renormalize, bool):
            raise TypeError("renormalize must be a bool")
        if inputs.renormalize:
            raise ValueError("indexer TopK backend does not support renormalize")
        sanitize_topk(inputs, max_cols=2**31 - 1, max_k=2048)
        lengths = inputs.lengths
        if lengths is not None:
            if not isinstance(lengths, torch.Tensor):
                raise TypeError("lengths must be a torch.Tensor")
            if lengths.dtype != torch.int32:
                raise TypeError("lengths must be torch.int32")
            if lengths.device != inputs.input.device:
                raise ValueError("lengths must be on the same device as input")
            if lengths.dim() != 1 or lengths.numel() != inputs.rows:
                raise ValueError(
                    f"lengths must be a 1-D tensor of length {inputs.rows}, "
                    f"got shape {tuple(lengths.shape)}"
                )
            # Range is a caller contract; do not synchronize to inspect GPU data.
            inputs.lengths = lengths.contiguous()

    def _uses_decode(self, inputs: _TopkInput) -> bool:
        source = inputs.input
        return (
            inputs.lengths is not None
            and inputs.output == "indices"
            and not inputs.sorted
            and isinstance(source, torch.Tensor)
            and source.ndim > 0
            and decode_suits(
                source.numel() // max(1, source.shape[-1]),
                source.shape[-1],
                inputs.k,
                source.dtype,
                self.target,
            )
        )

    @staticmethod
    def _uses_singlepass(inputs: _TopkInput) -> bool:
        source = inputs.input
        return (
            isinstance(source, torch.Tensor)
            and source.dim() > 0
            and isinstance(inputs.k, int)
            and singlepass_suits(
                source.numel() // max(1, source.shape[-1]),
                source.shape[-1],
                inputs.k,
                source.dtype,
            )
        )

    def build(self, inputs: _TopkInput | None = None, *, aot: bool = False) -> None:
        if aot:
            raise NotImplementedError("Topk does not support AOT building yet")
        if (
            inputs is not None
            and not self._uses_decode(inputs)
            and self._uses_singlepass(inputs)
        ):
            self._singlepass.build(inputs)
            return
        if self._module is None:
            self._module = get_topk_indexer_module()

    def __call__(self, inputs: _TopkInput):
        decode = self._uses_decode(inputs)
        if not decode and self._uses_singlepass(inputs):
            return self._singlepass(inputs)
        self.sanitize(inputs)
        if self._module is None:
            self.build(inputs)
        if inputs.rows == 0 or skip_kernel_launch_if_dry_run():
            return inputs.values, inputs.indices
        values = (
            inputs.values.view(inputs.rows, inputs.k)
            if inputs.values is not None
            else None
        )
        indices = (
            inputs.indices.view(inputs.rows, inputs.k)
            if inputs.indices is not None
            else None
        )
        if decode:
            self._module.run_decode(inputs.input, inputs.lengths, indices, -1, False)
            return inputs.values, inputs.indices
        native = (
            self.target == MP31_ARCH
            and inputs.input.dtype == torch.bfloat16
            and native_indexer_suits(inputs.rows, inputs.cols, inputs.k)
        )
        # Native BF16 selection and sorting share selected column ids even when
        # the caller requests only values. The scratch is never returned.
        if (inputs.sorted or native) and indices is None:
            indices = torch.empty(
                (inputs.rows, inputs.k), dtype=torch.int32, device=inputs.input.device
            )
        if native:
            config = (
                persistent_config(inputs.rows, inputs.cols)
                if inputs.cols > 16384
                and inputs.lengths is None
                and inputs.cols % 8 == 0
                and inputs.input.data_ptr() % 16 == 0
                else None
            )
            size = workspace_words(inputs.rows, inputs.cols, inputs.k, config)
            workspace = (
                torch.empty(size, dtype=torch.int32, device=inputs.input.device)
                if size
                else None
            )
            parts, threads = config or (0, 0)
            self._module.run_indexer_native(
                inputs.input,
                inputs.lengths,
                values,
                indices,
                inputs.k,
                bool(inputs.sorted),
                workspace,
                parts,
                threads,
            )
        else:
            self._module.run(
                inputs.input,
                inputs.lengths,
                values,
                indices,
                inputs.k,
                bool(inputs.sorted),
            )
        return inputs.values, inputs.indices


class TopkSinglepassImpl:
    """Exact TopK over long fp32 rows using the single-pass threshold kernel."""

    def __init__(self, target: Arch):
        if target not in SUPPORTED_ARCHS:
            raise ValueError(
                f"single-pass TopK algorithm does not support target {target}"
            )
        self.target = target
        self._module: Any = None

    def sanitize(self, inputs: _TopkInput) -> None:
        if inputs.correction_bias is not None:
            raise ValueError(
                "single-pass TopK algorithm does not support correction_bias"
            )
        if not isinstance(inputs.renormalize, bool):
            raise TypeError("renormalize must be a bool")
        if inputs.renormalize:
            raise ValueError("single-pass TopK algorithm does not support renormalize")
        sanitize_topk(inputs, max_cols=2**31 - 1, max_k=MAX_K)
        if inputs.input.dtype != torch.float32:
            raise TypeError(
                "single-pass TopK algorithm supports float32 input only, got "
                f"{inputs.input.dtype}"
            )
        lengths = inputs.lengths
        if lengths is not None:
            if not isinstance(lengths, torch.Tensor):
                raise TypeError("lengths must be a torch.Tensor")
            if lengths.dtype != torch.int32:
                raise TypeError("lengths must be torch.int32")
            if lengths.device != inputs.input.device:
                raise ValueError("lengths must be on the same device as input")
            if lengths.dim() != 1 or lengths.numel() != inputs.rows:
                raise ValueError(
                    f"lengths must be a 1-D tensor of length {inputs.rows}, "
                    f"got shape {tuple(lengths.shape)}"
                )
            # Range is a caller contract; do not synchronize to inspect GPU data.
            inputs.lengths = lengths.contiguous()

    def build(self, inputs: _TopkInput | None = None, *, aot: bool = False) -> None:
        if aot:
            raise NotImplementedError("Topk does not support AOT building yet")
        if self._module is None:
            self._module = get_topk_singlepass_module()

    def __call__(self, inputs: _TopkInput):
        self.sanitize(inputs)
        if self._module is None:
            self.build(inputs)
        if inputs.rows == 0 or skip_kernel_launch_if_dry_run():
            return inputs.values, inputs.indices
        values = (
            inputs.values.view(inputs.rows, inputs.k)
            if inputs.values is not None
            else None
        )
        indices = (
            inputs.indices.view(inputs.rows, inputs.k)
            if inputs.indices is not None
            else None
        )
        self._module.run(
            inputs.input, inputs.lengths, values, indices, inputs.k, bool(inputs.sorted)
        )
        return inputs.values, inputs.indices


def gen_topk_indexer_spec() -> JitSpec:
    """Use the common per-architecture JIT cache and native target flags."""
    flags = ["-O2", "-DNDEBUG", "-fno-strict-aliasing"]
    if tuple(jit_env.MATE_MUSA_ARCH_LIST) == ("mp31",):
        flags.append("-DMATE_INDEXER_TME_MP31=1")
    return gen_jit_spec(
        "topk_indexer",
        [jit_env.MATE_CSRC_DIR / "topk_indexer.mu"],
        extra_cuda_cflags=flags,
        extra_include_paths=[
            jit_env.MATE_INCLUDE_DIR,
            jit_env.MATE_CSRC_DIR,
            jit_env.MUTLASS_INCLUDE_DIR,
        ],
    )


@functools.cache
def get_topk_indexer_module():
    return gen_topk_indexer_spec().build_and_load()


def gen_topk_singlepass_spec() -> JitSpec:
    """Compile the muDNN-derived single-pass selection kernel."""
    # Omit -DNDEBUG so device-side __assert_fail in postprocess_sorted_fp32
    # remains active under mcc for DeepSelect NaN-abort semantics.
    flags = ["-O2", "-fno-strict-aliasing"]
    return gen_jit_spec(
        "topk_singlepass",
        [jit_env.MATE_CSRC_DIR / "topk_singlepass.mu"],
        extra_cuda_cflags=flags,
        extra_include_paths=[
            jit_env.MATE_INCLUDE_DIR,
            jit_env.MATE_CSRC_DIR,
            jit_env.MUTLASS_INCLUDE_DIR,
        ],
    )


@functools.cache
def get_topk_singlepass_module():
    return gen_topk_singlepass_spec().build_and_load()
