"""MoE-routing TopK backend with warp-wide selection per row."""

from __future__ import annotations

import functools
from typing import Any

from mate.execution_context import skip_kernel_launch_if_dry_run
from mate.jit import env as jit_env
from mate.jit.core import JitSpec, gen_jit_spec

from ._input import _TopkInput
from .policy import Arch, SUPPORTED_ARCHS
from .utils import sanitize_topk


_MAX_COLS = 1024
_MAX_TOPK = 32


class TopkRouterImpl:
    """One warp owns one row, including sorting and weight normalization.

    Tuned for MoE routing: dense scores, at most 1024 candidates per row and
    ``k <= 32``. Small K uses argmax rounds; larger K uses radix selection.
    """

    def __init__(self, target: Arch):
        if target not in SUPPORTED_ARCHS:
            raise ValueError(f"router TopK backend does not support target {target}")
        self.target = target
        self._module: Any = None

    def sanitize(self, inputs: _TopkInput) -> None:
        if inputs.lengths is not None:
            raise ValueError("router TopK backend does not support lengths")
        sanitize_topk(inputs, max_cols=_MAX_COLS, max_k=_MAX_TOPK)

    def build(self, inputs: _TopkInput | None = None, *, aot: bool = False) -> None:
        if aot:
            raise NotImplementedError("Topk does not support AOT building yet")
        if self._module is None:
            self._module = get_topk_router_module()

    def __call__(self, inputs: _TopkInput):
        self.sanitize(inputs)
        if self._module is None:
            self.build(inputs)
        if inputs.rows == 0 or skip_kernel_launch_if_dry_run():
            return inputs.values, inputs.indices

        k = inputs.k
        values = (
            inputs.values.view(inputs.rows, k) if inputs.values is not None else None
        )
        indices = (
            inputs.indices.view(inputs.rows, k) if inputs.indices is not None else None
        )
        self._module.run(
            inputs.input,
            inputs.correction_bias,
            values,
            indices,
            k,
            bool(inputs.sorted),
            bool(inputs.renormalize),
        )

        if inputs.values is not None:
            inputs.values = inputs.values.view(inputs.out_shape)
        if inputs.indices is not None:
            inputs.indices = inputs.indices.view(inputs.out_shape)
        return inputs.values, inputs.indices


MCC_FLAGS = [
    "-Od3",
    "-O2",
    "-DNDEBUG",
    "-fno-strict-aliasing",
    "-fno-signed-zeros",
    "-mllvm",
    "-mtgpu-load-cluster-mutation=1",
    "-mllvm",
    "--num-dwords-of-load-in-mutation=64",
]

CXX_FLAGS = [
    "-Wno-switch-bool",
]


def gen_topk_router_spec() -> JitSpec:
    return gen_jit_spec(
        "topk_router",
        [jit_env.MATE_CSRC_DIR / "topk_router.mu"],
        extra_cflags=CXX_FLAGS,
        extra_cuda_cflags=MCC_FLAGS + CXX_FLAGS,
        extra_include_paths=[
            jit_env.MATE_INCLUDE_DIR,
            jit_env.MATE_CSRC_DIR,
            jit_env.MUTLASS_INCLUDE_DIR,
        ],
    )


@functools.cache
def get_topk_router_module():
    return gen_topk_router_spec().build_and_load()
