"""MUSA Topk implementation with internal router and indexer algorithms."""

from __future__ import annotations

import functools
from dataclasses import replace

import torch
from torch._guards import active_fake_mode
from torch._subclasses.fake_tensor import FakeTensor

from typing import Any

from mate.execution_context import dry_run_context, is_dry_run_enabled

from ._input import _TopkInput
from .indexer import TopkIndexerImpl
from .policy import Arch, SUPPORTED_ARCHS, router_suits
from .router import TopkRouterImpl


class TopkMusaImpl:
    """Own input preparation, building and execution for MUSA devices."""

    def __init__(self, target: Arch):
        if target not in SUPPORTED_ARCHS:
            raise ValueError(f"MUSA Topk does not support target {target}")
        self.target = target
        self._router = TopkRouterImpl(target)
        self._indexer = TopkIndexerImpl(target)

    def _select(self, inputs: _TopkInput) -> Any:
        return self._router if router_suits(inputs, self.target) else self._indexer

    def sanitize(self, inputs: _TopkInput) -> None:
        self._select(inputs).sanitize(inputs)

    def build(self, inputs: _TopkInput | None = None, *, aot: bool = False) -> None:
        if aot:
            raise NotImplementedError("Topk does not support AOT building yet")
        if inputs is None:
            raise ValueError("inputs are required when aot=False")
        self._select(inputs).build(inputs)

    def __call__(self, inputs: _TopkInput):
        if is_dry_run_enabled():
            # Also suppress preparation kernels for real caller tensors, such
            # as contiguous copies and bias casts. Keep fake fields call-local.
            with dry_run_context(allow_non_fake_inputs=True):
                mode = active_fake_mode()
                assert mode is not None
                prepared = replace(inputs)
                for name in ("input", "lengths", "correction_bias"):
                    tensor = getattr(prepared, name)
                    if isinstance(tensor, torch.Tensor) and not isinstance(
                        tensor, FakeTensor
                    ):
                        setattr(prepared, name, mode.from_tensor(tensor))
                return self._select(prepared)(prepared)
        return self._select(inputs)(inputs)


@functools.cache
def get_musa_impl(target: Arch) -> TopkMusaImpl:
    """Return reusable compiled resources for this target."""
    return TopkMusaImpl(target)
