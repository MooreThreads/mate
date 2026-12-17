"""Structured MoE routing TopK operator with an independent reference."""

from __future__ import annotations

from dataclasses import dataclass
from typing import cast

import torch

import mate

from .operator import (
    Operator,
    OperatorInputs,
    OperatorOutputs,
    OperatorReference,
    OperatorWorkload,
)

SUPPORTED_PATTERNS = (
    "random",
    "quantized_random",
    "relu_quantized",
    "tie_heavy",
    "all_equal",
    "all_negative",
)
MAX_CANDIDATES = 1024
MAX_TOPK = 32
_RENORM_EPS = 1e-20


@dataclass(frozen=True, kw_only=True)
class TopkWorkload(OperatorWorkload):
    """Describe one routed-expert selection problem."""

    num_rows: int = 16384
    num_experts: int = 894
    topk: int = 16
    dtype: torch.dtype = torch.float32
    device: str | torch.device = "musa"
    seed: int | None = 0
    pattern: str = "random"
    correction_bias: bool = False
    renormalize: bool = False

    def __post_init__(self) -> None:
        if self.num_rows <= 0:
            raise ValueError("num_rows must be positive")
        if not 0 < self.topk <= min(MAX_TOPK, self.num_experts):
            raise ValueError(f"topk must be in [1, min({MAX_TOPK}, num_experts)]")
        if not 0 < self.num_experts <= MAX_CANDIDATES:
            raise ValueError(f"num_experts must be in [1, {MAX_CANDIDATES}]")
        if self.dtype not in (torch.float32, torch.bfloat16, torch.float16):
            raise ValueError("dtype must be float32, bfloat16 or float16")
        if self.pattern not in SUPPORTED_PATTERNS:
            raise ValueError(f"pattern must be one of {SUPPORTED_PATTERNS}")


@dataclass
class TopkInputs(OperatorInputs):
    """Concrete scores (and optional correction bias) for one call."""

    scores: torch.Tensor | None = None
    bias: torch.Tensor | None = None
    workload: TopkWorkload | None = None


@dataclass(frozen=True, kw_only=True)
class TopkOutputs(OperatorOutputs):
    indices: torch.Tensor | None = None
    values: torch.Tensor | None = None


@dataclass(frozen=True, kw_only=True)
class TopkReference(OperatorReference):
    indices: torch.Tensor
    values: torch.Tensor


def _make_scores(workload: TopkWorkload) -> torch.Tensor:
    w = workload
    base = torch.randn(w.num_rows, w.num_experts, dtype=torch.float32, device=w.device)
    if w.pattern == "random":
        scores = base
    elif w.pattern == "quantized_random":
        scores = torch.round(base * 32.0) / 32.0
    elif w.pattern == "relu_quantized":
        scores = torch.round(torch.relu(base) * 32.0) / 32.0
    elif w.pattern == "tie_heavy":
        scores = (torch.arange(w.num_experts, device=w.device) % 64).float() / 64.0
        scores = scores.expand(w.num_rows, w.num_experts)
    elif w.pattern == "all_equal":
        scores = torch.ones(w.num_rows, w.num_experts, device=w.device)
    else:  # all_negative
        scores = -torch.abs(base) - 1.0
    return scores.to(w.dtype).contiguous()


def get_topk_metrics(inputs: TopkInputs, median_ms: float) -> tuple[float, float]:
    """Return (TFLOP/s, GB/s) for a selection-only workload."""
    scores, bias = inputs.scores, inputs.bias
    workload = inputs.workload
    assert scores is not None and workload is not None
    bytes_rw = scores.numel() * scores.element_size()
    if bias is not None:
        bytes_rw += bias.numel() * bias.element_size()
    bytes_rw += workload.num_rows * workload.topk * 4  # int32 indices
    if workload.renormalize:
        bytes_rw += workload.num_rows * workload.topk * 4  # fp32 values
    return 0.0, bytes_rw / (median_ms * 1e-3) / 1e9


class TopkOperator(Operator):
    """Run and verify ``mate.topk`` against a stable-sort reference."""

    def generate(self, workload: OperatorWorkload) -> TopkInputs:
        if not isinstance(workload, TopkWorkload):
            raise TypeError("expected TopkWorkload")
        if workload.seed is not None:
            torch.manual_seed(workload.seed)
        bias = None
        if workload.correction_bias:
            bias = (
                torch.randn(
                    workload.num_experts, dtype=torch.float32, device=workload.device
                )
                * 0.05
            ).contiguous()
        return TopkInputs(scores=_make_scores(workload), bias=bias, workload=workload)

    def call(self, inputs: OperatorInputs) -> TopkOutputs:
        assert isinstance(inputs, TopkInputs)
        workload = inputs.workload
        assert workload is not None and inputs.scores is not None
        result = mate.topk(
            inputs.scores,
            workload.topk,
            output="both",
            correction_bias=inputs.bias,
            renormalize=workload.renormalize,
        )
        values, indices = cast(tuple[torch.Tensor, torch.Tensor], result)
        return TopkOutputs(indices=indices, values=values)

    def reference(self, inputs: OperatorInputs) -> TopkReference:
        assert isinstance(inputs, TopkInputs)
        workload = inputs.workload
        assert workload is not None and inputs.scores is not None
        ranking = inputs.scores.float()
        if inputs.bias is not None:
            ranking = ranking + inputs.bias
        order = torch.argsort(ranking, dim=-1, descending=True, stable=True)
        indices = order[..., : workload.topk].to(torch.int32)
        picked = torch.gather(inputs.scores, -1, indices.long())
        weights = picked.float()
        if workload.renormalize:
            weights = weights / (weights.sum(dim=-1, keepdim=True) + _RENORM_EPS)
        return TopkReference(indices=indices, values=weights)

    def verify(
        self,
        inputs: OperatorInputs,
        outputs: OperatorOutputs,
        reference: OperatorReference,
    ) -> None:
        assert isinstance(inputs, TopkInputs)
        assert isinstance(outputs, TopkOutputs)
        assert isinstance(reference, TopkReference)
        assert outputs.indices is not None
        torch.testing.assert_close(
            torch.sort(outputs.indices, dim=-1).values,
            torch.sort(reference.indices, dim=-1).values,
            rtol=0,
            atol=0,
        )
        repeat = self.call(inputs)
        assert repeat.indices is not None
        torch.testing.assert_close(
            torch.sort(repeat.indices, dim=-1).values,
            torch.sort(outputs.indices, dim=-1).values,
            rtol=0,
            atol=0,
        )
        if outputs.values is None:
            return
        scores = inputs.scores
        assert scores is not None
        gathered = torch.gather(scores.float(), -1, outputs.indices.long())
        if inputs.workload is not None and inputs.workload.renormalize:
            gathered = gathered / (gathered.sum(dim=-1, keepdim=True) + _RENORM_EPS)
        torch.testing.assert_close(outputs.values, gathered, rtol=1e-5, atol=1e-5)


__all__ = [
    "SUPPORTED_PATTERNS",
    "TopkInputs",
    "TopkOperator",
    "TopkOutputs",
    "TopkReference",
    "TopkWorkload",
    "get_topk_metrics",
]
