from __future__ import annotations

import functools
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping

from jinja2 import Environment, FileSystemLoader

from ... import env as jit_env
from ...core import JitSpec, gen_jit_spec
from ...mega_moe_common import (
    MEGA_MOE_EXTRA_CFLAGS,
    MEGA_MOE_EXTRA_MUSA_CFLAGS,
    _extra_include_paths,
)
from ...utils import EXPORT_FUNC, TVM_HEADER
from .. import gemm_utils

RAGGED_MOE_W13_SWIGLU_FUNC_NAME = "ragged_moe_w13_swiglu_fp8"
RAGGED_MOE_W13_SWIGLU_MAX_EXPERTS_BUCKETS = (512, 1024, 2048, 4096)


@dataclass(frozen=True)
class RaggedMoeW13SwigluJitConfig:
    hidden: int
    intermediate_hidden: int
    has_clamp: bool
    max_experts: int
    stages: int = 2
    group_m: int = 4


_template_env = Environment(
    loader=FileSystemLoader((gemm_utils.gemm_template_dir / "deep_gemm").as_posix()),
    keep_trailing_newline=True,
)


def select_max_experts_bucket(num_experts: int) -> int:
    for bucket in RAGGED_MOE_W13_SWIGLU_MAX_EXPERTS_BUCKETS:
        if num_experts <= bucket:
            return bucket
    raise ValueError(
        f"num_experts={num_experts} exceeds maximum supported "
        f"{RAGGED_MOE_W13_SWIGLU_MAX_EXPERTS_BUCKETS[-1]}"
    )


def _validate_jit_config(config: RaggedMoeW13SwigluJitConfig) -> None:
    if config.hidden < 128 or config.hidden % 128 != 0:
        raise ValueError(
            f"hidden must be a positive multiple of 128, got {config.hidden}"
        )
    if config.intermediate_hidden < 128 or config.intermediate_hidden % 128 != 0:
        raise ValueError(
            "intermediate_hidden must be a positive multiple of 128, "
            f"got {config.intermediate_hidden}"
        )
    if config.max_experts not in RAGGED_MOE_W13_SWIGLU_MAX_EXPERTS_BUCKETS:
        raise ValueError(
            f"max_experts must be one of {RAGGED_MOE_W13_SWIGLU_MAX_EXPERTS_BUCKETS}, "
            f"got {config.max_experts}"
        )
    if config.stages < 2:
        raise ValueError(f"stages must be >= 2, got {config.stages}")
    if config.group_m < 1:
        raise ValueError(f"group_m must be >= 1, got {config.group_m}")


def _dispatch_name(config: RaggedMoeW13SwigluJitConfig) -> str:
    return (
        "mate_jit_mp31_ragged_moe_w13_swiglu_fp8"
        f"_h{config.hidden}_ih{config.intermediate_hidden}"
        f"_clamp{int(config.has_clamp)}_e{config.max_experts}"
        f"_s{config.stages}_gm{config.group_m}"
    )


def _generated_source_path(dispatch_name: str) -> Path:
    return jit_env.MATE_GEN_SRC_DIR / "deep_gemm" / f"{dispatch_name}.mu"


def _render_source(config: RaggedMoeW13SwigluJitConfig) -> str:
    render_config: Mapping[str, object] = {
        "func_name": RAGGED_MOE_W13_SWIGLU_FUNC_NAME,
        "hidden": config.hidden,
        "intermediate_hidden": config.intermediate_hidden,
        "has_clamp": config.has_clamp,
        "max_experts": config.max_experts,
        "stages": config.stages,
        "group_m": config.group_m,
    }
    return (
        TVM_HEADER
        + _template_env.get_template("ragged_moe_w13_swiglu_fp8_kern.j2").render(
            render_config
        )
        + EXPORT_FUNC.render(render_config)
    )


def gen_ragged_moe_w13_swiglu_spec(config: RaggedMoeW13SwigluJitConfig) -> JitSpec:
    _validate_jit_config(config)
    dispatch_name = _dispatch_name(config)
    source_path = _generated_source_path(dispatch_name)
    return gen_jit_spec(
        name=dispatch_name,
        sources=[source_path],
        generated_sources={source_path: _render_source(config)},
        extra_cflags=list(MEGA_MOE_EXTRA_CFLAGS),
        extra_cuda_cflags=list(MEGA_MOE_EXTRA_MUSA_CFLAGS),
        extra_include_paths=_extra_include_paths(),
    )


@functools.cache
def _load_ragged_moe_w13_swiglu_module(config: RaggedMoeW13SwigluJitConfig):
    return gen_ragged_moe_w13_swiglu_spec(config).build_and_load()


def get_ragged_moe_w13_swiglu_module(
    hidden: int,
    intermediate_hidden: int,
    has_clamp: bool,
    num_experts: int,
    *,
    stages: int = 2,
    group_m: int = 4,
):
    config = RaggedMoeW13SwigluJitConfig(
        hidden=int(hidden),
        intermediate_hidden=int(intermediate_hidden),
        has_clamp=bool(has_clamp),
        max_experts=select_max_experts_bucket(int(num_experts)),
        stages=int(stages),
        group_m=int(group_m),
    )
    return _load_ragged_moe_w13_swiglu_module(config)


__all__ = [
    "RAGGED_MOE_W13_SWIGLU_FUNC_NAME",
    "RAGGED_MOE_W13_SWIGLU_MAX_EXPERTS_BUCKETS",
    "RaggedMoeW13SwigluJitConfig",
    "gen_ragged_moe_w13_swiglu_spec",
    "get_ragged_moe_w13_swiglu_module",
    "select_max_experts_bucket",
]
