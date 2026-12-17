"""Shared MegaMHC TileLang compile options."""

from __future__ import annotations

import tilelang


MHC_K1_COMPILE_FLAGS = [
    "-fmusa-flush-denormals-to-zero",
    "-fno-signed-zeros",
    "-fno-strict-aliasing",
    "-mllvm",
    "-misched=mtgpu-max-ilp",
    "-mllvm",
    "-mtgpu-if-convert=1",
    "-mllvm",
    "-mtgpu-tiny-offset-hint=1",
    "-mllvm",
    "-mtgpu-combine-fop-instr=1",
    "-mllvm",
    "-mtgpu-load-store-2d=1",
    "-mllvm",
    "-mtgpu-enable-postra-sched=1",
]


def pre_norm_replicated_pass_configs(*, shifted: bool = False) -> dict[object, object]:
    configs: dict[object, object] = {
        tilelang.PassConfigKey.TL_DISABLE_TMA_LOWER: False,
        tilelang.PassConfigKey.TL_DISABLE_WARP_SPECIALIZED: True,
        tilelang.PassConfigKey.TL_DISABLE_INDEX_TYPE_PROMOTION: True,
        tilelang.PassConfigKey.TL_DISABLE_THREAD_STORAGE_SYNC: True,
        tilelang.PassConfigKey.TL_ENABLE_MUSA_BURST: True,
        tilelang.PassConfigKey.TL_ENABLE_REDUCE_BURST: True,
        tilelang.PassConfigKey.TL_DISABLE_SAFE_MEMORY_ACCESS: True,
    }
    if shifted:
        configs[tilelang.PassConfigKey.TL_DISABLE_SHARED_MEMORY_REUSE] = True
    return configs


__all__ = [
    "MHC_K1_COMPILE_FLAGS",
    "pre_norm_replicated_pass_configs",
]
