"""Build the native DeepSelect hot-path bridge."""

from __future__ import annotations

import functools

from mate.jit import env as jit_env
from mate.jit.core import JitSpec, gen_jit_spec


def gen_topk_deepselect_bridge_spec() -> JitSpec:
    flags = ["-O2", "-DNDEBUG", "-fno-strict-aliasing"]
    if tuple(jit_env.MATE_MUSA_ARCH_LIST) == ("mp31",):
        flags.append("-DMATE_INDEXER_TME_MP31=1")
    return gen_jit_spec(
        "topk_deepselect_bridge",
        [
            jit_env.MATE_CSRC_DIR / "topk_indexer.mu",
            jit_env.MATE_CSRC_DIR / "topk_deepselect_bridge.mu",
        ],
        extra_cuda_cflags=flags,
        extra_include_paths=[
            jit_env.MATE_INCLUDE_DIR,
            jit_env.MATE_CSRC_DIR,
            jit_env.MUTLASS_INCLUDE_DIR,
        ],
    )


@functools.cache
def get_topk_deepselect_bridge_module():
    return gen_topk_deepselect_bridge_spec().build_and_load()
