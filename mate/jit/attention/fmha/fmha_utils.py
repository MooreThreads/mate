from functools import lru_cache

import torch

from ... import env as jit_env
from ....utils import ceil_div

_FP8_DTYPES = (torch.float8_e4m3fn, torch.float8_e5m2)
_ELEMENT_NAME_SUFFIX = {
    "float": "fp32",
    "mutlass::float_e4m3_t": "fp8_e4m3",
    "mutlass::float_e5m2_t": "fp8_e5m2",
    "mutlass::bfloat16_t": "bf16",
    "mutlass::half_t": "fp16",
}

FMHA_EXTRA_CUDA_CFLAGS = [
    "--prec-div=false",
    "-Od3",
    "-DNDEBUG",
    "-fno-strict-aliasing",
    "-fno-signed-zeros",
    "-mllvm",
    "-mtgpu-load-cluster-mutation=1",
    "-mllvm",
    "--num-dwords-of-load-in-mutation=64",
]


def fmha_extra_include_paths():
    return [
        jit_env.MATE_INCLUDE_DIR,
        jit_env.MATE_CSRC_DIR,
        jit_env.MUTLASS_INCLUDE_DIR,
    ]


def _resolve_mask(
    seqlen_q,
    seqlen_k,
    is_causal,
    window_size_left,
    window_size_right,
    attention_chunk=0,
):
    if window_size_left is None or window_size_left >= seqlen_k - 1:
        window_size_left = -1
    if window_size_right is None or window_size_right >= seqlen_q - 1:
        window_size_right = -1

    if is_causal:
        window_size_right = 0

    is_causal = window_size_left < 0 and window_size_right == 0 and attention_chunk == 0
    is_local = (
        window_size_left >= 0 or window_size_right >= 0 or attention_chunk >= 1
    ) and not is_causal

    # chunk
    if window_size_left < 0:
        window_size_left = seqlen_k - 1
    if window_size_right < 0:
        window_size_right = seqlen_q - 1
    if attention_chunk > 0:
        window_size_left = min(window_size_left, attention_chunk - 1)
        window_size_right = min(window_size_right, attention_chunk - 1)

    return is_causal, is_local, window_size_left, window_size_right


@lru_cache
def _roundup_headdim(headdim: int, headdim_v: int):
    # round up headdim
    if headdim <= 64:
        headdim = 64
    elif headdim <= 128:
        headdim = 128
    elif headdim <= 192:
        headdim = 192
    elif headdim <= 256:
        headdim = 256
    elif headdim <= 384:
        headdim = 384
    else:
        headdim = 512

    if headdim_v <= 64:
        headdim_v = 64
    elif headdim_v <= 128:
        headdim_v = 128
    elif headdim_v <= 192:
        headdim_v = 192
    elif headdim_v <= 256:
        headdim_v = 256
    elif headdim_v <= 384:
        headdim_v = 384
    else:
        headdim_v = 512

    return (headdim, headdim_v)


@lru_cache
def _check_enable_packgqa(m: int):
    return m <= 256


@lru_cache
def _get_tile_m(m: int, head_ratio: int, enable_packgqa: bool = None):
    enable_packgqa = (
        _check_enable_packgqa(m) if enable_packgqa is None else enable_packgqa
    )

    assert m is not None
    assert head_ratio is not None

    m = m * head_ratio if enable_packgqa else m
    if m <= 16:
        tile_m = 16
    elif m <= 32:
        tile_m = 32
    elif m <= 64:
        tile_m = 64
    elif m <= 128:
        tile_m = 128
    elif m <= 192:
        tile_m = 192
    else:
        tile_m = 256

    return tile_m, enable_packgqa


_MP31_SMEM_CAPACITY_BYTES = 192 * 1024

# Largest Q tile (rows) that beat the smaller alternatives for each TF32 head-dim
# pair on MTT S5000 (MP31). The cap lets short Q
# lengths keep their natural tile and long Q lengths stop growing once the
# extra rows cost more occupancy than they save. Pairs not listed fall back to
# the conservative 32-row tile.
_MP31_TF32_TILE_M_CAP = {
    (64, 64): 128,
    (128, 128): 192,
    (192, 128): 128,
    (256, 256): 64,
}

# TF32 head-dim pairs where a two-stage K/V pipeline measured faster than a
# single stage. These pairs are bandwidth bound and the second stage does not
# cost resident CTAs; narrower heads prefer one stage for the extra occupancy.
_MP31_TF32_TWO_STAGE_PAIRS = {
    (128, 512),
    (192, 384),
    (384, 64),
}


@lru_cache
def _get_mp31_qv_smem_bytes(
    tile_m: int,
    tile_n: int,
    headdim: int,
    headdim_v: int,
    element_size: int,
    stages: int,
):
    """Estimated MP31 Qv shared storage in bytes for one pipeline stage count."""
    smem_q = tile_m * headdim
    smem_qv = tile_m * headdim_v
    smem_k = tile_n * headdim * stages
    smem_v_for_qv = tile_n * headdim_v * stages
    smem_p = tile_m * tile_n
    smem_v_for_pv = tile_n * headdim_v * stages
    return (
        smem_q + smem_qv + smem_k + smem_v_for_qv + smem_p + smem_v_for_pv
    ) * element_size


def _get_qv_stages_by_smem(
    tile_m: int, tile_n: int, headdim: int, headdim_v: int, element_size: int
):
    size = _get_mp31_qv_smem_bytes(tile_m, tile_n, headdim, headdim_v, element_size, 2)
    return (2, 2) if size <= _MP31_SMEM_CAPACITY_BYTES else (1, 1)


def round_multiple(x, m):
    return (x + m - 1) // m * m


@lru_cache
def _get_fwd_kernel_config(
    m: int,
    head_ratio: int,
    headdim: int,
    headdim_v: int,
    element_size: int,
    enable_packgqa: bool = None,
    has_qv: bool = False,
    is_fp8: bool = False,
    is_high_regpressure: bool = False,
    is_causal: bool = False,
):
    packgqa_alignment = 128 // (element_size * 8)
    if headdim % packgqa_alignment != 0 or headdim_v % packgqa_alignment != 0:
        enable_packgqa = False
    headdim, headdim_v = _roundup_headdim(headdim, headdim_v)

    candidate_tile_m, enable_packgqa = _get_tile_m(m, head_ratio, enable_packgqa)
    if is_fp8:
        candidate_tile_m = max(candidate_tile_m, 32)
    tile_head_dim = 0

    if is_fp8 and has_qv:
        tile_m = min(candidate_tile_m, 32)
        tile_n = 128
        stages_k, stages_v = _get_qv_stages_by_smem(
            tile_m, tile_n, headdim, headdim_v, element_size
        )
    elif element_size == 2:
        tile_n = 64
        if has_qv:
            match (headdim, headdim_v):
                case (64, 64):
                    tile_m, stages_k, stages_v = min(candidate_tile_m, 256), 4, 4
                case (64, 128):
                    tile_m, stages_k, stages_v = min(candidate_tile_m, 256), 1, 1
                case (64, 256):
                    tile_m, stages_k, stages_v = min(candidate_tile_m, 128), 1, 1
                case (64, 512):
                    tile_m = min(candidate_tile_m, 128)
                    stages_k, stages_v, tile_head_dim = (
                        (4, 4, 64) if tile_m > 32 else (1, 1, 0)
                    )
                case (128, 128):
                    tile_m, stages_k, stages_v = min(candidate_tile_m, 192), 1, 1
                case (192, 128):
                    tile_m, stages_k, stages_v = min(candidate_tile_m, 128), 1, 1
                case _:
                    assert False, f"Add QV config for headdim {headdim}-{headdim_v}"
        else:
            match (headdim, headdim_v):
                case (64, 64):
                    tile_m, stages_k, stages_v = min(candidate_tile_m, 256), 2, 2
                case (64, 256):
                    tile_m, stages_k, stages_v = min(candidate_tile_m, 256), 3, 3
                case (64, 512):
                    tile_m = min(candidate_tile_m, 128)
                    stages_k, stages_v, tile_head_dim = (
                        (4, 4, 64) if tile_m > 32 else (1, 1, 0)
                    )
                case (128, 128):
                    tile_m, stages_k, stages_v = min(candidate_tile_m, 256), 3, 3
                case (192, 128) | (192, 192):
                    tile_m, stages_k, stages_v = min(candidate_tile_m, 256), 1, 1
                case (256, 256):
                    tile_m, stages_k, stages_v = min(candidate_tile_m, 192), 1, 1
                case (384, 384):
                    tile_m = min(candidate_tile_m, 128)
                    stages_k, stages_v, tile_head_dim = (
                        (4, 4, 128) if tile_m > 32 else (1, 1, 0)
                    )
                case (512, 512):
                    tile_m = min(candidate_tile_m, 128)
                    stages_k, stages_v, tile_head_dim = (
                        (3, 3, 128) if tile_m > 32 else (1, 1, 0)
                    )
                case _:
                    assert False, f"Add config for headdim {headdim}-{headdim_v}"
    elif element_size == 4:  # TF32: FP32 storage, TF32 MMA
        # MP31's permuted TME K load moves one (MMA atom N = 8 x 128-bit vector)
        # block per instruction; for 4-byte elements that fixes tile_n to 32.
        tile_n = 32
        if has_qv:
            # Q, Qv, K, V and the transposed V are all live at once, so only
            # small Q tiles fit the 192 KiB limit; keep the historic 32-row tile
            # and let the shared-storage budget pick the K/V pipeline depth.
            tile_m = 32
            stages_k, stages_v = _get_qv_stages_by_smem(
                tile_m, tile_n, headdim, headdim_v, element_size
            )
            if (
                _get_mp31_qv_smem_bytes(
                    tile_m, tile_n, headdim, headdim_v, element_size, stages_k
                )
                > _MP31_SMEM_CAPACITY_BYTES
            ):
                raise ValueError(
                    "MP31 TF32 shared storage exceeds 192 KiB for "
                    f"tile_m={tile_m}, tile_n={tile_n}, headdim={headdim}, "
                    f"headdim_v={headdim_v}, has_qv=True"
                )
        elif (headdim, headdim_v) == (512, 512):
            # Q/K/V for 512-wide heads cannot coexist in 192 KiB, so the kernel
            # walks the head dimension in chunks and reuses K/V storage. The
            # reused-operand pipeline requires two V stages on PH1.
            tile_m = min(max(candidate_tile_m, 32), 64)
            stages_k, stages_v, tile_head_dim = 2, 2, 128
        else:
            # Measured on MTT S5000 (MP31): TF32 prefers the largest Q tile that
            # keeps enough CTAs resident, with a single K/V pipeline stage. Row
            # counts are physical (packed heads included) so packgqa requests are
            # judged by their packed tile length, not by the raw Q length.
            packed_q = m * head_ratio if enable_packgqa else m
            cap = _MP31_TF32_TILE_M_CAP.get((headdim, headdim_v), 32)
            if (headdim, headdim_v) == (128, 128):
                if packed_q <= 256:
                    # Short Q is occupancy bound on this pair: 32 rows win.
                    cap = 32
                elif is_causal:
                    # Causal work is halved, so a 64-row tile balances the
                    # skipped blocks against K/V re-reads better than 192.
                    cap = 64
            # TF32 has no 16-row MMA atom: the shortest legal tile is 32 rows,
            # which also covers packed GQA requests with <=16 packed rows.
            tile_m = max(32, min(candidate_tile_m, cap))
            stages = 2 if (headdim, headdim_v) in _MP31_TF32_TWO_STAGE_PAIRS else 1
            stages_k = stages_v = stages

    if is_fp8 and not has_qv:
        match (headdim, headdim_v, is_high_regpressure):
            case (
                (64, 64, _) | (128, 128, False) | (192, 128, False) | (192, 192, False)
            ):
                tile_m = min(candidate_tile_m, 256)
                tile_n = 128
                stages_k = 2
                stages_v = 2
            case (256, 256, False):
                tile_m = min(candidate_tile_m, 192)
                tile_n = 128
                stages_k = 1
                stages_v = 1
            case (
                (128, 128, True)
                | (192, 128, True)
                | (192, 192, True)
                | (256, 256, True)
                | (384, 384, _)
            ):
                tile_m = min(candidate_tile_m, 128)
                tile_n = 128
                stages_k = 1
                stages_v = 1
            case (512, 512, _):
                tile_m = min(candidate_tile_m, 32)
                tile_n = 128
                stages_k = 1
                stages_v = 1
            case _:
                assert False, f"Add FP8 config for headdim {headdim}-{headdim_v}"

    multi_chunk = tile_head_dim > 0
    consumers_qk = consumers_pv = ceil_div(tile_m, 32 if multi_chunk else 64)

    return (
        tile_m,
        tile_n,
        stages_k,
        stages_v,
        headdim,
        headdim_v,
        consumers_qk,
        consumers_pv,
        tile_head_dim,
        enable_packgqa,
    )
