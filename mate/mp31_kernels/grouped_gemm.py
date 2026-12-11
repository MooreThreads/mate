"""Pure MUSA C++ & LLVM IR Zero-Wait MoE BF16 Grouped GEMM kernels for MP31.

Provides:
  - :func:`moe_build_grouped_meta`: Builds tile schedule and expert K-offsets on GPU.
  - :func:`m_grouped_bf16_gemm_nt_mp31`: Forward/dX M-grouped BF16 GEMM (NT layout).
  - :func:`m_grouped_bf16_gemm_nn_mp31`: Backward dX/dAct M-grouped BF16 GEMM (NN layout).
  - :func:`k_grouped_bf16_gemm_tn_mp31`: Backward Wgrad K-grouped BF16 GEMM (TN layout).
  - :func:`set_moe_grid_sms`: Dynamic SM-budget control (16..60 MPs) for overlap.

Compiled from ``csrc/mp31_kernels/grouped_gemm/musa_moe_grouped_gemm_v4.mu`` using
per-kernel ``llvm-extract`` + ``llc`` schedules (``S3_PLUS`` / ``K_ILP``) with strict
``0 B`` register spill and ``0`` fake-shuffle verification.
"""

from __future__ import annotations

import concurrent.futures
import ctypes
import fcntl
import functools
import re
import shlex
import shutil
import sys
import tempfile
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import torch

from mate.api_logging import mate_api

from ._toolchain import (
    discover_musa_toolchain,
    find_csrc_root,
    get_cache_dir,
    hash_files_and_flags,
    link_dev_and_host_objects,
    parse_mtgpu_metadata,
    run_checked,
)

_BASE_LLC = "--mtgpu-alloc-shared-memory-from-zero"
_HF_LH_TO = (
    "--mtgpu-enable-hg-fence-opt=true --mtgpu-enable-load-hidden=true "
    "--mtgpu-tiny-offset-hint=true --mtgpu-enable-lsu-imm-offset=true"
)
_LLC_S3_PLUS = (
    f"{_BASE_LLC} --mtgpu-combine-fop-instr=true --mtgpu-enable-postra-sched=true "
    "--mtgpu-early-alloc-shared-for-imm=true "
    "--mtgpu-sqmma-sl-opt=false --mtgpu-memory-sched-mutation=false "
    "--mtgpu-postra-sched-max-look-ahead=64 --mtgpu-fop-reorder-scheduling=true "
    f"--mtgpu-combine-fadd-with-burst=true --mtgpu-tme-load-opt=true {_HF_LH_TO}"
)
_LLC_K_ILP = (
    f"{_BASE_LLC} --mtgpu-combine-fop-instr=true --mtgpu-enable-postra-sched=true "
    "--mtgpu-if-convert=true --mtgpu-disable-coalesce-to-wide-rc=true "
    "--mtgpu-early-alloc-shared-for-imm=true --mtgpu-sqmma-sl-opt=false "
    "--mtgpu-enable-max-ilp-scheduling-strategy=true --mtgpu-memory-sched-mutation=false "
    f"--mtgpu-postra-sched-max-look-ahead=64 {_HF_LH_TO}"
)
_LLC_GENERAL = (
    f"{_BASE_LLC} --mtgpu-enable-postra-sched=true --mtgpu-combine-fop-instr=true "
    f"--mtgpu-combine-fadd-with-burst=true --mtgpu-fop-reorder-scheduling=true {_HF_LH_TO}"
)


def _build_moe_v4_so() -> Path:
    tc = discover_musa_toolchain()
    sdk = tc["musa_sdk"]
    mbin = tc["musa_bin"]
    src = find_csrc_root() / "grouped_gemm" / "musa_moe_grouped_gemm_v4.mu"
    ir_opt = Path(__file__).resolve().parent / "_ir_passes" / "ir_opt_v6.py"

    digest = hash_files_and_flags(
        [src, ir_opt],
        [tc["mcc"], _LLC_S3_PLUS, _LLC_K_ILP, _LLC_GENERAL],
    )
    cache_dir = get_cache_dir("grouped_gemm")
    so_path = cache_dir / f"mp31_moe_grouped_gemm_v4_{digest}.so"
    if so_path.exists():
        return so_path

    lock_path = cache_dir / f"mp31_moe_grouped_gemm_v4_{digest}.lock"
    with open(lock_path, "w") as lf:
        fcntl.flock(lf.fileno(), fcntl.LOCK_EX)
        if so_path.exists():
            return so_path
        work = Path(tempfile.mkdtemp(prefix="mate_mp31_moe_v4_"))
        try:
            raw_ll = work / "raw.ll"
            pass_ll = work / "pass.ll"
            final_ll = work / "final.ll"
            run_checked(
                [
                    tc["mcc"],
                    f"--musa-path={sdk}",
                    "-x",
                    "musa",
                    "--offload-arch=mp_31",
                    "--cuda-device-only",
                    "-S",
                    "-emit-llvm",
                    "-O3",
                    "-std=c++17",
                    "-fmusa-flush-denormals-to-zero",
                    f"-I{sdk}/include",
                    str(src),
                    "-o",
                    str(raw_ll),
                ]
            )
            fake_shfl = len(
                re.findall(r"__musa_shfl|llvm\.mtgpu\.shfl", raw_ll.read_text())
            )
            if fake_shfl != 0:
                raise RuntimeError(
                    f"Unexpected fake shuffle calls in MoE v4: {fake_shfl}"
                )

            run_checked(
                [
                    sys.executable,
                    str(ir_opt),
                    str(raw_ll),
                    str(pass_ll),
                    "--passes",
                    "fix_smem_cast,scale_d_undef,ptr_attrs",
                ]
            )
            run_checked(
                [
                    f"{mbin}/opt",
                    "-S",
                    "-passes=function(sccp,gvn,instcombine,loop-mssa(licm),simplifycfg,adce)",
                    str(pass_ll),
                    "-o",
                    str(final_ll),
                ]
            )
            kernels = re.findall(
                r"define .*? mtgpu_kernel void @([^\s(]+)", final_ll.read_text()
            )

            def _compile_kernel(idx_name: Tuple[int, str]) -> Path:
                ki, kname = idx_name
                kll = work / f"k{ki}.ll"
                ko = work / f"k{ki}.o"
                run_checked(
                    [
                        f"{mbin}/llvm-extract",
                        f"--func={kname}",
                        "-S",
                        str(final_ll),
                        "-o",
                        str(kll),
                    ]
                )
                if "k_moe_k_grouped" in kname:
                    fl = _LLC_K_ILP
                elif "k_build_grouped_meta" in kname:
                    fl = _LLC_GENERAL
                else:
                    fl = _LLC_S3_PLUS
                meta_txt = run_checked(
                    [
                        f"{mbin}/llc",
                        "-march=mtgpu",
                        "-mcpu=mp_31",
                        "-O3",
                        "--mtgpu-dump-metadata",
                        "-filetype=obj",
                        *shlex.split(fl),
                        str(kll),
                        "-o",
                        str(ko),
                    ],
                    timeout=90,
                )
                metas = parse_mtgpu_metadata(meta_txt)
                for m in metas:
                    sp = int(m.get("private_memory_size", 0))
                    if sp != 0:
                        raise RuntimeError(
                            f"Register spill detected in grouped_gemm/{kname}: {sp} B"
                        )
                return ko

            objs: List[Path] = []
            with concurrent.futures.ThreadPoolExecutor(max_workers=8) as ex:
                for ko in ex.map(_compile_kernel, enumerate(kernels)):
                    objs.append(ko)

            link_dev_and_host_objects(tc, src, objs, so_path, work)
        finally:
            shutil.rmtree(work, ignore_errors=True)
    return so_path


@functools.lru_cache(maxsize=1)
def _get_lib() -> ctypes.CDLL:
    lib = ctypes.CDLL(str(_build_moe_v4_so()))
    vp, i32 = ctypes.c_void_p, ctypes.c_int
    lib.set_moe_grid_sms.argtypes = [i32]
    lib.set_moe_grid_sms.restype = None
    lib.get_moe_grid_sms.argtypes = []
    lib.get_moe_grid_sms.restype = i32
    lib.launch_moe_build_grouped_meta.argtypes = [
        vp,
        vp,
        vp,
        vp,
        vp,
        vp,
        i32,
        vp,
    ]
    lib.launch_moe_build_grouped_meta.restype = i32
    lib.launch_moe_k_grouped_bf16_tn.argtypes = [
        vp,
        vp,
        vp,
        vp,
        i32,
        i32,
        i32,
        i32,
        i32,
        vp,
    ]
    lib.launch_moe_k_grouped_bf16_tn.restype = i32
    lib.launch_moe_m_grouped_bf16_nt.argtypes = [
        vp,
        vp,
        vp,
        vp,
        vp,
        vp,
        vp,
        i32,
        i32,
        i32,
        i32,
        i32,
        vp,
    ]
    lib.launch_moe_m_grouped_bf16_nt.restype = i32
    lib.launch_moe_m_grouped_bf16_nn.argtypes = [
        vp,
        vp,
        vp,
        vp,
        vp,
        vp,
        vp,
        i32,
        i32,
        i32,
        i32,
        i32,
        vp,
    ]
    lib.launch_moe_m_grouped_bf16_nn.restype = i32
    return lib


def warmup_grouped_gemm() -> None:
    """Pre-compile and cache the MP31 MoE BF16 grouped GEMM library."""
    _get_lib()


def set_moe_grid_sms(sms: int) -> None:
    """Override active MP count (16..60) for MoE grouped GEMM launches (<=0 resets)."""
    _get_lib().set_moe_grid_sms(int(sms))


@mate_api
def moe_build_grouped_meta(
    m_sizes: torch.Tensor,
    m_pad: Optional[int] = None,
) -> Dict[str, torch.Tensor]:
    """Build GPU tile schedule and K-offsets from per-expert padded token counts.

    Parameters
    ----------
    m_sizes : torch.Tensor
        Contiguous ``int32[E]`` tensor of per-expert token counts (each aligned to 128).
    m_pad : int, optional
        Total padded token count ``sum(m_sizes)`` (computed on device if omitted).
    """
    if m_sizes.dtype != torch.int32 or not m_sizes.is_contiguous() or m_sizes.ndim != 1:
        raise ValueError("m_sizes must be a contiguous 1D int32 MUSA tensor")
    E = int(m_sizes.shape[0])
    dev = m_sizes.device
    total_m = int(m_sizes.sum().item()) if m_pad is None else int(m_pad)
    max_tiles = max(1, (total_m + 127) // 128 + E + 4)

    k_offsets = torch.empty(E + 1, dtype=torch.int32, device=dev)
    tile_e = torch.empty(max_tiles, dtype=torch.int32, device=dev)
    tile_row = torch.empty(max_tiles, dtype=torch.int32, device=dev)
    tile_valid = torch.empty(max_tiles, dtype=torch.int32, device=dev)
    d_num_m_tiles = torch.empty(1, dtype=torch.int32, device=dev)

    stream = torch.musa.current_stream(dev).musa_stream
    rc = _get_lib().launch_moe_build_grouped_meta(
        m_sizes.data_ptr(),
        k_offsets.data_ptr(),
        tile_e.data_ptr(),
        tile_row.data_ptr(),
        tile_valid.data_ptr(),
        d_num_m_tiles.data_ptr(),
        E,
        ctypes.c_void_p(stream),
    )
    if rc != 0:
        raise RuntimeError(f"launch_moe_build_grouped_meta failed with rc={rc}")
    return {
        "k_offsets": k_offsets,
        "tile_e": tile_e,
        "tile_row": tile_row,
        "tile_valid": tile_valid,
        "d_num_m_tiles": d_num_m_tiles,
    }


@mate_api
def m_grouped_bf16_gemm_nt_mp31(
    a: torch.Tensor,
    w: torch.Tensor,
    m_sizes: Optional[torch.Tensor] = None,
    *,
    meta: Optional[Dict[str, torch.Tensor]] = None,
    out: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """M-grouped BF16 GEMM (NT): ``out[row] = a[row] @ w[e].T``.

    Shapes: ``a [M_pad, K]``, ``w [E, N, K]``, ``out [M_pad, N]`` (all BF16 contiguous).
    """
    if not (a.is_contiguous() and w.is_contiguous()):
        raise ValueError("a and w must be contiguous BF16 tensors")
    if a.dtype != torch.bfloat16 or w.dtype != torch.bfloat16:
        raise TypeError("a and w must have dtype torch.bfloat16")
    M_pad, K = int(a.shape[0]), int(a.shape[1])
    E, N, Kw = int(w.shape[0]), int(w.shape[1]), int(w.shape[2])
    if Kw != K:
        raise ValueError(f"K mismatch: a={tuple(a.shape)}, w={tuple(w.shape)}")
    if meta is None:
        if m_sizes is None:
            raise ValueError("Either meta or m_sizes must be provided")
        meta = moe_build_grouped_meta(m_sizes, m_pad=M_pad)
    if out is None:
        out = torch.empty((M_pad, N), dtype=torch.bfloat16, device=a.device)

    stream = torch.musa.current_stream(a.device).musa_stream
    rc = _get_lib().launch_moe_m_grouped_bf16_nt(
        a.data_ptr(),
        w.data_ptr(),
        meta["tile_e"].data_ptr(),
        meta["tile_row"].data_ptr(),
        meta["tile_valid"].data_ptr(),
        meta["d_num_m_tiles"].data_ptr(),
        out.data_ptr(),
        E,
        M_pad,
        N,
        K,
        0,
        ctypes.c_void_p(stream),
    )
    if rc != 0:
        raise RuntimeError(f"launch_moe_m_grouped_bf16_nt failed with rc={rc}")
    return out


@mate_api
def m_grouped_bf16_gemm_nn_mp31(
    a: torch.Tensor,
    w: torch.Tensor,
    m_sizes: Optional[torch.Tensor] = None,
    *,
    meta: Optional[Dict[str, torch.Tensor]] = None,
    out: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """M-grouped BF16 GEMM (NN): ``out[row] = a[row] @ w[e]`` without transposing ``w``.

    Shapes: ``a [M_pad, K]``, ``w [E, K, N]``, ``out [M_pad, N]`` (all BF16 contiguous).
    """
    if not (a.is_contiguous() and w.is_contiguous()):
        raise ValueError("a and w must be contiguous BF16 tensors")
    if a.dtype != torch.bfloat16 or w.dtype != torch.bfloat16:
        raise TypeError("a and w must have dtype torch.bfloat16")
    M_pad, K = int(a.shape[0]), int(a.shape[1])
    E, Kw, N = int(w.shape[0]), int(w.shape[1]), int(w.shape[2])
    if Kw != K:
        raise ValueError(f"K mismatch: a={tuple(a.shape)}, w={tuple(w.shape)}")
    if meta is None:
        if m_sizes is None:
            raise ValueError("Either meta or m_sizes must be provided")
        meta = moe_build_grouped_meta(m_sizes, m_pad=M_pad)
    if out is None:
        out = torch.empty((M_pad, N), dtype=torch.bfloat16, device=a.device)

    stream = torch.musa.current_stream(a.device).musa_stream
    rc = _get_lib().launch_moe_m_grouped_bf16_nn(
        a.data_ptr(),
        w.data_ptr(),
        meta["tile_e"].data_ptr(),
        meta["tile_row"].data_ptr(),
        meta["tile_valid"].data_ptr(),
        meta["d_num_m_tiles"].data_ptr(),
        out.data_ptr(),
        E,
        M_pad,
        N,
        K,
        0,
        ctypes.c_void_p(stream),
    )
    if rc != 0:
        raise RuntimeError(f"launch_moe_m_grouped_bf16_nn failed with rc={rc}")
    return out


@mate_api
def k_grouped_bf16_gemm_tn_mp31(
    a: torch.Tensor,
    b: torch.Tensor,
    m_sizes: Optional[torch.Tensor] = None,
    *,
    meta: Optional[Dict[str, torch.Tensor]] = None,
    out: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """K-grouped BF16 GEMM (TN): ``out[e] = a[off_e:off_{e+1}].T @ b[off_e:off_{e+1}]``.

    Shapes: ``a [M_pad, M_out]``, ``b [M_pad, N_out]``, ``out [E, M_out, N_out]``.
    """
    if not (a.is_contiguous() and b.is_contiguous()):
        raise ValueError("a and b must be contiguous BF16 tensors")
    if a.dtype != torch.bfloat16 or b.dtype != torch.bfloat16:
        raise TypeError("a and b must have dtype torch.bfloat16")
    M_pad, M_out = int(a.shape[0]), int(a.shape[1])
    M_pad_b, N_out = int(b.shape[0]), int(b.shape[1])
    if M_pad != M_pad_b:
        raise ValueError(f"M_pad mismatch: a={tuple(a.shape)}, b={tuple(b.shape)}")
    if meta is None:
        if m_sizes is None:
            raise ValueError("Either meta or m_sizes must be provided")
        meta = moe_build_grouped_meta(m_sizes, m_pad=M_pad)
    E = int(meta["k_offsets"].shape[0]) - 1
    if out is None:
        out = torch.zeros((E, M_out, N_out), dtype=torch.bfloat16, device=a.device)

    stream = torch.musa.current_stream(a.device).musa_stream
    rc = _get_lib().launch_moe_k_grouped_bf16_tn(
        a.data_ptr(),
        b.data_ptr(),
        meta["k_offsets"].data_ptr(),
        out.data_ptr(),
        E,
        M_pad,
        M_out,
        N_out,
        0,
        ctypes.c_void_p(stream),
    )
    if rc != 0:
        raise RuntimeError(f"launch_moe_k_grouped_bf16_tn failed with rc={rc}")
    return out


__all__ = [
    "k_grouped_bf16_gemm_tn_mp31",
    "m_grouped_bf16_gemm_nn_mp31",
    "m_grouped_bf16_gemm_nt_mp31",
    "moe_build_grouped_meta",
    "set_moe_grid_sms",
    "warmup_grouped_gemm",
]
