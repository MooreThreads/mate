"""
Pure MUSA C++ FlashAttention Backward (head_dim=256) for Moore Threads MTT S5000 (MP31).

ZERO TileLang / Triton / MATE runtime dependency for backward.
Compiled on-demand via `mcc 5.2.0 --offload-arch=mp_31` + MUTLASS/MuTe TME & SQMMA
into a node-local cache under `/tmp/fa256_bwd_mp31_cache`.

Modes:
  - deterministic=False, exact_fp32_atomic=False (default, A3-V15 packed 2x16b atomic):
      Up to 289 TFLOPS (57.8% @500T / 69.5% @415.6T) non-causal, 251 TFLOPS GQA causal.
  - deterministic=False, exact_fp32_atomic=True (A3-V15 exact FP32 atomic):
      Up to 282 TFLOPS (56.5% @500T / 68.0% @415.6T) with full FP32 dQ accumulation.
  - deterministic=True (A3-DET v2 2-kernel, zero atomics):
      100% bit-exact (`torch.equal`) deterministic, up to 221.5 TFLOPS effective (310 TFLOPS raw),
      beating MATE 0.2.5 deterministic on 11/11 shapes (+4% to +33%).

Layouts supported zero-copy:
  - Fixed BHSD: Q, O, dO, dQ [B, H_q, S_q, 256]; K, V, dK, dV [B, H_kv, S_kv, 256]
  - Fixed BSHD: Q, O, dO, dQ [B, S_q, H_q, 256]; K, V, dK, dV [B, S_kv, H_kv, 256]
  - Packed Varlen: Q, O, dO, dQ [total_q, H_q, 256]; K, V, dK, dV [total_k, H_kv, 256]
"""

from __future__ import annotations

import concurrent.futures
import ctypes
import fcntl
import hashlib
import math
import os
import subprocess
import threading
from pathlib import Path
from typing import Optional, Tuple

import torch

from mate.api_logging import mate_api
import torch_musa  # noqa: F401

from ._toolchain import (
    discover_musa_toolchain,
    find_csrc_root,
    find_mutlass_include,
    get_cache_dir,
)

_CSRC_DIR = find_csrc_root() / "fa256_bwd"


def _get_mcc_bin() -> str:
    env_mcc = os.environ.get("FA256_get_mcc_bin()")
    if env_mcc and Path(env_mcc).exists():
        return env_mcc
    return discover_musa_toolchain()["mcc"]


def _get_mutlass_inc() -> str:
    return str(find_mutlass_include())


def _get_cache_root() -> Path:
    env_cache = os.environ.get("FA256_BWD_CACHE_DIR")
    if env_cache:
        p = Path(env_cache)
        p.mkdir(parents=True, exist_ok=True)
        return p
    return get_cache_dir("fa256_bwd")


# Verified safe BURST_MUT128 flag set (NO -mtgpu-control-flow-mode=0!)
_MCC_FLAGS = [
    "-std=c++17",
    "-fPIC",
    "-shared",
    "--offload-arch=mp_31",
    "-Od3",
    "-O2",
    "-DNDEBUG",
    "-fmusa-flush-denormals-to-zero",
    "-fno-strict-aliasing",
    "-fno-signed-zeros",
    "-mllvm",
    "-mtgpu-alloc-shared-memory-from-zero=1",
    "-mllvm",
    "-mtgpu-combine-instr-with-burst=1",
    "-mllvm",
    "-mtgpu-enable-load-hidden=1",
    "-mllvm",
    "-mtgpu-enable-int-hidden=1",
    "-mllvm",
    "-mtgpu-enable-ldlms-opt=1",
    "-mllvm",
    "-mtgpu-load-cluster-mutation=1",
    "-mllvm",
    "-mtgpu-combine-fop-instr=1",
    "-mllvm",
    "--num-dwords-of-load-in-mutation=128",
]

_LIBS: dict[str, ctypes.CDLL] = {}
_LIB_LOCK = threading.Lock()


def _source_hash(mu_file: Path) -> str:
    h = hashlib.sha256()
    for p in (_CSRC_DIR / "fa256_bwd_common.muh", mu_file):
        h.update(p.read_bytes())
    h.update(" ".join(_MCC_FLAGS).encode("utf-8"))
    h.update(_get_mutlass_inc().encode("utf-8"))
    return h.hexdigest()[:16]


def _build_and_load(module_name: str, mu_filename: str) -> ctypes.CDLL:
    with _LIB_LOCK:
        if module_name in _LIBS:
            return _LIBS[module_name]

    mu_path = _CSRC_DIR / mu_filename
    if not mu_path.exists():
        raise FileNotFoundError(f"Missing MUSA source file: {mu_path}")

    _cache_root = _get_cache_root()
    tag = _source_hash(mu_path)
    so_path = _get_cache_root() / f"libfa256_{module_name}_{tag}.so"
    lock_path = _get_cache_root() / f"libfa256_{module_name}_{tag}.lock"

    if not so_path.exists():
        with open(lock_path, "w") as lock_f:
            fcntl.flock(lock_f.fileno(), fcntl.LOCK_EX)
            try:
                if not so_path.exists():
                    tmp_so = (
                        _get_cache_root() / f".tmp_{module_name}_{tag}_{os.getpid()}.so"
                    )
                    tc = discover_musa_toolchain()
                    sdk = tc["musa_sdk"]
                    lib_flags = [f"-L{d}" for d in tc["lib_dirs"]]
                    rpath_flags = (
                        [f"-Wl,-rpath,{':'.join(tc['lib_dirs'])}"]
                        if tc["lib_dirs"]
                        else []
                    )
                    cmd = [
                        _get_mcc_bin(),
                        f"--musa-path={sdk}",
                        "-x",
                        "musa",
                        *_MCC_FLAGS,
                        f"-I{_CSRC_DIR}",
                        f"-I{_get_mutlass_inc()}",
                        f"-I{sdk}/include",
                        str(mu_path),
                        *lib_flags,
                        *rpath_flags,
                        "-lmusart",
                        "-lmusa",
                        "-o",
                        str(tmp_so),
                    ]
                    res = subprocess.run(cmd, capture_output=True, text=True)
                    if res.returncode != 0:
                        if tmp_so.exists():
                            tmp_so.unlink(missing_ok=True)
                        raise RuntimeError(
                            f"mcc compilation failed for {mu_filename} (rc={res.returncode}):\n"
                            f"{res.stdout}\n{res.stderr}"
                        )
                    os.replace(tmp_so, so_path)
            finally:
                fcntl.flock(lock_f.fileno(), fcntl.LOCK_UN)

    lib = ctypes.CDLL(str(so_path))
    _configure_argtypes(module_name, lib)
    with _LIB_LOCK:
        _LIBS[module_name] = lib
    return lib


def _configure_argtypes(module_name: str, lib: ctypes.CDLL) -> None:
    vp = ctypes.c_void_p
    i32 = ctypes.c_int32
    i64 = ctypes.c_int64
    f32 = ctypes.c_float
    if module_name == "a3":
        sig = [vp] * 9 + [i32] * 5 + [i64] * 3 + [f32, i32, i32, i32, vp]
        for fn in ("fa256_bwd_a3_bf16", "fa256_bwd_a3_fp16"):
            f = getattr(lib, fn)
            f.argtypes = sig
            f.restype = ctypes.c_int
    elif module_name == "det":
        sig = [vp] * 9 + [i32] * 5 + [i64] * 3 + [f32, i32, i32, vp]
        for fn in ("fa256_bwd_det_bf16", "fa256_bwd_det_fp16"):
            f = getattr(lib, fn)
            f.argtypes = sig
            f.restype = ctypes.c_int
    elif module_name == "varlen":
        sig_a3 = [vp] * 11 + [i32] * 7 + [i64] * 2 + [f32, i32, i32, vp]
        sig_det = [vp] * 11 + [i32] * 7 + [i64] * 2 + [f32, i32, vp]
        for fn in ("fa256_bwd_varlen_a3_bf16", "fa256_bwd_varlen_a3_fp16"):
            f = getattr(lib, fn)
            f.argtypes = sig_a3
            f.restype = ctypes.c_int
        for fn in ("fa256_bwd_varlen_det_bf16", "fa256_bwd_varlen_det_fp16"):
            f = getattr(lib, fn)
            f.argtypes = sig_det
            f.restype = ctypes.c_int


def warmup_compile(modules: Tuple[str, ...] = ("a3", "det", "varlen")) -> None:
    """Compile selected MUSA C++ shared libraries in parallel into node-local /tmp cache."""
    mapping = {
        "a3": "fa256_bwd_a3.mu",
        "det": "fa256_bwd_det.mu",
        "varlen": "fa256_bwd_varlen.mu",
    }
    with concurrent.futures.ThreadPoolExecutor(max_workers=len(modules)) as pool:
        futs = [pool.submit(_build_and_load, m, mapping[m]) for m in modules]
        for fut in futs:
            fut.result()


def _musa_stream_ptr(device: torch.device) -> int:
    stream = torch.musa.current_stream(device)
    return int(stream.musa_stream)


def _resolve_fixed_lse_strides(
    softmax_lse: torch.Tensor, B: int, H_q: int, S_q: int
) -> Tuple[torch.Tensor, int, int, int]:
    if softmax_lse.dtype != torch.float32:
        softmax_lse = softmax_lse.to(torch.float32)
    if softmax_lse.ndim != 3:
        raise ValueError(
            f"Expected 3D softmax_lse, got shape {tuple(softmax_lse.shape)}"
        )
    if tuple(softmax_lse.shape) == (B, H_q, S_q):
        sb, sh, ss = softmax_lse.stride()
        return softmax_lse, int(sb), int(sh), int(ss)
    if tuple(softmax_lse.shape) == (B, S_q, H_q):
        sb, ss, sh = softmax_lse.stride()
        return softmax_lse, int(sb), int(sh), int(ss)
    raise ValueError(
        f"Expected softmax_lse shape ({B}, {H_q}, {S_q}) or ({B}, {S_q}, {H_q}), "
        f"got {tuple(softmax_lse.shape)}"
    )


def _resolve_varlen_lse_strides(
    softmax_lse: torch.Tensor, H_q: int, total_q: int
) -> Tuple[torch.Tensor, int, int]:
    if softmax_lse.dtype != torch.float32:
        softmax_lse = softmax_lse.to(torch.float32)
    if softmax_lse.ndim != 2:
        raise ValueError(
            f"Expected 2D varlen softmax_lse, got shape {tuple(softmax_lse.shape)}"
        )
    if tuple(softmax_lse.shape) == (H_q, total_q):
        sh, ss = softmax_lse.stride()
        return softmax_lse, int(sh), int(ss)
    if tuple(softmax_lse.shape) == (total_q, H_q):
        ss, sh = softmax_lse.stride()
        return softmax_lse, int(sh), int(ss)
    raise ValueError(
        f"Expected varlen softmax_lse shape ({H_q}, {total_q}) or ({total_q}, {H_q}), "
        f"got {tuple(softmax_lse.shape)}"
    )


@mate_api
def flash_attn_bwd_d256(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    out: torch.Tensor,
    dout: torch.Tensor,
    softmax_lse: torch.Tensor,
    *,
    causal: bool = False,
    softmax_scale: Optional[float] = None,
    deterministic: bool = False,
    exact_fp32_atomic: bool = False,
    layout: str = "bhsd",
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Fixed-length FlashAttention Backward for D=256 (MHA & GQA, BF16 & FP16).

    Args:
      layout: "bhsd" for [B, H, S, 256] or "bshd" for [B, S, H, 256] (both zero-copy).
      deterministic: If True, uses 100% bit-exact 2-kernel A3-DET v2 (zero atomics).
      exact_fp32_atomic: When deterministic=False, uses FP32 atomicAdd instead of packed 2x16b atomic.
    """
    layout_l = layout.lower()
    if layout_l not in ("bhsd", "bshd"):
        raise ValueError(f"layout must be 'bhsd' or 'bshd', got {layout!r}")
    is_bshd = layout_l == "bshd"

    if q.dtype not in (torch.bfloat16, torch.float16):
        raise ValueError(f"Only bfloat16/float16 supported, got {q.dtype}")
    if not (q.dtype == k.dtype == v.dtype == out.dtype == dout.dtype):
        raise ValueError("q, k, v, out, dout must have the same dtype")
    if q.ndim != 4 or k.ndim != 4 or v.ndim != 4:
        raise ValueError("Expected 4D tensors for fixed-length flash_attn_bwd_d256")
    if q.shape[-1] != 256 or k.shape[-1] != 256 or v.shape[-1] != 256:
        raise ValueError(f"Only head_dim=256 supported, got {q.shape[-1]}")

    q = q.contiguous()
    k = k.contiguous()
    v = v.contiguous()
    out = out.contiguous()
    dout = dout.contiguous()

    if is_bshd:
        B, S_q, H_q, _ = q.shape
        Bk, S_kv, H_kv, _ = k.shape
    else:
        B, H_q, S_q, _ = q.shape
        Bk, H_kv, S_kv, _ = k.shape

    if Bk != B or H_q % H_kv != 0:
        raise ValueError(
            f"Invalid batch/GQA shapes: q={tuple(q.shape)}, k={tuple(k.shape)}"
        )
    if (
        tuple(v.shape) != tuple(k.shape)
        or tuple(out.shape) != tuple(q.shape)
        or tuple(dout.shape) != tuple(q.shape)
    ):
        raise ValueError("Shape mismatch among q/k/v/out/dout")

    dq = torch.empty_like(q)
    dk = torch.empty_like(k)
    dv = torch.empty_like(v)
    if B == 0 or S_q == 0 or S_kv == 0:
        dq.zero_()
        dk.zero_()
        dv.zero_()
        return dq, dk, dv

    lse, lsb, lsh, lss = _resolve_fixed_lse_strides(softmax_lse, B, H_q, S_q)
    scale = (1.0 / math.sqrt(256.0)) if softmax_scale is None else float(softmax_scale)
    stream_ptr = _musa_stream_ptr(q.device)
    suf = "bf16" if q.dtype == torch.bfloat16 else "fp16"

    if deterministic:
        lib = _build_and_load("det", "fa256_bwd_det.mu")
        fn = getattr(lib, f"fa256_bwd_det_{suf}")
        rc = fn(
            q.data_ptr(),
            k.data_ptr(),
            v.data_ptr(),
            out.data_ptr(),
            dout.data_ptr(),
            lse.data_ptr(),
            dq.data_ptr(),
            dk.data_ptr(),
            dv.data_ptr(),
            B,
            H_q,
            H_kv,
            S_q,
            S_kv,
            lsb,
            lsh,
            lss,
            scale,
            int(bool(causal)),
            int(is_bshd),
            stream_ptr,
        )
    else:
        lib = _build_and_load("a3", "fa256_bwd_a3.mu")
        fn = getattr(lib, f"fa256_bwd_a3_{suf}")
        use_packed = 0 if exact_fp32_atomic else 1
        rc = fn(
            q.data_ptr(),
            k.data_ptr(),
            v.data_ptr(),
            out.data_ptr(),
            dout.data_ptr(),
            lse.data_ptr(),
            dq.data_ptr(),
            dk.data_ptr(),
            dv.data_ptr(),
            B,
            H_q,
            H_kv,
            S_q,
            S_kv,
            lsb,
            lsh,
            lss,
            scale,
            int(bool(causal)),
            use_packed,
            int(is_bshd),
            stream_ptr,
        )

    if rc != 0:
        raise RuntimeError(f"fa256_bwd failed with MUSA error code {rc}")
    return dq, dk, dv


@mate_api
def flash_attn_varlen_bwd_d256(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    out: torch.Tensor,
    dout: torch.Tensor,
    softmax_lse: torch.Tensor,
    cu_seqlens_q: torch.Tensor,
    cu_seqlens_k: torch.Tensor,
    max_seqlen_q: int,
    max_seqlen_k: int,
    *,
    causal: bool = False,
    softmax_scale: Optional[float] = None,
    deterministic: bool = False,
    exact_fp32_atomic: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Packed variable-length FlashAttention Backward for D=256 (MHA & GQA, BF16 & FP16).

    Inputs:
      q, out, dout: [total_q, H_q, 256]
      k, v:         [total_k, H_kv, 256]
      softmax_lse:  [H_q, total_q] (MATE convention) or [total_q, H_q]
      cu_seqlens_q, cu_seqlens_k: [B + 1] int32 on MUSA device
    """
    if q.dtype not in (torch.bfloat16, torch.float16):
        raise ValueError(f"Only bfloat16/float16 supported, got {q.dtype}")
    if not (q.dtype == k.dtype == v.dtype == out.dtype == dout.dtype):
        raise ValueError("q, k, v, out, dout must have the same dtype")
    if q.ndim != 3 or k.ndim != 3 or v.ndim != 3:
        raise ValueError("Expected 3D packed tensors [total_tok, H, 256]")
    if q.shape[-1] != 256 or k.shape[-1] != 256 or v.shape[-1] != 256:
        raise ValueError(f"Only head_dim=256 supported, got {q.shape[-1]}")

    q = q.contiguous()
    k = k.contiguous()
    v = v.contiguous()
    out = out.contiguous()
    dout = dout.contiguous()
    cu_q = cu_seqlens_q.to(dtype=torch.int32).contiguous()
    cu_k = cu_seqlens_k.to(dtype=torch.int32).contiguous()

    total_q, H_q, _ = q.shape
    total_k, H_kv, _ = k.shape
    B = int(cu_q.numel()) - 1
    if int(cu_k.numel()) - 1 != B or B < 0:
        raise ValueError(f"cu_seqlens length mismatch: {cu_q.shape} vs {cu_k.shape}")
    if H_q % H_kv != 0:
        raise ValueError(f"H_q={H_q} must be divisible by H_kv={H_kv}")

    dq = torch.empty_like(q)
    dk = torch.empty_like(k)
    dv = torch.empty_like(v)
    if B == 0 or (total_q == 0 and total_k == 0):
        return dq, dk, dv
    if total_q == 0:
        dk.zero_()
        dv.zero_()
        return dq, dk, dv
    if total_k == 0:
        dq.zero_()
        return dq, dk, dv

    lse, lse_sh, lse_ss = _resolve_varlen_lse_strides(softmax_lse, H_q, total_q)
    scale = (1.0 / math.sqrt(256.0)) if softmax_scale is None else float(softmax_scale)
    stream_ptr = _musa_stream_ptr(q.device)
    suf = "bf16" if q.dtype == torch.bfloat16 else "fp16"

    lib = _build_and_load("varlen", "fa256_bwd_varlen.mu")
    if deterministic:
        fn = getattr(lib, f"fa256_bwd_varlen_det_{suf}")
        rc = fn(
            q.data_ptr(),
            k.data_ptr(),
            v.data_ptr(),
            out.data_ptr(),
            dout.data_ptr(),
            lse.data_ptr(),
            dq.data_ptr(),
            dk.data_ptr(),
            dv.data_ptr(),
            cu_q.data_ptr(),
            cu_k.data_ptr(),
            B,
            H_q,
            H_kv,
            total_q,
            total_k,
            int(max_seqlen_q),
            int(max_seqlen_k),
            lse_sh,
            lse_ss,
            scale,
            int(bool(causal)),
            stream_ptr,
        )
    else:
        fn = getattr(lib, f"fa256_bwd_varlen_a3_{suf}")
        use_packed = 0 if exact_fp32_atomic else 1
        rc = fn(
            q.data_ptr(),
            k.data_ptr(),
            v.data_ptr(),
            out.data_ptr(),
            dout.data_ptr(),
            lse.data_ptr(),
            dq.data_ptr(),
            dk.data_ptr(),
            dv.data_ptr(),
            cu_q.data_ptr(),
            cu_k.data_ptr(),
            B,
            H_q,
            H_kv,
            total_q,
            total_k,
            int(max_seqlen_q),
            int(max_seqlen_k),
            lse_sh,
            lse_ss,
            scale,
            int(bool(causal)),
            use_packed,
            stream_ptr,
        )

    if rc != 0:
        raise RuntimeError(f"fa256_bwd_varlen failed with MUSA error code {rc}")
    return dq, dk, dv


# =============================================================================
# Autograd Functions (MATE MUBIN FWD when available, pure PyTorch fallback)
# =============================================================================
def _try_import_mate():
    try:
        import mate  # type: ignore

        return mate
    except ImportError:
        return None


def _pytorch_fwd_fixed_bhsd(
    q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, scale: float, causal: bool
) -> Tuple[torch.Tensor, torch.Tensor]:
    B, H_q, S_q, D = q.shape
    _, H_kv, S_kv, _ = k.shape
    rep = H_q // H_kv
    k_exp = k.repeat_interleave(rep, dim=1) if rep > 1 else k
    v_exp = v.repeat_interleave(rep, dim=1) if rep > 1 else v
    # Memory-safe Q-block online softmax fallback (no O(S^2) blowup)
    out = torch.empty_like(q)
    lse = torch.empty((B, H_q, S_q), dtype=torch.float32, device=q.device)
    blk = 256
    shift = S_kv - S_q
    k_idx = torch.arange(S_kv, device=q.device)
    for q0 in range(0, S_q, blk):
        q1 = min(S_q, q0 + blk)
        qf = q[:, :, q0:q1, :].float()
        scores = torch.matmul(qf, k_exp.float().transpose(-1, -2)) * scale
        if causal:
            q_idx = torch.arange(q0, q1, device=q.device)[:, None]
            mask = k_idx[None, :] > (q_idx + shift)
            scores = scores.masked_fill(mask[None, None, :, :], float("-inf"))
        lse_blk = torch.logsumexp(scores, dim=-1)
        probs = torch.exp(scores - lse_blk.unsqueeze(-1))
        probs = torch.nan_to_num(probs, nan=0.0)
        out[:, :, q0:q1, :] = torch.matmul(probs, v_exp.float()).to(q.dtype)
        lse[:, :, q0:q1] = lse_blk
    return out, lse


def _pytorch_fwd_varlen(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    cu_seqlens_q: torch.Tensor,
    cu_seqlens_k: torch.Tensor,
    scale: float,
    causal: bool,
) -> Tuple[torch.Tensor, torch.Tensor]:
    total_q, H_q, D = q.shape
    out = torch.zeros_like(q)
    lse = torch.full(
        (H_q, total_q), float("-inf"), dtype=torch.float32, device=q.device
    )
    cu_q = cu_seqlens_q.cpu().tolist()
    cu_k = cu_seqlens_k.cpu().tolist()
    for b in range(len(cu_q) - 1):
        qs, qe = cu_q[b], cu_q[b + 1]
        ks, ke = cu_k[b], cu_k[b + 1]
        if qs == qe or ks == ke:
            continue
        qb = q[qs:qe].transpose(0, 1).unsqueeze(0).contiguous()
        kb = k[ks:ke].transpose(0, 1).unsqueeze(0).contiguous()
        vb = v[ks:ke].transpose(0, 1).unsqueeze(0).contiguous()
        ob, lb = _pytorch_fwd_fixed_bhsd(qb, kb, vb, scale, causal)
        out[qs:qe] = ob.squeeze(0).transpose(0, 1)
        lse[:, qs:qe] = lb.squeeze(0)
    return out, lse


class FlashAttnD256Function(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        causal: bool = False,
        softmax_scale: Optional[float] = None,
        deterministic: bool = False,
        exact_fp32_atomic: bool = False,
        layout: str = "bhsd",
    ) -> torch.Tensor:
        scale = (
            (1.0 / math.sqrt(256.0)) if softmax_scale is None else float(softmax_scale)
        )
        layout_l = layout.lower()
        mate = _try_import_mate()
        if mate is not None and hasattr(mate, "flash_attn_varlen_func"):
            if layout_l == "bshd":
                out, lse = mate.flash_attn_varlen_func(
                    q.contiguous(),
                    k.contiguous(),
                    v.contiguous(),
                    softmax_scale=scale,
                    causal=causal,
                    return_softmax_lse=True,
                )
            else:
                q_bshd = q.transpose(1, 2).contiguous()
                k_bshd = k.transpose(1, 2).contiguous()
                v_bshd = v.transpose(1, 2).contiguous()
                out_bshd, lse = mate.flash_attn_varlen_func(
                    q_bshd,
                    k_bshd,
                    v_bshd,
                    softmax_scale=scale,
                    causal=causal,
                    return_softmax_lse=True,
                )
                out = out_bshd.transpose(1, 2).contiguous()
        else:
            if layout_l == "bshd":
                out_bhsd, lse = _pytorch_fwd_fixed_bhsd(
                    q.transpose(1, 2).contiguous(),
                    k.transpose(1, 2).contiguous(),
                    v.transpose(1, 2).contiguous(),
                    scale,
                    causal,
                )
                out = out_bhsd.transpose(1, 2).contiguous()
            else:
                out, lse = _pytorch_fwd_fixed_bhsd(
                    q.contiguous(), k.contiguous(), v.contiguous(), scale, causal
                )

        ctx.save_for_backward(q, k, v, out, lse)
        ctx.causal = causal
        ctx.softmax_scale = scale
        ctx.deterministic = deterministic
        ctx.exact_fp32_atomic = exact_fp32_atomic
        ctx.layout = layout_l
        return out

    @staticmethod
    def backward(ctx, dout: torch.Tensor):
        q, k, v, out, lse = ctx.saved_tensors
        dq, dk, dv = flash_attn_bwd_d256(
            q,
            k,
            v,
            out,
            dout,
            lse,
            causal=ctx.causal,
            softmax_scale=ctx.softmax_scale,
            deterministic=ctx.deterministic,
            exact_fp32_atomic=ctx.exact_fp32_atomic,
            layout=ctx.layout,
        )
        return dq, dk, dv, None, None, None, None, None


class FlashAttnVarlenD256Function(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        cu_seqlens_q: torch.Tensor,
        cu_seqlens_k: torch.Tensor,
        max_seqlen_q: int,
        max_seqlen_k: int,
        causal: bool = False,
        softmax_scale: Optional[float] = None,
        deterministic: bool = False,
        exact_fp32_atomic: bool = False,
    ) -> torch.Tensor:
        scale = (
            (1.0 / math.sqrt(256.0)) if softmax_scale is None else float(softmax_scale)
        )
        mate = _try_import_mate()
        if mate is not None and hasattr(mate, "flash_attn_varlen_func"):
            out, lse = mate.flash_attn_varlen_func(
                q.contiguous(),
                k.contiguous(),
                v.contiguous(),
                cu_seqlens_q=cu_seqlens_q,
                cu_seqlens_k=cu_seqlens_k,
                max_seqlen_q=max_seqlen_q,
                max_seqlen_k=max_seqlen_k,
                softmax_scale=scale,
                causal=causal,
                return_softmax_lse=True,
            )
        else:
            out, lse = _pytorch_fwd_varlen(
                q, k, v, cu_seqlens_q, cu_seqlens_k, scale, causal
            )

        ctx.save_for_backward(q, k, v, out, lse, cu_seqlens_q, cu_seqlens_k)
        ctx.max_seqlen_q = int(max_seqlen_q)
        ctx.max_seqlen_k = int(max_seqlen_k)
        ctx.causal = causal
        ctx.softmax_scale = scale
        ctx.deterministic = deterministic
        ctx.exact_fp32_atomic = exact_fp32_atomic
        return out

    @staticmethod
    def backward(ctx, dout: torch.Tensor):
        q, k, v, out, lse, cu_q, cu_k = ctx.saved_tensors
        dq, dk, dv = flash_attn_varlen_bwd_d256(
            q,
            k,
            v,
            out,
            dout,
            lse,
            cu_q,
            cu_k,
            ctx.max_seqlen_q,
            ctx.max_seqlen_k,
            causal=ctx.causal,
            softmax_scale=ctx.softmax_scale,
            deterministic=ctx.deterministic,
            exact_fp32_atomic=ctx.exact_fp32_atomic,
        )
        return dq, dk, dv, None, None, None, None, None, None, None, None


@mate_api
def flash_attn_d256_func(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    causal: bool = False,
    softmax_scale: Optional[float] = None,
    deterministic: bool = False,
    exact_fp32_atomic: bool = False,
    layout: str = "bhsd",
) -> torch.Tensor:
    return FlashAttnD256Function.apply(
        q, k, v, causal, softmax_scale, deterministic, exact_fp32_atomic, layout
    )


@mate_api
def flash_attn_d256_varlen_func(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    cu_seqlens_q: torch.Tensor,
    cu_seqlens_k: torch.Tensor,
    max_seqlen_q: int,
    max_seqlen_k: int,
    *,
    causal: bool = False,
    softmax_scale: Optional[float] = None,
    deterministic: bool = False,
    exact_fp32_atomic: bool = False,
) -> torch.Tensor:
    return FlashAttnVarlenD256Function.apply(
        q,
        k,
        v,
        cu_seqlens_q,
        cu_seqlens_k,
        max_seqlen_q,
        max_seqlen_k,
        causal,
        softmax_scale,
        deterministic,
        exact_fp32_atomic,
    )


# =============================================================================
# Drop-in MATE 0.2.5 Backward Monkey-Patch (supports BOTH 4D BSHD & 3D Varlen!)
# =============================================================================
_ORIG_MATE_BWD_INTERFACE = None
_MATE_PATCHED = False


def _window_is_full(window_size) -> bool:
    if window_size is None:
        return True
    wl, wr = window_size
    return (wl is None or wl < 0) and (wr is None or wr < 0)


def patch_mate_d256_bwd(
    *,
    deterministic: Optional[bool] = None,
    exact_fp32_atomic: bool = False,
) -> bool:
    """
    Monkey-patch `mate.flash_attention.tilelang.flash_attention_varlen_bwd.flashattn_varlen_bwd_interface`
    so `mate.flash_attn_varlen_func` (both 4D BSHD and 3D Varlen) uses our pure MUSA C++
    D=256 backward kernel whenever D==256 and standard full/causal attention is requested.

    Args:
      deterministic: If None, respects MATE's `deterministic` argument;
                     if True/False, forces deterministic or high-MFU 1-kernel mode.
      exact_fp32_atomic: When running non-deterministic mode, use exact FP32 atomicAdd.
    """
    global _ORIG_MATE_BWD_INTERFACE, _MATE_PATCHED
    import mate.flash_attention.tilelang.flash_attention_varlen_bwd as mate_bwd_mod  # type: ignore

    if not _MATE_PATCHED:
        _ORIG_MATE_BWD_INTERFACE = mate_bwd_mod.flashattn_varlen_bwd_interface

    orig_fn = _ORIG_MATE_BWD_INTERFACE

    def _patched_flashattn_varlen_bwd_interface(
        q,
        k,
        v,
        out,
        dout,
        softmax_lse,
        max_seqlen_q,
        max_seqlen_k,
        cu_seqlens_q=None,
        cu_seqlens_k=None,
        seqused_q=None,
        seqused_k=None,
        is_causal=False,
        window_size=(-1, -1),
        softcap=0.0,
        smscale=None,
        dtype=None,
        is_bhsd=False,
        deterministic_arg=False,
        **kwargs,
    ):
        # Support positional or keyword 'deterministic'
        det_req = kwargs.pop("deterministic", deterministic_arg)
        can_use_ours = (
            q.shape[-1] == 256
            and k.shape[-1] == 256
            and v.shape[-1] == 256
            and dout.shape[-1] == 256
            and q.dtype in (torch.bfloat16, torch.float16)
            and q.dtype == k.dtype == v.dtype == out.dtype == dout.dtype
            and seqused_q is None
            and seqused_k is None
            and (softcap is None or float(softcap) == 0.0)
            and _window_is_full(window_size)
            and len(kwargs) == 0
        )
        if can_use_ours:
            use_det = bool(det_req) if deterministic is None else bool(deterministic)
            if cu_seqlens_q is None and cu_seqlens_k is None and q.ndim == 4:
                return flash_attn_bwd_d256(
                    q,
                    k,
                    v,
                    out,
                    dout,
                    softmax_lse,
                    causal=bool(is_causal),
                    softmax_scale=smscale,
                    deterministic=use_det,
                    exact_fp32_atomic=exact_fp32_atomic,
                    layout="bhsd" if is_bhsd else "bshd",
                )
            if cu_seqlens_q is not None and cu_seqlens_k is not None and q.ndim == 3:
                return flash_attn_varlen_bwd_d256(
                    q,
                    k,
                    v,
                    out,
                    dout,
                    softmax_lse,
                    cu_seqlens_q,
                    cu_seqlens_k,
                    int(max_seqlen_q),
                    int(max_seqlen_k),
                    causal=bool(is_causal),
                    softmax_scale=smscale,
                    deterministic=use_det,
                    exact_fp32_atomic=exact_fp32_atomic,
                )

        return orig_fn(
            q,
            k,
            v,
            out,
            dout,
            softmax_lse,
            max_seqlen_q,
            max_seqlen_k,
            cu_seqlens_q=cu_seqlens_q,
            cu_seqlens_k=cu_seqlens_k,
            seqused_q=seqused_q,
            seqused_k=seqused_k,
            is_causal=is_causal,
            window_size=window_size,
            softcap=softcap,
            smscale=smscale,
            dtype=dtype,
            is_bhsd=is_bhsd,
            deterministic=det_req,
            **kwargs,
        )

    # Preserve exact parameter name `deterministic` (not `deterministic_arg`)!
    def _wrapper(
        q,
        k,
        v,
        out,
        dout,
        softmax_lse,
        max_seqlen_q,
        max_seqlen_k,
        cu_seqlens_q=None,
        cu_seqlens_k=None,
        seqused_q=None,
        seqused_k=None,
        is_causal=False,
        window_size=(-1, -1),
        softcap=0.0,
        smscale=None,
        dtype=None,
        is_bhsd=False,
        deterministic=False,
        **kwargs,
    ):
        return _patched_flashattn_varlen_bwd_interface(
            q,
            k,
            v,
            out,
            dout,
            softmax_lse,
            max_seqlen_q,
            max_seqlen_k,
            cu_seqlens_q=cu_seqlens_q,
            cu_seqlens_k=cu_seqlens_k,
            seqused_q=seqused_q,
            seqused_k=seqused_k,
            is_causal=is_causal,
            window_size=window_size,
            softcap=softcap,
            smscale=smscale,
            dtype=dtype,
            is_bhsd=is_bhsd,
            deterministic_arg=deterministic,
            **kwargs,
        )

    mate_bwd_mod.flashattn_varlen_bwd_interface = _wrapper
    _MATE_PATCHED = True
    return True


def unpatch_mate_d256_bwd() -> bool:
    """Restore original MATE backward implementation."""
    global _MATE_PATCHED
    if not _MATE_PATCHED or _ORIG_MATE_BWD_INTERFACE is None:
        return False
    import mate.flash_attention.tilelang.flash_attention_varlen_bwd as mate_bwd_mod  # type: ignore

    mate_bwd_mod.flashattn_varlen_bwd_interface = _ORIG_MATE_BWD_INTERFACE
    _MATE_PATCHED = False
    return True


warmup_fa256_bwd = warmup_compile
