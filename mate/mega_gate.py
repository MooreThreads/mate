# SPDX-License-Identifier: Apache-2.0
"""Fused DeepGEMM-compatible ``bf16_mega_gate`` router for MP31.

Matches the exact call contract and output ordering of ``deep_gemm.bf16_mega_gate``
expected by upstream ``vLLM`` (``vllm/utils/deep_gemm.py``,
``vllm/model_executor/warmup/deep_gemm_warmup.py``) and ``deepinfer``:

* Positional/keyword signature:
  ``bf16_mega_gate(x, weight, num_topk, use_shared_as_routed=False,
  num_shared_experts=0, routed_scaling_factor=1.0, ep_rank=0,
  scoring_func="sqrtsoftplus", ..., out=(topk_idx, topk_weights))``
* Returns ``(topk_idx, topk_weights)`` (``int64``, ``float32``), writing directly
  into ``out=(topk_idx, topk_weights)`` when provided so graph capture owns the
  output buffers.
* Supports ``"sqrtsoftplus"`` (DeepSeek-V4 / V4.1), ``"sigmoid"`` (DeepSeek-V3 /
  Kimi / ``MAGI-2``), and ``"softmax"``, with ``bias`` replaced by ``image_bias``
  where ``image_token_mask`` is True, hash-routing override via
  ``fix_routing_mask`` + ``unmapped_topk_idx``, top-k renormalization, optional
  shared-expert slots, and EPLB ``to_physical_map`` / ``logical_count`` mapping.
* Executes on MUSA via a dual-regime pipeline: Split-K Triton GEMM for small
  decode batches (``M < 64``) and FP32-output ``mate.gemm.bmm(..., backend="mudnn")``
  Tensor-Core GEMM for ``M >= 64`` (both supporting BF16/FP16 weights directly
  and FP32 weights via exact 3-term ``BF16x3`` decomposition), followed by a
  fused scoring, top-k, hash-routing, renormalization, and EPLB epilogue.
"""

from __future__ import annotations

from typing import Dict, Optional, Tuple

import torch

try:
    import triton
    import triton.language as tl

    _HAS_TRITON = True
except ImportError:  # pragma: no cover
    _HAS_TRITON = False

__all__ = [
    "MEGA_GATE_MAX_EXPERTS",
    "MEGA_GATE_MAX_TOPK",
    "MEGA_GATE_MIN_COMPUTE_CAPABILITY",
    "MEGA_GATE_SUPPORTED_SCORING_FUNCS",
    "bf16_mega_gate",
    "check_mega_gate_support",
    "get_bf16_mega_gate_config",
    "get_mega_gate_capabilities",
    "is_mega_gate_available",
]

MEGA_GATE_SUPPORTED_SCORING_FUNCS = ("sqrtsoftplus", "sigmoid", "softmax")
MEGA_GATE_MIN_COMPUTE_CAPABILITY = 31
MEGA_GATE_MAX_EXPERTS = 1024
MEGA_GATE_MAX_TOPK = 32
_TARGET_MPS = 64
_EPLB_PRIME = 23333

_SCORING_TO_ID = {
    "sqrtsoftplus": 0,
    "sigmoid": 1,
    "softmax": 2,
}


def _musa_compute_capability(device: Optional[int] = None) -> Optional[int]:
    musa = getattr(torch, "musa", None)
    if musa is None or not musa.is_available():
        return None
    if device is None:
        device = musa.current_device()
    major, minor = musa.get_device_capability(device)
    return int(major) * 10 + int(minor)


def get_mega_gate_capabilities(device: Optional[int] = None) -> dict:
    """Describe ``bf16_mega_gate`` device and shape capabilities."""
    cc = _musa_compute_capability(device)
    return {
        "available": (
            _HAS_TRITON and cc is not None and cc >= MEGA_GATE_MIN_COMPUTE_CAPABILITY
        ),
        "compute_capability": cc,
        "min_compute_capability": MEGA_GATE_MIN_COMPUTE_CAPABILITY,
        "scoring_funcs": MEGA_GATE_SUPPORTED_SCORING_FUNCS,
        "max_experts": MEGA_GATE_MAX_EXPERTS,
        "max_topk": MEGA_GATE_MAX_TOPK,
        "weight_dtypes": (torch.bfloat16, torch.float16, torch.float32),
    }


def is_mega_gate_available(device: Optional[int] = None) -> bool:
    """Return ``True`` when the fused MUSA Mega Gate kernel can execute."""
    return bool(get_mega_gate_capabilities(device)["available"])


def get_bf16_mega_gate_config(
    num_tokens: int,
    hidden_size: int,
    num_experts: int,
    num_topk: int,
) -> Dict[str, int]:
    """Return the bucketed kernel configuration for ``vllm`` warmup deduplication."""
    _ = num_topk
    if num_tokens <= 16:
        block_m = 16
    elif num_tokens <= 64:
        block_m = 32
    else:
        block_m = 64

    block_n = 64 if num_experts <= 128 else 128
    if hidden_size >= 64:
        block_k = 64
    else:
        block_k = 16
        while block_k < max(16, hidden_size):
            block_k <<= 1

    m_tiles = max(1, (max(num_tokens, 1) + block_m - 1) // block_m)
    n_tiles = max(1, (max(num_experts, 1) + block_n - 1) // block_n)
    k_tiles = max(1, (max(hidden_size, 1) + block_k - 1) // block_k)
    base_ctas = m_tiles * n_tiles
    split_k = 1
    if base_ctas < _TARGET_MPS and k_tiles > 1:
        desired = max(1, _TARGET_MPS // base_ctas)
        while split_k * 2 <= min(desired, 16, k_tiles):
            split_k *= 2

    return {
        "block_m": block_m,
        "block_n": block_n,
        "block_k": block_k,
        "split_k": split_k,
        "num_warps": 4,
    }


def check_mega_gate_support(
    *,
    x: torch.Tensor,
    weight: torch.Tensor,
    num_topk: int,
    scoring_func: str = "sqrtsoftplus",
    num_shared_experts: int = 0,
    use_shared_as_routed: bool = False,
    device: Optional[int] = None,
) -> Tuple[bool, str]:
    """Return ``(True, 'ok')`` when the fused MUSA Mega Gate kernel supports the call."""
    if scoring_func not in MEGA_GATE_SUPPORTED_SCORING_FUNCS:
        return (
            False,
            f"scoring_func {scoring_func!r} is not one of {MEGA_GATE_SUPPORTED_SCORING_FUNCS}",
        )
    if x.ndim != 2 or weight.ndim != 2:
        return (
            False,
            f"expected 2-D x and weight, got {tuple(x.shape)} and {tuple(weight.shape)}",
        )
    if x.shape[1] != weight.shape[1]:
        return (
            False,
            f"hidden size {x.shape[1]} does not match gate weight {weight.shape[1]}",
        )
    num_experts, hidden_size = weight.shape
    if not 0 < num_topk <= num_experts:
        return False, f"top-k {num_topk} is outside 1..{num_experts}"
    shared_slots = int(num_shared_experts) if use_shared_as_routed else 0
    if shared_slots < 0 or (use_shared_as_routed and shared_slots not in (0, 1, 2)):
        return False, f"unsupported shared expert count {num_shared_experts}"
    if num_topk + shared_slots > MEGA_GATE_MAX_TOPK:
        return (
            False,
            f"physical top-k {num_topk + shared_slots} exceeds {MEGA_GATE_MAX_TOPK}",
        )
    if num_experts > MEGA_GATE_MAX_EXPERTS:
        return (
            False,
            f"num_experts={num_experts} exceeds {MEGA_GATE_MAX_EXPERTS}",
        )
    if hidden_size < 16:
        return False, f"hidden_size={hidden_size} is below Tensor-Core minimum 16"
    if not _HAS_TRITON:
        return False, "Triton is not importable in this build"
    if x.device.type != "musa" or weight.device != x.device:
        return (
            False,
            f"fused Mega Gate requires matching musa tensors, got {x.device} and {weight.device}",
        )
    if x.dtype not in (torch.bfloat16, torch.float16):
        return False, f"x must be bfloat16 or float16, got {x.dtype}"
    if weight.dtype not in (torch.bfloat16, torch.float16, torch.float32):
        return (
            False,
            f"weight must be bfloat16, float16, or float32, got {weight.dtype}",
        )
    resolved_dev = x.device.index if device is None else device
    cc = _musa_compute_capability(resolved_dev)
    if cc is None or cc < MEGA_GATE_MIN_COMPUTE_CAPABILITY:
        return (
            False,
            f"compute capability {cc} is below {MEGA_GATE_MIN_COMPUTE_CAPABILITY}",
        )
    return True, "ok"


if _HAS_TRITON:

    @triton.jit
    def _split_fp32_weight_to_bf16x3_kernel(
        w_ptr,
        out_ptr,
        n_elems,
        BLOCK: tl.constexpr,
    ):
        pid = tl.program_id(0).to(tl.int64)
        n_i64 = n_elems + (pid * 0)
        offs = pid * BLOCK + tl.arange(0, BLOCK)
        mask = offs < n_i64
        w_f32 = tl.load(w_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        w_hi = w_f32.to(tl.bfloat16)
        r1 = w_f32 - w_hi.to(tl.float32)
        w_mid = r1.to(tl.bfloat16)
        w_lo = (r1 - w_mid.to(tl.float32)).to(tl.bfloat16)
        tl.store(out_ptr + offs, w_hi, mask=mask)
        tl.store(out_ptr + n_i64 + offs, w_mid, mask=mask)
        tl.store(out_ptr + 2 * n_i64 + offs, w_lo, mask=mask)

    @triton.jit
    def _mega_gate_gemm_kernel(
        x_ptr,
        w_ptr,
        out_ptr,
        M,
        N,
        K,
        stride_xm,
        stride_xk,
        stride_wn,
        stride_wk,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_K: tl.constexpr,
        SPLIT_K: tl.constexpr,
        EVEN_K: tl.constexpr,
        WEIGHT_IS_FP32: tl.constexpr,
    ):
        pid_m = tl.program_id(0)
        pid_n = tl.program_id(1)
        pid_s = tl.program_id(2)

        offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        mask_m = offs_m < M
        mask_n = offs_n < N

        total_k_tiles = (K + BLOCK_K - 1) // BLOCK_K
        tiles_per_split = total_k_tiles // SPLIT_K
        rem_tiles = total_k_tiles % SPLIT_K
        tile_start = pid_s * tiles_per_split + tl.minimum(pid_s, rem_tiles)
        tile_count = tiles_per_split + (pid_s < rem_tiles).to(tl.int32)

        acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
        x_row_ptrs = x_ptr + offs_m[:, None].to(tl.int64) * stride_xm
        w_row_ptrs = w_ptr + offs_n[:, None].to(tl.int64) * stride_wn

        for kt in range(0, tile_count):
            offs_k = (tile_start + kt) * BLOCK_K + tl.arange(0, BLOCK_K)
            if EVEN_K:
                x_tile = tl.load(
                    x_row_ptrs + offs_k[None, :].to(tl.int64) * stride_xk,
                    mask=mask_m[:, None],
                    other=0.0,
                )
                w_tile = tl.load(
                    w_row_ptrs + offs_k[None, :].to(tl.int64) * stride_wk,
                    mask=mask_n[:, None],
                    other=0.0,
                )
            else:
                mask_k = offs_k < K
                x_tile = tl.load(
                    x_row_ptrs + offs_k[None, :].to(tl.int64) * stride_xk,
                    mask=mask_m[:, None] & mask_k[None, :],
                    other=0.0,
                )
                w_tile = tl.load(
                    w_row_ptrs + offs_k[None, :].to(tl.int64) * stride_wk,
                    mask=mask_n[:, None] & mask_k[None, :],
                    other=0.0,
                )

            if WEIGHT_IS_FP32:
                x_bf16 = x_tile.to(tl.bfloat16)
                w_f32 = w_tile.to(tl.float32)
                w_hi = w_f32.to(tl.bfloat16)
                r1 = w_f32 - w_hi.to(tl.float32)
                w_mid = r1.to(tl.bfloat16)
                w_lo = (r1 - w_mid.to(tl.float32)).to(tl.bfloat16)
                acc = tl.dot(x_bf16, tl.trans(w_hi), acc)
                acc = tl.dot(x_bf16, tl.trans(w_mid), acc)
                acc = tl.dot(x_bf16, tl.trans(w_lo), acc)
            else:
                acc = tl.dot(x_tile, tl.trans(w_tile), acc)

        out_base = (pid_s.to(tl.int64) * M + offs_m.to(tl.int64))[:, None] * N + offs_n[
            None, :
        ].to(tl.int64)
        tl.store(out_ptr + out_base, acc, mask=mask_m[:, None] & mask_n[None, :])

    @triton.jit
    def _mega_gate_epilogue_kernel(
        logits_part_ptr,
        bias_ptr,
        image_bias_ptr,
        image_mask_ptr,
        valid_mask_ptr,
        fix_mask_ptr,
        unmapped_ptr,
        to_physical_ptr,
        logical_count_ptr,
        out_idx_ptr,
        out_weights_ptr,
        scores_out_ptr,
        M,
        unmapped_stride_m,
        unmapped_stride_k,
        phys_stride_0,
        out_idx_stride_m,
        out_idx_stride_k,
        out_w_stride_m,
        out_w_stride_k,
        routed_scaling_factor,
        norm_eps,
        ep_rank,
        E: tl.constexpr,
        BLOCK_E: tl.constexpr,
        SPLIT_K: tl.constexpr,
        NUM_TOPK: tl.constexpr,
        NUM_SHARED: tl.constexpr,
        BLOCK_K_OUT: tl.constexpr,
        SCORING_MODE: tl.constexpr,
        RENORMALIZE: tl.constexpr,
        HAS_BIAS: tl.constexpr,
        HAS_IMAGE: tl.constexpr,
        HAS_VALID_MASK: tl.constexpr,
        HAS_FIX_ROUTING: tl.constexpr,
        WRITE_UNMAPPED: tl.constexpr,
        HAS_EPLB: tl.constexpr,
        HAS_SCORES_OUT: tl.constexpr,
        THREE_WAY_FP32: tl.constexpr,
    ):
        row = tl.program_id(0).to(tl.int64)
        e_offs = tl.arange(0, BLOCK_E)
        e_mask = e_offs < E
        k_offs = tl.arange(0, BLOCK_K_OUT)
        total_k: tl.constexpr = NUM_TOPK + NUM_SHARED
        k_out_mask = k_offs < total_k

        if HAS_VALID_MASK:
            is_valid = tl.load(valid_mask_ptr + row).to(tl.int1)
            if not is_valid:
                if WRITE_UNMAPPED:
                    tl.store(
                        unmapped_ptr
                        + row * unmapped_stride_m
                        + k_offs * unmapped_stride_k,
                        tl.full((BLOCK_K_OUT,), -1, dtype=tl.int64),
                        mask=k_offs < NUM_TOPK,
                    )
                tl.store(
                    out_idx_ptr + row * out_idx_stride_m + k_offs * out_idx_stride_k,
                    tl.full((BLOCK_K_OUT,), -1, dtype=tl.int64),
                    mask=k_out_mask,
                )
                tl.store(
                    out_weights_ptr + row * out_w_stride_m + k_offs * out_w_stride_k,
                    tl.zeros((BLOCK_K_OUT,), dtype=tl.float32),
                    mask=k_out_mask,
                )
                if HAS_SCORES_OUT:
                    tl.store(
                        scores_out_ptr + row * E + e_offs,
                        tl.zeros((BLOCK_E,), dtype=tl.float32),
                        mask=e_mask,
                    )
                return

        if THREE_WAY_FP32:
            base3 = row * (3 * E) + e_offs
            logits = (
                tl.load(logits_part_ptr + base3, mask=e_mask, other=0.0)
                + tl.load(logits_part_ptr + base3 + E, mask=e_mask, other=0.0)
                + tl.load(logits_part_ptr + base3 + 2 * E, mask=e_mask, other=0.0)
            )
        else:
            logits = tl.zeros((BLOCK_E,), dtype=tl.float32)
            m_i64 = M + (row * 0)
            for s in tl.static_range(SPLIT_K):
                logits += tl.load(
                    logits_part_ptr + (s * m_i64 + row) * E + e_offs,
                    mask=e_mask,
                    other=0.0,
                )

        if SCORING_MODE == 0:
            sp = tl.where(logits > 20.0, logits, tl.log(1.0 + tl.exp(logits)))
            scores_vec = tl.sqrt(sp)
        elif SCORING_MODE == 1:
            scores_vec = tl.sigmoid(logits)
        else:
            l_masked = tl.where(e_mask, logits, -float("inf"))
            l_max = tl.max(l_masked, axis=0)
            ex = tl.where(e_mask, tl.exp(l_masked - l_max), 0.0)
            scores_vec = ex / tl.sum(ex, axis=0)

        if HAS_SCORES_OUT:
            tl.store(scores_out_ptr + row * E + e_offs, scores_vec, mask=e_mask)

        if HAS_BIAS:
            eff_bias = tl.load(bias_ptr + e_offs, mask=e_mask, other=0.0).to(tl.float32)
        else:
            eff_bias = tl.zeros((BLOCK_E,), dtype=tl.float32)

        if HAS_IMAGE:
            is_img = tl.load(image_mask_ptr + row).to(tl.int1)
            img_b = tl.load(image_bias_ptr + e_offs, mask=e_mask, other=0.0).to(
                tl.float32
            )
            eff_bias = tl.where(is_img, img_b, eff_bias)

        sel_ids = tl.zeros((BLOCK_K_OUT,), dtype=tl.int64)
        sel_w = tl.zeros((BLOCK_K_OUT,), dtype=tl.float32)

        use_fixed = (
            tl.load(fix_mask_ptr + row).to(tl.int1) if HAS_FIX_ROUTING else False
        )
        if use_fixed:
            fixed_ids = tl.load(
                unmapped_ptr + row * unmapped_stride_m + k_offs * unmapped_stride_k,
                mask=k_offs < NUM_TOPK,
                other=0,
            ).to(tl.int64)
            for slot in tl.static_range(NUM_TOPK):
                fid = tl.sum(tl.where(k_offs == slot, fixed_ids, 0), axis=0)
                fw = tl.sum(tl.where(e_offs == fid, scores_vec, 0.0), axis=0)
                is_slot = k_offs == slot
                sel_ids = tl.where(is_slot, fid, sel_ids)
                sel_w = tl.where(is_slot, fw, sel_w)
        else:
            current = tl.where(e_mask, scores_vec + eff_bias, -float("inf"))
            current = tl.where(current == current, current, -1.0e30)
            for slot in tl.static_range(NUM_TOPK):
                max_val = tl.max(current, axis=0)
                cand = tl.where(current == max_val, e_offs, E)
                win_id = tl.min(cand, axis=0).to(tl.int64)
                win_w = tl.sum(tl.where(e_offs == win_id, scores_vec, 0.0), axis=0)
                is_slot = k_offs == slot
                sel_ids = tl.where(is_slot, win_id, sel_ids)
                sel_w = tl.where(is_slot, win_w, sel_w)
                current = tl.where(e_offs == win_id, -float("inf"), current)
            if WRITE_UNMAPPED:
                tl.store(
                    unmapped_ptr + row * unmapped_stride_m + k_offs * unmapped_stride_k,
                    sel_ids,
                    mask=k_offs < NUM_TOPK,
                )

        if RENORMALIZE:
            w_sum = tl.sum(tl.where(k_offs < NUM_TOPK, sel_w, 0.0), axis=0)
            denom = w_sum + norm_eps
            denom = tl.where(denom > 0.0, denom, 1.0)
            r_scale = routed_scaling_factor / denom
        else:
            r_scale = routed_scaling_factor
        sel_w = tl.where(k_offs < NUM_TOPK, sel_w * r_scale, sel_w)

        if NUM_SHARED > 0:
            is_shared = (k_offs >= NUM_TOPK) & (k_offs < total_k)
            shared_id = (E + (k_offs - NUM_TOPK)).to(tl.int64)
            sel_ids = tl.where(is_shared, shared_id, sel_ids)
            sel_w = tl.where(is_shared, 1.0, sel_w)

        if HAS_EPLB:
            num_dups = tl.load(
                logical_count_ptr + sel_ids, mask=k_out_mask, other=1
            ).to(tl.int64)
            dup_idx = (ep_rank + row * _EPLB_PRIME) % num_dups
            phys_ids = tl.load(
                to_physical_ptr + sel_ids * phys_stride_0 + dup_idx,
                mask=k_out_mask,
                other=-1,
            ).to(tl.int64)
            sel_ids = tl.where(k_out_mask, phys_ids, sel_ids)

        tl.store(
            out_idx_ptr + row * out_idx_stride_m + k_offs * out_idx_stride_k,
            sel_ids,
            mask=k_out_mask,
        )
        tl.store(
            out_weights_ptr + row * out_w_stride_m + k_offs * out_w_stride_k,
            sel_w,
            mask=k_out_mask,
        )


def _compute_scores_torch(logits: torch.Tensor, scoring_func: str) -> torch.Tensor:
    if scoring_func == "sqrtsoftplus":
        return torch.sqrt(torch.nn.functional.softplus(logits))
    if scoring_func == "softmax":
        return torch.softmax(logits, dim=-1, dtype=torch.float32)
    if scoring_func == "sigmoid":
        return torch.sigmoid(logits)
    raise ValueError(
        f"scoring_func {scoring_func!r} is not one of {MEGA_GATE_SUPPORTED_SCORING_FUNCS}"
    )


def _stable_topk_torch(choice: torch.Tensor, num_topk: int) -> torch.Tensor:
    """Select ``num_topk`` experts, breaking exact score ties by smallest index."""
    num_tokens, num_experts = choice.shape
    work = torch.where(
        torch.isnan(choice), torch.full_like(choice, -1.0e30), choice
    ).clone()
    expert_ids = torch.arange(
        num_experts, device=choice.device, dtype=torch.int64
    ).unsqueeze(0)
    selected = torch.empty(
        (num_tokens, num_topk), device=choice.device, dtype=torch.int64
    )
    for slot in range(num_topk):
        max_val = work.amax(dim=-1, keepdim=True)
        cand = torch.where(work == max_val, expert_ids, num_experts)
        winner = cand.amin(dim=-1)
        selected[:, slot] = winner
        work.scatter_(1, winner.unsqueeze(-1), -float("inf"))
    return selected


def _bf16_mega_gate_torch(
    x: torch.Tensor,
    weight: torch.Tensor,
    num_topk: int,
    *,
    shared_slots: int,
    routed_scaling_factor: float,
    ep_rank: int,
    scoring_func: str,
    mask: Optional[torch.Tensor],
    bias: Optional[torch.Tensor],
    image_bias: Optional[torch.Tensor],
    image_token_mask: Optional[torch.Tensor],
    fix_routing_mask: Optional[torch.Tensor],
    to_physical_map: Optional[torch.Tensor],
    logical_count: Optional[torch.Tensor],
    unmapped_topk_idx: Optional[torch.Tensor],
    force_random: Optional[torch.Tensor],
    renormalize: bool,
    norm_eps: float,
    topk_idx_out: torch.Tensor,
    topk_weights_out: torch.Tensor,
    scores_out: Optional[torch.Tensor],
) -> Tuple[torch.Tensor, torch.Tensor]:
    num_tokens, _ = x.shape
    num_experts = weight.shape[0]
    physical_topk = num_topk + shared_slots

    logits = torch.matmul(x.to(torch.float32), weight.to(torch.float32).t())
    scores = _compute_scores_torch(logits, scoring_func)
    if scores_out is not None:
        scores_out.copy_(scores)

    eff_bias = (
        bias.to(torch.float32).unsqueeze(0).expand(num_tokens, num_experts)
        if bias is not None
        else torch.zeros(
            (num_tokens, num_experts), dtype=torch.float32, device=x.device
        )
    )
    if image_bias is not None and image_token_mask is not None:
        eff_bias = torch.where(
            image_token_mask.reshape(num_tokens, 1),
            image_bias.to(torch.float32).unsqueeze(0),
            eff_bias,
        )

    routed_ids = _stable_topk_torch(scores + eff_bias, num_topk)
    if fix_routing_mask is not None and unmapped_topk_idx is not None:
        routed_ids = torch.where(
            fix_routing_mask.reshape(num_tokens, 1),
            unmapped_topk_idx.to(torch.int64),
            routed_ids,
        )
    elif unmapped_topk_idx is not None:
        unmapped_topk_idx.copy_(routed_ids)

    routed_w = scores.gather(1, routed_ids)
    if renormalize:
        denom = routed_w.sum(dim=-1, keepdim=True) + norm_eps
        denom = torch.where(denom > 0.0, denom, torch.ones_like(denom))
        routed_w = routed_w * (routed_scaling_factor / denom)
    else:
        routed_w = routed_w * routed_scaling_factor

    if shared_slots > 0:
        shared_ids = (
            torch.arange(
                num_experts,
                num_experts + shared_slots,
                device=x.device,
                dtype=torch.int64,
            )
            .unsqueeze(0)
            .expand(num_tokens, shared_slots)
        )
        shared_w = torch.ones(
            (num_tokens, shared_slots), device=x.device, dtype=torch.float32
        )
        final_ids = torch.cat((routed_ids, shared_ids), dim=1)
        final_w = torch.cat((routed_w, shared_w), dim=1)
    else:
        final_ids = routed_ids
        final_w = routed_w

    if to_physical_map is not None and logical_count is not None:
        tok_idx = torch.arange(
            num_tokens, device=x.device, dtype=torch.int64
        ).unsqueeze(1)
        dups = logical_count.to(torch.int64)[final_ids]
        dup_col = (int(ep_rank) + tok_idx * _EPLB_PRIME) % dups
        final_ids = to_physical_map.to(torch.int64)[final_ids, dup_col]

    if force_random is not None:
        fr_mask = force_random.reshape(num_tokens)
        if bool(fr_mask.any()):
            total_phys = (
                int(logical_count.sum().item())
                if logical_count is not None
                else num_experts + shared_slots
            )
            gen = torch.Generator(device="cpu").manual_seed(int(ep_rank) + 1337)
            for row in torch.nonzero(fr_mask, as_tuple=False).flatten().tolist():
                perm = torch.randperm(total_phys, generator=gen)[:physical_topk].to(
                    device=x.device, dtype=torch.int64
                )
                rw = torch.rand(
                    (physical_topk,), generator=gen, dtype=torch.float32
                ).to(device=x.device)
                final_ids[row] = perm
                final_w[row] = rw
                if unmapped_topk_idx is not None and fix_routing_mask is None:
                    unmapped_topk_idx[row] = -1
                if scores_out is not None:
                    scores_out[row] = 0.0

    if mask is not None:
        inv_mask = ~mask.reshape(num_tokens, 1)
        final_ids = torch.where(inv_mask, torch.full_like(final_ids, -1), final_ids)
        final_w = torch.where(inv_mask, torch.zeros_like(final_w), final_w)
        if unmapped_topk_idx is not None and fix_routing_mask is None:
            unmapped_topk_idx.masked_fill_(~mask.reshape(num_tokens, 1), -1)
        if scores_out is not None:
            scores_out.masked_fill_(~mask.reshape(num_tokens, 1), 0.0)

    topk_idx_out.copy_(final_ids)
    topk_weights_out.copy_(final_w.to(torch.float32))
    return topk_idx_out, topk_weights_out


def bf16_mega_gate(
    x: torch.Tensor,
    weight: torch.Tensor,
    num_topk: int,
    use_shared_as_routed: bool = False,
    num_shared_experts: int = 0,
    routed_scaling_factor: float = 1.0,
    ep_rank: int = 0,
    scoring_func: str = "sqrtsoftplus",
    *,
    mask: Optional[torch.Tensor] = None,
    bias: Optional[torch.Tensor] = None,
    image_bias: Optional[torch.Tensor] = None,
    image_token_mask: Optional[torch.Tensor] = None,
    fix_routing_mask: Optional[torch.Tensor] = None,
    to_physical_map: Optional[torch.Tensor] = None,
    logical_count: Optional[torch.Tensor] = None,
    unmapped_topk_idx: Optional[torch.Tensor] = None,
    force_random: Optional[torch.Tensor] = None,
    renormalize: bool = True,
    norm_eps: float = 1.0e-20,
    out: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
    scores: Optional[torch.Tensor] = None,
    exact: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Route ``x`` through ``weight`` and return ``(topk_idx, topk_weights)``."""
    if scoring_func not in MEGA_GATE_SUPPORTED_SCORING_FUNCS:
        raise ValueError(
            f"scoring_func {scoring_func!r} is not one of {MEGA_GATE_SUPPORTED_SCORING_FUNCS}"
        )
    if x.ndim != 2 or weight.ndim != 2:
        raise ValueError(
            f"expected 2-D x and weight, got {tuple(x.shape)} and {tuple(weight.shape)}"
        )
    num_tokens, hidden_size = x.shape
    num_experts, weight_hidden = weight.shape
    if hidden_size != weight_hidden:
        raise ValueError(
            f"hidden size {hidden_size} does not match gate weight {weight_hidden}"
        )
    if not 0 < num_topk <= num_experts:
        raise ValueError(f"top-k {num_topk} is outside 1..{num_experts}")
    if (to_physical_map is None) != (logical_count is None):
        raise ValueError("to_physical_map and logical_count must be provided together")
    if fix_routing_mask is not None and unmapped_topk_idx is None:
        raise ValueError("fix_routing_mask requires unmapped_topk_idx")

    shared_slots = int(num_shared_experts) if use_shared_as_routed else 0
    if shared_slots < 0 or (use_shared_as_routed and shared_slots not in (0, 1, 2)):
        raise ValueError(f"unsupported num_shared_experts={num_shared_experts}")
    physical_topk = num_topk + shared_slots

    if out is None:
        topk_idx = torch.empty(
            (num_tokens, physical_topk), dtype=torch.int64, device=x.device
        )
        topk_weights = torch.empty(
            (num_tokens, physical_topk), dtype=torch.float32, device=x.device
        )
    else:
        topk_idx, topk_weights = out
        if (
            topk_idx.shape != (num_tokens, physical_topk)
            or topk_idx.dtype != torch.int64
        ):
            raise ValueError(
                f"out[0] must be int64 {(num_tokens, physical_topk)}, "
                f"got {topk_idx.dtype} {tuple(topk_idx.shape)}"
            )
        if (
            topk_weights.shape != (num_tokens, physical_topk)
            or topk_weights.dtype != torch.float32
        ):
            raise ValueError(
                f"out[1] must be float32 {(num_tokens, physical_topk)}, "
                f"got {topk_weights.dtype} {tuple(topk_weights.shape)}"
            )

    if num_tokens == 0:
        return topk_idx, topk_weights

    supported, _ = check_mega_gate_support(
        x=x,
        weight=weight,
        num_topk=num_topk,
        scoring_func=scoring_func,
        num_shared_experts=num_shared_experts,
        use_shared_as_routed=use_shared_as_routed,
    )
    if exact or not supported or force_random is not None:
        return _bf16_mega_gate_torch(
            x,
            weight,
            num_topk,
            shared_slots=shared_slots,
            routed_scaling_factor=float(routed_scaling_factor),
            ep_rank=int(ep_rank),
            scoring_func=scoring_func,
            mask=mask,
            bias=bias,
            image_bias=image_bias,
            image_token_mask=image_token_mask,
            fix_routing_mask=fix_routing_mask,
            to_physical_map=to_physical_map,
            logical_count=logical_count,
            unmapped_topk_idx=unmapped_topk_idx,
            force_random=force_random,
            renormalize=bool(renormalize),
            norm_eps=float(norm_eps),
            topk_idx_out=topk_idx,
            topk_weights_out=topk_weights,
            scores_out=scores,
        )

    three_way_fp32 = False
    if num_tokens >= 64:
        from mate.gemm import bmm as _mate_bmm

        split_k = 1
        x_c = x if x.stride(-1) == 1 else x.contiguous()
        if weight.dtype == torch.float32:
            x_bf16 = x_c if x_c.dtype == torch.bfloat16 else x_c.to(torch.bfloat16)
            w_f32_c = weight if weight.is_contiguous() else weight.contiguous()
            n_elems = num_experts * hidden_size
            w_bf16x3 = torch.empty(
                (3 * num_experts, hidden_size),
                dtype=torch.bfloat16,
                device=x.device,
            )
            _split_fp32_weight_to_bf16x3_kernel[(triton.cdiv(n_elems, 512),)](
                w_f32_c,
                w_bf16x3,
                n_elems,
                BLOCK=512,
                num_warps=4,
            )
            logits_part = torch.empty(
                (1, num_tokens, 3 * num_experts),
                dtype=torch.float32,
                device=x.device,
            )
            _mate_bmm(
                x_bf16.unsqueeze(0),
                w_bf16x3.unsqueeze(0),
                logits_part,
                trans_a=False,
                trans_b=True,
                backend="mudnn",
            )
            three_way_fp32 = True
        else:
            w_c = (
                weight
                if (weight.dtype == x_c.dtype and weight.stride(-1) == 1)
                else weight.to(x_c.dtype).contiguous()
            )
            logits_part = torch.empty(
                (1, num_tokens, num_experts),
                dtype=torch.float32,
                device=x.device,
            )
            _mate_bmm(
                x_c.unsqueeze(0),
                w_c.unsqueeze(0),
                logits_part,
                trans_a=False,
                trans_b=True,
                backend="mudnn",
            )
    else:
        cfg = get_bf16_mega_gate_config(num_tokens, hidden_size, num_experts, num_topk)
        block_m = cfg["block_m"]
        block_n = cfg["block_n"]
        block_k = cfg["block_k"]
        split_k = cfg["split_k"]

        logits_part = torch.empty(
            (split_k, num_tokens, num_experts), dtype=torch.float32, device=x.device
        )
        grid_gemm = (
            triton.cdiv(num_tokens, block_m),
            triton.cdiv(num_experts, block_n),
            split_k,
        )
        _mega_gate_gemm_kernel[grid_gemm](
            x,
            weight,
            logits_part,
            num_tokens,
            num_experts,
            hidden_size,
            x.stride(0),
            x.stride(1),
            weight.stride(0),
            weight.stride(1),
            BLOCK_M=block_m,
            BLOCK_N=block_n,
            BLOCK_K=block_k,
            SPLIT_K=split_k,
            EVEN_K=(hidden_size % block_k == 0),
            WEIGHT_IS_FP32=(weight.dtype == torch.float32),
            num_warps=cfg["num_warps"],
            num_stages=2,
        )

    has_bias = bias is not None
    has_image = image_bias is not None and image_token_mask is not None
    has_valid_mask = mask is not None
    has_fix = fix_routing_mask is not None and unmapped_topk_idx is not None
    write_unmapped = fix_routing_mask is None and unmapped_topk_idx is not None
    has_eplb = to_physical_map is not None and logical_count is not None
    has_scores_out = scores is not None

    dummy = logits_part
    bias_c = bias.contiguous() if has_bias else dummy
    img_bias_c = image_bias.contiguous() if has_image else dummy
    img_mask_c = image_token_mask.contiguous() if has_image else dummy
    valid_mask_c = mask.contiguous() if has_valid_mask else dummy
    fix_mask_c = fix_routing_mask.contiguous() if has_fix else dummy
    if unmapped_topk_idx is not None:
        unmapped_buf = unmapped_topk_idx
        unmapped_sm = unmapped_topk_idx.stride(0)
        unmapped_sk = unmapped_topk_idx.stride(1)
    else:
        unmapped_buf = topk_idx
        unmapped_sm = 0
        unmapped_sk = 0

    if has_eplb:
        phys_c = to_physical_map.contiguous()
        lcnt_c = logical_count.contiguous()
        phys_s0 = phys_c.stride(0)
    else:
        phys_c = topk_idx
        lcnt_c = topk_idx
        phys_s0 = 0

    scores_c = scores if has_scores_out else dummy
    block_e = max(16, triton.next_power_of_2(num_experts))
    block_k_out = max(8, triton.next_power_of_2(physical_topk))
    epi_warps = 2 if block_e <= 256 else 4

    _mega_gate_epilogue_kernel[(num_tokens,)](
        logits_part,
        bias_c,
        img_bias_c,
        img_mask_c,
        valid_mask_c,
        fix_mask_c,
        unmapped_buf,
        phys_c,
        lcnt_c,
        topk_idx,
        topk_weights,
        scores_c,
        num_tokens,
        unmapped_sm,
        unmapped_sk,
        phys_s0,
        topk_idx.stride(0),
        topk_idx.stride(1),
        topk_weights.stride(0),
        topk_weights.stride(1),
        float(routed_scaling_factor),
        float(norm_eps),
        int(ep_rank),
        E=num_experts,
        BLOCK_E=block_e,
        SPLIT_K=split_k,
        NUM_TOPK=num_topk,
        NUM_SHARED=shared_slots,
        BLOCK_K_OUT=block_k_out,
        SCORING_MODE=_SCORING_TO_ID[scoring_func],
        RENORMALIZE=bool(renormalize),
        HAS_BIAS=has_bias,
        HAS_IMAGE=has_image,
        HAS_VALID_MASK=has_valid_mask,
        HAS_FIX_ROUTING=has_fix,
        WRITE_UNMAPPED=write_unmapped,
        HAS_EPLB=has_eplb,
        HAS_SCORES_OUT=has_scores_out,
        THREE_WAY_FP32=three_way_fp32,
        num_warps=epi_warps,
    )
    return topk_idx, topk_weights
