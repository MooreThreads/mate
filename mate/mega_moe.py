from __future__ import annotations

import math
from typing import List, Optional, Tuple, Union, cast

import torch
import torch.distributed as dist

from mate.jit.mega_moe_common import _align, _normalize_activation
from mate.jit.runtime import ffi_to_torch
from mate.jit.mega_moe import (
    MEGA_MOE_BLOCK_M as _MEGA_MOE_BLOCK_M,
)
from mate.jit.mega_moe import (
    MegaMoEKernelConfig,
    get_fp8_fp8_mega_moe_stage1_module,
    get_fp8_fp8_mega_moe_stage2_module,
    get_mega_moe_runtime_utils_module,
)
from mate.jit.mega_moe import (
    get_block_m_for_mega_moe as _get_block_m_for_mega_moe_impl,
)
from mate.jit.mega_moe_prefill import (
    PREFILL_STAGE3_NUM_THREADS,
    PrefillMegaMoEKernelConfig,
    _validate_stage1_profile_mode,
    get_prefill_stage1_module,
    get_prefill_stage2_module,
    get_prefill_stage3_module,
)
from mate.mate_runtime import resolve_num_mps


# Tuned MP31 execution thresholds and block-M tiles:
# <= 128 tokens/rank dispatches M32 persistent decode; > 128 dispatches M256 split-prefill.
MEGA_MOE_DECODE_MAX_TOKENS = 128
MEGA_MOE_PREFILL_BLOCK_M = 256

# Hardware, workspace, bitfield, and kernel-tile structural bounds:
MEGA_MOE_MIN_COMPUTE_CAPABILITY = 31  # MP31 SQMMA FP8 + TME + async barriers
MEGA_MOE_MAX_RANKS = 8  # single-node intranode MTLink P2P IPC domain
MEGA_MOE_MAX_LOCAL_EXPERTS = 1024  # 10-bit local_expert_idx in PackedTokenSrcMetadata
MEGA_MOE_SUPPORTED_ACTIVATIONS = ("swiglu", "situ")
MEGA_MOE_TOKEN_ALIGNMENT = (
    256  # symmetric workspace aligns per-rank capacity to PREFILL_BLOCK_M
)
MEGA_MOE_MAX_TOKENS_PER_RANK = (
    65536  # workspace pool and metadata token-index upper bound
)
MEGA_MOE_MAX_TOPK = 32  # 8-bit topk slot and unrolled Stage 3 combine bound
MEGA_MOE_HIDDEN_ALIGNMENT = 256  # decode Stage 2 and prefill Stage 1/2 BLOCK_N=256
MEGA_MOE_INTERMEDIATE_ALIGNMENT = (
    256  # 2-CTA Stage 1 scheduler requires even (2*inter)/256 N-tiles
)
MEGA_MOE_MAX_INTERMEDIATE_HIDDEN = (
    8192  # 64-bit uint64_t L1/L2 tile arrival bitmask (2*8192/256 = 64)
)


def _musa_compute_capability(device: Optional[int] = None) -> Optional[int]:
    musa = getattr(torch, "musa", None)
    if musa is None or not musa.is_available():
        return None
    if device is None:
        major, minor = musa.get_device_capability()
    else:
        major, minor = musa.get_device_capability(device)
    return int(major) * 10 + int(minor)


def get_mega_moe_capabilities(device: Optional[int] = None) -> dict:
    """Describe what this MATE build can run, without allocating a buffer.

    Callers should gate on this instead of on a platform name: on some builds
    the symbols exist but the current device cannot execute them.
    """
    cc = _musa_compute_capability(device)
    return {
        "available": cc is not None and cc >= MEGA_MOE_MIN_COMPUTE_CAPABILITY,
        "compute_capability": cc,
        "min_compute_capability": MEGA_MOE_MIN_COMPUTE_CAPABILITY,
        "kernel": "fp8_fp8_mega_moe",
        "formats": ("fp8_fp8",),
        "activations": MEGA_MOE_SUPPORTED_ACTIVATIONS,
        "max_ranks": MEGA_MOE_MAX_RANKS,
        "max_local_experts": MEGA_MOE_MAX_LOCAL_EXPERTS,
        "decode_block_m": _MEGA_MOE_BLOCK_M,
        "prefill_block_m": MEGA_MOE_PREFILL_BLOCK_M,
        "decode_max_tokens_per_rank": MEGA_MOE_DECODE_MAX_TOKENS,
        "fp8_dispatch_only": True,
        "token_alignment": MEGA_MOE_TOKEN_ALIGNMENT,
        "max_tokens_per_rank": MEGA_MOE_MAX_TOKENS_PER_RANK,
        "max_topk": MEGA_MOE_MAX_TOPK,
        "hidden_alignment": MEGA_MOE_HIDDEN_ALIGNMENT,
        "intermediate_alignment": MEGA_MOE_INTERMEDIATE_ALIGNMENT,
        "max_intermediate_hidden": MEGA_MOE_MAX_INTERMEDIATE_HIDDEN,
    }


def is_mega_moe_available(device: Optional[int] = None) -> bool:
    """Return ``True`` when the current device can execute Mega MoE."""
    return bool(get_mega_moe_capabilities(device)["available"])


def check_mega_moe_support(
    *,
    num_ranks: int,
    num_experts: int,
    num_topk: int,
    num_max_tokens_per_rank: int,
    hidden: int,
    intermediate_hidden: int,
    activation: str = "swiglu",
    use_fp8_dispatch: bool = True,
    num_shared_experts: int = 0,
    mma_type: Optional[str] = None,
    device: Optional[int] = None,
) -> Tuple[bool, str]:
    """Decide whether one Mega MoE call fits this build, without allocating.

    Mirrors the structural assertions of :class:`MegaMoESymmBuffer` so a
    framework can choose a backend before it builds the buffer. ``(False,
    reason)`` names the first failed requirement; ``(True, "ok")`` means the
    call is inside every documented limit.
    """
    capabilities = get_mega_moe_capabilities(device)
    if not capabilities["available"]:
        return False, (
            f"compute capability {capabilities['compute_capability']} is below "
            f"{capabilities['min_compute_capability']}"
        )
    if num_shared_experts != 0:
        return (
            False,
            f"num_shared_experts={num_shared_experts} is unsupported; fused shared experts must be 0",
        )
    if mma_type is not None and mma_type not in ("fp8xfp8", "fp8_fp8"):
        return False, f"mma_type={mma_type!r} is unsupported; expected 'fp8xfp8'"
    if num_ranks < 1 or num_ranks > capabilities["max_ranks"]:
        return False, f"num_ranks={num_ranks} is outside 1..{capabilities['max_ranks']}"
    if num_experts <= 0 or num_experts % num_ranks:
        return (
            False,
            f"{num_experts} experts are not positive and divisible by {num_ranks} ranks",
        )
    if num_experts // num_ranks > MEGA_MOE_MAX_LOCAL_EXPERTS:
        return (
            False,
            f"{num_experts // num_ranks} local experts per rank exceeds {MEGA_MOE_MAX_LOCAL_EXPERTS}",
        )
    if not use_fp8_dispatch:
        return False, "fp8 dispatch is required"
    if (
        num_max_tokens_per_rank <= 0
        or num_max_tokens_per_rank % MEGA_MOE_TOKEN_ALIGNMENT
    ):
        return False, (
            f"num_max_tokens_per_rank={num_max_tokens_per_rank} is not a positive "
            f"multiple of {MEGA_MOE_TOKEN_ALIGNMENT}"
        )
    if num_max_tokens_per_rank > MEGA_MOE_MAX_TOKENS_PER_RANK:
        return False, (
            f"num_max_tokens_per_rank={num_max_tokens_per_rank} exceeds {MEGA_MOE_MAX_TOKENS_PER_RANK}"
        )
    if num_topk < 1 or num_topk > MEGA_MOE_MAX_TOPK:
        return False, f"num_topk={num_topk} is outside 1..{MEGA_MOE_MAX_TOPK}"
    if num_topk > num_experts:
        return False, f"num_topk={num_topk} exceeds num_experts={num_experts}"
    if hidden <= 0 or hidden % MEGA_MOE_HIDDEN_ALIGNMENT:
        return (
            False,
            f"hidden={hidden} is not a positive multiple of {MEGA_MOE_HIDDEN_ALIGNMENT}",
        )
    if (
        intermediate_hidden <= 0
        or intermediate_hidden % MEGA_MOE_INTERMEDIATE_ALIGNMENT
    ):
        return False, (
            f"intermediate_hidden={intermediate_hidden} is not a positive multiple of "
            f"{MEGA_MOE_INTERMEDIATE_ALIGNMENT}"
        )
    if intermediate_hidden > MEGA_MOE_MAX_INTERMEDIATE_HIDDEN:
        return False, (
            f"intermediate_hidden={intermediate_hidden} exceeds {MEGA_MOE_MAX_INTERMEDIATE_HIDDEN}"
        )
    try:
        normalized = _normalize_activation(activation)
    except (TypeError, ValueError) as error:
        return False, f"unsupported activation {activation!r}: {error}"
    if normalized not in capabilities["activations"]:
        return (
            False,
            f"activation {normalized!r} is not in {capabilities['activations']}",
        )
    return True, "ok"


def get_block_m_for_mega_moe(
    num_ranks: int,
    num_experts: int,
    num_max_tokens_per_rank: int,
    num_tokens_or_topk: int,
    num_topk_or_mma_type: Optional[Union[int, str]] = None,
    mma_type: Optional[str] = None,
) -> int:
    """Public block-M query compatible with both 4/5-arg and 6-arg DeepGEMM callers.

    Accepts either:
    * ``(num_ranks, num_experts, num_max_tokens_per_rank, num_topk, mma_type=None)``
    * ``(num_ranks, num_experts, num_max_tokens_per_rank, num_tokens, num_topk, mma_type=None)``

    When ``num_tokens`` is supplied, returns ``32`` for decode (``<= 128``) and
    ``256`` for split-prefill (``> 128``) so ``vllm`` warmup covers both paths.
    """
    _ = mma_type
    if isinstance(num_topk_or_mma_type, int):
        num_tokens = int(num_tokens_or_topk)
        num_topk = int(num_topk_or_mma_type)
        if num_tokens > MEGA_MOE_DECODE_MAX_TOKENS:
            return MEGA_MOE_PREFILL_BLOCK_M
    else:
        num_topk = int(num_tokens_or_topk)
    return _get_block_m_for_mega_moe_impl(
        num_ranks,
        num_experts,
        num_max_tokens_per_rank,
        num_topk,
    )


def _get_prefill_worst_case_pool_tokens(
    num_ranks: int,
    num_experts: int,
    num_max_tokens_per_rank: int,
    num_topk: int,
) -> int:
    experts_per_rank = num_experts // num_ranks
    max_routes = num_ranks * num_max_tokens_per_rank * min(num_topk, experts_per_rank)
    return _align(max_routes + experts_per_rank * 255, 256)


def _resolve_prefill_pool_capacity_rows(
    num_ranks: int,
    num_experts: int,
    num_max_tokens_per_rank: int,
    num_topk: int,
    ratio: float,
) -> tuple[float, int]:
    ratio = float(ratio)
    if not math.isfinite(ratio) or ratio <= 0.0 or ratio > 1.0:
        raise ValueError("prefill_pool_capacity_ratio must be in (0, 1]")
    worst_case_rows = _get_prefill_worst_case_pool_tokens(
        num_ranks,
        num_experts,
        num_max_tokens_per_rank,
        num_topk,
    )
    return ratio, _align(math.ceil(worst_case_rows * ratio), 256)


def _validate_prefill_memory_options(
    prefill_pool_capacity_ratio: float, prefill_l1_ring: bool
) -> None:
    """Ensure the two prefill activation-pool reduction modes are exclusive."""
    if prefill_l1_ring and prefill_pool_capacity_ratio != 1.0:
        raise ValueError(
            "prefill_l1_ring and prefill_pool_capacity_ratio < 1.0 are mutually exclusive"
        )


def _resolve_prefill_l1_ring_tokens(
    enable: bool,
    num_ranks: int,
    num_topk: int,
    num_max_tokens_per_rank: int,
    prefill_num_max_pool_tokens: int,
) -> int:
    """Pick the routed L1 ring capacity automatically; 0 disables recycling.

    Two requirements drive the size:

    * Safety: grouped swizzle can visit every M block of one expert before
      releasing its first block, so the ring must be large enough that the
      previous occupant of a slot always sits in an earlier expert. Legal,
      deduplicated top-k caps one expert at ``num_ranks * tokens`` rows, i.e.
      ``ceil(num_ranks * num_max_tokens_per_rank / 256)`` blocks.
    * Throughput: measurement on Kimi K3 shapes shows the stage 1 consumer frontier drifts
      across most of the routed pool, so the ring also covers roughly twice the
      expected per-rank routed block count.

    Both stay far below the cross-rank worst-case pool. If the capacity is too
    small to fit even the safety floor, recycling is disabled instead of running
    a ring that could deadlock.
    """
    if not enable:
        return 0
    expert_blocks = (num_ranks * num_max_tokens_per_rank + 255) // 256
    routed_blocks = (num_max_tokens_per_rank * num_topk + 127) // 128
    ring_blocks = 1
    while ring_blocks < max(routed_blocks, expert_blocks):
        ring_blocks <<= 1
    capacity_blocks = prefill_num_max_pool_tokens // 256
    while ring_blocks > capacity_blocks:
        ring_blocks >>= 1
    if ring_blocks < expert_blocks:
        return 0
    return ring_blocks * 256


def _get_unified_buffer_layout(
    num_ranks: int,
    num_experts: int,
    num_max_tokens_per_rank: int,
    num_topk: int,
    hidden: int,
    intermediate_hidden: int,
    prefill_num_max_pool_tokens: int,
    prefill_l1_ring_tokens: int,
):
    utils = get_mega_moe_runtime_utils_module()
    num_bytes, slice_input_buffers = utils.get_function(
        "mega_moe_unified_get_buffer_layout"
    )(
        num_ranks,
        num_experts,
        num_max_tokens_per_rank,
        num_topk,
        hidden,
        intermediate_hidden,
        prefill_num_max_pool_tokens,
        prefill_l1_ring_tokens,
    )
    return int(num_bytes), slice_input_buffers


def _view_fp8(tensor: torch.Tensor) -> torch.Tensor:
    return tensor.reshape(-1).view(torch.float8_e4m3fn).view(tensor.shape)


class _SymmHandle:
    def __init__(self, buffer_ptrs_tensor: torch.Tensor) -> None:
        self.buffer_ptrs_tensor = buffer_ptrs_tensor

    @property
    def buffer_ptrs(self) -> List[int]:
        return [int(value) for value in self.buffer_ptrs_tensor.tolist()]


class MegaMoESymmBuffer:
    def __init__(
        self,
        group: dist.ProcessGroup,
        num_experts: int,
        num_max_tokens_per_rank: int,
        num_topk: int,
        hidden: int,
        intermediate_hidden: int,
        use_fp8_dispatch: bool = True,
        activation: str = "swiglu",
        prefill_pool_capacity_ratio: float = 1.0,
        prefill_l1_ring: bool = False,
    ) -> None:
        assert group.size() <= 8, (
            "MegaMoE symmetric buffer supports intranode groups only"
        )
        assert num_experts % group.size() == 0
        activation = _normalize_activation(activation)
        assert use_fp8_dispatch
        assert num_max_tokens_per_rank % 256 == 0
        assert num_max_tokens_per_rank <= 65536
        assert num_topk <= 32
        assert hidden % 128 == 0, "hidden must be divisible by 128"
        assert intermediate_hidden % 128 == 0, (
            "intermediate_hidden must be divisible by 128"
        )
        assert intermediate_hidden <= 8192
        prefill_pool_capacity_ratio, prefill_num_max_pool_tokens = (
            _resolve_prefill_pool_capacity_rows(
                group.size(),
                num_experts,
                num_max_tokens_per_rank,
                num_topk,
                prefill_pool_capacity_ratio,
            )
        )
        _validate_prefill_memory_options(prefill_pool_capacity_ratio, prefill_l1_ring)

        self.group = group
        self.num_experts = num_experts
        self.num_max_tokens_per_rank = num_max_tokens_per_rank
        self.num_topk = num_topk
        self.hidden = hidden
        self.intermediate_hidden = intermediate_hidden
        self.activation = activation
        self.prefill_pool_capacity_ratio = prefill_pool_capacity_ratio
        self.prefill_num_max_pool_tokens = prefill_num_max_pool_tokens
        self.prefill_l1_ring_tokens = _resolve_prefill_l1_ring_tokens(
            prefill_l1_ring,
            group.size(),
            num_topk,
            num_max_tokens_per_rank,
            prefill_num_max_pool_tokens,
        )

        num_bytes, slice_input_buffers = _get_unified_buffer_layout(
            group.size(),
            num_experts,
            num_max_tokens_per_rank,
            num_topk,
            hidden,
            intermediate_hidden,
            prefill_num_max_pool_tokens,
            self.prefill_l1_ring_tokens,
        )
        self.num_bytes = num_bytes
        utils = get_mega_moe_runtime_utils_module()
        # The owning FFI tensor frees the IPC allocation after its last view.
        self.buffer = cast(
            torch.Tensor,
            ffi_to_torch(
                utils.get_function("mega_moe_alloc_buffer")(
                    num_bytes, torch.musa.current_device()
                )
            ),
        )
        views = list(ffi_to_torch(slice_input_buffers(self.buffer)))
        for index in (0, 4, 7, 10, 12):
            views[index] = _view_fp8(views[index])
        (
            self.x,
            self.x_sf,
            self.topk_idx,
            self.topk_weights,
            self.decode_l1_acts,
            self.decode_l1_acts_sf,
            self.decode_l1_topk_weights,
            self.decode_l2_acts,
            self.decode_l2_acts_sf,
            self.decode_combine_acts,
            self.prefill_l1_acts,
            self.prefill_l1_acts_sf,
            self.prefill_l2_acts,
            self.prefill_l2_acts_sf,
            self.prefill_combine_acts,
        ) = views
        if group.size() == 1:
            ptrs = torch.tensor(
                [self.buffer.data_ptr()], dtype=torch.int64, device="cpu"
            )
        else:
            handle_size = int(utils.get_function("mega_moe_get_ipc_handle_size")())
            local_handle = torch.empty(handle_size, dtype=torch.uint8, device="cpu")
            utils.get_function("mega_moe_get_ipc_handle")(self.buffer, local_handle)

            gathered: List[Optional[bytes]] = [None] * group.size()
            dist.all_gather_object(gathered, bytes(local_handle.tolist()), group)
            handles = torch.empty(
                (group.size(), handle_size), dtype=torch.uint8, device="cpu"
            )
            for idx, handle in enumerate(gathered):
                assert handle is not None and len(handle) == handle_size
                handles[idx].copy_(
                    torch.tensor(list(handle), dtype=torch.uint8, device="cpu")
                )

            ptrs = torch.empty(group.size(), dtype=torch.int64, device="cpu")
            utils.get_function("mega_moe_open_ipc_handles")(
                handles, self.buffer, group.rank(), ptrs
            )

        self.handle = _SymmHandle(ptrs)
        self.y = None
        self.buffer.zero_()
        dist.barrier(group=group)
        torch.musa.synchronize()

    def destroy(self) -> None:
        """Collectively close IPC mappings before releasing the local buffer."""
        if getattr(self, "handle", None) is not None and self.group is not None:
            torch.musa.synchronize(self.buffer.device)
            if self.group.size() > 1:
                dist.barrier(group=self.group)
                utils = get_mega_moe_runtime_utils_module()
                utils.get_function("mega_moe_close_ipc_handles")(
                    self.handle.buffer_ptrs_tensor,
                    self.group.rank(),
                )
                dist.barrier(group=self.group)
            self.handle = None
        self.buffer = None
        self.group = None
        self.x = None
        self.x_sf = None
        self.topk_idx = None
        self.topk_weights = None
        self.decode_l1_acts = None
        self.decode_l1_acts_sf = None
        self.decode_l1_topk_weights = None
        self.decode_l2_acts = None
        self.decode_l2_acts_sf = None
        self.decode_combine_acts = None
        self.prefill_l1_acts = None
        self.prefill_l1_acts_sf = None
        self.prefill_l2_acts = None
        self.prefill_l2_acts_sf = None
        self.prefill_combine_acts = None
        self.y = None
        self.activation = None
        self.prefill_pool_capacity_ratio = None
        self.prefill_num_max_pool_tokens = None
        self.prefill_l1_ring_tokens = None


# Compatibility aliases; internal dispatch uses MegaMoESymmBuffer.
MegaMoEPrefillSymmBuffer = MegaMoESymmBuffer
SymmBuffer = MegaMoESymmBuffer
PrefillSymmBuffer = MegaMoESymmBuffer


def _resolve_activation_options(
    activation: str,
    activation_clamp: Optional[float],
    activation_alpha: Optional[float],
    activation_beta: Optional[float],
    activation_linear_beta: Optional[float],
) -> Tuple[str, float, float, float, bool, bool]:
    """Normalize both MATE and upstream ``vLLM`` ``MegaMoEActivation`` kwargs."""
    activation = _normalize_activation(activation)
    if activation_clamp is not None and (
        not math.isfinite(activation_clamp) or activation_clamp < 0.0
    ):
        raise ValueError("activation_clamp must be finite and non-negative")
    clamp_val = -1.0 if activation_clamp is None else float(activation_clamp)

    if activation == "situ":
        if activation_clamp is not None:
            raise ValueError("activation_clamp is only valid for SwiGLU")
        if activation_alpha is not None:
            # Upstream vLLM convention: activation_alpha is gate tanh beta,
            # activation_beta is optional linear tanh beta (0 disables linear).
            if activation_linear_beta is not None:
                raise ValueError(
                    "pass either (activation_alpha, activation_beta) or "
                    "(activation_beta, activation_linear_beta) for SiTU"
                )
            gate_beta = float(activation_alpha)
            lin_beta = (
                None
                if (activation_beta is None or activation_beta == 0.0)
                else float(activation_beta)
            )
        else:
            if activation_beta is None:
                raise ValueError(
                    "activation_beta (or activation_alpha) is required for SiTU"
                )
            gate_beta = float(activation_beta)
            lin_beta = (
                None
                if activation_linear_beta is None
                else float(activation_linear_beta)
            )
        if not math.isfinite(gate_beta) or gate_beta <= 0.0:
            raise ValueError("SiTU beta must be finite and positive")
        if lin_beta is not None and (not math.isfinite(lin_beta) or lin_beta <= 0.0):
            raise ValueError("SiTU linear_beta must be finite and positive")
        return (
            activation,
            clamp_val,
            gate_beta,
            -1.0 if lin_beta is None else lin_beta,
            lin_beta is not None,
            False,
        )

    # SwiGLU: gate * sigmoid(alpha * gate) * (up + beta)
    if activation_linear_beta is not None:
        raise ValueError("activation_linear_beta is only valid for SiTU")
    sw_alpha = 1.0 if activation_alpha is None else float(activation_alpha)
    sw_beta = 0.0 if activation_beta is None else float(activation_beta)
    if not (math.isfinite(sw_alpha) and math.isfinite(sw_beta)):
        raise ValueError("SwiGLU alpha and beta must be finite")
    use_sw_scale = (sw_alpha != 1.0) or (sw_beta != 0.0)
    return activation, clamp_val, sw_alpha, sw_beta, False, use_sw_scale


def _validate_activation_options(
    activation: str,
    activation_clamp: Optional[float],
    activation_beta: Optional[float],
    activation_linear_beta: Optional[float],
    activation_alpha: Optional[float] = None,
) -> str:
    resolved, *_ = _resolve_activation_options(
        activation,
        activation_clamp,
        activation_alpha,
        activation_beta,
        activation_linear_beta,
    )
    return resolved


def _kernel_config_kwargs(
    sym_buffer: MegaMoESymmBuffer, fast_math: bool, num_mps: int
) -> dict:
    major, minor = torch.musa.get_device_capability(sym_buffer.buffer.device)
    return dict(
        num_ranks=sym_buffer.group.size(),
        num_experts=sym_buffer.num_experts,
        num_max_tokens_per_rank=sym_buffer.num_max_tokens_per_rank,
        num_topk=sym_buffer.num_topk,
        hidden=sym_buffer.hidden,
        intermediate_hidden=sym_buffer.intermediate_hidden,
        num_mps=num_mps,
        fast_math=fast_math,
        cc=int(major) * 10 + int(minor),
    )


def _prefill_kernel_config(
    sym_buffer: MegaMoESymmBuffer, fast_math: bool, num_mps: Optional[int] = None
) -> PrefillMegaMoEKernelConfig:
    return PrefillMegaMoEKernelConfig(
        **_kernel_config_kwargs(
            sym_buffer, fast_math, resolve_num_mps(sym_buffer.buffer.device, num_mps)
        ),
        num_max_pool_tokens=sym_buffer.prefill_num_max_pool_tokens,
        num_l1_ring_tokens=sym_buffer.prefill_l1_ring_tokens,
    )


def _prefill_stage1(
    sym_buffer: MegaMoESymmBuffer,
    l1_weights: Tuple[torch.Tensor, torch.Tensor],
    num_tokens: int,
    num_mps: Optional[int] = None,
    fast_math: bool = True,
    activation_clamp: Optional[float] = None,
    activation: str = "swiglu",
    activation_beta: Optional[float] = None,
    activation_linear_beta: Optional[float] = None,
    profile_mode: str = "full",
    activation_alpha: Optional[float] = None,
) -> None:
    """Run the fused dispatch/GEMM/activation/FP8 prefill stage.

    Split debug modes (dispatch_only/compute_only) require a symmetric buffer
    created with prefill_l1_ring=False; only full mode supports ring recycling.
    """
    _validate_stage1_profile_mode(profile_mode, sym_buffer.prefill_l1_ring_tokens)
    weight, scale = l1_weights
    config = _prefill_kernel_config(sym_buffer, fast_math, num_mps)
    (
        activation,
        clamp_val,
        stage1_beta,
        stage1_linear_beta,
        use_situ_linear,
        use_swiglu_scale,
    ) = _resolve_activation_options(
        activation,
        activation_clamp,
        activation_alpha,
        activation_beta,
        activation_linear_beta,
    )
    name, module = get_prefill_stage1_module(
        config,
        activation=activation,
        profile_mode=profile_mode,
        use_situ_linear=use_situ_linear,
        use_swiglu_scale=use_swiglu_scale,
    )
    kernel_args = [
        sym_buffer.prefill_l1_acts,
        sym_buffer.prefill_l1_acts_sf,
        sym_buffer.prefill_l2_acts,
        sym_buffer.prefill_l2_acts_sf,
        weight,
        scale,
        sym_buffer.handle.buffer_ptrs_tensor,
        sym_buffer.group.rank(),
        num_tokens,
        clamp_val,
        stage1_beta,
        stage1_linear_beta,
    ]
    module.get_function(name)(*kernel_args)


def _prefill_stage2(
    sym_buffer: MegaMoESymmBuffer,
    l2_weights: Tuple[torch.Tensor, torch.Tensor],
    num_tokens: int,
    num_mps: Optional[int] = None,
    fast_math: bool = True,
) -> None:
    """Run tiled FP8 stage 2 and remote-store partials to each source rank."""
    l2_weight, l2_scale = l2_weights
    assert 0 <= num_tokens <= sym_buffer.num_max_tokens_per_rank
    config = _prefill_kernel_config(sym_buffer, fast_math, num_mps)
    name, module = get_prefill_stage2_module(config)
    module.get_function(name)(
        sym_buffer.prefill_l2_acts,
        sym_buffer.prefill_l2_acts_sf,
        l2_weight,
        l2_scale,
        sym_buffer.handle.buffer_ptrs_tensor,
        sym_buffer.group.rank(),
    )


def _prefill_stage3(
    sym_buffer: MegaMoESymmBuffer,
    num_tokens: int,
    num_mps: Optional[int] = None,
    num_threads: Optional[int] = None,
    output: Optional[torch.Tensor] = None,
    fast_math: bool = True,
) -> torch.Tensor:
    """Reduce remote-stored stage 2 top-k partials into source-local BF16 output."""
    if output is None:
        output = torch.empty(
            (num_tokens, sym_buffer.hidden),
            dtype=torch.bfloat16,
            device=sym_buffer.buffer.device,
        )
    else:
        assert output.dtype == torch.bfloat16 and output.is_contiguous()
        assert tuple(output.shape) == (num_tokens, sym_buffer.hidden)
        assert output.device == sym_buffer.buffer.device
    if num_threads not in (None, PREFILL_STAGE3_NUM_THREADS):
        raise ValueError(
            f"remote-store prefill stage 3 reduce uses {PREFILL_STAGE3_NUM_THREADS} threads"
        )
    if num_mps is None:
        # Stage 3 reduce is latency-bound; 2x MP oversubscription measured fastest.
        resolved_num_mps = 2 * resolve_num_mps(sym_buffer.buffer.device)
    else:
        resolved_num_mps = resolve_num_mps(sym_buffer.buffer.device, num_mps)
    config = _prefill_kernel_config(sym_buffer, fast_math, resolved_num_mps)
    name, module = get_prefill_stage3_module(config)
    module.get_function(name)(
        output,
        sym_buffer.handle.buffer_ptrs_tensor,
        sym_buffer.group.rank(),
        num_tokens,
    )
    sym_buffer.y = output
    return output


def get_symm_buffer_for_mega_moe(
    group: dist.ProcessGroup,
    num_experts: int,
    num_max_tokens_per_rank: int,
    num_topk: int,
    hidden: int,
    intermediate_hidden: int,
    use_fp8_dispatch: bool = True,
    activation: str = "swiglu",
    prefill_pool_capacity_ratio: float = 1.0,
    prefill_l1_ring: bool = False,
    num_shared_experts: int = 0,
    mma_type: Optional[str] = None,
) -> MegaMoESymmBuffer:
    """Allocate a symmetric buffer with optional prefill pool reduction.

    Values below 1.0 reduce the L1/L2 activation pools. If the actual sum of
    256-row-aligned local expert counts exceeds the resulting capacity, kernels
    may access outside the allocation; callers opting in own that risk.

    ``prefill_l1_ring`` recycles the routed L1 activation pool through an
    automatically sized ring while keeping routing metadata at the worst-case
    size. It defaults to ``False``. The ring and a pool ratio below ``1.0`` are
    mutually exclusive; enable at most one memory-saving mode at a time.
    """
    assert use_fp8_dispatch
    if num_shared_experts != 0:
        raise ValueError(
            f"MegaMoE does not support fused shared experts yet; got num_shared_experts={num_shared_experts}"
        )
    if mma_type is not None and mma_type not in ("fp8xfp8", "fp8_fp8"):
        raise ValueError(
            f"MegaMoE on MP31 supports FP8xFP8 only; got mma_type={mma_type!r}"
        )
    num_max_tokens_per_rank = _align(num_max_tokens_per_rank, 256)
    return MegaMoESymmBuffer(
        group,
        num_experts,
        num_max_tokens_per_rank,
        num_topk,
        hidden,
        intermediate_hidden,
        activation=activation,
        prefill_pool_capacity_ratio=prefill_pool_capacity_ratio,
        prefill_l1_ring=prefill_l1_ring,
    )


def _check_grouped_tensor(name: str, tensor: torch.Tensor, dtype: torch.dtype) -> None:
    assert tensor.dim() == 3, f"{name} must be a 3D grouped tensor"
    assert tensor.dtype == dtype, f"{name} must use dtype {dtype}, got {tensor.dtype}"
    assert tensor.is_contiguous(), f"{name} must be contiguous"


def _normalize_fp8_weight(tensor: torch.Tensor) -> torch.Tensor:
    """Bit-cast an ``int8`` view of FP8 weights, which is how vLLM passes them."""
    if tensor.dtype == torch.int8:
        return tensor.view(torch.float8_e4m3fn)
    return tensor


def _normalize_weight_pair(
    pair: Tuple[torch.Tensor, torch.Tensor],
) -> Tuple[torch.Tensor, torch.Tensor]:
    if isinstance(pair, tuple) and len(pair) == 2:
        return (_normalize_fp8_weight(pair[0]), pair[1])
    return pair


def _check_scale_tensor(
    name: str, tensor: torch.Tensor, expected_shape: Tuple[int, int, int]
) -> None:
    assert tensor.dim() == 3, f"{name} must be a 3D grouped scale tensor"
    assert tensor.dtype == torch.float32, (
        f"{name} must use float32 scales, got {tensor.dtype}"
    )
    assert tensor.is_contiguous(), f"{name} must be contiguous"
    assert tuple(tensor.shape) == expected_shape, (
        f"{name} shape must be {expected_shape}, got {tuple(tensor.shape)}"
    )


def _check_logical_weight_pair_for_transform(
    name: str,
    weights: Tuple[torch.Tensor, torch.Tensor],
    *,
    require_even_n: bool,
) -> Tuple[int, int, int]:
    assert isinstance(weights, tuple) and len(weights) == 2, (
        f"{name} must be a (weight, scale) tuple"
    )
    weight, scale = weights
    _check_grouped_tensor(f"{name}[0]", weight, torch.float8_e4m3fn)
    num_groups, n, k = weight.shape
    if require_even_n:
        assert n % 2 == 0, f"{name}[0] N dimension must be even for gate/up weights"
        assert n % 256 == 0, f"{name}[0] N dimension must be a multiple of 256"
    assert n % 128 == 0, f"{name}[0] N dimension must be a multiple of 128"
    assert k % 128 == 0, f"{name}[0] K dimension must be a multiple of 128"
    _check_scale_tensor(f"{name}[1]", scale, (num_groups, n // 128, k // 128))
    return num_groups, n, k


def _interleave_l1_weights(
    l1_weights: Tuple[torch.Tensor, torch.Tensor],
) -> Tuple[torch.Tensor, torch.Tensor]:
    def interleave_weight(tensor: torch.Tensor, gran: int = 64) -> torch.Tensor:
        g, n, *rest = tensor.shape
        half = n // 2
        gate = tensor[:, :half].reshape(g, half // gran, gran, *rest)
        up = tensor[:, half:].reshape(g, half // gran, gran, *rest)
        return torch.stack((gate, up), dim=2).reshape(g, n, *rest).contiguous()

    def expand_scale(scale: torch.Tensor, gran: int = 64) -> torch.Tensor:
        g, n_blocks, *rest = scale.shape
        half_blocks = n_blocks // 2
        chunks = torch.arange(0, half_blocks * 128, gran, device=scale.device)
        gate_idx = chunks // 128
        up_idx = gate_idx + half_blocks
        idx = torch.stack((gate_idx, up_idx), dim=1).reshape(-1)
        return scale.index_select(1, idx).contiguous()

    weight, scale = l1_weights
    return interleave_weight(weight), expand_scale(scale)


def transform_weights_for_mega_moe(
    l1_weights: Tuple[torch.Tensor, torch.Tensor],
    l2_weights: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
) -> Union[
    Tuple[torch.Tensor, torch.Tensor],
    Tuple[Tuple[torch.Tensor, torch.Tensor], Tuple[torch.Tensor, torch.Tensor]],
]:
    l1_weights = _normalize_weight_pair(l1_weights)
    if l2_weights is not None:
        l2_weights = _normalize_weight_pair(l2_weights)
    _check_logical_weight_pair_for_transform(
        "l1_weights", l1_weights, require_even_n=True
    )
    l1_w, l1_sf = _interleave_l1_weights(l1_weights)
    if l2_weights is None:
        return l1_w, l1_sf
    _check_logical_weight_pair_for_transform(
        "l2_weights", l2_weights, require_even_n=False
    )
    return (l1_w, l1_sf), l2_weights


def _check_transformed_mega_moe_weights(
    l1_weights: Tuple[torch.Tensor, torch.Tensor],
    l2_weights: Tuple[torch.Tensor, torch.Tensor],
    sym_buffer: MegaMoESymmBuffer,
) -> None:
    assert isinstance(l1_weights, tuple) and len(l1_weights) == 2
    assert isinstance(l2_weights, tuple) and len(l2_weights) == 2

    l1_weight, l1_scale = l1_weights
    l2_weight, l2_scale = l2_weights
    _check_grouped_tensor("l1_weights[0]", l1_weight, torch.float8_e4m3fn)
    _check_grouped_tensor("l2_weights[0]", l2_weight, torch.float8_e4m3fn)

    num_experts_per_rank = sym_buffer.num_experts // sym_buffer.group.size()
    expected_l1_shape = (
        num_experts_per_rank,
        sym_buffer.intermediate_hidden * 2,
        sym_buffer.hidden,
    )
    expected_l2_shape = (
        num_experts_per_rank,
        sym_buffer.hidden,
        sym_buffer.intermediate_hidden,
    )
    assert tuple(l1_weight.shape) == expected_l1_shape, (
        f"l1_weights[0] shape must be {expected_l1_shape}, got {tuple(l1_weight.shape)}"
    )
    assert tuple(l2_weight.shape) == expected_l2_shape, (
        f"l2_weights[0] shape must be {expected_l2_shape}, got {tuple(l2_weight.shape)}"
    )

    _check_scale_tensor(
        "l1_weights[1]",
        l1_scale,
        (
            num_experts_per_rank,
            (sym_buffer.intermediate_hidden * 2) // 64,
            sym_buffer.hidden // 128,
        ),
    )
    _check_scale_tensor(
        "l2_weights[1]",
        l2_scale,
        (
            num_experts_per_rank,
            sym_buffer.hidden // 128,
            sym_buffer.intermediate_hidden // 128,
        ),
    )


# Open issue: repeated decode calls can show non-bitwise output differences for
# small hidden/intermediate shapes (observed at H=256/I=256 with SwiGLU).
# Production H=7168/I=2048 decode and the 4K/8K Prefill path are unaffected in
# current validation; keep this note until the small-shape Stage1 behavior is
# root-caused and fixed.
def _run_decode_mega_moe(
    y: torch.Tensor,
    l1_weights: Tuple[torch.Tensor, torch.Tensor],
    l2_weights: Tuple[torch.Tensor, torch.Tensor],
    sym_buffer: MegaMoESymmBuffer,
    num_tokens: int,
    activation: str,
    activation_clamp: Optional[float],
    activation_beta: Optional[float],
    activation_linear_beta: Optional[float],
    fast_math: bool,
    activation_alpha: Optional[float] = None,
) -> None:
    config = MegaMoEKernelConfig(
        **_kernel_config_kwargs(sym_buffer, fast_math, resolve_num_mps(y.device))
    )
    (
        activation,
        clamp_val,
        stage1_beta,
        stage1_linear_beta,
        use_situ_linear,
        use_swiglu_scale,
    ) = _resolve_activation_options(
        activation,
        activation_clamp,
        activation_alpha,
        activation_beta,
        activation_linear_beta,
    )
    stage1_name, stage1_module = get_fp8_fp8_mega_moe_stage1_module(
        config,
        activation=activation,
        use_situ_linear=use_situ_linear,
        use_swiglu_scale=use_swiglu_scale,
    )
    stage1_module.get_function(stage1_name)(
        sym_buffer.decode_l1_acts,
        sym_buffer.decode_l1_acts_sf,
        sym_buffer.decode_l2_acts,
        sym_buffer.decode_l2_acts_sf,
        l1_weights[0],
        l1_weights[1],
        sym_buffer.handle.buffer_ptrs_tensor,
        sym_buffer.group.rank(),
        num_tokens,
        clamp_val,
        stage1_beta,
        stage1_linear_beta,
    )

    stage2_name, stage2_module = get_fp8_fp8_mega_moe_stage2_module(config)
    stage2_module.get_function(stage2_name)(
        sym_buffer.decode_l2_acts,
        sym_buffer.decode_l2_acts_sf,
        l2_weights[0],
        l2_weights[1],
        y,
        sym_buffer.handle.buffer_ptrs_tensor,
        sym_buffer.group.rank(),
        num_tokens,
    )


def _run_prefill_mega_moe(
    y: torch.Tensor,
    l1_weights: Tuple[torch.Tensor, torch.Tensor],
    l2_weights: Tuple[torch.Tensor, torch.Tensor],
    sym_buffer: MegaMoESymmBuffer,
    num_tokens: int,
    activation: str,
    activation_clamp: Optional[float],
    activation_beta: Optional[float],
    activation_linear_beta: Optional[float],
    fast_math: bool,
    activation_alpha: Optional[float] = None,
) -> None:
    _prefill_stage1(
        sym_buffer,
        l1_weights,
        num_tokens,
        fast_math=fast_math,
        activation_clamp=activation_clamp,
        activation=activation,
        activation_beta=activation_beta,
        activation_linear_beta=activation_linear_beta,
        activation_alpha=activation_alpha,
    )
    _prefill_stage2(
        sym_buffer,
        l2_weights,
        num_tokens,
        fast_math=fast_math,
    )
    _prefill_stage3(
        sym_buffer,
        num_tokens,
        output=y,
        fast_math=fast_math,
    )


def fp8_fp8_mega_moe(
    y: torch.Tensor,
    l1_weights: Tuple[torch.Tensor, torch.Tensor],
    l2_weights: Tuple[torch.Tensor, torch.Tensor],
    sym_buffer: MegaMoESymmBuffer,
    cumulative_local_expert_recv_stats: Optional[torch.Tensor] = None,
    recipe: Tuple[int, int, int] = (1, 1, 32),
    activation: str = "swiglu",
    activation_clamp: Optional[float] = None,
    fast_math: bool = True,
    activation_beta: Optional[float] = None,
    activation_linear_beta: Optional[float] = None,
    activation_alpha: Optional[float] = None,
    num_tokens_for_block_m: Optional[int] = None,
) -> None:
    """Run M32 decode for <=128 tokens, otherwise split-prefill stage 1/2/3."""
    assert isinstance(sym_buffer, MegaMoESymmBuffer)
    activation = _normalize_activation(activation)
    l1_weights = _normalize_weight_pair(l1_weights)
    l2_weights = _normalize_weight_pair(l2_weights)
    assert y.dim() == 2
    assert y.dtype == torch.bfloat16
    assert y.is_contiguous()
    assert y.size(1) == sym_buffer.hidden
    assert y.device == sym_buffer.buffer.device
    _check_transformed_mega_moe_weights(l1_weights, l2_weights, sym_buffer)
    if recipe != (1, 1, 32):
        raise ValueError("MegaMoE uses fixed M32 decode and M256 prefill schedules")
    num_tokens = int(y.size(0))
    if num_tokens <= 0 or num_tokens > sym_buffer.num_max_tokens_per_rank:
        raise ValueError("output token count is outside the symmetric-buffer capacity")
    _ = (cumulative_local_expert_recv_stats, num_tokens_for_block_m)
    if num_tokens <= 128:
        _run_decode_mega_moe(
            y,
            l1_weights,
            l2_weights,
            sym_buffer,
            num_tokens,
            activation,
            activation_clamp,
            activation_beta,
            activation_linear_beta,
            fast_math,
            activation_alpha=activation_alpha,
        )
        sym_buffer.y = y
        return

    _run_prefill_mega_moe(
        y,
        l1_weights,
        l2_weights,
        sym_buffer,
        num_tokens,
        activation,
        activation_clamp,
        activation_beta,
        activation_linear_beta,
        fast_math,
        activation_alpha=activation_alpha,
    )


def fp8_fp4_mega_moe(
    y: torch.Tensor,
    l1_weights: Tuple[torch.Tensor, torch.Tensor],
    l2_weights: Tuple[torch.Tensor, torch.Tensor],
    sym_buffer: MegaMoESymmBuffer,
    cumulative_local_expert_recv_stats: Optional[torch.Tensor] = None,
    recipe: Tuple[int, int, int] = (1, 1, 32),
    activation: str = "swiglu",
    activation_clamp: Optional[float] = None,
    fast_math: bool = True,
    activation_beta: Optional[float] = None,
    activation_linear_beta: Optional[float] = None,
    activation_alpha: Optional[float] = None,
    num_tokens_for_block_m: Optional[int] = None,
) -> None:
    """Unified DeepGEMM MegaMoE entrypoint used by ``vllm`` ``MEGA_MOE_MXFP8``."""
    if (
        isinstance(l1_weights, tuple)
        and len(l1_weights) == 2
        and isinstance(sym_buffer, MegaMoESymmBuffer)
        and l1_weights[0].dim() == 3
        and l1_weights[0].shape[-1] * 2 == sym_buffer.hidden
    ):
        raise NotImplementedError(
            "MATE MegaMoE on MP31 supports FP8 routed weights only, not packed FP4"
        )
    fp8_fp8_mega_moe(
        y,
        l1_weights,
        l2_weights,
        sym_buffer,
        cumulative_local_expert_recv_stats=cumulative_local_expert_recv_stats,
        recipe=recipe,
        activation=activation,
        activation_clamp=activation_clamp,
        fast_math=fast_math,
        activation_beta=activation_beta,
        activation_linear_beta=activation_linear_beta,
        activation_alpha=activation_alpha,
        num_tokens_for_block_m=num_tokens_for_block_m,
    )


def get_token_alignment_for_mega_moe() -> int:
    return MEGA_MOE_TOKEN_ALIGNMENT


__all__ = [
    "MegaMoESymmBuffer",
    "MegaMoEPrefillSymmBuffer",
    "PrefillSymmBuffer",
    "SymmBuffer",
    "check_mega_moe_support",
    "fp8_fp4_mega_moe",
    "fp8_fp8_mega_moe",
    "get_block_m_for_mega_moe",
    "get_mega_moe_capabilities",
    "get_symm_buffer_for_mega_moe",
    "get_token_alignment_for_mega_moe",
    "is_mega_moe_available",
    "transform_weights_for_mega_moe",
]
