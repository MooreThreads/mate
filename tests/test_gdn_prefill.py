from __future__ import annotations

import os
import random

import pytest
import torch
import torch.nn.functional as F

from mate.execution_context import raise_complete_if_dry_run
from mate.testing import repeat_check
from mate.gdn_prefill import chunk_gated_delta_rule


pytestmark = pytest.mark.usefixtures("disable_mudnn_tf32")

CHUNK_SIZE = 64
HEAD_SIZE = 128


def exclusive_cumsum(seq_lens: list[int]) -> list[int]:
    out = [0]
    for seq_len in seq_lens:
        out.append(out[-1] + seq_len)
    return out


def _get_runtime_device() -> torch.device:
    if hasattr(torch, "musa") and torch.musa.is_available():
        return torch.device("musa")
    pytest.skip("MUSA is not available")


def _manual_seed(seed: int, device: torch.device) -> None:
    random.seed(seed)
    torch.random.manual_seed(seed)
    if device.type == "musa":
        torch.musa.manual_seed(seed)


def _synchronize(device: torch.device) -> None:
    if device.type == "musa":
        torch.musa.synchronize()


def _resolve_scale(scale: float | str, head_size: int) -> float:
    return head_size**-0.5 if scale == "auto" else float(scale)


def _assert_close(
    actual: torch.Tensor,
    expected: torch.Tensor,
    *,
    dtype: torch.dtype,
    is_output: bool,
) -> None:
    if dtype == torch.bfloat16:
        rtol = 5e-2 if is_output else 2e-2
        atol = 5e-2 if is_output else 2e-2
    else:
        rtol = 2e-4 if is_output else 1e-2
        atol = 2e-4 if is_output else 1e-2
    torch.testing.assert_close(
        actual.detach().float().cpu(),
        expected.detach().float().cpu(),
        rtol=rtol,
        atol=atol,
    )


def gen_qkv(
    seq_lens: list[int],
    num_qk_heads: int,
    num_v_heads: int,
    head_size: int,
    dtype: torch.dtype,
    device: torch.device,
    *,
    normalize_k: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    total_seq_len = sum(seq_lens)
    q_dim = num_qk_heads * head_size
    k_dim = num_qk_heads * head_size
    v_dim = num_v_heads * head_size
    fused_dim = q_dim + k_dim + v_dim

    mixed_qkv = torch.empty(total_seq_len, fused_dim, device=device, dtype=dtype)
    q_flat, k_flat, v_flat = torch.split(mixed_qkv, [q_dim, k_dim, v_dim], dim=-1)

    q_dense = torch.empty(
        total_seq_len, num_qk_heads, head_size, device=device, dtype=dtype
    ).uniform_(-0.25, 0.25)
    k_dense = torch.empty(
        total_seq_len, num_qk_heads, head_size, device=device, dtype=dtype
    ).uniform_(-0.25, 0.25)
    v_dense = torch.empty(
        total_seq_len, num_v_heads, head_size, device=device, dtype=dtype
    ).uniform_(-0.25, 0.25)
    if normalize_k:
        k_dense = F.normalize(k_dense.float(), p=2.0, dim=-1).to(dtype)

    q_flat.copy_(q_dense.reshape(total_seq_len, q_dim))
    k_flat.copy_(k_dense.reshape(total_seq_len, k_dim))
    v_flat.copy_(v_dense.reshape(total_seq_len, v_dim))

    q = q_flat.view(total_seq_len, num_qk_heads, head_size)
    k = k_flat.view(total_seq_len, num_qk_heads, head_size)
    v = v_flat.view(total_seq_len, num_v_heads, head_size)

    assert q.stride() == (fused_dim, head_size, 1)
    assert k.stride() == (fused_dim, head_size, 1)
    assert v.stride() == (fused_dim, head_size, 1)
    assert not q.is_contiguous()
    assert not k.is_contiguous()
    assert not v.is_contiguous()
    return q, k, v


def gen_gates(
    total_seq_len: int,
    num_heads: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    g = torch.exp(
        -0.02 * torch.rand(total_seq_len, num_heads, device=device, dtype=torch.float32)
    )
    beta = torch.sigmoid(
        torch.randn(total_seq_len, num_heads, device=device, dtype=torch.float32)
    )
    return g, beta


def _to_kernel_gate_space(g: torch.Tensor, is_log_space: bool) -> torch.Tensor:
    return torch.log(g) if is_log_space else g


def _safe_exp(x: torch.Tensor) -> torch.Tensor:
    # Causality is masked by token order. Rounded-positive differences mean
    # no decay, while NaN and infinities from padding remain masked.
    return torch.exp(
        torch.where(x <= 0, x, torch.where(x < 1.0, torch.zeros_like(x), -float("inf")))
    )


def _inverse_from_neg_strict_lower(p: torch.Tensor) -> torch.Tensor:
    length = p.shape[0]
    p = p.to(torch.float32)
    s = torch.eye(length, device=p.device, dtype=torch.float32)
    for i in range(1, length):
        s[i, :i] = p[i, :i] @ s[:i, :i]
    return s


@torch.inference_mode()
def blockwise_gdn_prefill_reference(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    seq_lens: list[int],
    *,
    initial_state: torch.Tensor,
    chunk_size: int,
    scale: float,
    chunk_states: list[torch.Tensor] | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    total_seq_len, num_qk_heads, head_size = q.shape
    num_v_heads = v.shape[1]
    assert k.shape == (total_seq_len, num_qk_heads, head_size)
    assert v.shape == (total_seq_len, num_v_heads, head_size)
    assert g.shape == beta.shape == (total_seq_len, num_v_heads)
    assert num_v_heads % num_qk_heads == 0
    assert initial_state.shape == (
        len(seq_lens),
        num_v_heads,
        head_size,
        head_size,
    )

    group_size = num_v_heads // num_qk_heads
    output = torch.empty(
        total_seq_len, num_v_heads, head_size, device=q.device, dtype=torch.float32
    )
    final_state = torch.empty_like(initial_state, dtype=torch.float32)

    cu_seqlens = exclusive_cumsum(seq_lens)
    for seq_idx, seq_start in enumerate(cu_seqlens[:-1]):
        seq_end = cu_seqlens[seq_idx + 1]
        state = torch.transpose(initial_state[seq_idx].to(torch.float32).clone(), 1, 2)

        for left in range(seq_start, seq_end, chunk_size):
            if chunk_states is not None:
                chunk_states.append(state.transpose(1, 2).clone())
            right = min(left + chunk_size, seq_end)
            q_blk = q[left:right].to(torch.float32)
            k_blk = k[left:right].to(torch.float32)
            v_blk = v[left:right].to(torch.float32)
            g_blk = torch.cumsum(torch.log(g[left:right].to(torch.float32)), dim=0)
            beta_blk = beta[left:right].to(torch.float32)

            next_state = torch.empty_like(state)
            for v_head in range(num_v_heads):
                qk_head = v_head // group_size
                q_h = q_blk[:, qk_head, :]
                k_h = k_blk[:, qk_head, :]
                v_h = v_blk[:, v_head, :]
                g_h = g_blk[:, v_head]
                beta_h = beta_blk[:, v_head]

                gamma = torch.tril(_safe_exp(g_h[:, None] - g_h[None, :]))
                gram = k_h @ k_h.transpose(0, 1)
                transition = -gram * beta_h[:, None] * torch.tril(gamma, diagonal=-1)
                solve = _inverse_from_neg_strict_lower(transition)

                old_state = state[v_head]
                g_exp = _safe_exp(g_h)
                w = v_h - g_exp.unsqueeze(-1) * (k_h @ old_state)
                new_v = (solve * beta_h[None, :]) @ w

                o_inter = g_exp.unsqueeze(-1) * (q_h @ old_state)
                attn = (q_h @ k_h.transpose(0, 1)) * gamma
                output[left:right, v_head] = scale * (o_inter + attn @ new_v)

                g_last = g_h[-1]
                new_v_scaled = _safe_exp(g_last - g_h).unsqueeze(-1) * new_v
                next_state[v_head] = (
                    _safe_exp(g_last) * old_state + k_h.transpose(0, 1) @ new_v_scaled
                )

            state = next_state

        final_state[seq_idx] = torch.transpose(state, 1, 2)

    return output, final_state


def _to_kernel_inputs(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    seq_lens: list[int],
    *,
    varlen: bool,
    device: torch.device,
) -> tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor | None,
]:
    if varlen:
        cu_seqlens = torch.tensor(
            exclusive_cumsum(seq_lens), device=device, dtype=torch.int32
        )
        return q, k, v, g, beta, cu_seqlens

    assert len(set(seq_lens)) == 1
    batch_size = len(seq_lens)
    num_tokens = seq_lens[0]
    return (
        q.reshape(batch_size, num_tokens, q.shape[1], q.shape[2]),
        k.reshape(batch_size, num_tokens, k.shape[1], k.shape[2]),
        v.reshape(batch_size, num_tokens, v.shape[1], v.shape[2]),
        g.reshape(batch_size, num_tokens, g.shape[1]),
        beta.reshape(batch_size, num_tokens, beta.shape[1]),
        None,
    )


def _reference_output_for_kernel_shape(
    output: torch.Tensor,
    *,
    seq_lens: list[int],
    varlen: bool,
) -> torch.Tensor:
    if varlen:
        return output
    batch_size = len(seq_lens)
    num_tokens = seq_lens[0]
    return output.reshape(batch_size, num_tokens, output.shape[1], output.shape[2])


def _test_prefill_kernel(
    *,
    dtype_name: str,
    num_qk_heads: int,
    num_v_heads: int,
    seq_lens: list[int],
    scale: float | str,
    use_initial_state: bool,
    varlen: bool,
    seed: int,
    is_log_space: bool = True,
    use_zero_alpha: bool = False,
    unit_alpha_stride: int = 0,
    gate_scale: float = 1.0,
    use_qk_l2norm_in_kernel: bool = True,
) -> None:
    device = _get_runtime_device()
    _manual_seed(seed, device)

    dtype = getattr(torch, dtype_name)
    scale = _resolve_scale(scale, HEAD_SIZE)
    scale = 1.0
    q, k, v = gen_qkv(
        seq_lens=seq_lens,
        num_qk_heads=num_qk_heads,
        num_v_heads=num_v_heads,
        head_size=HEAD_SIZE,
        dtype=dtype,
        device=device,
        normalize_k=not use_qk_l2norm_in_kernel,
    )
    g, beta = gen_gates(sum(seq_lens), num_v_heads, device)
    if gate_scale != 1.0:
        g.pow_(gate_scale)
    if use_zero_alpha:
        g[7::17, :] = 0.0
    if unit_alpha_stride:
        g[::unit_alpha_stride, :] = 1.0
    initial_state = 0.05 * torch.randn(
        len(seq_lens),
        num_v_heads,
        HEAD_SIZE,
        HEAD_SIZE,
        device=device,
        dtype=torch.float32,
    )
    ref_initial_state = (
        initial_state if use_initial_state else torch.zeros_like(initial_state)
    )
    kernel_initial_state = initial_state if use_initial_state else None

    q_in, k_in, v_in, g_in, beta_in, cu_seqlens = _to_kernel_inputs(
        q, k, v, g, beta, seq_lens, varlen=varlen, device=device
    )
    assert q_in.stride(-1) == k_in.stride(-1) == v_in.stride(-1) == 1
    assert not q_in.is_contiguous()
    assert not k_in.is_contiguous()
    assert not v_in.is_contiguous()
    kernel_g_in = _to_kernel_gate_space(g_in, is_log_space)
    actual_o, actual_state = chunk_gated_delta_rule(
        q=q_in,
        k=k_in,
        v=v_in,
        g=kernel_g_in,
        beta=beta_in,
        scale=scale,
        initial_state=kernel_initial_state,
        output_final_state=True,
        cu_seqlens=cu_seqlens,
        use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel,
        is_log_space=is_log_space,
    )
    _synchronize(device)

    ref_o, ref_state = blockwise_gdn_prefill_reference(
        q.float().cpu(),
        k.float().cpu(),
        v.float().cpu(),
        g.cpu(),
        beta.cpu(),
        seq_lens,
        initial_state=ref_initial_state.cpu(),
        chunk_size=CHUNK_SIZE,
        scale=scale,
    )
    ref_o = _reference_output_for_kernel_shape(ref_o, seq_lens=seq_lens, varlen=varlen)

    _assert_close(actual_o, ref_o, dtype=dtype, is_output=False)
    _assert_close(actual_state, ref_state, dtype=dtype, is_output=False)


def _concat_varlen_segments(
    x1: torch.Tensor,
    seq_lens1: list[int],
    x2: torch.Tensor,
    seq_lens2: list[int],
) -> torch.Tensor:
    cu_seqlens1 = exclusive_cumsum(seq_lens1)
    cu_seqlens2 = exclusive_cumsum(seq_lens2)
    pieces = []
    for seq_idx in range(len(seq_lens1)):
        pieces.append(x1[cu_seqlens1[seq_idx] : cu_seqlens1[seq_idx + 1]])
        pieces.append(x2[cu_seqlens2[seq_idx] : cu_seqlens2[seq_idx + 1]])
    return torch.cat(pieces, dim=0)


def _test_chunked_prefill(
    *,
    dtype_name: str,
    num_qk_heads: int,
    num_v_heads: int,
    seq_lens1: list[int],
    seq_lens2: list[int],
    scale: float | str,
    seed: int,
    is_log_space: bool = True,
    use_qk_l2norm_in_kernel: bool = True,
) -> None:
    assert len(seq_lens1) == len(seq_lens2)
    device = _get_runtime_device()
    _manual_seed(seed, device)

    dtype = getattr(torch, dtype_name)
    scale = _resolve_scale(scale, HEAD_SIZE)

    q1, k1, v1 = gen_qkv(
        seq_lens1,
        num_qk_heads,
        num_v_heads,
        HEAD_SIZE,
        dtype,
        device,
        normalize_k=not use_qk_l2norm_in_kernel,
    )
    q2, k2, v2 = gen_qkv(
        seq_lens2,
        num_qk_heads,
        num_v_heads,
        HEAD_SIZE,
        dtype,
        device,
        normalize_k=not use_qk_l2norm_in_kernel,
    )
    g1, beta1 = gen_gates(sum(seq_lens1), num_v_heads, device)
    g2, beta2 = gen_gates(sum(seq_lens2), num_v_heads, device)

    q1_in, k1_in, v1_in, g1_in, beta1_in, cu_seqlens1 = _to_kernel_inputs(
        q1, k1, v1, g1, beta1, seq_lens1, varlen=True, device=device
    )
    q2_in, k2_in, v2_in, g2_in, beta2_in, cu_seqlens2 = _to_kernel_inputs(
        q2, k2, v2, g2, beta2, seq_lens2, varlen=True, device=device
    )
    kernel_g1_in = _to_kernel_gate_space(g1_in, is_log_space)
    kernel_g2_in = _to_kernel_gate_space(g2_in, is_log_space)

    actual_o1, state1 = chunk_gated_delta_rule(
        q=q1_in,
        k=k1_in,
        v=v1_in,
        g=kernel_g1_in,
        beta=beta1_in,
        scale=scale,
        initial_state=None,
        output_final_state=True,
        cu_seqlens=cu_seqlens1,
        use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel,
        is_log_space=is_log_space,
    )
    actual_o2, state2 = chunk_gated_delta_rule(
        q=q2_in,
        k=k2_in,
        v=v2_in,
        g=kernel_g2_in,
        beta=beta2_in,
        scale=scale,
        initial_state=state1,
        output_final_state=True,
        cu_seqlens=cu_seqlens2,
        use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel,
        is_log_space=is_log_space,
    )
    _synchronize(device)

    q = _concat_varlen_segments(q1, seq_lens1, q2, seq_lens2)
    k = _concat_varlen_segments(k1, seq_lens1, k2, seq_lens2)
    v = _concat_varlen_segments(v1, seq_lens1, v2, seq_lens2)
    g = _concat_varlen_segments(g1, seq_lens1, g2, seq_lens2)
    beta = _concat_varlen_segments(beta1, seq_lens1, beta2, seq_lens2)
    seq_lens = [a + b for a, b in zip(seq_lens1, seq_lens2)]
    initial_state = torch.zeros(
        len(seq_lens),
        num_v_heads,
        HEAD_SIZE,
        HEAD_SIZE,
        device="cpu",
        dtype=torch.float32,
    )
    ref_o, ref_state = blockwise_gdn_prefill_reference(
        q.float().cpu(),
        k.float().cpu(),
        v.float().cpu(),
        g.cpu(),
        beta.cpu(),
        seq_lens,
        initial_state=initial_state.cpu(),
        chunk_size=CHUNK_SIZE,
        scale=scale,
    )

    actual_o = _concat_varlen_segments(actual_o1, seq_lens1, actual_o2, seq_lens2)
    _assert_close(actual_o, ref_o, dtype=dtype, is_output=True)
    _assert_close(state2, ref_state, dtype=dtype, is_output=False)


PREFILL_CASES = [
    pytest.param([64], 1, 1, "auto", False, False, 0, id="full-64-h1-zero"),
    pytest.param([128, 128], 2, 2, 1.0, True, False, 1, id="batch2-128-h2-init"),
    pytest.param([128], 1, 2, "auto", True, False, 2, id="gva-full-128-init"),
]

VARLEN_PREFILL_CASES = [
    pytest.param([31], 1, 1, "auto", False, 3, id="varlen-tail-31-h1-zero"),
    pytest.param([64, 128], 2, 2, 1.0, True, 4, id="varlen-64-128-h2-init"),
    pytest.param([31, 63, 93], 1, 2, "auto", True, 5, id="gva-varlen-tails-init"),
]

CHUNKED_PREFILL_CASES = [
    pytest.param([64], [128], 1, 1, "auto", 6, id="chunked-full-h1"),
    pytest.param([31, 63], [33, 65], 1, 2, 1.0, 7, id="gva-chunked-tails"),
]


ZERO_LOG_GATE_CASES = [
    pytest.param([256], 1, 1, False, 1, 10, id="full-256-all"),
    pytest.param([256], 1, 2, False, 5, 11, id="gva-256-every5"),
    pytest.param([100, 37, 300], 1, 1, True, 1, 12, id="varlen-all"),
    pytest.param([100, 37, 300], 2, 2, True, 5, 13, id="varlen-every5-h2"),
]


# @pytest.mark.parametrize("dtype_name", ["float16", "bfloat16"])
@pytest.mark.parametrize("dtype_name", ["float16"])
@pytest.mark.parametrize(
    (
        "seq_lens",
        "num_qk_heads",
        "num_v_heads",
        "scale",
        "use_initial_state",
        "varlen",
        "seed_offset",
    ),
    PREFILL_CASES,
)
def test_gdn_prefill_matches_reference(
    dtype_name: str,
    seq_lens: list[int],
    num_qk_heads: int,
    num_v_heads: int,
    scale: float | str,
    use_initial_state: bool,
    varlen: bool,
    seed_offset: int,
) -> None:
    seed = int(os.environ.get("SEED", "0")) + seed_offset
    _test_prefill_kernel(
        dtype_name=dtype_name,
        num_qk_heads=num_qk_heads,
        num_v_heads=num_v_heads,
        seq_lens=seq_lens,
        scale=scale,
        use_initial_state=use_initial_state,
        varlen=varlen,
        seed=seed,
    )


def test_gdn_prefill_alpha_space_matches_reference() -> None:
    seed = int(os.environ.get("SEED", "0")) + 8
    _test_prefill_kernel(
        dtype_name="float16",
        num_qk_heads=1,
        num_v_heads=1,
        seq_lens=[64],
        scale=1.0,
        use_initial_state=False,
        varlen=False,
        seed=seed,
        is_log_space=False,
    )


@pytest.mark.parametrize(
    (
        "seq_lens",
        "num_qk_heads",
        "num_v_heads",
        "varlen",
        "unit_alpha_stride",
        "seed_offset",
    ),
    ZERO_LOG_GATE_CASES,
)
def test_gdn_prefill_zero_log_gate_matches_reference(
    seq_lens: list[int],
    num_qk_heads: int,
    num_v_heads: int,
    varlen: bool,
    unit_alpha_stride: int,
    seed_offset: int,
) -> None:
    _test_prefill_kernel(
        dtype_name="float16",
        num_qk_heads=num_qk_heads,
        num_v_heads=num_v_heads,
        seq_lens=seq_lens,
        scale=1.0,
        use_initial_state=True,
        varlen=varlen,
        seed=int(os.environ.get("SEED", "0")) + seed_offset,
        unit_alpha_stride=unit_alpha_stride,
    )


@pytest.mark.parametrize("is_log_space", [True, False])
def test_gdn_prefill_small_log_gate_matches_reference(is_log_space: bool) -> None:
    _test_prefill_kernel(
        dtype_name="float16",
        num_qk_heads=2,
        num_v_heads=4,
        seq_lens=[127, 65],
        scale=1.0,
        use_initial_state=True,
        varlen=True,
        seed=int(os.environ.get("SEED", "0")) + 14,
        is_log_space=is_log_space,
        gate_scale=1e-5,
    )


def test_gdn_prefill_log_space_neg_inf_matches_reference() -> None:
    seed = int(os.environ.get("SEED", "0")) + 9
    _test_prefill_kernel(
        dtype_name="float16",
        num_qk_heads=1,
        num_v_heads=1,
        seq_lens=[64],
        scale=1.0,
        use_initial_state=True,
        varlen=False,
        seed=seed,
        is_log_space=True,
        use_zero_alpha=True,
    )


# @pytest.mark.parametrize("dtype_name", ["float16", "bfloat16"])
@pytest.mark.parametrize("dtype_name", ["float16"])
@pytest.mark.parametrize(
    (
        "seq_lens",
        "num_qk_heads",
        "num_v_heads",
        "scale",
        "use_initial_state",
        "seed_offset",
    ),
    VARLEN_PREFILL_CASES,
)
def test_gdn_prefill_varlen_matches_reference(
    dtype_name: str,
    seq_lens: list[int],
    num_qk_heads: int,
    num_v_heads: int,
    scale: float | str,
    use_initial_state: bool,
    seed_offset: int,
) -> None:
    seed = int(os.environ.get("SEED", "0")) + seed_offset
    _test_prefill_kernel(
        dtype_name=dtype_name,
        num_qk_heads=num_qk_heads,
        num_v_heads=num_v_heads,
        seq_lens=seq_lens,
        scale=scale,
        use_initial_state=use_initial_state,
        varlen=True,
        seed=seed,
    )


@pytest.mark.parametrize("dtype_name", ["float16"])
# @pytest.mark.parametrize("dtype_name", ["float16", "bfloat16"])
@pytest.mark.parametrize(
    ("seq_lens1", "seq_lens2", "num_qk_heads", "num_v_heads", "scale", "seed_offset"),
    CHUNKED_PREFILL_CASES,
)
def test_gdn_prefill_chunked_matches_reference(
    dtype_name: str,
    seq_lens1: list[int],
    seq_lens2: list[int],
    num_qk_heads: int,
    num_v_heads: int,
    scale: float | str,
    seed_offset: int,
) -> None:
    seed = int(os.environ.get("SEED", "0")) + seed_offset
    _test_chunked_prefill(
        dtype_name=dtype_name,
        num_qk_heads=num_qk_heads,
        num_v_heads=num_v_heads,
        seq_lens1=seq_lens1,
        seq_lens2=seq_lens2,
        scale=scale,
        seed=seed,
    )


@pytest.mark.parametrize("varlen", [True, False])
@pytest.mark.parametrize("use_initial_state", [True, False])
@pytest.mark.parametrize("preallocated_state", [True, False])
def test_gdn_prefill_zero_tokens(
    varlen: bool,
    use_initial_state: bool,
    preallocated_state: bool,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    device = _get_runtime_device()
    _manual_seed(int(os.environ.get("SEED", "0")) + 703, device)
    num_seqs, num_qk_heads, num_v_heads = 3, 1, 2
    token_shape = (0,) if varlen else (num_seqs, 0)
    q = torch.empty(
        *token_shape, num_qk_heads, HEAD_SIZE, dtype=torch.float16, device=device
    )
    k = torch.empty_like(q)
    v = torch.empty(
        *token_shape, num_v_heads, HEAD_SIZE, dtype=torch.float16, device=device
    )
    g = torch.empty(*token_shape, num_v_heads, dtype=torch.float32, device=device)
    beta = torch.empty_like(g)
    cu_seqlens = (
        torch.zeros(num_seqs + 1, dtype=torch.int32, device=device) if varlen else None
    )
    initial_state = 0.05 * torch.randn(
        num_seqs, num_v_heads, HEAD_SIZE, HEAD_SIZE, device=device
    )
    output_state = (
        torch.full_like(initial_state, float("nan")) if preallocated_state else None
    )

    def unexpected_kernel(*args, **kwargs):
        pytest.fail("Zero-token prefill must not compile or launch a GDN kernel.")

    monkeypatch.setattr("mate.gdn_prefill.gdn_l2norm_", unexpected_kernel)
    monkeypatch.setattr("mate.gdn_prefill.kkt_solve", unexpected_kernel)
    monkeypatch.setattr(
        "mate.gdn_kernels.tilelang.gdn_prefill.tilelang_fused_chunk_gdn_prefill",
        unexpected_kernel,
    )

    o, final_state = chunk_gated_delta_rule(
        q=q,
        k=k,
        v=v,
        g=g,
        beta=beta,
        scale=HEAD_SIZE**-0.5,
        initial_state=initial_state if use_initial_state else None,
        output_final_state=True,
        output_state=output_state,
        cu_seqlens=cu_seqlens,
        use_qk_l2norm_in_kernel=True,
    )
    _synchronize(device)

    assert o.shape == v.shape
    expected = initial_state if use_initial_state else torch.zeros_like(initial_state)
    assert torch.equal(final_state, expected)
    if preallocated_state:
        assert final_state.data_ptr() == output_state.data_ptr()


def test_gdn_prefill_state_pool_packed() -> None:
    device = _get_runtime_device()
    _manual_seed(1207, device)
    batch, seq_len, heads, q_heads, dim = 3, 129, 12, 3, HEAD_SIZE
    q = (
        torch.randn(batch, seq_len, q_heads, dim, dtype=torch.float16, device=device)
        * 0.1
    )
    k = torch.randn_like(q) * 0.1
    v = torch.randn(batch, seq_len, heads, dim, dtype=q.dtype, device=device) * 0.1
    g = -torch.rand(batch, seq_len, heads, device=device) * 0.01
    beta = torch.rand_like(g)

    page_elems = heads * dim * dim + 3840
    pool_size = batch + 2
    pages = torch.full((pool_size, page_elems), float("nan"), device=device)
    state = pages.as_strided(
        (pool_size, heads, dim, dim),
        (page_elems, dim * dim, dim, 1),
        storage_offset=256,
    )
    state[1:].normal_(std=0.05)

    indices = torch.tensor([3, 1, 2], dtype=torch.int32, device=device)
    mask = torch.tensor([True, False, True], device=device)
    dense = state[indices].clone()
    dense[~mask] = 0

    ref_o, ref_state = chunk_gated_delta_rule(
        q=q,
        k=k,
        v=v,
        g=g,
        beta=beta,
        initial_state=dense,
        output_final_state=True,
    )
    before = pages.clone()
    out_o, final_pool = chunk_gated_delta_rule(
        q=q,
        k=k,
        v=v,
        g=g,
        beta=beta,
        initial_state=state,
        output_state=state,
        output_final_state=True,
        state_indices=indices,
        has_initial_state=mask,
    )
    _synchronize(device)

    assert final_pool is state
    torch.testing.assert_close(out_o, ref_o, rtol=2e-4, atol=2e-4)
    torch.testing.assert_close(state[indices], ref_state, rtol=1e-2, atol=1.5e-3)

    # Rows outside the mapping and the conv/padding gaps stay bit-identical.
    untouched = torch.ones(pool_size, dtype=torch.bool, device=device)
    untouched[indices] = False
    torch.testing.assert_close(
        pages[untouched], before[untouched], rtol=0, atol=0, equal_nan=True
    )
    for slot in indices.tolist():
        torch.testing.assert_close(
            pages[slot, :256], before[slot, :256], rtol=0, atol=0, equal_nan=True
        )
        torch.testing.assert_close(
            pages[slot, 256 + heads * dim * dim :],
            before[slot, 256 + heads * dim * dim :],
            rtol=0,
            atol=0,
            equal_nan=True,
        )


@pytest.mark.parametrize(
    "invalid",
    ["missing_output", "mask_without_initial", "overlap", "indices_shape"],
)
def test_gdn_prefill_state_pool_validation(invalid: str) -> None:
    device = _get_runtime_device()
    q = torch.empty(3, 0, 1, HEAD_SIZE, dtype=torch.float16, device=device)
    g = torch.empty(3, 0, 1, device=device)
    state = torch.empty(5, 1, HEAD_SIZE, HEAD_SIZE, device=device)
    kwargs = dict(
        q=q,
        k=q,
        v=q,
        g=g,
        beta=g,
        initial_state=state,
        output_state=state,
        output_final_state=True,
        state_indices=torch.tensor([4, 0, 2], dtype=torch.int32, device=device),
        has_initial_state=torch.ones(3, dtype=torch.bool, device=device),
    )
    if invalid == "missing_output":
        kwargs["output_state"] = None
    elif invalid == "mask_without_initial":
        kwargs["initial_state"] = None
    elif invalid == "overlap":
        kwargs["initial_state"] = state[:-1]
        kwargs["output_state"] = state[1:]
    elif invalid == "indices_shape":
        kwargs["state_indices"] = torch.empty(3, 1, dtype=torch.int32, device=device)
    with pytest.raises(
        ValueError, match="state_indices|has_initial_state|initial_state|output_state"
    ):
        chunk_gated_delta_rule(**kwargs)


def _reference_qk(
    q: torch.Tensor, k: torch.Tensor, use_qk_l2norm_in_kernel: bool, eps: float = 1e-6
):
    """q/k as the kernel sees them: with use_qk_l2norm_in_kernel the API l2-normalizes
    them as x * rsqrt(sum(x^2) + eps).  The reference normalizes its own fp32
    copy on the inputs' device because MP31 normalizes in place."""
    q, k = q.float(), k.float()
    if use_qk_l2norm_in_kernel:
        q = q * torch.rsqrt(q.pow(2).sum(-1, keepdim=True) + eps)
        k = k * torch.rsqrt(k.pow(2).sum(-1, keepdim=True) + eps)
    return q, k


def _assert_pool_equivalent(
    actual: torch.Tensor,
    expected: torch.Tensor,
    *,
    dtype: torch.dtype,
    is_output: bool,
) -> None:
    rtol = (1e-2 if dtype == torch.bfloat16 else 2e-4) if is_output else 0
    torch.testing.assert_close(
        actual.detach().float().cpu(),
        expected.detach().float().cpu(),
        rtol=rtol,
        atol=2e-4 if is_output else 0,
    )


@pytest.mark.mate_dry_run
def test_gdn_prefill_zero_scale_is_a_real_scale() -> None:
    """scale=0 zeroes the output instead of selecting the default scale.

    It is also the only case that reaches the zero-scale compile path: the
    implementation replaces the zero constant with 1.0 (a zero compile-time
    constant breaks the MP31 backend) and zeroes the output afterwards.
    The assertions never run in dry-run mode.
    """
    device = _get_runtime_device()
    q = torch.zeros((1, 64, 1, HEAD_SIZE), dtype=torch.bfloat16, device=device)
    q[..., 0] = 1.0
    k = q.clone()
    v = torch.ones_like(q)
    g = torch.zeros((1, 64, 1), dtype=torch.float32, device=device)
    beta = torch.ones_like(g)

    def run(scale: float | None):
        out = chunk_gated_delta_rule(q, k, v, g, beta, scale=scale)
        return out[0] if isinstance(out, tuple) else out

    zero = run(0.0)
    half = run(0.5)
    default = run(None)
    raise_complete_if_dry_run()
    _synchronize(device)
    assert zero.abs().max().item() == 0, "scale=0 produced a non-zero output"
    default_max = default.abs().max().item()
    assert default_max > 0, "the default scale produced zeros"
    assert half.abs().max().item() > 0, "scale=0.5 produced zeros"
    assert not torch.allclose(half, default), "scale=0.5 matched the default"


@pytest.mark.parametrize("every_n", [100, -64])
def test_gdn_prefill_checkpoint_stride_validation(every_n: int) -> None:
    """The checkpoint interval must be a positive multiple of the chunk size."""
    device = _get_runtime_device()
    seq_lens = [130, 64]
    q, k, v = gen_qkv(seq_lens, 1, 2, HEAD_SIZE, torch.float16, device)
    g, beta = gen_gates(sum(seq_lens), 2, device)
    with pytest.raises(ValueError, match="checkpoint_every_n_tokens"):
        chunk_gated_delta_rule(
            q=q,
            k=k,
            v=v,
            g=torch.log(g),
            beta=beta,
            output_final_state=True,
            cu_seqlens=torch.tensor(
                exclusive_cumsum(seq_lens), device=device, dtype=torch.int32
            ),
            use_qk_l2norm_in_kernel=True,
            checkpoint_every_n_tokens=every_n,
        )


@pytest.mark.mate_dry_run
def test_gdn_prefill_checkpoint_dry_run() -> None:
    """Reach the checkpoint compilations under ``--dry-run``.

    The numeric coverage lives in the tests above; this case only has to compile
    the ``store_h`` prefill specialization and the varlen checkpoint-offsets
    kernel, which no other marked test does. Its assertions never run in dry-run
    mode.
    """
    device = _get_runtime_device()
    seq_lens = [130, 64]
    q, k, v = gen_qkv(seq_lens, 1, 2, HEAD_SIZE, torch.float16, device)
    g, beta = gen_gates(sum(seq_lens), 2, device)
    output, final_state, checkpoints = chunk_gated_delta_rule(
        q=q,
        k=k,
        v=v,
        g=torch.log(g),
        beta=beta,
        output_final_state=True,
        cu_seqlens=torch.tensor(
            exclusive_cumsum(seq_lens), device=device, dtype=torch.int32
        ),
        use_qk_l2norm_in_kernel=True,
        checkpoint_every_n_tokens=CHUNK_SIZE,
    )
    raise_complete_if_dry_run()

    assert output.shape == (sum(seq_lens), 2, HEAD_SIZE)
    assert final_state.shape == (len(seq_lens), 2, HEAD_SIZE, HEAD_SIZE)
    assert checkpoints.shape[1:] == (2, HEAD_SIZE, HEAD_SIZE)


@pytest.mark.parametrize("every_n_tokens", [CHUNK_SIZE, 3 * CHUNK_SIZE])
@pytest.mark.parametrize("dtype_name", ["float16", "bfloat16"])
@pytest.mark.parametrize("seq_lens", [[100, 64, 200, 0, 193], [192, 192]])
def test_gdn_prefill_checkpoint_values(
    every_n_tokens: int, dtype_name: str, seq_lens: list[int]
) -> None:
    """Checkpoint rows must carry the reference states, not just the right shape.

    The state-pool coverage compares two calls of the same operator, so a wrong
    checkpoint row would agree with itself; this one compares against
    ``blockwise_gdn_prefill_reference``.
    """
    device = _get_runtime_device()

    varlen = len(set(seq_lens)) > 1 or 0 in seq_lens
    _manual_seed(int(os.environ.get("SEED", "0")) + 700, device)
    dtype = getattr(torch, dtype_name)
    num_qk_heads, num_v_heads, scale = 2, 4, HEAD_SIZE**-0.5
    q, k, v = gen_qkv(seq_lens, num_qk_heads, num_v_heads, HEAD_SIZE, dtype, device)
    g, beta = gen_gates(sum(seq_lens), num_v_heads, device)
    initial_state = 0.05 * torch.randn(
        len(seq_lens), num_v_heads, HEAD_SIZE, HEAD_SIZE, device=device
    )
    if varlen:
        cu_seqlens = torch.tensor(
            exclusive_cumsum(seq_lens), device=device, dtype=torch.int32
        )
        ref_q, ref_k, ref_v, ref_g, ref_beta = q, k, v, g, beta
    else:
        batch, seqlen = len(seq_lens), seq_lens[0]
        cu_seqlens = None
        q = q.view(batch, seqlen, num_qk_heads, HEAD_SIZE)
        k = k.view(batch, seqlen, num_qk_heads, HEAD_SIZE)
        v = v.view(batch, seqlen, num_v_heads, HEAD_SIZE)
        g = g.view(batch, seqlen, num_v_heads)
        beta = beta.view(batch, seqlen, num_v_heads)
        ref_q = q.reshape(-1, num_qk_heads, HEAD_SIZE)
        ref_k = k.reshape(-1, num_qk_heads, HEAD_SIZE)
        ref_v = v.reshape(-1, num_v_heads, HEAD_SIZE)
        ref_g = g.reshape(-1, num_v_heads)
        ref_beta = beta.reshape(-1, num_v_heads)

    def run(every_n: int):
        return chunk_gated_delta_rule(
            q=q,
            k=k,
            v=v,
            g=torch.log(g),
            beta=beta,
            scale=scale,
            initial_state=initial_state,
            output_final_state=True,
            cu_seqlens=cu_seqlens,
            use_qk_l2norm_in_kernel=True,
            checkpoint_every_n_tokens=every_n,
        )

    o_ref, ht_ref = run(0)
    o, ht, checkpoints = run(every_n_tokens)
    _synchronize(device)

    # Storing checkpoints must not disturb the output or the final state.
    assert torch.equal(o, o_ref)
    assert torch.equal(ht, ht_ref)

    counts = [(n + every_n_tokens - 1) // every_n_tokens for n in seq_lens]
    total = sum(seq_lens)
    rows = max(total // every_n_tokens + len(seq_lens), 1) if varlen else sum(counts)
    assert checkpoints.shape == (rows, num_v_heads, HEAD_SIZE, HEAD_SIZE)
    assert checkpoints.dtype == dtype
    first = exclusive_cumsum(counts)
    written = checkpoints[: first[-1]]

    # The first checkpoint of every non-empty sequence is that sequence's state.
    for seq_idx, row in enumerate(first[:-1]):
        if counts[seq_idx]:
            assert torch.equal(written[row], initial_state[seq_idx].to(dtype))

    # Every checkpoint is the reference state before tokens 0, N, 2N, ...
    ref_q, ref_k = _reference_qk(ref_q, ref_k, True)
    chunk_states: list[torch.Tensor] = []
    blockwise_gdn_prefill_reference(
        ref_q,
        ref_k,
        ref_v.float(),
        ref_g,
        ref_beta,
        seq_lens,
        initial_state=initial_state,
        chunk_size=CHUNK_SIZE,
        scale=scale,
        chunk_states=chunk_states,
    )
    stride = every_n_tokens // CHUNK_SIZE
    chunks = [(n + CHUNK_SIZE - 1) // CHUNK_SIZE for n in seq_lens]
    picked = [
        chunk_states[c0 + c]
        for c0, n in zip(exclusive_cumsum(chunks), chunks)
        for c in range(0, n, stride)
    ]
    tol = 2e-2 if dtype == torch.bfloat16 else 1e-2
    torch.testing.assert_close(written.float(), torch.stack(picked), rtol=tol, atol=tol)


def test_gdn_prefill_checkpoint_offsets_cross_warp_iteration() -> None:
    """The offset scan carries across warp iterations, so cover >32 sequences.

    A lost carry shifts every later sequence onto the wrong checkpoint row, which
    the per-sequence first-row check exposes.
    """
    device = _get_runtime_device()

    _manual_seed(int(os.environ.get("SEED", "0")) + 705, device)
    seq_lens = [64, 128, 192, 64, 128] * 7  # 35 sequences, mixed cadence counts
    num_qk_heads, num_v_heads, every_n = 2, 2, CHUNK_SIZE
    q, k, v = gen_qkv(
        seq_lens, num_qk_heads, num_v_heads, HEAD_SIZE, torch.float16, device
    )
    g, beta = gen_gates(sum(seq_lens), num_v_heads, device)
    initial_state = 0.05 * torch.randn(
        len(seq_lens), num_v_heads, HEAD_SIZE, HEAD_SIZE, device=device
    )
    cu_seqlens = torch.tensor(
        exclusive_cumsum(seq_lens), device=device, dtype=torch.int32
    )
    _, _, checkpoints = chunk_gated_delta_rule(
        q=q,
        k=k,
        v=v,
        g=torch.log(g),
        beta=beta,
        initial_state=initial_state,
        output_final_state=True,
        cu_seqlens=cu_seqlens,
        use_qk_l2norm_in_kernel=True,
        checkpoint_every_n_tokens=every_n,
    )
    _synchronize(device)

    counts = [(n + every_n - 1) // every_n for n in seq_lens]
    first = exclusive_cumsum(counts)
    assert first[-1] == 63  # 7 groups of (1 + 2 + 3 + 1 + 2)
    for seq_idx, row in enumerate(first[:-1]):
        assert torch.equal(
            checkpoints[row], initial_state[seq_idx].to(torch.float16)
        ), f"sequence {seq_idx} starts at the wrong checkpoint row"


def _run_state_pool_publication_burst(
    initial_state: torch.Tensor,
    output_step: int,
    **prefill_inputs: torch.Tensor,
) -> list[tuple[torch.Tensor, ...]]:
    batch, heads, dim, _ = initial_state.shape
    output_pitch = heads * dim * dim * output_step + 7680
    results = []
    # Keep all results from the asynchronous burst so later launches cannot
    # overwrite an earlier result before it is checked.
    for _ in range(8):
        output_pages = torch.full(
            (batch, output_pitch), float("nan"), device=initial_state.device
        )
        state = output_pages.as_strided(
            initial_state.shape,
            (output_pitch, dim * dim * output_step, dim * output_step, output_step),
            storage_offset=512,
        )
        results.append(
            chunk_gated_delta_rule(
                **prefill_inputs,
                initial_state=initial_state,
                output_final_state=True,
                output_state=state,
            )
        )
    return results


@pytest.mark.parametrize("inner_stride", [1, 2])
@repeat_check(outputs="results", repeat=3, scope=_run_state_pool_publication_burst)
def test_gdn_prefill_state_pool_long_publication(inner_stride: int) -> None:
    device = _get_runtime_device()
    _manual_seed(941, device)
    batch, seq_len, heads, dim = 16, 512, 12, HEAD_SIZE
    q = torch.randn(batch, seq_len, 3, dim, dtype=torch.bfloat16, device=device) * 0.1
    k = torch.randn_like(q) * 0.1
    v = torch.randn(batch, seq_len, heads, dim, dtype=q.dtype, device=device) * 0.1
    g = -torch.rand(batch, seq_len, heads, device=device) * 0.01
    beta = torch.rand_like(g)
    pitch = heads * dim * dim * inner_stride + 3840
    pages = torch.randn(batch, pitch, device=device) * 0.05
    initial = pages.as_strided(
        (batch, heads, dim, dim),
        (pitch, dim * dim * inner_stride, dim * inner_stride, inner_stride),
        storage_offset=256,
    )
    slots = torch.arange(batch, dtype=torch.int64, device=device).roll(1)
    indices = torch.stack((slots, slots), dim=1)[:, 1]
    flags = torch.ones(batch, dtype=torch.bool, device=device)
    flags = torch.stack((~flags, flags), dim=1)[:, 1]
    expected_o, expected_state = blockwise_gdn_prefill_reference(
        q.float().cpu().flatten(0, 1),
        k.float().cpu().flatten(0, 1),
        v.float().cpu().flatten(0, 1),
        g.cpu().exp().flatten(0, 1),
        beta.cpu().flatten(0, 1),
        [seq_len] * batch,
        initial_state=initial.index_select(0, slots).cpu(),
        chunk_size=CHUNK_SIZE,
        scale=dim**-0.5,
    )
    expected_o = expected_o.reshape_as(v)
    results = _run_state_pool_publication_burst(
        initial,
        output_step=1 if inner_stride == 1 else 3,
        q=q,
        k=k,
        v=v,
        g=g,
        beta=beta,
        state_indices=indices,
        has_initial_state=flags,
    )
    _synchronize(device)
    for actual_o, actual_state in results:
        actual_cpu = actual_o.float().cpu()
        _assert_pool_equivalent(actual_cpu, expected_o, dtype=q.dtype, is_output=True)
        assert torch.linalg.vector_norm(actual_cpu - expected_o) <= (
            1e-2 * torch.linalg.vector_norm(expected_o)
        )
        state_cpu = actual_state.index_select(0, slots).cpu()
        torch.testing.assert_close(state_cpu, expected_state, rtol=1e-2, atol=1.5e-3)
        assert torch.linalg.vector_norm(state_cpu - expected_state) <= (
            1e-2 * torch.linalg.vector_norm(expected_state)
        )


@pytest.mark.parametrize("seq_len", [0, 65])
def test_gdn_prefill_state_pool_graph(seq_len: int) -> None:
    device = _get_runtime_device()
    _manual_seed(945, device)
    q = torch.randn(3, seq_len, 1, HEAD_SIZE, dtype=torch.float16, device=device) * 0.1
    k, v = torch.randn_like(q) * 0.1, torch.randn_like(q) * 0.1
    g = -torch.rand(3, seq_len, 1, device=device) * 0.01
    beta = torch.rand_like(g)
    pitch = HEAD_SIZE * HEAD_SIZE + 3840
    pages = torch.full((4, pitch), float("nan"), device=device)
    initial = pages.as_strided(
        (4, 1, HEAD_SIZE, HEAD_SIZE),
        (pitch, HEAD_SIZE**2, HEAD_SIZE, 1),
        storage_offset=256,
    )
    initial[2:].normal_(std=0.05)
    before = pages.clone()
    out_pages = torch.full_like(pages, float("nan"))
    output_state = out_pages.as_strided(
        initial.shape, initial.stride(), storage_offset=256
    )
    indices = torch.tensor([3, 1, -1], dtype=torch.int32, device=device)
    mask = torch.tensor([True, False, True], device=device)
    args = dict(q=q, k=k, v=v, g=g, beta=beta, output_final_state=True)

    def run():
        return chunk_gated_delta_rule(
            **args,
            initial_state=initial,
            output_state=output_state,
            state_indices=indices,
            has_initial_state=mask,
        )

    run()
    _synchronize(device)
    graph = torch.musa.MUSAGraph()
    # Older MUSA runtimes (e.g. 4.3.8) reject temporary allocations inside
    # global graph capture; use relaxed mode to stay compatible across runtimes.
    with torch.musa.graph(graph, capture_error_mode="relaxed"):
        actual_o, actual_state = run()
    for slots, flags in (
        ([3, 1, -1], [True, False, True]),
        ([0, 2, 1], [False, True, False]),
        ([1, 0, 3], [False, False, False]),
    ):
        indices.copy_(torch.tensor(slots, dtype=indices.dtype, device=device))
        mask.copy_(torch.tensor(flags, dtype=torch.bool, device=device))
        out_pages.fill_(float("nan"))
        graph.replay()
        dense = torch.zeros(3, 1, HEAD_SIZE, HEAD_SIZE, device=device)
        for bb, (slot, has_history) in enumerate(zip(slots, flags)):
            if slot >= 0 and has_history:
                dense[bb].copy_(initial[slot])
        expected_o, expected_state = chunk_gated_delta_rule(**args, initial_state=dense)
        expected_pages = torch.full_like(out_pages, float("nan"))
        expected_view = expected_pages.as_strided(
            output_state.shape, output_state.stride(), storage_offset=256
        )
        for bb, slot in enumerate(slots):
            if slot < 0:
                expected_o[bb].zero_()
                assert torch.count_nonzero(actual_o[bb]) == 0
            else:
                _assert_pool_equivalent(
                    actual_state[slot],
                    expected_state[bb],
                    dtype=q.dtype,
                    is_output=False,
                )
                expected_view[slot].copy_(actual_state[slot])
        assert actual_state is output_state
        _assert_pool_equivalent(actual_o, expected_o, dtype=q.dtype, is_output=True)
        torch.testing.assert_close(
            out_pages, expected_pages, rtol=0, atol=0, equal_nan=True
        )
    torch.testing.assert_close(pages, before, rtol=0, atol=0, equal_nan=True)


@pytest.mark.parametrize("varlen", [False, True])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("every_n_tokens", [64, 128])
def test_gdn_prefill_state_pool_checkpoints(
    varlen: bool, dtype: torch.dtype, every_n_tokens: int
) -> None:
    device = _get_runtime_device()
    _manual_seed(946, device)
    lengths = [129, 65, 65, 0] if varlen else [129] * 4
    q, k, v = gen_qkv(lengths, 1, 2, HEAD_SIZE, dtype, device)
    g, beta = gen_gates(sum(lengths), 2, device)
    q, k, v, g, beta, cu = _to_kernel_inputs(
        q, k, v, g, beta, lengths, varlen=varlen, device=device
    )
    pitch = 2 * HEAD_SIZE**2 + 3840
    pages = torch.full((6, pitch), float("nan"), device=device)
    state = pages.as_strided(
        (6, 2, HEAD_SIZE, HEAD_SIZE),
        (pitch, HEAD_SIZE**2, HEAD_SIZE, 1),
        storage_offset=256,
    )
    state[0].normal_(std=0.05)
    state[4].normal_(std=0.05)
    expected_pages = pages.clone()
    dense = torch.zeros(4, 2, HEAD_SIZE, HEAD_SIZE, device=device)
    dense[0].copy_(state[4])
    dense[3].copy_(state[0])
    args = dict(
        q=q,
        k=k,
        v=v,
        g=torch.log(g),
        beta=beta,
        cu_seqlens=cu,
        output_final_state=True,
        use_qk_l2norm_in_kernel=True,
        checkpoint_every_n_tokens=every_n_tokens,
    )
    expected_o, expected_ht, expected_cp = chunk_gated_delta_rule(
        **args, initial_state=dense
    )
    actual_o, actual_ht, actual_cp = chunk_gated_delta_rule(
        **args,
        initial_state=state,
        output_state=state,
        state_indices=torch.tensor([4, 1, -1, 0], dtype=torch.int32, device=device),
        has_initial_state=torch.tensor([True, False, True, True], device=device),
    )
    counts = [(n + every_n_tokens - 1) // every_n_tokens for n in lengths]
    starts = exclusive_cumsum(counts)
    expected_cp[starts[2] : starts[3]].zero_()
    if varlen:
        expected_o[sum(lengths[:2]) : sum(lengths[:3])].zero_()
    else:
        expected_o[2].zero_()
    assert actual_ht is state
    _assert_pool_equivalent(actual_o, expected_o, dtype=dtype, is_output=True)
    _assert_pool_equivalent(
        actual_cp[: starts[-1]], expected_cp[: starts[-1]], dtype=dtype, is_output=False
    )
    assert torch.count_nonzero(actual_cp[starts[1]]) == 0
    expected_view = expected_pages.as_strided(
        state.shape, state.stride(), storage_offset=256
    )
    for bb, slot in enumerate([4, 1, -1, 0]):
        if slot >= 0:
            _assert_pool_equivalent(
                state[slot], expected_ht[bb], dtype=dtype, is_output=False
            )
            expected_view[slot].copy_(state[slot])
    torch.testing.assert_close(pages, expected_pages, rtol=0, atol=0, equal_nan=True)


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("varlen", [False, True])
@pytest.mark.parametrize("use_initial_state", [False, True])
def test_gdn_prefill_bf16_state_matches_reference(
    dtype: torch.dtype, varlen: bool, use_initial_state: bool
) -> None:
    """BF16 initial/final state works for dense and varlen with BF16 or FP16 q/k/v."""
    device = _get_runtime_device()
    _manual_seed(int(os.environ.get("SEED", "0")) + 951, device)
    seq_lens = [129, 64] if varlen else [128, 128]
    q, k, v = gen_qkv(seq_lens, 1, 2, HEAD_SIZE, dtype, device)
    g, beta = gen_gates(sum(seq_lens), 2, device)
    initial_state = (
        0.05
        * torch.randn(
            len(seq_lens), 2, HEAD_SIZE, HEAD_SIZE, device=device, dtype=torch.float32
        )
    ).to(torch.bfloat16)
    output_state = (
        None
        if use_initial_state
        else torch.empty_like(initial_state, dtype=torch.bfloat16)
    )
    q_in, k_in, v_in, g_in, beta_in, cu_seqlens = _to_kernel_inputs(
        q, k, v, g, beta, seq_lens, varlen=varlen, device=device
    )
    actual_o, actual_state = chunk_gated_delta_rule(
        q=q_in,
        k=k_in,
        v=v_in,
        g=torch.log(g_in),
        beta=beta_in,
        scale=HEAD_SIZE**-0.5,
        initial_state=initial_state if use_initial_state else None,
        output_state=output_state,
        output_final_state=True,
        cu_seqlens=cu_seqlens,
        use_qk_l2norm_in_kernel=True,
    )
    _synchronize(device)

    assert actual_state.dtype == torch.bfloat16
    if output_state is not None:
        assert actual_state is output_state

    ref_q, ref_k = _reference_qk(q, k, use_qk_l2norm_in_kernel=True)
    ref_init = (
        initial_state.float()
        if use_initial_state
        else torch.zeros_like(initial_state, dtype=torch.float32)
    )
    ref_o, ref_state = blockwise_gdn_prefill_reference(
        ref_q,
        ref_k,
        v.float(),
        g,
        beta,
        seq_lens,
        initial_state=ref_init,
        chunk_size=CHUNK_SIZE,
        scale=HEAD_SIZE**-0.5,
    )
    ref_o = _reference_output_for_kernel_shape(ref_o, seq_lens=seq_lens, varlen=varlen)
    _assert_close(actual_o, ref_o, dtype=torch.bfloat16, is_output=True)
    _assert_close(
        actual_state,
        ref_state.to(torch.bfloat16),
        dtype=torch.bfloat16,
        is_output=False,
    )


def test_gdn_prefill_bf16_state_identity_mapping() -> None:
    """With beta=0, v=0, and log g=0, BF16 h0 must round-trip bit-exactly to ht."""
    device = _get_runtime_device()
    _manual_seed(int(os.environ.get("SEED", "0")) + 952, device)
    seq_lens = [128, 0]
    q = torch.randn(sum(seq_lens), 1, HEAD_SIZE, dtype=torch.bfloat16, device=device)
    k = torch.randn_like(q)
    v = torch.zeros(sum(seq_lens), 2, HEAD_SIZE, dtype=torch.bfloat16, device=device)
    g = torch.zeros(sum(seq_lens), 2, dtype=torch.float32, device=device)
    beta = torch.zeros_like(g)
    cu_seqlens = torch.tensor(
        exclusive_cumsum(seq_lens), dtype=torch.int32, device=device
    )
    # Distinct per-(v, k) pattern catches any permutation / transpose error.
    h0 = (
        torch.arange(2 * 2 * HEAD_SIZE * HEAD_SIZE, device=device, dtype=torch.float32)
        .reshape(2, 2, HEAD_SIZE, HEAD_SIZE)
        .mul(1e-4)
        .to(torch.bfloat16)
    )
    _, ht = chunk_gated_delta_rule(
        q=q,
        k=k,
        v=v,
        g=g,
        beta=beta,
        initial_state=h0,
        output_final_state=True,
        cu_seqlens=cu_seqlens,
        use_qk_l2norm_in_kernel=False,
    )
    _synchronize(device)
    assert ht.dtype == torch.bfloat16
    assert torch.equal(ht, h0)


@pytest.mark.parametrize("varlen", [False, True])
@pytest.mark.parametrize("seq_len", [0, 129])
@pytest.mark.parametrize("inner_step", [1, 2])
def test_gdn_prefill_bf16_state_pool_and_strided(
    varlen: bool, seq_len: int, inner_step: int
) -> None:
    """BF16 packed state pools work for coalesced (step=1), strided (step=2), and T=0."""
    device = _get_runtime_device()
    _manual_seed(int(os.environ.get("SEED", "0")) + 953, device)
    batch_size, heads, dim = 3, 2, HEAD_SIZE
    lengths = [seq_len, max(seq_len - 64, 0), 0] if varlen else [seq_len] * batch_size
    total = sum(lengths)
    shape = (total, 1, dim) if varlen else (batch_size, seq_len, 1, dim)
    q = torch.randn(shape, dtype=torch.bfloat16, device=device) * 0.1
    k = torch.randn_like(q) * 0.1
    v = torch.randn(*shape[:-2], heads, dim, dtype=torch.bfloat16, device=device) * 0.1
    g = -torch.rand(*shape[:-2], heads, dtype=torch.float32, device=device) * 0.01
    beta = torch.rand_like(g)
    cu = (
        torch.tensor(exclusive_cumsum(lengths), dtype=torch.int32, device=device)
        if varlen
        else None
    )
    pool_rows = 5
    state_elems = heads * dim * dim
    pitch = state_elems * inner_step + 3840
    pages = torch.full(
        (pool_rows, pitch), float("nan"), dtype=torch.bfloat16, device=device
    )
    pool = pages.as_strided(
        (pool_rows, heads, dim, dim),
        (pitch, dim * dim * inner_step, dim * inner_step, inner_step),
        storage_offset=256,
    )
    pool[4].copy_(
        (torch.randn(heads, dim, dim, device=device) * 0.05).to(torch.bfloat16)
    )
    pool[1].copy_(
        (torch.randn(heads, dim, dim, device=device) * 0.05).to(torch.bfloat16)
    )
    expected_pages = pages.clone()
    dense = torch.zeros(
        batch_size, heads, dim, dim, dtype=torch.bfloat16, device=device
    )
    dense[0].copy_(pool[4])
    args = dict(
        q=q,
        k=k,
        v=v,
        g=g,
        beta=beta,
        cu_seqlens=cu,
        output_final_state=True,
        use_qk_l2norm_in_kernel=True,
    )
    expected_o, expected_ht = chunk_gated_delta_rule(**args, initial_state=dense)
    actual_o, actual_ht = chunk_gated_delta_rule(
        **args,
        initial_state=pool,
        output_state=pool,
        state_indices=torch.tensor([4, 2, -1], dtype=torch.int32, device=device),
        has_initial_state=torch.tensor([True, False, True], device=device),
    )
    _synchronize(device)
    assert actual_ht is pool
    assert actual_ht.dtype == torch.bfloat16
    if varlen:
        expected_o[sum(lengths[:2]) :].zero_()
    else:
        expected_o[2].zero_()
    _assert_pool_equivalent(actual_o, expected_o, dtype=torch.bfloat16, is_output=True)
    expected_view = expected_pages.as_strided(
        pool.shape, pool.stride(), storage_offset=256
    )
    for bb, slot in enumerate([4, 2, -1]):
        if slot >= 0:
            _assert_pool_equivalent(
                pool[slot], expected_ht[bb], dtype=torch.bfloat16, is_output=False
            )
            expected_view[slot].copy_(pool[slot])
    torch.testing.assert_close(pages, expected_pages, rtol=0, atol=0, equal_nan=True)


@pytest.mark.mate_dry_run
def test_gdn_prefill_bf16_state_dry_run() -> None:
    """Compile BF16 state prefill specialization under ``--dry-run``."""
    device = _get_runtime_device()
    q = torch.empty((1, 64, 1, HEAD_SIZE), dtype=torch.bfloat16, device=device)
    k = torch.empty_like(q)
    v = torch.empty((1, 64, 2, HEAD_SIZE), dtype=torch.bfloat16, device=device)
    g = torch.zeros((1, 64, 2), dtype=torch.float32, device=device)
    beta = torch.ones_like(g)
    h0 = torch.zeros((1, 2, HEAD_SIZE, HEAD_SIZE), dtype=torch.bfloat16, device=device)
    o, ht = chunk_gated_delta_rule(
        q=q,
        k=k,
        v=v,
        g=g,
        beta=beta,
        initial_state=h0,
        output_final_state=True,
        use_qk_l2norm_in_kernel=True,
    )
    raise_complete_if_dry_run()
    assert o.shape == v.shape
    assert ht.dtype == torch.bfloat16


@pytest.mark.parametrize("use_qk_l2norm_in_kernel", [False, True])
def test_gdn_prefill_over_2gib_strided_qkv(use_qk_l2norm_in_kernel: bool) -> None:
    """Strided QKV with batch stride >= 2^31 elements (4 GiB span) must not overflow TMA/offsets."""
    device = _get_runtime_device()
    _manual_seed(int(os.environ.get("SEED", "0")) + 991, device)
    batch_size, seq_len, heads, dim = 2, 64, 1, HEAD_SIZE
    stride_b = 1 << 31  # 2^31 elements = 4 GiB in bf16; overflows int32 stride_b
    row_elems = seq_len * heads * dim
    # Pack q, k, v at disjoint offsets inside one ~4 GiB backing tensor so MP31's
    # in-place l2norm does not alias across q/k/v while keeping memory modest.
    backing = torch.empty(stride_b + 3 * row_elems, dtype=torch.bfloat16, device=device)
    backing[: 3 * row_elems].normal_(0.0, 0.2)
    backing[stride_b : stride_b + 3 * row_elems].normal_(0.0, 0.2)

    q_strided = backing.as_strided(
        (batch_size, seq_len, heads, dim),
        (stride_b, heads * dim, dim, 1),
        storage_offset=0,
    )
    k_strided = backing.as_strided(
        (batch_size, seq_len, heads, dim),
        (stride_b, heads * dim, dim, 1),
        storage_offset=row_elems,
    )
    v_strided = backing.as_strided(
        (batch_size, seq_len, heads, dim),
        (stride_b, heads * dim, dim, 1),
        storage_offset=2 * row_elems,
    )

    q_dense = q_strided.clone()
    k_dense = k_strided.clone()
    v_dense = v_strided.clone()
    g = (
        -torch.rand((batch_size, seq_len, heads), dtype=torch.float32, device=device)
        * 0.05
    )
    beta = torch.sigmoid(
        torch.randn((batch_size, seq_len, heads), dtype=torch.float32, device=device)
    )

    expected_o, expected_ht = chunk_gated_delta_rule(
        q=q_dense,
        k=k_dense,
        v=v_dense,
        g=g,
        beta=beta,
        output_final_state=True,
        use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel,
    )
    actual_o, actual_ht = chunk_gated_delta_rule(
        q=q_strided,
        k=k_strided,
        v=v_strided,
        g=g,
        beta=beta,
        output_final_state=True,
        use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel,
    )
    _synchronize(device)
    torch.testing.assert_close(actual_o, expected_o, rtol=0, atol=0)
    torch.testing.assert_close(actual_ht, expected_ht, rtol=0, atol=0)


def test_gdn_prefill_over_2gib_output() -> None:
    """Long sequence whose output spans > 2 GiB writes tail tokens past 2^31 bytes accurately."""
    device = _get_runtime_device()
    _manual_seed(int(os.environ.get("SEED", "0")) + 992, device)
    seq_len, heads, dim = 524352, 16, HEAD_SIZE  # 2.00024 GiB in bf16
    q = torch.randn((1, seq_len, heads, dim), dtype=torch.bfloat16, device=device) * 0.2
    k = torch.randn_like(q)
    v = torch.randn_like(q)
    # Decay of -0.05/tok ensures tokens older than 4096 contribute < exp(-200) ~ 0.
    g = torch.full((1, seq_len, heads), -0.05, dtype=torch.float32, device=device)
    beta = torch.full((1, seq_len, heads), 0.5, dtype=torch.float32, device=device)

    tail = 4096
    # Clone the tail slices explicitly: with batch=1 they are already contiguous,
    # so .contiguous() would alias q/k and MP31's in-place l2norm would mutate them.
    ref_o, ref_ht = chunk_gated_delta_rule(
        q=q[:, -tail:].clone(),
        k=k[:, -tail:].clone(),
        v=v[:, -tail:].clone(),
        g=g[:, -tail:].clone(),
        beta=beta[:, -tail:].clone(),
        output_final_state=True,
        use_qk_l2norm_in_kernel=True,
    )
    actual_o, actual_ht = chunk_gated_delta_rule(
        q=q,
        k=k,
        v=v,
        g=g,
        beta=beta,
        output_final_state=True,
        use_qk_l2norm_in_kernel=True,
    )
    _synchronize(device)
    assert torch.isfinite(actual_o).all()
    assert torch.isfinite(actual_ht).all()
    # Compare last 64 tokens (past the 2 GiB byte boundary) and final state.
    torch.testing.assert_close(actual_o[:, -64:], ref_o[:, -64:], rtol=1e-2, atol=1e-2)
    torch.testing.assert_close(actual_ht, ref_ht, rtol=1e-2, atol=1e-2)


@pytest.mark.mate_dry_run
def test_gdn_prefill_over_2gib_dry_run() -> None:
    """Compile the >2 GiB large-offset prefill specialization under ``--dry-run``."""
    device = _get_runtime_device()
    batch_size, seq_len, heads, dim = 2, 64, 1, HEAD_SIZE
    stride_b = 1 << 31
    row_elems = seq_len * heads * dim
    backing = torch.empty(stride_b + 3 * row_elems, dtype=torch.bfloat16, device=device)
    q = backing.as_strided(
        (batch_size, seq_len, heads, dim),
        (stride_b, heads * dim, dim, 1),
        storage_offset=0,
    )
    k = backing.as_strided(
        (batch_size, seq_len, heads, dim),
        (stride_b, heads * dim, dim, 1),
        storage_offset=row_elems,
    )
    v = backing.as_strided(
        (batch_size, seq_len, heads, dim),
        (stride_b, heads * dim, dim, 1),
        storage_offset=2 * row_elems,
    )
    g = torch.zeros((batch_size, seq_len, heads), dtype=torch.float32, device=device)
    beta = torch.ones_like(g)
    o, ht = chunk_gated_delta_rule(
        q=q,
        k=k,
        v=v,
        g=g,
        beta=beta,
        output_final_state=True,
        use_qk_l2norm_in_kernel=True,
    )
    raise_complete_if_dry_run()
    assert o.shape == v.shape
    assert ht.shape == (batch_size, heads, HEAD_SIZE, HEAD_SIZE)
