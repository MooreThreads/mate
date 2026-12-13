# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""
Tests for MATE's dense low-level SageAttention API.
"""

import pytest
import torch
import torch.nn.functional as F

import mate
from mate.testing import quantize_sage_attention_tensor
from mate.testing import supported_musa_compute_capability
from mate.testing.flash_attn import attention_ref

_SUPPORTED_RECIPES = [
    (-1, -1, -1, -1),
    (128, 128, -1, 1),
    (128, 16, -1, 1),
    (128, 128, -1, 128),
]
_QK_QUANT_DTYPES = ["int8", "fp8"]
ShapeSpec = tuple[int, int, int, int, int, int, int]
_CONBINATION_SHAPE: ShapeSpec = (1, 1024, 1024, 2, 2, 128, 128)
_REFERENCE_SHAPE: ShapeSpec = (2, 25440, 440, 32, 32, 128, 128)
_SMOKE_SHAPES: list[ShapeSpec] = [
    (1, 64, 256, 1, 1, 128, 128),
    (1, 128, 1024, 2, 2, 128, 128),
    (2, 80, 272, 6, 2, 96, 96),
]
_REFERENCE_COMBINATIONS: list[tuple[str, tuple[int, int, int, int]]] = [
    (qk_quant_dtype, quant_recipe)
    for qk_quant_dtype in _QK_QUANT_DTYPES
    for quant_recipe in _SUPPORTED_RECIPES
]
_KV_TAIL_LENGTHS = (127, 128, 129, 255, 256, 257)
_COMPILE_PARITY_CASES: list[
    tuple[str, tuple[int, int, int, int], torch.dtype, bool]
] = [
    ("q", (-1, -1, -1, -1), torch.int8, False),
    ("q", (128, 128, -1, 128), torch.int8, False),
    ("k", (-1, -1, -1, -1), torch.int8, True),
    ("k", (128, 16, -1, 1), torch.float8_e4m3fn, True),
    ("v", (-1, -1, -1, -1), torch.float8_e4m3fn, False),
    ("v", (128, 128, -1, 1), torch.float8_e4m3fn, False),
    ("v", (128, 128, -1, 128), torch.float8_e4m3fn, False),
]


def _manual_seed(seed: int) -> None:
    torch.manual_seed(seed)
    if hasattr(torch, "musa"):
        torch.musa.manual_seed(seed)


def _shape_id(shape: ShapeSpec) -> str:
    return (
        f"b{shape[0]}-sq{shape[1]}-skv{shape[2]}"
        f"-hq{shape[3]}-hkv{shape[4]}-dqk{shape[5]}-dv{shape[6]}"
    )


def cosine_similarity(x: torch.Tensor, y: torch.Tensor) -> float:
    x_flat = x.reshape(-1).to(torch.float32)
    y_flat = y.reshape(-1).to(torch.float32)
    denom = max(torch.linalg.norm(x_flat), 1e-8) * max(torch.linalg.norm(y_flat), 1e-8)
    return torch.dot(x_flat, y_flat).div(denom).item()


def relative_l1_distance(x: torch.Tensor, y: torch.Tensor) -> float:
    x_flat = x.reshape(-1).to(torch.float32)
    y_flat = y.reshape(-1).to(torch.float32)
    return (
        (x_flat - y_flat).abs().sum() / (x_flat.abs().sum() + y_flat.abs().sum() + 1e-8)
    ).item()


def rmse(x: torch.Tensor, y: torch.Tensor) -> float:
    x_flat = x.reshape(-1).to(torch.float32)
    y_flat = y.reshape(-1).to(torch.float32)
    return torch.sqrt(torch.mean((x_flat - y_flat) ** 2)).item()


def _fp8_quantize_per_channel(
    x: torch.Tensor, *, reduceheaddim: bool = True
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    finfo = torch.finfo(torch.float8_e4m3fn)
    reduce_dim = -1 if reduceheaddim else -2
    amax = x.abs().amax(dim=reduce_dim, keepdim=True)
    scale = finfo.max / amax.clamp(min=1e-12)
    q = (x * scale).clamp(min=finfo.min, max=finfo.max).to(torch.float8_e4m3fn)
    scale_inv = scale.float().reciprocal()
    return q, scale_inv, q.to(torch.float32) * scale_inv


def _resolve_qk_quant_dtype(qk_quant_dtype: str) -> torch.dtype:
    return torch.int8 if qk_quant_dtype == "int8" else torch.float8_e4m3fn


def _build_prequantized_inputs(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    quant_recipe: tuple[int, int, int, int],
    qk_quant_dtype: str,
) -> tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
]:
    q_quant_dtype = _resolve_qk_quant_dtype(qk_quant_dtype)
    q_quant, q_scale, q_ref = quantize_sage_attention_tensor(
        q,
        operand="q",
        quant_recipe=quant_recipe,
        quant_dtype=q_quant_dtype,
        return_dequant=True,
        use_compile=False,
    )
    k_quant, k_scale, k_ref = quantize_sage_attention_tensor(
        k,
        operand="k",
        quant_recipe=quant_recipe,
        quant_dtype=q_quant_dtype,
        return_dequant=True,
        smooth_k=(qk_quant_dtype == "int8" and quant_recipe == (128, 16, -1, 1)),
        use_compile=False,
    )
    v_quant, v_scale, v_ref = quantize_sage_attention_tensor(
        v,
        operand="v",
        quant_recipe=quant_recipe,
        quant_dtype=torch.float8_e4m3fn,
        return_dequant=True,
        use_compile=False,
    )
    return q_quant, k_quant, v_quant, q_scale, k_scale, v_scale, q_ref, k_ref, v_ref


def _make_inputs(shape: ShapeSpec) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    (
        batch,
        seqlen_q,
        seqlen_kv,
        num_q_heads,
        num_kv_heads,
        headdim_qk,
        headdim_v,
    ) = shape
    q = torch.randn(
        batch,
        seqlen_q,
        num_q_heads,
        headdim_qk,
        dtype=torch.bfloat16,
        device="musa",
    )
    k = torch.randn(
        batch,
        seqlen_kv,
        num_kv_heads,
        headdim_qk,
        dtype=torch.bfloat16,
        device="musa",
    )
    v = torch.randn(
        batch,
        seqlen_kv,
        num_kv_heads,
        headdim_v,
        dtype=torch.bfloat16,
        device="musa",
    )
    return q, k, v


def _make_kv_tail_inputs(
    seqlen_kv: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    generator = torch.Generator(device="cpu")
    generator.manual_seed(20260921 + seqlen_kv)
    q_shape = (1, 32, 2, 128)
    kv_shape = (1, seqlen_kv, 2, 128)

    q = torch.randint(0, 2, q_shape, generator=generator, dtype=torch.int8)
    k = torch.randint(0, 2, kv_shape, generator=generator, dtype=torch.int8)
    v = torch.randint(1, 4, kv_shape, generator=generator, dtype=torch.int8)

    q = (q.to(torch.bfloat16) * 2 - 1).to("musa")
    k = (k.to(torch.bfloat16) * 2 - 1).to("musa")
    v = (v.to(torch.bfloat16) * 0.5).to("musa")
    return q, k, v


@supported_musa_compute_capability([31])
@pytest.mark.parametrize(
    ("qk_quant_dtype", "quant_recipe"),
    _REFERENCE_COMBINATIONS,
    ids=[
        f"{qk_quant_dtype}-{quant_recipe}"
        for qk_quant_dtype, quant_recipe in _REFERENCE_COMBINATIONS
    ],
)
@pytest.mark.parametrize("is_causal", [False, True])
def test_all_recipe_dtype_combinations_match_reference(
    is_causal: bool,
    qk_quant_dtype: str,
    quant_recipe: tuple[int, int, int, int],
):
    _manual_seed(321)

    q, k, v = _make_inputs(_CONBINATION_SHAPE)

    q_quant, k_quant, v_quant, q_scale, k_scale, v_scale, q_ref, k_ref, v_ref = (
        _build_prequantized_inputs(
            q,
            k,
            v,
            quant_recipe=quant_recipe,
            qk_quant_dtype=qk_quant_dtype,
        )
    )
    out_ref, _, scores = attention_ref(
        q_ref.cpu().to(torch.float32),
        k_ref.cpu().to(torch.float32),
        v_ref.cpu().to(torch.float32),
        causal=is_causal,
        upcast=True,
    )
    lse_ref = torch.logsumexp(scores, dim=-1).cpu().to(torch.float32)

    out, lse = mate.sage_attn_quantized(
        q=q_quant,
        k=k_quant,
        v=v_quant,
        q_scale=q_scale,
        k_scale=k_scale,
        v_scale=v_scale,
        causal=is_causal,
        quant_recipe=quant_recipe,
        return_lse=True,
    )

    out = out.cpu().to(torch.float32)
    lse = lse.cpu().to(torch.float32)
    out_ref = out_ref.cpu().to(torch.float32)

    assert F.cosine_similarity(out.flatten(), out_ref.flatten(), dim=0) > 0.998
    assert relative_l1_distance(out, out_ref) < 3e-2
    assert rmse(out, out_ref) < 1.5e-2
    assert F.cosine_similarity(lse.flatten(), lse_ref.flatten(), dim=0) > 0.999


@supported_musa_compute_capability([31])
@pytest.mark.parametrize(
    ("qk_quant_dtype", "quant_recipe"),
    _REFERENCE_COMBINATIONS,
    ids=[
        f"{qk_quant_dtype}-{quant_recipe}"
        for qk_quant_dtype, quant_recipe in _REFERENCE_COMBINATIONS
    ],
)
@pytest.mark.parametrize(
    "seqlen_kv", _KV_TAIL_LENGTHS, ids=lambda value: f"skv-{value}"
)
def test_kv_tail_masking_matches_logical_length_reference(
    seqlen_kv: int,
    qk_quant_dtype: str,
    quant_recipe: tuple[int, int, int, int],
):
    q, k, v = _make_kv_tail_inputs(seqlen_kv)
    q_quant, k_quant, v_quant, q_scale, k_scale, v_scale, q_ref, k_ref, v_ref = (
        _build_prequantized_inputs(
            q,
            k,
            v,
            quant_recipe=quant_recipe,
            qk_quant_dtype=qk_quant_dtype,
        )
    )

    q_ref = q_ref.float().cpu()
    k_ref = k_ref.float().cpu()
    v_ref = v_ref.float().cpu()
    softmax_scale = q.shape[-1] ** -0.5
    expected, _, scores = attention_ref(
        q_ref,
        k_ref,
        v_ref,
        causal=False,
        upcast=True,
        softmax_scale=softmax_scale,
    )
    expected_lse = torch.logsumexp(scores, dim=-1)

    padding = (-seqlen_kv) % 128
    if padding:
        pad_shape = (k_ref.shape[0], padding, k_ref.shape[2], k_ref.shape[3])
        k_padded = torch.cat((k_ref, torch.zeros(pad_shape, dtype=k_ref.dtype)), dim=1)
        v_padded = torch.cat((v_ref, torch.zeros(pad_shape, dtype=v_ref.dtype)), dim=1)
        padded_expected, _, padded_scores = attention_ref(
            q_ref,
            k_padded,
            v_padded,
            causal=False,
            upcast=True,
            softmax_scale=softmax_scale,
        )
        padded_expected_lse = torch.logsumexp(padded_scores, dim=-1)
    else:
        padded_expected = expected
        padded_expected_lse = expected_lse

    actual, actual_lse = mate.sage_attn_quantized(
        q=q_quant,
        k=k_quant,
        v=v_quant,
        q_scale=q_scale,
        k_scale=k_scale,
        v_scale=v_scale,
        softmax_scale=softmax_scale,
        causal=False,
        quant_recipe=quant_recipe,
        return_lse=True,
        backend="mubin",
    )
    actual = actual.float().cpu()
    actual_lse = actual_lse.float().cpu()

    output_error = rmse(actual, expected)
    lse_error = rmse(actual_lse, expected_lse)
    padded_output_error = rmse(actual, padded_expected)
    padded_lse_error = rmse(actual_lse, padded_expected_lse)
    case = (
        f"seqlen_kv={seqlen_kv}, qk_dtype={qk_quant_dtype}, quant_recipe={quant_recipe}"
    )

    assert torch.isfinite(actual).all(), case
    assert torch.isfinite(actual_lse).all(), case
    assert output_error <= 2e-2, f"{case}, output_rmse={output_error}"
    assert lse_error <= 1e-2, f"{case}, lse_rmse={lse_error}"

    output_reference_gap = rmse(expected, padded_expected)
    if output_reference_gap > 4e-2:
        assert output_error < padded_output_error, (
            f"{case}, output_rmse={output_error}, "
            f"padded_output_rmse={padded_output_error}"
        )

    lse_reference_gap = rmse(expected_lse, padded_expected_lse)
    if lse_reference_gap > 2e-2:
        assert lse_error < padded_lse_error, (
            f"{case}, lse_rmse={lse_error}, padded_lse_rmse={padded_lse_error}"
        )


@supported_musa_compute_capability([31])
@pytest.mark.parametrize("shape", _SMOKE_SHAPES, ids=_shape_id)
@pytest.mark.parametrize("qk_quant_dtype", _QK_QUANT_DTYPES)
@pytest.mark.parametrize("quant_recipe", _SUPPORTED_RECIPES)
def test_supported_recipe_dtype_combinations_smoke(
    shape: ShapeSpec,
    qk_quant_dtype: str,
    quant_recipe: tuple[int, int, int, int],
):
    _manual_seed(404)

    q, k, v = _make_inputs(shape)
    batch, seqlen_q, _, num_q_heads, _, _, headdim_v = shape

    q_quant, k_quant, v_quant, q_scale, k_scale, v_scale, *_ = (
        _build_prequantized_inputs(
            q,
            k,
            v,
            quant_recipe=quant_recipe,
            qk_quant_dtype=qk_quant_dtype,
        )
    )

    out, lse = mate.sage_attn_quantized(
        q=q_quant,
        k=k_quant,
        v=v_quant,
        q_scale=q_scale,
        k_scale=k_scale,
        v_scale=v_scale,
        quant_recipe=quant_recipe,
        return_lse=True,
    )

    assert out.shape == (batch, seqlen_q, num_q_heads, headdim_v)
    assert out.dtype == torch.bfloat16
    assert lse.shape == (batch, num_q_heads, seqlen_q)
    assert lse.dtype == torch.float32
    assert torch.isfinite(out).all().item()
    assert torch.isfinite(lse).all().item()


@supported_musa_compute_capability([31])
@pytest.mark.parametrize("qk_quant_dtype", _QK_QUANT_DTYPES)
@pytest.mark.parametrize("quant_recipe", _SUPPORTED_RECIPES)
def test_fp8_output_matches_per_channel_golden(
    qk_quant_dtype: str,
    quant_recipe: tuple[int, int, int, int],
):
    _manual_seed(909)

    q, k, v = _make_inputs(_REFERENCE_SHAPE)

    q_quant, k_quant, v_quant, q_scale, k_scale, v_scale, q_ref, k_ref, v_ref = (
        _build_prequantized_inputs(
            q,
            k,
            v,
            quant_recipe=quant_recipe,
            qk_quant_dtype=qk_quant_dtype,
        )
    )
    out_ref, _, _ = attention_ref(
        q_ref.cpu().to(torch.float32),
        k_ref.cpu().to(torch.float32),
        v_ref.cpu().to(torch.float32),
        causal=False,
        upcast=True,
    )
    out_ref = out_ref.to("musa").to(torch.float32)
    out_ref_fp8, out_scale_ref, out_ref_dequant = _fp8_quantize_per_channel(
        out_ref, reduceheaddim=True
    )

    out_fp8, out_scale = mate.sage_attn_quantized(
        q=q_quant,
        k=k_quant,
        v=v_quant,
        q_scale=q_scale,
        k_scale=k_scale,
        v_scale=v_scale,
        quant_recipe=quant_recipe,
        fp8_output=True,
    )

    assert out_fp8.shape == out_ref_fp8.shape
    assert out_fp8.dtype == torch.float8_e4m3fn
    assert out_scale.shape == out_scale_ref.shape
    assert out_scale.dtype == torch.float32
    torch.testing.assert_close(
        out_scale.cpu(), out_scale_ref.cpu(), atol=1e-2, rtol=1e-2
    )
    torch.testing.assert_close(
        out_scale.cpu(),
        out_scale_ref.cpu(),
        atol=5e-2,
        rtol=5e-2,
    )
    assert (
        F.cosine_similarity(
            (out_fp8.to(torch.float32) * out_scale).flatten(),
            out_ref_dequant.flatten(),
            dim=0,
        )
        > 0.998
    )
    # torch.testing.assert_close(
    #    (out_fp8.to(torch.float32) * out_scale).cpu(),
    #    out_ref_dequant.cpu(),
    #    atol=5e-2,
    #    rtol=5e-2,
    # )


@supported_musa_compute_capability([31])
def test_fp8_output_with_lse_returns_expected_tuple():
    _manual_seed(910)

    q, k, v = _make_inputs(_REFERENCE_SHAPE)
    q_quant, k_quant, v_quant, q_scale, k_scale, v_scale, *_ = (
        _build_prequantized_inputs(
            q,
            k,
            v,
            quant_recipe=(128, 16, -1, 1),
            qk_quant_dtype="int8",
        )
    )

    out_fp8, out_scale, lse = mate.sage_attn_quantized(
        q=q_quant,
        k=k_quant,
        v=v_quant,
        q_scale=q_scale,
        k_scale=k_scale,
        v_scale=v_scale,
        quant_recipe=(128, 16, -1, 1),
        return_lse=True,
        fp8_output=True,
    )

    assert out_fp8.dtype == torch.float8_e4m3fn
    assert out_scale.dtype == torch.float32
    assert lse.dtype == torch.float32
    assert out_scale.shape[-1] == 1


def _pack_varlen_sage_inputs(
    seqlens_q: tuple[int, ...],
    seqlens_k: tuple[int, ...],
    *,
    num_q_heads: int,
    num_kv_heads: int,
    headdim: int,
    quant_recipe: tuple[int, int, int, int],
    qk_quant_dtype: str = "fp8",
) -> tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]],
]:
    q_parts, k_parts, v_parts = [], [], []
    qs_parts, ks_parts, vs_parts = [], [], []
    ref_parts: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = []
    for sq, sk in zip(seqlens_q, seqlens_k):
        q_b, k_b, v_b = _make_inputs(
            (1, sq, sk, num_q_heads, num_kv_heads, headdim, headdim)
        )
        qq, kk, vv, qs, ks, vs, q_ref, k_ref, v_ref = _build_prequantized_inputs(
            q_b,
            k_b,
            v_b,
            quant_recipe=quant_recipe,
            qk_quant_dtype=qk_quant_dtype,
        )
        q_parts.append(qq.squeeze(0))
        k_parts.append(kk.squeeze(0))
        v_parts.append(vv.squeeze(0))
        qs_parts.append(qs if quant_recipe == (-1, -1, -1, -1) else qs.squeeze(0))
        ks_parts.append(ks if quant_recipe == (-1, -1, -1, -1) else ks.squeeze(0))
        if quant_recipe == (-1, -1, -1, -1):
            vs_parts.append(vs)
        elif quant_recipe == (128, 128, -1, 128):
            vs_parts.append(vs.squeeze(0))
        else:
            vs_parts.append(vs)
        ref_parts.append((q_ref, k_ref, v_ref))

    q_pack = torch.cat(q_parts, dim=0).contiguous()
    k_pack = torch.cat(k_parts, dim=0).contiguous()
    v_pack = torch.cat(v_parts, dim=0).contiguous()
    if quant_recipe == (-1, -1, -1, -1):
        # Re-quantize packed tensors as single tensor for (-1,-1,-1,-1)
        raise NotImplementedError
    qs_pack = torch.cat(qs_parts, dim=0).contiguous()
    ks_pack = torch.cat(ks_parts, dim=0).contiguous()
    vs_pack = torch.cat(vs_parts, dim=0).contiguous()
    cu_q = torch.tensor(
        [0] + [sum(seqlens_q[: i + 1]) for i in range(len(seqlens_q))],
        device="musa",
        dtype=torch.int32,
    )
    cu_k = torch.tensor(
        [0] + [sum(seqlens_k[: i + 1]) for i in range(len(seqlens_k))],
        device="musa",
        dtype=torch.int32,
    )
    return q_pack, k_pack, v_pack, cu_q, cu_k, qs_pack, ks_pack, vs_pack, ref_parts


@supported_musa_compute_capability([31])
@pytest.mark.parametrize(
    ("seqlens_q", "seqlens_k"),
    [
        ((512, 512), (512, 512)),
        ((385, 271), (385, 271)),
        ((257, 129, 300), (513, 255, 384)),
    ],
    ids=["uniform", "varlen-2", "varlen-3-cross"],
)
@pytest.mark.parametrize(
    "quant_recipe",
    [(128, 128, -1, 128), (128, 128, -1, 1)],
    ids=["vblock128", "vchan"],
)
@pytest.mark.parametrize("with_sink", [False, True], ids=["no-sink", "with-sink"])
def test_sage_attn_quantized_varlen_matches_segment_reference(
    seqlens_q: tuple[int, ...],
    seqlens_k: tuple[int, ...],
    quant_recipe: tuple[int, int, int, int],
    with_sink: bool,
):
    _manual_seed(2026)
    num_q_heads, num_kv_heads, headdim = 4, 2, 128
    (
        q_pack,
        k_pack,
        v_pack,
        cu_q,
        cu_k,
        qs_pack,
        ks_pack,
        vs_pack,
        ref_parts,
    ) = _pack_varlen_sage_inputs(
        seqlens_q,
        seqlens_k,
        num_q_heads=num_q_heads,
        num_kv_heads=num_kv_heads,
        headdim=headdim,
        quant_recipe=quant_recipe,
    )
    sink_lse = (
        torch.randn(num_q_heads, device="musa", dtype=torch.float32) * 1.2
        if with_sink
        else None
    )

    out, lse = mate.sage_attn_quantized_varlen(
        q_pack,
        k_pack,
        v_pack,
        cu_q,
        cu_k,
        qs_pack,
        ks_pack,
        vs_pack,
        seqlens_q=seqlens_q,
        seqlens_k=seqlens_k,
        quant_recipe=quant_recipe,
        sink_lse=sink_lse,
        return_lse=True,
    )

    ref_outs = []
    ref_lses = []
    for q_ref, k_ref, v_ref in ref_parts:
        o_b, _, scores_b = attention_ref(
            q_ref.cpu().to(torch.float32),
            k_ref.cpu().to(torch.float32),
            v_ref.cpu().to(torch.float32),
            causal=False,
            upcast=True,
        )
        l_b = torch.logsumexp(scores_b, dim=-1).squeeze(0).to(torch.float32)  # [H, S]
        o_b_f32 = o_b.squeeze(0).to(torch.float32)  # [S, H, D]
        if sink_lse is not None:
            sl_cpu = sink_lse.cpu().view(num_q_heads, 1)
            new_l = torch.logaddexp(l_b, sl_cpu)
            scale = torch.exp(l_b - new_l).transpose(0, 1).unsqueeze(-1)
            o_b_f32 = o_b_f32 * scale
            l_b = new_l
        ref_outs.append(o_b_f32)
        ref_lses.append(l_b)

    out_ref = torch.cat(ref_outs, dim=0)
    lse_ref = torch.cat(ref_lses, dim=1)
    out_cpu = out.cpu().to(torch.float32)
    lse_cpu = lse.cpu().to(torch.float32)

    assert out.shape == (sum(seqlens_q), num_q_heads, headdim)
    assert out.dtype == torch.bfloat16
    assert lse.shape == (num_q_heads, sum(seqlens_q))
    assert lse.dtype == torch.float32
    assert F.cosine_similarity(out_cpu.flatten(), out_ref.flatten(), dim=0) > 0.998
    assert rmse(out_cpu, out_ref) < 1.5e-2
    assert torch.allclose(lse_cpu, lse_ref, atol=2e-2, rtol=1e-2)


@supported_musa_compute_capability([31])
@pytest.mark.parametrize(
    "seqlens",
    [(512, 512), (385, 271)],
    ids=["uniform-graph", "varlen-graph"],
)
def test_sage_attn_quantized_varlen_musa_graph_replay(seqlens: tuple[int, ...]):
    _manual_seed(2027)
    (
        q_pack,
        k_pack,
        v_pack,
        cu_q,
        cu_k,
        qs_pack,
        ks_pack,
        vs_pack,
        _,
    ) = _pack_varlen_sage_inputs(
        seqlens,
        seqlens,
        num_q_heads=3,
        num_kv_heads=3,
        headdim=128,
        quant_recipe=(128, 128, -1, 128),
    )
    sink_lse = torch.randn(3, device="musa", dtype=torch.float32)

    eager_out, eager_lse = mate.sage_attn_quantized_varlen(
        q_pack,
        k_pack,
        v_pack,
        cu_q,
        cu_k,
        qs_pack,
        ks_pack,
        vs_pack,
        seqlens_q=seqlens,
        seqlens_k=seqlens,
        quant_recipe=(128, 128, -1, 128),
        sink_lse=sink_lse,
        return_lse=True,
    )

    static_out = torch.empty_like(eager_out)
    static_lse = torch.empty_like(eager_lse)
    graph = torch.musa.MUSAGraph()
    with torch.musa.graph(graph):
        g_out, g_lse = mate.sage_attn_quantized_varlen(
            q_pack,
            k_pack,
            v_pack,
            cu_q,
            cu_k,
            qs_pack,
            ks_pack,
            vs_pack,
            seqlens_q=seqlens,
            seqlens_k=seqlens,
            quant_recipe=(128, 128, -1, 128),
            sink_lse=sink_lse,
            return_lse=True,
            out=static_out,
        )
        static_lse.copy_(g_lse)
    static_out.zero_()
    static_lse.zero_()
    graph.replay()
    torch.musa.synchronize()

    assert torch.equal(static_out, eager_out)
    assert torch.equal(static_lse, eager_lse)


@supported_musa_compute_capability([31])
@pytest.mark.parametrize(
    "seqlens",
    [(256, 256), (385, 271)],
    ids=["uniform-strided", "varlen-strided"],
)
def test_sage_attn_quantized_varlen_handles_head_sliced_qkv_views(
    seqlens: tuple[int, ...],
):
    _manual_seed(2028)
    (
        q_pack,
        k_pack,
        v_pack,
        cu_q,
        cu_k,
        qs_pack,
        ks_pack,
        vs_pack,
        _,
    ) = _pack_varlen_sage_inputs(
        seqlens,
        seqlens,
        num_q_heads=3,
        num_kv_heads=3,
        headdim=128,
        quant_recipe=(128, 128, -1, 128),
    )
    sink_lse = torch.randn(3, device="musa", dtype=torch.float32)
    ref_out, ref_lse = mate.sage_attn_quantized_varlen(
        q_pack,
        k_pack,
        v_pack,
        cu_q,
        cu_k,
        qs_pack,
        ks_pack,
        vs_pack,
        seqlens_q=seqlens,
        seqlens_k=seqlens,
        quant_recipe=(128, 128, -1, 128),
        sink_lse=sink_lse,
        return_lse=True,
    )
    fused_qkv = torch.cat((q_pack, k_pack, v_pack), dim=1)
    q_slice, k_slice, v_slice = fused_qkv[:, :3], fused_qkv[:, 3:6], fused_qkv[:, 6:9]
    assert not q_slice.is_contiguous()
    assert q_slice.stride(-1) == 1
    got_out, got_lse = mate.sage_attn_quantized_varlen(
        q_slice,
        k_slice,
        v_slice,
        cu_q,
        cu_k,
        qs_pack,
        ks_pack,
        vs_pack,
        seqlens_q=seqlens,
        seqlens_k=seqlens,
        quant_recipe=(128, 128, -1, 128),
        sink_lse=sink_lse,
        return_lse=True,
    )
    assert torch.equal(got_out, ref_out)
    assert torch.equal(got_lse, ref_lse)


# @supported_musa_compute_capability([31])
# @pytest.mark.parametrize(
#    ("operand", "quant_recipe", "quant_dtype", "smooth_k"),
#    _COMPILE_PARITY_CASES,
#    ids=[
#        f"{operand}-{quant_recipe}-{quant_dtype}-{smooth_k}"
#        for operand, quant_recipe, quant_dtype, smooth_k in _COMPILE_PARITY_CASES
#    ],
# )
# def test_quantize_sage_attention_tensor_compile_matches_eager(
#    operand: str,
#    quant_recipe: tuple[int, int, int, int],
#    quant_dtype: torch.dtype,
#    smooth_k: bool,
# ):
#    _manual_seed(505)
#
#    x = torch.randn(1, 128, 2, 128, dtype=torch.bfloat16, device="musa")
#
#    eager = quantize_sage_attention_tensor(
#        x,
#        operand=operand,
#        quant_recipe=quant_recipe,
#        quant_dtype=quant_dtype,
#        return_dequant=True,
#        smooth_k=smooth_k,
#        use_compile=False,
#    )
#    compiled = quantize_sage_attention_tensor(
#        x,
#        operand=operand,
#        quant_recipe=quant_recipe,
#        quant_dtype=quant_dtype,
#        return_dequant=True,
#        smooth_k=smooth_k,
#        use_compile=True,
#    )
#
#    eager_quant, eager_scale, eager_dequant = eager
#    compiled_quant, compiled_scale, compiled_dequant = compiled
#    assert compiled_quant.shape == eager_quant.shape
#    assert compiled_quant.dtype == eager_quant.dtype
#    assert compiled_scale.shape == eager_scale.shape
#    assert compiled_dequant.shape == eager_dequant.shape
#    assert torch.allclose(compiled_scale, eager_scale, atol=5e-3, rtol=5e-3)
#    assert (
#        F.cosine_similarity(
#            compiled_dequant.to(torch.float32).flatten(), eager_dequant.flatten(), dim=0
#        )
#        > 0.998
#    )
#    # assert torch.allclose(compiled_dequant, eager_dequant, atol=3.5e-1, rtol=1e-3)
