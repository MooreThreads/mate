# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import gc
from dataclasses import replace
from itertools import product
from typing import Any, Sequence

import pytest
import torch
import torch_musa  # noqa: F401

from mate import (
    flash_attn_combine,  # noqa: F401
    flash_attn_varlen_func,
    flash_attn_with_kvcache,
    get_scheduler_metadata,
)
from mate.execution_context import is_dry_run_enabled, raise_complete_if_dry_run
from mate.testing.flash_attn import attention_ref
from mate.testing.operators import OpMode
from mate.testing.operators.fmha import (
    FmhaApi,
    FmhaLayout,
    FmhaOperator,
    FmhaReference,
    FmhaTensorSpec,
    FmhaVerifyMode,
    FmhaWorkload,
    UnsupportedFmhaWorkload,
    large_stride_tensor_init,
    noncontiguous_tensor_init,
)
from mate.testing import supported_musa_compute_capability


HEADS = ((40, 8), (96, 8), (32, 8), (64, 4), (8, 1))
HEAD_DIMS = ((128, 128), (256, 256))
NORMAL_TENSOR = FmhaTensorSpec()
RAGGED_TENSOR = FmhaTensorSpec(layout=FmhaLayout.RAGGED)
PAGED_TENSOR = FmhaTensorSpec(layout=FmhaLayout.PAGED)
RAGGED_SEQUENCES = (
    ((32, 512), (192, 192), (128, 256)),
    ((32, 512, 32, -1), (192, 192, 64, 128), (128, 256, 64, 128)),
    tuple((index, index + 1234) for index in range(11)),
    ((55, 666), (256, 463), (111, 1328)),
    ((111, 1328), (55, 666), (222, 463)),
)
MUBIN_EMPTY_K_SEQUENCE = ((64, 64), (64, 0))
PAGED_SEQUENCES = (
    ((32, 512), (192, 192), (128, 256)),
    tuple((index, index + 1234) for index in range(11)),
    ((55, 666), (222, 463), (111, 1328)),
    ((111, 1328), (55, 666), (222, 463)),
)
RAGGED_FEATURE_SEQUENCES = (
    ((111, 1328), (55, 666), (222, 463)),
    ((111, 1328, 66, 888), (55, 666, 55, -1), (222, 463, -1, 256)),
)


def _sequence_options(sequence: Sequence[Sequence[int]]) -> dict[str, Any]:
    options: dict[str, Any] = {
        "batch_size": len(sequence),
        "seqlen_q": max(item[0] for item in sequence),
        "seqlen_k": max(item[1] for item in sequence),
        "q_lengths": tuple(item[0] for item in sequence),
        "kv_lengths": tuple(item[1] for item in sequence),
    }
    if len(sequence[0]) == 4:
        options["q_used_lengths"] = tuple(item[2] for item in sequence)
        options["kv_used_lengths"] = tuple(item[3] for item in sequence)
    return options


def _mask_options(mask: str | tuple[int, int] | None) -> dict[str, Any]:
    if mask == "causal":
        return {"causal": True}
    if isinstance(mask, tuple):
        return {"window_size": mask}
    return {}


METADATA_WORKLOADS = [
    FmhaWorkload(
        api=FmhaApi.KVCACHE,
        batch_size=1000,
        seqlen_q=1,
        seqlen_k=16,
        q_lengths=(1,) * 1000,
        kv_lengths=(16,) * 1000,
        num_heads_q=num_heads_q,
        num_heads_kv=num_heads_kv,
        head_dim_qk=head_dim_qk,
        head_dim_v=head_dim_v,
        q=RAGGED_TENSOR,
        k_cache=PAGED_TENSOR,
        v_cache=PAGED_TENSOR,
        page_size=page_size,
        pack_gqa=pack_gqa,
        num_splits=num_splits,
        expect_single_split=num_splits >= 0,
        **_mask_options(mask),
    )
    for (num_heads_q, num_heads_kv), (
        head_dim_qk,
        head_dim_v,
    ), page_size, mask, pack_gqa, num_splits in product(
        ((40, 8), (32, 8), (64, 4), (8, 1)),
        HEAD_DIMS,
        (1, 16, 64),
        (None, "causal"),
        (True, False),
        (-1, 0, 5),
    )
]

STRIDE_WORKLOADS = [
    FmhaWorkload(
        api=FmhaApi.VARLEN,
        batch_size=len(lengths),
        seqlen_q=max(lengths),
        seqlen_k=max(lengths),
        q_lengths=lengths,
        kv_lengths=lengths,
        num_heads_q=24,
        num_heads_kv=24,
        head_dim_qk=64,
        head_dim_v=64,
        dtype=torch.float16,
        reference_dtype=torch.float16,
        q=RAGGED_TENSOR,
        k=FmhaTensorSpec(
            layout=FmhaLayout.RAGGED,
            init=noncontiguous_tensor_init,
        ),
        v=RAGGED_TENSOR,
        backend="mubin",
        return_softmax_lse=False,
        atol=1e-3,
        rtol=1e-3,
    )
    for lengths in ((128,), (64, 64))
] + [
    FmhaWorkload(
        api=FmhaApi.VARLEN,
        batch_size=1,
        seqlen_q=128,
        seqlen_k=128,
        num_heads_q=2,
        num_heads_kv=2,
        head_dim_qk=64,
        head_dim_v=64,
        dtype=torch.float16,
        reference_dtype=torch.float16,
        q=FmhaTensorSpec(init=large_stride_tensor_init),
        k=FmhaTensorSpec(init=large_stride_tensor_init),
        v=FmhaTensorSpec(init=large_stride_tensor_init),
        backend="mubin",
        return_softmax_lse=False,
        atol=1e-3,
        rtol=1e-3,
    )
]

DENSE_WORKLOADS = [
    FmhaWorkload(
        api=FmhaApi.VARLEN,
        batch_size=1,
        seqlen_q=seqlen_q,
        seqlen_k=seqlen_k,
        num_heads_q=num_heads_q,
        num_heads_kv=num_heads_q,
        head_dim_qk=128,
        head_dim_v=128,
        q=NORMAL_TENSOR,
        k=NORMAL_TENSOR,
        v=NORMAL_TENSOR,
        attention_chunk=attention_chunk,
        num_splits=num_splits,
        pack_gqa=False,
        backend=backend,
    )
    for (seqlen_q, seqlen_k), (
        num_heads_q,
        _,
    ), attention_chunk, num_splits, backend in product(
        ((333, 444), (888, 1328), (222, 463)),
        HEADS,
        (0, 65),
        (-1, 0, 5),
        ("auto", "mutlass"),
    )
]

FP8_SOFTCAP_ALL_MASKED_WORKLOADS = [
    FmhaWorkload(
        api=FmhaApi.VARLEN,
        verify_mode=FmhaVerifyMode.DIFF,
        batch_size=9,
        seqlen_q=seqlen_q,
        seqlen_k=seqlen_k,
        num_heads_q=num_heads_q,
        num_heads_kv=num_heads_kv,
        head_dim_qk=head_dim,
        head_dim_v=head_dim,
        dtype=torch.float8_e4m3fn,
        q=NORMAL_TENSOR,
        k=NORMAL_TENSOR,
        v=NORMAL_TENSOR,
        seed=0,
        causal=causal,
        window_size=(seqlen_k // 2, 0),
        attention_chunk=seqlen_k,
        softcap=15.0,
        num_splits=1,
        pack_gqa=False,
        return_softmax_lse=False,
        compare_lse=False,
    )
    for seqlen_q, seqlen_k, num_heads_q, num_heads_kv, head_dim, causal in (
        (1024, 1023, 6, 6, 128, False),
        (1024, 1023, 6, 2, 256, False),
        (1024, 1024, 6, 2, 128, True),
    )
]

RAGGED_WORKLOADS = [
    FmhaWorkload(
        api=FmhaApi.VARLEN,
        q=RAGGED_TENSOR,
        k=RAGGED_TENSOR,
        v=RAGGED_TENSOR,
        num_heads_q=num_heads_q,
        num_heads_kv=num_heads_kv,
        head_dim_qk=head_dim_qk,
        head_dim_v=head_dim_v,
        pack_gqa=pack_gqa,
        num_splits=num_splits,
        cp_world_size=cp_world_size,
        backend=backend,
        compare_lse=False,
        **_sequence_options(sequence),
        **_mask_options(mask),
    )
    for sequence, (num_heads_q, num_heads_kv), (
        head_dim_qk,
        head_dim_v,
    ), backend, mask, pack_gqa, num_splits, cp_world_size in product(
        RAGGED_SEQUENCES,
        HEADS,
        HEAD_DIMS,
        ("auto", "mutlass"),
        (None, "causal"),
        (False, True),
        (-1, 0, 5),
        (1, 2, 4),
    )
]

MUBIN_EMPTY_K_WORKLOADS = [
    FmhaWorkload(
        api=FmhaApi.VARLEN,
        q=RAGGED_TENSOR,
        k=RAGGED_TENSOR,
        v=RAGGED_TENSOR,
        num_heads_q=num_heads_q,
        num_heads_kv=num_heads_kv,
        head_dim_qk=128,
        head_dim_v=128,
        backend="auto",
        compare_lse=True,
        pack_gqa=pack_gqa,
        num_splits=num_splits,
        **_sequence_options(MUBIN_EMPTY_K_SEQUENCE),
        **_mask_options(mask),
    )
    for (num_heads_q, num_heads_kv), mask, pack_gqa, num_splits in product(
        HEADS,
        (None, "causal"),
        (False, True),
        (-1, 0, 5),
    )
]

RAGGED_FEATURE_WORKLOADS = [
    FmhaWorkload(
        api=FmhaApi.VARLEN,
        q=RAGGED_TENSOR,
        k=RAGGED_TENSOR,
        v=RAGGED_TENSOR,
        num_heads_q=num_heads_q,
        num_heads_kv=num_heads_kv,
        head_dim_qk=head_dim_qk,
        head_dim_v=head_dim_v,
        learnable_sink=learnable_sink,
        pack_gqa=pack_gqa,
        num_splits=num_splits,
        softcap=softcap,
        compare_lse=False,
        **_sequence_options(sequence),
        **_mask_options(mask),
    )
    for sequence, (num_heads_q, num_heads_kv), (
        head_dim_qk,
        head_dim_v,
    ), mask, learnable_sink, pack_gqa, num_splits, softcap in product(
        RAGGED_FEATURE_SEQUENCES,
        ((40, 8), (8, 1)),
        HEAD_DIMS,
        (None, "causal", (44, 88)),
        (False, True),
        (False, True),
        (-1, 0, 5),
        (0.0, 50.0),
    )
]

PAGED_WORKLOADS = [
    FmhaWorkload(
        api=FmhaApi.KVCACHE,
        q=RAGGED_TENSOR,
        k_cache=PAGED_TENSOR,
        v_cache=PAGED_TENSOR,
        num_heads_q=num_heads_q,
        num_heads_kv=num_heads_kv,
        head_dim_qk=head_dim_qk,
        head_dim_v=head_dim_v,
        page_size=page_size,
        pack_gqa=pack_gqa,
        num_splits=num_splits,
        cp_world_size=cp_world_size,
        compare_lse=cp_world_size == 1,
        **_sequence_options(sequence),
        **_mask_options(mask),
    )
    for sequence, (num_heads_q, num_heads_kv), (
        head_dim_qk,
        head_dim_v,
    ), page_size, mask, pack_gqa, num_splits, cp_world_size in product(
        PAGED_SEQUENCES,
        HEADS,
        HEAD_DIMS,
        (1, 3, 4, 16, 64, 111),
        (None, "causal"),
        (True, False),
        (0, 5),
        (1, 2, 4),
    )
]

PAGED_FEATURE_WORKLOADS = [
    FmhaWorkload(
        api=FmhaApi.KVCACHE,
        q=RAGGED_TENSOR if varlen_q else NORMAL_TENSOR,
        k_cache=PAGED_TENSOR,
        v_cache=PAGED_TENSOR,
        batch_size=3,
        seqlen_q=222,
        seqlen_k=1328,
        q_lengths=(111, 55, 222),
        kv_lengths=(1328, 666, 463),
        num_heads_q=num_heads_q,
        num_heads_kv=num_heads_kv,
        head_dim_qk=head_dim_qk,
        head_dim_v=head_dim_v,
        page_size=page_size,
        learnable_sink=learnable_sink,
        pack_gqa=pack_gqa,
        num_splits=num_splits,
        **_mask_options(mask),
    )
    for (num_heads_q, num_heads_kv), (
        head_dim_qk,
        head_dim_v,
    ), page_size, mask, varlen_q, learnable_sink, pack_gqa, num_splits in product(
        ((40, 8), (8, 1)),
        HEAD_DIMS,
        (1, 4, 16, 64),
        (None, "causal", (44, 88)),
        (True, False),
        (True, False),
        (True, False),
        (0, 5),
    )
]

COMBINE_WORKLOADS = [
    FmhaWorkload(
        api=FmhaApi.COMBINE,
        batch_size=batch_size,
        seqlen_q=seqlen_q,
        num_heads_q=num_heads_q,
        head_dim_v=head_dim_v,
        combine_layout=layout,
        num_splits=5,
        randomize_splits=True,
    )
    for batch_size, layout, num_heads_q, head_dim_v, seqlen_q in product(
        (1, 5, 32),
        (FmhaLayout.NORMAL, FmhaLayout.RAGGED, FmhaLayout.PADDED),
        (1, 4, 5, 8),
        (128, 256),
        (1, 3),
    )
] + [
    FmhaWorkload(
        api=FmhaApi.COMBINE,
        batch_size=2,
        seqlen_q=2,
        num_heads_q=2,
        head_dim_v=64,
        num_splits=num_splits,
        reuse_output=reuse_output,
    )
    for num_splits, reuse_output in product((129, 256), (False, True))
]

ADVANCED_HEAD_DIMS_AND_QV_MODES = (
    tuple(
        product(
            ((192, 128), (128, 128), (64, 256), (64, 512)),
            ((False, False), (True, False), (True, True)),
        )
    )
    + tuple(product(((64, 64), (64, 128)), ((True, False), (True, True))))
    + tuple(product(((384, 384), (512, 512)), ((False, False),)))
)


KVCACHE_FEATURE_WORKLOADS = [
    FmhaWorkload(
        api=FmhaApi.KVCACHE,
        verify_mode=FmhaVerifyMode.DIFF,
        batch_size=batch_size,
        seqlen_q=seqlen_q,
        seqlen_k=seqlen_k,
        num_heads_q=96,
        num_heads_kv=8,
        head_dim_qk=head_dim_qk,
        head_dim_v=head_dim_v,
        dtype=dtype,
        q=RAGGED_TENSOR,
        k=RAGGED_TENSOR,
        v=RAGGED_TENSOR,
        qv=RAGGED_TENSOR if has_qv else None,
        k_cache=NORMAL_TENSOR if page_size is None else PAGED_TENSOR,
        v_cache=NORMAL_TENSOR if page_size is None else PAGED_TENSOR,
        page_size=page_size,
        only_qv=only_qv,
        has_cache_batch_idx=True,
        has_cache_leftpad=True,
        rotary_fraction=0.5,
        rotary_interleaved=True,
        has_rotary_seqlens=True,
        causal=True,
        attention_chunk=65,
        softcap=50.0,
        pack_gqa=True,
        num_splits=0,
    )
    for dtype, page_size, ((head_dim_qk, head_dim_v), (has_qv, only_qv)), (
        seqlen_q,
        seqlen_k,
    ), batch_size in product(
        (torch.bfloat16, torch.float8_e4m3fn),
        (None, 32, 64),
        ADVANCED_HEAD_DIMS_AND_QV_MODES,
        ((1, 339), (3, 1024), (6, 800), (64, 800), (3, 799), (16, 20000)),
        (1, 43, 77),
    )
]

FP8_SWA_SINK_VERIFY_WORKLOADS = [
    FmhaWorkload(
        api=FmhaApi.KVCACHE,
        verify_mode=FmhaVerifyMode.DIFF,
        batch_size=4,
        seqlen_q=seqlen_q,
        seqlen_k=4096,
        q_lengths=(seqlen_q,) * 4,
        kv_lengths=(4096, 2500, 1100, 300),
        num_heads_q=16,
        num_heads_kv=2,
        head_dim_qk=192,
        head_dim_v=128,
        dtype=torch.float8_e4m3fn,
        q=RAGGED_TENSOR,
        k_cache=PAGED_TENSOR,
        v_cache=PAGED_TENSOR,
        page_size=128,
        learnable_sink=True,
        causal=True,
        window_size=(128, 0),
        pack_gqa=pack_gqa,
        num_splits=0,
    )
    for seqlen_q, pack_gqa in product((1, 2, 4), (None, True))
]


def _run_fmha_workload(workload: FmhaWorkload) -> None:
    operator = FmhaOperator()
    mode = OpMode.DRY_RUN if is_dry_run_enabled() else OpMode.NORMAL

    with operator.use_mode(mode):
        try:
            inputs = operator.generate(workload)
        except UnsupportedFmhaWorkload as error:
            pytest.skip(str(error))
        reference = operator.reference(inputs) if mode is OpMode.NORMAL else None
        outputs = operator.call(inputs)
        raise_complete_if_dry_run()
        if reference is not None:
            operator.verify(inputs, outputs, reference)

    if workload.appends_kv or workload.qv is not None:
        del inputs, outputs, reference
        gc.collect()
        torch.musa.empty_cache()


@pytest.mark.mate_dry_run
@supported_musa_compute_capability([31])
@pytest.mark.parametrize("workload", METADATA_WORKLOADS, ids=str)
@torch.inference_mode()
def test_metadata(workload: FmhaWorkload) -> None:
    _run_fmha_workload(workload)


@supported_musa_compute_capability([31])
@pytest.mark.parametrize(
    ("batch_size", "num_splits"),
    [(5, 3), (992, 1), (993, 1), (1000, 1), (1985, 1)],
)
@torch.inference_mode()
def test_scheduler_metadata_prefix(batch_size: int, num_splits: int) -> None:
    # One prefill, a mix of short decodes, and zero-length queries exercise both
    # compaction and repeated prefix offsets, including the one-CTA and multi-CTA paths.
    q_lengths = [257] + [(0, 1, 3)[i % 3] for i in range(batch_size - 1)]
    cu_seqlens_q = (
        torch.tensor([0, *q_lengths], dtype=torch.int32)
        .cumsum(0, dtype=torch.int32)
        .to("musa")
    )
    seqlen_k = 1024 if num_splits > 1 else 64
    q = torch.randn((sum(q_lengths), 2, 64), dtype=torch.bfloat16, device="musa")
    k, v = (
        torch.randn((batch_size, seqlen_k, 1, 64), dtype=q.dtype, device=q.device)
        for _ in range(2)
    )
    metadata = get_scheduler_metadata(
        batch_size=batch_size,
        max_seqlen_q=max(q_lengths),
        max_seqlen_k=seqlen_k,
        num_heads_q=q.shape[-2],
        num_heads_kv=k.shape[-2],
        headdim=q.shape[-1],
        cu_seqlens_q=cu_seqlens_q,
        qkv_dtype=q.dtype,
        num_splits=num_splits,
        pack_gqa=False,
        mp_margin=3,
    )
    rounded = (batch_size + 3) // 4 * 4
    legacy_size = 4 * rounded
    assert metadata.numel() == legacy_size + rounded + 1
    host_metadata = metadata.cpu()
    prefix = host_metadata[legacy_size : legacy_size + batch_size + 1]
    m_blocks = host_metadata[2 * rounded : 2 * rounded + batch_size]
    assert prefix[0].item() == 0
    torch.testing.assert_close(prefix.diff(), m_blocks, atol=0, rtol=0)
    assert m_blocks.min().item() == 0
    assert m_blocks.max().item() > 1

    kwargs = dict(
        cu_seqlens_q=cu_seqlens_q,
        max_seqlen_q=max(q_lengths),
        max_seqlen_k=seqlen_k,
        pack_gqa=False,
        sm_margin=3,
        backend="mutlass",
        return_softmax_lse=True,
    )
    if num_splits > 1:
        assert metadata[:batch_size].max().item() > 1
    out, lse = flash_attn_varlen_func(
        q, k, v, scheduler_metadata=metadata, num_splits=num_splits, **kwargs
    )
    out_ref, lse_ref = flash_attn_varlen_func(q, k, v, num_splits=1, **kwargs)
    torch.testing.assert_close(out.cpu(), out_ref.cpu(), atol=1e-2, rtol=1e-2)
    torch.testing.assert_close(lse.cpu(), lse_ref.cpu(), atol=2e-3, rtol=2e-3)

    # Legacy/short buffers no longer carry the prefix and must be rejected.
    with pytest.raises(AssertionError, match="metadata buffer is too small"):
        flash_attn_varlen_func(
            q,
            k,
            v,
            scheduler_metadata=metadata[:legacy_size],
            num_splits=num_splits,
            **kwargs,
        )


@pytest.mark.mate_dry_run
@supported_musa_compute_capability([31])
@pytest.mark.parametrize("workload", STRIDE_WORKLOADS[:2], ids=str)
@torch.inference_mode()
def test_varlen_mubin_preserves_noncontiguous_k_stride(
    workload: FmhaWorkload,
) -> None:
    _run_fmha_workload(workload)


@pytest.mark.mate_dry_run
@supported_musa_compute_capability([31])
@pytest.mark.parametrize("workload", STRIDE_WORKLOADS[2:], ids=str)
@torch.inference_mode()
def test_mubin_accepts_large_singleton_batch_strides(
    workload: FmhaWorkload,
) -> None:
    _run_fmha_workload(workload)


@pytest.mark.mate_dry_run
@supported_musa_compute_capability([31])
@pytest.mark.parametrize("workload", DENSE_WORKLOADS, ids=str)
@torch.inference_mode()
def test_varlen_func_bshd(workload: FmhaWorkload) -> None:
    _run_fmha_workload(workload)


@pytest.mark.mate_dry_run
@supported_musa_compute_capability([31])
@pytest.mark.parametrize("api", ["varlen", "kvcache"])
@pytest.mark.parametrize("num_splits", [1, 3])
@pytest.mark.parametrize("return_lse", [False, True])
@torch.inference_mode()
def test_max_logits(api: str, num_splits: int, return_lse: bool) -> None:
    torch.manual_seed(666)
    q, k, v = [
        torch.randn(shape, dtype=torch.bfloat16, device="musa")
        for shape in ((2, 17, 4, 64), (2, 259, 2, 64), (2, 259, 2, 64))
    ]
    metadata = None
    if num_splits > 1:
        metadata = get_scheduler_metadata(
            batch_size=2,
            max_seqlen_q=17,
            max_seqlen_k=259,
            num_heads_q=4,
            num_heads_kv=2,
            headdim=64,
            qkv_dtype=q.dtype,
            causal=True,
            num_splits=num_splits,
            pack_gqa=False,
        )
        if not is_dry_run_enabled():
            assert metadata[:2].min().item() > 1
    kwargs = dict(
        softmax_scale=0.23,
        causal=True,
        num_splits=num_splits,
        pack_gqa=False,
        scheduler_metadata=metadata,
        return_softmax_lse=return_lse,
        return_max_logits=True,
    )
    if api == "varlen":
        result = flash_attn_varlen_func(q, k, v, backend="mutlass", **kwargs)
    else:
        result = flash_attn_with_kvcache(q, k, v, **kwargs)
    raise_complete_if_dry_run()
    out_ref, _, scores = attention_ref(
        q.cpu(), k.cpu(), v.cpu(), softmax_scale=0.23, causal=True
    )
    assert len(result) == (3 if return_lse else 2)
    maximum = result[-1]
    assert maximum.shape == (4,)
    assert maximum.dtype == torch.float32
    assert maximum.device == q.device
    torch.testing.assert_close(
        maximum.cpu(), scores.amax(dim=(0, 2, 3)), atol=2e-4, rtol=2e-4
    )
    torch.testing.assert_close(result[0].cpu(), out_ref, atol=1.5e-2, rtol=1e-2)
    if return_lse:
        torch.testing.assert_close(
            result[1].cpu(), scores.logsumexp(dim=-1), atol=2e-3, rtol=2e-3
        )


@pytest.mark.mate_dry_run
@supported_musa_compute_capability([31])
@pytest.mark.parametrize("ragged", [False, True])
@pytest.mark.parametrize("case", ["valid", "empty", "masked"])
@torch.inference_mode()
def test_max_logits_ignores_unused_queries(ragged: bool, case: str) -> None:
    from mate.mha_interface import _reduce_max_logits

    maximum = torch.tensor(
        [
            [[1000.0, 1000.0, 1000.0], [1000.0, 1000.0, 1000.0]],
            [[-8.0, -2.0, 1000.0], [-9.0, -4.0, 1000.0]],
            [[-5.0, 1000.0, 1000.0], [-3.0, 1000.0, 1000.0]],
        ],
        device="musa",
    )
    used = torch.tensor([0, 2, 1], dtype=torch.int32, device="musa")
    cu_seqlens = None
    if ragged:
        maximum = maximum[1:].permute(1, 0, 2).reshape(2, 6)
        cu_seqlens = torch.tensor([0, 0, 3, 6], dtype=torch.int32, device="musa")
    if case == "empty":
        maximum = maximum[..., :0]
    elif case == "masked":
        used.zero_()
    actual = _reduce_max_logits(maximum, used, cu_seqlens)
    raise_complete_if_dry_run()
    expected = [-2.0, -3.0] if case == "valid" else [-float("inf")] * 2
    torch.testing.assert_close(
        actual, torch.tensor(expected, device="musa"), atol=0, rtol=0
    )


@pytest.mark.mate_dry_run
@supported_musa_compute_capability([31])
@pytest.mark.parametrize("workload", FP8_SOFTCAP_ALL_MASKED_WORKLOADS, ids=str)
@torch.inference_mode()
def test_fp8_softcap_all_masked_block(workload: FmhaWorkload) -> None:
    operator = FmhaOperator()
    mode = OpMode.DRY_RUN if is_dry_run_enabled() else OpMode.NORMAL

    with operator.use_mode(mode):
        inputs = operator.generate(replace(workload, dtype=workload.reference_dtype))
        assert inputs.q_padded is not None
        assert inputs.k_padded is not None
        assert inputs.v_padded is not None
        assert workload.num_heads_kv is not None

        fp8_dtype = workload.dtype
        q_ref = (
            (inputs.q_padded * workload.softcap / 4)
            .to(fp8_dtype)
            .to(workload.reference_dtype)
        )
        k_ref = inputs.k_padded.to(fp8_dtype).to(workload.reference_dtype)
        v_ref = inputs.v_padded.to(fp8_dtype).to(workload.reference_dtype)
        inputs.q_padded, inputs.k_padded, inputs.v_padded = q_ref, k_ref, v_ref
        inputs.q, inputs.k, inputs.v = (
            q_ref.to(fp8_dtype),
            k_ref.to(fp8_dtype),
            v_ref.to(fp8_dtype),
        )
        inputs.q_descale, inputs.k_descale, inputs.v_descale = [
            torch.rand(
                workload.batch_size,
                workload.num_heads_kv,
                device=workload.device,
                dtype=torch.float32,
            )
            * 2
            for _ in range(3)
        ]
        inputs.workload = workload

        reference = None
        if mode is OpMode.NORMAL:
            reference_args = dict(
                q=q_ref,
                k=k_ref,
                v=v_ref,
                causal=workload.causal,
                q_descale=inputs.q_descale,
                k_descale=inputs.k_descale,
                v_descale=inputs.v_descale,
                window_size=workload.window_size,
                attention_chunk=workload.attention_chunk,
                softcap=workload.softcap,
            )
            out_ref, _, _ = attention_ref(**reference_args)
            out_ref_low_precision, _, _ = attention_ref(
                **reference_args,
                upcast=False,
                reorder_ops=True,
                intermediate_dtype=fp8_dtype,
            )
            reference = FmhaReference(
                out=out_ref_low_precision,
                high_precision_out=out_ref,
            )

        outputs = operator.call(inputs)
        raise_complete_if_dry_run()
        if reference is not None:
            operator.verify(inputs, outputs, reference)


@pytest.mark.mate_dry_run
@supported_musa_compute_capability([31])
@pytest.mark.parametrize("workload", RAGGED_WORKLOADS, ids=str)
@torch.inference_mode()
def test_varlen_func_ragged_qkv(workload: FmhaWorkload) -> None:
    _run_fmha_workload(workload)


@pytest.mark.mate_dry_run
@supported_musa_compute_capability([31])
@pytest.mark.parametrize("workload", MUBIN_EMPTY_K_WORKLOADS, ids=str)
@torch.inference_mode()
def test_varlen_func_mubin_empty_k(workload: FmhaWorkload) -> None:
    _run_fmha_workload(workload)


@pytest.mark.mate_dry_run
@supported_musa_compute_capability([31])
@pytest.mark.parametrize("workload", RAGGED_FEATURE_WORKLOADS, ids=str)
@torch.inference_mode()
def test_varlen_func_ragged_qkv_features(workload: FmhaWorkload) -> None:
    _run_fmha_workload(workload)


@pytest.mark.mate_dry_run
@supported_musa_compute_capability([31])
@pytest.mark.parametrize("workload", PAGED_WORKLOADS, ids=str)
@torch.inference_mode()
def test_paged_attn(workload: FmhaWorkload) -> None:
    _run_fmha_workload(workload)


@pytest.mark.mate_dry_run
@supported_musa_compute_capability([31])
@pytest.mark.parametrize("workload", PAGED_FEATURE_WORKLOADS, ids=str)
@torch.inference_mode()
def test_paged_attn_features(workload: FmhaWorkload) -> None:
    _run_fmha_workload(workload)


@pytest.mark.mate_dry_run
@supported_musa_compute_capability([31])
@pytest.mark.parametrize("workload", COMBINE_WORKLOADS[:-4], ids=str)
@torch.inference_mode()
def test_combine(workload: FmhaWorkload) -> None:
    _run_fmha_workload(workload)


@pytest.mark.mate_dry_run
@supported_musa_compute_capability([31])
@pytest.mark.parametrize("workload", COMBINE_WORKLOADS[-4:], ids=str)
@torch.inference_mode()
def test_combine_high_splits(workload: FmhaWorkload) -> None:
    _run_fmha_workload(workload)


@pytest.mark.mate_dry_run
@supported_musa_compute_capability([31])
@pytest.mark.parametrize("workload", KVCACHE_FEATURE_WORKLOADS, ids=str)
@torch.inference_mode()
def test_kvcache_features(workload: FmhaWorkload) -> None:
    _run_fmha_workload(workload)


@pytest.mark.mate_dry_run
@supported_musa_compute_capability([31])
@pytest.mark.parametrize("workload", FP8_SWA_SINK_VERIFY_WORKLOADS, ids=str)
@torch.inference_mode()
def test_fp8_paged_swa_sink_verify(workload: FmhaWorkload) -> None:
    _run_fmha_workload(workload)


@pytest.mark.mate_dry_run
@supported_musa_compute_capability([31])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float8_e4m3fn])
@pytest.mark.parametrize("head_dim_v", [256, 512])
@pytest.mark.parametrize("page_size", [None, 32])
@pytest.mark.parametrize("rotary_interleaved", [None, False, True])
@torch.inference_mode()
def test_kvcache_qv_rotary_layout(dtype, head_dim_v, page_size, rotary_interleaved):
    """Exercise const-preserving vector copies for QV append and rotary."""
    workload = FmhaWorkload(
        api=FmhaApi.KVCACHE,
        verify_mode=FmhaVerifyMode.DIFF,
        batch_size=1,
        seqlen_q=3,
        seqlen_k=799,
        num_heads_q=96,
        num_heads_kv=8,
        head_dim_qk=64,
        head_dim_v=head_dim_v,
        dtype=dtype,
        q=RAGGED_TENSOR,
        k=RAGGED_TENSOR,
        v=RAGGED_TENSOR,
        qv=RAGGED_TENSOR,
        k_cache=NORMAL_TENSOR if page_size is None else PAGED_TENSOR,
        v_cache=NORMAL_TENSOR if page_size is None else PAGED_TENSOR,
        page_size=page_size,
        has_cache_batch_idx=True,
        has_cache_leftpad=True,
        rotary_fraction=0.0 if rotary_interleaved is None else 0.5,
        rotary_interleaved=rotary_interleaved is not False,
        has_rotary_seqlens=rotary_interleaved is not None,
        causal=True,
        attention_chunk=65,
        softcap=50.0,
        pack_gqa=True,
        num_splits=0,
    )
    _run_fmha_workload(workload)


@pytest.mark.mate_dry_run
@supported_musa_compute_capability([31])
@pytest.mark.parametrize("layout", ["packed", "dense", "paged-lsu", "paged-tme"])
@torch.inference_mode()
def test_fmha_v_tail_nan(layout):
    options = {"device": "musa", "dtype": torch.float16}
    valid, heads, dim = 65, 8, 128
    if layout == "packed":
        q = torch.ones((2, heads, dim), **options)
        k = torch.ones((2 * valid, heads, dim), **options)
        v = k.clone()
        v[valid:] = float("nan")
        out = flash_attn_varlen_func(
            q,
            k,
            v,
            cu_seqlens_q=torch.tensor([0, 1, 2], device="musa", dtype=torch.int32),
            cu_seqlens_k=torch.tensor(
                [0, valid, 2 * valid], device="musa", dtype=torch.int32
            ),
            max_seqlen_q=1,
            max_seqlen_k=valid,
            backend="mutlass",
        )[:1]
    else:
        q = torch.ones((1, 1, heads, dim), **options)
        if layout == "dense":
            k = torch.ones((1, 128, heads, dim), **options)
            v = k.clone()
            v[:, valid:] = float("nan")
            seqlen = torch.tensor([valid], device="musa", dtype=torch.int32)
            out = flash_attn_varlen_func(q, k, v, seqused_k=seqlen, backend="mutlass")
        else:
            page_size = 32 if layout == "paged-lsu" else 64
            num_pages = (valid + page_size - 1) // page_size
            k = torch.ones((num_pages, page_size, heads, dim), **options)
            v = k.clone()
            v[-1, valid % page_size :] = float("nan")
            page_table = torch.arange(num_pages, device="musa", dtype=torch.int32)[
                None, :
            ]
            out = flash_attn_varlen_func(
                q, k, v, page_table=page_table, max_seqlen_k=valid, backend="mutlass"
            )
    raise_complete_if_dry_run()
    assert not torch.isnan(out).any()


@supported_musa_compute_capability([31])
@pytest.mark.parametrize(
    "page_size", [None, 32, 16], ids=["dense", "paged-tme", "paged-lsu"]
)
@torch.inference_mode()
def test_tf32_forward_split(page_size: int | None) -> None:
    torch.manual_seed(666)
    q = torch.randn(1, 65, 4, 64, device="musa", dtype=torch.float32)
    k = torch.randn(1, 320, 2, 64, device="musa", dtype=torch.float32)
    v = torch.randn_like(k)
    original = [t.clone() for t in (q, k, v)]
    used_k = torch.tensor([259], device="musa", dtype=torch.int32)
    page_table = None
    cache_k, cache_v = k, v
    if page_size is not None:
        pages = k.shape[1] // page_size
        page_table = torch.arange(pages, device="musa", dtype=torch.int32)[None, :]
        cache_k = k.reshape(pages, page_size, 2, 64)
        cache_v = v.reshape_as(cache_k)
    metadata = get_scheduler_metadata(
        1,
        65,
        320,
        4,
        2,
        64,
        seqused_k=used_k,
        qkv_dtype=torch.float32,
        page_size=page_size,
        num_splits=3,
        pack_gqa=False,
    )
    out, lse, *_ = flash_attn_with_kvcache(
        q,
        cache_k,
        cache_v,
        cache_seqlens=used_k,
        page_table=page_table,
        scheduler_metadata=metadata,
        num_splits=3,
        pack_gqa=False,
        return_softmax_lse=True,
    )
    raise_complete_if_dry_run()
    ref, _, scores = attention_ref(
        q.cpu().double(),
        k[:, :259].cpu().double(),
        v[:, :259].cpu().double(),
        upcast=False,
    )
    assert out.dtype == lse.dtype == torch.float32
    torch.testing.assert_close(out.cpu().double(), ref, atol=1e-2, rtol=1e-2)
    torch.testing.assert_close(
        lse.cpu().double(), scores.logsumexp(-1), atol=1e-2, rtol=1e-3
    )
    assert metadata[0].item() > 1
    for actual, expected in zip((q, k, v), original):
        torch.testing.assert_close(actual, expected, atol=0, rtol=0)


@supported_musa_compute_capability([31])
@torch.inference_mode()
def test_tf32_varlen_forward() -> None:
    torch.manual_seed(666)
    q, k, v = (
        torch.randn(65, 4, 64, device="musa", dtype=torch.float32) for _ in range(3)
    )
    cu = torch.tensor([0, 33, 65], dtype=torch.int32, device="musa")
    out, lse = flash_attn_varlen_func(
        q,
        k,
        v,
        cu,
        cu,
        33,
        33,
        return_softmax_lse=True,
    )
    raise_complete_if_dry_run()
    assert out.dtype == lse.dtype == torch.float32
    for start, end in ((0, 33), (33, 65)):
        expected, _, scores = attention_ref(
            *(t[None, start:end].cpu().double() for t in (q, k, v)), upcast=False
        )
        torch.testing.assert_close(
            out[start:end].cpu().double(), expected[0], atol=1e-2, rtol=1e-2
        )
        torch.testing.assert_close(
            lse[:, start:end].cpu().double(),
            scores[0].logsumexp(-1),
            atol=1e-2,
            rtol=1e-3,
        )
