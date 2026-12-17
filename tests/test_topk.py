"""Tests for the TopK operator (mate.topk)."""

import json

import pytest
import torch

import mate
from benchmarks import bench_topk_router
from benchmarks.bench_topk_router import _torch_baseline
from mate.execution_context import (
    is_dry_run_enabled,
    raise_complete_if_dry_run,
)
from mate.testing.operators.topk import TopkOperator, TopkOutputs, TopkWorkload

pytestmark = pytest.mark.skipif(
    not torch.musa.is_available(), reason="requires a MUSA device"
)


def _ref_topk(x: torch.Tensor, k: int):
    ids = torch.argsort(x, dim=-1, descending=True, stable=True)[..., :k]
    return torch.gather(x, -1, ids), ids.to(torch.int32)


def _check(x: torch.Tensor, k: int) -> None:
    ref_values, ref_ids = _ref_topk(x, k)

    values, ids = mate.topk(x, k, sorted=True)
    assert torch.equal(ids, ref_ids)
    assert torch.equal(values, ref_values.float())

    # Unsorted output order is arbitrary and need not agree between separate
    # calls: pair the scores with the ids of the *same* call, and compare the
    # selected sets for the values-only and indices-only requests.
    pair_values, pair_ids = mate.topk(x, k)
    assert torch.equal(
        pair_values.float(), torch.gather(x, -1, pair_ids.long()).float()
    )

    ids_only = mate.topk(x, k, output="indices")
    assert torch.equal(
        torch.sort(ids_only, dim=-1).values, torch.sort(ref_ids, dim=-1).values
    )
    values_only = mate.topk(x, k, output="values")
    assert torch.equal(
        torch.sort(values_only.float(), dim=-1).values,
        torch.sort(ref_values.float(), dim=-1).values,
    )


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16, torch.float16])
@pytest.mark.parametrize("cols", [60, 128, 256, 894, 1024])
@pytest.mark.parametrize("k", [1, 2, 4, 8, 10, 16, 32])
def test_topk_matches_reference(dtype, cols, k):
    if k > cols:
        pytest.skip("k must not exceed the candidate count")
    torch.manual_seed(0)
    x = torch.randn(64, cols, device="musa", dtype=dtype)
    _check(x, k)


def test_topk_ties_and_uniform():
    torch.manual_seed(0)
    for k in (4, 8, 16, 32):
        _check(torch.randint(0, 4, (32, 894), device="musa").float(), k)
        _check(torch.ones(32, 894, device="musa"), k)


def test_topk_leading_dimensions():
    torch.manual_seed(0)
    x = torch.randn(4, 7, 894, device="musa")
    ids = mate.topk(x, 16, output="indices", sorted=True)
    assert tuple(ids.shape) == (4, 7, 16)
    flat = mate.topk(x.reshape(-1, 894), 16, output="indices", sorted=True)
    assert torch.equal(ids.reshape(-1, 16), flat)


def test_topk_non_contiguous_and_preallocated():
    torch.manual_seed(0)
    x = torch.randn(894, 128, device="musa").t()
    values = torch.empty(128, 8, dtype=torch.float32, device="musa")
    indices = torch.empty(128, 8, dtype=torch.int32, device="musa")
    out_values, out_indices = mate.topk(
        x, 8, values=values, indices=indices, sorted=True
    )
    assert out_values.data_ptr() == values.data_ptr()
    assert out_indices.data_ptr() == indices.data_ptr()
    ref_values, ref_ids = _ref_topk(x, 8)
    assert torch.equal(out_indices, ref_ids)
    assert torch.equal(out_values, ref_values.float())


def test_topk_rejects_unsupported_requests():
    x = torch.randn(8, 894, device="musa")
    with pytest.raises(ValueError):
        mate.topk(x, 33, renormalize=True, override_backend="musa")
    with pytest.raises(ValueError):
        mate.topk(x, 4, dim=0)
    with pytest.raises(ValueError):
        mate.topk(
            torch.randn(8, 2048, device="musa"),
            4,
            renormalize=True,
            override_backend="musa",
        )
    with pytest.raises(ValueError):
        mate.topk(x, 4, output="bogus")


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16, torch.float16])
@pytest.mark.parametrize("activation", ["softmax", "sigmoid", "softplus"])
@pytest.mark.parametrize("cols", [32, 64, 128, 256])
def test_topk_router_activations(dtype, activation, cols):
    """Real MoE routing scores are non-negative outputs of these activations."""
    torch.manual_seed(0)
    logits = torch.randn(128, cols, device="musa", dtype=torch.float32)
    if activation == "softmax":
        scores = torch.softmax(logits, dim=-1)
    elif activation == "sigmoid":
        scores = torch.sigmoid(logits)
    else:
        scores = torch.nn.functional.softplus(logits)
    for k in (1, 4, 8):
        _check(scores.to(dtype), k)


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16, torch.float16])
def test_topk_masked_with_neg_inf(dtype):
    """Masked experts arrive as -inf; they must rank below every real score and
    resolve by ascending column, even when k exceeds the finite count."""
    torch.manual_seed(0)
    cols = 128
    scores = torch.sigmoid(torch.randn(256, cols, device="musa", dtype=torch.float32))
    mask = torch.rand(256, cols, device="musa") < 0.5
    scores = scores.masked_fill(mask, float("-inf"))
    # Guarantee at least one row where k exceeds the finite (non-masked) count.
    scores[0] = float("-inf")
    scores[0, 3] = 0.5
    scores[0, 7] = 0.25
    for k in (1, 4, 8, 16):
        _check(scores.to(dtype), k)


def _ref_biased(x, bias, k, renormalize):
    choice = x.float() + bias.float()
    ids = torch.argsort(choice, dim=-1, descending=True, stable=True)[..., :k]
    weights = torch.gather(x.float(), -1, ids)
    if renormalize:
        weights = weights / (weights.sum(-1, keepdim=True, dtype=torch.float32) + 1e-20)
    return weights.float(), ids.to(torch.int32)


def _check_biased(x, bias, k, *, renormalize):
    ref_w, ref_ids = _ref_biased(x, bias, k, renormalize)

    values, ids = mate.topk(
        x, k, sorted=True, correction_bias=bias, renormalize=renormalize
    )
    assert torch.equal(ids, ref_ids)
    if renormalize:
        assert torch.allclose(values, ref_w, atol=1e-6, rtol=1e-5)
    else:
        assert torch.equal(values, ref_w)

    v2, ids2 = mate.topk(x, k, correction_bias=bias, renormalize=renormalize)
    # Unsorted order is arbitrary: compare the selected set by column.
    assert torch.equal(
        torch.sort(ids2, dim=-1).values, torch.sort(ref_ids, dim=-1).values
    )
    if not renormalize:
        # Each returned value is the unbiased score at its own column.
        assert torch.equal(v2, torch.gather(x.float(), -1, ids2.long()))


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16, torch.float16])
@pytest.mark.parametrize("renormalize", [False, True])
@pytest.mark.parametrize("cols", [32, 128, 256])
def test_topk_correction_bias(dtype, renormalize, cols):
    """DeepSeek-style routing: select on score+bias, weight on unbiased score."""
    torch.manual_seed(0)
    logits = torch.randn(128, cols, device="musa", dtype=torch.float32)
    scores = torch.sigmoid(logits).to(dtype)
    # Bias can be negative, so score+bias leaves the non-negative domain.
    bias = torch.randn(cols, device="musa", dtype=torch.float32) * 0.1
    for k in (1, 4, 8):
        _check_biased(scores, bias, k, renormalize=renormalize)


def test_topk_renormalize_sums_to_one():
    torch.manual_seed(0)
    scores = torch.softmax(
        torch.randn(64, 128, device="musa", dtype=torch.float32), dim=-1
    )
    values = mate.topk(scores, 8, output="values", renormalize=True, sorted=True)
    sums = values.sum(dim=-1)
    assert torch.allclose(sums, torch.ones_like(sums), atol=1e-5)


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16, torch.float16])
@pytest.mark.parametrize("output", ["both", "indices", "values"])
@pytest.mark.parametrize(
    "cols,k,sorted,renormalize,biased",
    [
        (16, 4, True, True, True),
        (32, 1, True, True, True),
        (32, 8, False, False, False),
        (32, 32, True, True, True),
        (256, 4, True, True, True),
        (256, 8, True, True, True),
        (896, 2, True, True, True),
        (31, 7, True, False, False),
        (128, 4, True, True, True),
        (128, 16, True, True, False),
        (894, 32, True, True, True),
        (1024, 8, False, True, True),
    ],
)
def test_topk_router_fused_epilogue(
    dtype, output, cols, k, sorted, renormalize, biased
):
    if output == "indices":
        renormalize = False
    torch.manual_seed(1973)
    # Dense ties, a partial final CTA, and row-dependent selected sets.
    cpu = torch.randint(0, 8, (7, cols)).to(dtype) / 8
    bias_cpu = (torch.arange(cols) % 5).float() / 7 if biased else None
    choice = cpu.float() + (bias_cpu if biased else 0)
    expected_ids = torch.argsort(choice, descending=True, stable=True)[:, :k]
    scores = cpu.to("musa")
    values = (
        torch.full((7, k), float("nan"), device="musa") if output != "indices" else None
    )
    indices = (
        torch.full((7, k), -1, device="musa", dtype=torch.int32)
        if output != "values"
        else None
    )
    result = mate.topk(
        scores,
        k,
        sorted=sorted,
        output=output,
        values=values,
        indices=indices,
        correction_bias=bias_cpu.to("musa") if biased else None,
        renormalize=renormalize,
        override_backend="musa",
    )
    if output == "both":
        actual_values, actual_ids = result
    elif output == "indices":
        actual_values, actual_ids = None, result
    else:
        actual_values, actual_ids = result, None
    if actual_ids is not None:
        ids = actual_ids.cpu().long()
        assert torch.equal(ids.sort(-1).values, expected_ids.sort(-1).values)
        if sorted:
            assert torch.equal(ids, expected_ids)
    if actual_values is not None:
        expected_values = cpu.float().gather(1, expected_ids)
        if renormalize:
            expected_values /= expected_values.sum(-1, keepdim=True) + 1e-20
        actual = actual_values.cpu()
        if not sorted:
            actual = actual.sort(-1).values
            expected_values = expected_values.sort(-1).values
        torch.testing.assert_close(actual, expected_values, atol=1e-6, rtol=1e-5)


@pytest.mark.parametrize("offset_input,offset_bias", [(1, 0), (0, 1)])
def test_topk_router_misaligned_packed_scores(offset_input, offset_bias):
    rows, cols, k = 3, 256, 4
    cpu = torch.randint(-32, 0, (rows, cols)).to(torch.bfloat16) / 8
    bias_cpu = (torch.arange(cols) % 4).float() / 16
    # Keep the views contiguous while giving one operand a misaligned pointer.
    scores = torch.empty(rows * cols + offset_input, dtype=cpu.dtype, device="musa")[
        offset_input:
    ].view(rows, cols)
    bias = torch.empty(cols + offset_bias, device="musa")[offset_bias:]
    scores.copy_(cpu)
    bias.copy_(bias_cpu)
    values, indices = mate.topk(
        scores, k, sorted=True, correction_bias=bias, override_backend="musa"
    )
    expected_ids = torch.argsort(cpu.float() + bias_cpu, descending=True, stable=True)[
        :, :k
    ]
    torch.testing.assert_close(indices.cpu().long(), expected_ids)
    torch.testing.assert_close(values.cpu(), cpu.float().gather(1, expected_ids))


def test_topk_bias_and_renormalize_rejects():
    x = torch.sigmoid(torch.randn(8, 128, device="musa"))
    with pytest.raises(ValueError):
        mate.topk(x, 4, output="indices", renormalize=True)
    with pytest.raises(ValueError):
        mate.topk(x, 4, correction_bias=torch.zeros(64, device="musa"))


@pytest.mark.parametrize(
    "rows,cols,k",
    [
        (64, 896, 16),  # below the router's row floor
        (16384, 896, 16),  # routing shape the router serves
        (16384, 192, 16),  # narrow width: the router must keep this band
        (8192, 1024, 32),  # widest routing shape
    ],
)
def test_topk_auto_dispatch_shapes_are_exact(rows, cols, k):
    """Whatever auto picks for these routing shapes must be exact.

    The row floor only changes which backend runs; the contract does not.
    """
    torch.manual_seed(0)
    x = torch.randn(rows, cols, device="musa")
    values, ids = mate.topk(x, k, sorted=True)
    ref_values, ref_ids = _ref_topk(x, k)
    assert torch.equal(ids, ref_ids)
    assert torch.equal(values, ref_values.float())


def test_topk_signed_zero_ties():
    """-0.0 compares equal to +0.0, so both radix and sorted paths treat them as
    ties (smaller column wins) consistently. torch.argsort instead ranks +0 above
    -0, so we validate by value (numerically -0 == +0) rather than exact column."""
    scores = torch.zeros(16, 64, device="musa", dtype=torch.float32)
    scores[:, ::2] = -0.0
    scores[:, 5] = 1.0
    scores[:, 11] = 0.5
    for k in (1, 4, 8, 16):
        ref_values, _ = _ref_topk(scores, k)
        values, ids = mate.topk(scores, k, sorted=True)
        assert torch.equal(values, ref_values.float())
        assert torch.equal(values, torch.gather(scores, -1, ids.long()))
        ids_unsorted = mate.topk(scores, k, output="indices")
        assert torch.equal(
            torch.gather(scores, -1, ids_unsorted.long()).sort(dim=-1).values,
            ref_values.float().sort(dim=-1).values,
        )


def _reference(scores, k, lengths=None):
    # CPU stable sort treats +/-0 as equal; normalize explicitly so GPU radix
    # implementations of argsort cannot accidentally define the tie reference.
    x = scores.detach().cpu().float().reshape(-1, scores.shape[-1])
    normalized = torch.where(x == 0, torch.zeros_like(x), x)
    valid = torch.full((x.shape[0],), x.shape[1], dtype=torch.int32)
    if lengths is not None:
        valid = lengths.detach().cpu()
    values = torch.full((x.shape[0], k), float("-inf"))
    indices = torch.full((x.shape[0], k), -1, dtype=torch.int32)
    for row in range(x.shape[0]):
        n = min(k, int(valid[row]))
        ids = torch.argsort(
            normalized[row, : valid[row]], descending=True, stable=True
        )[:n]
        indices[row, :n] = ids.to(torch.int32)
        values[row, :n] = x[row, ids]
    shape = scores.shape[:-1] + (k,)
    return values.reshape(shape), indices.reshape(shape)


def _check_indexer(scores, k, *, lengths=None, sorted=True, backend="musa"):
    expected_values, expected_ids = _reference(scores, k, lengths)
    values, ids = mate.topk(
        scores, k, lengths=lengths, sorted=sorted, override_backend=backend
    )
    actual_ids, actual_values = ids.cpu(), values.cpu()
    assert actual_ids.dtype == torch.int32
    assert actual_values.dtype == torch.float32
    if sorted:
        assert torch.equal(actual_ids, expected_ids)
        assert torch.equal(actual_values, expected_values)
    else:
        assert torch.equal(actual_ids.sort(-1).values, expected_ids.sort(-1).values)
        assert torch.equal(
            actual_values.sort(-1).values, expected_values.sort(-1).values
        )
        gathered = scores.cpu().float().gather(-1, actual_ids.clamp_min(0).long())
        assert torch.equal(
            actual_values, gathered.masked_fill(actual_ids < 0, float("-inf"))
        )
    return values, ids


@pytest.mark.parametrize(
    "shape", [(1, 16384), (2, 65536), (6, 131072), (32, 65536), (128, 65536)]
)
@pytest.mark.parametrize("output", ["both", "values", "indices"])
@pytest.mark.parametrize("sorted", [False, True])
def test_indexer_shared_bf16_selectors(shape, output, sorted):
    torch.manual_seed(1973)
    cpu = torch.randint(-3, 4, shape).to(torch.bfloat16)
    cpu[:, ::7] = -0.0
    cpu[:, 11] = float("inf")
    cpu[:, 13] = float("-inf")
    source = cpu.to("musa")
    expected_values, expected_ids = _reference(source, 512)
    values = (
        torch.empty((shape[0], 512), device="musa") if output != "indices" else None
    )
    indices = (
        torch.empty((shape[0], 512), device="musa", dtype=torch.int32)
        if output != "values"
        else None
    )
    result = mate.topk(
        source,
        512,
        output=output,
        sorted=sorted,
        values=values,
        indices=indices,
        override_backend="musa",
    )
    if output == "both":
        actual_values, actual_ids = result
    elif output == "values":
        actual_values, actual_ids = result, None
    else:
        actual_values, actual_ids = None, result
    if actual_ids is not None:
        assert actual_ids.data_ptr() == indices.data_ptr()
        actual = actual_ids.cpu()
        assert (
            torch.equal(actual, expected_ids)
            if sorted
            else torch.equal(actual.sort(-1).values, expected_ids.sort(-1).values)
        )
    if actual_values is not None:
        assert actual_values.data_ptr() == values.data_ptr()
        actual = actual_values.cpu()
        assert (
            torch.equal(actual, expected_values)
            if sorted
            else torch.equal(actual.sort(-1).values, expected_values.sort(-1).values)
        )


def test_indexer_persistent_values_graph_replay():
    from mate.topk_kernels.indexer import get_topk_indexer_module
    from mate.topk_kernels.policy import persistent_config, workspace_words

    # Allocate outside capture: the installed MUSA caching allocator cannot
    # allocate in a graph. Exercise the allocation-free native entry directly.
    source = torch.randn(2, 65536, device="musa", dtype=torch.bfloat16)
    values = torch.empty((2, 512), device="musa")
    indices = torch.empty((2, 512), device="musa", dtype=torch.int32)
    config = persistent_config(2, 65536)
    workspace = torch.empty(
        workspace_words(2, 65536, 512, config), device="musa", dtype=torch.int32
    )
    module = get_topk_indexer_module()

    def run():
        return module.run_indexer_native(
            source,
            None,
            values,
            indices,
            512,
            True,
            workspace,
            *config,
        )

    run()
    torch.musa.synchronize()
    graph = torch.musa.MUSAGraph()
    with torch.musa.graph(graph):
        run()
    for seed in (3, 17, 91):
        torch.manual_seed(seed)
        cpu = torch.randint(-3, 4, source.shape).to(torch.bfloat16)
        source.copy_(cpu)
        graph.replay()
        expected_values, expected_ids = _reference(cpu, 512)
        assert torch.equal(indices.cpu(), expected_ids)
        assert torch.equal(values.cpu(), expected_values)


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16, torch.float16])
@pytest.mark.parametrize(
    "cols,k", [(1025, 1), (4099, 33), (8193, 512), (16385, 1024), (32769, 2048)]
)
@pytest.mark.parametrize("sorted", [False, True])
def test_indexer_dense_long_rows(dtype, cols, k, sorted):
    torch.manual_seed(17)
    _check_indexer(torch.randn(5, cols, device="musa", dtype=dtype), k, sorted=sorted)


@pytest.mark.parametrize("cols,k", [(37, 37), (1023, 511), (2049, 2048)])
@pytest.mark.parametrize("sorted", [False, True])
def test_indexer_non_power_of_two(cols, k, sorted):
    _check_indexer(torch.randn(3, cols, device="musa"), k, sorted=sorted)


@pytest.mark.parametrize("sorted", [False, True])
@pytest.mark.parametrize("k", [16, 512, 2048])
def test_indexer_prefix_lengths_and_padding(sorted, k):
    cols = 4099
    scores = torch.randn(2, 3, cols, device="musa")
    # Include empty, shorter-than-k, exact-k and full rows, and a real -inf.
    lengths = torch.tensor(
        [0, 1, k - 1, k, cols - 1, cols], dtype=torch.int32, device="musa"
    )
    scores[0, 1, 0] = float("-inf")
    _check_indexer(scores, k, lengths=lengths, sorted=sorted, backend="auto")


@pytest.mark.parametrize("kind", ["ties", "equal", "signed_zero", "neg_inf"])
@pytest.mark.parametrize("sorted", [False, True])
def test_indexer_exact_ties(kind, sorted):
    cols, k = 4099, 512
    if kind == "ties":
        scores = torch.randint(-2, 3, (3, cols), device="musa").float()
    elif kind == "equal":
        scores = torch.ones(3, cols, device="musa")
    elif kind == "signed_zero":
        scores = torch.zeros(3, cols, device="musa")
        scores[:, ::2] = -0.0
        scores[:, 5] = 1.0
        scores[:, 11] = 0.5
    else:
        scores = torch.full((3, cols), float("-inf"), device="musa")
        scores[0, 30] = 1.0
    _check_indexer(scores, k, sorted=sorted)


@pytest.mark.parametrize("output", ["both", "indices", "values"])
@pytest.mark.parametrize("sorted", [False, True])
def test_indexer_preallocated_and_noncontiguous(output, sorted):
    scores = torch.randn(4099, 2, 3, device="musa").permute(1, 2, 0)
    lengths = torch.tensor(
        [0, 4099, 31, 4099, 512, 4098], dtype=torch.int32, device="musa"
    )
    values = torch.empty(2, 3, 512, device="musa")
    indices = torch.empty(2, 3, 512, device="musa", dtype=torch.int32)
    result = mate.topk(
        scores,
        512,
        lengths=lengths,
        sorted=sorted,
        output=output,
        values=values,
        indices=indices,
        override_backend="musa",
    )
    expected_values, expected_ids = _reference(scores, 512, lengths)
    if output == "both":
        out_values, out_ids = result
    else:
        out_values = result if output == "values" else None
        out_ids = result if output == "indices" else None
    if out_values is not None:
        assert out_values.data_ptr() == values.data_ptr()
        actual = out_values.cpu()
        assert torch.equal(
            actual if sorted else actual.sort(-1).values,
            expected_values if sorted else expected_values.sort(-1).values,
        )
    if out_ids is not None:
        assert out_ids.data_ptr() == indices.data_ptr()
        actual = out_ids.cpu()
        assert torch.equal(
            actual if sorted else actual.sort(-1).values,
            expected_ids if sorted else expected_ids.sort(-1).values,
        )


def test_indexer_one_dimensional_and_empty_batch():
    _check_indexer(torch.randn(4099, device="musa"), 512)
    for shape in [(0, 4099), (2, 0, 4099)]:
        x = torch.empty(shape, device="musa")
        values, ids = mate.topk(
            x,
            512,
            lengths=torch.empty(0, dtype=torch.int32, device="musa"),
            override_backend="musa",
        )
        assert values.shape == ids.shape == shape[:-1] + (512,)


def _coarse_adversarial_scores(case, cols):
    """Construct fp32 edge cases on CPU, without device arithmetic or FTZ."""
    positions = torch.arange(cols, dtype=torch.int32)
    maximum = torch.finfo(torch.float32).max
    if case == "finite_extremes":
        # max - min overflows fp32 although every score itself is finite.
        scores = torch.linspace(-1.0, 1.0, cols) * maximum
        scores[::7] = maximum
        scores[1::7] = -maximum
    elif case == "subnormal":
        # Integer bit patterns preserve distinctions below the smallest normal.
        scores = (positions % 4096 + 1).view(torch.float32)
        scores[::2] = -scores[::2]
    elif case == "narrow_nextafter":
        # Consecutive representable numbers near 1; many bins are less than an
        # ulp wide. Include both immediate neighbours of an exact power of two.
        scores = (positions % 17 + 0x3F800000 - 8).view(torch.float32)
    elif case == "infinities":
        scores = (positions % 13 - 6).float()
        scores[::7] = float("inf")
        scores[1::7] = float("-inf")
        scores[2::7] = maximum
        scores[3::7] = -maximum
    elif case == "zero_outliers":
        scores = torch.zeros(cols)
        scores[::2] = -0.0
        scores[5] = 1e30
        scores[11] = -1e30
        scores[17] = 1.0
        scores[23] = -1.0
    elif case == "collapsed_bin":
        # Outliers set a wide range; >2048 distinct interior candidates land in
        # one equal-width coarse bin. Exact fallback must refine their scores.
        scores = (positions % 4093).float() * 1e-6 + 1.0
        scores[5] = 1e30
        scores[11] = -1e30
    elif case == "large_tie":
        # Nondegenerate range but pivot population >2048: equal scores must
        # choose ascending original columns, not histogram insertion order.
        scores = torch.ones(cols)
        scores[5] = 100.0
        scores[11] = -100.0
        assert int((scores == 1.0).sum()) > 2048
    else:
        assert case == "bin_boundaries"
        # Endpoints plus one ulp on either side of exact multiples of 1/1024.
        base = (positions % 1025).float() / 1024.0
        scores = base.clone()
        scores[::3] = torch.nextafter(
            base[::3], torch.full_like(base[::3], -float("inf"))
        )
        scores[1::3] = torch.nextafter(
            base[1::3], torch.full_like(base[1::3], float("inf"))
        )
        scores[0], scores[-1] = 0.0, 1.0
    return scores


@pytest.mark.parametrize(
    "case,k",
    [
        ("finite_extremes", 512),
        ("subnormal", 512),
        ("narrow_nextafter", 1024),
        ("infinities", 2048),
        ("zero_outliers", 512),
        ("collapsed_bin", 2048),
        ("large_tie", 2048),
        ("bin_boundaries", 1024),
    ],
)
@pytest.mark.parametrize("with_lengths", [False, True])
@pytest.mark.parametrize("output", ["both", "indices", "values"])
@pytest.mark.parametrize("sorted", [False, True])
def test_indexer_coarse_adversarial(case, k, with_lengths, output, sorted):
    cols = 8193
    base = _coarse_adversarial_scores(case, cols)
    # Different column orders expose tie-breaking and boundary placement errors.
    scores_cpu = torch.stack(
        [base, base.flip(0), base.roll(37), base.roll(-19), base.flip(0), base]
    )
    lengths_cpu = None
    if with_lengths:
        lengths_cpu = torch.tensor([0, 1, k - 1, k, cols - 1, cols], dtype=torch.int32)
        for row, length in enumerate(lengths_cpu.tolist()):
            # An invalid suffix may contain the largest possible scores. It must
            # neither affect range estimation nor enter the selected set.
            scores_cpu[row, length:] = float("inf")
        # A real -inf remains a valid selection, unlike padded index -1.
        scores_cpu[1, 0] = float("-inf")
    expected_values, expected_ids = _reference(scores_cpu, k, lengths_cpu)
    scores = scores_cpu.to("musa")
    lengths = lengths_cpu.to("musa") if lengths_cpu is not None else None
    values = torch.empty(6, k, device="musa", dtype=torch.float32)
    indices = torch.empty(6, k, device="musa", dtype=torch.int32)
    result = mate.topk(
        scores,
        k,
        lengths=lengths,
        output=output,
        values=values if output != "indices" else None,
        indices=indices if output != "values" else None,
        sorted=sorted,
        override_backend="musa",
    )
    if output == "both":
        actual_values, actual_ids = result
    else:
        actual_values = result if output == "values" else None
        actual_ids = result if output == "indices" else None
    if actual_values is not None:
        assert actual_values.data_ptr() == values.data_ptr()
        assert actual_values.dtype == torch.float32
        actual_values = actual_values.cpu()
        assert torch.equal(
            actual_values if sorted else actual_values.sort(-1).values,
            expected_values if sorted else expected_values.sort(-1).values,
        )
    if actual_ids is not None:
        assert actual_ids.data_ptr() == indices.data_ptr()
        assert actual_ids.dtype == torch.int32
        actual_ids = actual_ids.cpu()
        assert torch.equal(
            actual_ids if sorted else actual_ids.sort(-1).values,
            expected_ids if sorted else expected_ids.sort(-1).values,
        )
    if output == "both":
        gathered = scores_cpu.gather(-1, actual_ids.clamp_min(0).long())
        assert torch.equal(
            actual_values, gathered.masked_fill(actual_ids < 0, float("-inf"))
        )


@pytest.mark.parametrize("rows", [511, 512, 513])
def test_indexer_tme_policy_boundary(rows):
    torch.manual_seed(321)
    x = torch.randn(rows, 2048, device="musa", dtype=torch.bfloat16)
    for sorted in (False, True):
        _check_indexer(x, 512, sorted=sorted)


def test_indexer_bf16_unaligned_base_fallback():
    torch.manual_seed(322)
    storage = torch.randn(3 * 2048 + 1, device="musa", dtype=torch.bfloat16)
    x = storage[1:].view(3, 2048)
    assert x.is_contiguous() and x.data_ptr() % 256 != 0
    _check_indexer(x, 512, sorted=True)


@pytest.mark.parametrize("cols", [2048, 4096, 8192, 131072])
@pytest.mark.parametrize("k", [1, 512, 2048])
@pytest.mark.parametrize("sorted", [False, True])
def test_indexer_aligned_bf16_tiles(cols, k, sorted):
    torch.manual_seed(211)
    cpu = torch.randint(-3, 4, (6, cols)).float()
    cpu[4, 5], cpu[4, 10] = float("inf"), float("-inf")
    cpu[5] = 0.0
    cpu[5, ::2] = -0.0
    lens_cpu = torch.tensor([0, 1, k - 1, k, cols - 1, cols], dtype=torch.int32)
    for row, n in enumerate(lens_cpu.tolist()):
        cpu[row, n:] = float("inf")
    cpu[1, 0] = float("-inf")
    x = cpu.to(device="musa", dtype=torch.bfloat16)
    lengths = lens_cpu.musa()
    expected_v, expected_i = _reference(cpu, k, lens_cpu)
    for output in ("both", "indices", "values"):
        v = torch.empty(6, k, device="musa", dtype=torch.float32)
        ids = torch.empty(6, k, device="musa", dtype=torch.int32)
        result = mate.topk(
            x,
            k,
            lengths=lengths,
            sorted=sorted,
            output=output,
            values=v if output != "indices" else None,
            indices=ids if output != "values" else None,
            override_backend="musa",
        )
        actual_v, actual_i = (
            result
            if output == "both"
            else ((None, result) if output == "indices" else (result, None))
        )
        if actual_v is not None:
            assert actual_v.data_ptr() == v.data_ptr()
            got = actual_v.cpu()
            assert torch.equal(
                got if sorted else got.sort(-1).values,
                expected_v if sorted else expected_v.sort(-1).values,
            )
        if actual_i is not None:
            assert actual_i.data_ptr() == ids.data_ptr()
            got = actual_i.cpu()
            assert torch.equal(
                got if sorted else got.sort(-1).values,
                expected_i if sorted else expected_i.sort(-1).values,
            )


@pytest.mark.parametrize(
    "cols", [1, 511, 512, 513, 1024, 1025, 2048, 2049, 2304, 4095, 4096, 4097]
)
@pytest.mark.parametrize("k", [1, 32, 512, 1024])
def test_short_bf16_boundaries(cols, k):
    if k > cols:
        pytest.skip("k must not exceed cols")
    torch.manual_seed(cols * 17 + k)
    x = torch.randn(3, cols, device="musa", dtype=torch.bfloat16)
    expected_values, expected_ids = _reference(x, k)
    lengths = torch.full((3,), cols, dtype=torch.int32, device="musa")
    values, ids = mate.topk(x, k, lengths=lengths, sorted=True, override_backend="musa")
    assert values.dtype == torch.float32 and ids.dtype == torch.int32
    assert torch.equal(values.cpu(), expected_values)
    assert torch.equal(ids.cpu(), expected_ids)


@pytest.mark.parametrize("k", [1, 32, 512, 1024, 2048])
def test_short_bf16_all_output_modes_and_preallocation(k):
    cols = max(2304, k)
    x = torch.randn(2, cols, device="musa", dtype=torch.bfloat16)
    expected_values, expected_ids = _reference(x, k)
    values_out = torch.empty((2, k), device="musa", dtype=torch.float32)
    ids_out = torch.empty((2, k), device="musa", dtype=torch.int32)
    values, ids = mate.topk(
        x,
        k,
        sorted=False,
        output="both",
        values=values_out,
        indices=ids_out,
        override_backend="musa",
    )
    assert (
        values.data_ptr() == values_out.data_ptr()
        and ids.data_ptr() == ids_out.data_ptr()
    )
    assert torch.equal(
        torch.sort(ids.cpu(), dim=-1).values, torch.sort(expected_ids, dim=-1).values
    )
    assert torch.equal(
        torch.sort(values.cpu(), dim=-1).values,
        torch.sort(expected_values, dim=-1).values,
    )
    assert (
        mate.topk(x, k, output="indices", override_backend="musa").dtype == torch.int32
    )
    assert (
        mate.topk(x, k, output="values", override_backend="musa").dtype == torch.float32
    )


@pytest.mark.parametrize("sorted", [False, True])
@pytest.mark.parametrize("cols", [1024, 2048, 2049, 4096])
def test_short_bf16_ties_signed_zero_infinities(sorted, cols):
    k = 512
    x = torch.zeros((3, cols), device="musa", dtype=torch.bfloat16)
    x[:, ::2] = -0.0
    x[:, 7] = float("inf")
    x[:, 11] = float("-inf")
    x[1, 5] = 3.0
    expected_values, expected_ids = _reference(x, k)
    values, ids = mate.topk(x, k, sorted=sorted, override_backend="musa")
    if sorted:
        assert torch.equal(ids.cpu(), expected_ids)
        assert torch.equal(values.cpu(), expected_values)
    else:
        assert torch.equal(
            torch.sort(ids.cpu(), dim=-1).values,
            torch.sort(expected_ids, dim=-1).values,
        )
        assert torch.equal(
            torch.sort(values.cpu(), dim=-1).values,
            torch.sort(expected_values, dim=-1).values,
        )


@pytest.mark.parametrize("length", [0, 1, 31, 32, 511, 512, 1023, 1024, 2048])
def test_short_bf16_lengths_padding(length):
    cols, k = 2049, 1024
    x = torch.randn(2, cols, device="musa", dtype=torch.bfloat16)
    lengths = torch.tensor([length, cols], device="musa", dtype=torch.int32)
    values, ids = mate.topk(x, k, lengths=lengths, sorted=True, override_backend="musa")
    expected_values = torch.full((2, k), float("-inf"))
    expected_ids = torch.full((2, k), -1, dtype=torch.int32)
    for row, n in enumerate(lengths.cpu().tolist()):
        take = min(k, n)
        if take:
            ev, ei = _reference(x[row : row + 1, :n], take)
            expected_values[row, :take], expected_ids[row, :take] = ev[0], ei[0]
    assert torch.equal(values.cpu(), expected_values)
    assert torch.equal(ids.cpu(), expected_ids)


def test_short_bf16_noncontiguous_last_dim_copy():
    base = torch.randn(3, 4097, 2, device="musa", dtype=torch.bfloat16)
    x = base[:, :, 0]
    expected_values, expected_ids = _reference(x, 512)
    values, ids = mate.topk(x, 512, sorted=True, override_backend="musa")
    assert torch.equal(values.cpu(), expected_values)
    assert torch.equal(ids.cpu(), expected_ids)


def _same_set(got: torch.Tensor, want: torch.Tensor) -> bool:
    """Compare rows as multisets: the API leaves the output order unspecified."""
    return torch.equal(
        torch.sort(got.cpu(), dim=1).values, torch.sort(want.cpu(), dim=1).values
    )


@pytest.mark.parametrize(
    "rows,cols,k",
    [
        (8, 65536, 512),
        (16, 131072, 512),
        (8, 131072, 1024),
        (4, 131072, 100),
    ],
)
def test_singlepass_values_and_indices_match_reference(rows, cols, k):
    torch.manual_seed(0)
    scores = torch.randn(rows, cols, dtype=torch.float32, device="musa")
    values, ids = mate.topk(scores, k, override_backend="musa")
    ref_values, ref_ids = _reference(scores, k, None)
    assert _same_set(ids, ref_ids), "selected indices differ"
    assert torch.equal(values, scores.gather(1, ids.to(torch.int64)))
    assert _same_set(values, ref_values), "selected values differ"


def test_singlepass_sorted_output_is_descending():
    torch.manual_seed(1)
    scores = torch.randn(8, 131072, dtype=torch.float32, device="musa")
    values, ids = mate.topk(scores, 64, sorted=True, override_backend="musa")
    assert torch.all(values[:, 1:] <= values[:, :-1])
    assert torch.equal(values, scores.gather(1, ids.to(torch.int64)))


def test_singlepass_lengths_limit_the_candidates():
    torch.manual_seed(2)
    rows, cols, k = 8, 131072, 512
    scores = torch.randn(rows, cols, dtype=torch.float32, device="musa")
    lengths = torch.tensor(
        [131071, 4097, 9999, 65536, 32768, 100000, 5000, 131072],
        dtype=torch.int32,
        device="musa",
    )
    values, ids = mate.topk(scores, k, lengths=lengths, override_backend="musa")
    ref_values, ref_ids = _reference(scores, k, lengths)
    assert _same_set(ids, ref_ids), "selected indices differ"
    assert _same_set(values, ref_values), "selected values differ"


@pytest.mark.parametrize(
    "rows,cols,k",
    [
        (8, 131072, 512),  # long rows: the range this backend exists for
        (8, 32768, 512),  # just below it, so auto picks another backend
        (1, 131072, 512),  # single row
        (8, 131072, 32),  # small k on long rows
    ],
)
def test_singlepass_auto_path_is_exact_with_and_without_the_long_row_range(
    rows, cols, k
):
    """Exercise the default entry point, which carries no backend override.

    Which backend auto picks is a private scheduling decision and is not
    asserted here; the contract is that the public call returns the exact
    top-k, including on the neighbouring shapes where this backend is not the
    one selected.
    """
    torch.manual_seed(5)
    scores = torch.randn(rows, cols, dtype=torch.float32, device="musa")
    values, ids = mate.topk(scores, k)
    ref_values, ref_ids = _reference(scores, k, None)
    assert _same_set(ids, ref_ids), "selected indices differ"
    assert _same_set(values, ref_values), "selected values differ"
    assert torch.equal(values, scores.gather(1, ids.to(torch.int64)))


def test_singlepass_lengths_shorter_than_one_vector():
    """A valid prefix of 0-3 elements has no full vector to pre-scan.

    The window arithmetic divides by the vector count, so this used to divide by
    zero and leave the cutoff undefined; the winners are the valid columns and
    every remaining slot is the -inf / sentinel fill.
    """
    rows, cols, k = 4, 131072, 8
    torch.manual_seed(6)
    scores = torch.randn(rows, cols, dtype=torch.float32, device="musa")
    lengths = torch.tensor([0, 1, 2, 3], dtype=torch.int32, device="musa")
    values, ids = mate.topk(scores, k, lengths=lengths, override_backend="musa")
    for row, n in enumerate(lengths.tolist()):
        picked = [int(i) for i in ids[row].tolist() if int(i) >= 0]
        assert sorted(picked) == list(range(n)), (row, picked)
        assert int((ids[row] == -1).sum()) == k - n, row
        want = torch.sort(scores[row, :n], descending=True).values
        got = torch.sort(values[row][:n], descending=True).values
        assert torch.equal(got, want), row
        assert torch.all(values[row][n:] == float("-inf")), row


def test_topk_non_vector_width_matches_reference():
    """The public call supports widths outside the vectorized algorithm range."""
    torch.manual_seed(7)
    scores = torch.randn(3, 65537, dtype=torch.float32, device="musa")
    values, ids = mate.topk(scores, 32)
    ref_values, ref_ids = _reference(scores, 32, None)
    assert _same_set(ids, ref_ids), "selected indices differ"
    assert _same_set(values, ref_values), "selected values differ"


def test_singlepass_ties_are_broken_by_the_smaller_index():
    """Every score equal: the API orders ties by ascending column."""
    scores = torch.ones(8, 65536, dtype=torch.float32, device="musa")
    _values, ids = mate.topk(scores, 512, override_backend="musa")
    for row in range(scores.shape[0]):
        assert sorted(ids[row].tolist()) == list(range(512)), row


def test_singlepass_cutoff_ties_pick_the_smallest_columns():
    """A tie set larger than k, sitting on the cutoff only."""
    scores = torch.zeros(8, 65536, dtype=torch.float32, device="musa")
    scores[:, :600] = 1.0
    _values, ids = mate.topk(scores, 512, override_backend="musa")
    for row in range(scores.shape[0]):
        assert sorted(ids[row].tolist()) == list(range(512)), row


def test_singlepass_whole_row_in_one_radix_bucket_stays_exact():
    """Every value shares the top 16 bits, so the approximate superset cannot
    bound the cutoff and the compaction has to fall back to an exact one."""
    rows, cols, k = 8, 131072, 512
    step = torch.arange(cols, dtype=torch.float32, device="musa") * 2**-24
    scores = (1.0 + step).repeat(rows, 1).contiguous()
    values, ids = mate.topk(scores, k, override_backend="musa")
    ref_values, ref_ids = _reference(scores, k, None)
    assert _same_set(ids, ref_ids), "selected indices differ"
    assert _same_set(values, ref_values), "selected values differ"


def test_singlepass_signed_zero_ranks_with_positive_zero():
    """-0.0 compares equal to +0.0, so the tie order is by column."""
    scores = torch.zeros(8, 65536, dtype=torch.float32, device="musa")
    scores[:, ::2] = -0.0
    values, ids = mate.topk(scores, 512, override_backend="musa")
    for row in range(scores.shape[0]):
        assert sorted(ids[row].tolist()) == list(range(512)), row
    assert torch.all(values == 0.0)


def test_singlepass_auto_matches_explicit_backend():
    torch.manual_seed(3)
    scores = torch.randn(8, 131072, dtype=torch.float32, device="musa")
    auto_values, auto_ids = mate.topk(scores, 128)
    explicit_values, explicit_ids = mate.topk(scores, 128, override_backend="musa")
    assert _same_set(auto_ids, explicit_ids)
    assert _same_set(auto_values, explicit_values)


def test_singlepass_indices_only_output():
    torch.manual_seed(4)
    scores = torch.randn(8, 131072, dtype=torch.float32, device="musa")
    ids = mate.topk(scores, 256, output="indices", override_backend="musa")
    _ref_values, ref_ids = _reference(scores, 256, None)
    assert _same_set(ids, ref_ids), "selected indices differ"


@pytest.mark.parametrize("dtype,k", [(torch.float16, 128), (torch.float32, 2048)])
def test_topk_long_rows_outside_singlepass_range(dtype, k):
    scores = torch.randn(3, 65536, dtype=dtype, device="musa")
    values, ids = mate.topk(scores, k, sorted=True, override_backend="musa")
    expected_values, expected_ids = _reference(scores, k)
    assert torch.equal(ids.cpu(), expected_ids)
    assert torch.equal(values.cpu(), expected_values)


@pytest.mark.parametrize("k", [3, 8, 257])
@pytest.mark.parametrize("output", ["both", "indices", "values"])
@pytest.mark.parametrize(
    "prefix", [(-1.0, -3.0, -2.0), (0.0, -0.0, 0.0), (-float("inf"),) * 3]
)
def test_topk_sorted_short_prefix(k, output, prefix):
    scores = torch.full((4, 65536), -100.0, device="musa")
    scores[:, :3] = torch.tensor(prefix, device="musa")
    lengths = torch.tensor([0, 1, 2, 3], dtype=torch.int32, device="musa")
    expected_values, expected_ids = _reference(scores, k, lengths)
    result = mate.topk(
        scores,
        k,
        lengths=lengths,
        sorted=True,
        output=output,
        override_backend="musa",
    )
    if output == "both":
        values, ids = result
        assert torch.equal(values.cpu(), expected_values)
        assert torch.equal(ids.cpu(), expected_ids)
    else:
        expected = expected_ids if output == "indices" else expected_values
        assert torch.equal(result.cpu(), expected)


@pytest.mark.parametrize("k", [3, 4])
@pytest.mark.parametrize(
    "prefix", [(1.0, 2.0, 1.0, 2.0), (-0.0, 0.0, -0.0, 0.0), (-float("inf"),) * 4]
)
def test_topk_sorted_ties_follow_column_order(k, prefix):
    scores = torch.full((3, 65536), -100.0, device="musa")
    scores[:, :4] = torch.tensor(prefix, device="musa")
    lengths = torch.full((3,), 4, dtype=torch.int32, device="musa")
    expected_values, expected_ids = _reference(scores, k, lengths)
    values, ids = mate.topk(
        scores, k, lengths=lengths, sorted=True, override_backend="musa"
    )
    assert torch.equal(ids.cpu(), expected_ids)
    assert torch.equal(values.cpu(), expected_values)


@pytest.mark.parametrize(
    "dtype,cols,sorted,row_floor",
    [
        (torch.float32, 128, False, 1),
        (torch.float32, 256, False, 128),
        (torch.float32, 512, True, 1),
        (torch.float32, 512, False, 512),
        (torch.float32, 896, True, 512),
        (torch.float32, 896, False, 1024),
        (torch.bfloat16, 256, True, 1),
        (torch.bfloat16, 256, False, 512),
        (torch.bfloat16, 512, True, 512),
        (torch.bfloat16, 512, False, 1024),
        (torch.bfloat16, 1024, True, 1024),
        (torch.bfloat16, 1024, False, 8192),
    ],
)
def test_topk_public_row_boundaries(dtype, cols, sorted, row_floor):
    for rows in {max(1, row_floor - 1), row_floor}:
        scores = torch.randn(rows, cols, dtype=dtype, device="musa")
        values, ids = mate.topk(scores, 16, sorted=sorted, override_backend="musa")
        expected_values, expected_ids = _reference(scores, 16)
        if sorted:
            assert torch.equal(ids.cpu(), expected_ids)
            assert torch.equal(values.cpu(), expected_values)
        else:
            assert _same_set(ids, expected_ids)
            assert _same_set(values, expected_values)
        assert torch.equal(values, scores.gather(1, ids.long()).float())


@pytest.mark.parametrize("experts,k", [(1, 1), (8, 4)])
def test_topk_benchmark_verifies_each_normalized_weight(experts, k):
    operator = TopkOperator()
    inputs = operator.generate(
        TopkWorkload(
            num_rows=3,
            num_experts=experts,
            topk=k,
            pattern="tie_heavy",
            renormalize=True,
        )
    )
    reference = operator.reference(inputs)
    outputs = operator.call(inputs)
    operator.verify(inputs, outputs, reference)
    wrong = TopkOutputs(
        indices=outputs.indices, values=torch.full_like(outputs.values, 1.0 / k)
    )
    with pytest.raises(AssertionError):
        operator.verify(inputs, wrong, reference)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
@pytest.mark.parametrize("need_values", [False, True])
def test_router_benchmark_reference_returns_public_outputs(dtype, need_values):
    scores = (
        torch.arange(1, 17, device="musa", dtype=torch.float32).to(dtype).repeat(3, 1)
    )
    bias = torch.arange(16, device="musa", dtype=torch.float32) * -2
    result = _torch_baseline(scores, 4, bias, need_values)()
    values, ids = result if need_values else (None, result)
    assert ids.dtype == torch.int32
    assert torch.equal(
        torch.sort(ids.cpu(), dim=-1).values, torch.arange(4).int().repeat(3, 1)
    )
    if need_values:
        assert values.dtype == torch.float32
        picked = scores.cpu().float().gather(1, ids.cpu().long())
        expected = picked / picked.sum(-1, keepdim=True)
        torch.testing.assert_close(values.cpu(), expected)


def test_router_benchmark_checks_unsorted_normalized_output(monkeypatch):
    # Values+normalization and indices-only may select different algorithms;
    # compare their selected sets, without imposing an order on unsorted calls.
    monkeypatch.setattr(bench_topk_router, "_bench_ms", lambda *args, **kwargs: 1.0)
    bench_topk_router.bench_case(
        rows=4,
        cols=128,
        k=8,
        dtype=torch.bfloat16,
        pattern="tie_heavy",
        fusion="renorm",
        warmup=0,
        iters=1,
        l2_flush=False,
        check=True,
    )


@pytest.mark.mate_dry_run
@pytest.mark.parametrize(
    "cols,dtype,biased",
    [
        (128, torch.float32, True),
        (4096, torch.float16, False),
        (32768, torch.bfloat16, False),
        (65536, torch.float32, False),
    ],
)
def test_topk_compile_and_execute(cols, dtype, biased):
    # Non-contiguous scores and a BF16 bias require preparation in normal mode.
    scores = torch.randn(3, cols, 2, dtype=dtype, device="musa")[:, :, 0]
    bias = torch.randn(cols, dtype=torch.bfloat16, device="musa") if biased else None
    values, ids = mate.topk(
        scores,
        8,
        correction_bias=bias,
        renormalize=biased,
        sorted=True,
        override_backend="musa",
    )
    raise_complete_if_dry_run()
    cpu = scores.cpu().float()
    ranking = cpu + bias.cpu().float() if biased else cpu
    expected_ids = torch.argsort(ranking, descending=True, stable=True)[:, :8]
    expected = cpu.gather(1, expected_ids)
    if biased:
        expected = expected / (expected.sum(-1, keepdim=True) + 1e-20)
    assert torch.equal(ids.cpu(), expected_ids.int())
    torch.testing.assert_close(values.cpu(), expected, rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize(
    "cols,dtype,biased",
    [
        (128, torch.float32, True),
        (4096, torch.float16, False),
        (32768, torch.bfloat16, False),
        (65536, torch.float32, False),
    ],
)
def test_topk_dry_run_preserves_real_outputs(
    monkeypatch, tmp_path, cols, dtype, biased
):
    scores = torch.randn(3, cols, 2, dtype=dtype, device="musa")[:, :, 0]
    bias = torch.randn(cols, dtype=torch.bfloat16, device="musa") if biased else None
    values = torch.full((3, 8), -12345.0, device="musa")
    ids = torch.full((3, 8), -12345, dtype=torch.int32, device="musa")
    # Build outside profiling. The marked compile test separately covers cold
    # compilation; this trace checks preparation as well as the FFI launch.
    mate.topk(
        scores, 8, correction_bias=bias, renormalize=biased, override_backend="musa"
    )
    torch.musa.synchronize()
    with monkeypatch.context() as context:
        context.setenv("MATE_DRY_RUN", "1")
        is_dry_run_enabled.cache_clear()
        try:
            with torch.profiler.profile(
                activities=[
                    torch.profiler.ProfilerActivity.CPU,
                    torch.profiler.ProfilerActivity.MUSA,
                ]
            ) as profiler:
                result = mate.topk(
                    scores,
                    8,
                    correction_bias=bias,
                    renormalize=biased,
                    sorted=True,
                    values=values,
                    indices=ids,
                    override_backend="musa",
                )
                torch.musa.synchronize()
        finally:
            is_dry_run_enabled.cache_clear()
    trace = tmp_path / "dry-run.json"
    profiler.export_chrome_trace(str(trace))
    gpu_events = [
        event
        for event in json.loads(trace.read_text())["traceEvents"]
        if event.get("cat") in ("kernel", "gpu_memcpy", "gpu_memset")
    ]
    assert not gpu_events
    assert result[0] is values and result[1] is ids
    assert torch.all(values == -12345.0)
    assert torch.all(ids == -12345)
