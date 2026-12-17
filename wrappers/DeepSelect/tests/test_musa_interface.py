"""DeepSelect public semantics and native MUSA execution coverage."""

import json
import subprocess
import sys

import pytest
import torch

from deep_select import interface as deep_select_interface
from deep_select import topk
from deep_select._build import get_topk_deepselect_bridge_module
from torch._subclasses.fake_tensor import FakeTensor

from mate.execution_context import (
    MateDryRunComplete,
    dry_run_context,
    is_dry_run_enabled,
    raise_complete_if_dry_run,
)
from mate.testing import supported_musa_compute_capability


pytestmark = pytest.mark.skipif(
    not getattr(torch, "musa", None) or not torch.musa.is_available(),
    reason="requires MUSA",
)


def test_mate_indexer_values_indices_and_end():
    x = torch.randn(3, 1025, device="musa", dtype=torch.bfloat16)
    end = torch.tensor([0, 4, 1025], device="musa", dtype=torch.int32)
    values, ids = topk(
        x, 8, end=end, indices_type=torch.int32, abort_when_nan_found=True
    )
    assert values.dtype == torch.bfloat16 and ids.dtype == torch.int32
    assert torch.equal(ids[0], torch.full_like(ids[0], 2147483647))
    assert torch.equal(values[0], torch.full_like(values[0], float("-inf")))


def test_mate_indexer_offset_and_output_buffers():
    x = torch.randn(2, 2049, device="musa", dtype=torch.bfloat16)
    offset = torch.tensor([100, 200], device="musa", dtype=torch.int32)
    values_out = torch.empty((2, 16), device="musa", dtype=torch.bfloat16)
    ids_out = torch.empty((2, 16), device="musa", dtype=torch.int64)
    values, ids = topk(
        x,
        16,
        output_idx_offset=offset,
        output_value=values_out,
        output_idx=ids_out,
        indices_type=torch.int64,
        abort_when_nan_found=True,
    )
    assert values.data_ptr() == values_out.data_ptr()
    assert ids.data_ptr() == ids_out.data_ptr()
    assert torch.all(ids >= offset[:, None])


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("indices_type", [torch.int32, torch.int64])
def test_nan_abort_false_sets_upstream_sentinel(dtype, indices_type):
    x = torch.randn(2, 1025, device="musa", dtype=dtype)
    x[0, 17] = float("nan")
    _, ids = topk(
        x, 8, indices_type=indices_type, return_value=False, abort_when_nan_found=False
    )
    assert ids[0, 0].item() == 0x3F3F3F3F


def test_end_at_most_k_preserves_nan_direct_copy():
    x = torch.tensor([[float("nan"), 2.0, 1.0, 0.0]], device="musa")
    end = torch.tensor([2], device="musa", dtype=torch.int32)
    values, ids = topk(x, 3, end=end, abort_when_nan_found=True)
    assert ids[0, :2].tolist() == [0, 1]
    assert torch.isnan(values[0, 0]) and values[0, 1].item() == 2.0
    assert torch.isneginf(values[0, 2])


def test_nan_in_invalid_suffix_does_not_trigger_sentinel():
    x = torch.randn(1, 1025, device="musa", dtype=torch.float32)
    x[0, 1000] = float("nan")
    end = torch.tensor([8], device="musa", dtype=torch.int32)
    _, ids = topk(x, 8, end=end, abort_when_nan_found=False)
    assert ids[0, 0].item() != 0x3F3F3F3F


@pytest.mark.parametrize(
    "shape, sorted_values, k, nan",
    [
        ((1, 1025), False, 8, "nan"),
        ((6, 65536), True, 8, "nan"),
        ((6, 129280), True, 512, "-nan"),
    ],
)
def test_nan_abort_true_isolated_subprocess(shape, sorted_values, k, nan):
    script = f"""
import torch
from deep_select import topk
x = torch.randn({shape}, device="musa", dtype=torch.float32)
x[-1, -17] = float({nan!r})
topk(x, {k}, sorted={sorted_values}, abort_when_nan_found=True)
torch.musa.synchronize()
"""
    result = subprocess.run(
        [sys.executable, "-c", script], capture_output=True, text=True
    )
    assert result.returncode != 0, result.stdout + result.stderr
    diagnostics = result.stdout + result.stderr
    assert any(
        s in diagnostics
        for s in (
            "DeepSelect input contains NaN",
            "device-side assert",
            "Assertion",
            "assertion",
        )
    ), diagnostics


def _run(source, end, k, *, offset=None, fill=2147483647, abort=False):
    rows, cols = source.shape
    clean = torch.empty((rows, cols), device=source.device, dtype=torch.bfloat16)
    output = torch.empty((rows, k), device=source.device, dtype=torch.int32)
    flags = torch.empty((rows,), device=source.device, dtype=torch.int32)
    get_topk_deepselect_bridge_module().run_deepselect(
        source, end, output, offset, k, fill, int(abort), clean, flags
    )
    return output, flags


def test_native_short_padded_input_offset_fill_and_short_copy():
    rows, cols, k = 3, 1025, 512
    storage = torch.randn(rows, cols + 13, device="musa", dtype=torch.bfloat16)
    source = storage[:, :cols]
    source[0, 0] = float("nan")
    end = torch.tensor([0, 1, k - 1], device="musa", dtype=torch.int32)
    offset = torch.tensor([100, 200, 300], device="musa", dtype=torch.int32)
    output, flags = _run(source, end, k, offset=offset, fill=-77, abort=False)
    assert flags.cpu().tolist() == [0, 0, 0]
    assert torch.equal(output[0], torch.full_like(output[0], -77))
    assert torch.equal(
        output[1, :1], torch.tensor([200], device="musa", dtype=torch.int32)
    )
    assert torch.equal(
        output[1, 1:], torch.full((k - 1,), -77, device="musa", dtype=torch.int32)
    )
    assert torch.equal(
        output[2, : k - 1],
        torch.arange(0, k - 1, device="musa", dtype=torch.int32) + 300,
    )


def test_native_short_nan_invalid_suffix_and_sentinel():
    rows, cols, k = 2, 2049, 1024
    source = torch.randn(rows, cols, device="musa", dtype=torch.bfloat16)
    source[0, 1000] = float("nan")
    source[1, 3] = float("nan")
    end = torch.tensor([512, cols], device="musa", dtype=torch.int32)
    output, flags = _run(source, end, k, offset=None, abort=False)
    assert flags.cpu().tolist() == [0, 1]
    assert output[1, 0].item() == 0x3F3F3F3F
    # The short row is direct prefix semantics and does not NaN-abort.
    assert torch.equal(
        output[0, :512], torch.arange(512, device="musa", dtype=torch.int32)
    )
    assert torch.equal(
        output[0, 512:],
        torch.full((k - 512,), 2147483647, device="musa", dtype=torch.int32),
    )


@pytest.mark.parametrize("k", [512, 1024])
def test_native_short_matches_stable_cpu_oracle(k):
    rows, cols = 2, 2304
    source = torch.randn(rows, cols, device="musa", dtype=torch.bfloat16)
    end = torch.tensor([cols, cols], device="musa", dtype=torch.int32)
    output, flags = _run(source, end, k)
    expected = torch.argsort(source.float().cpu(), dim=1, descending=True, stable=True)[
        :, :k
    ].to(torch.int32)
    assert not bool(flags.any().item())
    assert torch.equal(
        torch.sort(output.cpu(), dim=1).values, torch.sort(expected, dim=1).values
    )


def test_native_short_histogram_epoch_stress():
    rows, cols, k = 1024, 2304, 512
    end_cpu = (8192 + torch.arange(1, rows + 1, dtype=torch.int32)) // 4
    end = end_cpu.to("musa")
    for seed in (915, 1701):
        torch.manual_seed(seed)
        storage = torch.randn(rows, 2560, device="musa", dtype=torch.bfloat16)
        source = storage[:, :cols]
        cpu = source.cpu().float()
        expected = torch.empty((rows, k), dtype=torch.int32)
        for row, n in enumerate(end_cpu.tolist()):
            expected[row] = torch.argsort(cpu[row, :n], descending=True, stable=True)[
                :k
            ].to(torch.int32)
        for _ in range(4):
            output, flags = _run(source, end, k, fill=-1)
            assert not bool(flags.any().item())
            assert torch.equal(output.cpu().sort(-1).values, expected.sort(-1).values)


def test_public_short_abort_true_retains_direct_nan_values():
    from deep_select import topk

    source = torch.tensor(
        [[float("nan"), 2.0, 1.0]], device="musa", dtype=torch.bfloat16
    )
    end = torch.tensor([2], device="musa", dtype=torch.int32)
    values, ids = topk(
        source, 16, end=end, indices_type=torch.int32, abort_when_nan_found=True
    )
    assert ids[0, :2].cpu().tolist() == [0, 1]
    assert torch.isnan(values[0, 0]) and values[0, 1].item() == 2.0
    assert torch.isneginf(values[0, 2:]).all()
    assert (ids[0, 2:] == 2147483647).all()


def test_bridge_live_padded_source_optional_end_offset_none():
    from deep_select._build import get_topk_deepselect_bridge_module

    rows, cols, k = 3, 1025, 32
    storage = torch.randn(rows, cols + 17, device="musa", dtype=torch.bfloat16)
    source = storage[:, :cols]
    clean = torch.empty((rows, cols), device="musa", dtype=torch.bfloat16)
    output = torch.empty((rows, k), device="musa", dtype=torch.int32)
    nanflags = torch.empty((rows,), device="musa", dtype=torch.int32)
    get_topk_deepselect_bridge_module().run_deepselect(
        source, None, output, None, k, 2147483647, 0, clean, nanflags
    )
    expected = torch.argsort(source.cpu().float(), dim=1, descending=True, stable=True)[
        :, :k
    ].to(torch.int32)
    assert torch.equal(output.cpu().sort(dim=1).values, expected.sort(dim=1).values)


def test_bridge_legacy_short_batch_above_parallel_grid_limit():
    from deep_select._build import get_topk_deepselect_bridge_module

    rows, cols, k = 65536, 16, 8
    source = torch.arange(cols, device="musa", dtype=torch.bfloat16)
    source = source.expand(rows, -1).contiguous()
    clean = torch.empty_like(source)
    output = torch.empty((rows, k), device="musa", dtype=torch.int32)
    nanflags = torch.empty((rows,), device="musa", dtype=torch.int32)
    get_topk_deepselect_bridge_module().run_deepselect(
        source, None, output, None, k, 2147483647, 0, clean, nanflags
    )
    expected = torch.arange(cols - k, cols, dtype=torch.int32).expand(rows, -1)
    assert torch.equal(output.cpu().sort(dim=1).values, expected)
    assert torch.count_nonzero(nanflags.cpu()).item() == 0


def test_bridge_live_nan_sentinel_and_short_copy():
    from deep_select._build import get_topk_deepselect_bridge_module

    rows, cols, k = 2, 1025, 8
    source = torch.randn(rows, cols, device="musa", dtype=torch.bfloat16)
    source[0, 17] = float("nan")
    end = torch.tensor([cols, 2], device="musa", dtype=torch.int32)
    offset = torch.tensor([100, 200], device="musa", dtype=torch.int32)
    clean = torch.empty_like(source)
    output = torch.empty((rows, k), device="musa", dtype=torch.int32)
    nanflags = torch.empty((rows,), device="musa", dtype=torch.int32)
    get_topk_deepselect_bridge_module().run_deepselect(
        source, end, output, offset, k, 2147483647, 0, clean, nanflags
    )
    assert output[0, 0].item() == 0x3F3F3F3F
    assert nanflags.cpu().tolist() == [1, 0]
    assert torch.equal(
        output[1, :2], torch.tensor([200, 201], device="musa", dtype=torch.int32)
    )


def test_bridge_rejects_unsupported_abort_mode():
    script = r"""import torch
from deep_select._build import get_topk_deepselect_bridge_module
x=torch.randn(1,1025,device="musa",dtype=torch.bfloat16); x[0,3]=float("nan")
out=torch.empty((1,8),device="musa",dtype=torch.int32); clean=torch.empty_like(x); flags=torch.empty((1,),device="musa",dtype=torch.int32)
get_topk_deepselect_bridge_module().run_deepselect(x,None,out,None,8,2147483647,1,clean,flags); torch.musa.synchronize()
"""
    result = subprocess.run(
        [sys.executable, "-c", script],
        check=False,
        capture_output=True,
        text=True,
    )
    assert result.returncode != 0
    diagnostics = result.stdout + result.stderr
    assert "Native DeepSelect bridge supports abort=False only" in diagnostics


def _fast_bridge(source, k, end=None, offset=None, fill=-77):
    from deep_select._build import get_topk_deepselect_bridge_module

    rows, cols = source.shape
    out = torch.empty((rows, k), dtype=torch.int32, device=source.device)
    scratch = None
    if cols > 16384 or k > 1024:
        parts = min(128, (cols + 4095) // 4096)
        scratch = torch.empty(
            (2 * rows * parts * 260,), dtype=torch.int32, device=source.device
        )
    get_topk_deepselect_bridge_module().run_deepselect_fast(
        source, end, out, offset, k, fill, scratch
    )
    return out


@pytest.mark.parametrize("cols", [1024, 4096, 4097, 16384, 131072, 1048576])
@pytest.mark.parametrize("pattern", ["normal", "ties"])
def test_fast_bridge_exact_ties_tail_and_strided_rows(cols, pattern):
    torch.manual_seed(cols)
    cpu = torch.randn(3, cols + 17, dtype=torch.bfloat16)
    if pattern == "ties":
        cpu = cpu.float().round().to(torch.bfloat16)
        cpu[:, ::2] = -0.0
        cpu[:, 7] = float("inf")
        cpu[:, 11] = float("-inf")
    source = cpu.to("musa")[:, :cols]
    k = min(cols, 512)
    expected = torch.argsort(cpu[:, :cols].float(), descending=True, stable=True)[
        :, :k
    ].to(torch.int32)
    result = _fast_bridge(source, k)
    assert torch.equal(result.cpu().sort(-1).values, expected.sort(-1).values)


@pytest.mark.parametrize("cols", [4096, 4097, 16384, 131072])
@pytest.mark.parametrize("k", [8, 1024, 2048])
def test_fast_bridge_lengths_nan_offset_and_fill(cols, k):
    sizes = [0, k - 1, k, k + 1, cols - 1, cols]
    cpu = torch.randn(len(sizes), cols, dtype=torch.bfloat16)
    cpu[0, 0] = float("nan")
    cpu[1, 0] = float("nan")  # Direct prefix copies do not inspect NaNs.
    cpu[4, -1] = float("nan")  # Invalid suffix must not set the sentinel.
    cpu[5, 17] = float("nan")
    offsets_cpu = torch.tensor([-100, 100, 200, 300, 400, 500], dtype=torch.int32)
    result = _fast_bridge(
        cpu.to("musa"),
        k,
        torch.tensor(sizes, device="musa", dtype=torch.int32),
        offsets_cpu.to("musa"),
    ).cpu()
    for row, size in enumerate(sizes[:-1]):
        if size <= k:
            expected = torch.full((k,), -77, dtype=torch.int32)
            expected[:size] = torch.arange(size, dtype=torch.int32) + offsets_cpu[row]
            assert torch.equal(result[row], expected)
        else:
            expected = torch.argsort(
                cpu[row, :size].float(), descending=True, stable=True
            )[:k]
            expected = expected.to(torch.int32) + offsets_cpu[row]
            assert torch.equal(result[row].sort().values, expected.sort().values)
    assert result[-1, 0].item() == 0x3F3F3F3F


def test_fast_bridge_graph_replay_reinitializes_workspace():
    from deep_select._build import get_topk_deepselect_bridge_module

    source = torch.randn(2, 65536, dtype=torch.bfloat16, device="musa")
    result = torch.empty((2, 512), dtype=torch.int32, device="musa")
    scratch = torch.empty((2 * 2 * 16 * 260,), dtype=torch.int32, device="musa")
    module = get_topk_deepselect_bridge_module()
    module.run_deepselect_fast(source, None, result, None, 512, -77, scratch)
    torch.musa.synchronize()
    graph = torch.musa.MUSAGraph()
    with torch.musa.graph(graph):
        module.run_deepselect_fast(source, None, result, None, 512, -77, scratch)
    for seed in (3, 17, 91):
        torch.manual_seed(seed)
        cpu = torch.randint(-3, 4, source.shape).to(torch.bfloat16)
        source.copy_(cpu)
        graph.replay()
        expected = torch.argsort(cpu.float(), descending=True, stable=True)[:, :512]
        assert torch.equal(
            result.cpu().sort(-1).values.long(), expected.sort(-1).values
        )


@pytest.mark.parametrize(
    "shape", [(1, 16384), (2, 65536), (6, 131072), (9, 65536), (1, 1048576)]
)
@pytest.mark.parametrize("pattern", ["normal", "ties", "zeros", "nan"])
def test_persistent_bridge_exact_indices_and_workspace_reuse(shape, pattern):
    rows, cols = shape
    parts, threads = deep_select_interface._persistent_config(rows, cols)
    k = 1024 if cols == 1048576 else 512
    torch.manual_seed(rows + cols)
    cpu = torch.randn(shape, dtype=torch.bfloat16)
    if pattern == "ties":
        cpu = cpu.float().round().to(torch.bfloat16)
    elif pattern == "zeros":
        cpu.zero_()
        cpu[:, ::2] = -0.0
        cpu[:, 7] = float("inf")
        cpu[:, 11] = float("-inf")
    elif pattern == "nan":
        cpu[:, -1] = float("nan")
    source = cpu.to("musa")
    out = torch.empty((rows, k), dtype=torch.int32, device="musa")
    from mate.topk_kernels.policy import workspace_words

    scratch = torch.full(
        (workspace_words(rows, cols, k, (parts, threads)),),
        1973,
        dtype=torch.int32,
        device="musa",
    )
    module = get_topk_deepselect_bridge_module()
    for _ in range(3):
        if not module.run_deepselect_persist(source, out, k, parts, threads, scratch):
            pytest.skip("cooperative persistent launch is unsupported")
        if pattern == "nan":
            assert (out[:, 0].cpu() == 0x3F3F3F3F).all()
        else:
            expected = torch.argsort(cpu.float(), descending=True, stable=True)[:, :k]
            assert torch.equal(
                out.cpu().sort(-1).values.long(), expected.sort(-1).values
            )


def test_public_persistent_concurrent_streams_preserve_exact_ties():
    streams = [torch.musa.Stream(), torch.musa.Stream()]
    cpu = [torch.randint(-2, 3, (2, 65536)).to(torch.bfloat16) for _ in streams]
    sources = [x.to("musa") for x in cpu]
    expected = [
        torch.argsort(x.float(), descending=True, stable=True)[:, :512] for x in cpu
    ]
    torch.musa.synchronize()
    outputs = []
    for _ in range(4):
        for i, stream in enumerate(streams):
            with torch.musa.stream(stream):
                _, out = topk(
                    sources[i],
                    512,
                    indices_type=torch.int32,
                    return_value=False,
                    abort_when_nan_found=False,
                )
                outputs.append((i, out))
    torch.musa.synchronize()
    for i, out in outputs:
        assert torch.equal(
            out.cpu().sort(-1).values.long(), expected[i].sort(-1).values
        )


def test_persistent_bridge_graph_replay_and_independent_workspaces():
    from deep_select._build import get_topk_deepselect_bridge_module

    module = get_topk_deepselect_bridge_module()
    source = torch.randn(2, 65536, dtype=torch.bfloat16, device="musa")
    outputs = [
        torch.empty((2, 512), dtype=torch.int32, device="musa") for _ in range(2)
    ]
    workspaces = [
        torch.empty((2 * 515 + 8 + 32 * 256,), dtype=torch.int32, device="musa")
        for _ in range(2)
    ]
    for out, scratch in zip(outputs, workspaces):
        if not module.run_deepselect_persist(source, out, 512, 16, 1024, scratch):
            pytest.skip("cooperative persistent launch is unsupported")
    torch.musa.synchronize()
    graphs = [torch.musa.MUSAGraph(), torch.musa.MUSAGraph()]
    for graph, out, scratch in zip(graphs, outputs, workspaces):
        with torch.musa.graph(graph):
            module.run_deepselect_persist(source, out, 512, 16, 1024, scratch)
    streams = [torch.musa.Stream(), torch.musa.Stream()]
    for _ in range(3):
        cpu = torch.randint(-3, 4, (2, 65536)).to(torch.bfloat16)
        source.copy_(cpu)
        torch.musa.synchronize()
        for graph, stream in zip(graphs, streams):
            with torch.musa.stream(stream):
                graph.replay()
        torch.musa.synchronize()
        expected = torch.argsort(cpu.float(), descending=True, stable=True)[:, :512]
        for out in outputs:
            assert torch.equal(
                out.cpu().sort(-1).values.long(), expected.sort(-1).values
            )


@pytest.mark.parametrize(
    "rows,cols,unaligned",
    [
        (1, 16384, False),
        (1, 131072, False),
        (3, 65536, False),
        (8, 32768, False),
        (9, 65536, False),
        (2, 65537, False),
        (1, 65536, True),
    ],
)
@pytest.mark.parametrize("k", [8, 2048])
def test_public_native_dispatch_exact_ties(rows, cols, unaligned, k):
    cpu = torch.randint(-3, 4, (rows, cols)).to(torch.bfloat16)
    cpu[:, ::2] = -0.0
    cpu[:, 7] = float("inf")
    cpu[:, 11] = float("-inf")
    storage = torch.empty(
        rows * cols + int(unaligned), dtype=torch.bfloat16, device="musa"
    )
    source = storage[int(unaligned) :].view(rows, cols)
    source.copy_(cpu)
    result = torch.empty((rows, k), dtype=torch.int32, device="musa")
    values, out = topk(
        source,
        k,
        indices_type=torch.int32,
        return_value=False,
        abort_when_nan_found=False,
        output_idx=result,
    )
    assert values is None and out.data_ptr() == result.data_ptr()
    expected = torch.argsort(cpu.float(), descending=True, stable=True)[:, :k]
    assert torch.equal(out.cpu().sort(-1).values.long(), expected.sort(-1).values)


def test_public_cooperative_unavailable_falls_back(monkeypatch):
    calls = []
    is_mp31 = torch.musa.get_device_capability() == (3, 1)
    if is_mp31:
        module = get_topk_deepselect_bridge_module()

        class UnsupportedCooperative:
            def run_deepselect_persist(self, *args):
                calls.append("unsupported")
                return False

            def run_deepselect_fast(self, *args):
                calls.append("fallback")
                return module.run_deepselect_fast(*args)

        monkeypatch.setattr(
            deep_select_interface,
            "get_topk_deepselect_bridge_module",
            UnsupportedCooperative,
        )
    cpu = torch.randint(-2, 3, (2, 65536)).to(torch.bfloat16)
    _, out = topk(
        cpu.to("musa"),
        512,
        indices_type=torch.int32,
        return_value=False,
        abort_when_nan_found=False,
    )
    expected = torch.argsort(cpu.float(), descending=True, stable=True)[:, :512]
    if is_mp31:
        assert calls == ["unsupported", "fallback"]
    assert torch.equal(out.cpu().sort(-1).values.long(), expected.sort(-1).values)


@pytest.mark.parametrize("padded_output", [False, True])
def test_public_single_row_padding(padded_output):
    cpu = torch.randint(-2, 3, (1, 65553)).to(torch.bfloat16)
    source = cpu.to("musa")[:, :65536]
    storage = torch.empty(
        (1, 520 if padded_output else 512), dtype=torch.int32, device="musa"
    )
    output = storage[:, :512]
    _, result = topk(
        source,
        512,
        indices_type=torch.int32,
        return_value=False,
        abort_when_nan_found=False,
        output_idx=output,
    )
    expected = torch.argsort(cpu[:, :65536].float(), descending=True, stable=True)[
        :, :512
    ]
    assert result.data_ptr() == output.data_ptr()
    assert torch.equal(result.cpu().sort(-1).values.long(), expected.sort(-1).values)


@pytest.mark.parametrize("rows, cols", [(512, 16384), (512, 65536), (6, 524288)])
def test_sampled_bf16_handles_ties_fallback_and_nan(rows, cols):
    k, fill = 512, -77
    cpu = torch.randn((rows, cols), dtype=torch.bfloat16)
    cpu[0].zero_()
    cpu[0, ::2] = -0.0
    cpu[0, -1] = float("inf")
    # A high-valued sample can propose a cutoff with fewer than k survivors.
    cpu[1].fill_(-3)
    cpu[1, :72].fill_(4)
    cpu[2, -1] = -float("nan")
    # A dense row with a negative pivot also exercises the unordered BF16 compare.
    cpu[3] = -cpu[3].abs()
    source = cpu.to("musa")
    out = torch.empty((rows, k), device="musa", dtype=torch.int32)
    values, indices = topk(
        source,
        k,
        indices_type=torch.int32,
        output_idx=out,
        idx_oob_fill_value=fill,
        return_value=False,
        abort_when_nan_found=False,
    )
    assert values is None and indices.data_ptr() == out.data_ptr()
    checked = [0, 1, 3, 4, rows - 1]
    expected = torch.argsort(cpu[checked].float(), descending=True, stable=True)[:, :k]
    result = indices.cpu()
    assert torch.equal(result[checked].sort(-1).values.long(), expected.sort(-1).values)
    assert result[2, 0].item() == 0x3F3F3F3F
    assert torch.all(result[2, 1:] == fill)


@pytest.mark.parametrize("k", [32, 512])
@pytest.mark.parametrize("indices_type", [torch.int32, torch.int64])
@pytest.mark.parametrize("padded", [False, True])
def test_fp32_sorted_long_rows_preserve_values_and_output_buffers(
    k, indices_type, padded
):
    rows, cols = 6, 65536
    cpu = torch.full((rows, cols), -1.0)
    cpu[:, : 2 * k : 2] = -0.0
    cpu[:, 1 : 2 * k : 2] = 0.0
    stride_cols = k + (8 if padded else 0)
    values_out = torch.empty((rows, stride_cols), device="musa")[:, :k]
    indices_out = torch.empty((rows, stride_cols), device="musa", dtype=indices_type)[
        :, :k
    ]
    values, indices = topk(
        cpu.to("musa"),
        k,
        sorted=True,
        indices_type=indices_type,
        output_idx=indices_out,
        output_value=values_out,
    )
    assert values.data_ptr() == values_out.data_ptr()
    assert indices.data_ptr() == indices_out.data_ptr()
    expected = torch.arange(k, dtype=indices_type).expand(rows, -1)
    assert torch.equal(indices.cpu(), expected)
    assert torch.equal(torch.signbit(values.cpu()), torch.signbit(cpu[:, :k]))


@supported_musa_compute_capability([31])
@pytest.mark.parametrize("indices_type", [torch.int32, torch.int64])
def test_fp32_fast_path_reuses_compatible_preallocated_outputs(
    monkeypatch, indices_type
):
    rows, cols, k = 3, 65536, 32
    cpu = torch.randn((rows, cols), generator=torch.Generator().manual_seed(77))
    values_out = torch.empty((rows, k), device="musa", dtype=torch.float32)
    indices_out = torch.empty((rows, k), device="musa", dtype=indices_type)
    real_module = deep_select_interface.get_topk_singlepass_module()
    seen = {}

    class RecordingSinglepass:
        def run(self, inp, lengths, values, ids, topk_k, is_sorted):
            seen["run_values"] = values
            seen["run_ids"] = ids
            return real_module.run(inp, lengths, values, ids, topk_k, is_sorted)

        def postprocess_sorted_fp32(self, values, ids, converted):
            seen["post_values"] = values
            seen["post_ids"] = ids
            seen["post_converted"] = converted
            return real_module.postprocess_sorted_fp32(values, ids, converted)

    monkeypatch.setattr(
        deep_select_interface, "get_topk_singlepass_module", RecordingSinglepass
    )
    values, indices = topk(
        cpu.to("musa"),
        k,
        sorted=True,
        indices_type=indices_type,
        return_value=True,
        abort_when_nan_found=True,
        output_value=values_out,
        output_idx=indices_out,
    )
    assert values is values_out and indices is indices_out
    assert seen["run_values"] is values_out
    assert seen["post_values"] is values_out
    if indices_type == torch.int32:
        assert seen["run_ids"] is indices_out
        assert seen["post_ids"] is indices_out
        assert seen["post_converted"] is None
    else:
        assert seen["post_converted"] is indices_out
    expected = torch.argsort(cpu, descending=True, stable=True)[:, :k]
    assert torch.equal(indices.cpu().long(), expected)
    assert torch.equal(values.cpu(), cpu.gather(1, expected))


def test_fp32_sample_underflow_preserves_sorted_values():
    rows, cols, k = 6, 129280, 512
    scores = torch.randn((rows, cols), generator=torch.Generator().manual_seed(1234))
    scores[0, :2048] = float("inf")
    scores[0, 64:] = -scores[0, 64:].abs().nan_to_num()
    scores[1].fill_(-float("inf"))
    scores[1, -11:] = 1.0
    expected = torch.argsort(scores, descending=True, stable=True)[:, :k]
    values, indices = topk(scores.to("musa"), k, sorted=True, indices_type=torch.int32)
    assert torch.equal(indices.cpu().long(), expected)
    assert torch.equal(values.cpu(), scores.gather(1, expected))


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_decode_ragged_prefixes_and_ties(dtype):
    import mate

    generator = torch.Generator().manual_seed(571)
    width, k = 32772, 512
    lengths = [0, 511, 512, 513, 8193, 16389, 32769, 32771]
    if not deep_select_interface.decode_suits(
        len(lengths), width, k, dtype, torch.musa.get_device_capability()
    ):
        pytest.skip("requires prefix decode dispatch")
    scores = torch.randn((len(lengths), width), generator=generator).to(dtype)
    scores[2, 5] = float("nan")
    scores[4, 8193:] = float("nan")
    scores[5, :16389] = 0
    scores[5, 1:16389:2] = -0.0
    scores[5, 127:16389:128] = 1
    scores[6, :32769] = torch.rand(32769, generator=generator) * 0.00002 + 1
    scores[7, 7169] = float("nan")
    # A nonzero storage offset and a padded stride exercise vector prologue
    # and tail handling on different rows.
    storage = torch.empty((len(lengths), width + 2), dtype=dtype, device="musa")
    x = storage[:, 1:-1]
    x.copy_(scores)
    end = torch.tensor(lengths, dtype=torch.int32, device="musa")
    output = torch.empty((len(lengths), k), dtype=torch.int32, device="musa")
    _, ids = topk(
        x,
        k,
        end=end,
        indices_type=torch.int32,
        output_idx=output,
        idx_oob_fill_value=-77,
        return_value=False,
        abort_when_nan_found=False,
    )
    assert ids.data_ptr() == output.data_ptr()
    ids = ids.cpu()
    assert ids[-1, 0].item() == 0x3F3F3F3F
    ordinary = mate.topk(
        x[:-1], k, lengths=end[:-1], output="indices", override_backend="musa"
    ).cpu()
    for row, length in enumerate(lengths[:-1]):
        if length <= k:
            expected = torch.arange(length, dtype=torch.int32)
            assert torch.equal(ids[row, :length], expected)
            assert torch.equal(ordinary[row, :length], expected)
            assert (ids[row, length:] == -77).all()
            assert (ordinary[row, length:] == -1).all()
        else:
            expected = scores[row, :length].argsort(descending=True, stable=True)[:k]
            assert torch.equal(ids[row].sort().values.long(), expected.sort().values)
            assert torch.equal(
                ordinary[row].sort().values.long(), expected.sort().values
            )


@pytest.mark.mate_dry_run
@pytest.mark.parametrize(
    "case",
    [
        "bf16_fast",
        "fp32_sorted_fast",
        "decode_ragged",
        "generic_values",
    ],
)
def test_deepselect_compile_and_execute(case):
    if case == "bf16_fast":
        scores = torch.randn((1, 1024), dtype=torch.bfloat16, device="musa")
        values, ids = topk(
            scores,
            128,
            indices_type=torch.int32,
            return_value=False,
            abort_when_nan_found=False,
        )
        raise_complete_if_dry_run()
        expected = torch.argsort(scores.cpu().float(), descending=True, stable=True)[
            :, :128
        ]
        assert values is None
        assert torch.equal(ids.cpu().sort(-1).values.long(), expected.sort(-1).values)
    elif case == "fp32_sorted_fast":
        scores = torch.randn((3, 65536), dtype=torch.float32, device="musa")
        values, ids = topk(
            scores,
            32,
            sorted=True,
            indices_type=torch.int32,
            return_value=True,
            abort_when_nan_found=True,
        )
        raise_complete_if_dry_run()
        cpu = scores.cpu()
        expected = torch.argsort(cpu, descending=True, stable=True)[:, :32]
        assert torch.equal(ids.cpu().long(), expected)
        assert torch.equal(values.cpu(), cpu.gather(1, expected))
    elif case == "decode_ragged":
        scores = torch.randn((2, 32772), dtype=torch.bfloat16, device="musa")
        end = torch.tensor([1024, 32769], dtype=torch.int32, device="musa")
        values, ids = topk(
            scores,
            512,
            end=end,
            indices_type=torch.int32,
            return_value=False,
            abort_when_nan_found=False,
        )
        raise_complete_if_dry_run()
        assert values is None
        cpu = scores.cpu().float()
        for row, length in enumerate((1024, 32769)):
            expected = torch.argsort(cpu[row, :length], descending=True, stable=True)[
                :512
            ]
            assert torch.equal(
                ids[row].cpu().sort().values.long(), expected.sort().values
            )
    else:
        scores = torch.randn((2, 1025), dtype=torch.bfloat16, device="musa")
        values, ids = topk(
            scores,
            8,
            sorted=True,
            indices_type=torch.int64,
            return_value=True,
            abort_when_nan_found=False,
        )
        raise_complete_if_dry_run()
        cpu = scores.cpu()
        expected = torch.argsort(cpu.float(), descending=True, stable=True)[:, :8]
        assert torch.equal(ids.cpu(), expected)
        assert torch.equal(values.cpu(), cpu.gather(1, expected))


@pytest.mark.parametrize(
    "case",
    [
        "bf16_fast",
        "fp32_sorted_fast",
        "decode_ragged",
        "generic_values",
    ],
)
def test_deepselect_dry_run_preserves_real_outputs(monkeypatch, tmp_path, case):
    if case == "bf16_fast":
        scores = torch.randn((1, 1024), dtype=torch.bfloat16, device="musa")
        out_idx = torch.full((1, 128), -12345, dtype=torch.int32, device="musa")
        out_val = None
        kwargs = {
            "topk": 128,
            "indices_type": torch.int32,
            "return_value": False,
            "abort_when_nan_found": False,
        }
    elif case == "fp32_sorted_fast":
        scores = torch.randn((3, 65536), dtype=torch.float32, device="musa")
        out_idx = torch.full((3, 32), -12345, dtype=torch.int32, device="musa")
        out_val = torch.full((3, 32), -128.0, dtype=torch.float32, device="musa")
        kwargs = {
            "topk": 32,
            "sorted": True,
            "indices_type": torch.int32,
            "return_value": True,
            "abort_when_nan_found": True,
        }
    elif case == "decode_ragged":
        scores = torch.randn((2, 32772), dtype=torch.bfloat16, device="musa")
        end = torch.tensor([1024, 32769], dtype=torch.int32, device="musa")
        out_idx = torch.full((2, 512), -12345, dtype=torch.int32, device="musa")
        out_val = None
        kwargs = {
            "topk": 512,
            "end": end,
            "indices_type": torch.int32,
            "return_value": False,
            "abort_when_nan_found": False,
        }
    else:
        scores = torch.randn((2, 1025), dtype=torch.bfloat16, device="musa")
        out_idx = torch.full((2, 8), -12345, dtype=torch.int64, device="musa")
        out_val = torch.full((2, 8), -128.0, dtype=torch.bfloat16, device="musa")
        kwargs = {
            "topk": 8,
            "sorted": True,
            "indices_type": torch.int64,
            "return_value": True,
            "abort_when_nan_found": False,
        }

    # Build outside profiling so the trace only inspects dry-run execution.
    topk(scores, **kwargs)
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
                result = topk(
                    scores,
                    output_idx=out_idx,
                    output_value=out_val,
                    **kwargs,
                )
                torch.musa.synchronize()
        finally:
            is_dry_run_enabled.cache_clear()

    trace = tmp_path / f"deepselect-dry-run-{case}.json"
    profiler.export_chrome_trace(str(trace))
    gpu_events = [
        event
        for event in json.loads(trace.read_text())["traceEvents"]
        if event.get("cat") in ("kernel", "gpu_memcpy", "gpu_memset")
    ]
    assert not gpu_events
    assert result[1] is out_idx
    assert torch.all(out_idx == -12345)
    if out_val is None:
        assert result[0] is None
    else:
        assert result[0] is out_val
        assert torch.all(out_val == -128.0)


@pytest.mark.parametrize(
    "case",
    [
        "bf16_fast",
        "fp32_sorted_fast",
        "decode_ragged",
        "generic_values",
    ],
)
def test_deepselect_dry_run_context_fake_tensors(case):
    with dry_run_context(allow_non_fake_inputs=False):
        if case == "bf16_fast":
            scores = torch.empty((1, 1024), dtype=torch.bfloat16, device="musa")
            values, ids = topk(
                scores,
                128,
                indices_type=torch.int32,
                return_value=False,
                abort_when_nan_found=False,
            )
            assert values is None
            assert isinstance(ids, FakeTensor)
            assert tuple(ids.shape) == (1, 128) and ids.dtype == torch.int32
        elif case == "fp32_sorted_fast":
            scores = torch.empty((3, 65536), dtype=torch.float32, device="musa")
            values, ids = topk(
                scores,
                32,
                sorted=True,
                indices_type=torch.int32,
                return_value=True,
                abort_when_nan_found=True,
            )
            assert isinstance(values, FakeTensor) and isinstance(ids, FakeTensor)
            assert tuple(values.shape) == (3, 32) and values.dtype == torch.float32
            assert tuple(ids.shape) == (3, 32) and ids.dtype == torch.int32
        elif case == "decode_ragged":
            scores = torch.empty((2, 32772), dtype=torch.bfloat16, device="musa")
            end = torch.empty((2,), dtype=torch.int32, device="musa")
            values, ids = topk(
                scores,
                512,
                end=end,
                indices_type=torch.int32,
                return_value=False,
                abort_when_nan_found=False,
            )
            assert values is None
            assert isinstance(ids, FakeTensor)
            assert tuple(ids.shape) == (2, 512) and ids.dtype == torch.int32
        else:
            scores = torch.empty((2, 1025), dtype=torch.bfloat16, device="musa")
            values, ids = topk(
                scores,
                8,
                sorted=True,
                indices_type=torch.int64,
                return_value=True,
                abort_when_nan_found=False,
            )
            assert isinstance(values, FakeTensor) and isinstance(ids, FakeTensor)
            assert tuple(values.shape) == (2, 8) and values.dtype == torch.bfloat16
            assert tuple(ids.shape) == (2, 8) and ids.dtype == torch.int64
        with pytest.raises(MateDryRunComplete):
            raise_complete_if_dry_run()
