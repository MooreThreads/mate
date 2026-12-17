"""MegaGate semantic, mutation and execution regressions."""

from contextlib import nullcontext

import pytest
import torch

import mate
from mate.execution_context import (
    MateDryRunComplete,
    dry_run_context,
    is_dry_run_enabled,
)
from mate.testing.arch import supported_musa_compute_capability
from mate.testing.mega_gate import (
    check_mega_gate,
    count_mega_gate_launches as _count_launches,
    expected_philox_random_row as _expected_philox_random_row,
    make_mega_gate_inputs as _make_inputs,
    make_mega_gate_meta as _make_meta,
    mega_gate_reference,
)


def test_mega_gate_public_surface():
    assert callable(getattr(mate, "mega_gate", None))
    assert not hasattr(mate, "mega_gate_checked")


@supported_musa_compute_capability([31])
def test_mega_gate_fixed_routing_rejects_high_bit_int64_id(monkeypatch):
    """Fixed routing validates int64 IDs in input device guard and skips in dry-run."""
    x, w = _make_inputs(2, 256, 4, zeros=True)
    fix = torch.tensor([True, False], device="musa", dtype=torch.bool)
    logical = torch.tensor([[(1 << 32) | 1], [0]], device="musa", dtype=torch.int64)
    with pytest.raises(ValueError, match="fixed expert indices"):
        mate.mega_gate(
            x,
            w,
            1,
            False,
            0,
            1.0,
            0,
            fix_routing_mask=fix,
            unmapped_topk_idx=logical,
        )
    # High-bit invalid ID on a non-fixed or masked row must not fail.
    mask = torch.tensor([False, True], device="musa", dtype=torch.bool)
    ids, weights = mate.mega_gate(
        x,
        w,
        1,
        False,
        0,
        1.0,
        0,
        mask=mask,
        fix_routing_mask=fix,
        unmapped_topk_idx=logical,
    )
    assert ids[0, 0].item() == -1 and weights[0, 0].item() == 0.0

    # Large Python integer scaling within float32 range must match float(scale).
    big_scale = 1 << 80
    int_ids, int_weights = mate.mega_gate(x[:1], w, 1, False, 0, big_scale, 0)
    flt_ids, flt_weights = mate.mega_gate(x[:1], w, 1, False, 0, float(big_scale), 0)
    assert torch.equal(int_ids, flt_ids)
    assert int_ids.item() == 0 and torch.isfinite(int_weights).all().item()
    torch.testing.assert_close(
        int_weights.cpu(), flt_weights.cpu(), atol=0.0, rtol=2e-5
    )

    # Process-level MATE_DRY_RUN=1 (real MUSA tensors, outside FakeTensorMode)
    # must compile without reading device data or modifying caller outputs.
    out = (
        torch.full((2, 1), -7, device="musa", dtype=torch.int64),
        torch.full((2, 1), -7.0, device="musa", dtype=torch.float32),
    )
    monkeypatch.setenv("MATE_DRY_RUN", "1")
    is_dry_run_enabled.cache_clear()
    try:
        with pytest.raises(MateDryRunComplete):
            mate.mega_gate(
                x,
                w,
                1,
                False,
                0,
                1.0,
                0,
                fix_routing_mask=fix,
                unmapped_topk_idx=logical,
                out=out,
            )
    finally:
        monkeypatch.delenv("MATE_DRY_RUN", raising=False)
        is_dry_run_enabled.cache_clear()
    assert out[0].eq(-7).all().item() and out[1].eq(-7.0).all().item()

    # Stream-capture check must execute inside the input device's guard.
    guard_stack: list[torch.device] = []
    seen_devices: list[torch.device | None] = []
    real_device_ctx = torch.musa.device
    real_capturing = torch.musa.is_current_stream_capturing

    class _TrackedDevice:
        def __init__(self, dev):
            self._dev = torch.device(dev)
            self._ctx = real_device_ctx(dev)

        def __enter__(self):
            guard_stack.append(self._dev)
            return self._ctx.__enter__()

        def __exit__(self, exc_type, exc, tb):
            try:
                return self._ctx.__exit__(exc_type, exc, tb)
            finally:
                guard_stack.pop()

    def _tracked_capturing():
        seen_devices.append(guard_stack[-1] if guard_stack else None)
        return real_capturing()

    monkeypatch.setattr(torch.musa, "device", _TrackedDevice)
    monkeypatch.setattr(torch.musa, "is_current_stream_capturing", _tracked_capturing)
    valid_logical = torch.tensor([[1], [0]], device="musa", dtype=torch.int64)
    mate.mega_gate(
        x,
        w,
        1,
        False,
        0,
        1.0,
        0,
        fix_routing_mask=fix,
        unmapped_topk_idx=valid_logical,
    )
    assert seen_devices and all(dev == x.device for dev in seen_devices)

    # When multiple MUSA devices are visible, keep inputs on the validated
    # device and switch the caller's current device to another card.
    if torch.musa.device_count() > 1:
        other_dev = torch.device("musa:1" if x.device.index == 0 else "musa:0")
        seen_devices.clear()
        with real_device_ctx(other_dev):
            mate.mega_gate(
                x,
                w,
                1,
                False,
                0,
                1.0,
                0,
                fix_routing_mask=fix,
                unmapped_topk_idx=valid_logical,
            )
        assert seen_devices and all(dev == x.device for dev in seen_devices)

    # Disjoint output living inside unmapped_topk_idx row gaps must be accepted.
    gap_storage = torch.full((4,), -17, device="musa", dtype=torch.int64)
    gap_logical = gap_storage.as_strided((2, 1), (3, 1))
    gap_out_idx = gap_storage[1:3].view(2, 1)
    gap_out_w = torch.empty((2, 1), device="musa", dtype=torch.float32)
    ids, weights = mate.mega_gate(
        x,
        w,
        1,
        False,
        0,
        1.0,
        0,
        out=(gap_out_idx, gap_out_w),
        unmapped_topk_idx=gap_logical,
    )
    assert ids is gap_out_idx and weights is gap_out_w
    assert gap_storage.cpu().tolist() == [0, 0, 0, 0]


@pytest.mark.mate_dry_run
@pytest.mark.guard_incompatible
@supported_musa_compute_capability([31])
@pytest.mark.parametrize(
    "rows,experts,topk",
    [(48, 384, 6), (126, 384, 6), (513, 384, 6), (40, 128, 3)],
)
def test_mega_gate_graph_replays_device_masks(rows, experts, topk):
    tokens, weight = _make_inputs(rows, 5120, experts, seed=94729)
    meta = _make_meta(rows, experts)
    mask, forced = meta["mask"], meta["force_random"]
    forced.fill_(True)

    def gate(backend, out=None):
        return mate.mega_gate(
            tokens,
            weight,
            topk,
            False,
            0,
            1.5,
            7,
            override_backend=backend,
            out=out,
            **meta,
        )

    outputs = gate(None)
    torch.musa.synchronize()
    graph = torch.musa.MUSAGraph()
    with torch.musa.graph(graph, capture_error_mode="relaxed"):
        gate(None, outputs)
    try:
        for policy in ("forced", "normal", "mixed", "tail", "masked", "forced"):
            mask.fill_(policy != "masked")
            forced.fill_(policy in ("forced", "tail", "masked"))
            if policy == "mixed":
                mask[::7] = False
                forced[::3] = True
            if policy == "tail":
                forced[-1] = False
            expected = gate("tilelang")
            for tensor in outputs:
                tensor.fill_(-17)
            graph.replay()
            assert torch.equal(outputs[0], expected[0])
            assert torch.equal(
                outputs[1].view(torch.int32), expected[1].view(torch.int32)
            )
            if policy == "masked":
                assert (outputs[0] == -1).all() and (outputs[1] == 0).all()
    finally:
        graph.reset()


@pytest.mark.mate_dry_run
@pytest.mark.guard_incompatible
@supported_musa_compute_capability([31])
@pytest.mark.parametrize("rows", [48, 127, 128])
def test_mega_gate_decode_graph_and_controls(rows):
    experts, hidden = 384, 5120
    tokens, weight = _make_inputs(rows, hidden, experts, seed=94729)
    meta = _make_meta(rows, experts)
    row_ids = torch.arange(rows, device="musa")
    meta["mask"] = row_ids % 7 != 0
    meta["force_random"] = row_ids % 5 == 0

    def gate(backend, tensor=tokens, **kwargs):
        return mate.mega_gate(
            tensor,
            weight,
            6,
            False,
            0,
            1.5,
            7,
            override_backend=backend,
            **meta,
            **kwargs,
        )

    expected = gate("auto")
    check_mega_gate(
        tokens,
        weight,
        *expected,
        6,
        bias=meta["bias"],
        mask=meta["mask"],
        force_random=meta["force_random"],
        physical_map=meta["to_physical_map"],
        logical_count=meta["logical_count"],
        ep_rank=7,
    )
    outputs = tuple(torch.full_like(tensor, -7) for tensor in expected)
    with dry_run_context(allow_non_fake_inputs=True), pytest.raises(MateDryRunComplete):
        gate("tilelang", out=outputs)
    assert all((tensor == -7).all().item() for tensor in outputs)
    assert _count_launches(lambda: gate("tilelang", out=outputs)) == 2

    def check_outputs(out, ref):
        assert torch.equal(out[0], ref[0])
        exact = ~meta["mask"] | meta["force_random"]
        assert torch.equal(out[1][exact], ref[1][exact])
        torch.testing.assert_close(out[1], ref[1], atol=2e-6, rtol=2e-5)

    check_outputs(outputs, expected)

    other = -tokens
    other_expected = gate("tilelang", other)
    streams = [torch.musa.Stream(), torch.musa.Stream()]
    other_outputs = tuple(torch.empty_like(tensor) for tensor in expected)
    for stream in streams:
        stream.wait_stream(torch.musa.current_stream())
    torch.musa.synchronize()
    graphs = [torch.musa.MUSAGraph(), torch.musa.MUSAGraph()]
    try:
        for graph, stream, tensor, out in zip(
            graphs, streams, (tokens, other), (outputs, other_outputs)
        ):
            with torch.musa.graph(graph, stream=stream, capture_error_mode="relaxed"):
                gate("tilelang", tensor, out=out)
        for out in (outputs, other_outputs):
            for tensor in out:
                tensor.fill_(-7)
        for stream in streams:
            stream.wait_stream(torch.musa.current_stream())
        for _ in range(2):
            for graph, stream in zip(graphs, streams):
                with torch.musa.stream(stream):
                    graph.replay()
        torch.musa.synchronize()
        for out, ref in zip((outputs, other_outputs), (expected, other_expected)):
            check_outputs(out, ref)
    finally:
        for graph in graphs:
            graph.reset()

    aligned_bias = meta["bias"]
    meta["bias"] = aligned_bias.new_empty(experts + 1)[1:].copy_(aligned_bias)
    with dry_run_context(allow_non_fake_inputs=True), pytest.raises(MateDryRunComplete):
        gate("tilelang")
    check_outputs(gate("tilelang"), expected)
    meta["bias"] = aligned_bias

    previous = torch.get_deterministic_debug_mode()
    try:
        torch.use_deterministic_algorithms(True)
        check_outputs(gate("tilelang"), expected)
    finally:
        torch.set_deterministic_debug_mode(previous)

    meta.pop("mask")
    no_mask = gate("tilelang")
    check_mega_gate(
        tokens,
        weight,
        *no_mask,
        6,
        bias=meta["bias"],
        force_random=meta["force_random"],
        physical_map=meta["to_physical_map"],
        logical_count=meta["logical_count"],
        ep_rank=7,
    )


@supported_musa_compute_capability([22, 32])
def test_mega_gate_rejects_unsupported_arch():
    x, weight = _make_inputs(1, 256, 128, zeros=True)
    with pytest.raises(NotImplementedError, match="does not support"):
        mate.mega_gate(x, weight, 3, False, 0, 1.5, 0)


@pytest.mark.mate_dry_run
@supported_musa_compute_capability([31])
@pytest.mark.parametrize("experts,backend", [(128, "auto"), (132, "tilelang")])
def test_mega_gate_public_dispatch(experts, backend):
    x, weight = _make_inputs(2, 256, experts, zeros=True)
    bias = torch.arange(experts + 1, device="musa", dtype=torch.float32)[1:]
    indices, weights = mate.mega_gate(
        x, weight, 3, False, 0, 1.5, 0, bias=bias, override_backend=backend
    )
    check_mega_gate(x, weight, indices, weights, 3, bias=bias)


@pytest.mark.mate_dry_run
@pytest.mark.parametrize("experts,offset", [(128, 0), (384, 0), (260, 8)])
@supported_musa_compute_capability([31])
def test_mega_gate_two_compute_launches(experts, offset):
    rows, hidden = 33, 256
    storage = torch.randn(rows * hidden + offset, dtype=torch.bfloat16, device="musa")
    x = storage[offset:].view(rows, hidden)
    weight = torch.randn(experts, hidden, dtype=torch.bfloat16, device="musa") / 16
    bias = torch.randn(experts, device="musa")
    outputs = mate.mega_gate(x, weight, 6, False, 0, 1.5, 0, bias=bias)
    check_mega_gate(x, weight, *outputs, 6, bias=bias)
    assert (
        _count_launches(
            lambda: mate.mega_gate(
                x, weight, 6, False, 0, 1.5, 0, bias=bias, out=outputs
            )
        )
        == 2
    )


@pytest.mark.mate_dry_run
@supported_musa_compute_capability([31])
def test_mega_gate_ties_mask_and_shared():
    x, w = _make_inputs(3, 256, 12, zeros=True)
    mask = torch.tensor([True, False, True], device="musa")
    logical_storage = torch.full((3, 9), 99, device="musa", dtype=torch.int64)
    logical = logical_storage[:, :6]
    idx, weights = mate.mega_gate(
        x, w, 6, True, 1, 1.5, 0, mask=mask, unmapped_topk_idx=logical
    )
    assert idx.cpu().tolist() == [
        list(range(6)) + [12],
        [-1] * 7,
        list(range(6)) + [12],
    ]
    torch.testing.assert_close(
        weights.cpu(), torch.tensor([[0.25] * 6 + [1.0], [0.0] * 7, [0.25] * 6 + [1.0]])
    )
    assert logical.cpu().tolist() == [list(range(6)), [-1] * 6, list(range(6))]
    assert torch.all(logical_storage[:, 6:] == 99).item()


@pytest.mark.mate_dry_run
@pytest.mark.parametrize(
    "rows,hidden,experts,topk,backend",
    [
        (33, 256, 260, 6, "tilelang"),
        (33, 256, 384, 6, "tilelang"),
        (256, 5120, 384, 6, "tilelang"),
        (48, 5120, 384, 6, "auto"),
        (257, 5120, 384, 6, "tilelang"),
        (33, 5120, 128, 3, "tilelang"),
    ],
)
@supported_musa_compute_capability([31])
def test_mega_gate_rank_negative_ties_across_warps_lanes(
    rows, hidden, experts, topk, backend
):
    x, weight = _make_inputs(rows, hidden, experts, zeros=True)
    meta = _make_meta(rows, experts, rand_bias=False)
    bias = torch.full((experts,), -4.0, device="musa")
    tied = [1, 3, 64, 127] if experts == 128 else [1, 127, 129, 191, 255, 256, 259]
    first = 126 if experts == 128 else 258
    bias[tied] = -2.0
    bias[first] = -1.0
    if rows == 257 and experts == 384:
        last = tied.pop()
        bias[last] = torch.nextafter(bias[last], bias[first])
        tied.insert(0, last)
    meta["bias"] = bias
    storage = tuple(
        torch.full((rows * topk + 2,), -17, dtype=dtype, device="musa")
        for dtype in (torch.int64, torch.float32)
    )
    indices, weights = mate.mega_gate(
        x,
        weight,
        topk,
        False,
        0,
        1.5,
        0,
        override_backend=backend,
        out=tuple(tensor[1:-1].view(rows, topk) for tensor in storage),
        **meta,
    )
    assert torch.equal(
        indices.cpu(), torch.tensor([first, *tied[: topk - 1]]).expand(rows, topk)
    )
    torch.testing.assert_close(weights.cpu(), torch.full((rows, topk), 1.5 / topk))
    for tensor in storage:
        assert tensor[0].item() == tensor[-1].item() == -17


@pytest.mark.mate_dry_run
@pytest.mark.parametrize(
    "rows,hidden,experts,topk",
    [
        (1, 256, 4, 4),
        (3, 4096, 72, 6),
        (7, 5120, 128, 3),
        (16, 4096, 108, 6),
        (31, 5120, 144, 6),
        (33, 4352, 260, 8),
        (129, 4352, 264, 8),
        (128, 7168, 384, 9),
        (512, 4096, 512, 32),
        (513, 5120, 128, 8),
        (1024, 7168, 384, 6),
        (768, 5120, 384, 6),
        (80, 5120, 128, 3),
    ],
)
@pytest.mark.parametrize("with_bias", [False, True])
@supported_musa_compute_capability([31])
def test_mega_gate_reference(rows, hidden, experts, topk, with_bias):
    x, w = _make_inputs(rows, hidden, experts, seed=17)
    bias = torch.randn(experts, device="musa") if with_bias else None
    logical = torch.empty(rows, topk, device="musa", dtype=torch.int64)
    idx, values = mate.mega_gate(
        x, w, topk, False, 0, 1.5, 0, bias=bias, unmapped_topk_idx=logical
    )
    check_mega_gate(x, w, idx, values, topk, bias=bias, logical=logical)
    expected = (idx.clone(), values.clone(), logical.clone())
    for _ in range(3):
        mate.mega_gate(
            x,
            w,
            topk,
            False,
            0,
            1.5,
            0,
            bias=bias,
            unmapped_topk_idx=logical,
            out=(idx, values),
        )
        for actual, reference in zip((idx, values, logical), expected):
            assert torch.equal(actual, reference)


@pytest.mark.mate_dry_run
@pytest.mark.parametrize("shared", [0, 1, 2])
@pytest.mark.parametrize("mapping", [False, True])
@supported_musa_compute_capability([31])
def test_mega_gate_routing_controls(shared, mapping):
    rows, hidden, experts, topk = 129, 256, 96, 6
    x, w = _make_inputs(rows, hidden, experts, seed=31)
    tokens = torch.arange(rows, device="musa")
    mask, fixed, random = tokens % 11 != 0, tokens % 3 == 0, tokens % 5 == 0
    image = tokens % 2 == 0
    bias, image_bias = (
        torch.randn(experts, device="musa"),
        torch.randn(experts, device="musa"),
    )
    storage = torch.full((rows, topk + 3), 777, dtype=torch.int64, device="musa")
    logical = storage[:, :topk]
    initial = torch.randint(experts, (rows, topk), dtype=torch.int64, device="musa")
    logical.copy_(initial)
    count = (
        torch.full((experts + shared,), 2, dtype=torch.int32, device="musa")
        if mapping
        else None
    )
    table = (
        torch.arange((experts + shared) * 2, dtype=torch.int32, device="musa").reshape(
            -1, 2
        )
        if mapping
        else None
    )
    kwargs = dict(
        mask=mask,
        bias=bias,
        image_bias=image_bias,
        image_token_mask=image,
        fix_routing_mask=fixed,
        force_random=random,
        unmapped_topk_idx=logical,
        to_physical_map=table,
        logical_count=count,
    )
    idx, values = mate.mega_gate(x, w, topk, bool(shared), shared, 1.5, 7, **kwargs)
    check_mega_gate(
        x,
        w,
        idx,
        values,
        topk,
        bias=bias,
        image_bias=image_bias,
        image_token_mask=image,
        mask=mask,
        fix_routing_mask=fixed,
        fixed_indices=initial,
        force_random=random,
        logical=logical,
        physical_map=table,
        logical_count=count,
        ep_rank=7,
    )
    assert torch.all(storage[:, topk:] == 777).item()
    expected = (idx.clone(), values.clone(), logical.clone())
    for _ in range(3):
        logical.copy_(initial)
        result = mate.mega_gate(
            x, w, topk, bool(shared), shared, 1.5, 7, out=(idx, values), **kwargs
        )
        assert result[0] is idx and result[1] is values
        for actual, reference in zip((idx, values, logical), expected):
            assert torch.equal(actual, reference)


@pytest.mark.mate_dry_run
@pytest.mark.parametrize(
    "value", [-104.0, -100.0, -88.0, -80.0, -20.0, 0.0, 20.0, 80.0]
)
@supported_musa_compute_capability([31])
def test_mega_gate_activation_extremes(value):
    x = torch.ones(2, 256, dtype=torch.bfloat16, device="musa")
    w = torch.full((12, 256), value / 256, dtype=torch.bfloat16, device="musa")
    idx, weights = mate.mega_gate(x, w, 6, False, 0, 1.5, 0)
    assert idx.cpu().tolist() == [list(range(6))] * 2
    check_mega_gate(x, w, idx, weights, 6)


@supported_musa_compute_capability([31])
def test_mega_gate_empty_and_validation():
    x0 = torch.empty(0, 256, dtype=torch.bfloat16, device="musa")
    w0 = torch.empty(128, 256, dtype=torch.bfloat16, device="musa")
    idx, weights = mate.mega_gate(x0, w0, 8, False, 0, 1.0, 0)
    assert idx.shape == weights.shape == (0, 8)

    x, w = _make_inputs(3, 256, 12, zeros=True)
    strided = torch.zeros(3, 512, dtype=torch.bfloat16, device="musa")[:, :256]
    logical = torch.empty(3, 6, dtype=torch.int64, device="musa")
    invalid_cases = [
        dict(num_topk=0),
        dict(num_topk=33),
        dict(scoring_func="sigmoid"),
        dict(ep_rank=-1),
        dict(ep_rank=True),
        dict(routed_scaling_factor=float("nan")),
        dict(routed_scaling_factor=1e39),
        dict(routed_scaling_factor=-1e39),
        dict(routed_scaling_factor=10**400),
        dict(routed_scaling_factor=True),
        dict(use_shared_as_routed=1, num_shared_experts=1),
        dict(use_shared_as_routed=True, num_shared_experts=True),
        dict(use_shared_as_routed=True, num_shared_experts=3),
        dict(image_bias=torch.empty(12, device="musa")),
        dict(fix_routing_mask=torch.empty(3, dtype=torch.bool, device="musa")),
        dict(weight=w.T),
        dict(x=x.float()),
        dict(x=strided),
        dict(bias=torch.zeros(12, dtype=torch.float16, device="musa")),
        dict(logical_count=torch.ones(12, dtype=torch.int32, device="musa")),
        dict(unmapped_topk_idx=logical.T),
        dict(
            out=(logical, torch.empty(3, 6, device="musa")), unmapped_topk_idx=logical
        ),
        dict(override_backend="unknown"),
        dict(override_backend="separate"),
        dict(override_backend="two_kernel"),
    ]
    for overrides in invalid_cases:
        args = dict(
            x=x,
            weight=w,
            num_topk=6,
            use_shared_as_routed=False,
            num_shared_experts=0,
            routed_scaling_factor=1.5,
            ep_rank=0,
        )
        args.update(overrides)
        with pytest.raises((ValueError, TypeError)):
            mate.mega_gate(**args)

    with pytest.raises(ValueError, match="MUSA"):
        mate.mega_gate(x.cpu(), w.cpu(), 6, False, 0, 1.5, 0)

    x_0d = torch.empty((), device="musa", dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="matrices"):
        mate.mega_gate(x_0d, w, 6, False, 0, 1.5, 0)
    with dry_run_context():
        huge_rows = 2**20 + 1
        x_huge_rows = torch.empty((huge_rows, 256), device="musa", dtype=torch.bfloat16)
        w_valid = torch.empty((12, 256), device="musa", dtype=torch.bfloat16)
        with pytest.raises(ValueError, match="T <= 2\\*\\*20"):
            mate.mega_gate(x_huge_rows, w_valid, 6, False, 0, 1.5, 0)
        x_huge_h = torch.empty((1, 2**31), device="musa", dtype=torch.bfloat16)
        w_huge_h = torch.empty((4, 2**31), device="musa", dtype=torch.bfloat16)
        with pytest.raises(ValueError, match="H < 2\\*\\*31"):
            mate.mega_gate(x_huge_h, w_huge_h, 1, False, 0, 1.0, 0)


@supported_musa_compute_capability([31])
@pytest.mark.parametrize("dry_run", [False, True])
@pytest.mark.parametrize("operand", ["x", "weight"])
def test_mega_gate_requires_tme_aligned_inputs(dry_run, operand):
    with dry_run_context() if dry_run else nullcontext():
        x = torch.empty(257, dtype=torch.bfloat16, device="musa")
        weight = torch.empty(1025, dtype=torch.bfloat16, device="musa")
        x = x.narrow(0, int(operand == "x"), 256).view(1, 256)
        weight = weight.narrow(0, int(operand == "weight"), 1024).view(4, 256)
        with pytest.raises(ValueError, match=f"{operand} must be 16-byte aligned"):
            mate.mega_gate(x, weight, 1, False, 0, 1.0, 0)


@pytest.mark.mate_dry_run
@pytest.mark.guard_incompatible
@supported_musa_compute_capability([31])
def test_mega_gate_graph_and_streams():
    x, w = _make_inputs(33, 256, 128, seed=43)
    idx, values = mate.mega_gate(x, w, 8, False, 0, 1.0, 0)
    expected = idx.clone(), values.clone()
    torch.musa.synchronize()
    graph = torch.musa.MUSAGraph()
    with torch.musa.graph(graph, capture_error_mode="relaxed"):
        mate.mega_gate(x, w, 8, False, 0, 1.0, 0, out=(idx, values))
    try:
        for _ in range(10):
            graph.replay()
        torch.musa.synchronize()
        assert torch.equal(idx, expected[0]) and torch.equal(values, expected[1])
    finally:
        graph.reset()
    streams = [torch.musa.Stream(), torch.musa.Stream()]
    results = []
    for stream in streams:
        stream.wait_stream(torch.musa.current_stream())
        with torch.musa.stream(stream):
            results.append(mate.mega_gate(x, w, 8, False, 0, 1.0, 0))
    torch.musa.synchronize()
    for a, b in results:
        assert torch.equal(a, expected[0]) and torch.equal(b, expected[1])


@pytest.mark.mate_dry_run
@supported_musa_compute_capability([31])
@pytest.mark.parametrize("offset_x,offset_w", [(8, 0), (0, 8)])
def test_mega_gate_contiguous_offset_views(offset_x, offset_w):
    torch.manual_seed(71)
    xs = torch.randn(3 * 256 + 8, device="musa", dtype=torch.bfloat16)
    ws = torch.randn(12 * 256 + 8, device="musa", dtype=torch.bfloat16) / 16
    x = xs[offset_x : offset_x + 3 * 256].view(3, 256)
    w = ws[offset_w : offset_w + 12 * 256].view(12, 256)
    idx, weights = mate.mega_gate(x, w, 6, False, 0, 1.5, 0)
    check_mega_gate(x, w, idx, weights, 6)


@pytest.mark.mate_dry_run
@supported_musa_compute_capability([31])
@pytest.mark.parametrize("offset_bias,offset_image", [(True, False), (False, True)])
def test_mega_gate_contiguous_offset_biases(offset_bias, offset_image):
    rows, experts = 7, 12
    x, w = _make_inputs(rows, 256, experts, seed=73)
    biases = [
        torch.randn(experts + 1, device="musa")[int(off) : int(off) + experts]
        for off in (offset_bias, offset_image)
    ]
    bias, image_bias = biases
    image = torch.arange(rows, device="musa") % 2 == 0
    idx, weights = mate.mega_gate(
        x,
        w,
        6,
        False,
        0,
        1.5,
        0,
        bias=bias,
        image_bias=image_bias,
        image_token_mask=image,
    )
    check_mega_gate(
        x,
        w,
        idx,
        weights,
        6,
        bias=bias,
        image_bias=image_bias,
        image_token_mask=image,
    )

    # Near-cancellation boundary at logit=0 must agree across aligned (16B) and
    # unaligned (4B-offset) FP32 bias views and match the CPU reference.
    cx, cw = _make_inputs(1, 256, 4, zeros=True)
    cx[0, 0] = 1
    cw[:, 0] = torch.tensor([-128, 0, 0, 0], dtype=torch.bfloat16, device="musa")
    sqrt_ln2 = torch.tensor(0.0, dtype=torch.float32).exp().log1p().sqrt()
    cancel_vals = torch.tensor(
        [0.0, -sqrt_ln2.item() - 2.0**-23, -2.0, -2.0],
        dtype=torch.float32,
        device="musa",
    )
    unaligned_bias = torch.empty(5, dtype=torch.float32, device="musa")[1:]
    unaligned_bias.copy_(cancel_vals)
    idx_a, w_a = mate.mega_gate(cx, cw, 1, False, 0, 1.0, 0, bias=cancel_vals)
    idx_u, w_u = mate.mega_gate(cx, cw, 1, False, 0, 1.0, 0, bias=unaligned_bias)
    assert idx_a.item() == 0 and idx_u.item() == 0
    assert w_a.item() == 0.0 and w_u.item() == 0.0


@pytest.mark.mate_dry_run
@supported_musa_compute_capability([31])
def test_mega_gate_nonuniform_mapping_and_inputs_readonly():
    rows, experts = 7, 12
    x, w = _make_inputs(rows, 256, experts, seed=79)
    bias = torch.randn(experts, device="musa")
    counts_list = [1, 2, 3] * 4
    counts_cpu = torch.tensor(counts_list, dtype=torch.int32)
    table_cpu = torch.full((experts, 3), -1, dtype=torch.int32)
    next_id = 0
    for e, count in enumerate(counts_list):
        table_cpu[e, :count] = torch.arange(next_id, next_id + count)
        next_id += count
    counts, table = counts_cpu.to("musa"), table_cpu.to("musa")
    inputs = (x, w, bias, counts, table)
    saved = tuple(t.clone() for t in inputs)
    logical = torch.empty(rows, 6, device="musa", dtype=torch.int64)
    idx, values = mate.mega_gate(
        x,
        w,
        6,
        False,
        0,
        1.5,
        17,
        bias=bias,
        logical_count=counts,
        to_physical_map=table,
        unmapped_topk_idx=logical,
    )
    check_mega_gate(
        x,
        w,
        idx,
        values,
        6,
        bias=bias,
        logical=logical,
        physical_map=table,
        logical_count=counts,
        ep_rank=17,
    )
    for got, want in zip(inputs, saved):
        assert torch.equal(got, want)


@pytest.mark.mate_dry_run
@supported_musa_compute_capability([31])
def test_mega_gate_single_duplicate_nonidentity_mapping():
    x, w = _make_inputs(3, 256, 12, zeros=True)
    table = torch.arange(11, -1, -1, device="musa", dtype=torch.int32).view(12, 1)
    counts = torch.ones(12, device="musa", dtype=torch.int32)
    indices, weights = mate.mega_gate(
        x, w, 6, False, 0, 1.5, 19, to_physical_map=table, logical_count=counts
    )
    assert indices.cpu().tolist() == [list(range(11, 5, -1))] * 3
    torch.testing.assert_close(weights.cpu(), torch.full((3, 6), 0.25))


@pytest.mark.mate_dry_run
@supported_musa_compute_capability([31])
def test_mega_gate_no_bias_underflow_ranks_raw_logits():
    x, w = _make_inputs(1, 256, 4, zeros=True)
    x[:, 0] = 1
    w[:, 0] = torch.tensor(
        [-128, -120, -112, -104], dtype=torch.bfloat16, device="musa"
    )
    idx, weights = mate.mega_gate(x, w, 2, False, 0, 1.0, 0)
    assert idx.cpu().tolist() == [[3, 2]]
    _, _, ref_idx = mega_gate_reference(x, w, 2)
    assert ref_idx.tolist() == [[3, 2]]
    check_mega_gate(x, w, idx, weights, 2, scale=1.0)


@pytest.mark.guard_incompatible
@supported_musa_compute_capability([31])
def test_mega_gate_dry_run_preserves_outputs_and_prepares_first_graph():
    x, w = _make_inputs(3, 256, 64, seed=83)
    out = (
        torch.full((3, 29), -777, device="musa", dtype=torch.int64),
        torch.full((3, 29), -777.0, device="musa"),
    )
    with dry_run_context(allow_non_fake_inputs=True), pytest.raises(MateDryRunComplete):
        mate.mega_gate(x, w, 29, False, 0, 1.5, 0, out=out)
    assert torch.all(out[0] == -777).item() and torch.all(out[1] == -777).item()
    torch.musa.synchronize()
    graph = torch.musa.MUSAGraph()
    with torch.musa.graph(graph, capture_error_mode="relaxed"):
        mate.mega_gate(x, w, 29, False, 0, 1.5, 0, out=out)
    try:
        graph.replay()
        torch.musa.synchronize()
        check_mega_gate(x, w, *out, 29)
    finally:
        graph.reset()


@pytest.mark.mate_dry_run
@supported_musa_compute_capability([31])
def test_mega_gate_vector_scores_and_tiny_weights():
    x = torch.ones(1, 256, device="musa", dtype=torch.bfloat16)
    logits = torch.tensor(
        [-104, -100, -90, -80, -20, -2, -1, 0, 1, 20, 21, 80, 88, 100, 256, 9984],
        dtype=torch.float32,
    )
    experts = logits.numel()
    w = (
        (logits[:, None].expand(experts, 256) / 256)
        .to(device="musa", dtype=torch.bfloat16)
        .contiguous()
    )
    bias = torch.zeros(experts, device="musa")
    idx, values = mate.mega_gate(x, w, experts, False, 0, 1.5, 0, bias=bias)
    scores = torch.nn.functional.softplus(logits.double()).float().sqrt()
    expected = scores.flip(0) / (scores.sum() + 1e-20) * 1.5
    assert idx.cpu().tolist() == [list(reversed(range(experts)))]
    torch.testing.assert_close(values.cpu()[0], expected, atol=0, rtol=2e-5)


@pytest.mark.mate_dry_run
@supported_musa_compute_capability([31])
def test_mega_gate_deterministic_mode_batch_invariance():
    x, w = _make_inputs(3, 5120, 384, seed=89)
    bias = torch.randn(384, device="musa")
    larger = torch.cat(
        (x, torch.randn(1021, 5120, device="musa", dtype=torch.bfloat16))
    )
    previous = torch.get_deterministic_debug_mode()
    try:
        torch.use_deterministic_algorithms(True)
        small = mate.mega_gate(x, w, 6, False, 0, 1.5, 0, bias=bias)
        large = mate.mega_gate(larger, w, 6, False, 0, 1.5, 0, bias=bias)
        for lhs, rhs in zip(small, large):
            assert torch.equal(lhs, rhs[:3])
    finally:
        torch.set_deterministic_debug_mode(previous)


@pytest.mark.mate_dry_run
@supported_musa_compute_capability([31])
def test_mega_gate_output_pair_and_single_row_logical_stride():
    x, w = _make_inputs(1, 256, 12, zeros=True)
    outputs = [
        torch.empty(1, 6, device="musa", dtype=torch.int64),
        torch.empty(1, 6, device="musa"),
    ]
    logical = torch.empty(6, device="musa", dtype=torch.int64).as_strided(
        (1, 6), (0, 1)
    )
    result = mate.mega_gate(
        x, w, 6, False, 0, 1.5, 0, out=outputs, unmapped_topk_idx=logical
    )
    assert isinstance(result, tuple)
    assert result[0] is outputs[0] and result[1] is outputs[1]
    assert logical.cpu().tolist() == [list(range(6))]


@pytest.mark.mate_dry_run
@supported_musa_compute_capability([31])
@pytest.mark.parametrize(
    "rows,experts,topk",
    [
        (n, 384, 6)
        for n in (
            1,
            16,
            48,
            126,
            127,
            128,
            512,
            513,
            768,
            1024,
            4096,
            8192,
            16384,
            32768,
        )
    ]
    + [(n, 128, 3) for n in (5, 40, 41, 80, 640, 2560)],
)
def test_mega_gate_v41_model_shapes_all_rows(rows, experts, topk, request):
    """Full-row oracle on the supplied backbone and DSpark workload shapes."""
    if rows not in (40, 48) and not request.config.getoption(
        "--mega-gate-model-shapes"
    ):
        pytest.skip("pass --mega-gate-model-shapes for the full model sweep")
    x, w = _make_inputs(rows, 5120, experts, seed=97)
    meta = _make_meta(rows, experts)
    outputs = mate.mega_gate(x, w, topk, False, 0, 1.5, 0, **meta)
    check_mega_gate(
        x,
        w,
        *outputs,
        topk,
        bias=meta["bias"],
        mask=meta["mask"],
        force_random=meta["force_random"],
        physical_map=meta["to_physical_map"],
        logical_count=meta["logical_count"],
    )
    repeated = mate.mega_gate(x, w, topk, False, 0, 1.5, 0, **meta)
    for got, want in zip(repeated, outputs):
        assert torch.equal(got, want)


@pytest.mark.mate_dry_run
@supported_musa_compute_capability([31])
@pytest.mark.parametrize(
    "rows,hidden,experts,topk,shared,replicas,with_image,with_fixed",
    [
        (4097, 5120, 384, 6, 0, 1, False, False),
        (6145, 5120, 128, 3, 0, 1, False, False),
        (64, 4096, 384, 6, 1, 2, True, True),
        (64, 5120, 128, 3, 0, 3, False, False),
    ],
)
def test_mega_gate_generalized_tails_and_controls(
    rows, hidden, experts, topk, shared, replicas, with_image, with_fixed
):
    """Verify unaligned tails and full routing option combinations."""
    x, w = _make_inputs(rows, hidden, experts, seed=2026)
    meta = _make_meta(rows, experts, replicas=replicas, shared=shared)
    meta["mask"][::11] = False
    meta["force_random"][1::13] = True
    kwargs = dict(meta)
    if with_image:
        img_mask = torch.zeros(rows, device="musa", dtype=torch.bool)
        img_mask[::5] = True
        kwargs["image_bias"] = torch.randn(experts, device="musa", dtype=torch.float32)
        kwargs["image_token_mask"] = img_mask
    if with_fixed:
        fix_mask = torch.zeros(rows, device="musa", dtype=torch.bool)
        fix_mask[2::7] = True
        unmapped_buf = torch.empty((rows, topk + 2), device="musa", dtype=torch.int64)
        unmapped_buf[:, :topk] = torch.arange(topk, device="musa", dtype=torch.int64)
        kwargs["fix_routing_mask"] = fix_mask
        kwargs["unmapped_topk_idx"] = unmapped_buf[:, :topk]
    elif replicas > 1:
        kwargs["unmapped_topk_idx"] = torch.empty(
            (rows, topk), device="musa", dtype=torch.int64
        )

    fixed_indices = kwargs["unmapped_topk_idx"].clone() if with_fixed else None
    auto_out = mate.mega_gate(
        x, w, topk, bool(shared), shared, 1.5, 3, override_backend="auto", **kwargs
    )
    check_mega_gate(
        x,
        w,
        *auto_out,
        topk,
        bias=meta["bias"],
        image_bias=kwargs.get("image_bias"),
        image_token_mask=kwargs.get("image_token_mask"),
        mask=meta["mask"],
        fix_routing_mask=kwargs.get("fix_routing_mask"),
        fixed_indices=fixed_indices,
        logical=kwargs.get("unmapped_topk_idx"),
        force_random=meta["force_random"],
        physical_map=meta["to_physical_map"],
        logical_count=meta["logical_count"],
        ep_rank=3,
    )


@pytest.mark.mate_dry_run
@supported_musa_compute_capability([31])
def test_mega_gate_large_rows_chunking():
    """Verify T > 32768 chunking preserves Philox RNG and replica indices across chunks."""
    rows, hidden, experts, topk, replicas, ep_rank = 32780, 256, 128, 3, 3, 5
    x, w = _make_inputs(rows, hidden, experts, seed=77)
    meta = _make_meta(rows, experts, replicas=replicas)
    # Keep both random and ordinary ranked rows in the tail chunk (> 32767)
    # with replicas=3 (32768 % 3 != 0) so any chunk-local row reset is caught.
    meta["force_random"][32766:32774] = True
    logical = torch.empty((rows, topk), device="musa", dtype=torch.int64)
    ids, weights = mate.mega_gate(
        x, w, topk, False, 0, 1.5, ep_rank, unmapped_topk_idx=logical, **meta
    )
    check_mega_gate(
        x,
        w,
        ids,
        weights,
        topk,
        bias=meta["bias"],
        mask=meta["mask"],
        force_random=meta["force_random"],
        logical=logical,
        physical_map=meta["to_physical_map"],
        logical_count=meta["logical_count"],
        ep_rank=ep_rank,
    )
    total = experts * replicas
    ids_cpu, weights_cpu = ids.cpu(), weights.cpu()
    for global_row in (32766, 32767, 32768, 32769, 32773):
        exp_ids, exp_weights = _expected_philox_random_row(
            global_row, ep_rank, total, topk
        )
        assert ids_cpu[global_row].tolist() == exp_ids
        torch.testing.assert_close(
            weights_cpu[global_row], torch.tensor(exp_weights, dtype=torch.float32)
        )
    # Tail-chunk non-random rows (32774..32779) also verified by check_mega_gate
    # against global row replica offset; explicitly check distinct from row-0 reset.
    tail_rows = torch.arange(32774, rows)
    tail_logical = logical.cpu()[tail_rows]
    table = meta["to_physical_map"].cpu()
    global_dup = ((ep_rank + tail_rows[:, None] * 23333) % 2**32) % replicas
    local_dup = ((ep_rank + (tail_rows - 32768)[:, None] * 23333) % 2**32) % replicas
    assert torch.equal(ids_cpu[tail_rows], table[tail_logical, global_dup].long())
    assert not torch.equal(ids_cpu[tail_rows], table[tail_logical, local_dup].long())


@supported_musa_compute_capability([31])
def test_mega_gate_dynamic_shapes_and_tail_chunk_dry_run():
    """Verify dynamic H/E reuse across calls and tail-chunk dry-run compilation."""
    for rows, hidden, experts in [(2, 256, 132), (2, 512, 136), (4, 768, 128)]:
        x, w = _make_inputs(rows, hidden, experts, seed=101 + experts)
        ids, weights = mate.mega_gate(x, w, 3, False, 0, 1.5, 0)
        check_mega_gate(x, w, ids, weights, 3)

    with dry_run_context(), pytest.raises(MateDryRunComplete):
        x = torch.empty((32780, 256), device="musa", dtype=torch.bfloat16)
        w = torch.empty((128, 256), device="musa", dtype=torch.bfloat16)
        mate.mega_gate(x, w, 3, False, 0, 1.5, 0)

    with dry_run_context():
        x = torch.empty((2, 256), device="musa", dtype=torch.bfloat16)
        w = torch.empty((512, 256), device="musa", dtype=torch.bfloat16)
        big_map = torch.empty((512, 4194304), device="musa", dtype=torch.int32)
        counts = torch.empty((512,), device="musa", dtype=torch.int32)
        with pytest.raises(ValueError, match="capacity must be less than"):
            mate.mega_gate(
                x,
                w,
                3,
                False,
                0,
                1.5,
                0,
                to_physical_map=big_map,
                logical_count=counts,
            )
