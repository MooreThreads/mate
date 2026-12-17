"""Public MegaMHC MP31 dispatch, numerical, FP8, and dry-run contract tests."""

import pytest
import torch

import mate
from mate.execution_context import dry_run_context
from mate.testing.arch import supported_musa_compute_capability
from mate.testing.mega_mhc import (
    add_fp8_outputs,
    assert_dry_run_preserves_buffers,
    assert_fp8_matches_bf16,
    assert_matches_reference,
    make_case,
    make_outputs,
    offset_view,
    quantize_mhc_reference,
    run_mega_mhc,
)


def test_public_rejects_non_musa_inputs():
    case = make_case(1, 4096, False, device="cpu")
    outputs = make_outputs(case)
    with pytest.raises(ValueError, match="MUSA"):
        mate.mega_mhc(**case, **outputs)


@supported_musa_compute_capability([31])
def test_real_launch_after_dry_run_on_same_stream():
    case = make_case(7, 4096, False)
    outputs = make_outputs(case)
    with dry_run_context(allow_non_fake_inputs=True):
        mate.mega_mhc(**case, **outputs)
    run_mega_mhc(case, outputs)
    assert_matches_reference(case, outputs)


@supported_musa_compute_capability([31])
@pytest.mark.parametrize("rows", [79, 80, 81])
@pytest.mark.parametrize("hidden", [4096, 5120])
def test_mp31_projection_uses_rounded_residual(rows, hidden):
    case = make_case(rows, hidden, False)
    case["x"].fill_(1)
    case["post_mix"].fill_(1)
    case["post_mix"][:, 0].fill_(1.001)
    case["comb_res_mix"].zero_()
    case["fn"].zero_()
    case["fn"][4, :hidden].fill_(1)
    case["fn"][4, hidden : 2 * hidden].fill_(-1)
    case["mix_bases"].zero_()
    outputs = make_outputs(case)
    mate.mega_mhc(**case, **outputs)
    assert outputs["new_residual"].eq(1).all()
    torch.testing.assert_close(
        outputs["new_post_mix"][:, 0],
        torch.full_like(outputs["new_post_mix"][:, 0], 0.5 * case["hc_post_scale"]),
    )
    assert_matches_reference(case, outputs)


@pytest.mark.parametrize(
    "invalid", ["shifted", "shape", "layout", "overlap", "fn_alignment"]
)
@supported_musa_compute_capability([31])
def test_public_api_rejects_invalid_buffers(invalid):
    case = make_case(1, 4096, True)
    outputs = make_outputs(case)
    if invalid == "shifted":
        outputs["new_prev_mix"] = None
        message = "supplied together"
    elif invalid == "shape":
        case["fn"] = case["fn"][:, :-1]
        message = "fn must be"
    elif invalid == "layout":
        case["comb_res_mix"] = case["comb_res_mix"].transpose(1, 2)
        message = "must be contiguous"
    elif invalid == "overlap":
        outputs["new_residual"] = case["residual"]
        message = "overlapping buffers"
    elif invalid == "fn_alignment":
        case["fn"] = offset_view(case["fn"], 1)
        message = "fn must be 16-byte aligned"
    with pytest.raises(ValueError, match=message):
        mate.mega_mhc(**case, **outputs)


@pytest.mark.mate_dry_run
@supported_musa_compute_capability([31])
@pytest.mark.parametrize(
    "name",
    ["x", "residual", "rmsnorm_weight", "new_residual", "y_bf16", "y_fp8"],
)
def test_public_accepts_unaligned_buffers(name):
    case = make_case(1, 5120, True)
    outputs = make_outputs(case)
    if name == "y_fp8":
        add_fp8_outputs(case, outputs)
    mapping = outputs if name in outputs else case
    mapping[name] = offset_view(mapping[name], 1)
    old_pre = case["shifted_prev_mix"].clone()
    outputs["new_prev_mix"] = case["shifted_prev_mix"]
    run_mega_mhc(case, outputs)
    assert_matches_reference({**case, "shifted_prev_mix": old_pre}, outputs)
    if name == "y_fp8":
        assert_fp8_matches_bf16(outputs)


@pytest.mark.mate_dry_run
@supported_musa_compute_capability([31])
@pytest.mark.parametrize("hidden", [4096, 5120])
def test_public_dry_run_unaligned_inplace_pre(hidden):
    case = make_case(33, hidden, True)
    outputs = make_outputs(case)
    case["rmsnorm_weight"] = offset_view(case["rmsnorm_weight"], 1)
    outputs["new_residual"] = offset_view(outputs["new_residual"], 1)
    outputs["new_prev_mix"] = case["shifted_prev_mix"]
    assert_dry_run_preserves_buffers(case, outputs)


@supported_musa_compute_capability([31])
def test_unaligned_output_writes_preserve_guards():
    case = make_case(1, 4096, True)
    outputs = make_outputs(case)
    add_fp8_outputs(case, outputs)
    guards = []
    for name, output in outputs.items():
        if name in ("new_residual", "y_gemm_sf"):
            continue
        width = output.element_size()
        storage = torch.full(
            ((output.numel() + 2) * width,),
            0xA5,
            dtype=torch.uint8,
            device=output.device,
        )
        outputs[name] = storage[width:-width].view(output.dtype).view_as(output)
        guards.extend((storage[:width], storage[-width:]))
    run_mega_mhc(case, outputs)
    for guard in guards:
        assert guard.eq(0xA5).all()
    assert_matches_reference(case, outputs)
    assert_fp8_matches_bf16(outputs)


@pytest.mark.mate_dry_run
@supported_musa_compute_capability([31])
@pytest.mark.parametrize("rows", [33, 257])
def test_mp31_accepts_unaligned_dense_outputs_and_scratch(rows):
    case = make_case(rows, 5120, True)
    outputs = make_outputs(case)
    for mapping, name in (
        (case, "x"),
        (case, "residual"),
        (case, "rmsnorm_weight"),
        (case, "shifted_prev_mix"),
        (outputs, "new_residual"),
        (outputs, "new_post_mix"),
        (outputs, "new_comb_res_mix"),
        (outputs, "y_bf16"),
    ):
        mapping[name] = offset_view(mapping[name], 1)
    old_pre = case["shifted_prev_mix"].clone()
    outputs["new_prev_mix"] = case["shifted_prev_mix"]
    run_mega_mhc(case, outputs)
    assert_matches_reference({**case, "shifted_prev_mix": old_pre}, outputs)


@pytest.mark.mate_dry_run
@supported_musa_compute_capability([31])
@pytest.mark.parametrize("with_fp8", [False, True])
def test_public_empty_input(with_fp8):
    case = make_case(0, 4096, True)
    outputs = make_outputs(case)
    if with_fp8:
        add_fp8_outputs(case, outputs)
    run_mega_mhc(case, outputs)
    assert all(value.numel() == 0 for value in outputs.values() if value is not None)


@pytest.mark.mate_dry_run
@supported_musa_compute_capability([31])
@pytest.mark.parametrize("shifted", [False, True])
@pytest.mark.parametrize("rows", [1, 33, 256])
@pytest.mark.parametrize("hidden", [3072, 4096, 5120])
def test_mega_mhc_matches_reference(shifted, rows, hidden):
    case = make_case(rows, hidden, shifted)
    outputs = make_outputs(case)
    run_mega_mhc(case, outputs)
    assert_matches_reference(case, outputs)


@pytest.mark.mate_dry_run
@supported_musa_compute_capability([31])
@pytest.mark.parametrize("hidden", [4096, 5120])
@pytest.mark.parametrize("pre_offset", [0, 1])
def test_shifted_retained_pre_is_updated_in_place(hidden, pre_offset):
    case = make_case(33, hidden, True)
    case["shifted_prev_mix"] = offset_view(case["shifted_prev_mix"], pre_offset)
    old_pre = case["shifted_prev_mix"].clone()
    outputs = make_outputs(case)
    outputs["new_prev_mix"] = case["shifted_prev_mix"]
    run_mega_mhc(case, outputs)
    assert not torch.equal(case["shifted_prev_mix"], old_pre)
    expected_case = {**case, "shifted_prev_mix": old_pre}
    assert_matches_reference(expected_case, outputs)


@pytest.mark.mate_dry_run
@supported_musa_compute_capability([31])
def test_public_eager_and_graph_replay_are_stable():
    case = make_case(33, 4096, True)
    old_pre = case["shifted_prev_mix"].clone()
    outputs = make_outputs(case)
    outputs["new_prev_mix"] = case["shifted_prev_mix"]

    def run():
        case["shifted_prev_mix"].copy_(old_pre)
        run_mega_mhc(case, outputs)

    run()
    _assert_graph_replay(run, outputs, captures=1, replays=8)


@supported_musa_compute_capability([31])
def test_public_workspace_memory_is_bounded_across_row_counts():
    def run(rows):
        case = make_case(rows, 4096, False)
        run_mega_mhc(case, make_outputs(case))

    with torch.musa.stream(torch.musa.Stream()):
        # Warm up four distinct row counts through the public entry point so
        # any prior cached entries are evicted before taking the baseline.
        for rows in range(77, 81):
            run(rows)
        torch.musa.synchronize()
        initial = torch.musa.memory_allocated()
        for rows in range(81, 97):
            run(rows)
        torch.musa.synchronize()
        assert torch.musa.memory_allocated() - initial < 2 * 1024**2


@supported_musa_compute_capability([31])
def test_public_graphs_replay_on_independent_streams():
    cases = [make_case(81, 4096, True, seed=seed) for seed in (123, 456)]
    outputs = [make_outputs(case) for case in cases]
    capture_stream = torch.musa.Stream()
    streams = [torch.musa.Stream() for _ in cases]
    graphs = [torch.musa.MUSAGraph() for _ in cases]
    for graph, case, out in zip(graphs, cases, outputs):
        run_mega_mhc(case, out)
        torch.musa.synchronize()
        with torch.musa.graph(
            graph, stream=capture_stream, capture_error_mode="relaxed"
        ):
            run_mega_mhc(case, out)
        case["x"].neg_()
    torch.musa.synchronize()
    for _ in range(4):
        for graph, stream in zip(graphs, streams):
            with torch.musa.stream(stream):
                graph.replay()
    torch.musa.synchronize()
    for case, out in zip(cases, outputs):
        assert_matches_reference(case, out)


def _snapshot_outputs(outputs):
    return {name: value.clone() for name, value in outputs.items() if value is not None}


def _assert_outputs_equal(outputs, expected):
    for name, reference in expected.items():
        assert torch.equal(outputs[name], reference), name


def _assert_graph_replay(run, outputs, *, captures, replays):
    torch.musa.synchronize()
    expected = _snapshot_outputs(outputs)
    graph = torch.musa.MUSAGraph()
    with torch.musa.graph(graph, capture_error_mode="relaxed"):
        for _ in range(captures):
            run()
    try:
        for _ in range(replays):
            graph.replay()
            torch.musa.synchronize()
            _assert_outputs_equal(outputs, expected)
    finally:
        graph.reset()


@pytest.mark.mate_dry_run
@supported_musa_compute_capability([31])
@pytest.mark.parametrize("rows", [1, 33, 40, 48])
@pytest.mark.parametrize("shifted", [False, True])
@pytest.mark.parametrize("hidden", [3072, 4096, 5120])
def test_public_fp8_matches_rounded_bf16(rows, shifted, hidden):
    case = make_case(rows, hidden, shifted)
    outputs = make_outputs(case)
    add_fp8_outputs(case, outputs)
    run_mega_mhc(case, outputs)
    assert_matches_reference(case, outputs)
    assert_fp8_matches_bf16(outputs)


@pytest.mark.mate_dry_run
@supported_musa_compute_capability([31])
@pytest.mark.parametrize("rows", [256, 513])
@pytest.mark.parametrize("hidden", [3072, 4096, 5120])
def test_shifted_fp8_large_rows(rows, hidden):
    case = make_case(rows, hidden, True)
    outputs = make_outputs(case)
    add_fp8_outputs(case, outputs)
    run_mega_mhc(case, outputs)
    assert_matches_reference(case, outputs)
    assert_fp8_matches_bf16(outputs)


@pytest.mark.mate_dry_run
@supported_musa_compute_capability([31])
def test_rounds_combined_residual_before_rms():
    case = make_case(1, 4096, True, seed=20261123)
    outputs = make_outputs(case)
    outputs["new_prev_mix"] = case["shifted_prev_mix"]
    old_pre = case["shifted_prev_mix"].clone()
    run_mega_mhc(case, outputs)

    combined = (outputs["new_residual"].float() * old_pre.float()).sum(dim=1)
    rounded = combined.bfloat16().float()
    weight = case["rmsnorm_weight"].float() * case["rmsnorm_scale"]

    def norm(value):
        return (
            value
            * torch.rsqrt(value.square().mean(1) + case["rmsnorm_eps"]).unsqueeze(1)
            * weight
        ).bfloat16()

    actual = outputs["y_bf16"].float()
    rounded_error = torch.linalg.vector_norm(actual - norm(rounded).float())
    unrounded_error = torch.linalg.vector_norm(actual - norm(combined).float())
    assert rounded_error < unrounded_error


@pytest.mark.mate_dry_run
@supported_musa_compute_capability([31])
@pytest.mark.parametrize("rows,shifted", [(1, False), (513, True)])
def test_public_fp8_nonfinite_weight_uses_canonical_encoding(rows, shifted):
    case = make_case(rows, 4096, shifted)
    weight = case["rmsnorm_weight"].clone()
    weight[0], weight[1] = float("nan"), float("inf")
    case["rmsnorm_weight"] = weight
    outputs = make_outputs(case)
    add_fp8_outputs(case, outputs)
    run_mega_mhc(case, outputs)
    assert torch.isfinite(outputs["new_residual"]).all()
    assert not torch.isfinite(outputs["y_bf16"]).all()
    assert_fp8_matches_bf16(outputs)
    assert int(outputs["y_gemm_sf"].view(torch.int32)[0, 0].item() & 0xFF) == 254


def test_quantize_reference_nonfinite_cpu_bytes():
    values = torch.zeros((1, 128), dtype=torch.bfloat16)
    values[0, 0] = torch.finfo(torch.bfloat16).max
    values[0, 32] = float("nan")
    values[0, 64] = float("inf")
    values[0, 96] = -float("inf")
    fp8, sf = quantize_mhc_reference(values)
    fp8_bytes = fp8.view(torch.uint8)
    packed = sf[0, 0].to(torch.int64)
    codes = [(packed >> shift) & 0xFF for shift in (0, 8, 16, 24)]
    assert fp8_bytes[0, 32].item() == 0x7F
    assert fp8_bytes[0, 64].item() == 0x7F
    assert fp8_bytes[0, 96].item() == 0x7F
    assert [int(code) for code in codes] == [247, 254, 254, 254]
    assert fp8_bytes[0, 0].item() == 0x78
    assert fp8_bytes[0, 1:32].eq(0).all()


@pytest.mark.parametrize("invalid", ["pair", "dtype", "stride", "overlap"])
@supported_musa_compute_capability([31])
def test_public_fp8_outputs_reject_invalid_contract(invalid):
    case = make_case(3, 5120, True)
    outputs = make_outputs(case)
    add_fp8_outputs(case, outputs)
    if invalid == "pair":
        outputs["y_gemm_sf"] = None
        message = "supplied together"
    elif invalid == "dtype":
        outputs["y_fp8"] = torch.empty(
            (3, 5120), dtype=torch.uint8, device=case["x"].device
        )
        message = "y_fp8"
    elif invalid == "stride":
        outputs["y_gemm_sf"] = torch.empty(
            (3, 40), dtype=torch.int32, device=case["x"].device
        )
        message = r"stride \(1, 4\); got \(40, 1\)"
    else:
        outputs["y_fp8"] = (
            outputs["y_bf16"]
            .view(torch.float8_e4m3fn)
            .reshape(-1)[: 3 * 5120]
            .view(3, 5120)
        )
        message = "overlapping"
    with pytest.raises(ValueError, match=message):
        mate.mega_mhc(**case, **outputs)


@pytest.mark.mate_dry_run
@supported_musa_compute_capability([31])
@pytest.mark.parametrize("with_fp8", [False, True])
def test_public_dry_run_context_preserves_buffers(with_fp8):
    case = make_case(1, 4096, True)
    outputs = make_outputs(case)
    outputs["new_prev_mix"] = case["shifted_prev_mix"]
    if with_fp8:
        add_fp8_outputs(case, outputs)
    assert_dry_run_preserves_buffers(case, outputs)
