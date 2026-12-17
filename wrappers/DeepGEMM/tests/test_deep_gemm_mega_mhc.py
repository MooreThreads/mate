"""DeepGEMM wrapper contract and numerical checks for MP31 MegaMHC."""

import inspect

import pytest

import deep_gemm
from mate.testing.arch import supported_musa_compute_capability
from mate.testing.mega_mhc import (
    add_fp8_outputs,
    assert_fp8_matches_bf16,
    assert_matches_reference,
    make_case,
    make_outputs,
)


def test_mega_mhc_contract():
    parameters = inspect.signature(deep_gemm.mega_mhc).parameters
    assert (
        list(parameters)
        == (
            "x residual shifted_prev_mix post_mix comb_res_mix fn mix_scales mix_bases "
            "hc_mult hc_norm_eps hc_pre_eps hc_post_scale sinkhorn_eps "
            "num_sinkhorn_iters rmsnorm_weight rmsnorm_eps rmsnorm_scale new_residual "
            "new_prev_mix new_post_mix new_comb_res_mix y_bf16 y_fp8 y_gemm_sf"
        ).split()
    )
    assert [p.default for p in parameters.values()] == (
        [inspect.Parameter.empty] * 22 + [None, None]
    )


@supported_musa_compute_capability([31])
@pytest.mark.parametrize("hidden", [3072, 4096, 5120])
@pytest.mark.parametrize("with_fp8", [False, True])
def test_deep_gemm_mega_mhc_forward(hidden, with_fp8):
    case = make_case(33, hidden, True)
    outputs = make_outputs(case)
    if with_fp8:
        add_fp8_outputs(case, outputs)
    old_pre = case["shifted_prev_mix"].clone()
    outputs["new_prev_mix"] = case["shifted_prev_mix"]
    assert deep_gemm.mega_mhc(**case, **outputs) is None
    assert_matches_reference({**case, "shifted_prev_mix": old_pre}, outputs)
    if with_fp8:
        assert_fp8_matches_bf16(outputs)
