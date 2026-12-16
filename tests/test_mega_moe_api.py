# SPDX-License-Identifier: Apache-2.0
"""Contract and single-rank accuracy tests for the public Mega MoE surface."""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")
mega_moe = pytest.importorskip("mate.mega_moe")

MEGA_FAMILY = (
    "SymmBuffer",
    "MegaMoESymmBuffer",
    "MegaMoEPrefillSymmBuffer",
    "PrefillSymmBuffer",
    "check_mega_moe_support",
    "fp8_fp4_mega_moe",
    "fp8_fp8_mega_moe",
    "get_block_m_for_mega_moe",
    "get_mega_moe_capabilities",
    "get_symm_buffer_for_mega_moe",
    "get_token_alignment_for_mega_moe",
    "is_mega_moe_available",
    "transform_weights_for_mega_moe",
)


def test_public_api_present():
    for name in MEGA_FAMILY:
        assert hasattr(mega_moe, name), f"mate.mega_moe is missing {name}"
    assert set(MEGA_FAMILY).issubset(set(mega_moe.__all__))


def test_get_block_m_for_mega_moe_accepts_4_5_and_6_arg_signatures():
    # 4-arg and 5-arg legacy callers
    assert mega_moe.get_block_m_for_mega_moe(8, 256, 128, 6) == 32
    assert mega_moe.get_block_m_for_mega_moe(8, 256, 128, 6, "fp8xfp8") == 32
    # 5-arg and 6-arg upstream vLLM callers passing num_tokens before top_k
    assert mega_moe.get_block_m_for_mega_moe(8, 256, 1024, 1, 6, "fp8xfp8") == 32
    assert mega_moe.get_block_m_for_mega_moe(8, 256, 1024, 128, 6, "fp8xfp8") == 32
    assert mega_moe.get_block_m_for_mega_moe(8, 256, 1024, 129, 6, "fp8xfp8") == 256
    assert mega_moe.get_block_m_for_mega_moe(8, 256, 1024, 4096, 6) == 256


def test_resolve_activation_options_covers_mate_and_vllm_conventions():
    resolve = mega_moe._resolve_activation_options
    # Plain SwiGLU
    assert resolve("swiglu", None, None, None, None) == (
        "swiglu",
        -1.0,
        1.0,
        0.0,
        False,
        False,
    )
    # DeepSeek-V4 SwiGLU clamp
    assert resolve("swiglu", 10.0, None, None, None) == (
        "swiglu",
        10.0,
        1.0,
        0.0,
        False,
        False,
    )
    # GPT-OSS / MAGI-2 SwiGLU7 (clamp=7.0, alpha=1.702, beta=1.0)
    assert resolve("swiglu", 7.0, 1.702, 1.0, None) == (
        "swiglu",
        7.0,
        1.702,
        1.0,
        False,
        True,
    )
    # Direct MATE SiTU convention (activation_beta, activation_linear_beta)
    assert resolve("situ", None, None, 4.0, 25.0) == (
        "situ",
        -1.0,
        4.0,
        25.0,
        True,
        False,
    )
    # Upstream vLLM MegaMoEActivation SiTU convention (activation_alpha, activation_beta)
    assert resolve("situ", None, 4.0, 25.0, None) == (
        "situ",
        -1.0,
        4.0,
        25.0,
        True,
        False,
    )
    assert resolve("situ", None, 4.0, 0.0, None) == (
        "situ",
        -1.0,
        4.0,
        -1.0,
        False,
        False,
    )


def test_capabilities_contract():
    caps = mega_moe.get_mega_moe_capabilities()
    assert caps["kernel"] == "fp8_fp8_mega_moe"
    assert caps["formats"] == ("fp8_fp8",)
    assert caps["activations"] == ("swiglu", "situ")
    assert caps["max_ranks"] == 8
    assert caps["decode_block_m"] == 32
    assert caps["prefill_block_m"] == 256
    assert caps["fp8_dispatch_only"] is True
    assert isinstance(caps["available"], bool)
    assert caps["available"] is mega_moe.is_mega_moe_available()


def test_availability_matches_compute_capability():
    caps = mega_moe.get_mega_moe_capabilities()
    if caps["compute_capability"] is None:
        assert caps["available"] is False
    else:
        assert caps["available"] == (
            caps["compute_capability"] >= caps["min_compute_capability"]
        )


@pytest.mark.skipif(
    not (hasattr(torch, "musa") and torch.musa.is_available()),
    reason="MUSA device required",
)
def test_int8_weight_view_is_accepted():
    weight = torch.zeros(2, 256, 128, dtype=torch.float8_e4m3fn, device="musa")
    scale = torch.ones(2, 2, 1, dtype=torch.float32, device="musa")

    transformed_weight, transformed_scale = mega_moe.transform_weights_for_mega_moe(
        (weight.view(torch.int8), scale)
    )

    assert transformed_weight.dtype == torch.float8_e4m3fn
    assert transformed_weight.shape == (2, 256, 128)
    assert transformed_scale.dtype == torch.float32


def test_deep_gemm_wrapper_exports_mega_family():
    deep_gemm = pytest.importorskip("deep_gemm")
    for name in (
        *MEGA_FAMILY,
        "bf16_mega_gate",
        "get_bf16_mega_gate_config",
        "check_mega_gate_support",
        "mega_mhc",
        "mhc_fused_post_pre",
        "check_mega_mhc_support",
    ):
        assert hasattr(deep_gemm, name), f"deep_gemm is missing {name}"
    assert deep_gemm.fp8_fp8_mega_moe is mega_moe.fp8_fp8_mega_moe
    assert deep_gemm.fp8_fp4_mega_moe is mega_moe.fp8_fp4_mega_moe
    assert deep_gemm.get_mega_moe_capabilities is mega_moe.get_mega_moe_capabilities


_CAPS = {
    "available": True,
    "compute_capability": 31,
    "min_compute_capability": 31,
    "kernel": "fp8_fp8_mega_moe",
    "formats": ("fp8_fp8",),
    "activations": ("swiglu", "situ"),
    "max_ranks": 8,
    "max_local_experts": 1024,
    "decode_block_m": 32,
    "prefill_block_m": 256,
    "decode_max_tokens_per_rank": 128,
    "fp8_dispatch_only": True,
    "token_alignment": 256,
    "max_tokens_per_rank": 65536,
    "max_topk": 32,
    "hidden_alignment": 256,
    "intermediate_alignment": 256,
    "max_intermediate_hidden": 8192,
}

_GOOD = dict(
    num_ranks=8,
    num_experts=256,
    num_topk=6,
    num_max_tokens_per_rank=256,
    hidden=3072,
    intermediate_hidden=2048,
    activation="swiglu",
    use_fp8_dispatch=True,
)


@pytest.fixture
def fake_caps(monkeypatch):
    monkeypatch.setattr(
        mega_moe, "get_mega_moe_capabilities", lambda device=None: dict(_CAPS)
    )


def _check(monkeypatch, **overrides):
    return mega_moe.check_mega_moe_support(**{**_GOOD, **overrides})


def test_check_mega_moe_support_accepts_documented_shape(fake_caps, monkeypatch):
    assert _check(monkeypatch) == (True, "ok")
    assert _check(monkeypatch, num_ranks=1, num_experts=256) == (True, "ok")
    assert _check(monkeypatch, activation="SiTU") == (True, "ok")
    assert _check(monkeypatch, mma_type="fp8xfp8", num_shared_experts=0) == (
        True,
        "ok",
    )


@pytest.mark.parametrize(
    "override, reason",
    [
        ({"num_ranks": 9}, "outside 1..8"),
        ({"num_ranks": 0}, "outside 1..8"),
        ({"num_experts": 255}, "divisible"),
        ({"num_ranks": 1, "num_experts": 2048}, "exceeds 1024"),
        ({"use_fp8_dispatch": False}, "fp8 dispatch"),
        ({"num_max_tokens_per_rank": 128}, "multiple of 256"),
        ({"num_max_tokens_per_rank": 65536 + 256}, "exceeds 65536"),
        ({"num_topk": 33}, "outside 1..32"),
        ({"num_topk": 0}, "outside 1..32"),
        ({"num_ranks": 8, "num_experts": 8, "num_topk": 16}, "exceeds num_experts"),
        ({"hidden": 384}, "multiple of 256"),
        ({"intermediate_hidden": 384}, "multiple of 256"),
        ({"intermediate_hidden": 8192 + 256}, "exceeds 8192"),
        ({"activation": "gelu"}, "activation"),
        ({"num_shared_experts": 1}, "num_shared_experts"),
        ({"mma_type": "fp8xfp4"}, "mma_type"),
    ],
)
def test_check_mega_moe_support_rejects_with_reason(fake_caps, override, reason):
    supported, why = mega_moe.check_mega_moe_support(**{**_GOOD, **override})
    assert supported is False
    assert reason in why, why


def test_check_mega_moe_support_reports_device_gate(monkeypatch):
    monkeypatch.setattr(
        mega_moe,
        "get_mega_moe_capabilities",
        lambda device=None: {**_CAPS, "available": False, "compute_capability": 27},
    )
    supported, why = _check(monkeypatch)
    assert supported is False
    assert "27" in why and "below 31" in why


@pytest.mark.skipif(
    not (hasattr(torch, "musa") and torch.musa.is_available()),
    reason="MUSA device required",
)
def test_check_mega_moe_support_on_this_device():
    capabilities = mega_moe.get_mega_moe_capabilities()
    supported, why = mega_moe.check_mega_moe_support(
        **{**_GOOD, "num_ranks": 1, "num_experts": 256}
    )
    assert supported is capabilities["available"], why
