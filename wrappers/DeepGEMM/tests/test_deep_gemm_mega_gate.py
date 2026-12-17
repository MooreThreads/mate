import inspect

import pytest
import torch

import deep_gemm
from mate.testing.arch import supported_musa_compute_capability


def test_mega_gate_contract():
    parameters = inspect.signature(deep_gemm.bf16_mega_gate).parameters
    assert (
        list(parameters)
        == (
            "x weight num_topk use_shared_as_routed num_shared_experts routed_scaling_factor "
            "ep_rank scoring_func mask bias image_bias image_token_mask fix_routing_mask "
            "to_physical_map logical_count unmapped_topk_idx force_random out"
        ).split()
    )
    assert [p.default for p in parameters.values()] == (
        [inspect.Parameter.empty] * 7 + ["sqrtsoftplus"] + [None] * 10
    )


@supported_musa_compute_capability([31])
@pytest.mark.parametrize(
    "rows,experts,topk,forced_ids",
    [
        (48, 384, 6, [[220, 2, 333, 251, 142, 312], [282, 295, 353, 218, 181, 281]]),
        (40, 128, 3, [[92, 32, 68], [26, 52, 69]]),
    ],
)
def test_mega_gate_model_call(rows, experts, topk, forced_ids):
    x = torch.zeros(rows, 5120, device="musa", dtype=torch.bfloat16)
    weight = x.new_zeros((experts, 5120))
    bias = torch.arange(experts, device=x.device, dtype=torch.float32)
    tokens = torch.arange(rows, device=x.device)
    out = (
        torch.empty((rows, topk), device=x.device, dtype=torch.int64),
        torch.empty((rows, topk), device=x.device, dtype=torch.float32),
    )
    ids, weights = deep_gemm.bf16_mega_gate(
        x,
        weight,
        num_topk=topk,
        use_shared_as_routed=False,
        num_shared_experts=0,
        routed_scaling_factor=1.5,
        ep_rank=7,
        mask=tokens != 1,
        bias=bias,
        image_bias=-bias,
        image_token_mask=tokens == 2,
        force_random=(tokens <= 1) | (tokens == 22) | (tokens == 32),
        to_physical_map=torch.arange(
            experts - 1, -1, -1, device=x.device, dtype=torch.int32
        )[:, None],
        logical_count=torch.ones(experts, device=x.device, dtype=torch.int32),
        scoring_func="sqrtsoftplus",
        out=out,
    )
    assert ids is out[0] and weights is out[1]
    ids, weights = ids.cpu(), weights.cpu()
    assert ids[[0, 32]].tolist() == forced_ids
    assert weights[22, 0].view(torch.int32).item() == 0x3A7E3302
    first_words = [
        [0x3F74607A, 0x3EFD75DB, 0x3F7123D7, 0x3F17B357, 0x3F331900, 0x3E55BBDE],
        [0x3E36307E, 0x3F0EB044, 0x3F4FEB4C, 0x3F6DE60C, 0x3DE8754D, 0x3F521F67],
    ]
    assert weights[[0, 32]].view(torch.int32).tolist() == [
        row[:topk] for row in first_words
    ]
    assert ids[1].tolist() == [-1] * topk and weights[1].tolist() == [0.0] * topk
    assert ids[2].tolist() == list(range(experts - 1, experts - topk - 1, -1))
    assert ids[3].tolist() == list(range(topk))
    torch.testing.assert_close(weights[2:4], torch.full((2, topk), 1.5 / topk))
