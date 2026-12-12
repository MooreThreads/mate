import pytest
import torch

from mate.twin_vsa import twin_vsa


def _reference(q, k, v, mask, sizes):
    valid = (torch.arange(64) < sizes[:, None]).flatten()
    keep = mask.repeat_interleave(64, 1).repeat_interleave(64, 2)
    keep &= valid[:, None] & valid[None, :]
    logits = (q.float() @ k.float().transpose(1, 2)) * (128**-0.5)
    weights = logits.masked_fill(~keep, -torch.inf).softmax(-1).nan_to_num()
    return weights @ v.float()


def test_invalid_inputs_fail_before_jit():
    q = torch.zeros(2, 128, 128, dtype=torch.bfloat16)
    mask = torch.ones(2, 2, 2, dtype=torch.bool)
    sizes = torch.tensor([64, 29], dtype=torch.int32)
    with pytest.raises(ValueError, match="MP31"):
        twin_vsa(q, q, q, mask, sizes)
    with pytest.raises(ValueError, match="block_mask"):
        twin_vsa(q, q, q, mask[:, :1], sizes)
    with pytest.raises(TypeError, match="BF16"):
        twin_vsa(q, q.float(), q, mask, sizes)
    with pytest.raises(ValueError, match="block_sizes"):
        twin_vsa(q, q, q, mask, sizes.long())
    with pytest.raises(ValueError, match="contiguous"):
        twin_vsa(q.transpose(1, 2), q, q, mask, sizes)


def test_reference_masks_each_partner_independently():
    q = torch.zeros(1, 192, 128)
    sizes = torch.tensor([64, 17, 1])
    v = torch.ones_like(q)
    v[:, 64:81] = 2
    v[:, 81:128] = 999
    v[:, 128:] = 3
    mask = torch.tensor([[[1, 1, 0], [0, 1, 1], [0, 0, 0]]], dtype=torch.bool)
    output = _reference(q, q, v, mask, sizes)
    torch.testing.assert_close(output[:, :64], torch.full_like(output[:, :64], 98 / 81))
    torch.testing.assert_close(
        output[:, 64:81], torch.full_like(output[:, 64:81], 37 / 18)
    )
    assert not output[:, 81:].any()


@pytest.mark.skipif(
    not hasattr(torch, "musa")
    or not torch.musa.is_available()
    or torch.musa.get_device_capability() != (3, 1),
    reason="requires MUSA MP31",
)
@pytest.mark.parametrize("n", [1, 5, 33])
@pytest.mark.parametrize("magnitude", [0.5, 4.0])
def test_replan_on_each_call(n, magnitude):
    gen = torch.Generator().manual_seed(31)
    q, k, v = [torch.randn(2, n * 64, 128, generator=gen).bfloat16() for _ in range(3)]
    q *= magnitude
    sizes = torch.tensor(([64, 17, 0, 33, 63] * 7)[:n], dtype=torch.int32)
    mask = torch.rand(2, n, n, generator=gen) < 0.5
    mask[:, 0] = True
    if n > 1:
        mask[:, -1] = False
    inputs = [t.to("musa") for t in (q, k, v)]
    device_mask, device_sizes = mask.to("musa"), sizes.to("musa")
    for selection in (mask, ~mask, torch.zeros_like(mask)):
        device_mask.copy_(selection)
        ref = _reference(q, k, v, selection, sizes)
        for pair in (True, False):
            result = twin_vsa(*inputs, device_mask, device_sizes, pair_rows=pair)
            torch.testing.assert_close(result.float().cpu(), ref, atol=0.02, rtol=0.02)
