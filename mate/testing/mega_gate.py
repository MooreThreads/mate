"""Independent MegaGate oracle, test-data builders, and semantic assertions."""

from collections.abc import Callable

import torch
import torch.nn.functional as F


def count_mega_gate_launches(fn: Callable[[], object]) -> int:
    """Profile ``fn`` on MUSA and return the number of ``mega_gate_*`` launches."""
    for _ in range(3):
        with torch.profiler.profile(
            activities=[torch.profiler.ProfilerActivity.MUSA]
        ) as profile:
            fn()
            torch.musa.synchronize()
        launches = sum(
            event.count
            for event in profile.key_averages()
            if event.key.startswith("mega_gate_") and event.device_time_total > 0
        )
        if launches > 0:
            return launches
    return 0


def make_mega_gate_inputs(
    rows: int,
    hidden: int,
    experts: int,
    *,
    zeros: bool = False,
    seed: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Create contiguous BF16 ``(x, weight)`` matrices on MUSA."""
    if seed is not None:
        torch.manual_seed(seed)
    if zeros:
        x = torch.zeros(rows, hidden, device="musa", dtype=torch.bfloat16)
        w = torch.zeros(experts, hidden, device="musa", dtype=torch.bfloat16)
    else:
        x = torch.randn(rows, hidden, device="musa", dtype=torch.bfloat16)
        w = (
            torch.randn(experts, hidden, device="musa", dtype=torch.bfloat16)
            * hidden**-0.5
        )
    return x, w


def make_mega_gate_meta(
    rows: int,
    experts: int,
    *,
    replicas: int = 1,
    shared: int = 0,
    rand_bias: bool = True,
) -> dict[str, torch.Tensor]:
    """Create standard routing metadata tensors on MUSA."""
    logical_total = experts + shared
    return dict(
        bias=(
            torch.randn(experts, device="musa", dtype=torch.float32)
            if rand_bias
            else torch.zeros(experts, device="musa", dtype=torch.float32)
        ),
        mask=torch.ones(rows, device="musa", dtype=torch.bool),
        force_random=torch.zeros(rows, device="musa", dtype=torch.bool),
        to_physical_map=torch.arange(
            logical_total * replicas, device="musa", dtype=torch.int32
        ).view(logical_total, replicas),
        logical_count=torch.full(
            (logical_total,), replicas, device="musa", dtype=torch.int32
        ),
    )


def _philox4x32_10(
    ctr0: int, ctr1: int, ctr2: int, ctr3: int, key0: int, key1: int
) -> tuple[int, int, int, int]:
    """Pure-Python Philox4x32-10 matching cuRAND / TileLang T.rng_init/T.rng_rand."""
    mask = 0xFFFFFFFF
    m0, m1 = 0xD2511F53, 0xCD9E8D57
    w0, w1 = 0x9E3779B9, 0xBB67AE85
    c0, c1, c2, c3 = ctr0 & mask, ctr1 & mask, ctr2 & mask, ctr3 & mask
    k0, k1 = key0 & mask, key1 & mask
    for _ in range(10):
        p0 = m0 * c0
        p1 = m1 * c2
        hi0, lo0 = (p0 >> 32) & mask, p0 & mask
        hi1, lo1 = (p1 >> 32) & mask, p1 & mask
        c0, c1, c2, c3 = (hi1 ^ c1 ^ k0) & mask, lo1, (hi0 ^ c3 ^ k1) & mask, lo0
        k0 = (k0 + w0) & mask
        k1 = (k1 + w1) & mask
    return c0, c1, c2, c3


def expected_philox_random_row(
    global_row: int, ep_rank: int, total: int, slots: int
) -> tuple[list[int], list[float]]:
    """Independent Philox4x32-10 oracle for one ``force_random`` row."""
    cands: list[int] = []
    weights: list[float] = []
    for lane in range(slots):
        subseq = (global_row * 32 + lane) & 0xFFFFFFFF
        w0, w1, _, _ = _philox4x32_10(0, 0, subseq, 0, ep_rank, 0)
        weights.append(
            float(torch.tensor(w0, dtype=torch.float32) * (2.0**-32) + (2.0**-33))
        )
        cands.append(w1 % (total - lane))
    phys = list(cands)
    for lane in range(slots):
        for prior in range(lane - 1, -1, -1):
            if phys[lane] >= cands[prior]:
                phys[lane] += 1
    return phys, weights


def mega_gate_reference(
    x,
    weight,
    num_topk,
    *,
    bias=None,
    image_bias=None,
    image_token_mask=None,
    fixed_indices=None,
    fix_routing_mask=None,
):
    """Compute scores on CPU in float32, independent of MUSA GEMM settings."""
    logits = x.detach().cpu().float() @ weight.detach().cpu().float().T
    # CPU float32 vector softplus can round subnormal exp(-100) differently
    # from the scalar function. Evaluate the oracle activation in float64,
    # then round its intermediate and result to the FP32 kernel contract.
    scores = F.softplus(logits.double(), beta=1.0, threshold=20.0).float().sqrt()
    if bias is None and image_bias is None:
        # When neither bias is provided, rank raw logits directly to preserve
        # ordering through activation underflow.
        ranking = logits.clone()
    else:
        ranking = scores.clone()
        if bias is not None:
            ranking += bias.detach().cpu()
        if image_bias is not None:
            image = image_token_mask.detach().cpu()
            ranking[image] = scores[image] + image_bias.detach().cpu()
    indices = torch.argsort(ranking, dim=1, descending=True, stable=True)[:, :num_topk]
    if fix_routing_mask is not None:
        fixed = fix_routing_mask.detach().cpu()
        indices[fixed] = fixed_indices.detach().cpu()[fixed]
    return scores, ranking, indices


def check_mega_gate(
    x,
    weight,
    indices,
    weights,
    num_topk,
    *,
    scale=1.5,
    bias=None,
    image_bias=None,
    image_token_mask=None,
    mask=None,
    fix_routing_mask=None,
    fixed_indices=None,
    force_random=None,
    logical=None,
    physical_map=None,
    logical_count=None,
    ep_rank=0,
):
    """Check all outputs, allowing only numerical ties in ranked expert choice."""
    scores, ranking, reference_idx = mega_gate_reference(
        x,
        weight,
        num_topk,
        bias=bias,
        image_bias=image_bias,
        image_token_mask=image_token_mask,
        fixed_indices=fixed_indices,
        fix_routing_mask=fix_routing_mask,
    )
    idx, values = indices.cpu(), weights.cpu()
    rows, experts = scores.shape
    active = torch.ones(rows, dtype=torch.bool) if mask is None else mask.cpu()
    random = (
        torch.zeros(rows, dtype=torch.bool)
        if force_random is None
        else force_random.cpu()
    )
    fixed = (
        torch.zeros(rows, dtype=torch.bool)
        if fix_routing_mask is None
        else fix_routing_mask.cpu()
    )
    assert torch.all(idx[~active] == -1)
    assert torch.all(values[~active] == 0)
    logical_cpu = idx[:, :num_topk] if logical is None else logical.cpu()
    if logical is not None:
        assert torch.all(logical_cpu[~active | random] == -1)
    scored = active & ~random
    selected = logical_cpu[scored]
    assert torch.all((selected >= 0) & (selected < experts))
    selected_scores = scores[scored].gather(1, selected)
    expected_weights = (
        selected_scores / (selected_scores.sum(1, keepdim=True) + 1e-20) * scale
    )
    torch.testing.assert_close(
        values[scored, :num_topk], expected_weights, atol=2e-6, rtol=2e-5
    )
    assert torch.all(values[scored, num_topk:] == 1)
    ranked = active & ~random & ~fixed
    chosen = logical_cpu[ranked]
    ordered = chosen.sort(1).values
    assert torch.all(ordered[:, 1:] != ordered[:, :-1])
    if chosen.numel():
        chosen_ranking = ranking[ranked].gather(1, chosen)
        smallest = chosen_ranking.min(1).values
        remaining = ranking[ranked].scatter(1, chosen, -torch.inf).max(1).values
        tolerance = 1e-5 + 1e-5 * ranking[ranked].abs().amax(1)
        assert torch.all(remaining - smallest <= tolerance)
        if num_topk > 1:
            assert torch.all(
                chosen_ranking[:, 1:] - chosen_ranking[:, :-1] <= tolerance[:, None]
            )
    if fixed_indices is not None:
        assert torch.equal(logical_cpu[scored & fixed], reference_idx[scored & fixed])
    shared = idx.shape[1] - num_topk
    expected_idx = torch.cat(
        (
            selected,
            torch.arange(experts, experts + shared).expand(selected.shape[0], -1),
        ),
        dim=1,
    )
    if physical_map is not None:
        table, counts = physical_map.cpu(), logical_count.cpu()
        tokens = torch.arange(rows)[scored, None]
        dup = ((ep_rank + tokens * 23333) % 2**32) % counts[expected_idx]
        expected_idx = table[expected_idx, dup].long()
    torch.testing.assert_close(idx[scored], expected_idx, rtol=0, atol=0)
    random_idx = idx[active & random]
    total = (
        experts + shared if logical_count is None else int(logical_count.cpu().sum())
    )
    assert torch.all((random_idx >= 0) & (random_idx < total))
    assert torch.all(values[active & random] > 0)
    sorted_random = random_idx.sort(1).values
    assert torch.all(sorted_random[:, 1:] != sorted_random[:, :-1])
