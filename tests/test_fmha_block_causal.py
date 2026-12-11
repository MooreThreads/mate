# SPDX-License-Identifier: Apache-2.0

import pytest
import torch
import torch_musa  # noqa: F401

from mate import flash_attn_with_kvcache


@pytest.mark.parametrize(("tail", "splits"), [(0, 1), (5, 2)])
def test_block_causal_paged_kv(tail, splits):
    queries, prefix, heads, kv_heads, width, page_size = 137, 503, 8, 2, 128, 64
    block_size = 4
    tokens = queries + prefix
    pages = (tokens + page_size - 1) // page_size
    rng = torch.Generator().manual_seed(71)
    q = torch.randn(1, queries, heads, width, generator=rng, dtype=torch.bfloat16)
    shape = (pages, page_size, kv_heads, width)
    k = torch.randn(shape, generator=rng, dtype=torch.bfloat16)
    v = torch.randn(shape, generator=rng, dtype=torch.bfloat16)

    actual = flash_attn_with_kvcache(
        q.musa(),
        k.musa(),
        v.musa(),
        page_table=torch.arange(pages, device="musa", dtype=torch.int32)[None],
        cache_seqlens=torch.tensor([tokens], device="musa", dtype=torch.int32),
        num_splits=splits,
        pack_gqa=True,
        block_causal_size=block_size,
        block_causal_tail=tail,
    )

    rows = torch.arange(queries)
    last_main_row = queries - tail
    main_end = ((rows // block_size + 1) * block_size).clamp_max(last_main_row)
    visible = torch.where(rows < last_main_row, main_end, queries) + prefix
    mask = torch.arange(tokens)[None, :] < visible[:, None]
    keys = k.flatten(0, 1)[:tokens].float().repeat_interleave(heads // kv_heads, dim=1)
    values = (
        v.flatten(0, 1)[:tokens].float().repeat_interleave(heads // kv_heads, dim=1)
    )
    scores = torch.einsum("qhd,khd->qhk", q[0].float(), keys) * width**-0.5
    probs = scores.masked_fill(~mask[:, None, :], -torch.inf).softmax(-1)
    expected = torch.einsum("qhk,khd->qhd", probs, values)
    torch.testing.assert_close(
        actual[0].cpu().float(), expected, atol=0.015, rtol=0.015
    )
