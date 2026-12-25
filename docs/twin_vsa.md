# TwinVSA on MP31

This experimental forward applies a model-supplied block mask to BF16 self-attention on an MTT S5000. Install MATE from source with its MUSA toolchain and submodules. The first call JIT-compiles the kernel.

```python
import torch
import torch_musa
from mate.twin_vsa import twin_vsa

q, k, v = [torch.randn(2, 192, 128, dtype=torch.bfloat16, device="musa") for _ in range(3)]
sizes = torch.tensor([64, 33, 9], dtype=torch.int32, device="musa")
mask = torch.eye(3, dtype=torch.bool, device="musa").repeat(2, 1, 1)
mask[:, :, 0] = True
out = twin_vsa(q, k, v, mask, sizes)
```

Use contiguous tensors on one device. Q, K and V have shape `[H, 64*N, 128]`, with 1–128 heads and 1–4096 tiles and fewer than 2^31 mask elements. Each `sizes[i]` counts valid leading tokens (0–64) for queries and keys. The boolean `[H, N, N]` mask selects keys per query tile. The scale is fixed at `1/sqrt(128)`. Empty and padded rows return zero. This API supports inference only.

## Dynamic execution

The device rebuilds the plan on every call. Two offset windows score candidate pairs by intersection size. Mutual choices win first, followed by atomic claims. Up to four short query tiles can share a CTA. Each of its four squads computes at most 32 query positions, with a separate route mask and softmax sum for each query. The planner orders jobs by the combined number of wide and narrow KV tiles.

Long rows can be split across 8 or 16 jobs. Each split stores a partial result and log-sum-exp. A separate kernel merges the results. The split threshold depends on the upper decile of the current row lengths. If too many rows meet it, including ties in a uniform dense input, they use regular paired jobs instead. A head outside the fast path's magnitude bounds uses a max-shifted fallback.

Job counts stay on the device. Besides output and packed K, reserve space for up to `H*N*N` int32 KV entries, bitsets, job descriptors and planner scratch. For `L = min(1024, ceil(H*N/10))` split rows, partial BF16 outputs and FP32 log-sum-exp require up to `16*L*64*(128*2+4)` additional bytes. Check workspace capacity before increasing the sequence length.

## Validation

Run on a single MP31 device with the MUSA SDK and TorchMUSA installed. The following workload has four fully connected prefix blocks. Video rows retain the prefix and select 8, 16, 32, 64, 128 or 192 other blocks.

```bash
python -c 'import torch_musa, pytest; raise SystemExit(pytest.main(["-q", "tests/test_twin_vsa.py"]))'
python benchmarks/bench_twin_vsa.py --heads 7 --blocks 516 --prefix-blocks 4 --mixed --warmup 5 --repeat 20 --flush
```

The benchmark alternates two masks and rotates timing order. The default planner and the `pair_rows=False` single-query control both include metadata construction and K preparation. The control also bypasses sorting, splitting and short-query grouping. The measured difference therefore covers the full planner. The optional cache flush touches 512 MiB before each timed call. Logical reuse alone does not establish a reduction in DRAM traffic.
