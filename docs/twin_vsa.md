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

Use contiguous tensors on one device. Q, K and V have shape `[H, 64*N, 128]`, with 1–128 heads and 1–4096 tiles. Each `sizes[i]` counts valid leading tokens (0–64) for queries and keys. The boolean `[H, N, N]` mask selects keys per query tile. The scale is fixed at `1/sqrt(128)`. Empty and padded rows return zero. This API supports inference only.

The device rebuilds the plan on each call. Two offset windows score pairs by intersection size. Mutual choices win first, then atomic claims match remaining candidates. Four squads share K and V for the union while keeping separate row masks and softmax sums. A head that exceeds the fast path's magnitude bounds takes a max-shifted fallback.

A fixed launch grid avoids reading job counts on the host. In addition to packed K and output, each call allocates `4 * H * (N * (11 + ceil(N/32) + N) + 1)` bytes of temporary storage. Check this quadratic cost before running large shapes.

Run `pytest -q tests/test_twin_vsa.py` on MP31. For a synthetic ablation run `python benchmarks/bench_twin_vsa.py --blocks 512 --topk 64`. Both variants rebuild metadata. Disabling pairing uses one Q tile per active CTA. Compare the costs including planning and check device memory counters before attributing a difference to bandwidth.
