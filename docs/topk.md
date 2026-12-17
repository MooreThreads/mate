# TopK selection

`mate.topk` selects scores along the last dimension on MUSA devices. It does
not compute query/key scores or transform selected positions through a page
table. The execution architecture is detected automatically from the input
tensor's device; callers do not pass a compute-capability override.

## Dense indexer selection

```python
import torch
import mate

scores = torch.randn(32, 131072, device="musa", dtype=torch.float32)
ids = mate.topk(scores, 2048, output="indices", override_backend="musa")
values, ids = mate.topk(scores, 2048, sorted=True)

# Each flattened row may have a different visible prefix (causal/ragged input).
lengths = torch.arange(32, device="musa", dtype=torch.int32) * 4096
ids = mate.topk(scores, 2048, lengths=lengths, output="indices")
```

The indexer backend accepts precomputed fp32/bf16/fp16 scores, `1 <= k <= 2048`
and `k <= scores.shape[-1]`. Leading dimensions are flattened into independent
rows. Values are fp32 and indices are int32 positions within the original input
row. Non-contiguous input is copied; supplied outputs must be contiguous and
have shape `input.shape[:-1] + (k,)` and the required dtype/device.

Optional `lengths` is a contiguous (or copied to contiguous) int32 device tensor
with one entry per flattened row. The caller must supply valid prefix lengths
in `[0, cols]`; metadata is not copied to the host to inspect its contents. The
kernel defensively clamps invalid lengths to that range but this does not
replace correct caller metadata. If fewer than `k` positions are visible, the
remaining outputs are `indices=-1`, `values=-inf`. A real visible `-inf` ranks
before padding.

Selection is exact for non-NaN scores. Equal scores choose smaller column ids;
`-0.0` and `+0.0` compare equal. Unsorted output has no promised ordering;
`sorted=True` orders by descending score then ascending column. NaN ordering is
undefined, consistently with the router backend. `correction_bias` and
`renormalize` currently belong to MoE routing and are explicitly rejected by the
indexer backend. Sorted and native BF16 values-only calls allocate temporary
selected indices.

## Backend and internal algorithms

`override_backend=None`, `"auto"`, or `"musa"` selects the MUSA implementation.
The implementation chooses its internal algorithm using shape, dtype, target,
and requested features:

- Router: at most 1024 columns and `k <= 32`, including correction bias and
  weight normalization. Selection, optional sorting and normalization execute
  in one kernel. Bias changes selection and ordering; weights remain unbiased.
- Indexer: long-row/large-K selection, with optional per-row prefix lengths.
  Its internal algorithms include exact radix, BF16 short/persistent/parallel
  selectors, and FP32 single-pass selection.

Bias and normalization requests require router-compatible shapes and no
lengths. Other requests use the measured router/indexer selection policy.
The default router threshold is 1024 rows, with tuned thresholds for FP32 and
BF16 on MP31. `router` and `indexer` are internal algorithm names and cannot
be passed to `override_backend`.

Build configuration, caching and launch helpers live under
`mate/topk_kernels/`. DeepSelect's adapter owns its compatibility build
and output semantics while calling the shared indexer implementation.

## Reference and implementation choices

The algorithmic reference is
[LiteTopK (arXiv:2607.11976)](https://arxiv.org/abs/2607.11976); the engineering
reference is the independent candidate selector in
[SGLang PR #47469](https://github.com/sgl-project/sglang/pull/47469), pinned to
[1ee2d8c](https://github.com/sgl-project/sglang/tree/1ee2d8c12265bffb5cabdb1acb4d3652b4bb752d/python/sglang/kernels/jit/csrc/dsa/litetopk_prefill).
This is **not** a port of its fused FP8/FP4 scoring, sampled threshold predictor
or SM100 PTX pipeline.

On native MP31 builds, BF16 requests with `cols <= 4096` and `k <= 1024`
use one register-cached CTA per row. The exact score cutoff is found by two
byte histograms; a partial cutoff-score tie bucket is resolved by inverse
column-byte histograms, preserving earliest-column ties. Histogram populations
are snapshotted by every warp before shared storage is reused. Raw short rows
may use padded row strides; ordinary Op normalization still handles other
layouts. Values remain FP32, and sorted requests retain the winner-only sort.

Ordinary Topk and the DeepSelect adapter share the MP31 BF16 short,
cooperative persistent and parallel histogram selectors, plus their partition
and workspace sizing policy. Their output contracts remain distinct: ordinary
Topk returns FP32 values and input column ids, while the adapter retains its
prefix-copy, offset, fill and NaN sentinel behavior.

The ordinary indexer selects the shared path for up to 8 rows with more than
4096 columns, or up to 128 rows with at least 16384 columns and `k <= 1024`:

- Up to 16384 columns and `k <= 1024`: one register-cached selection kernel.
- Wider aligned contiguous rows without lengths, up to 8 rows: one cooperative
  persistent selection kernel plus a workspace memset. Actual residency is
  checked before launch; unsupported residency falls back to the exact row
  selector. Oversized register tiles use the parallel path.
- Other shapes in the shared region: five parallel histogram/reduction/emission
  kernels. FP32 values are emitted alongside indices without a separate gather.
- `sorted=True` adds one kernel that sorts only the selected K entries.

Outputs and per-call scratch are allocated in Python. Scratch is not shared
across invocations or streams. The native FFI entry also accepts preallocated
scratch and is tested under graph replay. The tested torch_musa 2.7.1 allocator
cannot allocate inside capture (even a standalone `torch.empty` fails), so
allocation-free FFI graph coverage does not imply that the allocating public
API supports capture on that stack.

Outside this region, the previous policies remain: BF16 sample/filter/exact
selection for at most 32 or at least 1024 rows, `cols >= 16384`, `k <= 1024`
(up to 65535 rows); an aligned TME selector for other eligible batches up to
512 rows; otherwise the general exact selector. The sampled path uses a
1024-position sample and an 8192-entry candidate workspace. Underflow or
overflow invokes the full exact selector; candidates are never truncated.

The transaction protocol was adapted from
[DeepSelect](https://github.com/deepseek-ai/DeepSelect); its
[MIT notice](../include/mate/topk/topk_indexer_bf16_tme.muh) is retained inline.
All paths preserve earliest-column ties and signed-zero equivalence, and none
silently truncates candidates. `sorted=True` still uses the winner-only epilogue.

For the general coarse path, one CTA per row first builds a 1024-bin monotone
value-range histogram. Bins
above the cutoff contain guaranteed winners and are emitted directly. Only the
boundary bin is staged in shared memory and exact-ordered by the composite
score/column key (up to 2048 candidates). A larger boundary bin is never
truncated: uniform exact ties use the known cutoff and an earliest-column
quota; otherwise the original exact radix selector is used. Degenerate or
unsafe floating-point normalization also falls back to exact selection.
Uniform rows directly select the first K columns. These fallback paths preserve
exactness without assuming a particular score distribution.

Sampled-threshold underflow never produces a partial result: it triggers exact
fallback. There is no silent candidate-slab truncation or 256-entry cutoff-bin
limit. `sorted=True` adds an optional bitonic epilogue over
only the K selected winners, not the entire context row. The common JIT
infrastructure supplies native architecture flags and separate caches.

Unlike upstream's compact slab API, this interface returns dense input-column
positions. Arbitrary candidate-id remapping, output offsets and KV page-table
conversion are not implemented here. Precompacted candidate score buffers may
be passed as dense rows with `lengths` denoting valid counts, but returned ids
still refer to their input slots.

For performance, measure only selection against precomputed-score baselines;
do not compare this standalone timing to fused indexer-plus-topk timings.
Run `python benchmarks/bench_topk_indexer.py --help` for the standalone benchmark.

## FP32 single-pass indexer algorithm

The MUSA indexer can use the muDNN-derived single-pass threshold selector on
FP32 rows. Two 8-bit radix digits over a `1/wdiv` window produce a threshold, one
threshold scan appends candidates, the surviving set is compacted exactly, and the
winners are emitted. Short-batch long-row shapes additionally cut each row into
chunks scanned in parallel and merged afterwards.

It is selected automatically for `input.dtype == torch.float32`,
`cols >= 65536`, `rows > 2` and `k <= 1024`; outside those limits the extra merge
launch costs more than it saves and the indexer stays faster
(`B8 x 32768, K512`: 0.0569 ms against 0.0519 ms). A per-row `lengths` tensor is
supported: each chunk derives its own valid length from the owning row's prefix.
A `sorted=True` request forces the whole-row path, because the merge kernel does
not order its output.

The kernel is muDNN's `topk_singlepass.mu`, kept verbatim except for
`__SYNCTHREADS_LM` -> `__syncthreads()`. Two upstream contracts are load-bearing
and documented in `csrc/topk_singlepass.mu`: `MAXK` must stay at twice the largest
served `k`, and the open-filter threshold must be a NaN, never `0.0f`.
