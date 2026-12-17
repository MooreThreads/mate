# DeepSelect-compatible MATE wrapper

This is a replacement `deep_select.topk` package backed by MATE's exact
standalone indexer TopK. It never imports or loads the upstream extension.

The complete upstream call signature is retained: `end` prefix lengths,
`indices_type`, `sorted`/`sorted_index`, caller output buffers, offsets, fill
values, value suppression, and NaN controls. `begin` and `hint` remain
explicitly unsupported. NaNs are checked on-device. For rows with
`end > topk`, `abort_when_nan_found=True` uses the native FP32 device
assertion or `torch._assert_async` on the generic path. With `abort_when_nan_found=False`, an affected row's
first output index is set to upstream sentinel `0x3F3F3F3F`; callers should
check that sentinel. Rows with `end <= topk` use direct prefix-copy semantics
and are exempt from the upstream NaN check.

`topk` is supported through 2048 (MATE indexer limit); larger requests are
rejected explicitly. Values and indices accept upstream-style padded row
strides when columns are contiguous and rows do not overlap. `sorted_index`
reorders values together with indices and places padded entries last. For
`end <= topk`, rows use direct prefix copy semantics, preserving valid NaNs
while filling only the suffix.

## Native hot subset

On MP31, BF16/int32 indices-only, unsorted calls with
`abort_when_nan_found=False` use MATE's native path:

- Up to 16384 columns and `topk <= 1024`: one register-cached selector fuses
  valid-prefix NaN detection, fill, offsets and selection.
- Wider contiguous, aligned rows with batch size 1–8 and no lengths/offsets:
  a cooperative persistent selector caches keys in registers, performs both radix
  levels and emits exact indices. Partitions that exceed its register tile use
  the parallel fallback. Its per-call workspace is initialized on the current stream;
  runtime occupancy checks bound the resident grid. The persistent algorithm
  adapts the MIT-licensed MooreThreads/DeepSelect implementation and adds
  deterministic smaller-column ties, signed-zero equality and workspace safety.
- Contiguous, aligned 65536-column rows with batch size 9–12 can also
  use the cooperative selector.
- Contiguous, aligned rows with at least 512 rows, 16384–1048576 columns
  in multiples of 4096, and `topk=512` use a sampled cutoff. The bounded
  candidate set is selected exactly. Rows with too few candidates or
  candidates beyond the shared-memory capacity use a full-row selector.
- Contiguous, aligned rows with batch size 1–12, 524288–1048576 columns
  in multiples of 256, and `topk=512` can sample a cutoff and gather
  candidates in parallel. The merge preserves exact scores and stable ties.
- Other supported native shapes, including unaligned or padded rows and
  per-row lengths/offsets: five parallel histogram/reduction/output kernels.
  This also provides the fallback when cooperative launch is unavailable.

The ordinary `mate.topk` indexer reuses the BF16 short, persistent and
parallel selectors and their partition and workspace policy. It can emit FP32
values during selection and adds a selected-K sort when requested.
Router workloads use a separate warp-per-row kernel through the same Topk API,
with bias, sorting and weight normalization fused.

These paths avoid a full-size normalization buffer and separate epilogue.
They retain deterministic smaller-column selection for equal values, including
`+0.0` and `-0.0`. The supplied int32 output must be contiguous; other output
layouts use the generic bridge. Workspace allocation and initialization are
included in API timings.

Eligible contiguous FP32 calls with sorted values, no prefix lengths or
offsets, and `topk <= 1024` use the native selector. Small batches at
`topk=512` use parallel candidate collection and a register-based bitonic sort.
NaNs rank first, so the epilogue checks the first selected value in each
row. It also writes int64 indices when requested. Other layouts and feature
combinations use the generic wrapper.

When `topk > input.shape[-1]`, the wrapper allocates initialized finite
padding and never reads input storage beyond the logical width. End ranges are
a caller contract and are passed as device tensors without host synchronization.
