# MATE Gated Delta Network (GDN) Support Matrix

This document provides a comprehensive overview of the Gated Delta Network
(GDN) features, data types, and execution backends currently supported in
MATE. Use this matrix to verify configuration compatibility for production
deployment and optimization.

## Overview

MATE provides optimized kernels for Gated Delta Networks (GDN). MATE splits
GDN execution into two primary phases:

- Prefill: high-throughput processing of prompt contexts.
- Decode: low-latency generation, including standard single-token streaming
  and multi-token prediction (MTP).

## Decode

### Dispatch Matrix

| `state_layout` | `state.dtype` | `T` | Status | Notes |
| --- | --- | --- | --- | --- |
| `VK` | `bfloat16` | `1` | ✅ Supported | TileLang decode with FP32 accumulation |
| `VK` | `bfloat16` | `> 1` | ✅ Supported | TileLang MTP path, currently K=V=128 |
| `VK` | `float32` | `1` | ✅ Supported | Current active decode path |
| `VK` | `float32` | `> 1` | ✅ Supported | TileLang MTP path, currently K=V=128 |
| `KV` | `float32` | `1` | ❌ Not supported | KV backend is not implemented yet |
| `KV` | anything else | any | ❌ Not supported | Unsupported combination |

### Current MATE Active Path

Current MATE decode support is intentionally narrow:

- API: `mate.gated_delta_rule_decode(...)`
- Supported combinations:
  - `state_layout="VK"`, `state.dtype=float32`, `T=1`
  - `state_layout="VK"`, `state.dtype=bfloat16`, `T=1`
  - `state_layout="VK"`, `state.dtype=float32`, `T>1`, `K=V=128`
  - `state_layout="VK"`, `state.dtype=bfloat16`, `T>1`, `K=V=128`
- Backend: TileLang
- State update: in place

### Current MATE Restrictions

| Item | MATE |
| --- | --- |
| `state_indices` | ✅ Supported on VK decode and VK MTP; negative entries are padding |
| BF16 state backend | ✅ Supported on VK decode and MTP (`K=V=128` for MTP) |
| KV backend | ❌ Not supported |
| MTP (`T > 1`) | ✅ Supported for VK float32/bfloat16 state with K=V=128 |
| `intermediate_states_buffer` | ✅ Supported on VK MTP; dtype must match `state.dtype` |
| `disable_state_update` | ✅ Supported on VK MTP |

### Input Contract on the Active Path

On the currently supported MATE path:

- `q / k / v`: `float16` or `bfloat16`
- `A_log`: `float32`
- `dt_bias`: `float32` or `bfloat16`
- `a / b`: same dtype as `q`
- `state`: `float32` or `bfloat16` for single-token decode and MTP
- `intermediate_states_buffer`: same dtype as `state`
- `output`: optional, supports `float16` / `bfloat16` / `float32`

### Packed State Cache Layouts

Decode and MTP access padded state pools directly when each `[HV, V, K]`
block is contiguous, the block stride is at least `HV * V * K`, and the
view's base address and block stride in bytes are multiples of 16. Other
non-contiguous state layouts retain the contiguous-copy fallback.

For example, a float32 state with shape `[pool_size, 12, 128, 128]` and
strides `(200448, 16384, 128, 1)` can be a view into interleaved
`[conv_i | ssm_i | pad]` pages. The kernels use the actual block stride,
update only selected SSM slots, and leave conv data and padding untouched.
The view's storage offset is already included in its tensor data pointer.
No cache-wide packing or copy-back is needed for this layout.

## Prefill

### Prefill At a Glance

| Area | Status | Notes |
| --- | --- | --- |
| Backend | ✅ Supported | FlashInfer-aligned native MP31 prefill path on MUSA via `mate.gdn_prefill.chunk_gated_delta_rule` |
| Sequence Mode | ✅ Supported | Dense prefill without `cu_seqlens` and varlen prefill with `cu_seqlens` |
| Head Layout | ✅ Supported | `GQA` and `GVA` |
| Dtype (Q/K/V) | ✅ Supported | `fp16`, `bf16` |
| Gate Inputs | ✅ Supported | `g` and `beta` are float32 tensors; defaults to all-ones when omitted |
| Gate Space | ✅ Supported | `is_log_space=True` treats `g` as `log(alpha)`; `is_log_space=False` treats `g` as alpha in `(0, 1]` |
| Initial State | ✅ Supported | Optional `initial_state` with shape `[batch, head_sab, dim_v, dim_k]` (float32 or bfloat16) |
| Final State Output | ✅ Supported | `output_final_state=True` returns `(output, final_state)` |
| Output Heads | ✅ Supported | `head_o = max(num_q_heads, num_v_heads)` |
| QK L2 Norm Option | ✅ Supported | `use_qk_l2norm_in_kernel=True` normalizes Q and K in place with a standalone TileLang kernel before KKT/prefill |
| Strided Q/K/V | ✅ Supported | Split-QKV views are supported when the last dimension is contiguous (`stride(-1) == 1`) |
| Strided State | ✅ MP31 | `initial_state` and `output_state` retain their own strides, including padded conv/SSM cache pages |
| State Pool Mapping | ✅ MP31 | Optional `state_indices` selects input/output pool slots; `has_initial_state` controls initialization per sequence |

### Prefill Shape Rules

`H_qk` is the number of Q/K heads, `H_v` is the number of value/output heads,
and `D` is the current Q/K/V head dimension.

| Input or output | Dense | Varlen |
| --- | --- | --- |
| `q`, `k` | `[B, T, H_qk, D]` | `[S, H_qk, D]` or `[1, S, H_qk, D]` |
| `v` | `[B, T, H_v, D]` | `[S, H_v, D]` or `[1, S, H_v, D]` |
| `g`, `beta` | `[B, T, H_v]` | `[S, H_v]` or `[1, S, H_v]` |
| `cu_seqlens` | `None` | Cumulative sequence lengths with shape `[B + 1]` |
| Output | `[B, T, H_v, D]` | `[S, H_v, D]` or `[1, S, H_v, D]`, matching the input rank |

For both modes:

- Q, K, and V must have the same token count and Q and K must have the same
  head dimension.
- `GQA` requires `num_v_heads == num_k_heads` and
  `num_q_heads % num_k_heads == 0`. `GVA` requires
  `num_q_heads == num_k_heads` and `num_v_heads % num_q_heads == 0`.
- `chunk_size` must be exactly `64` on the current native path.
- Q, K, and V may be non-contiguous split views, but each must satisfy
  `stride(-1) == 1`.
- If `use_qk_l2norm_in_kernel=True`, Q and K are modified in place before the
  KKT solve and fused prefill launch.
- No decay (`g=0` in log space, or `g=1` in alpha space) remains causal:
  a token cannot attend to future tokens with an equal gate prefix.
- Inputs with zero tokens return an empty output without launching the
  normalization, KKT, or fused prefill kernels. When requested, the final
  state equals `initial_state`, or is zero when no initial state is supplied;
  a preallocated `output_state` is populated in place.
- Initial and final state views may have different strides and nonzero storage
  offsets. State is read/written directly without packing; output state must
  not overlap itself. Without `state_indices`, states are indexed by sequence
  number. With indices, their first dimension is the pool size and may differ
  from the sequence count.
- Contiguous initial and final states retain the dense-state kernel path.
- Packed pools with dense state blocks specialize the inner strides and bind
  only their independent page strides dynamically.

### Prefill state dtype and checkpoints

Initial and output states support float32 and bfloat16 and must have the same
dtype when both are supplied. An allocated final state inherits the initial
state dtype, defaulting to float32 when neither state is supplied.

Set `checkpoint_every_n_tokens` to a positive multiple of 64 to return
`(output, final_state, checkpoints)`. The default of zero returns the usual
`(output, final_state)`. Checkpoints have the query dtype and VK layout. Each
sequence contributes its state before tokens 0, N, 2N, and so on in sequence
order. With variable lengths, only the first `sum(ceil(seq_len / N))` rows of
the allocated checkpoint pool contain valid entries.

### Direct State Pool Prefill

`state_indices` is an optional int32/int64 tensor of shape `[B]`, where
`B = len(cu_seqlens) - 1` for varlen inputs. It maps sequence order to the same
slot number in the input and output pools. The pools may have different sizes,
strides, and storage offsets; every nonnegative index must be in bounds of each
pool accessed. Active output slots must be unique. Exact in-place use of the same
pool is supported; partially overlapping input/output views are rejected.

`has_initial_state` is an optional bool tensor of shape `[B]`. False initializes
that sequence to zero in the kernel without reading or clearing the input slot,
but still writes its final state. It requires an `initial_state` tensor. Both
metadata tensors may be strided views. None preserves the previous identity
mapping and all-initial/all-zero behavior.

```python
output, final_pool = mate.gdn_prefill.chunk_gated_delta_rule(
    q=q, k=k, v=v, g=g, beta=beta,
    initial_state=ssm_pool,
    output_state=ssm_pool,
    output_final_state=True,
    cu_seqlens=prefill_query_start_loc,
    state_indices=prefill_state_indices,
    has_initial_state=prefill_has_initial_state,
)
assert final_pool is ssm_pool
```

Indexed final-state output requires an explicit `output_state` pool, avoiding an
implicit pool-sized allocation. The returned state is that whole pool, not a
gathered batch of states. With `output_final_state=False`, the input pool remains
read-only and no output pool is required. Empty sequences pass through their
selected initial state, or write zero if they have no history.

Negative indices are padding and never touch either pool. Slot zero is valid,
matching the decode API; an integration whose null slot is zero must translate it
to a negative index. These inputs remove the need for caller-side SSM gather,
temporary-state zeroing, and final-state scatter only when the caller actually
passes the pools directly. They do not remove cache-manager migrations or
implement speculative rollback/block-table semantics.

Partially overlapping `initial_state` / `output_state` views are rejected at the
entry; exact in-place reuse of one view stays supported. Non-negative indices are
trusted to be in bounds, because validating them would read device memory and
break graph capture. Set `MATE_GDN_DEBUG_STATE_VALIDATION=1` to enable a
host-side bound check for debugging; it synchronizes, so keep it off in
production and outside captured regions.

### Minimal Dense Prefill Example

Dense prefill uses 4D Q/K/V tensors and does not provide `cu_seqlens`:

```python
import torch
import mate

batch_size, num_tokens = 2, 128
num_qk_heads, num_v_heads, head_dim = 2, 2, 128

q = torch.randn(
    batch_size,
    num_tokens,
    num_qk_heads,
    head_dim,
    device="musa",
    dtype=torch.float16,
)
k = torch.randn_like(q)
v = torch.randn(
    batch_size,
    num_tokens,
    num_v_heads,
    head_dim,
    device="musa",
    dtype=torch.float16,
)

# g is log(alpha) because is_log_space defaults to True.
g = torch.zeros(
    batch_size, num_tokens, num_v_heads, device="musa", dtype=torch.float32
)
beta = torch.ones_like(g)

output, final_state = mate.gdn_prefill.chunk_gated_delta_rule(
    q=q,
    k=k,
    v=v,
    g=g,
    beta=beta,
    cu_seqlens=None,
    output_final_state=True,
)

assert output.shape == (batch_size, num_tokens, num_v_heads, head_dim)
assert final_state.shape == (
    batch_size,
    num_v_heads,
    head_dim,
    head_dim,
)
```

### Current Kernel Constraints

| Item | Status | Notes |
| --- | --- | --- |
| `dim_k` range | ✅ Required | Native MP31 kernel currently supports `dim_k <= 128` |
| `dim_v` range | ✅ Required | Native MP31 kernel currently supports `dim_v <= 128` |
| `chunk_size` | ✅ Required | Current native path is fixed to `chunk_size == 64` to match the FlashInfer-style variant chain |
| Device | ✅ Required | MUSA on MP31 |

### Not Supported Yet (Prefill)

| Feature | Status | Notes |
| --- | --- | --- |
| Non-GQA/GVA head mapping | ❌ Not supported | Only the two grouped layouts above are accepted |

### Notes

- Public API entry: `mate.gdn_prefill.chunk_gated_delta_rule`.
- `use_qk_l2norm_in_kernel=True` is an in-place operation on the input Q and K tensors. Pass cloned tensors if the original unnormalized values are still needed after the call.
- Strided support is intended for fused/split QKV layouts such as a single physical `[tokens, qkv_dim]` allocation split into Q, K, and V views. Arbitrary layouts with a non-contiguous last dimension are not supported.
