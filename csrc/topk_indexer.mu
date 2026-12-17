// Standalone exact TopK for precomputed indexer scores.
// Candidate-selection reference: SGLang PR #47469. This implementation does not
// fuse score generation, sample a lossy threshold, or truncate a cutoff bin.
#include <musa.h>
#include <musa_runtime.h>
#include <mutlass/numeric_types.h>
#if defined(MATE_INDEXER_TME_MP31)
#include <mute/arch/copy_mp31_tme.hpp>
#include <mutlass/arch/barrier.hpp>
#endif

#include <cmath>
#include <cstdint>
#include <limits>
#include <type_traits>

#include "mate/topk/topk_indexer.hpp"
#include "mate/topk/topk_indexer_decode.muh"

namespace {
constexpr int      kThreads = 256;
constexpr int      kWarp    = 32;
constexpr int      kWarps   = kThreads / kWarp;
constexpr unsigned kMask    = 0xffffffffu;

__device__ __forceinline__ uint32_t ordered(float value) {
  uint32_t bits = __float_as_uint(value);
  bits          = bits == 0x80000000u ? 0u : bits;
  return bits ^ ((bits & 0x80000000u) ? 0xffffffffu : 0x80000000u);
}

// Inclusive block sum of a general integer. All threads must participate.
// The closing barrier prevents a subsequent invocation from overwriting the
// scratch before every warp has read its preceding warp totals.
__device__ __forceinline__ int block_scan(int value, int* scratch, int& total) {
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x / kWarp;
  int       sum  = value;
#pragma unroll
  for (int offset = 1; offset < kWarp; offset <<= 1) {
    int other = __shfl_up_sync(kMask, sum, offset);
    if (lane >= offset) sum += other;
  }
  if (lane == 31) scratch[warp] = sum;
  __syncthreads();
  int prior = 0;
  total     = 0;
#pragma unroll
  for (int w = 0; w < kWarps; ++w) {
    const int count = scratch[w];
    if (w < warp) prior += count;
    total += count;
  }
  __syncthreads();
  return prior + sum;
}

template <typename T>
__device__ __forceinline__ void select_exact(const T* __restrict__ input,
                                             const int32_t* __restrict__ lengths,
                                             float* __restrict__ values,
                                             int32_t* __restrict__ indices,
                                             int64_t  cols,
                                             int      k,
                                             bool     known_cutoff = false,
                                             uint32_t known_key    = 0,
                                             int      known_quota  = 0) {
  __shared__ int      histogram[256];
  __shared__ int      scratch[kWarps];
  __shared__ uint32_t prefix;
  __shared__ int      needed, resolved, exact_bin;
  const int           tid  = threadIdx.x;
  const int64_t       row  = blockIdx.x;
  const int64_t       base = row * cols;
  // The public contract requires valid lengths. Clamping is defensive against
  // device-side metadata errors and ensures no out-of-bounds memory access.
  const int64_t raw_length = lengths ? static_cast<int64_t>(lengths[row]) : cols;
  const int64_t length     = raw_length < 0 ? 0 : (raw_length > cols ? cols : raw_length);
  for (int slot = tid; slot < k; slot += kThreads) {
    if (values) values[row * k + slot] = -INFINITY;
    if (indices) indices[row * k + slot] = -1;
  }
  if (tid == 0) {
    prefix    = known_cutoff ? known_key : 0;
    needed    = known_cutoff ? known_quota : k;
    resolved  = known_cutoff ? 32 : 0;
    exact_bin = 0;
  }
  __syncthreads();

  if (length <= k) {
    for (int col = tid; col < length; col += kThreads) {
      if (values) values[row * k + col] = static_cast<float>(input[base + col]);
      if (indices) indices[row * k + col] = col;
    }
    return;
  }

  // Resolve the k-th largest ordered score, or an exact-prefix bucket that
  // already contains exactly the remaining winners. No candidate storage cap.
  for (int pass = 0; pass < (known_cutoff ? 0 : 4); ++pass) {
    histogram[tid] = 0;
    __syncthreads();
    const int      shift    = 24 - pass * 8;
    const uint32_t previous = prefix;
    for (int64_t col = tid; col < length; col += kThreads) {
      const uint32_t key    = ordered(static_cast<float>(input[base + col]));
      bool           active = pass == 0;
      if (pass != 0) active = (key >> (shift + 8)) == previous;
      if (active) atomicAdd(&histogram[(key >> shift) & 255u], 1);
    }
    __syncthreads();
    const int count = histogram[255 - tid];
    int       total;
    const int cumulative = block_scan(count, scratch, total);
    const int target     = needed;
    __syncthreads();
    if (cumulative >= target && cumulative - count < target) {
      prefix    = (previous << 8) | static_cast<uint32_t>(255 - tid);
      needed    = target - (cumulative - count);
      resolved  = (pass + 1) * 8;
      exact_bin = count == needed;
    }
    __syncthreads();
    if (exact_bin) break;
  }

  const int      drop         = 32 - resolved;
  const uint32_t cutoff       = prefix;
  const int      equal_budget = needed;
  // Each warp owns a consecutive 32-aligned interval. Exchange counts once,
  // then stream/compact with warp ballots only, not CTA barriers per tile.
  const int     lane        = tid & 31;
  const int     warp        = tid / kWarp;
  const int64_t chunk       = ((length + kThreads - 1) / kThreads) * kWarp;
  const int64_t begin       = warp * chunk;
  const int64_t stop        = begin + chunk < length ? begin + chunk : length;
  int           local_above = 0, local_equal = 0;
  for (int64_t col = begin + lane; col < stop; col += kWarp) {
    const uint32_t key_prefix = ordered(static_cast<float>(input[base + col])) >> drop;
    local_above += key_prefix > cutoff;
    local_equal += key_prefix == cutoff;
  }
#pragma unroll
  for (int offset = 16; offset; offset >>= 1) {
    local_above += __shfl_down_sync(kMask, local_above, offset);
    local_equal += __shfl_down_sync(kMask, local_equal, offset);
  }
  if (lane == 0) {
    histogram[warp]          = local_above;
    histogram[kWarps + warp] = local_equal;
  }
  __syncthreads();
  int equal_before = 0, output_begin = 0;
#pragma unroll
  for (int w = 0; w < kWarps; ++w) {
    if (w < warp) {
      const int count  = histogram[kWarps + w];
      const int budget = equal_budget > equal_before ? equal_budget - equal_before : 0;
      output_begin += histogram[w] + (count < budget ? count : budget);
      equal_before += count;
    }
  }
  const int      quota         = equal_budget > equal_before ? equal_budget - equal_before : 0;
  const unsigned lower_lanes   = (1u << lane) - 1u;
  int            emitted_local = 0, equal_seen_local = 0;
  for (int64_t tile = begin; tile < stop; tile += kWarp) {
    const int64_t  col        = tile + lane;
    const bool     valid      = col < stop;
    const float    score      = valid ? static_cast<float>(input[base + col]) : -INFINITY;
    const uint32_t key_prefix = ordered(score) >> drop;
    const bool     equal      = valid && key_prefix == cutoff;
    const unsigned ties       = __ballot_sync(kMask, equal);
    const int      rank_equal = __popc(ties & lower_lanes);
    const bool     selected   = valid && (key_prefix > cutoff || (equal && equal_seen_local + rank_equal < quota));
    const unsigned winners    = __ballot_sync(kMask, selected);
    const int      slot       = output_begin + emitted_local + __popc(winners & lower_lanes);
    if (selected && slot < k) {
      if (values) values[row * k + slot] = score;
      if (indices) indices[row * k + slot] = static_cast<int32_t>(col);
    }
    emitted_local += __popc(winners);
    const int next_equal = equal_seen_local + __popc(ties);
    equal_seen_local     = next_equal < quota ? next_equal : quota;
  }
}

// Monotone coarse mapping. Endpoint comparisons handle +/-infinity and keep
// normalization inside a finite, scaled range; exact order is resolved later.
__device__ __forceinline__ int coarse_bin(
    float value, float lo, float hi, float inverse_magnitude, float scaled_lo, float scale) {
  if (value <= lo) return 0;
  if (value >= hi) return 1023;
  const float coordinate = (value * inverse_magnitude - scaled_lo) * scale;
  const int   bin        = static_cast<int>(coordinate);
  return bin < 0 ? 0 : (bin > 1023 ? 1023 : bin);
}

__device__ __forceinline__ float from_ordered(uint32_t key) {
  return __uint_as_float(key ^ ((key & 0x80000000u) ? 0x80000000u : 0xffffffffu));
}

template <typename T>
__global__ void select_indexer(const T* __restrict__ input,
                               const int32_t* __restrict__ lengths,
                               float* __restrict__ values,
                               int32_t* __restrict__ indices,
                               int64_t cols,
                               int     k) {
  constexpr int       kCoarseBins = 1024;
  constexpr int       kPivotCap   = 2048;
  __shared__ int      hist[kCoarseBins];
  __shared__ int      scratch[kWarps];
  __shared__ uint32_t reductions[4][kWarps];
  __shared__ uint64_t pivot_keys[kPivotCap];
  __shared__ uint32_t all_min, all_max, pivot_min, pivot_max;
  __shared__ float    lo, hi, inverse_magnitude, scaled_lo, scale;
  __shared__ int      usable, pivot_bin, pivot_count, above_count, remaining;
  __shared__ int      above_written, pivot_written;
  const int           tid = threadIdx.x, lane = tid & 31, warp = tid / kWarp;
  const int64_t       row = blockIdx.x, base = row * cols;
  const int64_t       raw_length = lengths ? static_cast<int64_t>(lengths[row]) : cols;
  const int64_t       length     = raw_length < 0 ? 0 : (raw_length > cols ? cols : raw_length);
  if (length <= k) {
    select_exact(input, lengths, values, indices, cols, k);
    return;
  }

  uint32_t local_min = 0xffffffffu, local_max = 0u;
  uint32_t finite_min = 0xffffffffu, finite_max = 0u;
  for (int64_t col = tid; col < length; col += kThreads) {
    const float    value = static_cast<float>(input[base + col]);
    const uint32_t key   = ordered(value);
    local_min            = key < local_min ? key : local_min;
    local_max            = key > local_max ? key : local_max;
    if ((__float_as_uint(value) & 0x7f800000u) != 0x7f800000u) {
      finite_min = key < finite_min ? key : finite_min;
      finite_max = key > finite_max ? key : finite_max;
    }
  }
#pragma unroll
  for (int offset = 16; offset; offset >>= 1) {
    uint32_t other = __shfl_down_sync(kMask, local_min, offset);
    local_min      = other < local_min ? other : local_min;
    other          = __shfl_down_sync(kMask, local_max, offset);
    local_max      = other > local_max ? other : local_max;
    other          = __shfl_down_sync(kMask, finite_min, offset);
    finite_min     = other < finite_min ? other : finite_min;
    other          = __shfl_down_sync(kMask, finite_max, offset);
    finite_max     = other > finite_max ? other : finite_max;
  }
  if (lane == 0) {
    reductions[0][warp] = local_min;
    reductions[1][warp] = local_max;
    reductions[2][warp] = finite_min;
    reductions[3][warp] = finite_max;
  }
  __syncthreads();
  if (tid == 0) {
    all_min           = 0xffffffffu;
    all_max           = 0u;
    uint32_t fmin_key = 0xffffffffu, fmax_key = 0u;
    for (int w = 0; w < kWarps; ++w) {
      all_min  = reductions[0][w] < all_min ? reductions[0][w] : all_min;
      all_max  = reductions[1][w] > all_max ? reductions[1][w] : all_max;
      fmin_key = reductions[2][w] < fmin_key ? reductions[2][w] : fmin_key;
      fmax_key = reductions[3][w] > fmax_key ? reductions[3][w] : fmax_key;
    }
    usable = 0;
    if (fmin_key < fmax_key) {
      lo                    = from_ordered(fmin_key);
      hi                    = from_ordered(fmax_key);
      const float magnitude = fmaxf(fabsf(lo), fabsf(hi));
      inverse_magnitude     = __frcp_rn(magnitude);
      scaled_lo             = lo * inverse_magnitude;
      const float range     = hi * inverse_magnitude - scaled_lo;
      scale                 = 1023.0f * __frcp_rn(range);
      usable                = inverse_magnitude > 0.0f && range > 0.0f && scale > 0.0f &&
               ((__float_as_uint(inverse_magnitude) & 0x7f800000u) != 0x7f800000u) &&
               ((__float_as_uint(scale) & 0x7f800000u) != 0x7f800000u);
    }
  }
  __syncthreads();
  if (all_min == all_max) {
    // Uniform scores, including signed zeros and infinities: first K columns.
    for (int slot = tid; slot < k; slot += kThreads) {
      if (values) values[row * k + slot] = static_cast<float>(input[base + slot]);
      if (indices) indices[row * k + slot] = slot;
    }
    return;
  }
  if (!usable) {
    select_exact(input, lengths, values, indices, cols, k);
    return;
  }

  for (int b = tid; b < kCoarseBins; b += kThreads) hist[b] = 0;
  __syncthreads();
  for (int64_t col = tid; col < length; col += kThreads) {
    const int bin = coarse_bin(static_cast<float>(input[base + col]), lo, hi, inverse_magnitude, scaled_lo, scale);
    atomicAdd(&hist[bin], 1);
  }
  __syncthreads();
  int local_count = 0;
#pragma unroll
  for (int j = 0; j < 4; ++j) local_count += hist[1023 - tid * 4 - j];
  int       total;
  const int cumulative = block_scan(local_count, scratch, total);
  if (cumulative >= k && cumulative - local_count < k) {
    int acc = cumulative - local_count;
    for (int j = 0; j < 4; ++j) {
      const int b = 1023 - tid * 4 - j, count = hist[b];
      if (acc + count >= k) {
        pivot_bin   = b;
        pivot_count = count;
        above_count = acc;
        remaining   = k - acc;
        break;
      }
      acc += count;
    }
  }
  __syncthreads();
  if (pivot_count > kPivotCap) {
    // A large pivot is NOT truncated. Detect an arbitrarily large exact tie
    // first; otherwise retain the full-row exact selector as a safe fallback.
    uint32_t pmin = 0xffffffffu, pmax = 0u;
    for (int64_t col = tid; col < length; col += kThreads) {
      const float v = static_cast<float>(input[base + col]);
      if (coarse_bin(v, lo, hi, inverse_magnitude, scaled_lo, scale) == pivot_bin) {
        const uint32_t key = ordered(v);
        pmin               = key < pmin ? key : pmin;
        pmax               = key > pmax ? key : pmax;
      }
    }
#pragma unroll
    for (int offset = 16; offset; offset >>= 1) {
      const uint32_t mn = __shfl_down_sync(kMask, pmin, offset);
      const uint32_t mx = __shfl_down_sync(kMask, pmax, offset);
      pmin              = mn < pmin ? mn : pmin;
      pmax              = mx > pmax ? mx : pmax;
    }
    if (lane == 0) {
      reductions[0][warp] = pmin;
      reductions[1][warp] = pmax;
    }
    __syncthreads();
    if (tid == 0) {
      pivot_min = 0xffffffffu;
      pivot_max = 0u;
      for (int w = 0; w < kWarps; ++w) {
        pivot_min = reductions[0][w] < pivot_min ? reductions[0][w] : pivot_min;
        pivot_max = reductions[1][w] > pivot_max ? reductions[1][w] : pivot_max;
      }
    }
    __syncthreads();
    select_exact(input, lengths, values, indices, cols, k, pivot_min == pivot_max, pivot_min, remaining);
    return;
  }

  if (tid == 0) {
    above_written = 0;
    pivot_written = 0;
  }
  for (int i = tid; i < kPivotCap; i += kThreads) pivot_keys[i] = 0ull;
  __syncthreads();
  const unsigned lower_lanes = (1u << lane) - 1u;
  for (int64_t tile = warp * kWarp; tile < length; tile += kThreads) {
    const int64_t  col    = tile + lane;
    const bool     valid  = col < length;
    const float    v      = valid ? static_cast<float>(input[base + col]) : -INFINITY;
    const int      bin    = coarse_bin(v, lo, hi, inverse_magnitude, scaled_lo, scale);
    const unsigned higher = __ballot_sync(kMask, valid && bin > pivot_bin);
    if (higher) {
      int start = 0;
      if (lane == 0) start = atomicAdd(&above_written, __popc(higher));
      start = __shfl_sync(kMask, start, 0);
      if (valid && bin > pivot_bin) {
        const int slot = start + __popc(higher & lower_lanes);
        if (values) values[row * k + slot] = v;
        if (indices) indices[row * k + slot] = static_cast<int32_t>(col);
      }
    }
    const unsigned boundary = __ballot_sync(kMask, valid && bin == pivot_bin);
    if (boundary) {
      int start = 0;
      if (lane == 0) start = atomicAdd(&pivot_written, __popc(boundary));
      start = __shfl_sync(kMask, start, 0);
      if (valid && bin == pivot_bin) {
        const int slot   = start + __popc(boundary & lower_lanes);
        pivot_keys[slot] = (static_cast<uint64_t>(ordered(v)) << 32) | (0xffffffffu - static_cast<uint32_t>(col));
      }
    }
  }
  __syncthreads();
  int sort_size = 1;
  while (sort_size < pivot_count) sort_size <<= 1;
  // Only the cutoff bin is exact-sorted. Higher bins are already winners;
  // all lower bins have been discarded by the monotone coarse mapping.
  for (int span = 2; span <= sort_size; span <<= 1) {
    for (int stride = span >> 1; stride; stride >>= 1) {
      for (int i = tid; i < sort_size; i += kThreads) {
        const int other = i ^ stride;
        if (other > i) {
          const uint64_t a = pivot_keys[i], b = pivot_keys[other];
          if ((i & span) == 0 ? a < b : a > b) {
            pivot_keys[i]     = b;
            pivot_keys[other] = a;
          }
        }
      }
      __syncthreads();
    }
  }
  for (int i = tid; i < remaining; i += kThreads) {
    const int col  = static_cast<int>(0xffffffffu - static_cast<uint32_t>(pivot_keys[i]));
    const int slot = above_count + i;
    if (values) values[row * k + slot] = static_cast<float>(input[base + col]);
    if (indices) indices[row * k + slot] = col;
  }
}

#if defined(MATE_INDEXER_TME_MP31)
#include "mate/topk/topk_indexer_bf16_tme.muh"
#endif
#include "mate/topk/topk_indexer_sample.muh"
#include "mate/topk/topk_indexer_short.muh"

template <typename T, int Size>
__global__ void sort_indexer(
    const T* __restrict__ input, float* __restrict__ values, int32_t* __restrict__ indices, int64_t cols, int k) {
  __shared__ uint64_t keys[Size];
  const int           tid = threadIdx.x;
  const int64_t       row = blockIdx.x;
  for (int i = tid; i < Size; i += kThreads) {
    const int col = i < k ? indices[row * k + i] : -1;
    keys[i]       = col >= 0 && col < cols
                        ? (static_cast<uint64_t>(ordered(static_cast<float>(input[row * cols + col]))) << 32) |
                        static_cast<uint32_t>(0xffffffffu - static_cast<uint32_t>(col))
                        : 0ull;
  }
  __syncthreads();
  // Sort only the selected K winners, never the full context row. Composite
  // keys retain exact column tie order and place all padding below real -inf.
  for (int span = 2; span <= Size; span <<= 1) {
    for (int stride = span >> 1; stride; stride >>= 1) {
      for (int i = tid; i < Size; i += kThreads) {
        const int other = i ^ stride;
        if (other > i) {
          const uint64_t left = keys[i], right = keys[other];
          const bool     descending = (i & span) == 0;
          if (descending ? left < right : left > right) {
            keys[i]     = right;
            keys[other] = left;
          }
        }
      }
      __syncthreads();
    }
  }
  for (int i = tid; i < k; i += kThreads) {
    const uint64_t key   = keys[i];
    const int      col   = key ? static_cast<int>(0xffffffffu - static_cast<uint32_t>(key)) : -1;
    indices[row * k + i] = col;
    if (values) values[row * k + i] = col >= 0 ? static_cast<float>(input[row * cols + col]) : -INFINITY;
  }
}

template <typename T>
void launch(const T*                  input,
            const int32_t*            lengths,
            float*                    values,
            int32_t*                  indices,
            int64_t                   rows,
            int64_t                   cols,
            int                       k,
            bool                      sorted,
            musaStream_t              stream,
            const MUtensorDescriptor* map          = nullptr,
            int64_t                   input_stride = 0) {
  const int64_t row_stride = input_stride ? input_stride : cols;
#if defined(MATE_INDEXER_TME_MP31)
  if constexpr (std::is_same_v<T, mutlass::bfloat16_t>) {
    if (cols <= 4096 && k <= 1024) {
      launch_short_bf16<false>(
          reinterpret_cast<const uint16_t*>(input), row_stride, lengths, values, indices, rows, cols, k, stream);
    } else if (map != nullptr) {
      if (cols <= 4096) {
        select_indexer_bf16_tme<2048><<<rows, kThreads, 0, stream>>>(
            *map, reinterpret_cast<const uint16_t*>(input), lengths, values, indices, cols, k);
      } else {
        select_indexer_bf16_tme<4096><<<rows, kThreads, 0, stream>>>(
            *map, reinterpret_cast<const uint16_t*>(input), lengths, values, indices, cols, k);
      }
    } else {
      select_indexer<T><<<rows, kThreads, 0, stream>>>(input, lengths, values, indices, cols, k);
    }
  } else {
    select_indexer<T><<<rows, kThreads, 0, stream>>>(input, lengths, values, indices, cols, k);
  }
#else
  select_indexer<T><<<rows, kThreads, 0, stream>>>(input, lengths, values, indices, cols, k);
#endif
  MATE_CHECK_MUSA_KERNEL_LAUNCH();
  if (!sorted) return;
#define SORT(SIZE) sort_indexer<T, SIZE><<<rows, kThreads, 0, stream>>>(input, values, indices, row_stride, k)
  if (k <= 32) {
    SORT(32);
  } else if (k <= 64) {
    SORT(64);
  } else if (k <= 128) {
    SORT(128);
  } else if (k <= 256) {
    SORT(256);
  } else if (k <= 512) {
    SORT(512);
  } else if (k <= 1024) {
    SORT(1024);
  } else {
    SORT(2048);
  }
#undef SORT
  MATE_CHECK_MUSA_KERNEL_LAUNCH();
}
}  // namespace

#include "mate/topk/topk_indexer_bf16_parallel.muh"
#include "mate/topk/topk_indexer_bf16_persist.muh"

void topk_indexer(ffi::TensorView                input,
                  ffi::Optional<ffi::TensorView> lengths,
                  ffi::Optional<ffi::TensorView> values,
                  ffi::Optional<ffi::TensorView> indices,
                  int64_t                        k,
                  bool                           sorted) {
  CHECK_MUSA(input);
  CHECK_DIM(2, input);
  const int64_t rows = input.size(0), cols = input.size(1);
  const int64_t dtype = encode_dlpack_dtype(input.dtype());
#if defined(MATE_INDEXER_TME_MP31)
  const bool short_strided = dtype == bfloat16_code && cols <= 4096 && k <= 1024;
  if (short_strided) {
    TVM_FFI_ICHECK_EQ(input.stride(1), 1);
    TVM_FFI_ICHECK(input.stride(0) >= cols);
  } else
#endif
  {
    CHECK_CONTIGUOUS(input);
  }
  TVM_FFI_ICHECK(dtype == float32_code || dtype == bfloat16_code || dtype == float16_code);
  TVM_FFI_ICHECK(cols > 0 && cols <= std::numeric_limits<int32_t>::max());
  TVM_FFI_ICHECK(rows <= std::numeric_limits<int32_t>::max());
  TVM_FFI_ICHECK(k > 0 && k <= 2048 && k <= cols);
  TVM_FFI_ICHECK(values.has_value() || indices.has_value());
  TVM_FFI_ICHECK(!sorted || indices.has_value()) << "sorted indexer requires an index scratch/output";
  if (lengths.has_value()) {
    CHECK_INPUT(lengths.value());
    CHECK_DIM(1, lengths.value());
    CHECK_INPUT_TYPE(lengths.value(), dl_int32);
    CHECK_DEVICE(lengths.value(), input);
    TVM_FFI_ICHECK_EQ(lengths.value().size(0), rows);
  }
  if (values.has_value()) {
    CHECK_INPUT(values.value());
    CHECK_DIM(2, values.value());
    CHECK_INPUT_TYPE(values.value(), dl_float32);
    CHECK_DEVICE(values.value(), input);
    TVM_FFI_ICHECK_EQ(values.value().size(0), rows);
    TVM_FFI_ICHECK_EQ(values.value().size(1), k);
  }
  if (indices.has_value()) {
    CHECK_INPUT(indices.value());
    CHECK_DIM(2, indices.value());
    CHECK_INPUT_TYPE(indices.value(), dl_int32);
    CHECK_DEVICE(indices.value(), input);
    TVM_FFI_ICHECK_EQ(indices.value().size(0), rows);
    TVM_FFI_ICHECK_EQ(indices.value().size(1), k);
  }
  if (!rows) return;
  ffi::MUSADeviceGuard device_guard(input.device().device_id);
  const musaStream_t   stream = get_current_stream();
  const int32_t*       lens   = lengths.has_value() ? static_cast<const int32_t*>(lengths.value().data_ptr()) : nullptr;
  float*               out_values  = values.has_value() ? static_cast<float*>(values.value().data_ptr()) : nullptr;
  int32_t*             out_indices = indices.has_value() ? static_cast<int32_t*>(indices.value().data_ptr()) : nullptr;
  if (dtype == float32_code) {
    launch(static_cast<const float*>(input.data_ptr()), lens, out_values, out_indices, rows, cols, k, sorted, stream);
  } else if (dtype == bfloat16_code) {
    MUtensorDescriptor        descriptor{};
    const MUtensorDescriptor* map = nullptr;
#if defined(MATE_INDEXER_TME_MP31)
    const uint64_t row_stride_bytes = static_cast<uint64_t>(input.stride(0)) * sizeof(mutlass::bfloat16_t);
    if (!(cols <= 4096 && k <= 1024) && rows <= 512 && (reinterpret_cast<uintptr_t>(input.data_ptr()) & 255u) == 0 &&
        row_stride_bytes % 1024 == 0) {
      uint64_t       dims[2]    = {static_cast<uint64_t>(cols), static_cast<uint64_t>(rows)};
      uint64_t       strides[1] = {row_stride_bytes};
      const MUresult status     = muTensorDescriptorEncode(&descriptor,
                                                       MU_TENSOR_DESCRIPTOR_DATA_TYPE_BFLOAT16,
                                                       2,
                                                       input.data_ptr(),
                                                       dims,
                                                       strides,
                                                       MU_TENSOR_DESCRIPTOR_INTERLEAVE_NONE,
                                                       0);
      if (status == MUSA_SUCCESS) map = &descriptor;
    }
#endif
    launch(static_cast<const mutlass::bfloat16_t*>(input.data_ptr()),
           lens,
           out_values,
           out_indices,
           rows,
           cols,
           k,
           sorted,
           stream,
           map,
           input.stride(0));
  } else {
    launch(static_cast<const mutlass::half_t*>(input.data_ptr()),
           lens,
           out_values,
           out_indices,
           rows,
           cols,
           k,
           sorted,
           stream);
  }
}

// Experimental workspace-owned entry; production run remains unchanged until
// correctness and paired promotion. Workspace allocation belongs to Python.
void topk_indexer_buffered(ffi::TensorView                input,
                           ffi::Optional<ffi::TensorView> lengths,
                           ffi::Optional<ffi::TensorView> values,
                           ffi::Optional<ffi::TensorView> indices,
                           int64_t                        k,
                           bool                           sorted,
                           ffi::TensorView                candidates,
                           ffi::TensorView                counts,
                           ffi::TensorView                thresholds) {
  CHECK_INPUT(input);
  CHECK_DIM(2, input);
  const int64_t rows = input.size(0), cols = input.size(1);
  if (encode_dlpack_dtype(input.dtype()) != bfloat16_code || cols < 16384 || k > 1024 || rows > 65535) {
    topk_indexer(input, lengths, values, indices, k, sorted);
    return;
  }
  TVM_FFI_ICHECK(cols <= std::numeric_limits<int32_t>::max());
  TVM_FFI_ICHECK(k > 0 && k <= cols);
  TVM_FFI_ICHECK(values.has_value() || indices.has_value());
  TVM_FFI_ICHECK(!sorted || indices.has_value());
  if (lengths.has_value()) {
    CHECK_INPUT(lengths.value());
    CHECK_DIM(1, lengths.value());
    CHECK_INPUT_TYPE(lengths.value(), dl_int32);
    CHECK_DEVICE(lengths.value(), input);
    TVM_FFI_ICHECK_EQ(lengths.value().size(0), rows);
  }
  if (values.has_value()) {
    CHECK_INPUT(values.value());
    CHECK_DIM(2, values.value());
    CHECK_INPUT_TYPE(values.value(), dl_float32);
    CHECK_DEVICE(values.value(), input);
    TVM_FFI_ICHECK_EQ(values.value().size(0), rows);
    TVM_FFI_ICHECK_EQ(values.value().size(1), k);
  }
  if (indices.has_value()) {
    CHECK_INPUT(indices.value());
    CHECK_DIM(2, indices.value());
    CHECK_INPUT_TYPE(indices.value(), dl_int32);
    CHECK_DEVICE(indices.value(), input);
    TVM_FFI_ICHECK_EQ(indices.value().size(0), rows);
    TVM_FFI_ICHECK_EQ(indices.value().size(1), k);
  }
  CHECK_INPUT(candidates);
  CHECK_INPUT(counts);
  CHECK_INPUT(thresholds);
  CHECK_DEVICE(candidates, input);
  CHECK_DEVICE(counts, input);
  CHECK_DEVICE(thresholds, input);
  CHECK_DIM(2, candidates);
  CHECK_DIM(1, counts);
  CHECK_DIM(1, thresholds);
  CHECK_INPUT_TYPE(candidates, dl_int64);
  CHECK_INPUT_TYPE(counts, dl_int32);
  CHECK_INPUT_TYPE(thresholds, dl_int32);
  TVM_FFI_ICHECK_EQ(candidates.size(0), rows);
  TVM_FFI_ICHECK_EQ(candidates.size(1), kCandidateCap);
  TVM_FFI_ICHECK_EQ(counts.size(0), rows);
  TVM_FFI_ICHECK_EQ(thresholds.size(0), rows);
  if (!rows) return;
  ffi::MUSADeviceGuard device_guard(input.device().device_id);
  const musaStream_t   stream = get_current_stream();
  const uint16_t*      raw    = static_cast<const uint16_t*>(input.data_ptr());
  const int32_t*       lens   = lengths.has_value() ? static_cast<const int32_t*>(lengths.value().data_ptr()) : nullptr;
  auto*                counter    = static_cast<int32_t*>(counts.data_ptr());
  auto*                cuts       = static_cast<int32_t*>(thresholds.data_ptr());
  auto*                keys       = static_cast<uint64_t*>(candidates.data_ptr());
  auto*                out_values = values.has_value() ? static_cast<float*>(values.value().data_ptr()) : nullptr;
  auto*                out_ids    = indices.has_value() ? static_cast<int32_t*>(indices.value().data_ptr()) : nullptr;
  indexer_sample_threshold<<<rows, kThreads, 0, stream>>>(raw, lens, cols, static_cast<int>(k), counter, cuts);
  MATE_CHECK_MUSA_KERNEL_LAUNCH();
  const dim3 gather_grid(static_cast<unsigned>((cols + kGatherChunk - 1) / kGatherChunk), static_cast<unsigned>(rows));
  indexer_gather_candidates<<<gather_grid, kThreads, 0, stream>>>(raw, lens, cols, cuts, counter, keys);
  MATE_CHECK_MUSA_KERNEL_LAUNCH();
  indexer_select_candidates<<<rows, kThreads, 0, stream>>>(reinterpret_cast<const mutlass::bfloat16_t*>(raw),
                                                           lens,
                                                           cols,
                                                           static_cast<int>(k),
                                                           counter,
                                                           keys,
                                                           out_values,
                                                           out_ids);
  MATE_CHECK_MUSA_KERNEL_LAUNCH();
  if (sorted) {
#define BUFFERED_SORT(SIZE)                                               \
  sort_indexer<mutlass::bfloat16_t, SIZE><<<rows, kThreads, 0, stream>>>( \
      reinterpret_cast<const mutlass::bfloat16_t*>(raw), out_values, out_ids, cols, static_cast<int>(k))
    if (k <= 32) {
      BUFFERED_SORT(32);
    } else if (k <= 64) {
      BUFFERED_SORT(64);
    } else if (k <= 128) {
      BUFFERED_SORT(128);
    } else if (k <= 256) {
      BUFFERED_SORT(256);
    } else if (k <= 512) {
      BUFFERED_SORT(512);
    } else {
      BUFFERED_SORT(1024);
    }
#undef BUFFERED_SORT
    MATE_CHECK_MUSA_KERNEL_LAUNCH();
  }
}
TVM_FFI_DLL_EXPORT_TYPED_FUNC(run_buffered, topk_indexer_buffered);

void topk_indexer_dispatch(ffi::TensorView                input,
                           ffi::Optional<ffi::TensorView> lengths,
                           ffi::Optional<ffi::TensorView> values,
                           ffi::Optional<ffi::TensorView> indices,
                           int64_t                        k,
                           bool                           sorted) {
  CHECK_MUSA(input);
  CHECK_DIM(2, input);
  const int64_t rows = input.size(0), cols = input.size(1);
#if defined(MATE_INDEXER_TME_MP31)
  if (encode_dlpack_dtype(input.dtype()) == bfloat16_code && rows > 0 && rows <= 65535 &&
      (rows <= 32 || rows >= 1024) && cols >= 16384 && cols <= std::numeric_limits<int32_t>::max() && k > 0 &&
      k <= 1024 && k <= cols) {
    ffi::MUSADeviceGuard guard(input.device().device_id);
    // Internal scratch only: ordinary outputs are still supplied by Python.
    // The environment allocator preserves stream-safe temporary lifetimes.
    auto keys   = alloc_tensor(ffi::Shape{rows, kCandidateCap}, dl_int64, input.device());
    auto counts = alloc_tensor(ffi::Shape{rows}, dl_int32, input.device());
    auto cuts   = alloc_tensor(ffi::Shape{rows}, dl_int32, input.device());
    topk_indexer_buffered(input,
                          lengths,
                          values,
                          indices,
                          k,
                          sorted,
                          ffi::TensorView(keys),
                          ffi::TensorView(counts),
                          ffi::TensorView(cuts));
    return;
  }
#endif
  topk_indexer(input, lengths, values, indices, k, sorted);
}
TVM_FFI_DLL_EXPORT_TYPED_FUNC(run, topk_indexer_dispatch);

// Workspace-free prefix selection for small decode batches.
void topk_indexer_decode(
    ffi::TensorView input, ffi::TensorView lengths, ffi::TensorView indices, int64_t fill, bool compat) {
  using namespace indexer_decode;
  CHECK_MUSA(input);
  CHECK_DIM(2, input);
  CHECK_INPUT(lengths);
  CHECK_DIM(1, lengths);
  CHECK_INPUT_TYPE(lengths, dl_int32);
  CHECK_DEVICE(lengths, input);
  CHECK_INPUT(indices);
  CHECK_DIM(2, indices);
  CHECK_INPUT_TYPE(indices, dl_int32);
  CHECK_DEVICE(indices, input);
  const int64_t rows = input.size(0), cols = input.size(1);
  TVM_FFI_ICHECK_EQ(lengths.size(0), rows);
  TVM_FFI_ICHECK_EQ(indices.size(0), rows);
  TVM_FFI_ICHECK_EQ(indices.size(1), kDecodeK);
  TVM_FFI_ICHECK_EQ(input.stride(1), 1);
  TVM_FFI_ICHECK(input.stride(0) >= cols);
  TVM_FFI_ICHECK(cols >= kDecodeK && cols <= 262144);
  TVM_FFI_ICHECK(fill >= std::numeric_limits<int32_t>::min() && fill <= std::numeric_limits<int32_t>::max());
  const auto dtype = encode_dlpack_dtype(input.dtype());
  TVM_FFI_ICHECK(dtype == float32_code || dtype == bfloat16_code);
  if (!rows) return;

  ffi::MUSADeviceGuard guard(input.device().device_id);
  const auto           stream = get_current_stream();
  const auto*          end    = static_cast<const int32_t*>(lengths.data_ptr());
  auto*                out    = static_cast<int32_t*>(indices.data_ptr());
  if (dtype == bfloat16_code) {
    indexer_decode::select<true><<<rows, indexer_decode::kThreads, 0, stream>>>(
        static_cast<const uint16_t*>(input.data_ptr()), input.stride(0), end, out, cols, fill, compat);
  } else {
    indexer_decode::select<false><<<rows, indexer_decode::kThreads, 0, stream>>>(
        static_cast<const uint32_t*>(input.data_ptr()), input.stride(0), end, out, cols, fill, compat);
  }
  MATE_CHECK_MUSA_KERNEL_LAUNCH();
}
TVM_FFI_DLL_EXPORT_TYPED_FUNC(run_decode, topk_indexer_decode);

void topk_indexer_bf16_fast(ffi::TensorView                input,
                            ffi::Optional<ffi::TensorView> end,
                            ffi::TensorView                output,
                            ffi::Optional<ffi::TensorView> offset,
                            int64_t                        k,
                            int64_t                        fill,
                            ffi::Optional<ffi::TensorView> workspace,
                            ffi::Optional<ffi::TensorView> values,
                            bool                           compat,
                            ffi::Optional<ffi::TensorView> nanflags) {
  CHECK_MUSA(input);
  CHECK_INPUT(output);
  CHECK_DIM(2, input);
  CHECK_DIM(2, output);
  TVM_FFI_ICHECK(encode_dlpack_dtype(input.dtype()) == bfloat16_code);
  CHECK_INPUT_TYPE(output, dl_int32);
  CHECK_DEVICE(output, input);
  const int64_t rows = input.size(0), cols = input.size(1);
  TVM_FFI_ICHECK(k > 0 && k <= 2048 && k <= cols);
  TVM_FFI_ICHECK(cols <= std::numeric_limits<int32_t>::max());
  // Only the parallel path places rows on grid.y; short rows use grid.x.
  TVM_FFI_ICHECK(rows <= 65535 || (cols <= 16384 && k <= 1024));
  TVM_FFI_ICHECK_EQ(input.stride(1), 1);
  TVM_FFI_ICHECK(input.stride(0) >= cols);
  TVM_FFI_ICHECK(output.size(0) == rows && output.size(1) == k);
  TVM_FFI_ICHECK_EQ(output.stride(0), k);
  TVM_FFI_ICHECK_EQ(output.stride(1), 1);
  TVM_FFI_ICHECK(fill >= std::numeric_limits<int32_t>::min() && fill <= std::numeric_limits<int32_t>::max());
  for (auto tensor : {end, offset}) {
    if (tensor.has_value()) {
      CHECK_INPUT(tensor.value());
      CHECK_DIM(1, tensor.value());
      CHECK_INPUT_TYPE(tensor.value(), dl_int32);
      CHECK_DEVICE(tensor.value(), input);
      TVM_FFI_ICHECK_EQ(tensor.value().size(0), rows);
    }
  }
  if (nanflags.has_value()) {
    CHECK_INPUT(nanflags.value());
    CHECK_DIM(1, nanflags.value());
    CHECK_INPUT_TYPE(nanflags.value(), dl_int32);
    CHECK_DEVICE(nanflags.value(), input);
    TVM_FFI_ICHECK_EQ(nanflags.value().size(0), rows);
    TVM_FFI_ICHECK(compat && cols <= 16384 && k <= 1024);
  }
  if (!rows) return;
  ffi::MUSADeviceGuard guard(input.device().device_id);
  const musaStream_t   stream  = get_current_stream();
  const auto*          source  = static_cast<const uint16_t*>(input.data_ptr());
  const auto*          lengths = end.has_value() ? static_cast<const int32_t*>(end.value().data_ptr()) : nullptr;
  const auto*          offsets = offset.has_value() ? static_cast<const int32_t*>(offset.value().data_ptr()) : nullptr;
  auto*                result  = static_cast<int32_t*>(output.data_ptr());
  if (compat && rows >= 512 && cols >= 16384 && cols <= 1048576 && k == 512 && !lengths && !offsets &&
      !nanflags.has_value() && input.stride(0) == cols && cols % 4096 == 0 &&
      (reinterpret_cast<uintptr_t>(source) & 15u) == 0) {
    if (cols == 1048576) {
      indexer_bf16_dense_sample<1024><<<rows, 1024, 0, stream>>>(source, result, cols, fill);
    } else {
      indexer_bf16_dense_sample<512><<<rows, 512, 0, stream>>>(source, result, cols, fill);
    }
    MATE_CHECK_MUSA_KERNEL_LAUNCH();
    indexer_bf16_dense_sample_retry<<<rows, kThreads, 0, stream>>>(
        reinterpret_cast<const mutlass::bfloat16_t*>(source), result, cols);
    MATE_CHECK_MUSA_KERNEL_LAUNCH();
    return;
  }
  if (compat && rows <= 12 && cols >= 524288 && cols <= 1048576 && k == 512 && !lengths && !offsets &&
      !nanflags.has_value() && input.stride(0) == cols && cols % (8 * kWideBf16Parts) == 0 &&
      (reinterpret_cast<uintptr_t>(source) & 15u) == 0) {
    const int parts       = rows * kWideBf16Parts;
    auto      metadata    = alloc_tensor(ffi::Shape{parts + rows}, dl_int32, input.device());
    auto      candidates  = alloc_tensor(ffi::Shape{parts * kWideBf16PartCap}, dl_int64, input.device());
    auto*     part_counts = static_cast<int*>(ffi::TensorView(metadata).data_ptr());
    auto*     pivots      = reinterpret_cast<unsigned*>(part_counts + parts);
    auto*     pairs       = static_cast<unsigned long long*>(ffi::TensorView(candidates).data_ptr());
    bf16_wide_cutoff<<<rows, 256, 0, stream>>>(source, cols, pivots);
    MATE_CHECK_MUSA_KERNEL_LAUNCH();
    bf16_wide_gather<<<dim3(kWideBf16Parts, rows), 256, 0, stream>>>(source, cols, pivots, part_counts, pairs);
    MATE_CHECK_MUSA_KERNEL_LAUNCH();
    bf16_wide_finish<<<rows, 256, 0, stream>>>(
        reinterpret_cast<const mutlass::bfloat16_t*>(source), cols, part_counts, pairs, result, fill);
    MATE_CHECK_MUSA_KERNEL_LAUNCH();
    return;
  }
  if (cols <= 16384 && k <= 1024) {
    if (compat)
      launch_short_bf16<true>(source,
                              input.stride(0),
                              lengths,
                              nullptr,
                              result,
                              rows,
                              cols,
                              k,
                              stream,
                              offsets,
                              fill,
                              nanflags.has_value() ? static_cast<int32_t*>(nanflags.value().data_ptr()) : nullptr);
    else
      launch_short_bf16<false>(source,
                               input.stride(0),
                               lengths,
                               values.has_value() ? static_cast<float*>(values.value().data_ptr()) : nullptr,
                               result,
                               rows,
                               cols,
                               k,
                               stream);
  } else {
    const int parts = static_cast<int>(std::min(int64_t{128}, (cols + 4095) / 4096));
    TVM_FFI_ICHECK(workspace.has_value());
    auto scratch = workspace.value();
    CHECK_INPUT(scratch);
    CHECK_DIM(1, scratch);
    CHECK_INPUT_TYPE(scratch, dl_int32);
    CHECK_DEVICE(scratch, input);
    const int64_t size = rows * parts * indexer_bf16_parallel::kHistogramStride;
    TVM_FFI_ICHECK(scratch.size(0) >= 2 * size);
    auto*      first  = static_cast<int32_t*>(scratch.data_ptr());
    auto*      second = first + size;
    const dim3 grid(parts, rows);
    indexer_bf16_parallel::histogram<false>
        <<<grid, 256, 0, stream>>>(source, input.stride(0), cols, lengths, k, first, first);
    MATE_CHECK_MUSA_KERNEL_LAUNCH();
    indexer_bf16_parallel::reduce<false><<<rows, 1024, 0, stream>>>(first, second, parts, k);
    MATE_CHECK_MUSA_KERNEL_LAUNCH();
    indexer_bf16_parallel::histogram<true>
        <<<grid, 256, 0, stream>>>(source, input.stride(0), cols, lengths, k, first, second);
    MATE_CHECK_MUSA_KERNEL_LAUNCH();
    indexer_bf16_parallel::reduce<true><<<rows, 1024, 0, stream>>>(first, second, parts, k);
    MATE_CHECK_MUSA_KERNEL_LAUNCH();
    indexer_bf16_parallel::emit<<<grid, 256, 0, stream>>>(
        source,
        input.stride(0),
        cols,
        lengths,
        k,
        offsets,
        fill,
        first,
        second,
        result,
        values.has_value() ? static_cast<float*>(values.value().data_ptr()) : nullptr);
  }
  MATE_CHECK_MUSA_KERNEL_LAUNCH();
}

template <int Threads, bool Values>
auto persistent_kernel(int items) {
  using namespace indexer_bf16_persist;
  return items == 8    ? topk_bf16_persist_kernel<Threads, int32_t, 8, Values>
         : items == 16 ? topk_bf16_persist_kernel<Threads, int32_t, 16, Values>
                       : topk_bf16_persist_kernel<Threads, int32_t, 32, Values>;
}

bool topk_indexer_bf16_persist(ffi::TensorView                input,
                               ffi::TensorView                output,
                               int64_t                        k,
                               int64_t                        parts,
                               int64_t                        threads,
                               ffi::TensorView                scratch,
                               ffi::Optional<ffi::TensorView> values) {
  CHECK_MUSA(input);
  CHECK_INPUT(output);
  CHECK_INPUT(scratch);
  CHECK_DIM(2, input);
  CHECK_DIM(2, output);
  CHECK_DIM(1, scratch);
  TVM_FFI_ICHECK(encode_dlpack_dtype(input.dtype()) == bfloat16_code);
  CHECK_INPUT_TYPE(output, dl_int32);
  CHECK_INPUT_TYPE(scratch, dl_int32);
  CHECK_DEVICE(output, input);
  CHECK_DEVICE(scratch, input);
  TVM_FFI_ICHECK(input.size(0) > 0 && input.size(0) <= 12);
  TVM_FFI_ICHECK(input.size(1) > 0 && input.size(1) <= std::numeric_limits<int32_t>::max());
  TVM_FFI_ICHECK(k > 0 && k <= indexer_bf16_persist::kPersistOutCap);
  const int rows  = static_cast<int>(input.size(0));
  const int width = static_cast<int>(input.size(1));
  const int topk  = static_cast<int>(k);
  TVM_FFI_ICHECK(rows > 0 && rows <= 12 && width > topk && width % 8 == 0);
  TVM_FFI_ICHECK(parts > 0 && parts <= 256 / rows);
  TVM_FFI_ICHECK(((static_cast<int64_t>(width) + parts - 1) / parts) % 8 == 0);
  TVM_FFI_ICHECK((reinterpret_cast<uintptr_t>(input.data_ptr()) & 15u) == 0);
  TVM_FFI_ICHECK(output.size(0) == rows && output.size(1) == k);
  TVM_FFI_ICHECK(threads == 256 || threads == 512 || threads == 1024);
  TVM_FFI_ICHECK(topk > 0 && topk <= indexer_bf16_persist::kPersistOutCap);
  TVM_FFI_ICHECK(input.stride(1) == 1 && input.stride(0) == width);
  TVM_FFI_ICHECK(output.stride(1) == 1 && output.stride(0) == topk);
  const int     barrier_words = indexer_bf16_persist::persist_barrier_words(rows);
  const int64_t words =
      static_cast<int64_t>(rows) * (2 * indexer_bf16_persist::kRadix) + 3 * rows + barrier_words + rows * parts * 256;
  TVM_FFI_ICHECK(scratch.size(0) >= words);
  ffi::MUSADeviceGuard guard(input.device().device_id);
  const int            grid        = static_cast<int>(rows * parts);
  auto*                scratch_ptr = static_cast<int*>(scratch.data_ptr());
  auto*                barrier     = scratch_ptr + rows * (2 * indexer_bf16_persist::kRadix) + 3 * rows;
  // Cooperative launch guarantees residency even when callers use concurrent
  // streams. Unsupported devices retain the ordinary multi-kernel path.
  const int64_t chunk = (static_cast<int64_t>(width) + parts - 1) / parts;
  if (chunk > threads * 32) return false;
  int       partition_cols = static_cast<int>(chunk);
  const int items          = chunk <= threads * 8 ? 8 : chunk <= threads * 16 ? 16 : 32;
  auto      kernel         = values.has_value() ? (threads == 1024  ? persistent_kernel<1024, true>(items)
                                                   : threads == 512 ? persistent_kernel<512, true>(items)
                                                                    : persistent_kernel<256, true>(items))
                                                : (threads == 1024  ? persistent_kernel<1024, false>(items)
                                                   : threads == 512 ? persistent_kernel<512, false>(items)
                                                                    : persistent_kernel<256, false>(items));
  // Runtime attributes are fixed for this module/device. Avoid repeating the
  // occupancy calculation (and driver metadata queries) on every public call.
  static thread_local int cached_device = -1;
  static thread_local int capacity[18]  = {-1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1};
  const int               slot          = (threads == 1024  ? 2
                                           : threads == 512 ? 1
                                                            : 0) *
                       3 +
                   (items == 8    ? 0
                    : items == 16 ? 1
                                  : 2) +
                   (values.has_value() ? 9 : 0);
  if (cached_device != input.device().device_id) {
    cached_device = input.device().device_id;
    for (int& value : capacity) value = -1;
  }
  if (capacity[slot] < 0) {
    musaDeviceProp props{};
    MATE_MUSA_RUNTIME_CHECK(musaGetDeviceProperties(&props, input.device().device_id));
    int resident = 0;
    if (props.cooperativeLaunch)
      MATE_MUSA_RUNTIME_CHECK(musaOccupancyMaxActiveBlocksPerMultiprocessor(&resident, kernel, threads, 0));
    capacity[slot] = resident * props.multiProcessorCount;
  }
  if (grid > capacity[slot]) return false;
  const musaStream_t stream = get_current_stream();
  MATE_MUSA_RUNTIME_CHECK(musaMemsetAsync(scratch_ptr, 0, (rows * 515 + barrier_words) * sizeof(int), stream));
  const auto*       source     = static_cast<const __mt_bfloat16*>(input.data_ptr());
  auto*             result     = static_cast<int32_t*>(output.data_ptr());
  int64_t           out_stride = k;
  float*            value_ptr  = values.has_value() ? static_cast<float*>(values.value().data_ptr()) : nullptr;
  void*             args[]     = {&source,
                                  &result,
                                  &scratch_ptr,
                                  &barrier,
                                  const_cast<int*>(&rows),
                                  &partition_cols,
                                  const_cast<int*>(&width),
                                  const_cast<int*>(&topk),
                                  &out_stride,
                                  &value_ptr};
  const musaError_t launch_status =
      musaLaunchCooperativeKernel(kernel, dim3(parts, rows), dim3(threads), args, 0, stream);
  if (launch_status == musaErrorNotSupported) {
    // Some MUSA runtimes (e.g. 4.3.x) report cooperativeLaunch=1 in device
    // properties while musaLaunchCooperativeKernel still returns
    // musaErrorNotSupported. Clear the sticky thread error, disable cooperative
    // launches on this device, and let the caller fall back.
    (void)musaGetLastError();
    for (int& value : capacity) value = 0;
    return false;
  }
  MATE_MUSA_RUNTIME_CHECK(launch_status);
  return true;
}

// Ordinary Topk shares the BF16 selectors; the caller owns outputs and scratch.
// Its values remain fp32, missing indices are -1, and sorting is a separate
// selected-K epilogue. DeepSelect-specific offset/NaN contracts stay in its ABI.
void run_indexer_native(ffi::TensorView                input,
                        ffi::Optional<ffi::TensorView> lengths,
                        ffi::Optional<ffi::TensorView> values,
                        ffi::TensorView                indices,
                        int64_t                        k,
                        bool                           sorted,
                        ffi::Optional<ffi::TensorView> workspace,
                        int64_t                        parts,
                        int64_t                        threads) {
  CHECK_DIM(2, input);
  if (values.has_value()) {
    CHECK_INPUT(values.value());
    CHECK_DIM(2, values.value());
    CHECK_INPUT_TYPE(values.value(), dl_float32);
    CHECK_DEVICE(values.value(), input);
    TVM_FFI_ICHECK(values.value().size(0) == input.size(0) && values.value().size(1) == k);
  }
  bool launched = false;
  if (parts > 0) {
    TVM_FFI_ICHECK(!lengths.has_value() && workspace.has_value());
    launched = topk_indexer_bf16_persist(input, indices, k, parts, threads, workspace.value(), values);
  }
  if (!launched) {
    // If residency is unavailable, use the existing exact row selector. No
    // tensor is allocated here and no partially executed persistent work exists.
    if (parts > 0) {
      topk_indexer(input, lengths, values, indices, k, sorted);
      return;
    }
    topk_indexer_bf16_fast(input, lengths, indices, {}, k, -1, workspace, values, false);
  }
  if (!sorted || !input.size(0)) return;
  ffi::MUSADeviceGuard guard(input.device().device_id);
  const auto           stream      = get_current_stream();
  const auto*          source      = static_cast<const mutlass::bfloat16_t*>(input.data_ptr());
  auto*                out_values  = values.has_value() ? static_cast<float*>(values.value().data_ptr()) : nullptr;
  auto*                out_indices = static_cast<int32_t*>(indices.data_ptr());
#define SORT_NATIVE(SIZE)                 \
  sort_indexer<mutlass::bfloat16_t, SIZE> \
      <<<input.size(0), kThreads, 0, stream>>>(source, out_values, out_indices, input.stride(0), k)
  if (k <= 32) {
    SORT_NATIVE(32);
  } else if (k <= 64) {
    SORT_NATIVE(64);
  } else if (k <= 128) {
    SORT_NATIVE(128);
  } else if (k <= 256) {
    SORT_NATIVE(256);
  } else if (k <= 512) {
    SORT_NATIVE(512);
  } else if (k <= 1024) {
    SORT_NATIVE(1024);
  } else {
    SORT_NATIVE(2048);
  }
#undef SORT_NATIVE
  MATE_CHECK_MUSA_KERNEL_LAUNCH();
}
TVM_FFI_DLL_EXPORT_TYPED_FUNC(run_indexer_native, run_indexer_native);
