// TopK, router backend: select the largest k scores of each row.
// Tuned for MoE routing (dense scores, <= 1024 candidates, k <= 32).
//
// One warp owns one row and keeps the row's candidates in registers (<= 1024
// candidates => at most 32 per lane). Selection and its optional epilogue:
//
//   * small K: warp argmax rounds keep winners in their output lanes and fuse
//     normalization. Aligned 128/256-column cases can load four scores per lane.
//   * up to one warp of candidates: sort directly in registers.
//   * radix select: four 8-bit passes over each order-preserving uint32 key.
//     Each pass builds a 256-bin warp-local histogram in shared memory and
//     resolves the next 8 bits of the
//     k-th largest key, so the cost is a small constant number of passes instead
//     of k winning rounds. The selected set is emitted in arbitrary order.
//   * optional warp-local epilogue: sort selected columns and normalize their
//     unbiased weights inside the selection kernel. The histogram storage is
//     reused for the selected columns once the radix passes finish.
//
// Equal scores always resolve to the smaller column. Only the outputs requested
// by the caller are written: values (fp32) for kOutValues/kOutBoth, indices
// (int32) for kOutIndices/kOutBoth. NaN ordering is not defined.

#include <musa_runtime.h>
#include <mutlass/numeric_types.h>

#include <cfloat>
#include <cmath>
#include <cstdint>
#include <type_traits>

#include "op_utils.hpp"

using bfloat16_t = mutlass::bfloat16_t;
using float16_t  = mutlass::half_t;

namespace {

constexpr int kWarpSize    = 32;
constexpr int kWarpsPerCta = 4;
// P0 covers MoE routing rows: candidates are at most 1024 and top-k <= 32.
constexpr int      kMaxCols      = 1024;
constexpr int      kItemsPerLane = kMaxCols / kWarpSize;
constexpr int      kMaxTopK      = 32;
constexpr int      kBins         = 256;
constexpr int      kBinsPerLane  = kBins / kWarpSize;
constexpr unsigned kFullMask     = 0xffffffffu;
// Matches sglang's _RENORMALIZE_SUM_EPSILON: guards the division when every
// selected weight underflows to zero (healthy rows have sum >> this).
constexpr float kRenormEps = 1e-20f;

enum OutMode : int {
  kOutBoth    = 0,
  kOutIndices = 1,
  kOutValues  = 2,
};

template <typename T>
__device__ __forceinline__ float to_float(const T& value) {
  return static_cast<float>(value);
}

// Order-preserving map from float bits to a uint32 key (monotone in value), so
// radix passes can rank scores by integer comparison. Scores come from
// softmax/sigmoid/softplus (finite values are >= 0), but we keep the map valid
// for any float so the operator stays correct if fed arbitrary scores.
//
// Two domain details matter: (1) -0.0 must tie with +0.0. We canonicalize it
// with an integer compare (bits == 0x80000000 -> 0) rather than `v + 0.0f`,
// because -fno-signed-zeros lets the compiler delete the float add, whereas the
// bit test is immune to it. (2) -inf (a masked candidate) maps to 0x007fffff,
// which is above the padding key 0 but below every finite score, so masked
// columns rank last while still beating padding on the column tie-break.
__device__ __forceinline__ uint32_t float_to_ordered(float value) {
  uint32_t bits       = __float_as_uint(value);
  bits                = (bits == 0x80000000u) ? 0u : bits;  // -0 -> +0
  const uint32_t mask = (bits & 0x80000000u) ? 0xffffffffu : 0x80000000u;
  return bits ^ mask;
}

__device__ __forceinline__ float ordered_to_float(uint32_t key) {
  const uint32_t mask = (key & 0x80000000u) ? 0x80000000u : 0xffffffffu;
  return __uint_as_float(key ^ mask);
}

// Returns true when (score_a, col_a) ranks before (score_b, col_b).
__device__ __forceinline__ bool ranks_before(float score_a, int col_a, float score_b, int col_b) {
  return score_a > score_b || (score_a == score_b && col_a < col_b);
}

__device__ __forceinline__ void warp_argmax(float& best_score, int& best_col) {
#pragma unroll
  for (int offset = kWarpSize / 2; offset > 0; offset >>= 1) {
    const float other_score = __shfl_xor_sync(kFullMask, best_score, offset);
    const int   other_col   = __shfl_xor_sync(kFullMask, best_col, offset);
    if (ranks_before(other_score, other_col, best_score, best_col)) {
      best_score = other_score;
      best_col   = other_col;
    }
  }
}

// Inclusive suffix sum: result = sum of values in lanes >= me.
__device__ __forceinline__ int warp_suffix_sum(int value, int lane) {
  int sum = value;
#pragma unroll
  for (int offset = 1; offset < kWarpSize; offset <<= 1) {
    const int other = __shfl_down_sync(kFullMask, sum, offset);
    if (lane + offset < kWarpSize) {
      sum += other;
    }
  }
  return sum;
}

// Inclusive prefix sum: result = sum of values in lanes <= me.
__device__ __forceinline__ int warp_prefix_sum(int value, int lane) {
  int sum = value;
#pragma unroll
  for (int offset = 1; offset < kWarpSize; offset <<= 1) {
    const int other = __shfl_up_sync(kFullMask, sum, offset);
    if (lane >= offset) {
      sum += other;
    }
  }
  return sum;
}

template <int WIDTH>
__device__ __forceinline__ void warp_bitonic_merge(uint32_t& score, uint32_t& secondary, int lane) {
#pragma unroll
  for (int distance = WIDTH / 2; distance > 0; distance >>= 1) {
    const uint32_t other_score  = __shfl_xor_sync(kFullMask, score, distance);
    const uint32_t other_tie    = __shfl_xor_sync(kFullMask, secondary, distance);
    const bool     keep_higher  = ((lane & WIDTH) == 0) == ((lane & distance) == 0);
    const bool     other_higher = other_score > score || (other_score == score && other_tie > secondary);
    if (keep_higher == other_higher) {
      score     = other_score;
      secondary = other_tie;
    }
  }
}

// Bitonic network over the first power-of-two lane group that can hold count
// keys. The secondary key orders equal scores by smaller column.
__device__ __forceinline__ uint32_t warp_sort_by_score(uint32_t score, uint32_t secondary, int count, int lane) {
  secondary = ~secondary;
  if (count > 1) warp_bitonic_merge<2>(score, secondary, lane);
  if (count > 2) warp_bitonic_merge<4>(score, secondary, lane);
  if (count > 4) warp_bitonic_merge<8>(score, secondary, lane);
  if (count > 8) warp_bitonic_merge<16>(score, secondary, lane);
  if (count > 16) warp_bitonic_merge<32>(score, secondary, lane);
  return ~secondary;
}

__device__ __forceinline__ float warp_weight_scale(float value) {
#pragma unroll
  for (int distance = kWarpSize / 2; distance > 0; distance >>= 1) {
    value += __shfl_xor_sync(kFullMask, value, distance);
  }
  return __frcp_rn(value + kRenormEps);
}

// Consume selected columns from warp-private shared storage after selection.
// One lane owns one winner; ranking uses score+bias, emitted weights do not.
template <typename T, int OUT_MODE, bool BIASED>
__device__ __forceinline__ void finish_router(const T*     input,
                                              const float* bias,
                                              float*       values,
                                              int32_t*     indices,
                                              uint32_t*    selected,
                                              int64_t      base,
                                              int64_t      row,
                                              int          k,
                                              int          lane,
                                              bool         sorted,
                                              bool         renormalize) {
  __syncwarp();
  int   col   = lane < k ? static_cast<int>(selected[lane]) : kMaxCols;
  float value = lane < k ? to_float(input[base + col]) : 0.0f;
  float scale = 1.0f;
  if constexpr (OUT_MODE != kOutIndices) {
    if (renormalize) {
      scale = warp_weight_scale(value);
    }
  }
  if (sorted) {
    const uint32_t key = lane < k ? float_to_ordered(BIASED ? value + bias[col] : value) : 0u;
    // Keep the source lane in the low five bits so its original score can be
    // shuffled after sorting without another load.
    const uint32_t winner = warp_sort_by_score(key, col * kWarpSize + lane, k, lane);
    col                   = winner / kWarpSize;
    if constexpr (OUT_MODE != kOutIndices) {
      value = __shfl_sync(kFullMask, value, winner & (kWarpSize - 1));
    }
  }
  if constexpr (OUT_MODE != kOutIndices) {
    if (renormalize) value *= scale;
  }
  if (lane < k) {
    if constexpr (OUT_MODE != kOutIndices) values[row * k + lane] = value;
    if constexpr (OUT_MODE != kOutValues) indices[row * k + lane] = col;
  }
}

template <typename T>
__device__ __forceinline__ float4 load_router_scores4(const T* input) {
  if constexpr (std::is_same_v<T, float>) {
    return __ldg(reinterpret_cast<const float4*>(input));
  } else if constexpr (std::is_same_v<T, float16_t>) {
    return __half42float4(*reinterpret_cast<const __half4*>(input));
  } else {
    return __bfloat1642float4(*reinterpret_cast<const __mt_bfloat164*>(input));
  }
}

__device__ __forceinline__ float4 add_router_scores4(float4 values, float4 bias) {
  using Float4 = float __attribute__((vector_size(16)));
  const Float4 a{values.x, values.y, values.z, values.w};
  const Float4 b{bias.x, bias.y, bias.z, bias.w};
  const Float4 c = __musa_add_f_bst4_vv(a, b);
  return make_float4(c[0], c[1], c[2], c[3]);
}

// Small K uses argmax rounds: fewer comparisons than four histogram passes.
// Selected weights stay in their output lanes through the fused normalization.
template <typename T, int OUT_MODE, int ITEMS, bool BIASED, bool PACKED = false>
__global__ void topk_router_small_kernel(const void* __restrict__ input_ptr,
                                         const float* __restrict__ bias_ptr,
                                         void* __restrict__ values_ptr,
                                         void* __restrict__ indices_ptr,
                                         int64_t num_rows,
                                         int64_t num_cols,
                                         int64_t topk,
                                         bool    renormalize) {
  const int     lane = static_cast<int>(threadIdx.x);
  const int     warp = static_cast<int>(threadIdx.y);
  const int64_t row  = static_cast<int64_t>(blockIdx.x) * kWarpsPerCta + warp;
  if (row >= num_rows) {
    return;
  }

  const T*      input       = static_cast<const T*>(input_ptr);
  float*        out_values  = static_cast<float*>(values_ptr);
  int32_t*      out_indices = static_cast<int32_t*>(indices_ptr);
  const int64_t base        = row * num_cols;

  // Scores are >= 0 except for masked candidates, which arrive as -inf. Padding
  // lanes use -inf too; their column index is >= num_cols, so real -inf columns
  // (index < num_cols) always win the tie-break. colid[] lets us retire an
  // emitted slot by pushing its column to INT_MAX so it can never win again,
  // which keeps selection correct even when topk exceeds the finite count.
  //
  // With a correction bias we select on (score + bias) but emit the unbiased
  // score. Only the ranking value is kept in registers; the emitted weight is
  // re-read from the input row for the selected column (k loads per row, L2
  // hot). Keeping a parallel weight[] array would cost ITEMS more registers,
  // which measurably lowered occupancy on the biased path.
  float choice[ITEMS];
  int   colid[ITEMS];
  if constexpr (PACKED) {
    static_assert(ITEMS % 4 == 0);
#pragma unroll
    for (int i = 0; i < ITEMS; i += 4) {
      const int col  = i * kWarpSize + lane * 4;
      float4    pack = load_router_scores4(input + base + col);
      if constexpr (BIASED) {
        pack = add_router_scores4(pack, load_router_scores4(bias_ptr + col));
      }
      choice[i]     = pack.x;
      choice[i + 1] = pack.y;
      choice[i + 2] = pack.z;
      choice[i + 3] = pack.w;
#pragma unroll
      for (int j = 0; j < 4; ++j) colid[i + j] = col + j;
    }
  } else {
#pragma unroll
    for (int i = 0; i < ITEMS; ++i) {
      const int   col = lane + i * kWarpSize;
      const float s   = (col < num_cols) ? to_float(input[base + col]) : -INFINITY;
      if (BIASED) {
        choice[i] = (col < num_cols) ? s + bias_ptr[col] : -INFINITY;
      } else {
        choice[i] = s;
      }
      colid[i] = col;
    }
  }

  float best_score = -INFINITY;
  int   best_col   = 0x7fffffff;
#pragma unroll
  for (int i = 0; i < ITEMS; ++i) {
    if (ranks_before(choice[i], colid[i], best_score, best_col)) {
      best_score = choice[i];
      best_col   = colid[i];
    }
  }
  warp_argmax(best_score, best_col);

  float output_value = 0.0f;
  int   output_col   = -1;
  for (int64_t rank = 0; rank < topk; ++rank) {
    float selected  = -INFINITY;
    float next_best = -INFINITY;
    int   next_col  = 0x7fffffff;
#pragma unroll
    for (int i = 0; i < ITEMS; ++i) {
      if (colid[i] == best_col) {
        selected  = BIASED ? to_float(input[base + best_col]) : choice[i];
        colid[i]  = 0x7fffffff;
        choice[i] = -INFINITY;
      } else if (ranks_before(choice[i], colid[i], next_best, next_col)) {
        next_best = choice[i];
        next_col  = colid[i];
      }
    }
    const int   owner = (PACKED ? best_col / 4 : best_col) & (kWarpSize - 1);
    const float value = __shfl_sync(kFullMask, selected, owner);

    if (lane == rank) {
      output_value = value;
      output_col   = best_col;
    }

    best_score = next_best;
    best_col   = next_col;
    if (rank + 1 < topk) warp_argmax(best_score, best_col);
  }
  if constexpr (OUT_MODE != kOutIndices) {
    if (renormalize) {
      output_value *= warp_weight_scale(output_value);
    }
  }
  if (lane < topk) {
    if constexpr (OUT_MODE != kOutIndices) out_values[row * topk + lane] = output_value;
    if constexpr (OUT_MODE != kOutValues) out_indices[row * topk + lane] = output_col;
  }
}

// A whole row fits in the warp, so sorting directly avoids the radix histogram.
template <typename T, int OUT_MODE, bool BIASED>
__global__ void topk_router_warp_sort_kernel(const void* __restrict__ input_ptr,
                                             const float* __restrict__ bias,
                                             void* __restrict__ values_ptr,
                                             void* __restrict__ indices_ptr,
                                             int64_t num_rows,
                                             int64_t num_cols,
                                             int64_t topk,
                                             bool    renormalize) {
  const int     lane = static_cast<int>(threadIdx.x);
  const int64_t row  = static_cast<int64_t>(blockIdx.x) * kWarpsPerCta + threadIdx.y;
  if (row >= num_rows) return;

  const T*       input  = static_cast<const T*>(input_ptr) + row * num_cols;
  const float    weight = lane < num_cols ? to_float(input[lane]) : 0.0f;
  const uint32_t key    = lane < num_cols ? float_to_ordered(BIASED ? weight + bias[lane] : weight) : 0u;
  const int      col    = warp_sort_by_score(key, lane, static_cast<int>(num_cols), lane);
  if constexpr (OUT_MODE != kOutIndices) {
    float value = __shfl_sync(kFullMask, weight, col);
    if (lane >= topk) value = 0.0f;
    if (renormalize) value *= warp_weight_scale(value);
    if (lane < topk) static_cast<float*>(values_ptr)[row * topk + lane] = value;
  }
  if constexpr (OUT_MODE != kOutValues) {
    if (lane < topk) static_cast<int32_t*>(indices_ptr)[row * topk + lane] = col;
  }
}

// ---------------------------------------------------------------------------
// Radix path: order not required.
// ---------------------------------------------------------------------------
template <typename T, int OUT_MODE, int ITEMS, bool BIASED, bool Finish>
__global__ void __launch_bounds__(kWarpSize* kWarpsPerCta, 14)
    topk_router_radix_kernel(const void* __restrict__ input_ptr,
                             const float* __restrict__ bias_ptr,
                             void* __restrict__ values_ptr,
                             void* __restrict__ indices_ptr,
                             int64_t num_rows,
                             int64_t num_cols,
                             int64_t topk,
                             bool    sorted,
                             bool    renormalize) {
  constexpr int       kItemsPerLane = ITEMS;
  __shared__ uint32_t hist[kWarpsPerCta][kBins];

  const int     lane = static_cast<int>(threadIdx.x);
  const int     warp = static_cast<int>(threadIdx.y);
  const int64_t row  = static_cast<int64_t>(blockIdx.x) * kWarpsPerCta + warp;
  if (row >= num_rows) {
    return;
  }

  const T*      input       = static_cast<const T*>(input_ptr);
  float*        out_values  = static_cast<float*>(values_ptr);
  int32_t*      out_indices = static_cast<int32_t*>(indices_ptr);
  const int64_t base        = row * num_cols;

  // Radix ranks by the key, which is the ordered (score + bias) when biased.
  // The emitted weight of a selected column is re-read from the input row
  // instead of being kept in a parallel register array: that array cost ITEMS
  // registers and lowered occupancy on the biased path, while k re-reads per
  // row are L2-hot. Without bias the weight is recovered from the key itself
  // (ordered_to_float).
  uint32_t key[kItemsPerLane];
#pragma unroll
  for (int i = 0; i < kItemsPerLane; ++i) {
    const int col = lane + i * kWarpSize;
    if (col < num_cols) {
      const float s = to_float(input[base + col]);
      key[i]        = float_to_ordered(BIASED ? s + bias_ptr[col] : s);
    } else {
      // Padding lanes get key 0, which is below every real finite score key.
      key[i] = 0u;
    }
  }

  uint32_t* warp_hist = hist[warp];

  uint32_t prefix   = 0;  // resolved high bits of the k-th largest key
  int      above    = 0;  // items strictly above that prefix
  int      needed   = static_cast<int>(topk);
  int      resolved = 0;  // number of resolved bits

#pragma unroll
  for (int pass = 0; pass < 4; ++pass) {
    const int shift = 24 - 8 * pass;
    for (int b = lane; b < kBins; b += kWarpSize) {
      warp_hist[b] = 0u;
    }
    __syncwarp();

    if (pass == 0) {
#pragma unroll
      for (int i = 0; i < kItemsPerLane; ++i) {
        atomicAdd(&warp_hist[key[i] >> 24], 1u);
      }
    } else {
#pragma unroll
      for (int i = 0; i < kItemsPerLane; ++i) {
        if ((key[i] >> (shift + 8)) == prefix) {
          atomicAdd(&warp_hist[(key[i] >> shift) & 0xffu], 1u);
        }
      }
    }
    __syncwarp();

    // Lane-local bin sums, then a suffix scan: C(L) counts every item in bins
    // at or above lane L's range. The cut lives in the highest lane that still
    // has at least `needed` items above it.
    const int first_bin = lane * kBinsPerLane;
    int       lane_sum  = 0;
#pragma unroll
    for (int b = 0; b < kBinsPerLane; ++b) {
      lane_sum += static_cast<int>(warp_hist[first_bin + b]);
    }
    const int      cum_incl  = warp_suffix_sum(lane_sum, lane);
    const unsigned has_cut   = __ballot_sync(kFullMask, cum_incl >= needed);
    const int      owner     = kWarpSize - 1 - __clz(static_cast<int>(has_cut));
    const int      acc_start = __shfl_sync(kFullMask, cum_incl - lane_sum, owner);

    int cut_digit = -1;
    int cut_above = 0;
    int cut_count = 0;
    {
      int acc = acc_start;
#pragma unroll
      for (int b = kBinsPerLane - 1; b >= 0; --b) {
        const int count = static_cast<int>(warp_hist[first_bin + b]);
        if (acc + count >= needed) {
          cut_digit = first_bin + b;
          cut_above = acc;
          cut_count = count;
          break;
        }
        acc += count;
      }
    }

    const int digit = __shfl_sync(kFullMask, cut_digit, owner);
    const int count = __shfl_sync(kFullMask, cut_count, owner);
    const int taken = __shfl_sync(kFullMask, cut_above, owner);

    above += taken;
    needed -= taken;
    prefix = (prefix << 8) | static_cast<uint32_t>(digit);
    resolved += 8;

    if (count == needed) {
      break;  // every item in this bin is selected
    }
  }

  const uint32_t threshold = prefix;
  const int      drop      = 32 - resolved;

  // All lanes have consumed the histogram. Reuse its first 32 words for
  // selected columns when an epilogue is requested, without more shared memory.
  constexpr bool finish = Finish;
  if constexpr (Finish) __syncwarp();
  // 1) Items strictly above the resolved prefix: arbitrary order.
  {
    int count_above = 0;
#pragma unroll
    for (int i = 0; i < kItemsPerLane; ++i) {
      count_above += ((key[i] >> drop) > threshold) ? 1 : 0;
    }
    int slot = warp_prefix_sum(count_above, lane) - count_above;
#pragma unroll
    for (int i = 0; i < kItemsPerLane; ++i) {
      const int col = lane + i * kWarpSize;
      if ((key[i] >> drop) > threshold) {
        if (finish) warp_hist[slot] = col;
        if (!finish && OUT_MODE != kOutIndices) {
          out_values[row * topk + slot] = BIASED ? to_float(input[base + col]) : ordered_to_float(key[i]);
        }
        if (!finish && OUT_MODE != kOutValues) {
          out_indices[row * topk + slot] = col;
        }
        ++slot;
      }
    }
  }

  // 2) Items sharing the prefix: only `remaining` of them are selected. If the
  //    prefix already pins the selection exactly, emit them in any order;
  //    otherwise take the smallest columns one round at a time.
  const int remaining = static_cast<int>(topk) - above;
  if (remaining > 0) {
    unsigned equal_columns = 0;
#pragma unroll
    for (int i = 0; i < kItemsPerLane; ++i) {
      equal_columns |= static_cast<unsigned>((key[i] >> drop) == threshold) << i;
    }
    const int count_equal  = __popc(equal_columns);
    const int prefix_equal = warp_prefix_sum(count_equal, lane);
    const int lane_start   = prefix_equal - count_equal;
    const int total_equal  = __shfl_sync(kFullMask, prefix_equal, kWarpSize - 1);

    if (total_equal == remaining) {
      int slot = above + lane_start;
#pragma unroll
      for (int i = 0; i < kItemsPerLane; ++i) {
        const int col = lane + i * kWarpSize;
        if ((key[i] >> drop) == threshold) {
          if (finish) warp_hist[slot] = col;
          if (!finish && OUT_MODE != kOutIndices) {
            out_values[row * topk + slot] = BIASED ? to_float(input[base + col]) : ordered_to_float(key[i]);
          }
          if (!finish && OUT_MODE != kOutValues) {
            out_indices[row * topk + slot] = col;
          }
          ++slot;
        }
      }
    } else {
      // Each iteration covers the next 32 columns. One ballot describes
      // their tie ranks, preserving column order across lanes and iterations.
      const unsigned lower_lanes = (1u << lane) - 1u;
      int            emitted     = 0;
#pragma unroll 1
      for (int i = 0; i < kItemsPerLane && emitted < remaining; ++i) {
        const bool     equal = (equal_columns & (1u << i)) != 0;
        const unsigned ties  = __ballot_sync(kFullMask, equal);
        const int      rank  = emitted + __popc(ties & lower_lanes);
        if (equal && rank < remaining) {
          const int slot = above + rank;
          const int col  = lane + i * kWarpSize;
          if (finish) warp_hist[slot] = col;
          if (!finish && OUT_MODE != kOutIndices) {
            out_values[row * topk + slot] = BIASED ? to_float(input[base + col]) : ordered_to_float(threshold);
          }
          if (!finish && OUT_MODE != kOutValues) {
            out_indices[row * topk + slot] = col;
          }
        }
        emitted += __popc(ties);
      }
    }
  }
  if (finish)
    finish_router<T, OUT_MODE, BIASED>(input,
                                       bias_ptr,
                                       out_values,
                                       out_indices,
                                       warp_hist,
                                       base,
                                       row,
                                       static_cast<int>(topk),
                                       lane,
                                       sorted,
                                       renormalize);
}

}  // namespace

void topk_router(ffi::TensorView                input,
                 ffi::Optional<ffi::TensorView> bias,
                 ffi::Optional<ffi::TensorView> values,
                 ffi::Optional<ffi::TensorView> indices,
                 int64_t                        topk,
                 bool                           sorted,
                 bool                           renormalize) {
  CHECK_INPUT(input);
  CHECK_DIM(2, input);
  const int64_t input_dtype = encode_dlpack_dtype(input.dtype());
  TVM_FFI_ICHECK(input_dtype == float32_code || input_dtype == float16_code || input_dtype == bfloat16_code)
      << "topk_router only supports fp32/fp16/bf16 scores";

  const int64_t num_rows = input.size(0);
  const int64_t num_cols = input.size(1);
  TVM_FFI_ICHECK(num_cols > 0 && num_cols <= kMaxCols)
      << "topk_router supports 0 < num_cols <= " << kMaxCols << ", got " << num_cols;
  TVM_FFI_ICHECK(topk > 0 && topk <= kMaxTopK && topk <= num_cols)
      << "topk_router supports 0 < topk <= min(" << kMaxTopK << ", num_cols), got " << topk
      << " for num_cols=" << num_cols;
  TVM_FFI_ICHECK(values.has_value() || indices.has_value()) << "topk_router requires at least one of values/indices";
  TVM_FFI_ICHECK(!renormalize || values.has_value()) << "topk_router renormalize requires the values output";

  // Optional per-expert correction bias: selection ranks on (score + bias) while
  // the emitted weight stays the unbiased score. One fp32 row of length num_cols.
  const float* bias_ptr = nullptr;
  if (bias.has_value()) {
    CHECK_INPUT(bias.value());
    CHECK_INPUT_TYPE(bias.value(), dl_float32);
    CHECK_DEVICE(bias.value(), input);
    const auto& bias_view = bias.value();
    TVM_FFI_ICHECK(bias_view.ndim() == 1 && bias_view.size(0) == num_cols)
        << "topk_router bias must be a contiguous fp32 vector of length num_cols";
    bias_ptr = static_cast<const float*>(bias_view.data_ptr());
  }

  if (values.has_value()) {
    CHECK_INPUT(values.value());
    CHECK_DIM(2, values.value());
    CHECK_INPUT_TYPE(values.value(), dl_float32);
    CHECK_DEVICE(values.value(), input);
    TVM_FFI_ICHECK_EQ(values.value().size(0), num_rows);
    TVM_FFI_ICHECK_EQ(values.value().size(1), topk);
  }
  if (indices.has_value()) {
    CHECK_INPUT(indices.value());
    CHECK_DIM(2, indices.value());
    CHECK_INPUT_TYPE(indices.value(), dl_int32);
    CHECK_DEVICE(indices.value(), input);
    TVM_FFI_ICHECK_EQ(indices.value().size(0), num_rows);
    TVM_FFI_ICHECK_EQ(indices.value().size(1), topk);
  }

  if (num_rows == 0) {
    return;
  }

  ffi::MUSADeviceGuard device_guard(input.device().device_id);
  const musaStream_t   stream = get_current_stream();

  void* values_ptr  = values.has_value() ? values.value().data_ptr() : nullptr;
  void* indices_ptr = indices.has_value() ? indices.value().data_ptr() : nullptr;

  const int out_mode = values.has_value() ? (indices.has_value() ? kOutBoth : kOutValues) : kOutIndices;

  const dim3    block_dim(kWarpSize, kWarpsPerCta);
  const int64_t num_blocks = (num_rows + kWarpsPerCta - 1) / kWarpsPerCta;

  // Each lane owns ceil(num_cols / warp) columns. Templating on that count lets
  // typical MoE shapes (num_cols <= 256) skip the fixed 32-iteration loop and
  // only touch the columns that exist. The buckets are tight on purpose: every
  // padding lane still performs one shared-memory atomic in the first radix
  // pass, so e.g. 384 columns cost 128 wasted atomics per row with items=16 but
  // none with items=12, and 894 columns cost 2 instead of 130 with items=28.
  int items;
  if (num_cols <= 32) {
    items = 1;
  } else if (num_cols <= 64) {
    items = 2;
  } else if (num_cols <= 128) {
    items = 4;
  } else if (num_cols <= 256) {
    items = 8;
  } else if (num_cols <= 384) {
    items = 12;
  } else if (num_cols <= 512) {
    items = 16;
  } else if (num_cols <= 640) {
    items = 20;
  } else if (num_cols <= 768) {
    items = 24;
  } else if (num_cols <= 896) {
    items = 28;
  } else {
    items = 32;
  }

  const bool biased = bias_ptr != nullptr;
  // The four adjacent scores per lane require every row and the optional
  // bias to be aligned. Contiguous tensor views can still have storage offsets.
  const bool packed_small = ((num_cols == 256 && (biased || topk >= 2)) || (num_cols == 128 && biased && topk == 4)) &&
                            (reinterpret_cast<uintptr_t>(input.data_ptr()) & 15u) == 0 &&
                            (reinterpret_cast<uintptr_t>(bias_ptr) & 15u) == 0;
  // For 17-32 columns the network uses all five warp stages, so keep argmax
  // for K <= 4 and radix for full-row output without an epilogue.
  const bool warp_sort =
      num_cols <= kWarpSize && topk > 2 && (num_cols <= 16 || (topk > 4 && (topk < num_cols || sorted || renormalize)));

  // Dispatch: {kernel} x {input dtype} x {output mode} x {items per lane} x
  // {biased}. renormalize stays a runtime arg: it is a uniform one-shot epilogue
  // with no register-array cost, so templating it would only double compile time.
#define LAUNCH_ONE(KERNEL, TYPE, MODE, ITEMS, BIASED)                                                          \
  do {                                                                                                         \
    if (ITEMS == 1 && warp_sort) {                                                                             \
      topk_router_warp_sort_kernel<TYPE, MODE, BIASED><<<num_blocks, block_dim, 0, stream>>>(                  \
          input.data_ptr(), bias_ptr, values_ptr, indices_ptr, num_rows, num_cols, topk, renormalize);         \
    } else if (topk <= 2 || (num_cols <= 256 && topk <= 4)) {                                                  \
      if constexpr (ITEMS == 4 || ITEMS == 8) {                                                                \
        if (packed_small) {                                                                                    \
          topk_router_small_kernel<TYPE, MODE, ITEMS, BIASED, true><<<num_blocks, block_dim, 0, stream>>>(     \
              input.data_ptr(), bias_ptr, values_ptr, indices_ptr, num_rows, num_cols, topk, renormalize);     \
          break;                                                                                               \
        }                                                                                                      \
      }                                                                                                        \
      topk_router_small_kernel<TYPE, MODE, ITEMS, BIASED><<<num_blocks, block_dim, 0, stream>>>(               \
          input.data_ptr(), bias_ptr, values_ptr, indices_ptr, num_rows, num_cols, topk, renormalize);         \
    } else if (sorted || renormalize) {                                                                        \
      KERNEL<TYPE, MODE, ITEMS, BIASED, true><<<num_blocks, block_dim, 0, stream>>>(                           \
          input.data_ptr(), bias_ptr, values_ptr, indices_ptr, num_rows, num_cols, topk, sorted, renormalize); \
    } else {                                                                                                   \
      KERNEL<TYPE, MODE, ITEMS, BIASED, false><<<num_blocks, block_dim, 0, stream>>>(                          \
          input.data_ptr(), bias_ptr, values_ptr, indices_ptr, num_rows, num_cols, topk, false, false);        \
    }                                                                                                          \
  } while (0)

#define LAUNCH_BIAS(KERNEL, TYPE, MODE, ITEMS)      \
  do {                                              \
    if (biased) {                                   \
      LAUNCH_ONE(KERNEL, TYPE, MODE, ITEMS, true);  \
    } else {                                        \
      LAUNCH_ONE(KERNEL, TYPE, MODE, ITEMS, false); \
    }                                               \
  } while (0)

#define LAUNCH_ITEMS(KERNEL, TYPE, MODE)   \
  do {                                     \
    if (items == 1) {                      \
      LAUNCH_BIAS(KERNEL, TYPE, MODE, 1);  \
    } else if (items == 2) {               \
      LAUNCH_BIAS(KERNEL, TYPE, MODE, 2);  \
    } else if (items == 4) {               \
      LAUNCH_BIAS(KERNEL, TYPE, MODE, 4);  \
    } else if (items == 8) {               \
      LAUNCH_BIAS(KERNEL, TYPE, MODE, 8);  \
    } else if (items == 12) {              \
      LAUNCH_BIAS(KERNEL, TYPE, MODE, 12); \
    } else if (items == 16) {              \
      LAUNCH_BIAS(KERNEL, TYPE, MODE, 16); \
    } else if (items == 20) {              \
      LAUNCH_BIAS(KERNEL, TYPE, MODE, 20); \
    } else if (items == 24) {              \
      LAUNCH_BIAS(KERNEL, TYPE, MODE, 24); \
    } else if (items == 28) {              \
      LAUNCH_BIAS(KERNEL, TYPE, MODE, 28); \
    } else {                               \
      LAUNCH_BIAS(KERNEL, TYPE, MODE, 32); \
    }                                      \
  } while (0)

#define LAUNCH_MODE(KERNEL, TYPE)              \
  do {                                         \
    if (out_mode == kOutBoth) {                \
      LAUNCH_ITEMS(KERNEL, TYPE, kOutBoth);    \
    } else if (out_mode == kOutIndices) {      \
      LAUNCH_ITEMS(KERNEL, TYPE, kOutIndices); \
    } else {                                   \
      LAUNCH_ITEMS(KERNEL, TYPE, kOutValues);  \
    }                                          \
  } while (0)

#define LAUNCH_KERNEL(KERNEL)                 \
  do {                                        \
    if (input_dtype == float32_code) {        \
      LAUNCH_MODE(KERNEL, float);             \
    } else if (input_dtype == float16_code) { \
      LAUNCH_MODE(KERNEL, float16_t);         \
    } else {                                  \
      LAUNCH_MODE(KERNEL, bfloat16_t);        \
    }                                         \
  } while (0)

  LAUNCH_KERNEL(topk_router_radix_kernel);

#undef LAUNCH_KERNEL
#undef LAUNCH_MODE
#undef LAUNCH_ITEMS
#undef LAUNCH_BIAS
#undef LAUNCH_ONE

  MATE_CHECK_MUSA_KERNEL_LAUNCH();
}

TVM_FFI_DLL_EXPORT_TYPED_FUNC(run, topk_router);
