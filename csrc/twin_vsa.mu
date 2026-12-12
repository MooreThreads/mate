// SPDX-License-Identifier: Apache-2.0
// TwinVSA, MP31 BF16 forward. One group of four squads serves two Q64 rows.
// The planner changes the order of work, never the set of keys per query.
#include <musa_bf16.h>
#include <musa_runtime.h>
#include <sqmma.h>
#include <stdint.h>

#include <cmath>
#include <type_traits>

#include "op_utils.hpp"

namespace {
using BF     = __mt_bfloat16;
using Shared = signed char __attribute__((address_space(3)));
using Global = signed char __attribute__((address_space(1)));
using Float4 = float __attribute__((ext_vector_type(4)));

constexpr int   HeadDim = 128, Rows = 64, Panel = Rows * HeadDim;
constexpr int   HalfPanel    = Panel / 2;
constexpr int   LowKeyIssuer = 0, ValueIssuer = 128;
constexpr float DefaultLogitScale = 0.12751743082460417f;

__device__ __forceinline__ int descriptor(const BF *tile, int leading_stride) {
  return (__cvta_generic_to_shared(tile) & 0x3ffff) | (leading_stride << 18) | (1 << 21);
}

template <int Width, class Packed>
__device__ __forceinline__ void pack_probabilities(Packed &dst, Float4 values, int start) {
  const auto bf16x4 = __musa_mul_bff_bst4_sv(1.0f, values);
  const auto pair   = __builtin_bit_cast(uint2, bf16x4);
  if (start == 0) {
    dst.x = pair.x;
    dst.y = pair.y;
  } else if constexpr (Width == 64) {
    dst.z = pair.x;
    dst.w = pair.y;
  }
}

template <int Width>
__device__ __forceinline__ BF *probability_vector(BF *p, int row, int lane) {
  constexpr int columns_per_lane = Width / 8;
  int           column           = lane * columns_per_lane;
  int           vector           = (row * Width + column) / 8;
  return p + (vector ^ ((vector >> 4) & 15)) * 8 + column % 8;
}

template <int Kind>  // 0: KeyPersist, 2: ValuePersist
__device__ __forceinline__ void load_panel_kind(int barrier, BF *dst, const BF *src, int bytes) {
  auto shared = reinterpret_cast<Shared *>(__cvta_generic_to_shared(dst));
  auto global = reinterpret_cast<Global *>(reinterpret_cast<unsigned long long>(src));
  __musa_async_add_trans(barrier, bytes);
  __musa_async_arrive(barrier);
  constexpr int cache_none = 0, persist = 3;
  if constexpr (Kind == 2)
    __musa_tme_ld_blk(shared, global, bytes, barrier, 2, 3, 1, 128, cache_none, persist);
  else
    __musa_tme_ld_blk(shared, global, bytes, barrier, 0, 3, 1, 128, cache_none, persist);
}

__device__ __forceinline__ int full_k_bytes(int entry) {
  int valid = (entry & 63) + 1;
  if (valid <= 39) return 8192 + 7680;
  if (valid <= 55) return 8192 + 7936;
  return 16384;
}

__device__ __forceinline__ float add_bf16x2_sq(float acc, uint32_t u) {
  float a = __uint_as_float(u << 16);
  float b = __uint_as_float(u & 0xffff0000u);
  return fmaf(a, a, fmaf(b, b, acc));
}

__device__ __forceinline__ bool check_v_u32(uint32_t u) {
  uint32_t lo = u & 0x7fffu, hi = (u >> 16) & 0x7fffu;
  return (lo <= 0x4b80u) && (hi <= 0x4b80u);
}

__device__ __forceinline__ uint4 load_u4_safe(const BF *base, size_t elem_off, bool aligned16) {
  const BF *p = base + elem_off;
  if (aligned16) return *reinterpret_cast<const uint4 *>(p);
  const uint32_t *p32 = reinterpret_cast<const uint32_t *>(p);
  if ((reinterpret_cast<uintptr_t>(p) & 3u) == 0u) return uint4{p32[0], p32[1], p32[2], p32[3]};
  const uint16_t *p16 = reinterpret_cast<const uint16_t *>(p);
  return uint4{uint32_t(p16[0]) | (uint32_t(p16[1]) << 16),
               uint32_t(p16[2]) | (uint32_t(p16[3]) << 16),
               uint32_t(p16[4]) | (uint32_t(p16[5]) << 16),
               uint32_t(p16[6]) | (uint32_t(p16[7]) << 16)};
}

__global__ __launch_bounds__(256) void prepare_k_coalesced(const BF *__restrict__ q,
                                                           const BF *__restrict__ k,
                                                           const BF *__restrict__ v,
                                                           const int *__restrict__ sizes,
                                                           BF *__restrict__ pk,
                                                           int *__restrict__ flags,
                                                           int blocks) {
  __shared__ __align__(128) uint4 s_pk[1024];
  const int                       b = blockIdx.x, h = blockIdx.y;
  const int                       tid       = threadIdx.x;
  const int                       r_in_step = tid >> 4;
  const int                       c_vec     = tid & 15;
  const int                       seg       = c_vec >> 3;
  const int                       vec       = c_vec & 7;
  const int                       len       = min(64, max(0, sizes[b]));
  const size_t                    base_el   = (static_cast<size_t>(h) * blocks + b) * Panel;

  const bool qa16 = ((reinterpret_cast<uintptr_t>(q) & 15u) == 0u);
  const bool ka16 = ((reinterpret_cast<uintptr_t>(k) & 15u) == 0u);
  const bool va16 = ((reinterpret_cast<uintptr_t>(v) & 15u) == 0u);

  bool      all_ok  = true;
  const int n_steps = (len > 32) ? 4 : 2;

  for (int s = 0; s < n_steps; ++s) {
    int   row = s * 16 + r_in_step;
    uint4 q4 = {}, k4 = {}, v4 = {};
    if (row < len) {
      size_t el = base_el + (row * 16 + c_vec) * 8;
      q4        = load_u4_safe(q, el, qa16);
      k4        = load_u4_safe(k, el, ka16);
      v4        = load_u4_safe(v, el, va16);
    }
    if (len > 32) {
      int kr                                  = (row & 7) * 8 + (row >> 3);
      int x                                   = kr * 8 + vec;
      s_pk[seg * 512 + (x ^ ((x >> 4) & 15))] = k4;
    } else {
      int kr                                  = (row & 3) * 8 + (row >> 2);
      int x                                   = kr * 8 + vec;
      s_pk[seg * 256 + (x ^ ((x >> 4) & 15))] = k4;
    }
    float q2 = add_bf16x2_sq(add_bf16x2_sq(add_bf16x2_sq(add_bf16x2_sq(0.f, q4.x), q4.y), q4.z), q4.w);
    float k2 = add_bf16x2_sq(add_bf16x2_sq(add_bf16x2_sq(add_bf16x2_sq(0.f, k4.x), k4.y), k4.z), k4.w);
#pragma unroll
    for (int bit = 1; bit < 16; bit <<= 1) {
      q2 += __shfl_xor_sync(0xffffffffu, q2, bit, 16);
      k2 += __shfl_xor_sync(0xffffffffu, k2, bit, 16);
    }
    bool vok = check_v_u32(v4.x) && check_v_u32(v4.y) && check_v_u32(v4.z) && check_v_u32(v4.w);
    all_ok   = all_ok && (q2 <= 384.0f) && (k2 <= 384.0f) && vok;
  }
  __syncthreads();

  uint4    *dst_pk = reinterpret_cast<uint4 *>(pk + base_el);
  const int out_u4 = (len > 32) ? 1024 : 512;
  for (int i = tid; i < out_u4; i += 256) dst_pk[i] = s_pk[i];

  int            wok = __all_sync(0xffffffffu, all_ok);
  __shared__ int s_wok[8];
  if ((tid & 31) == 0) s_wok[tid >> 5] = wok;
  __syncthreads();
  if (tid == 0)
    flags[h * blocks + b] = s_wok[0] & s_wok[1] & s_wok[2] & s_wok[3] & s_wok[4] & s_wok[5] & s_wok[6] & s_wok[7];
}

__global__ __launch_bounds__(256) void reduce_bounds_kernel(const BF *__restrict__ v,
                                                            const int *__restrict__ flags,
                                                            int *__restrict__ safe,
                                                            int blocks) {
  const int  h        = blockIdx.x;
  const bool v_tme_ok = ((reinterpret_cast<uintptr_t>(v) & 15u) == 0u);
  int        ok       = v_tme_ok ? 1 : 0;
  for (int i = threadIdx.x; i < blocks; i += 256) ok &= flags[h * blocks + i];
  int            wok = __all_sync(0xffffffffu, ok != 0);
  __shared__ int s_w[8];
  if ((threadIdx.x & 31) == 0) s_w[threadIdx.x >> 5] = wok;
  __syncthreads();
  if (threadIdx.x == 0) safe[h] = s_w[0] & s_w[1] & s_w[2] & s_w[3] & s_w[4] & s_w[5] & s_w[6] & s_w[7];
}

// Bitsets keep candidate traffic independent of top-k. Each pass uses a
// fixed grid so a changed mask never needs a device count on the host.
constexpr int Free      = -1;
constexpr int Secondary = -2;
constexpr int Window    = 512;

__global__ void make_bits(const uint8_t *mask, const int *sizes, uint32_t *bits, int *mate, int n, int words) {
  int r    = blockIdx.x;
  int lane = threadIdx.x & 31;
  for (int w = threadIdx.x / 32; w < words; w += blockDim.x / 32) {
    int  k   = w * 32 + lane;
    bool hit = k < n && sizes[k] > 0 && mask[size_t(r) * n + k] != 0;
    auto val = __ballot_sync(0xffffffffu, hit);
    if (!lane) bits[r * words + w] = val;
  }
  if (!threadIdx.x) mate[r] = Free;
}

// A warp scores a candidate with popcount of the intersection. Prefer
// nearby rows on ties. The shifted pass can cross the first window edge.
__global__ void choose(const uint32_t *bits, const int *mate, int *best, int n, int words, int shift) {
  const int row = blockIdx.x, i = row % n, base = row - i;
  if (mate[row] != Free) {
    if (!threadIdx.x) best[row] = -1;
    return;
  }
  const int       lo   = (i + shift) / Window * Window - shift;
  const int       lane = threadIdx.x % 32, warp = threadIdx.x / 32;
  const uint32_t *src = bits + row * words;
  uint32_t        q[4];
#pragma unroll
  for (int w = 0; w < 4; ++w) q[w] = lane + w * 32 < words ? src[lane + w * 32] : 0;
  int best_score = 0, partner = -1;
  for (int j = max(0, lo) + warp; j < min(n, lo + Window); j += 8) {
    if (i == j || mate[base + j] != Free) continue;
    const uint32_t *dst   = bits + (base + j) * words;
    int             score = 0;
#pragma unroll
    for (int w = 0; w < 4; ++w) {
      if (lane + w * 32 < words) score += __popc(q[w] & dst[lane + w * 32]);
    }
#pragma unroll
    for (int d = 16; d; d /= 2) score += __shfl_down_sync(0xffffffffu, score, d);
    if (!lane && score > 0) {
      int rank = score * Window - abs(j - i);
      if (rank > best_score) {
        best_score = rank;
        partner    = base + j;
      }
    }
  }
  __shared__ int scores[8], ids[8];
  if (!lane) {
    scores[warp] = best_score;
    ids[warp]    = partner;
  }
  __syncthreads();
  if (!threadIdx.x) {
    for (int t = 1; t < 8; ++t) {
      if (scores[t] > best_score) {
        best_score = scores[t];
        partner    = ids[t];
      }
    }
    best[row] = partner;
  }
}

// Accept mutual choices first. A greedy claimant reserves the lower row
// first and releases it if the partner has already been taken.
template <bool Mutual>
__global__ void match_rows(const int *best, int *mate, int rows) {
  int a = blockIdx.x * blockDim.x + threadIdx.x;
  if (a >= rows) return;
  int b = best[a];
  if (b < 0) return;
  if constexpr (Mutual) {
    if (best[b] == a) mate[a] = a < b ? b : Secondary;
  } else {
    int lo = min(a, b), hi = max(a, b);
    if (atomicCAS(mate + lo, Free, hi) == Free && atomicCAS(mate + hi, Free, Secondary) != Free)
      atomicExch(mate + lo, Free);
  }
}

// One warp per row. Each selected K tile appears once in the union.
// Bits [11:8] authorize the two squads for each row independently.
// Wide keys precede narrow keys for the two SQMMA shapes.
__global__ void encode(
    const uint32_t *bits, const int *mate, const int *sizes, int *entries, int *jobs, int n, int words) {
  int a = blockIdx.x, b = mate[a], lane = threadIdx.x;
  if (b == Secondary) return;
  int head   = a / n;
  int offset = a * n;
  int count = 0, boundary = 0;
  for (int pass = 0; pass < 2; ++pass) {
    for (int w = 0; w < words; ++w) {
      unsigned x = bits[a * words + w], y = b >= 0 ? bits[b * words + w] : 0;
      int      tile   = w * 32 + lane;
      int      length = tile < n ? min(64, sizes[tile]) : 0;
      int      routes = ((x >> lane) & 1) * 3 | ((y >> lane) & 1) * 12;
      bool     emit   = routes && length > 0 && (length <= 32) == (pass == 1);
      unsigned active = __ballot_sync(0xffffffffu, emit);
      if (emit) {
        int pos               = count + __popc(active & ((1u << lane) - 1));
        entries[offset + pos] = (tile << 13) | (routes << 8) | (length - 1);
      }
      count += __popc(active);
    }
    if (pass == 0) boundary = count;
  }
  if (!lane) {
    int *job = jobs + a * 8;
    job[0] = job[1] = a;
    job[2] = job[3] = b;
    job[4]          = (32 << 8) | (32 << 24);
    job[5]          = offset;
    job[6]          = boundary | (count << 16);
    job[7]          = head;
  }
}

__device__ __forceinline__ uint4 load_squad_q_swz(
    const BF *q_global, int global_row, int r_base, int valid_rows, int seg, int local_swz, bool aligned16) {
  int x   = local_swz ^ ((local_swz >> 4) & 15);
  int r   = r_base + (x >> 3);
  int vec = x & 7;
  if (global_row < 0 || r >= valid_rows) return uint4{0, 0, 0, 0};
  const size_t el = (static_cast<size_t>(global_row) * Rows + r) * HeadDim + (seg * 8 + vec) * 8;
  return load_u4_safe(q_global, el, aligned16);
}

__global__ __launch_bounds__(512, 2) void twin_vsa_4squad_96k(const BF *__restrict__ q,
                                                              const BF *__restrict__ pk,
                                                              const BF *__restrict__ v,
                                                              const int *__restrict__ sizes,
                                                              const int *__restrict__ jobs,
                                                              const int *__restrict__ flat_ids,
                                                              BF *__restrict__ out,
                                                              const int *__restrict__ mate,
                                                              int blocks,
                                                              const int *__restrict__ safe) {
  extern __shared__ __align__(256) BF dyn_smem[];
  BF                                 *q_smem = dyn_smem;                   // 32 KB
  BF                                 *p_smem = dyn_smem + 4 * HalfPanel;   // 16 KB
  BF                                 *k_smem = dyn_smem + 6 * HalfPanel;   // 32 KB (Ping-Pong K[0], K[1])
  BF                                 *v_smem = dyn_smem + 10 * HalfPanel;  // 16 KB

  if (mate[blockIdx.x] == Secondary) return;
  const int head = jobs[blockIdx.x * 8 + 7] & 0xffff;
  if (safe && !safe[head]) return;

  const int tid = threadIdx.x, lane = tid & 7;
  const int squad4       = tid >> 7;
  const int row_in_squad = (tid >> 3) & 15;

  const unsigned bt       = static_cast<unsigned>(jobs[blockIdx.x * 8 + 6]);
  const int      boundary = static_cast<int>(bt & 0xffffu);
  const int      tiles    = static_cast<int>(bt >> 16);

  // The caller zero-initializes empty rows and query padding.
  if (tiles == 0) return;
  constexpr int KeyEven = 1, ValRdy = 2, KeyOdd = 7;
  __musa_async_bar_record(10);
  if (tid == 0) {
    __musa_async_init_arrival(KeyEven, 1, 0);
    __musa_async_init_arrival(ValRdy, 1, 0);
    __musa_async_init_arrival(KeyOdd, 1, 0);
  }

  {
    BF        *my_q_smem = q_smem + squad4 * (32 * 128);
    const int  squad_tid = tid & 127;
    const int  my_q_row  = jobs[blockIdx.x * 8 + squad4];
    const int  my_r_base = (static_cast<unsigned>(jobs[blockIdx.x * 8 + 4]) >> (squad4 * 8)) & 0xffu;
    const int  my_q_val  = (my_q_row >= 0) ? sizes[my_q_row - head * blocks] : 0;
    const bool qa16      = ((reinterpret_cast<uintptr_t>(q) & 15u) == 0u);
    uint4     *qu4       = reinterpret_cast<uint4 *>(my_q_smem);
    int        l0 = squad_tid, l1 = squad_tid + 128;
    qu4[l0]       = load_squad_q_swz(q, my_q_row, my_r_base, my_q_val, 0, l0, qa16);
    qu4[l1]       = load_squad_q_swz(q, my_q_row, my_r_base, my_q_val, 0, l1, qa16);
    qu4[256 + l0] = load_squad_q_swz(q, my_q_row, my_r_base, my_q_val, 1, l0, qa16);
    qu4[256 + l1] = load_squad_q_swz(q, my_q_row, my_r_base, my_q_val, 1, l1, qa16);
  }

  for (int i = tid; i < Panel / 8; i += 512) reinterpret_cast<uint4 *>(v_smem)[i] = uint4{};
  if (tid < 4 * 32) {
    int kp = tid >> 5, kv = tid & 31;
    reinterpret_cast<uint4 *>(k_smem + (kp + 1) * HalfPanel)[kv - 32] = uint4{};
  }
  __musa_syncthreads_lm();

  const int *__restrict__ selected = flat_ids + jobs[blockIdx.x * 8 + 5];
  const size_t head_elems_64       = static_cast<size_t>(head) * blocks * Panel;
  if (tid == LowKeyIssuer && tiles > 0) {
    int    e0     = selected[0];
    size_t bo     = static_cast<size_t>(static_cast<unsigned>(e0) & ~(Panel - 1u));
    int    kbytes = (boundary == 0) ? int(HalfPanel * sizeof(BF)) : full_k_bytes(e0);
    load_panel_kind<0>(KeyEven, k_smem, pk + head_elems_64 + bo, kbytes);
  }

  const int qa = descriptor(q_smem + squad4 * (32 * 128), 5);
  const int qb = qa + 4096;

  const int   vd     = (__cvta_generic_to_shared(v_smem) & 0x3ffff) | (6 << 18) | (2 << 21);
  const float lscale = DefaultLogitScale;

  int   output_frag[32] = {};
  float mass[2]         = {};

  auto consume = [&](auto width_tag, int begin, int end) {
    constexpr int width    = decltype(width_tag)::value;
    constexpr int per_lane = width / 8;
    using Packed           = std::conditional_t<width == 32, uint2, uint4>;
    const int pd           = descriptor(p_smem + squad4 * 2048, width == 32 ? 4 : 5);

    auto step_tile = [&](auto bank_tag, int j) {
      constexpr int low_slot = decltype(bank_tag)::value;
      BF           *low_key  = k_smem + low_slot * Panel;
      const int     ka       = descriptor(low_key, 5);
      const int     kb       = descriptor(width == 64 ? (low_key + HalfPanel) : (low_key + 32 * 64), 5);

      const int entry = selected[j];
      if (tid == ValueIssuer) {
        size_t bo = static_cast<size_t>(static_cast<unsigned>(entry) & ~(Panel - 1u));
        load_panel_kind<2>(ValRdy, v_smem, v + head_elems_64 + bo, ((entry & 63) + 1) * HeadDim * sizeof(BF));
      }

      const bool my_active = ((entry >> (8 + squad4)) & 1) != 0;
      const int  valid     = (entry & 63) + 1;

      if (low_slot)
        __musa_async_wait(KeyOdd, (j >> 1) & 1);
      else
        __musa_async_wait(KeyEven, (j >> 1) & 1);

      int scores[2 * per_lane];
      if (my_active) {
        if constexpr (width == 32) {
          __musa_sqmma_m32n32_mma(scores, &qa, &ka, scores, 0, 1, 0, 0, 0, 0, 64, 3);
          __musa_sqmma_m32n32_mma(scores, &qb, &kb, scores, 0, 1, 0, 0, 1, 0, 64, 3);
        } else {
          __musa_sqmma_m32n64_mma(scores, &qa, &ka, scores, 0, 1, 0, 0, 0, 0, 64, 3);
          __musa_sqmma_m32n64_mma(scores, &qb, &kb, scores, 0, 1, 0, 0, 1, 0, 64, 3);
        }
      }

      {
        // Issue K[j+1] before the SQMMA wait to overlap the next TME load.
        if (tid == LowKeyIssuer && j + 1 < tiles) {
          int    ne     = selected[j + 1];
          size_t bo     = static_cast<size_t>(static_cast<unsigned>(ne) & ~(Panel - 1u));
          bool   nr     = (width == 32) || (j + 1 == boundary);
          int    kbytes = nr ? int(HalfPanel * sizeof(BF)) : full_k_bytes(ne);
          load_panel_kind<0>(
              low_slot ? KeyEven : KeyOdd, k_smem + (low_slot ^ 1) * Panel, pk + head_elems_64 + bo, kbytes);
        }
      }

      if (my_active) {
        __musa_sqmma_wait();
      }

      if (my_active) {
        BF *sp = p_smem + squad4 * 2048;
#pragma unroll
        for (int band = 0; band < 2; ++band) {
          Packed p_pack;
          float  lmass = mass[band];
#pragma unroll
          for (int s = 0; s < per_lane; s += 4) {
            Float4 exps, vals;
#pragma unroll
            for (int i = 0; i < 4; ++i) exps[i] = __int_as_float(scores[band * per_lane + s + i]) * lscale;
#pragma unroll
            for (int i = 0; i < 4; ++i) vals[i] = __musa_exp2_f(exps[i]);
#pragma unroll
            for (int i = 0; i < 4; ++i) {
              float w = __int_as_float(__float_as_int(vals[i]) & -int(lane * per_lane + s + i < valid));
              lmass += w;
              vals[i] = w;
            }
            pack_probabilities<width>(p_pack, vals, s);
          }
          mass[band]                                                                                 = lmass;
          *reinterpret_cast<Packed *>(probability_vector<width>(sp, row_in_squad + band * 16, lane)) = p_pack;
        }
      }

      __musa_async_wait(ValRdy, j & 1);
      __musa_syncthreads_lm();

      if (my_active) {
        __musa_sqmma_m32n128_mma(output_frag, &pd, &vd, output_frag, 0, 0, 0, 0, 1, 0, width, 3);
        __musa_sqmma_wait();
      }
      __musa_syncthreads_lm();
    };

    int j = begin;
    if (j < end && (j & 1)) step_tile(std::integral_constant<int, 1>{}, j++);
    for (; j + 1 < end; j += 2) {
      step_tile(std::integral_constant<int, 0>{}, j);
      step_tile(std::integral_constant<int, 1>{}, j + 1);
    }
    if (j < end) step_tile(std::integral_constant<int, 0>{}, j);
  };

  consume(std::integral_constant<int, 64>{}, 0, boundary);
  consume(std::integral_constant<int, 32>{}, boundary, tiles);

  const int my_q_row = jobs[blockIdx.x * 8 + squad4];
  if (my_q_row < 0) return;
  const int my_r_base = (static_cast<unsigned>(jobs[blockIdx.x * 8 + 4]) >> (squad4 * 8)) & 0xffu;
#pragma unroll
  for (int band = 0; band < 2; ++band) {
    float msum = mass[band];
#pragma unroll
    for (int bit = 1; bit < 8; bit <<= 1) msum += __shfl_xor_sync(0xffffffffu, msum, bit, 8);
    float     inv      = msum > 0.f ? (1.f / msum) : 0.f;
    const int r_in_blk = my_r_base + row_in_squad + band * 16;
    if (r_in_blk >= sizes[my_q_row - head * blocks]) continue;
    const size_t dst_base = (static_cast<size_t>(my_q_row) * Rows + r_in_blk) * HeadDim + lane;
#pragma unroll
    for (int t = 0; t < 16; ++t)
      out[dst_base + 8 * t] = __float2bfloat16(__int_as_float(output_frag[band * 16 + t]) * inv);
  }
}

// The SQMMA path uses bounded unshifted exponentials. If any valid
// input row in a head exceeds the bound, use max-shifted FP32 softmax
// against the same mask instead. Neither path needs a host decision.
__global__ __launch_bounds__(128) void sparse_online_fallback(const BF *__restrict__ q,
                                                              const BF *__restrict__ k,
                                                              const BF *__restrict__ v,
                                                              const int *__restrict__ sizes,
                                                              const uint8_t *__restrict__ mask,
                                                              BF *__restrict__ out,
                                                              int blocks,
                                                              const int *__restrict__ safe,
                                                              float logit_scale) {
  const int qb = blockIdx.x, head = blockIdx.y;
  if (safe && safe[head]) return;
  const int  row_idx   = head * blocks + qb;
  const int  q_len     = sizes[qb];
  const int  qr        = threadIdx.x >> 1;
  const int  half_d    = threadIdx.x & 1;
  const bool valid_qr  = (qr < q_len);
  float      q_reg[64] = {};
  if (valid_qr) {
    const BF *qp = q + (static_cast<size_t>(row_idx) * Rows + qr) * HeadDim + half_d * 64;
    for (int d = 0; d < 64; ++d) q_reg[d] = float(qp[d]);
  }
  float o_acc[64] = {};
  float m_max = -INFINITY, l_sum = 0.f;
  for (int kvb = 0; kvb < blocks; ++kvb) {
    if (!mask[size_t(row_idx) * blocks + kvb]) continue;
    int       kv_len = min(64, sizes[kvb]);
    const BF *kb_ptr = k + (static_cast<size_t>(head) * blocks + kvb) * Panel;
    const BF *vb_ptr = v + (static_cast<size_t>(head) * blocks + kvb) * Panel;
    for (int r = 0; r < kv_len; ++r) {
      float     dot_half = 0.f;
      const BF *kr       = kb_ptr + r * HeadDim + half_d * 64;
      if (valid_qr) {
        for (int d = 0; d < 64; ++d) dot_half = fmaf(q_reg[d], float(kr[d]), dot_half);
      }
      float dot = dot_half + __shfl_xor_sync(0xffffffffu, dot_half, 1, 2);
      if (valid_qr) {
        float z      = dot * logit_scale;
        float nxt    = fmaxf(m_max, z);
        float scale  = (m_max == -INFINITY) ? 0.f : exp2f(m_max - nxt);
        float p      = exp2f(z - nxt);
        l_sum        = l_sum * scale + p;
        m_max        = nxt;
        const BF *vr = vb_ptr + r * HeadDim + half_d * 64;
        for (int d = 0; d < 64; ++d) o_acc[d] = o_acc[d] * scale + p * float(vr[d]);
      }
    }
  }
  if (valid_qr) {
    float inv = l_sum > 0.f ? (1.f / l_sum) : 0.f;
    BF   *od  = out + (static_cast<size_t>(row_idx) * Rows + qr) * HeadDim + half_d * 64;
    for (int d = 0; d < 64; ++d) od[d] = __float2bfloat16(o_acc[d] * inv);
  }
}

void twin_vsa_forward(TensorView q,
                      TensorView k,
                      TensorView v,
                      TensorView mask,
                      TensorView sizes,
                      TensorView out,
                      TensorView packed_k,
                      TensorView scratch,
                      bool       pair_rows) {
  CHECK_INPUT_AND_TYPE(q, dl_bfloat16);
  CHECK_DIM(3, q);
  TVM_FFI_ICHECK(q.size(0) > 0 && q.size(0) <= 128);
  TVM_FFI_ICHECK(q.size(1) > 0 && q.size(1) <= 4096 * Rows && q.size(1) % Rows == 0);
  TVM_FFI_ICHECK_EQ(q.size(2), HeadDim);
  int heads = q.size(0), n = q.size(1) / Rows, rows = heads * n, words = (n + 31) / 32;
  for (auto x : {k, v, out, packed_k}) {
    CHECK_INPUT_AND_TYPE(x, dl_bfloat16);
    CHECK_DEVICE(x, q);
    CHECK_SHAPE(x, q);
  }
  CHECK_INPUT_AND_TYPE(mask, dl_bool);
  CHECK_DEVICE(mask, q);
  CHECK_DIM(3, mask);
  TVM_FFI_ICHECK(mask.size(0) == heads && mask.size(1) == n && mask.size(2) == n);
  CHECK_INPUT_AND_TYPE(sizes, dl_int32);
  CHECK_DEVICE(sizes, q);
  CHECK_DIM(1, sizes);
  TVM_FFI_ICHECK_EQ(sizes.numel(), n);
  CHECK_INPUT_AND_TYPE(scratch, dl_int32);
  CHECK_DEVICE(scratch, q);
  TVM_FFI_ICHECK_GE(scratch.numel(), int64_t(rows) * (n + words + 11) + heads);
  ffi::MUSADeviceGuard guard(q.device().device_id);
  musaDeviceProp       prop{};
  MATE_MUSA_RUNTIME_CHECK(musaGetDeviceProperties(&prop, q.device().device_id));
  TVM_FFI_ICHECK(prop.major == 3 && prop.minor == 1) << "TwinVSA requires MP31";
  auto stream   = get_current_stream();
  auto mask_ptr = static_cast<const uint8_t *>(mask.data_ptr());
  auto lens     = static_cast<const int *>(sizes.data_ptr());
  auto qptr     = static_cast<const BF *>(q.data_ptr());
  auto kptr     = static_cast<const BF *>(k.data_ptr());
  auto vptr     = static_cast<const BF *>(v.data_ptr());
  auto result   = static_cast<BF *>(out.data_ptr());
  auto pk       = static_cast<BF *>(packed_k.data_ptr());

  // One fixed slot per (head, query tile). Only a pair's primary issues
  // work. No global queue, count download, or cross-stream workspace.
  int          *flags   = static_cast<int *>(scratch.data_ptr());
  int          *safe    = flags + rows;
  int          *mates   = safe + heads;
  int          *best    = mates + rows;
  int          *jobs    = best + rows;
  auto          bits    = reinterpret_cast<uint32_t *>(jobs + 8 * rows);
  auto          entries = reinterpret_cast<int *>(bits + rows * words);
  constexpr int smem    = 12 * HalfPanel * sizeof(BF);
  MATE_MUSA_RUNTIME_CHECK(musaFuncSetAttribute(twin_vsa_4squad_96k, musaFuncAttributeMaxDynamicSharedMemorySize, smem));
  prepare_k_coalesced<<<dim3(n, heads), 256, 0, stream>>>(qptr, kptr, vptr, lens, pk, flags, n);
  reduce_bounds_kernel<<<heads, 256, 0, stream>>>(vptr, flags, safe, n);
  make_bits<<<rows, 128, 0, stream>>>(mask_ptr, lens, bits, mates, n, words);
  if (pair_rows) {
    for (int shift : {0, Window / 2}) {
      choose<<<rows, 256, 0, stream>>>(bits, mates, best, n, words, shift);
      match_rows<true><<<(rows + 255) / 256, 256, 0, stream>>>(best, mates, rows);
      match_rows<false><<<(rows + 255) / 256, 256, 0, stream>>>(best, mates, rows);
    }
  }
  encode<<<rows, 32, 0, stream>>>(bits, mates, lens, entries, jobs, n, words);
  MATE_CHECK_MUSA_KERNEL_LAUNCH();
  twin_vsa_4squad_96k<<<rows, 512, smem, stream>>>(qptr, pk, vptr, lens, jobs, entries, result, mates, n, safe);
  MATE_CHECK_MUSA_KERNEL_LAUNCH();
  sparse_online_fallback<<<dim3(n, heads), 128, 0, stream>>>(
      qptr, kptr, vptr, lens, mask_ptr, result, n, safe, DefaultLogitScale);
  MATE_CHECK_MUSA_KERNEL_LAUNCH();
}
}  // namespace

TVM_FFI_DLL_EXPORT_TYPED_FUNC(run, twin_vsa_forward);
