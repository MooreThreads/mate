// SPDX-License-Identifier: Apache-2.0
// TwinVSA for MP31. Each 128-thread squad owns up to 32 query positions.
// The mask, plan and output buffer belong to one forward call.
#include <musa_bf16.h>
#include <musa_runtime.h>
#include <sqmma.h>
#include <stdint.h>

#include <algorithm>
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
  const int                       len       = sizes[b];
  const size_t                    base_el   = (static_cast<size_t>(h) * blocks + b) * Panel;

  const bool qa16 = ((reinterpret_cast<uintptr_t>(q) & 15u) == 0u);
  const bool ka16 = ((reinterpret_cast<uintptr_t>(k) & 15u) == 0u);
  const bool va16 = ((reinterpret_cast<uintptr_t>(v) & 15u) == 0u);

  bool all_ok = true;
  if (len == 64 && qa16 && ka16 && va16) {
    uint4 q4[4], k4[4], v4[4];
#pragma unroll
    for (int s = 0; s < 4; ++s) {
      size_t el = base_el + ((s * 16 + r_in_step) * 16 + c_vec) * 8;
      q4[s]     = *reinterpret_cast<const uint4 *>(q + el);
      k4[s]     = *reinterpret_cast<const uint4 *>(k + el);
      v4[s]     = *reinterpret_cast<const uint4 *>(v + el);
    }
#pragma unroll
    for (int s = 0; s < 4; ++s) {
      int row                                 = s * 16 + r_in_step;
      int kr                                  = (row & 7) * 8 + (row >> 3);
      int x                                   = kr * 8 + vec;
      s_pk[seg * 512 + (x ^ ((x >> 4) & 15))] = k4[s];
      float q2 = add_bf16x2_sq(add_bf16x2_sq(add_bf16x2_sq(add_bf16x2_sq(0.f, q4[s].x), q4[s].y), q4[s].z), q4[s].w);
      float k2 = add_bf16x2_sq(add_bf16x2_sq(add_bf16x2_sq(add_bf16x2_sq(0.f, k4[s].x), k4[s].y), k4[s].z), k4[s].w);
#pragma unroll
      for (int bit = 1; bit < 16; bit <<= 1) {
        q2 += __shfl_xor_sync(0xffffffffu, q2, bit, 16);
        k2 += __shfl_xor_sync(0xffffffffu, k2, bit, 16);
      }
      bool vok = check_v_u32(v4[s].x) && check_v_u32(v4[s].y) && check_v_u32(v4[s].z) && check_v_u32(v4[s].w);
      all_ok   = all_ok && (q2 <= 384.0f) && (k2 <= 384.0f) && vok;
    }
  } else {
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

__global__ __launch_bounds__(256) void gpu_plan_global_thresholds(const int *__restrict__ sizes,
                                                                  const int *__restrict__ row_deg,
                                                                  uint32_t *__restrict__ valid_kv_mask,
                                                                  uint32_t *__restrict__ wide_kv_mask,
                                                                  uint32_t *__restrict__ full64_kv_mask,
                                                                  int *__restrict__ plan_cfg,
                                                                  int *__restrict__ sp_rows_cnt,
                                                                  int *__restrict__ spl_jcnt,
                                                                  int heads,
                                                                  int blocks,
                                                                  int words) {
  const int tid = threadIdx.x, lane = tid & 31, wid = tid >> 5;
  const int total = heads * blocks;
  if (tid == 0) sp_rows_cnt[0] = 0;
  if (tid < heads) spl_jcnt[tid] = 0;

  for (int w = tid; w < words; w += 256) {
    uint32_t vm = 0u, wm = 0u, fm = 0u;
    int      base_k = w << 5;
    int      lim    = min(32, blocks - base_k);
    for (int b = 0; b < lim; ++b) {
      int sz = sizes[base_k + b];
      if (sz > 0) vm |= (1u << b);
      if (sz > 32) wm |= (1u << b);
      if (sz == 64) fm |= (1u << b);
    }
    valid_kv_mask[w]  = vm;
    wide_kv_mask[w]   = wm;
    full64_kv_mask[w] = fm;
  }

  int my_pos = 0, my_max = 0;
  for (int i = tid; i < total; i += 256) {
    int d = row_deg[i];
    if (d > 0) {
      ++my_pos;
      if (d > my_max) my_max = d;
    }
  }
  __shared__ int s_sum[8], s_max[8], s_tot_pos, s_max_deg, s_sp_th;
  for (int off = 16; off > 0; off >>= 1) {
    my_pos += __shfl_down_sync(0xffffffffu, my_pos, off);
    my_max = max(my_max, __shfl_down_sync(0xffffffffu, my_max, off));
  }
  if (lane == 0) {
    s_sum[wid] = my_pos;
    s_max[wid] = my_max;
  }
  __syncthreads();
  if (tid == 0) {
    int tp = 0, md = 0;
    for (int w = 0; w < 8; ++w) {
      tp += s_sum[w];
      md = max(md, s_max[w]);
    }
    s_tot_pos = tp;
    s_max_deg = md;
  }
  __syncthreads();

  int p90 = 16;
  if (s_tot_pos > 0) {
    int target_ge = max(1, (s_tot_pos + 9) / 10);
    int lo = 1, hi = s_max_deg;
    while (lo < hi) {
      int mid = (lo + hi + 1) >> 1;
      int c   = 0;
      for (int i = tid; i < total; i += 256)
        if (row_deg[i] >= mid) ++c;
      for (int off = 16; off > 0; off >>= 1) c += __shfl_down_sync(0xffffffffu, c, off);
      if (lane == 0) s_sum[wid] = c;
      __syncthreads();
      if (tid == 0) s_max[0] = s_sum[0] + s_sum[1] + s_sum[2] + s_sum[3] + s_sum[4] + s_sum[5] + s_sum[6] + s_sum[7];
      __syncthreads();
      if (s_max[0] >= target_ge)
        lo = mid;
      else
        hi = mid - 1;
    }
    p90 = lo;
  }
  if (tid == 0) {
    int sth = int(float(p90) * 1.8f);
    if (sth < 128) sth = 128;
    if (sth > blocks) sth = blocks;
    if (sth < 16) sth = 16;
    s_sp_th = sth;
  }
  __syncthreads();

  const int sp_th  = s_sp_th;
  int       my_spc = 0;
  long long my_sps = 0;
  for (int i = tid; i < total; i += 256) {
    int d = row_deg[i];
    if (d >= sp_th) {
      ++my_spc;
      my_sps += d;
    }
  }
  __shared__ long long s_spsum[8];
  for (int off = 16; off > 0; off >>= 1) {
    my_spc += __shfl_down_sync(0xffffffffu, my_spc, off);
    my_sps += __shfl_down_sync(0xffffffffu, my_sps, off);
  }
  if (lane == 0) {
    s_sum[wid]   = my_spc;
    s_spsum[wid] = my_sps;
  }
  __syncthreads();
  if (tid == 0) {
    int       spc = 0;
    long long sps = 0;
    for (int w = 0; w < 8; ++w) {
      spc += s_sum[w];
      sps += s_spsum[w];
    }
    int nsp = (spc <= 64 || double(sps) >= 1400.0 * double(max(1, spc))) ? 16 : 8;
    // A job stores a 14-bit split slot. Reserve at most 1024 rows
    // with 16 slots each. Ties at the quantile can exceed the budget.
    // In that case use the regular paired path for this call.
    plan_cfg[0] = spc <= min(1024, (total + 9) / 10) ? sp_th : blocks + 1;
    plan_cfg[1] = nsp;
  }
}

__global__ __launch_bounds__(256) void gpu_plan_partition_head(const int *__restrict__ sizes,
                                                               const int *__restrict__ row_deg,
                                                               const int *__restrict__ plan_cfg,
                                                               int *__restrict__ emp_rows,
                                                               int *__restrict__ emp_cnt,
                                                               int *__restrict__ spl_rows_per_h,
                                                               int *__restrict__ spl_cnt_per_h,
                                                               int *__restrict__ short_rows,
                                                               int *__restrict__ short_cnt,
                                                               int *__restrict__ short_used,
                                                               int *__restrict__ tall_rows,
                                                               int *__restrict__ tall_cnt,
                                                               int *__restrict__ tall_used,
                                                               int blocks) {
  const int      h = blockIdx.x, tid = threadIdx.x, lane = tid & 31, wid = tid >> 5;
  const int      sp_th = plan_cfg[0];
  const int      h_off = h * blocks;
  __shared__ int w_c[4][8], cur_c[4];
  if (tid < 4) cur_c[tid] = 0;
  __syncthreads();

  for (int base = 0; base < blocks; base += 256) {
    int qb  = base + tid;
    int cat = -1;
    if (qb < blocks) {
      int d = row_deg[h_off + qb];
      if (d == 0)
        cat = 0;
      else if (d >= sp_th)
        cat = 1;
      else if (sizes[qb] <= 32)
        cat = 2;
      else
        cat = 3;
    }
#pragma unroll
    for (int c = 0; c < 4; ++c) {
      unsigned m     = __ballot_sync(0xffffffffu, cat == c);
      int      l_off = __popc(m & ((1u << lane) - 1u));
      if (lane == 31) w_c[c][wid] = __popc(m);
      __syncthreads();
      if (wid == 0) {
        int v = (lane < 8) ? w_c[c][lane] : 0, p = v;
#pragma unroll
        for (int o = 1; o < 8; o <<= 1) {
          int u = __shfl_up_sync(0xffffffffu, p, o);
          if (lane >= o) p += u;
        }
        if (lane < 8) w_c[c][lane] = cur_c[c] + p - v;
        if (lane == 7) cur_c[c] += p;
      }
      __syncthreads();
      if (cat == c) {
        int pos = w_c[c][wid] + l_off;
        if (c == 0)
          emp_rows[h_off + pos] = qb;
        else if (c == 1)
          spl_rows_per_h[h_off + pos] = qb;
        else if (c == 2) {
          short_rows[h_off + pos] = qb;
          short_used[h_off + pos] = 0;
        } else {
          tall_rows[h_off + pos] = qb;
          tall_used[h_off + pos] = 0;
        }
      }
      __syncthreads();
    }
  }
  if (tid == 0) {
    emp_cnt[h]       = cur_c[0];
    spl_cnt_per_h[h] = cur_c[1];
    short_cnt[h]     = cur_c[2];
    tall_cnt[h]      = cur_c[3];
  }
}

template <int WIN_SZ, bool ROW_HAS_HOFF>
__global__ __launch_bounds__(256) void gpu_score_warp_coalesced_kernel(const uint32_t *__restrict__ bitsets,
                                                                       const int *__restrict__ cand_rows,
                                                                       const int *__restrict__ cand_cnt,
                                                                       const int *__restrict__ cand_used,
                                                                       int *__restrict__ best_partner,
                                                                       int *__restrict__ best_score,
                                                                       int stride_per_h,
                                                                       int words,
                                                                       int shift) {
  extern __shared__ uint32_t s_bs[];
  const int                  h     = blockIdx.y;
  const int                  n_c   = cand_cnt[h];
  const int                  h_off = h * stride_per_h;
  const int                  tid = threadIdx.x, lane = tid & 31, wid = tid >> 5;
  __shared__ int             s_sc[8], s_id[8];

  for (int idx = blockIdx.x; idx < n_c; idx += gridDim.x) {
    if (cand_used[h_off + idx] != 0) continue;

    const int       r_i  = ROW_HAS_HOFF ? (h_off + cand_rows[h_off + idx]) : cand_rows[h_off + idx];
    const uint32_t *bs_i = bitsets + size_t(r_i) * words;

    const int win_id = (idx + shift) / WIN_SZ;
    const int w_base = win_id * WIN_SZ - shift;
    const int j_lo   = max(0, w_base);
    const int j_hi   = min(n_c, w_base + WIN_SZ);

    int w_best_sc = -1, w_best_j = -1;

    if (words <= 128) {
      uint32_t m0 = (lane < words) ? bs_i[lane] : 0u;
      uint32_t m1 = (lane + 32 < words) ? bs_i[lane + 32] : 0u;
      uint32_t m2 = (lane + 64 < words) ? bs_i[lane + 64] : 0u;
      uint32_t m3 = (lane + 96 < words) ? bs_i[lane + 96] : 0u;

      for (int j = j_lo + wid; j < j_hi; j += 8) {
        if (j == idx || cand_used[h_off + j] != 0) continue;
        int             r_j  = ROW_HAS_HOFF ? (h_off + cand_rows[h_off + j]) : cand_rows[h_off + j];
        const uint32_t *bs_j = bitsets + size_t(r_j) * words;
        int             p    = 0;
        if (lane < words) p += __popc(m0 & bs_j[lane]);
        if (lane + 32 < words) p += __popc(m1 & bs_j[lane + 32]);
        if (lane + 64 < words) p += __popc(m2 & bs_j[lane + 64]);
        if (lane + 96 < words) p += __popc(m3 & bs_j[lane + 96]);
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) p += __shfl_down_sync(0xffffffffu, p, o);
        if (lane == 0) {
          if (p > w_best_sc || (p == w_best_sc && w_best_j >= 0 && abs(j - idx) < abs(w_best_j - idx))) {
            w_best_sc = p;
            w_best_j  = j;
          }
        }
      }
    } else {
      for (int w = tid; w < words; w += 256) s_bs[w] = bs_i[w];
      __syncthreads();
      for (int j = j_lo + wid; j < j_hi; j += 8) {
        if (j == idx || cand_used[h_off + j] != 0) continue;
        int             r_j  = ROW_HAS_HOFF ? (h_off + cand_rows[h_off + j]) : cand_rows[h_off + j];
        const uint32_t *bs_j = bitsets + size_t(r_j) * words;
        int             p    = 0;
        for (int w = lane; w < words; w += 32) p += __popc(s_bs[w] & bs_j[w]);
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) p += __shfl_down_sync(0xffffffffu, p, o);
        if (lane == 0) {
          if (p > w_best_sc || (p == w_best_sc && w_best_j >= 0 && abs(j - idx) < abs(w_best_j - idx))) {
            w_best_sc = p;
            w_best_j  = j;
          }
        }
      }
    }

    if (lane == 0) {
      s_sc[wid] = w_best_sc;
      s_id[wid] = w_best_j;
    }
    __syncthreads();
    if (tid == 0) {
      int bsc = -1, bj = -1;
      for (int w = 0; w < 8; ++w) {
        int sc = s_sc[w], j = s_id[w];
        if (sc > bsc || (sc == bsc && j >= 0 &&
                         (bj < 0 || abs(j - idx) < abs(bj - idx) || (abs(j - idx) == abs(bj - idx) && j < bj)))) {
          bsc = sc;
          bj  = j;
        }
      }
      best_partner[h_off + idx] = bj;
      best_score[h_off + idx]   = bsc;
    }
    __syncthreads();
  }
}

__global__ __launch_bounds__(256) void gpu_accept_mutual_kernel(const int *__restrict__ cand_cnt,
                                                                int *__restrict__ cand_used,
                                                                int *__restrict__ cand_mate_idx,
                                                                const int *__restrict__ best_partner,
                                                                const int *__restrict__ best_score,
                                                                int stride_per_h) {
  const int n_c   = cand_cnt[blockIdx.y];
  const int h_off = blockIdx.y * stride_per_h;
  for (int idx = blockIdx.x * 256 + threadIdx.x; idx < n_c; idx += gridDim.x * 256) {
    if (cand_used[h_off + idx] != 0) continue;
    int j = best_partner[h_off + idx], sc = best_score[h_off + idx];
    if (j > idx && j < n_c && sc > 0 && cand_used[h_off + j] == 0 && best_partner[h_off + j] == idx) {
      cand_used[h_off + idx]     = 1;
      cand_used[h_off + j]       = 2;
      cand_mate_idx[h_off + idx] = j;
    }
  }
}

__global__ __launch_bounds__(256) void gpu_accept_greedy_cas_kernel(const int *__restrict__ cand_cnt,
                                                                    int *__restrict__ cand_used,
                                                                    int *__restrict__ cand_mate_idx,
                                                                    const int *__restrict__ best_partner,
                                                                    const int *__restrict__ best_score,
                                                                    int stride_per_h,
                                                                    int min_sc) {
  const int n_c   = cand_cnt[blockIdx.y];
  const int h_off = blockIdx.y * stride_per_h;
  for (int idx = blockIdx.x * 256 + threadIdx.x; idx < n_c; idx += gridDim.x * 256) {
    if (cand_used[h_off + idx] != 0) continue;
    int j = best_partner[h_off + idx], sc = best_score[h_off + idx];
    if (j >= 0 && j < n_c && j != idx && sc >= min_sc && cand_used[h_off + j] == 0) {
      int lo = min(idx, j), hi = max(idx, j);
      if (atomicCAS(&cand_used[h_off + lo], 0, -1) == 0) {
        if (atomicCAS(&cand_used[h_off + hi], 0, 2) == 0) {
          cand_mate_idx[h_off + lo] = hi;
          __threadfence();
          atomicExch(&cand_used[h_off + lo], 1);
        } else {
          atomicExch(&cand_used[h_off + lo], 0);
        }
      }
    }
  }
}

__global__ __launch_bounds__(256) void gpu_emit_tall_256_jobs_kernel(const int *__restrict__ tall_rows,
                                                                     const int *__restrict__ tall_cnt,
                                                                     int *__restrict__ tall_used,
                                                                     int *__restrict__ tall_mate_idx,
                                                                     int *__restrict__ tall_jobs_out,
                                                                     int *__restrict__ tall_anchor_out,
                                                                     int *__restrict__ head_tall_job_cnt,
                                                                     int blocks,
                                                                     int n_wins) {
  const int win_id = blockIdx.x, h = blockIdx.y, tid = threadIdx.x;
  const int lane = tid & 31, wid = tid >> 5;
  const int n_tall  = tall_cnt[h];
  const int w_start = win_id * 256;
  if (w_start >= n_tall) {
    if (tid == 0) head_tall_job_cnt[h * n_wins + win_id] = 0;
    return;
  }
  const int M     = min(256, n_tall - w_start);
  const int h_off = h * blocks;

  bool           unused = (tid < M) && (tall_used[h_off + w_start + tid] == 0);
  unsigned       m_un   = __ballot_sync(0xffffffffu, unused);
  int            l_un   = __popc(m_un & ((1u << lane) - 1u));
  __shared__ int s_wu[8], s_un_list[256], s_un_tot, s_job_tot;
  if (lane == 31) s_wu[wid] = __popc(m_un);
  __syncthreads();
  if (wid == 0) {
    int v = (lane < 8) ? s_wu[lane] : 0, p = v;
#pragma unroll
    for (int o = 1; o < 8; o <<= 1) {
      int u = __shfl_up_sync(0xffffffffu, p, o);
      if (lane >= o) p += u;
    }
    if (lane < 8) s_wu[lane] = p - v;
    if (lane == 7) s_un_tot = p;
  }
  __syncthreads();
  if (s_un_tot > 0) {
    if (unused) s_un_list[s_wu[wid] + l_un] = w_start + tid;
    __syncthreads();
    const int n_rem = s_un_tot;
    if (tid * 2 < n_rem) {
      int ia                    = s_un_list[tid * 2];
      int ib                    = (tid * 2 + 1 < n_rem) ? s_un_list[tid * 2 + 1] : -1;
      tall_used[h_off + ia]     = 1;
      tall_mate_idx[h_off + ia] = ib;
      if (ib >= 0) tall_used[h_off + ib] = 2;
    }
    __syncthreads();
  }

  bool     is_prim = (tid < M) && (tall_used[h_off + w_start + tid] == 1);
  unsigned m_pr    = __ballot_sync(0xffffffffu, is_prim);
  int      l_pr    = __popc(m_pr & ((1u << lane) - 1u));
  if (lane == 31) s_wu[wid] = __popc(m_pr);
  __syncthreads();
  if (wid == 0) {
    int v = (lane < 8) ? s_wu[lane] : 0, p = v;
#pragma unroll
    for (int o = 1; o < 8; o <<= 1) {
      int u = __shfl_up_sync(0xffffffffu, p, o);
      if (lane >= o) p += u;
    }
    if (lane < 8) s_wu[lane] = p - v;
    if (lane == 7) s_job_tot = p;
  }
  __syncthreads();
  if (is_prim) {
    int  rk                  = s_wu[wid] + l_pr;
    int  ia                  = w_start + tid;
    int  ib                  = tall_mate_idx[h_off + ia];
    int  my_a                = tall_rows[h_off + ia];
    int  my_b                = (ib >= 0) ? tall_rows[h_off + ib] : -1;
    int  out_idx             = h * (n_wins * 256) + win_id * 256 + rk;
    int  r0                  = h_off + my_a;
    int  r1                  = (my_b >= 0) ? (h_off + my_b) : -1;
    int *jb                  = tall_jobs_out + size_t(out_idx) * 10;
    jb[0]                    = r0;
    jb[1]                    = r0;
    jb[2]                    = r1;
    jb[3]                    = r1;
    jb[4]                    = (0) | (32 << 8) | (0 << 16) | (32 << 24);
    jb[5]                    = 0;
    jb[6]                    = 0;
    jb[7]                    = h;
    jb[8]                    = 0;
    jb[9]                    = blocks;
    tall_anchor_out[out_idx] = my_a;
  }
  if (tid == 0) head_tall_job_cnt[h * n_wins + win_id] = s_job_tot;
}

__global__ __launch_bounds__(256) void gpu_compact_short_pairs_head(const int *__restrict__ short_rows,
                                                                    const int *__restrict__ short_cnt,
                                                                    int *__restrict__ short_used,
                                                                    int *__restrict__ short_mate_idx,
                                                                    int *__restrict__ pair_q0,
                                                                    int *__restrict__ pair_q1,
                                                                    int *__restrict__ pair_bs_id,
                                                                    int *__restrict__ pair_cnt,
                                                                    int *__restrict__ pair_used,
                                                                    int blocks) {
  const int      h = blockIdx.x, tid = threadIdx.x, lane = tid & 31, wid = tid >> 5;
  const int      n_sh = short_cnt[h], h_off = h * blocks;
  __shared__ int s_wu[8], s_un[256], s_cur;

  for (int base = 0; base < n_sh; base += 256) {
    int      M  = min(256, n_sh - base);
    bool     un = (tid < M) && (short_used[h_off + base + tid] == 0);
    unsigned mu = __ballot_sync(0xffffffffu, un);
    int      lu = __popc(mu & ((1u << lane) - 1u));
    if (lane == 31) s_wu[wid] = __popc(mu);
    __syncthreads();
    if (wid == 0) {
      int v = (lane < 8) ? s_wu[lane] : 0, p = v;
#pragma unroll
      for (int o = 1; o < 8; o <<= 1) {
        int u = __shfl_up_sync(0xffffffffu, p, o);
        if (lane >= o) p += u;
      }
      if (lane < 8) s_wu[lane] = p - v;
      if (lane == 7) s_cur = p;
    }
    __syncthreads();
    if (s_cur > 0) {
      if (un) s_un[s_wu[wid] + lu] = base + tid;
      __syncthreads();
      if (tid * 2 < s_cur) {
        int ia                     = s_un[tid * 2];
        int ib                     = (tid * 2 + 1 < s_cur) ? s_un[tid * 2 + 1] : -1;
        short_used[h_off + ia]     = 1;
        short_mate_idx[h_off + ia] = ib;
        if (ib >= 0) short_used[h_off + ib] = 2;
      }
      __syncthreads();
    }
  }

  if (tid == 0) s_cur = 0;
  __syncthreads();
  for (int base = 0; base < n_sh; base += 256) {
    int      M  = min(256, n_sh - base);
    bool     pr = (tid < M) && (short_used[h_off + base + tid] == 1);
    unsigned mp = __ballot_sync(0xffffffffu, pr);
    int      lp = __popc(mp & ((1u << lane) - 1u));
    if (lane == 31) s_wu[wid] = __popc(mp);
    __syncthreads();
    if (wid == 0) {
      int v = (lane < 8) ? s_wu[lane] : 0, p = v;
#pragma unroll
      for (int o = 1; o < 8; o <<= 1) {
        int u = __shfl_up_sync(0xffffffffu, p, o);
        if (lane >= o) p += u;
      }
      if (lane < 8) s_wu[lane] = s_cur + p - v;
      if (lane == 7) s_cur += p;
    }
    __syncthreads();
    if (pr) {
      int p_idx                 = s_wu[wid] + lp;
      int ia                    = base + tid;
      int ib                    = short_mate_idx[h_off + ia];
      pair_q0[h_off + p_idx]    = short_rows[h_off + ia];
      pair_q1[h_off + p_idx]    = (ib >= 0) ? short_rows[h_off + ib] : -1;
      pair_bs_id[h_off + p_idx] = h_off + p_idx;
      pair_used[h_off + p_idx]  = 0;
    }
    __syncthreads();
  }
  if (tid == 0) pair_cnt[h] = s_cur;
}

__global__ __launch_bounds__(128) void gpu_build_pair_union_bitsets(const uint32_t *__restrict__ bitsets,
                                                                    const int *__restrict__ pair_q0,
                                                                    const int *__restrict__ pair_q1,
                                                                    const int *__restrict__ pair_cnt,
                                                                    uint32_t *__restrict__ pair_bitsets,
                                                                    int blocks,
                                                                    int words) {
  const int h = blockIdx.y, n_p = pair_cnt[h], h_off = h * blocks;
  for (int p = blockIdx.x; p < n_p; p += gridDim.x) {
    const int       r0  = h_off + pair_q0[h_off + p];
    const int       q1  = pair_q1[h_off + p];
    const uint32_t *b0  = bitsets + size_t(r0) * words;
    const uint32_t *b1  = (q1 >= 0) ? (bitsets + size_t(h_off + q1) * words) : nullptr;
    uint32_t       *dst = pair_bitsets + size_t(h_off + p) * words;
    for (int w = threadIdx.x; w < words; w += 128) dst[w] = b0[w] | (b1 ? b1[w] : 0u);
  }
}

__global__ __launch_bounds__(256) void gpu_emit_short_quads_head(const int *__restrict__ pair_q0,
                                                                 const int *__restrict__ pair_q1,
                                                                 const int *__restrict__ pair_cnt,
                                                                 int *__restrict__ pair_used,
                                                                 int *__restrict__ pair_mate_idx,
                                                                 int *__restrict__ short_jobs_out,
                                                                 int *__restrict__ short_anchor_out,
                                                                 int *__restrict__ short_job_cnt,
                                                                 int blocks) {
  const int      h = blockIdx.x, tid = threadIdx.x, lane = tid & 31, wid = tid >> 5;
  const int      n_p = pair_cnt[h], h_off = h * blocks;
  __shared__ int s_wu[8], s_un[256], s_cur;

  for (int base = 0; base < n_p; base += 256) {
    int      M  = min(256, n_p - base);
    bool     un = (tid < M) && (pair_used[h_off + base + tid] == 0);
    unsigned mu = __ballot_sync(0xffffffffu, un);
    int      lu = __popc(mu & ((1u << lane) - 1u));
    if (lane == 31) s_wu[wid] = __popc(mu);
    __syncthreads();
    if (wid == 0) {
      int v = (lane < 8) ? s_wu[lane] : 0, p = v;
#pragma unroll
      for (int o = 1; o < 8; o <<= 1) {
        int u = __shfl_up_sync(0xffffffffu, p, o);
        if (lane >= o) p += u;
      }
      if (lane < 8) s_wu[lane] = p - v;
      if (lane == 7) s_cur = p;
    }
    __syncthreads();
    if (s_cur > 0) {
      if (un) s_un[s_wu[wid] + lu] = base + tid;
      __syncthreads();
      if (tid * 2 < s_cur) {
        int pa                    = s_un[tid * 2];
        int pb                    = (tid * 2 + 1 < s_cur) ? s_un[tid * 2 + 1] : -1;
        pair_used[h_off + pa]     = 1;
        pair_mate_idx[h_off + pa] = pb;
        if (pb >= 0) pair_used[h_off + pb] = 2;
      }
      __syncthreads();
    }
  }

  if (tid == 0) s_cur = 0;
  __syncthreads();
  for (int base = 0; base < n_p; base += 256) {
    int      M  = min(256, n_p - base);
    bool     pr = (tid < M) && (pair_used[h_off + base + tid] == 1);
    unsigned mp = __ballot_sync(0xffffffffu, pr);
    int      lp = __popc(mp & ((1u << lane) - 1u));
    if (lane == 31) s_wu[wid] = __popc(mp);
    __syncthreads();
    if (wid == 0) {
      int v = (lane < 8) ? s_wu[lane] : 0, p = v;
#pragma unroll
      for (int o = 1; o < 8; o <<= 1) {
        int u = __shfl_up_sync(0xffffffffu, p, o);
        if (lane >= o) p += u;
      }
      if (lane < 8) s_wu[lane] = s_cur + p - v;
      if (lane == 7) s_cur += p;
    }
    __syncthreads();
    if (pr) {
      int q_idx     = s_wu[wid] + lp;
      int pa        = base + tid;
      int pb        = pair_mate_idx[h_off + pa];
      int raw[4]    = {pair_q0[h_off + pa],
                       pair_q1[h_off + pa],
                    (pb >= 0) ? pair_q0[h_off + pb] : -1,
                    (pb >= 0) ? pair_q1[h_off + pb] : -1};
      int packed[4] = {-1, -1, -1, -1}, cnt = 0;
      for (int s = 0; s < 4; ++s)
        if (raw[s] >= 0) packed[cnt++] = h_off + raw[s];
      int *jb                         = short_jobs_out + size_t(h_off + q_idx) * 10;
      jb[0]                           = packed[0];
      jb[1]                           = packed[1];
      jb[2]                           = packed[2];
      jb[3]                           = packed[3];
      jb[4]                           = 0;
      jb[5]                           = 0;
      jb[6]                           = 0;
      jb[7]                           = h;
      jb[8]                           = 0;
      jb[9]                           = blocks;
      short_anchor_out[h_off + q_idx] = raw[0];
    }
    __syncthreads();
  }
  if (tid == 0) short_job_cnt[h] = s_cur;
}

__global__ __launch_bounds__(256) void gpu_sort_splits_head(const int *__restrict__ row_deg,
                                                            const int *__restrict__ spl_rows_in,
                                                            const int *__restrict__ spl_cnt_in,
                                                            int *__restrict__ sp_ord_buf,
                                                            int blocks) {
  const int      h = blockIdx.x, tid = threadIdx.x, h_off = h * blocks;
  const int      n_sp = spl_cnt_in[h];
  __shared__ int s_q[1024], s_d[1024];
  if (n_sp <= 1024) {
    for (int i = tid; i < n_sp; i += 256) {
      int qv = spl_rows_in[h_off + i];
      s_q[i] = qv;
      s_d[i] = row_deg[h_off + qv];
    }
    __syncthreads();
    for (int i = tid; i < n_sp; i += 256) {
      int my_d = s_d[i], rk = 0;
      for (int k = 0; k < n_sp; ++k)
        if (s_d[k] > my_d || (s_d[k] == my_d && k < i)) ++rk;
      sp_ord_buf[h_off + rk] = s_q[i];
    }
  } else {
    for (int i = tid; i < n_sp; i += 256) sp_ord_buf[h_off + i] = spl_rows_in[h_off + i];
  }
}

__global__ __launch_bounds__(256) void gpu_pair_splits_parallel(const uint32_t *__restrict__ bitsets,
                                                                const int *__restrict__ row_deg,
                                                                const int *__restrict__ plan_cfg,
                                                                const int *__restrict__ sp_ord_buf,
                                                                const int *__restrict__ spl_cnt_in,
                                                                int *__restrict__ spl_jobs_out,
                                                                int *__restrict__ spl_job_cnt,
                                                                int *__restrict__ split_rows_global,
                                                                int *__restrict__ split_rows_cnt_global,
                                                                int blocks,
                                                                int words) {
  const int m = blockIdx.x, h = blockIdx.y, tid = threadIdx.x;
  const int n_sp = spl_cnt_in[h];
  const int idx0 = m * 2;
  if (idx0 >= n_sp) return;

  const int  h_off       = h * blocks;
  const int  n_splits    = plan_cfg[1];
  const int  sp_flag_bit = (n_splits == 8) ? (1 << 31) : 0;
  const bool has_next    = (idx0 + 1 < n_sp);
  const int  qb0 = sp_ord_buf[h_off + idx0], r0 = h_off + qb0;
  const int  qb1 = has_next ? sp_ord_buf[h_off + idx0 + 1] : -1;
  const int  r1  = has_next ? (h_off + qb1) : -1;

  int             my_it = 0, my_un = 0;
  const uint32_t *b0 = bitsets + size_t(r0) * words;
  const uint32_t *b1 = has_next ? (bitsets + size_t(r1) * words) : nullptr;
  for (int w = tid; w < words; w += 256) {
    uint32_t v0 = b0[w], v1 = b1 ? b1[w] : 0u;
    my_it += __popc(v0 & v1);
    my_un += __popc(v0 | v1);
  }
  __shared__ int sit[8], sun[8], s_do_pair, s_un, s_sb, s_jbase;
  for (int o = 16; o > 0; o >>= 1) {
    my_it += __shfl_down_sync(0xffffffffu, my_it, o);
    my_un += __shfl_down_sync(0xffffffffu, my_un, o);
  }
  if ((tid & 31) == 0) {
    sit[tid >> 5] = my_it;
    sun[tid >> 5] = my_un;
  }
  __syncthreads();
  if (tid == 0) {
    int it = 0, un = 0;
    for (int w = 0; w < 8; ++w) {
      it += sit[w];
      un += sun[w];
    }
    int  d0 = row_deg[r0], d1 = has_next ? row_deg[r1] : 0;
    bool dp               = has_next && (it * 2 >= min(d0, d1));
    s_do_pair             = dp ? 1 : 0;
    s_un                  = un;
    int n_sr              = has_next ? 2 : 1;
    int sb                = atomicAdd(split_rows_cnt_global, n_sr);
    s_sb                  = sb;
    split_rows_global[sb] = r0;
    if (has_next) split_rows_global[sb + 1] = r1;
    int n_emit = dp ? n_splits : (n_sr * n_splits);
    s_jbase    = atomicAdd(&spl_job_cnt[h], n_emit);
  }
  __syncthreads();

  if (s_do_pair) {
    if (tid < n_splits) {
      int  p = tid, u_len = s_un, sb = s_sb;
      int *jb = spl_jobs_out + (size_t(h_off) * 16 + s_jbase + p) * 10;
      jb[0]   = r0;
      jb[1]   = r0;
      jb[2]   = r1;
      jb[3]   = r1;
      jb[4]   = (0) | (32 << 8) | (0 << 16) | (32 << 24);
      jb[5]   = 0;
      jb[6]   = 0;
      jb[7]   = int(unsigned(h) | (1u << 16) | (unsigned(sb * n_splits + p) << 17) | unsigned(sp_flag_bit));
      jb[8]   = (u_len * p) / n_splits;
      jb[9]   = (u_len * (p + 1)) / n_splits;
    }
  } else {
    int d0 = row_deg[r0];
    if (tid < n_splits) {
      int  p = tid, sb = s_sb;
      int *jb = spl_jobs_out + (size_t(h_off) * 16 + s_jbase + p) * 10;
      jb[0]   = r0;
      jb[1]   = r0;
      jb[2]   = -1;
      jb[3]   = -1;
      jb[4]   = (0) | (32 << 8) | (0 << 16) | (32 << 24);
      jb[5]   = 0;
      jb[6]   = 0;
      jb[7]   = int(unsigned(h) | (1u << 16) | (unsigned(sb * n_splits + p) << 17) | unsigned(sp_flag_bit));
      jb[8]   = (d0 * p) / n_splits;
      jb[9]   = (d0 * (p + 1)) / n_splits;
    }
    if (has_next && tid < n_splits) {
      int  p = tid, sb = s_sb + 1, d1 = row_deg[r1];
      int *jb = spl_jobs_out + (size_t(h_off) * 16 + s_jbase + n_splits + p) * 10;
      jb[0]   = r1;
      jb[1]   = r1;
      jb[2]   = -1;
      jb[3]   = -1;
      jb[4]   = (0) | (32 << 8) | (0 << 16) | (32 << 24);
      jb[5]   = 0;
      jb[6]   = 0;
      jb[7]   = int(unsigned(h) | (1u << 16) | (unsigned(sb * n_splits + p) << 17) | unsigned(sp_flag_bit));
      jb[8]   = (d1 * p) / n_splits;
      jb[9]   = (d1 * (p + 1)) / n_splits;
    }
  }
}

__global__ __launch_bounds__(256) void gpu_compact_before_count_kernel(const int *__restrict__ tall_jobs,
                                                                       const int *__restrict__ tall_anchor,
                                                                       const int *__restrict__ head_tall_job_cnt,
                                                                       const int *__restrict__ short_jobs,
                                                                       const int *__restrict__ short_anchor,
                                                                       const int *__restrict__ short_job_cnt,
                                                                       const int *__restrict__ spl_jobs,
                                                                       const int *__restrict__ spl_job_cnt,
                                                                       int *__restrict__ compact_jobs10,
                                                                       int *__restrict__ head_reg_off,
                                                                       int *__restrict__ head_reg_cnt,
                                                                       int *__restrict__ spl_off_cnt,
                                                                       int *__restrict__ merge_scratch,
                                                                       int heads,
                                                                       int blocks,
                                                                       int n_wins) {
  const int      tid = threadIdx.x;
  __shared__ int s_cursor;
  if (tid == 0) s_cursor = 0;
  __syncthreads();

  for (int h = 0; h < heads; ++h) {
    __shared__ int s_ntall, s_nsh, s_base, s_woff[64];
    if (tid == 0) {
      int cur = 0;
      for (int w = 0; w < n_wins; ++w) {
        if (w < 64) s_woff[w] = cur;
        cur += head_tall_job_cnt[h * n_wins + w];
      }
      s_ntall         = cur;
      s_nsh           = short_job_cnt[h];
      s_base          = s_cursor;
      head_reg_off[h] = s_base;
      head_reg_cnt[h] = cur + s_nsh;
      s_cursor += cur + s_nsh;
    }
    __syncthreads();

    for (int w = 0; w < n_wins; ++w) {
      int wc    = head_tall_job_cnt[h * n_wins + w];
      int wbase = (w < 64) ? s_woff[w] : 0;
      if (w >= 64) {
        for (int z = 0; z < w; ++z) wbase += head_tall_job_cnt[h * n_wins + z];
      }
      for (int k = tid; k < wc; k += 256) merge_scratch[wbase + k] = (h * (n_wins * 256) + w * 256 + k);
    }
    __syncthreads();

    const int ntall = s_ntall, nsh = s_nsh, nj = ntall + nsh;
    int      *merged = merge_scratch + blocks;
    for (int t_i = tid; t_i < ntall; t_i += 256) {
      int g_t = merge_scratch[t_i];
      int anc = tall_anchor[g_t];
      int lo = 0, hi = nsh;
      while (lo < hi) {
        int mid = (lo + hi) >> 1;
        if (short_anchor[h * blocks + mid] <= anc)
          lo = mid + 1;
        else
          hi = mid;
      }
      merged[t_i + lo] = g_t;
    }
    for (int s_i = tid; s_i < nsh; s_i += 256) {
      int anc = short_anchor[h * blocks + s_i];
      int lo = 0, hi = ntall;
      while (lo < hi) {
        int mid = (lo + hi) >> 1;
        if (tall_anchor[merge_scratch[mid]] < anc)
          lo = mid + 1;
        else
          hi = mid;
      }
      merged[s_i + lo] = -(h * blocks + s_i + 1);
    }
    __syncthreads();

    const int st = (nj >= 256) ? 32 : max(1, nj / 8);
    const int gs = st * 8;
    for (int j_i = tid; j_i < nj; j_i += 256) {
      int        wg = j_i % gs, g0 = j_i - wg;
      int        mp   = (g0 + gs <= nj) ? (g0 + (wg % st) * 8 + wg / st) : j_i;
      int        code = merged[mp];
      const int *src  = (code >= 0) ? (tall_jobs + size_t(code) * 10) : (short_jobs + size_t((-code) - 1) * 10);
      int       *dst  = compact_jobs10 + size_t(s_base + j_i) * 10;
#pragma unroll
      for (int u = 0; u < 10; ++u) dst[u] = src[u];
    }
    __syncthreads();
  }

  __shared__ int s_spl_base;
  if (tid == 0) {
    s_spl_base     = s_cursor;
    spl_off_cnt[0] = s_cursor;
  }
  __syncthreads();
  for (int h = 0; h < heads; ++h) {
    __shared__ int s_h_sp, s_h_dst;
    if (tid == 0) {
      s_h_sp  = spl_job_cnt[h];
      s_h_dst = s_cursor;
      s_cursor += s_h_sp;
    }
    __syncthreads();
    for (int j = tid; j < s_h_sp; j += 256) {
      const int *src = spl_jobs + (size_t(h * blocks) * 16 + j) * 10;
      int       *dst = compact_jobs10 + size_t(s_h_dst + j) * 10;
#pragma unroll
      for (int u = 0; u < 10; ++u) dst[u] = src[u];
    }
    __syncthreads();
  }
  if (tid == 0) spl_off_cnt[1] = s_cursor - s_spl_base;
}

__global__ __launch_bounds__(256) void gpu_count_reg_jobs_warp(const uint32_t *__restrict__ bitsets,
                                                               const uint32_t *__restrict__ valid_kv_mask,
                                                               const uint32_t *__restrict__ wide_kv_mask,
                                                               const int *__restrict__ compact_jobs10,
                                                               const int *__restrict__ spl_off_cnt,
                                                               int *__restrict__ job_nt,
                                                               int *__restrict__ job_nw,
                                                               int words) {
  const int tot_reg = spl_off_cnt[0];
  const int lane = threadIdx.x & 31, wid = threadIdx.x >> 5;
  const int g_warp  = blockIdx.x * 8 + wid;
  const int n_warps = gridDim.x * 8;

  for (int j = g_warp; j < tot_reg; j += n_warps) {
    const int      *jb   = compact_jobs10 + size_t(j) * 10;
    const uint32_t *bs0  = (jb[0] >= 0) ? (bitsets + size_t(jb[0]) * words) : nullptr;
    const uint32_t *bs1  = (jb[1] >= 0) ? (bitsets + size_t(jb[1]) * words) : nullptr;
    const uint32_t *bs2  = (jb[2] >= 0) ? (bitsets + size_t(jb[2]) * words) : nullptr;
    const uint32_t *bs3  = (jb[3] >= 0) ? (bitsets + size_t(jb[3]) * words) : nullptr;
    int             my_w = 0, my_n = 0;
    for (int w = lane; w < words; w += 32) {
      uint32_t u = 0u;
      if (bs0) u |= bs0[w];
      if (bs1) u |= bs1[w];
      if (bs2) u |= bs2[w];
      if (bs3) u |= bs3[w];
      uint32_t uv = u & valid_kv_mask[w];
      uint32_t uw = uv & wide_kv_mask[w];
      my_w += __popc(uw);
      my_n += __popc(uv ^ uw);
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
      my_w += __shfl_down_sync(0xffffffffu, my_w, o);
      my_n += __shfl_down_sync(0xffffffffu, my_n, o);
    }
    if (lane == 0) {
      job_nw[j] = my_w;
      job_nt[j] = my_w + my_n;
    }
  }
}

__global__ __launch_bounds__(256) void gpu_count_split_jobs_cta(const uint32_t *__restrict__ bitsets,
                                                                const uint32_t *__restrict__ valid_kv_mask,
                                                                const uint32_t *__restrict__ wide_kv_mask,
                                                                const int *__restrict__ compact_jobs10,
                                                                const int *__restrict__ spl_off_cnt,
                                                                int *__restrict__ job_nt,
                                                                int *__restrict__ job_nw,
                                                                int blocks,
                                                                int words) {
  const int      base_j = spl_off_cnt[0], n_spl = spl_off_cnt[1];
  const int      tid = threadIdx.x, lane = tid & 31, wid = tid >> 5;
  __shared__ int sw[8], sn[8], s_wu[8], s_utot;

  for (int s_i = blockIdx.x; s_i < n_spl; s_i += gridDim.x) {
    const int  j    = base_j + s_i;
    const int *jb   = compact_jobs10 + size_t(j) * 10;
    const int  r_lo = jb[8], r_hi = jb[9];
    if (r_lo >= r_hi) {
      if (tid == 0) {
        job_nw[j] = 0;
        job_nt[j] = 0;
      }
      continue;
    }
    const uint32_t *bs0 = (jb[0] >= 0) ? (bitsets + size_t(jb[0]) * words) : nullptr;
    const uint32_t *bs1 = (jb[1] >= 0) ? (bitsets + size_t(jb[1]) * words) : nullptr;
    const uint32_t *bs2 = (jb[2] >= 0) ? (bitsets + size_t(jb[2]) * words) : nullptr;
    const uint32_t *bs3 = (jb[3] >= 0) ? (bitsets + size_t(jb[3]) * words) : nullptr;

    int my_w = 0, my_n = 0, u_cur = 0;
    for (int base_w = 0; base_w < words; base_w += 256) {
      int      w = base_w + tid;
      uint32_t u = 0u, vm = 0u, wm = 0u;
      if (w < words) {
        if (bs0) u |= bs0[w];
        if (bs1) u |= bs1[w];
        if (bs2) u |= bs2[w];
        if (bs3) u |= bs3[w];
        vm = valid_kv_mask[w];
        wm = wide_kv_mask[w];
        if ((w + 1) * 32 > blocks) {
          int rem_b = blocks - w * 32;
          u &= (rem_b <= 0) ? 0u : ((rem_b >= 32) ? 0xffffffffu : ((1u << rem_b) - 1u));
        }
      }
      int pc = __popc(u), p = pc;
#pragma unroll
      for (int o = 1; o < 32; o <<= 1) {
        int up = __shfl_up_sync(0xffffffffu, p, o);
        if (lane >= o) p += up;
      }
      if (lane == 31) s_wu[wid] = p;
      __syncthreads();
      if (wid == 0) {
        int v = (lane < 8) ? s_wu[lane] : 0, wp = v;
#pragma unroll
        for (int o = 1; o < 8; o <<= 1) {
          int up = __shfl_up_sync(0xffffffffu, wp, o);
          if (lane >= o) wp += up;
        }
        if (lane < 8) s_wu[lane] = wp - v;
        if (lane == 7) s_utot = wp;
      }
      __syncthreads();
      int rk_base = u_cur + s_wu[wid] + (p - pc);
      if (rk_base >= r_hi || rk_base + pc <= r_lo)
        u = 0u;
      else if (rk_base < r_lo || rk_base + pc > r_hi) {
        uint32_t u_filt = 0u, tmp = u;
        int      rk = rk_base;
        while (tmp) {
          uint32_t lsb = tmp & (~tmp + 1u);
          tmp ^= lsb;
          if (rk >= r_lo && rk < r_hi) u_filt |= lsb;
          ++rk;
        }
        u = u_filt;
      }
      uint32_t uv = u & vm, uw = uv & wm;
      my_w += __popc(uw);
      my_n += __popc(uv ^ uw);
      u_cur += s_utot;
      __syncthreads();
      if (u_cur >= r_hi) break;
    }
    for (int off = 16; off > 0; off >>= 1) {
      my_w += __shfl_down_sync(0xffffffffu, my_w, off);
      my_n += __shfl_down_sync(0xffffffffu, my_n, off);
    }
    if (lane == 0) {
      sw[wid] = my_w;
      sn[wid] = my_n;
    }
    __syncthreads();
    if (tid == 0) {
      int tw    = sw[0] + sw[1] + sw[2] + sw[3] + sw[4] + sw[5] + sw[6] + sw[7];
      int tn    = sn[0] + sn[1] + sn[2] + sn[3] + sn[4] + sn[5] + sn[6] + sn[7];
      job_nw[j] = tw;
      job_nt[j] = tw + tn;
    }
    __syncthreads();
  }
}

__global__ __launch_bounds__(256) void gpu_sort_reg_windows_kernel(const int *__restrict__ compact_jobs10,
                                                                   const int *__restrict__ head_reg_off,
                                                                   const int *__restrict__ head_reg_cnt,
                                                                   const int *__restrict__ job_nt,
                                                                   const int *__restrict__ job_nw,
                                                                   int *__restrict__ sorted_reg_jobs10,
                                                                   int *__restrict__ sorted_reg_nt,
                                                                   int *__restrict__ sorted_reg_nw) {
  const int w_id = blockIdx.x, h = blockIdx.y, tid = threadIdx.x;
  const int roff = head_reg_off[h], rcnt = head_reg_cnt[h];
  const int w0 = w_id * 256;
  if (w0 >= rcnt) return;
  const int wl = min(256, rcnt - w0);

  __shared__ int s_cost[256];
  if (tid < wl) {
    int gi      = roff + w0 + tid;
    s_cost[tid] = job_nt[gi] + job_nw[gi];
  }
  __syncthreads();

  if (tid < wl) {
    int gi   = roff + w0 + tid;
    int my_c = s_cost[tid], rk = 0;
    for (int k = 0; k < wl; ++k) {
      int kc = s_cost[k];
      if (kc > my_c || (kc == my_c && k < tid)) ++rk;
    }
    int        dst_i = roff + w0 + rk;
    const int *src   = compact_jobs10 + size_t(gi) * 10;
    int       *dst   = sorted_reg_jobs10 + size_t(dst_i) * 10;
#pragma unroll
    for (int u = 0; u < 10; ++u) dst[u] = src[u];
    sorted_reg_nt[dst_i] = job_nt[gi];
    sorted_reg_nw[dst_i] = job_nw[gi];
  }
}

__global__ __launch_bounds__(256) void gpu_finalize_linear_kernel(const int *__restrict__ compact_jobs10,
                                                                  const int *__restrict__ sorted_reg_jobs10,
                                                                  const int *__restrict__ sorted_reg_nt,
                                                                  const int *__restrict__ sorted_reg_nw,
                                                                  const int *__restrict__ spl_off_cnt,
                                                                  const int *__restrict__ job_nt,
                                                                  const int *__restrict__ job_nw,
                                                                  const int *__restrict__ emp_rows,
                                                                  const int *__restrict__ emp_cnt,
                                                                  int *__restrict__ final_jobs8,
                                                                  int *__restrict__ final_lohi,
                                                                  int *__restrict__ final_off,
                                                                  int *__restrict__ final_nw,
                                                                  int *__restrict__ final_nt,
                                                                  int *__restrict__ out_meta4,
                                                                  const int *__restrict__ sp_rows_cnt,
                                                                  const int *__restrict__ plan_cfg,
                                                                  int heads,
                                                                  int blocks) {
  const int tid = threadIdx.x, lane = tid & 31, wid = tid >> 5;
  const int tot_reg = spl_off_cnt[0], spl_tot = spl_off_cnt[1];

  __shared__ int s_b_cnt[64], s_b_off[64], s_max_cost, s_hv_tot, s_tl_tot;
  if (tid < 64) s_b_cnt[tid] = 0;
  if (tid == 0) s_max_cost = 256;
  __syncthreads();

  int my_mc = 256;
  for (int i = tid; i < spl_tot; i += 256) {
    int g = tot_reg + i;
    int c = job_nt[g] + job_nw[g];
    if (c > my_mc) my_mc = c;
  }
  for (int o = 16; o > 0; o >>= 1) my_mc = max(my_mc, __shfl_down_sync(0xffffffffu, my_mc, o));
  if (lane == 0) atomicMax(&s_max_cost, my_mc);
  __syncthreads();

  const int mc = s_max_cost;
  for (int i = tid; i < spl_tot; i += 256) {
    int g  = tot_reg + i;
    int nt = job_nt[g], c = nt + job_nw[g];
    int b = (nt >= 100) ? min(31, 31 - (c * 31) / max(1, mc)) : (32 + min(31, 31 - (c * 31) / 200));
    atomicAdd(&s_b_cnt[b], 1);
  }
  __syncthreads();

  if (tid == 0) {
    int hv = 0;
    for (int b = 0; b < 32; ++b) {
      s_b_off[b] = hv;
      hv += s_b_cnt[b];
    }
    s_hv_tot = hv;
    int tl   = 0;
    for (int b = 32; b < 64; ++b) {
      s_b_off[b] = hv + tot_reg + tl;
      tl += s_b_cnt[b];
    }
    s_tl_tot = tl;
  }
  __syncthreads();

  for (int i = tid; i < spl_tot; i += 256) {
    int        g  = tot_reg + i;
    int        nt = job_nt[g], nw = job_nw[g], c = nt + nw;
    int        b       = (nt >= 100) ? min(31, 31 - (c * 31) / max(1, mc)) : (32 + min(31, 31 - (c * 31) / 200));
    int        out_pos = atomicAdd(&s_b_off[b], 1);
    const int *src     = compact_jobs10 + size_t(g) * 10;
    int       *dst     = final_jobs8 + size_t(out_pos) * 8;
#pragma unroll
    for (int u = 0; u < 8; ++u) dst[u] = src[u];
    final_lohi[out_pos * 2 + 0] = src[8];
    final_lohi[out_pos * 2 + 1] = src[9];
    final_nt[out_pos]           = nt;
    final_nw[out_pos]           = nw;
  }

  const int reg_dst_base = s_hv_tot;
  for (int i = tid; i < tot_reg; i += 256) {
    int        out_pos = reg_dst_base + i;
    const int *src     = sorted_reg_jobs10 + size_t(i) * 10;
    int       *dst     = final_jobs8 + size_t(out_pos) * 8;
#pragma unroll
    for (int u = 0; u < 8; ++u) dst[u] = src[u];
    final_lohi[out_pos * 2 + 0] = src[8];
    final_lohi[out_pos * 2 + 1] = src[9];
    final_nt[out_pos]           = sorted_reg_nt[i];
    final_nw[out_pos]           = sorted_reg_nw[i];
  }
  __syncthreads();

  __shared__ int s_cur_out;
  if (tid == 0) s_cur_out = s_hv_tot + tot_reg + s_tl_tot;
  __syncthreads();
  for (int h = 0; h < heads; ++h) {
    int ne    = emp_cnt[h];
    int n_ej  = (ne + 1) >> 1;
    int h_off = h * blocks;
    for (int ej = tid; ej < n_ej; ej += 256) {
      int  g0                     = emp_rows[h_off + ej * 2];
      int  g1                     = (ej * 2 + 1 < ne) ? emp_rows[h_off + ej * 2 + 1] : -1;
      int  out_pos                = s_cur_out + ej;
      int *dst                    = final_jobs8 + size_t(out_pos) * 8;
      dst[0]                      = h_off + g0;
      dst[1]                      = h_off + g0;
      dst[2]                      = (g1 >= 0) ? (h_off + g1) : -1;
      dst[3]                      = (g1 >= 0) ? (h_off + g1) : -1;
      dst[4]                      = (0) | (32 << 8) | (0 << 16) | (32 << 24);
      dst[5]                      = 0;
      dst[6]                      = 0;
      dst[7]                      = h;
      final_lohi[out_pos * 2 + 0] = 0;
      final_lohi[out_pos * 2 + 1] = 0;
      final_nt[out_pos]           = 0;
      final_nw[out_pos]           = 0;
    }
    __syncthreads();
    if (tid == 0) s_cur_out += n_ej;
    __syncthreads();
  }

  const int      tot_jobs = s_cur_out;
  __shared__ int s_wp[8], s_run;
  if (tid == 0) s_run = 0;
  __syncthreads();
  for (int base = 0; base < tot_jobs; base += 256) {
    int idx = base + tid;
    int v = (idx < tot_jobs) ? final_nt[idx] : 0, p = v;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
      int u = __shfl_up_sync(0xffffffffu, p, o);
      if (lane >= o) p += u;
    }
    if (lane == 31) s_wp[wid] = p;
    __syncthreads();
    if (wid == 0) {
      int wv = (lane < 8) ? s_wp[lane] : 0, wp = wv;
#pragma unroll
      for (int o = 1; o < 8; o <<= 1) {
        int u = __shfl_up_sync(0xffffffffu, wp, o);
        if (lane >= o) wp += u;
      }
      if (lane < 8) s_wp[lane] = s_run + wp - wv;
      if (lane == 7) s_run += wp;
    }
    __syncthreads();
    if (idx < tot_jobs) final_off[idx] = s_wp[wid] + p - v;
    __syncthreads();
  }

  if (tid == 0) {
    out_meta4[0] = tot_jobs;
    out_meta4[1] = sp_rows_cnt[0];
    out_meta4[2] = plan_cfg[1];
    out_meta4[3] = s_run;
  }
}

template <int NT>
__global__ __launch_bounds__(NT) void gpu_encode_all_jobs_word_v6(const uint32_t *__restrict__ bitsets,
                                                                  const int *__restrict__ sizes,
                                                                  const uint32_t *__restrict__ valid_kv_mask,
                                                                  const uint32_t *__restrict__ wide_kv_mask,
                                                                  const uint32_t *__restrict__ full64_kv_mask,
                                                                  int *__restrict__ jobs8_inout,
                                                                  const int *__restrict__ job_r_lohi,
                                                                  const int *__restrict__ job_off,
                                                                  const int *__restrict__ job_nw,
                                                                  const int *__restrict__ job_nt,
                                                                  int       *flat_ids,
                                                                  const int *meta,
                                                                  int        blocks,
                                                                  int        words) {
  constexpr int NW = NT / 32;
  const int     j  = blockIdx.x;
  if (j >= meta[0]) return;
  int      *jb = jobs8_inout + size_t(j) * 8;
  const int nw = job_nw[j], nt = job_nt[j], loff = job_off[j];
  if (threadIdx.x == 0) {
    jb[5] = loff;
    jb[6] = (nw & 0xffff) | (nt << 16);
  }
  if (nt == 0) return;

  const int       r_lo = job_r_lohi[j * 2 + 0], r_hi = job_r_lohi[j * 2 + 1];
  const bool      full_range = (r_lo == 0 && r_hi >= blocks);
  const uint32_t *bs0        = (jb[0] >= 0) ? (bitsets + size_t(jb[0]) * words) : nullptr;
  const uint32_t *bs1        = (jb[1] >= 0) ? (bitsets + size_t(jb[1]) * words) : nullptr;
  const uint32_t *bs2        = (jb[2] >= 0) ? (bitsets + size_t(jb[2]) * words) : nullptr;
  const uint32_t *bs3        = (jb[3] >= 0) ? (bitsets + size_t(jb[3]) * words) : nullptr;

  const int      tid = threadIdx.x, lane = tid & 31, wid = tid >> 5;
  int           *out_row = flat_ids + loff;
  __shared__ int s_wu[NW], s_ww[NW], s_wn[NW], s_ut, s_wt, s_nt_sh;

  int w_cur = 0, n_cur = nw, u_cur = 0;
  for (int base_w = 0; base_w < words; base_w += NT) {
    int      w  = base_w + tid;
    uint32_t m0 = 0u, m1 = 0u, m2 = 0u, m3 = 0u, vm = 0u, wm = 0u, fm = 0u;
    if (w < words) {
      if (bs0) m0 = bs0[w];
      if (bs1) m1 = bs1[w];
      if (bs2) m2 = bs2[w];
      if (bs3) m3 = bs3[w];
      vm = valid_kv_mask[w];
      wm = wide_kv_mask[w];
      fm = full64_kv_mask[w];
    }
    uint32_t u = m0 | m1 | m2 | m3;
    if ((w + 1) * 32 > blocks) {
      int rem_b = blocks - w * 32;
      u &= (rem_b <= 0) ? 0u : ((rem_b >= 32) ? 0xffffffffu : ((1u << rem_b) - 1u));
    }

    if (!full_range) {
      int pc = __popc(u), p = pc;
#pragma unroll
      for (int o = 1; o < 32; o <<= 1) {
        int up = __shfl_up_sync(0xffffffffu, p, o);
        if (lane >= o) p += up;
      }
      if (lane == 31) s_wu[wid] = p;
      __syncthreads();
      if (wid == 0) {
        int v = (lane < NW) ? s_wu[lane] : 0, wp = v;
#pragma unroll
        for (int o = 1; o < NW; o <<= 1) {
          int up = __shfl_up_sync(0xffffffffu, wp, o);
          if (lane >= o) wp += up;
        }
        if (lane < NW) s_wu[lane] = wp - v;
        if (lane == NW - 1) s_ut = wp;
      }
      __syncthreads();
      int rk_base = u_cur + s_wu[wid] + (p - pc);
      if (rk_base >= r_hi || rk_base + pc <= r_lo) {
        u = 0u;
      } else if (rk_base < r_lo || rk_base + pc > r_hi) {
        uint32_t u_filt = 0u, tmp = u;
        int      rk = rk_base;
        while (tmp) {
          uint32_t lsb = tmp & (~tmp + 1u);
          tmp ^= lsb;
          if (rk >= r_lo && rk < r_hi) u_filt |= lsb;
          ++rk;
        }
        u = u_filt;
      }
      u_cur += s_ut;
    }

    uint32_t u_val = u & vm;
    uint32_t u_wid = u_val & wm;
    uint32_t u_nar = u_val ^ u_wid;
    int      my_w  = __popc(u_wid);
    int      my_n  = __popc(u_nar);

    int pw = my_w, pn = my_n;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
      int uw = __shfl_up_sync(0xffffffffu, pw, o);
      int un = __shfl_up_sync(0xffffffffu, pn, o);
      if (lane >= o) {
        pw += uw;
        pn += un;
      }
    }
    if (lane == 31) {
      s_ww[wid] = pw;
      s_wn[wid] = pn;
    }
    __syncthreads();
    if (wid == 0) {
      int vw = (lane < NW) ? s_ww[lane] : 0, vn = (lane < NW) ? s_wn[lane] : 0;
      int wpw = vw, wpn = vn;
#pragma unroll
      for (int o = 1; o < NW; o <<= 1) {
        int uw = __shfl_up_sync(0xffffffffu, wpw, o);
        int un = __shfl_up_sync(0xffffffffu, wpn, o);
        if (lane >= o) {
          wpw += uw;
          wpn += un;
        }
      }
      if (lane < NW) {
        s_ww[lane] = wpw - vw;
        s_wn[lane] = wpn - vn;
      }
      if (lane == NW - 1) {
        s_wt    = wpw;
        s_nt_sh = wpn;
      }
    }
    __syncthreads();

    int wp_cur = w_cur + s_ww[wid] + (pw - my_w);
    if ((u_wid & ~fm) == 0u) {
      while (u_wid) {
        int bit = __ffs(u_wid) - 1;
        u_wid &= (u_wid - 1u);
        int kv = (w << 5) + bit;
        int mk =
            int(((m0 >> bit) & 1u) | (((m1 >> bit) & 1u) << 1) | (((m2 >> bit) & 1u) << 2) | (((m3 >> bit) & 1u) << 3));
        out_row[wp_cur++] = (kv << 13) | (mk << 8) | 63;
      }
    } else {
      while (u_wid) {
        int bit = __ffs(u_wid) - 1;
        u_wid &= (u_wid - 1u);
        int kv   = (w << 5) + bit;
        int szm1 = ((fm >> bit) & 1u) ? 63 : (sizes[kv] - 1);
        int mk =
            int(((m0 >> bit) & 1u) | (((m1 >> bit) & 1u) << 1) | (((m2 >> bit) & 1u) << 2) | (((m3 >> bit) & 1u) << 3));
        out_row[wp_cur++] = (kv << 13) | (mk << 8) | szm1;
      }
    }

    int np_cur = n_cur + s_wn[wid] + (pn - my_n);
    while (u_nar) {
      int bit = __ffs(u_nar) - 1;
      u_nar &= (u_nar - 1u);
      int kv = (w << 5) + bit;
      int mk =
          int(((m0 >> bit) & 1u) | (((m1 >> bit) & 1u) << 1) | (((m2 >> bit) & 1u) << 2) | (((m3 >> bit) & 1u) << 3));
      out_row[np_cur++] = (kv << 13) | (mk << 8) | (sizes[kv] - 1);
    }

    w_cur += s_wt;
    n_cur += s_nt_sh;
    if (words > NT) __syncthreads();
    if (!full_range && u_cur >= r_hi) break;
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
                                                              BF *__restrict__ partial,
                                                              float *__restrict__ log_sums,
                                                              int blocks,
                                                              const int *__restrict__ safe,
                                                              const int *meta) {
  // The XOR swizzle repeats every 256 16-byte vectors.
  extern __shared__ __align__(4096) BF dyn_smem[];
  if (meta && blockIdx.x >= meta[0]) return;
  BF *q_smem = dyn_smem;                   // 32 KB
  BF *p_smem = dyn_smem + 4 * HalfPanel;   // 16 KB
  BF *k_smem = dyn_smem + 6 * HalfPanel;   // 32 KB (Ping-Pong K[0], K[1])
  BF *v_smem = dyn_smem + 10 * HalfPanel;  // 16 KB

  const int head = jobs[blockIdx.x * 8 + 7] & 0xffff;
  if (safe && !safe[head]) return;

  const int tid = threadIdx.x, lane = tid & 7;
  const int squad4       = tid >> 7;
  const int row_in_squad = (tid >> 3) & 15;

  const unsigned bt       = static_cast<unsigned>(jobs[blockIdx.x * 8 + 6]);
  const int      boundary = static_cast<int>(bt & 0xffffu);
  const int      tiles    = static_cast<int>(bt >> 16);

  if (tiles == 0) {
    const int my_q_row = jobs[blockIdx.x * 8 + squad4];
    if (my_q_row >= 0) {
      const int my_r_base  = (static_cast<unsigned>(jobs[blockIdx.x * 8 + 4]) >> (squad4 * 8)) & 0xffu;
      const int my_q_valid = sizes[my_q_row - head * blocks];
#pragma unroll
      for (int band = 0; band < 2; ++band) {
        int r_in_blk = my_r_base + row_in_squad + band * 16;
        if (r_in_blk < my_q_valid) {
          size_t dst_base = (static_cast<size_t>(my_q_row) * Rows + r_in_blk) * HeadDim + lane;
#pragma unroll
          for (int t = 0; t < 16; ++t) out[dst_base + 8 * t] = __float2bfloat16(0.f);
        }
      }
    }
    return;
  }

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

  const int   qa     = descriptor(q_smem + squad4 * (32 * 128), 5);
  const int   qb     = qa + 4096;
  const int   vd     = (__cvta_generic_to_shared(v_smem) & 0x3ffff) | (6 << 18) | (2 << 21);
  const float lscale = DefaultLogitScale;

  int   output_frag[32] = {};
  float mass[2]         = {};

  auto consume = [&](auto width_tag, int begin, int end) {
    constexpr int width    = decltype(width_tag)::value;
    constexpr int per_lane = width / 8;
    using Packed           = std::conditional_t<width == 32, uint2, uint4>;
    const int pd           = descriptor(p_smem + squad4 * 2048, width == 32 ? 4 : 5);

    BF *const     sp_base   = p_smem + squad4 * 2048;
    Packed *const sp_b0     = reinterpret_cast<Packed *>(probability_vector<width>(sp_base, row_in_squad, lane));
    Packed *const sp_b1     = reinterpret_cast<Packed *>(probability_vector<width>(sp_base, row_in_squad + 16, lane));
    auto          step_tile = [&](int low_slot, int j) {
      BF       *low_key = k_smem + low_slot * Panel;
      const int ka      = descriptor(low_key, 5);
      const int kb      = descriptor(width == 64 ? (low_key + HalfPanel) : (low_key + 32 * 64), 5);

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
        // Issue K[j+1] BEFORE sqmma_wait so K[j+1] TME overlaps Q*K[j] SQMMA!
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
        if (valid >= width) {
#pragma unroll
          for (int band = 0; band < 2; ++band) {
            Packed p_pack;
            float  lmass = mass[band];
#pragma unroll
            for (int s = 0; s < per_lane; s += 4) {
              Float4 vals;
#pragma unroll
              for (int i = 0; i < 4; ++i) {
                float v_e = __musa_exp2_f(__int_as_float(scores[band * per_lane + s + i]) * lscale);
                lmass += v_e;
                vals[i] = v_e;
              }
              pack_probabilities<width>(p_pack, vals, s);
            }
            mass[band]              = lmass;
            *(band ? sp_b1 : sp_b0) = p_pack;
          }
        } else {
#pragma unroll
          for (int band = 0; band < 2; ++band) {
            Packed p_pack;
            float  lmass = mass[band];
#pragma unroll
            for (int s = 0; s < per_lane; s += 4) {
              Float4 vals;
#pragma unroll
              for (int i = 0; i < 4; ++i) {
                float v_e = __musa_exp2_f(__int_as_float(scores[band * per_lane + s + i]) * lscale);
                float w   = (lane * per_lane + s + i < valid) ? v_e : 0.0f;
                lmass += w;
                vals[i] = w;
              }
              pack_probabilities<width>(p_pack, vals, s);
            }
            mass[band]              = lmass;
            *(band ? sp_b1 : sp_b0) = p_pack;
          }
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

#pragma unroll 1
    for (int j = begin; j < end; ++j) {
      step_tile(j & 1, j);
    }
  };

  consume(std::integral_constant<int, 64>{}, 0, boundary);
  consume(std::integral_constant<int, 32>{}, boundary, tiles);

  const int my_q_row = jobs[blockIdx.x * 8 + squad4];
  if (my_q_row < 0) return;
  const int      my_r_base       = (static_cast<unsigned>(jobs[blockIdx.x * 8 + 4]) >> (squad4 * 8)) & 0xffu;
  const unsigned hf              = static_cast<unsigned>(jobs[blockIdx.x * 8 + 7]);
  const bool     is_split        = ((hf >> 16) & 1u) != 0;
  const int      n_splits        = (hf >> 31) ? 8 : 16;
  const int      split_slot_base = static_cast<int>((hf >> 17) & 0x3fffu);
  const int      my_split_slot   = split_slot_base + (squad4 >> 1) * n_splits;

#pragma unroll
  for (int band = 0; band < 2; ++band) {
    float msum = mass[band];
#pragma unroll
    for (int bit = 1; bit < 8; bit <<= 1) msum += __shfl_xor_sync(0xffffffffu, msum, bit, 8);
    float     inv      = msum > 0.f ? (1.f / msum) : 0.f;
    const int r_in_blk = my_r_base + row_in_squad + band * 16;
    if (r_in_blk >= sizes[my_q_row - head * blocks]) continue;
    if (!is_split) {
      const size_t dst_base = (static_cast<size_t>(my_q_row) * Rows + r_in_blk) * HeadDim + lane;
#pragma unroll
      for (int t = 0; t < 16; ++t)
        out[dst_base + 8 * t] = __float2bfloat16(__int_as_float(output_frag[band * 16 + t]) * inv);
    } else {
      const int pslot = my_split_slot * Rows + r_in_blk;
      if (lane == 0) log_sums[pslot] = msum > 0.f ? __mt_log_f32(msum) : -INFINITY;
      BF *pdst = partial + static_cast<size_t>(pslot) * HeadDim + lane;
#pragma unroll
      for (int t = 0; t < 16; ++t) pdst[8 * t] = __float2bfloat16(__int_as_float(output_frag[band * 16 + t]) * inv);
    }
  }
}

template <int Splits>
__global__ __launch_bounds__(128) void merge_splits_var(const BF *__restrict__ partial,
                                                        const float *__restrict__ lse,
                                                        BF *__restrict__ out,
                                                        const int *__restrict__ split_rows,
                                                        const int *meta,
                                                        const int *sizes,
                                                        int        blocks,
                                                        const int *safe) {
  const int idx = blockIdx.x;
  if (idx >= meta[1] || meta[2] != Splits || !safe[split_rows[idx] / blocks]) return;
  const int r_grp = blockIdx.y;
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int row = r_grp * 4 + warp;
  if (row >= sizes[split_rows[idx] % blocks]) return;
  const int   base_slot = idx * Splits;
  const float lw        = (lane < Splits) ? lse[(base_slot + lane) * Rows + row] : -INFINITY;
  float       mx        = lw;
#pragma unroll
  for (int bit = 1; bit < Splits; bit <<= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, bit, Splits));
  float w   = (lane < Splits && mx > -INFINITY) ? __musa_exp2_f((lw - mx) * 1.44269504089f) : 0.f;
  float tot = w;
#pragma unroll
  for (int bit = 1; bit < Splits; bit <<= 1) tot += __shfl_xor_sync(0xffffffffu, tot, bit, Splits);
  float norm_w = tot > 0.f ? (w / tot) : 0.f;

  Float4 acc{};
#pragma unroll
  for (int s = 0; s < Splits; ++s) {
    float       ws = __shfl_sync(0xffffffffu, norm_w, s, 32);
    const uint2 pk =
        reinterpret_cast<const uint2 *>(partial + static_cast<size_t>((base_slot + s) * Rows + row) * HeadDim)[lane];
    acc[0] = fmaf(__uint_as_float(pk.x << 16), ws, acc[0]);
    acc[1] = fmaf(__uint_as_float(pk.x & 0xffff0000u), ws, acc[1]);
    acc[2] = fmaf(__uint_as_float(pk.y << 16), ws, acc[2]);
    acc[3] = fmaf(__uint_as_float(pk.y & 0xffff0000u), ws, acc[3]);
  }
  uint2 res   = __builtin_bit_cast(uint2, __musa_mul_bff_bst4_sv(1.0f, acc));
  BF   *dst_p = out + (static_cast<size_t>(split_rows[idx]) * Rows + row) * HeadDim + lane * 4;
  if ((reinterpret_cast<uintptr_t>(dst_p) & 7u) == 0u) {
    *reinterpret_cast<uint2 *>(dst_p) = res;
  } else {
    uint16_t *d16 = reinterpret_cast<uint16_t *>(dst_p);
    d16[0]        = uint16_t(res.x);
    d16[1]        = uint16_t(res.x >> 16);
    d16[2]        = uint16_t(res.y);
    d16[3]        = uint16_t(res.y >> 16);
  }
}

__global__ __launch_bounds__(128) void sparse_online_fallback(const BF *__restrict__ q,
                                                              const BF *__restrict__ k,
                                                              const BF *__restrict__ v,
                                                              const int *__restrict__ sizes,
                                                              const uint8_t *__restrict__ mask,
                                                              BF *__restrict__ out,
                                                              int blocks,
                                                              const int *__restrict__ safe,
                                                              float logit_scale) {
  const int head = blockIdx.y;
  if (safe && safe[head]) return;
  for (int qb = blockIdx.x; qb < blocks; qb += gridDim.x) {
    const int row_idx = head * blocks + qb;
    const int q_len   = sizes[qb];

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
      int       kv_len = sizes[kvb];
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
}

__global__ __launch_bounds__(256) void gpu_mask_to_bitsets_deg(const uint8_t *__restrict__ mask,
                                                               uint32_t *__restrict__ bitsets,
                                                               int *__restrict__ row_deg,
                                                               int        total_rows,
                                                               int        blocks,
                                                               int        words,
                                                               const int *sizes) {
  const int r = blockIdx.x;
  if (r >= total_rows) return;
  const int      tid = threadIdx.x, lane = tid & 31, wid = tid >> 5;
  const uint8_t *mrow   = mask + size_t(r) * blocks;
  uint32_t      *dst    = bitsets + size_t(r) * words;
  int            my_deg = 0;
  for (int w = wid; w < words; w += 8) {
    int      kv = (w << 5) + lane;
    bool     on = (kv < blocks) && sizes[kv] > 0 && (mrow[kv] != 0);
    uint32_t u  = __ballot_sync(0xffffffffu, on);
    if (lane == 0) {
      dst[w] = u;
      my_deg += __popc(u);
    }
  }
  __shared__ int s_deg[8];
  if (lane == 0) s_deg[wid] = my_deg;
  __syncthreads();
  if (tid == 0) row_deg[r] = s_deg[0] + s_deg[1] + s_deg[2] + s_deg[3] + s_deg[4] + s_deg[5] + s_deg[6] + s_deg[7];
}

// Unpaired control: one query tile per CTA.
__global__ void encode_single(const uint32_t *bits, const int *sizes, int *entries, int *jobs, int n, int words) {
  int a = blockIdx.x, lane = threadIdx.x;

  int head   = a / n;
  int offset = a * n;
  int count = 0, boundary = 0;
  for (int pass = 0; pass < 2; ++pass) {
    for (int w = 0; w < words; ++w) {
      unsigned x      = bits[a * words + w];
      int      tile   = w * 32 + lane;
      int      length = tile < n ? min(64, sizes[tile]) : 0;
      int      routes = ((x >> lane) & 1) * 3;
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
    job[2] = job[3] = -1;
    job[4]          = (32 << 8) | (32 << 24);
    job[5]          = offset;
    job[6]          = boundary | (count << 16);
    job[7]          = head;
  }
}

void build_plan(const int     *sizes,
                const uint8_t *mask,
                uint32_t      *bitsets,
                int           *work_buf,
                int           *final_jobs8,
                int           *split_rows_out,
                int           *out_meta4_dev,
                int            capacity,
                int           *entries,
                int            heads,
                int            blocks,
                musaStream_t   st) {
  const int    HN       = heads * blocks;
  const int    words    = max(1, (blocks + 31) / 32);
  const int    n_wins   = (blocks + 255) / 256;
  const size_t max_jobs = size_t(HN) * 17 + 64;

  int *cur   = work_buf;
  auto alloc = [&](size_t n) -> int * {
    int *p = cur;
    cur += ((n + 63) & ~size_t(63));
    return p;
  };

  int      *final_lohi = alloc(max_jobs * 2);
  int      *final_off  = alloc(max_jobs);
  int      *final_nw   = alloc(max_jobs);
  int      *final_nt   = alloc(max_jobs);
  uint32_t *valid_kv   = reinterpret_cast<uint32_t *>(alloc(words));
  uint32_t *wide_kv    = reinterpret_cast<uint32_t *>(alloc(words));
  uint32_t *full64_kv  = reinterpret_cast<uint32_t *>(alloc(words));

  int *row_deg      = alloc(HN);
  int *emp_rows     = alloc(HN);
  int *emp_cnt      = alloc(heads);
  int *spl_rows_in  = alloc(HN);
  int *spl_cnt_in   = alloc(heads);
  int *short_rows   = alloc(HN);
  int *short_cnt    = alloc(heads);
  int *short_used   = alloc(HN);
  int *short_mate   = alloc(HN);
  int *tall_rows    = alloc(HN);
  int *tall_cnt     = alloc(heads);
  int *tall_used    = alloc(HN);
  int *tall_mate    = alloc(HN);
  int *best_partner = alloc(HN);
  int *best_score   = alloc(HN);
  int *plan_cfg     = alloc(8);
  int *sp_rows_cnt  = alloc(8);
  int *sp_ord_buf   = alloc(HN);

  int      *pair_q0    = alloc(HN);
  int      *pair_q1    = alloc(HN);
  int      *pair_bs_id = alloc(HN);
  int      *pair_cnt   = alloc(heads);
  int      *pair_used  = alloc(HN);
  int      *pair_mate  = alloc(HN);
  uint32_t *pair_bs    = reinterpret_cast<uint32_t *>(alloc(size_t(HN) * words));

  int *tall_jobs      = alloc(size_t(heads) * n_wins * 256 * 10);
  int *tall_anchor    = alloc(size_t(heads) * n_wins * 256);
  int *head_tall_jcnt = alloc(heads * n_wins);

  int *short_jobs   = alloc(size_t(HN) * 10);
  int *short_anchor = alloc(HN);
  int *short_jcnt   = alloc(heads);

  int *spl_jobs = alloc(size_t(HN) * 16 * 10);
  int *spl_jcnt = alloc(heads);

  int *compact_jobs10    = alloc(max_jobs * 10);
  int *sorted_reg_jobs10 = alloc(size_t(HN) * 10);
  int *sorted_reg_nt     = alloc(HN);
  int *sorted_reg_nw     = alloc(HN);
  int *head_reg_off      = alloc(heads);
  int *head_reg_cnt      = alloc(heads);
  int *spl_off_cnt       = alloc(8);
  int *merge_scratch     = alloc(size_t(blocks) * 4 + 256);

  int *job_nt = alloc(max_jobs);
  int *job_nw = alloc(max_jobs);

  gpu_mask_to_bitsets_deg<<<HN, 256, 0, st>>>(mask, bitsets, row_deg, HN, blocks, words, sizes);
  gpu_plan_global_thresholds<<<1, 256, 0, st>>>(
      sizes, row_deg, valid_kv, wide_kv, full64_kv, plan_cfg, sp_rows_cnt, spl_jcnt, heads, blocks, words);
  gpu_plan_partition_head<<<heads, 256, 0, st>>>(sizes,
                                                 row_deg,
                                                 plan_cfg,
                                                 emp_rows,
                                                 emp_cnt,
                                                 spl_rows_in,
                                                 spl_cnt_in,
                                                 short_rows,
                                                 short_cnt,
                                                 short_used,
                                                 tall_rows,
                                                 tall_cnt,
                                                 tall_used,
                                                 blocks);

  // Tall-Q: 2 Warp-Coalesced 512-Window Passes ({0, 256}), each accepting Mutual + Wait-Free CAS
  size_t    smem_sc        = (words <= 128) ? 0 : (size_t(words) * sizeof(uint32_t));
  const int tall_shifts[2] = {0, 256};
  for (int p = 0; p < 2; ++p) {
    gpu_score_warp_coalesced_kernel<512, true><<<dim3(blocks, heads), 256, smem_sc, st>>>(
        bitsets, tall_rows, tall_cnt, tall_used, best_partner, best_score, blocks, words, tall_shifts[p]);
    gpu_accept_mutual_kernel<<<dim3(n_wins, heads), 256, 0, st>>>(
        tall_cnt, tall_used, tall_mate, best_partner, best_score, blocks);
    gpu_accept_greedy_cas_kernel<<<dim3(n_wins, heads), 256, 0, st>>>(
        tall_cnt, tall_used, tall_mate, best_partner, best_score, blocks, 16);
    gpu_accept_greedy_cas_kernel<<<dim3(n_wins, heads), 256, 0, st>>>(
        tall_cnt, tall_used, tall_mate, best_partner, best_score, blocks, 1);
  }
  gpu_emit_tall_256_jobs_kernel<<<dim3(n_wins, heads), 256, 0, st>>>(
      tall_rows, tall_cnt, tall_used, tall_mate, tall_jobs, tall_anchor, head_tall_jcnt, blocks, n_wins);

  // Short-Q: Compact grid-stride Stage A (shorts->pairs) + Stage B (pairs->quads)
  int sh_ctas     = min(blocks, 128);
  int sh_acc_ctas = max(1, (sh_ctas + 255) / 256);
  gpu_score_warp_coalesced_kernel<256, true><<<dim3(sh_ctas, heads), 256, smem_sc, st>>>(
      bitsets, short_rows, short_cnt, short_used, best_partner, best_score, blocks, words, 0);
  gpu_accept_mutual_kernel<<<dim3(sh_acc_ctas, heads), 256, 0, st>>>(
      short_cnt, short_used, short_mate, best_partner, best_score, blocks);
  gpu_accept_greedy_cas_kernel<<<dim3(sh_acc_ctas, heads), 256, 0, st>>>(
      short_cnt, short_used, short_mate, best_partner, best_score, blocks, 8);
  gpu_accept_greedy_cas_kernel<<<dim3(sh_acc_ctas, heads), 256, 0, st>>>(
      short_cnt, short_used, short_mate, best_partner, best_score, blocks, 1);
  gpu_compact_short_pairs_head<<<heads, 256, 0, st>>>(
      short_rows, short_cnt, short_used, short_mate, pair_q0, pair_q1, pair_bs_id, pair_cnt, pair_used, blocks);

  int pr_ctas     = max(1, min((blocks + 1) / 2, 128));
  int pr_acc_ctas = max(1, (pr_ctas + 255) / 256);
  gpu_build_pair_union_bitsets<<<dim3(pr_ctas, heads), 128, 0, st>>>(
      bitsets, pair_q0, pair_q1, pair_cnt, pair_bs, blocks, words);
  gpu_score_warp_coalesced_kernel<128, false><<<dim3(pr_ctas, heads), 256, smem_sc, st>>>(
      pair_bs, pair_bs_id, pair_cnt, pair_used, best_partner, best_score, blocks, words, 0);
  gpu_accept_mutual_kernel<<<dim3(pr_acc_ctas, heads), 256, 0, st>>>(
      pair_cnt, pair_used, pair_mate, best_partner, best_score, blocks);
  gpu_accept_greedy_cas_kernel<<<dim3(pr_acc_ctas, heads), 256, 0, st>>>(
      pair_cnt, pair_used, pair_mate, best_partner, best_score, blocks, 8);
  gpu_accept_greedy_cas_kernel<<<dim3(pr_acc_ctas, heads), 256, 0, st>>>(
      pair_cnt, pair_used, pair_mate, best_partner, best_score, blocks, 1);
  gpu_emit_short_quads_head<<<heads, 256, 0, st>>>(
      pair_q0, pair_q1, pair_cnt, pair_used, pair_mate, short_jobs, short_anchor, short_jcnt, blocks);

  gpu_sort_splits_head<<<heads, 256, 0, st>>>(row_deg, spl_rows_in, spl_cnt_in, sp_ord_buf, blocks);
  gpu_pair_splits_parallel<<<dim3((blocks + 1) / 2, heads), 256, 0, st>>>(bitsets,
                                                                          row_deg,
                                                                          plan_cfg,
                                                                          sp_ord_buf,
                                                                          spl_cnt_in,
                                                                          spl_jobs,
                                                                          spl_jcnt,
                                                                          split_rows_out,
                                                                          sp_rows_cnt,
                                                                          blocks,
                                                                          words);

  gpu_compact_before_count_kernel<<<1, 256, 0, st>>>(tall_jobs,
                                                     tall_anchor,
                                                     head_tall_jcnt,
                                                     short_jobs,
                                                     short_anchor,
                                                     short_jcnt,
                                                     spl_jobs,
                                                     spl_jcnt,
                                                     compact_jobs10,
                                                     head_reg_off,
                                                     head_reg_cnt,
                                                     spl_off_cnt,
                                                     merge_scratch,
                                                     heads,
                                                     blocks,
                                                     n_wins);

  int reg_ctas = min(1024, max(60, (HN / 2 + 7) / 8));
  gpu_count_reg_jobs_warp<<<reg_ctas, 256, 0, st>>>(
      bitsets, valid_kv, wide_kv, compact_jobs10, spl_off_cnt, job_nt, job_nw, words);
  gpu_count_split_jobs_cta<<<min(2048, max(60, HN)), 256, 0, st>>>(
      bitsets, valid_kv, wide_kv, compact_jobs10, spl_off_cnt, job_nt, job_nw, blocks, words);

  gpu_sort_reg_windows_kernel<<<dim3(n_wins, heads), 256, 0, st>>>(
      compact_jobs10, head_reg_off, head_reg_cnt, job_nt, job_nw, sorted_reg_jobs10, sorted_reg_nt, sorted_reg_nw);

  gpu_finalize_linear_kernel<<<1, 256, 0, st>>>(compact_jobs10,
                                                sorted_reg_jobs10,
                                                sorted_reg_nt,
                                                sorted_reg_nw,
                                                spl_off_cnt,
                                                job_nt,
                                                job_nw,
                                                emp_rows,
                                                emp_cnt,
                                                final_jobs8,
                                                final_lohi,
                                                final_off,
                                                final_nw,
                                                final_nt,
                                                out_meta4_dev,
                                                sp_rows_cnt,
                                                plan_cfg,
                                                heads,
                                                blocks);

  // Keep counts on the device. Extra CTAs retire before reading a job.
  gpu_encode_all_jobs_word_v6<128><<<capacity, 128, 0, st>>>(bitsets,
                                                             sizes,
                                                             valid_kv,
                                                             wide_kv,
                                                             full64_kv,
                                                             final_jobs8,
                                                             final_lohi,
                                                             final_off,
                                                             final_nw,
                                                             final_nt,
                                                             entries,
                                                             out_meta4_dev,
                                                             blocks,
                                                             words);
}
void twin_vsa_forward(TensorView q,
                      TensorView k,
                      TensorView v,
                      TensorView mask,
                      TensorView sizes,
                      TensorView out,
                      TensorView packed_k,
                      TensorView scratch,
                      TensorView partial,
                      TensorView lse,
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

  CHECK_INPUT_AND_TYPE(partial, dl_bfloat16);
  CHECK_INPUT_AND_TYPE(lse, dl_float32);
  CHECK_DEVICE(partial, q);
  CHECK_DEVICE(lse, q);
  const int     split_limit = pair_rows ? std::min(1024, (rows + 9) / 10) : 0;
  const int     capacity    = rows + 16 * split_limit;
  const int64_t slots       = int64_t(split_limit) * 16 * Rows;
  TVM_FFI_ICHECK_GE(partial.numel(), slots * HeadDim);
  TVM_FFI_ICHECK_GE(lse.numel(), slots);
  const int64_t work_size = pair_rows ? int64_t(rows) * (380 + words) + int64_t(heads) * ((n + 255) / 256) * 256 * 12 +
                                            (int64_t(rows) * 17 + 256) * 22 + int64_t(n) * 16 + 65536
                                      : 0;
  TVM_FFI_ICHECK_LT(int64_t(rows) * n, int64_t(1) << 31);
  TVM_FFI_ICHECK_GE(scratch.numel(), int64_t(rows) * (3 + words + n) + heads + 4 + 8 * capacity + work_size);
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

  auto         *flags = static_cast<int *>(scratch.data_ptr());
  int          *safe = flags + rows, *split_rows = safe + heads, *meta = split_rows + rows;
  int          *deg = meta + 4, *jobs = deg + rows, *entries = jobs + 8 * capacity;
  int          *work  = entries + size_t(rows) * n;
  auto         *bits  = reinterpret_cast<uint32_t *>(work + work_size);
  auto         *parts = static_cast<BF *>(partial.data_ptr());
  auto         *logs  = static_cast<float *>(lse.data_ptr());
  constexpr int smem  = 12 * HalfPanel * sizeof(BF);
  MATE_MUSA_RUNTIME_CHECK(musaFuncSetAttribute(twin_vsa_4squad_96k, musaFuncAttributeMaxDynamicSharedMemorySize, smem));
  prepare_k_coalesced<<<dim3(n, heads), 256, 0, stream>>>(qptr, kptr, vptr, lens, pk, flags, n);
  reduce_bounds_kernel<<<heads, 256, 0, stream>>>(vptr, flags, safe, n);
  if (pair_rows) {
    build_plan(lens, mask_ptr, bits, work, jobs, split_rows, meta, capacity, entries, heads, n, stream);
  } else {
    gpu_mask_to_bitsets_deg<<<rows, 256, 0, stream>>>(mask_ptr, bits, deg, rows, n, words, lens);
    encode_single<<<rows, 32, 0, stream>>>(bits, lens, entries, jobs, n, words);
  }
  MATE_CHECK_MUSA_KERNEL_LAUNCH();
  twin_vsa_4squad_96k<<<capacity, 512, smem, stream>>>(
      qptr, pk, vptr, lens, jobs, entries, result, parts, logs, n, safe, pair_rows ? meta : nullptr);
  MATE_CHECK_MUSA_KERNEL_LAUNCH();
  if (pair_rows) {
    merge_splits_var<8>
        <<<dim3(split_limit, 16), 128, 0, stream>>>(parts, logs, result, split_rows, meta, lens, n, safe);
    merge_splits_var<16>
        <<<dim3(split_limit, 16), 128, 0, stream>>>(parts, logs, result, split_rows, meta, lens, n, safe);
  }
  sparse_online_fallback<<<dim3(std::min(n, 120), heads), 128, 0, stream>>>(
      qptr, kptr, vptr, lens, mask_ptr, result, n, safe, DefaultLogitScale);
  MATE_CHECK_MUSA_KERNEL_LAUNCH();
}
}  // namespace

TVM_FFI_DLL_EXPORT_TYPED_FUNC(run, twin_vsa_forward);
