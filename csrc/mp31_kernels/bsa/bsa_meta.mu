#include <musa_bf16.h>
#include <musa_fp16.h>
#include <musa_runtime.h>
#include <stddef.h>
#include <stdint.h>

namespace {

static __device__ __forceinline__ float load_elem_f32(const void* ptr, int64_t idx, int dtype) {
  if (dtype == 0) {
    uint16_t bits = reinterpret_cast<const uint16_t*>(ptr)[idx];
    return __uint_as_float(static_cast<uint32_t>(bits) << 16);
  } else {
    return __half2float(reinterpret_cast<const __half*>(ptr)[idx]);
  }
}

static __device__ __forceinline__ uint16_t f32_to_bf16_rn(float x) {
  __mt_bfloat16 b = __float2bfloat16(x);
  return *reinterpret_cast<const uint16_t*>(&b);
}

static __device__ __forceinline__ uint16_t f32_to_fp16_rn(float x) {
  __half h = __float2half(x);
  return *reinterpret_cast<const uint16_t*>(&h);
}

// -----------------------------------------------------------------------------
// 1. Pack bool [B, S] -> uint32 [B, ceil(S/64), 2]
// -----------------------------------------------------------------------------
__global__ void pack_valid_bits_kernel(
    const uint8_t* __restrict__ valid, uint32_t* __restrict__ bits, int B, int S, int num_sub64) {
  int      sub  = blockIdx.x;
  int      b    = blockIdx.y;
  int      tid  = threadIdx.x;  // 0..63
  int      tok  = sub * 64 + tid;
  bool     v    = (tok < S) ? (valid[(int64_t)b * S + tok] != 0) : false;
  uint32_t mask = __ballot_sync(0xFFFFFFFFu, v);
  if ((tid & 31) == 0) {
    bits[((int64_t)b * num_sub64 + sub) * 2 + (tid >> 5)] = mask;
  }
}

// -----------------------------------------------------------------------------
// 2. Convert cuDNN / FastVideo block_sizes -> uint32 [B, num_sub64, 2]
// block_size is 64 or 128; if broadcast_batch != 0, block_sizes has shape [N_blk], else [B, N_blk].
// -----------------------------------------------------------------------------
__global__ void block_sizes_to_bits_kernel(const int32_t* __restrict__ block_sizes,
                                           uint32_t* __restrict__ bits,
                                           int B,
                                           int N_blk,
                                           int block_size,
                                           int broadcast_batch) {
  int idx         = blockIdx.x * blockDim.x + threadIdx.x;
  int sub_per_blk = block_size / 64;  // 1 or 2
  int num_sub64   = N_blk * sub_per_blk;
  int total       = B * num_sub64;
  if (idx >= total) return;
  int      b          = idx / num_sub64;
  int      sub        = idx % num_sub64;
  int      blk        = sub / sub_per_blk;
  int      sub_in_blk = sub % sub_per_blk;
  int      bs         = broadcast_batch ? block_sizes[blk] : block_sizes[(int64_t)b * N_blk + blk];
  int      rem        = bs - sub_in_blk * 64;
  uint32_t lo = 0u, hi = 0u;
  if (rem >= 64) {
    lo = 0xFFFFFFFFu;
    hi = 0xFFFFFFFFu;
  } else if (rem > 0) {
    if (rem >= 32) {
      lo     = 0xFFFFFFFFu;
      int r2 = rem - 32;
      hi     = (r2 >= 32) ? 0xFFFFFFFFu : ((r2 > 0) ? ((1u << r2) - 1u) : 0u);
    } else {
      lo = (1u << rem) - 1u;
      hi = 0u;
    }
  }
  bits[(int64_t)idx * 2 + 0] = lo;
  bits[(int64_t)idx * 2 + 1] = hi;
}

// -----------------------------------------------------------------------------
// 3. Mask [B, H, N_q, N_kv] -> row_counts [BH*N_q], col_counts [BH*N_kv]
// -----------------------------------------------------------------------------
// Coalesced 128x128 tiled row+col counter: 128B full-cache-line loads, zero inner syncthreads, 4x fewer global atomics!
// Grid: (ceil(N_q/128), ceil(N_kv/128), BH), Block: 256 threads (128x2)
__global__ void mask_count_rows_cols_tiled_kernel(
    const uint8_t* __restrict__ selected,    // [BH, N_q, N_kv]
    const int8_t* __restrict__ block_types,  // optional [B, N_q] (N_q == N_kv) to filter (qt==0 && kt==1)
    int32_t* __restrict__ row_counts,        // [BH, N_q] (pre-zeroed)
    int32_t* __restrict__ col_counts,        // [BH, N_kv] (pre-zeroed)
    int BH,
    int H,
    int N_q,
    int N_kv) {
  __shared__ uint8_t s_qmem[128];
  __shared__ uint8_t s_ktgt[128];
  __shared__ int32_t s_row[128];
  __shared__ int32_t s_col[2][128];

  int q0   = blockIdx.x * 128;
  int k0   = blockIdx.y * 128;
  int bh   = blockIdx.z;
  int tid  = threadIdx.x;
  int lx   = tid & 127;
  int ly   = tid >> 7;  // 0 or 1
  int lane = tid & 31;

  if (tid < 128) s_row[tid] = 0;
  if (block_types != nullptr) {
    int           b  = bh / H;
    const int8_t* bt = block_types + (int64_t)b * N_q;
    if (tid < 128) {
      int q       = q0 + tid;
      s_qmem[tid] = (q < N_q && bt[q] == 0) ? 1 : 0;
    } else {
      int k             = k0 + (tid - 128);
      s_ktgt[tid - 128] = (k < N_kv && bt[k] == 1) ? 1 : 0;
    }
  }
  __syncthreads();

  const uint8_t* base    = selected + (int64_t)bh * N_q * N_kv;
  int            k       = k0 + lx;
  bool           k_in    = (k < N_kv);
  uint8_t        ktgt    = (block_types != nullptr) ? s_ktgt[lx] : 0;
  int            col_acc = 0;

  int max_r = N_q - q0;
  if (max_r > 128) max_r = 128;
  for (int r = ly; r < max_r; r += 2) {
    int     q = q0 + r;
    uint8_t v = (k_in && base[(int64_t)q * N_kv + k] != 0) ? 1 : 0;
    if (block_types != nullptr && (s_qmem[r] & ktgt)) v = 0;
    col_acc += v;
    uint32_t bm = __ballot_sync(0xFFFFFFFFu, v != 0);
    if (lane == 0) {
      int wc = __popc(bm);
      if (wc > 0) atomicAdd(&s_row[r], wc);
    }
  }
  s_col[ly][lx] = col_acc;
  __syncthreads();

  if (tid < 128) {
    int kk = k0 + tid;
    if (kk < N_kv) {
      int csum = s_col[0][tid] + s_col[1][tid];
      if (csum > 0) atomicAdd(&col_counts[(int64_t)bh * N_kv + kk], csum);
    }
  } else {
    int rr = tid - 128;
    int qq = q0 + rr;
    if (qq < N_q) {
      int rsum = s_row[rr];
      if (rsum > 0) atomicAdd(&row_counts[(int64_t)bh * N_q + qq], rsum);
    }
  }
}

// -----------------------------------------------------------------------------
// 4. Generic single-block exclusive prefix sum for small/medium arrays (<= 262144)
//    Two-level scan: block_scan + block_sums_scan + add_block_offsets
// -----------------------------------------------------------------------------
__global__ void scan_block_kernel(const int32_t* __restrict__ in,
                                  int32_t* __restrict__ out,  // length N + 1 (out[0..N-1] exclusive, out[N] total)
                                  int32_t* __restrict__ block_sums,  // length num_blocks
                                  int N) {
  // 256 threads, each handles 2 elements -> 512 elements per block
  __shared__ int32_t s[512];
  int                bid  = blockIdx.x;
  int                tid  = threadIdx.x;
  int                base = bid * 512;
  int                i0   = base + tid;
  int                i1   = base + tid + 256;
  s[tid]                  = (i0 < N) ? in[i0] : 0;
  s[tid + 256]            = (i1 < N) ? in[i1] : 0;
  __syncthreads();

  // Blelloch up-sweep
  for (int stride = 1; stride < 512; stride <<= 1) {
    int idx = (tid + 1) * stride * 2 - 1;
    if (idx < 512) s[idx] += s[idx - stride];
    __syncthreads();
  }
  if (tid == 0) {
    if (block_sums != nullptr) block_sums[bid] = s[511];
    if (gridDim.x == 1) out[N] = s[511];
    s[511] = 0;
  }
  __syncthreads();

  // Blelloch down-sweep
  for (int stride = 256; stride >= 1; stride >>= 1) {
    int idx = (tid + 1) * stride * 2 - 1;
    if (idx < 512) {
      int32_t t       = s[idx - stride];
      s[idx - stride] = s[idx];
      s[idx] += t;
    }
    __syncthreads();
  }
  if (i0 < N) out[i0] = s[tid];
  if (i1 < N) out[i1] = s[tid + 256];
}

__global__ void scan_add_offsets_kernel(int32_t* __restrict__ out, const int32_t* __restrict__ block_offsets, int N) {
  int     bid = blockIdx.x;
  int     tid = threadIdx.x;
  int32_t off = block_offsets[bid];
  int     i0  = bid * 512 + tid;
  int     i1  = bid * 512 + tid + 256;
  if (i0 < N) out[i0] += off;
  if (i1 < N) out[i1] += off;
  if (bid == gridDim.x - 1 && tid == 0) {
    out[N] = block_offsets[gridDim.x];
  }
}

// -----------------------------------------------------------------------------
// 5. Fill CSR (q2k_indices) from mask [BH, N_q, N_kv] deterministically (ascending k)
//    Vectorized 128-col/iter uint32_t coalesced loads + zero-skip when aligned & N_kv%4==0!
// -----------------------------------------------------------------------------
__device__ __forceinline__ int warp_excl_scan_int(int val, int lane) {
  int orig = val;
#pragma unroll
  for (int off = 1; off < 32; off <<= 1) {
    int n = __shfl_up_sync(0xFFFFFFFFu, val, off);
    if (lane >= off) val += n;
  }
  return val - orig;
}

__global__ void mask_fill_csr_kernel(
    const uint8_t* __restrict__ selected,
    const int8_t* __restrict__ block_types,
    const uint32_t* __restrict__ kv_valid_bits,  // optional [B, N_kv, 2]: emit full-valid KV blocks FIRST!
    const int32_t* __restrict__ q2k_indptr,
    int32_t* __restrict__ q2k_indices,
    int BH,
    int H,
    int N_q,
    int N_kv) {
  int row_id = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
  int lane   = threadIdx.x & 31;
  if (row_id >= BH * N_q) return;

  int base = q2k_indptr[row_id];
  int end  = q2k_indptr[row_id + 1];
  if (base == end) return;

  int           bh       = row_id / N_q;
  int           b        = bh / H;
  const int8_t* bt       = nullptr;
  bool          q_is_mem = false;
  if (block_types != nullptr) {
    int q    = row_id - bh * N_q;
    bt       = block_types + (int64_t)b * N_q;
    q_is_mem = (bt[q] == 0);
  }

  const uint8_t* row   = selected + (int64_t)row_id * N_kv;
  bool const     fast4 = ((N_kv & 3) == 0) && ((reinterpret_cast<uintptr_t>(row) & 3u) == 0u);

  if (fast4) {
    int const       N4   = N_kv >> 2;
    const uint32_t* row4 = reinterpret_cast<const uint32_t*>(row);
    if (kv_valid_bits == nullptr) {
      int pos = base;
      for (int k4 = 0; k4 < N4; k4 += 32) {
        int      idx4 = k4 + lane;
        uint32_t w    = (idx4 < N4) ? row4[idx4] : 0u;
        if (!__any_sync(0xFFFFFFFFu, w != 0u)) continue;
        uint32_t m4 = 0u;
        if (w != 0u) {
          int kbase = idx4 << 2;
#pragma unroll
          for (int j = 0; j < 4; ++j) {
            if (((w >> (j * 8)) & 0xFFu) != 0u) {
              if (!(q_is_mem && bt[kbase + j] == 1)) m4 |= (1u << j);
            }
          }
        }
        int cnt = __popc(m4);
        int off = warp_excl_scan_int(cnt, lane);
        int tot = __shfl_sync(0xFFFFFFFFu, off + cnt, 31);
        if (m4 != 0u) {
          int kbase = idx4 << 2;
          int dst   = pos + off;
#pragma unroll
          for (int j = 0; j < 4; ++j) {
            if (m4 & (1u << j)) q2k_indices[dst++] = kbase + j;
          }
        }
        pos += tot;
      }
    } else {
      const uint32_t* kv_bits   = kv_valid_bits + (int64_t)b * N_kv * 2;
      int             pos_front = base;
      int             pos_back  = end;
      for (int k4 = 0; k4 < N4; k4 += 32) {
        int      idx4 = k4 + lane;
        uint32_t w    = (idx4 < N4) ? row4[idx4] : 0u;
        if (!__any_sync(0xFFFFFFFFu, w != 0u)) continue;
        uint32_t fm4 = 0u, pm4 = 0u;
        if (w != 0u) {
          int kbase = idx4 << 2;
#pragma unroll
          for (int j = 0; j < 4; ++j) {
            if (((w >> (j * 8)) & 0xFFu) != 0u) {
              int k = kbase + j;
              if (!(q_is_mem && bt[k] == 1)) {
                if ((kv_bits[k * 2] & kv_bits[k * 2 + 1]) == 0xFFFFFFFFu)
                  fm4 |= (1u << j);
                else
                  pm4 |= (1u << j);
              }
            }
          }
        }
        int fcnt = __popc(fm4), pcnt = __popc(pm4);
        int foff = warp_excl_scan_int(fcnt, lane);
        int poff = warp_excl_scan_int(pcnt, lane);
        int ftot = __shfl_sync(0xFFFFFFFFu, foff + fcnt, 31);
        int ptot = __shfl_sync(0xFFFFFFFFu, poff + pcnt, 31);
        if (fm4 != 0u) {
          int kbase = idx4 << 2;
          int dst   = pos_front + foff;
#pragma unroll
          for (int j = 0; j < 4; ++j) {
            if (fm4 & (1u << j)) q2k_indices[dst++] = kbase + j;
          }
        }
        if (pm4 != 0u) {
          int kbase = idx4 << 2;
          int dst   = pos_back - 1 - poff;
#pragma unroll
          for (int j = 0; j < 4; ++j) {
            if (pm4 & (1u << j)) q2k_indices[dst--] = kbase + j;
          }
        }
        pos_front += ftot;
        pos_back -= ptot;
      }
    }
    return;
  }

  int pos = base;
  if (kv_valid_bits == nullptr) {
    for (int k0 = 0; k0 < N_kv; k0 += 32) {
      int      k      = k0 + lane;
      bool     active = (k < N_kv) && (row[k] != 0) && !(q_is_mem && bt[k] == 1);
      uint32_t mask   = __ballot_sync(0xFFFFFFFFu, active);
      if (active) {
        int rank                = __popc(mask & ((1u << lane) - 1u));
        q2k_indices[pos + rank] = k;
      }
      pos += __popc(mask);
    }
  } else {
    const uint32_t* kv_bits   = kv_valid_bits + (int64_t)b * N_kv * 2;
    int             pos_front = base;
    int             pos_back  = end;
    for (int k0 = 0; k0 < N_kv; k0 += 32) {
      int      k       = k0 + lane;
      bool     act     = (k < N_kv) && (row[k] != 0) && !(q_is_mem && bt[k] == 1);
      bool     is_full = act && ((kv_bits[k * 2] & kv_bits[k * 2 + 1]) == 0xFFFFFFFFu);
      bool     is_part = act && !is_full;
      uint32_t fm      = __ballot_sync(0xFFFFFFFFu, is_full);
      uint32_t pm      = __ballot_sync(0xFFFFFFFFu, is_part);
      if (is_full) {
        int rank                      = __popc(fm & ((1u << lane) - 1u));
        q2k_indices[pos_front + rank] = k;
      } else if (is_part) {
        int rank                         = __popc(pm & ((1u << lane) - 1u));
        q2k_indices[pos_back - 1 - rank] = k;
      }
      pos_front += __popc(fm);
      pos_back -= __popc(pm);
    }
  }
}

// -----------------------------------------------------------------------------
// 6. Fill CSC (k2q_indices) from mask [BH, N_q, N_kv] deterministically (ascending q)
//    32x128 vectorized uint32_t coalesced tiles + __syncthreads_or zero-tile skip!
//    Grid: (ceil(N_kv/128), BH), Block: 256 threads (8 warps)
// -----------------------------------------------------------------------------
__global__ void mask_fill_csc_coalesced_kernel(const uint8_t* __restrict__ selected,
                                               const int8_t* __restrict__ block_types,
                                               const int32_t* __restrict__ k2q_indptr,
                                               int32_t* __restrict__ k2q_indices,
                                               int BH,
                                               int H,
                                               int N_q,
                                               int N_kv) {
  __shared__ uint32_t tile[32][33];  // 32 rows x 32 uint32_t (= 128 cols), +1 pad bank-conflict-free!
  __shared__ int32_t  s_pos[128];
  __shared__ uint32_t s_ktgt_mask[32];  // 0xFF in byte j if col (k0 + w*4 + j) is target (bt==1)

  int k0  = blockIdx.x * 128;
  int bh  = blockIdx.y;
  int tid = threadIdx.x;
  int lx  = tid & 31;  // 0..31 (uint32 word col index in load, row index in store)
  int ly  = tid >> 5;  // 0..7  (warp id)

  const int8_t* bt = (block_types != nullptr) ? (block_types + (int64_t)(bh / H) * N_q) : nullptr;
  if (tid < 128) {
    int k      = k0 + tid;
    s_pos[tid] = (k < N_kv) ? k2q_indptr[(int64_t)bh * N_kv + k] : 0;
  }
  if (tid < 32) {
    uint32_t km = 0u;
    if (bt != nullptr) {
      int kb = k0 + tid * 4;
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        if (kb + j < N_kv && bt[kb + j] == 1) km |= (0xFFu << (j * 8));
      }
    }
    s_ktgt_mask[tid] = km;
  }
  __syncthreads();

  uint32_t const ktgt_m  = s_ktgt_mask[lx];
  const uint8_t* base    = selected + (int64_t)bh * N_q * N_kv;
  bool const     fast4   = ((N_kv & 3) == 0) && ((reinterpret_cast<uintptr_t>(base) & 3u) == 0u);
  int const      kw_base = k0 + lx * 4;

  for (int q0 = 0; q0 < N_q; q0 += 32) {
    uint32_t any_nz = 0u;
#pragma unroll
    for (int r = 0; r < 32; r += 8) {
      int      q = q0 + ly + r;
      uint32_t w = 0u;
      if (q < N_q && kw_base < N_kv) {
        if (fast4) {
          w = *reinterpret_cast<const uint32_t*>(base + (int64_t)q * N_kv + kw_base);
        } else {
          const uint8_t* rp = base + (int64_t)q * N_kv + kw_base;
#pragma unroll
          for (int j = 0; j < 4; ++j) {
            if (kw_base + j < N_kv && rp[j] != 0) w |= (1u << (j * 8));
          }
        }
        if (w != 0u && bt != nullptr && ktgt_m != 0u && bt[q] == 0) {
          w &= ~ktgt_m;
        }
      }
      tile[ly + r][lx] = w;
      any_nz |= w;
    }
    if (!__syncthreads_or(any_nz != 0u)) continue;

// Each of the 8 warps handles 4 uint32_t column-words (= 16 cols); lane lx = row 0..31!
#pragma unroll
    for (int dw = 0; dw < 4; ++dw) {
      int wc = ly * 4 + dw;
      int kc = k0 + wc * 4;
      if (kc >= N_kv) break;
      uint32_t w = tile[lx][wc];
      if (!__any_sync(0xFFFFFFFFu, w != 0u)) continue;
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        int c = wc * 4 + j;
        if (k0 + c >= N_kv) break;
        bool     active = (((w >> (j * 8)) & 0xFFu) != 0u);
        uint32_t mask   = __ballot_sync(0xFFFFFFFFu, active);
        if (mask != 0u) {
          int cur = s_pos[c];
          if (active) {
            int rank                = __popc(mask & ((1u << lx) - 1u));
            k2q_indices[cur + rank] = q0 + lx;
          }
          if (lx == 0) s_pos[c] = cur + __popc(mask);
        }
      }
    }
    __syncthreads();
  }
}

// 7. Build k2q CSR directly from q2k (dense or CSR) — cuDNN BSA auto-transpose!
// -----------------------------------------------------------------------------
__global__ void q2k_count_k_kernel(const int32_t* __restrict__ q2k_indices,
                                   const int32_t* __restrict__ q2k_indptr,  // nullptr if dense
                                   const int32_t* __restrict__ q2k_num,     // nullptr if dense & fixed max_sel
                                   int32_t max_sel,
                                   int32_t* __restrict__ col_counts,  // [BH * N_kv] pre-zeroed
                                   int BH,
                                   int N_q,
                                   int N_kv) {
  int row_id = blockIdx.x;
  int tid    = threadIdx.x;
  if (row_id >= BH * N_q) return;
  int bh = row_id / N_q;

  int start, count;
  if (q2k_indptr != nullptr) {
    start = q2k_indptr[row_id];
    count = q2k_indptr[row_id + 1] - start;
  } else {
    start = row_id * max_sel;
    count = (q2k_num != nullptr) ? q2k_num[row_id] : max_sel;
  }
  int32_t* col_out = col_counts + (int64_t)bh * N_kv;
  for (int i = tid; i < count; i += blockDim.x) {
    int k = q2k_indices[start + i];
    if (k >= 0 && k < N_kv) {
      atomicAdd(&col_out[k], 1);
    }
  }
}

__global__ void q2k_scatter_k2q_kernel(
    const int32_t* __restrict__ q2k_indices,
    const int32_t* __restrict__ q2k_indptr,
    const int32_t* __restrict__ q2k_num,
    int32_t max_sel,
    int32_t* __restrict__ col_cursors,  // initialized copy of k2q_indptr[0..BH*N_kv-1]
    int32_t* __restrict__ k2q_indices,
    int BH,
    int N_q,
    int N_kv) {
  int row_id = blockIdx.x;
  int tid    = threadIdx.x;
  if (row_id >= BH * N_q) return;
  int bh = row_id / N_q;
  int q  = row_id % N_q;

  int start, count;
  if (q2k_indptr != nullptr) {
    start = q2k_indptr[row_id];
    count = q2k_indptr[row_id + 1] - start;
  } else {
    start = row_id * max_sel;
    count = (q2k_num != nullptr) ? q2k_num[row_id] : max_sel;
  }
  int32_t* cursors = col_cursors + (int64_t)bh * N_kv;
  for (int i = tid; i < count; i += blockDim.x) {
    int k = q2k_indices[start + i];
    if (k >= 0 && k < N_kv) {
      int pos          = atomicAdd(&cursors[k], 1);
      k2q_indices[pos] = q;
    }
  }
}

// -----------------------------------------------------------------------------
// 8. Descending bucket sort of work tiles by counts[i] (eliminates tail waves!)
//    Buckets 0..1024 (counts >= 1024 clamped to 1024, mapped in descending order)
// -----------------------------------------------------------------------------
constexpr int kNumBuckets = 1025;

__global__ void bucket_hist_kernel(const int32_t* __restrict__ counts,
                                   int32_t* __restrict__ bucket_counts,  // [kNumBuckets] pre-zeroed
                                   int N) {
  int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= N) return;
  int c = counts[idx];
  if (c < 0) c = 0;
  if (c >= kNumBuckets) c = kNumBuckets - 1;
  int b = (kNumBuckets - 1) - c;  // descending: largest count -> bucket 0!
  atomicAdd(&bucket_counts[b], 1);
}

__global__ void bucket_prefix_1025_kernel(int32_t* __restrict__ bucket_counts,  // in-place -> exclusive prefix offsets
                                          int32_t* __restrict__ bucket_offsets  // [kNumBuckets]
) {
  // 1 block, 1 thread: 1025 ints takes < 2 microseconds!
  if (threadIdx.x == 0) {
    int sum = 0;
    for (int i = 0; i < kNumBuckets; ++i) {
      bucket_offsets[i] = sum;
      sum += bucket_counts[i];
    }
  }
}

__global__ void bucket_scatter_kernel(const int32_t* __restrict__ counts,
                                      int32_t* __restrict__ bucket_offsets,
                                      int32_t* __restrict__ work_order,
                                      int N) {
  int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= N) return;
  int c = counts[idx];
  if (c < 0) c = 0;
  if (c >= kNumBuckets) c = kNumBuckets - 1;
  int b           = (kNumBuckets - 1) - c;
  int pos         = atomicAdd(&bucket_offsets[b], 1);
  work_order[pos] = idx;
}

// Head-stationary STABLE per-(b,h) descending coarse-bucket sort in SMEM:
// - 256 coarse buckets (width 8, covering deg 0..2047+) puts heavy/target blocks first (no tail waves!)
// - Preserves EXACT ascending spatial order (i = 0, 1, 2, ...) inside every bucket so adjacent Q/KV blocks
//   share L2 cache lines and pair cleanly for Paired-Q Shared-KV Merge-Join on bin512/bin1024+!
// - Zero global atomics, 100% deterministic, ~5us total.
// Grid: BH blocks, Block: 256 threads (8 warps)
__global__ void bucket_sort_per_head_desc_kernel(
    const int32_t* __restrict__ counts,  // [BH, N]
    int32_t* __restrict__ work_order,    // [BH, N] (values are global row_id = bh*N + i)
    int BH,
    int N) {
  constexpr int      kCoarseB = 256;
  constexpr int      kWarps   = 8;
  __shared__ int32_t s_wcnt[kCoarseB][kWarps];
  __shared__ int32_t s_btot[kCoarseB];
  __shared__ int32_t s_boff[kCoarseB];

  int bh   = blockIdx.x;
  int tid  = threadIdx.x;
  int warp = tid >> 5;
  int lane = tid & 31;
  if (bh >= BH) return;

  // Zero 256 x 8 SMEM table
  for (int idx = tid; idx < kCoarseB * kWarps; idx += blockDim.x) {
    s_wcnt[idx >> 3][idx & 7] = 0;
  }
  __syncthreads();

  int base  = bh * N;
  int slice = (N + kWarps - 1) / kWarps;
  int w_beg = warp * slice;
  int w_end = w_beg + slice;
  if (w_end > N) w_end = N;

  // Pass 1: lane 0 of each warp counts its contiguous slice in ascending order
  if (lane == 0) {
    for (int i = w_beg; i < w_end; ++i) {
      int c  = counts[base + i];
      int cb = (c <= 0) ? 0 : (c >> 3);
      if (cb >= kCoarseB) cb = kCoarseB - 1;
      int b = (kCoarseB - 1) - cb;
      s_wcnt[b][warp] += 1;
    }
  }
  __syncthreads();

  // Pass 2: each thread tid in [0..255] scans across the 8 warps for bucket tid
  {
    int sum = 0;
#pragma unroll
    for (int w = 0; w < kWarps; ++w) {
      int v          = s_wcnt[tid][w];
      s_wcnt[tid][w] = sum;  // intra-bucket exclusive offset for warp w
      sum += v;
    }
    s_btot[tid] = sum;
  }
  __syncthreads();

  // Blelloch/serial exclusive scan over 256 bucket totals (single warp or thread 0: 256 ints < 1us)
  if (tid == 0) {
    int acc = 0;
    for (int b = 0; b < kCoarseB; ++b) {
      s_boff[b] = acc;
      acc += s_btot[b];
    }
  }
  __syncthreads();

  // Combine bucket base + per-warp offset
  for (int idx = tid; idx < kCoarseB * kWarps; idx += blockDim.x) {
    int b = idx >> 3;
    int w = idx & 7;
    s_wcnt[b][w] += s_boff[b];
  }
  __syncthreads();

  // Pass 3: lane 0 of each warp scatters its slice in strict ascending order -> 100% stable!
  if (lane == 0) {
    for (int i = w_beg; i < w_end; ++i) {
      int c  = counts[base + i];
      int cb = (c <= 0) ? 0 : (c >> 3);
      if (cb >= kCoarseB) cb = kCoarseB - 1;
      int b                  = (kCoarseB - 1) - cb;
      int pos                = s_wcnt[b][warp]++;
      work_order[base + pos] = base + i;
    }
  }
}

// -----------------------------------------------------------------------------

// -----------------------------------------------------------------------------
// 8b. Hybrid 2-Tier Work-Order Sort (fixes real 680k mega-row tail stalls while keeping L2 locality!):
//   - Tier 1 (Global): ALL rows with deg > kMegaThresh (96) across ALL BH heads are pulled to
//     work_order[0 .. num_mega - 1] in GLOBAL descending degree order (deg=1091/768 start at t=0!).
//   - Tier 2 (Per-Head): All normal rows (deg <= 96) stay head-stationary per-head in descending
//     degree order (stable ascending spatial order within each degree!) at work_order[head_base[bh]..].
// -----------------------------------------------------------------------------
constexpr int kMegaThresh = 96;
constexpr int kMaxDegClip = 2047;
constexpr int kMegaBins   = kMaxDegClip - kMegaThresh;  // 1951 bins

__global__ void hybrid_count_kernel(const int32_t* __restrict__ counts,
                                    int32_t* __restrict__ mega_hist,
                                    int32_t* __restrict__ head_norm_cnt,
                                    int BH,
                                    int N) {
  int total = BH * N;
  int idx   = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= total) return;
  int c = counts[idx];
  if (c > kMegaThresh) {
    if (c > kMaxDegClip) c = kMaxDegClip;
    int bin = kMaxDegClip - c;
    atomicAdd(&mega_hist[bin], 1);
  } else {
    int bh = idx / N;
    atomicAdd(&head_norm_cnt[bh], 1);
  }
}

__global__ void hybrid_prefix_kernel(const int32_t* __restrict__ mega_hist,
                                     int32_t* __restrict__ mega_off,
                                     const int32_t* __restrict__ head_norm_cnt,
                                     int32_t* __restrict__ head_base,
                                     int BH) {
  if (threadIdx.x == 0) {
    int acc = 0;
    for (int b = 0; b < kMegaBins; ++b) {
      mega_off[b] = acc;
      acc += mega_hist[b];
    }
    for (int bh = 0; bh < BH; ++bh) {
      head_base[bh] = acc;
      acc += head_norm_cnt[bh];
    }
  }
}

__global__ void hybrid_scatter_mega_kernel(const int32_t* __restrict__ counts,
                                           int32_t* __restrict__ mega_off,
                                           int32_t* __restrict__ work_order,
                                           int BH,
                                           int N) {
  int total = BH * N;
  int idx   = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= total) return;
  int c = counts[idx];
  if (c > kMegaThresh) {
    if (c > kMaxDegClip) c = kMaxDegClip;
    int bin         = kMaxDegClip - c;
    int pos         = atomicAdd(&mega_off[bin], 1);
    work_order[pos] = idx;
  }
}

__global__ void hybrid_sort_normal_per_head_kernel(const int32_t* __restrict__ counts,
                                                   const int32_t* __restrict__ head_base,
                                                   int32_t* __restrict__ work_order,
                                                   int BH,
                                                   int N) {
  constexpr int      kNBins = kMegaThresh + 1;  // 97 bins
  constexpr int      kWarps = 8;
  __shared__ int32_t s_wcnt[kNBins][kWarps];
  __shared__ int32_t s_btot[kNBins];
  __shared__ int32_t s_boff[kNBins];

  int bh   = blockIdx.x;
  int tid  = threadIdx.x;
  int warp = tid >> 5;
  int lane = tid & 31;
  if (bh >= BH) return;

  for (int idx = tid; idx < kNBins * kWarps; idx += blockDim.x) {
    s_wcnt[idx >> 3][idx & 7] = 0;
  }
  __syncthreads();

  int base  = bh * N;
  int slice = (N + kWarps - 1) / kWarps;
  int w_beg = warp * slice;
  int w_end = w_beg + slice;
  if (w_end > N) w_end = N;

  if (lane == 0) {
    for (int i = w_beg; i < w_end; ++i) {
      int c = counts[base + i];
      if (c <= kMegaThresh) {
        if (c < 0) c = 0;
        int b = kMegaThresh - c;
        s_wcnt[b][warp] += 1;
      }
    }
  }
  __syncthreads();

  if (tid < kNBins) {
    int sum = 0;
#pragma unroll
    for (int w = 0; w < kWarps; ++w) {
      int v          = s_wcnt[tid][w];
      s_wcnt[tid][w] = sum;
      sum += v;
    }
    s_btot[tid] = sum;
  }
  __syncthreads();

  if (tid == 0) {
    int acc = head_base[bh];
    for (int b = 0; b < kNBins; ++b) {
      s_boff[b] = acc;
      acc += s_btot[b];
    }
  }
  __syncthreads();

  for (int idx = tid; idx < kNBins * kWarps; idx += blockDim.x) {
    int b = idx >> 3;
    int w = idx & 7;
    s_wcnt[b][w] += s_boff[b];
  }
  __syncthreads();

  if (lane == 0) {
    for (int i = w_beg; i < w_end; ++i) {
      int c = counts[base + i];
      if (c <= kMegaThresh) {
        if (c < 0) c = 0;
        int b           = kMegaThresh - c;
        int pos         = s_wcnt[b][warp]++;
        work_order[pos] = base + i;
      }
    }
  }
}

static void launch_hybrid_work_order(const int32_t* counts,
                                     int32_t*       work_order,
                                     int32_t*       scratch,  // needs >= 4096 + 2*BH ints!
                                     int            BH,
                                     int            N,
                                     musaStream_t   stream) {
  if (work_order == nullptr || BH <= 0 || N <= 0) return;
  int      total         = BH * N;
  int32_t* mega_hist     = scratch;
  int32_t* mega_off      = scratch + 2048;
  int32_t* head_norm_cnt = scratch + 4096;
  int32_t* head_base     = scratch + 4096 + BH;

  musaMemsetAsync(mega_hist, 0, kMegaBins * sizeof(int32_t), stream);
  musaMemsetAsync(head_norm_cnt, 0, BH * sizeof(int32_t), stream);

  int grid = (total + 255) / 256;
  hybrid_count_kernel<<<grid, 256, 0, stream>>>(counts, mega_hist, head_norm_cnt, BH, N);
  hybrid_prefix_kernel<<<1, 32, 0, stream>>>(mega_hist, mega_off, head_norm_cnt, head_base, BH);
  hybrid_scatter_mega_kernel<<<grid, 256, 0, stream>>>(counts, mega_off, work_order, BH, N);
  hybrid_sort_normal_per_head_kernel<<<BH, 256, 0, stream>>>(counts, head_base, work_order, BH, N);
}

// 9. Vectorized BWD preprocess: delta[b, h, s] = sum_d(out * dout) in FP32
//    1 warp (32 lanes) per row (D=128 -> 4 elements/lane via 64-bit uint2 loads!)
// -----------------------------------------------------------------------------
__global__ void bwd_preprocess_delta_d128_kernel(const void* __restrict__ out,
                                                 const void* __restrict__ dout,
                                                 float* __restrict__ delta,
                                                 const uint32_t* __restrict__ q_valid_bits,
                                                 int B,
                                                 int H,
                                                 int S_q,
                                                 int num_sub_q,
                                                 int dtype) {
  int warp_global = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
  int lane        = threadIdx.x & 31;
  int total_rows  = B * H * S_q;
  if (warp_global >= total_rows) return;

  int s  = warp_global % S_q;
  int bh = warp_global / S_q;
  int b  = bh / H;

  bool valid = true;
  if (q_valid_bits != nullptr) {
    int      sub  = s >> 6;
    int      bit  = s & 63;
    uint32_t word = q_valid_bits[((int64_t)b * num_sub_q + sub) * 2 + (bit >> 5)];
    valid         = ((word >> (bit & 31)) & 1u) != 0;
  }

  float acc = 0.0f;
  if (valid) {
    int64_t row_off_u2 = (int64_t)warp_global * 32 + lane;  // 32 * uint2 = 128 * 16-bit
    uint2   o_u2       = reinterpret_cast<const uint2*>(out)[row_off_u2];
    uint2   d_u2       = reinterpret_cast<const uint2*>(dout)[row_off_u2];
    if (dtype == 0) {
      float o0 = __uint_as_float((o_u2.x & 0xFFFFu) << 16);
      float o1 = __uint_as_float(o_u2.x & 0xFFFF0000u);
      float o2 = __uint_as_float((o_u2.y & 0xFFFFu) << 16);
      float o3 = __uint_as_float(o_u2.y & 0xFFFF0000u);
      float d0 = __uint_as_float((d_u2.x & 0xFFFFu) << 16);
      float d1 = __uint_as_float(d_u2.x & 0xFFFF0000u);
      float d2 = __uint_as_float((d_u2.y & 0xFFFFu) << 16);
      float d3 = __uint_as_float(d_u2.y & 0xFFFF0000u);
      acc      = o0 * d0 + o1 * d1 + o2 * d2 + o3 * d3;
    } else {
      const __half* oh = reinterpret_cast<const __half*>(&o_u2);
      const __half* dh = reinterpret_cast<const __half*>(&d_u2);
      acc              = __half2float(oh[0]) * __half2float(dh[0]) + __half2float(oh[1]) * __half2float(dh[1]) +
            __half2float(oh[2]) * __half2float(dh[2]) + __half2float(oh[3]) * __half2float(dh[3]);
    }
    for (int off = 16; off > 0; off >>= 1) {
      acc += __shfl_xor_sync(0xFFFFFFFFu, acc, off);
    }
  }
  if (lane == 0) {
    delta[warp_global] = acc;
  }
}

// -----------------------------------------------------------------------------
// 10. Vectorized dQ FP32 -> BF16/FP16 cast (with optional q_valid_bits zeroing)
// -----------------------------------------------------------------------------
__global__ void dq_fp32_to_out_d128_kernel(const float4* __restrict__ dq_fp32,  // [B*H*S_q, 32] of float4
                                           uint2* __restrict__ dq_out,          // [B*H*S_q, 32] of uint2 (4x 16-bit)
                                           const uint32_t* __restrict__ q_valid_bits,
                                           int B,
                                           int H,
                                           int S_q,
                                           int num_sub_q,
                                           int dtype) {
  int64_t idx       = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
  int64_t total_vec = (int64_t)B * H * S_q * 32;
  if (idx >= total_vec) return;

  bool valid = true;
  if (q_valid_bits != nullptr) {
    int64_t  row  = idx >> 5;
    int      s    = static_cast<int>(row % S_q);
    int      b    = static_cast<int>((row / S_q) / H);
    int      sub  = s >> 6;
    int      bit  = s & 63;
    uint32_t word = q_valid_bits[((int64_t)b * num_sub_q + sub) * 2 + (bit >> 5)];
    valid         = ((word >> (bit & 31)) & 1u) != 0;
  }

  uint2 out_u2 = make_uint2(0u, 0u);
  if (valid) {
    float4 v = dq_fp32[idx];
    if (dtype == 0) {
      uint16_t b0 = f32_to_bf16_rn(v.x);
      uint16_t b1 = f32_to_bf16_rn(v.y);
      uint16_t b2 = f32_to_bf16_rn(v.z);
      uint16_t b3 = f32_to_bf16_rn(v.w);
      out_u2.x    = static_cast<uint32_t>(b0) | (static_cast<uint32_t>(b1) << 16);
      out_u2.y    = static_cast<uint32_t>(b2) | (static_cast<uint32_t>(b3) << 16);
    } else {
      uint16_t h0 = f32_to_fp16_rn(v.x);
      uint16_t h1 = f32_to_fp16_rn(v.y);
      uint16_t h2 = f32_to_fp16_rn(v.z);
      uint16_t h3 = f32_to_fp16_rn(v.w);
      out_u2.x    = static_cast<uint32_t>(h0) | (static_cast<uint32_t>(h1) << 16);
      out_u2.y    = static_cast<uint32_t>(h2) | (static_cast<uint32_t>(h3) << 16);
    }
  }
  dq_out[idx] = out_u2;
}

static void launch_exclusive_scan(const int32_t* in, int32_t* out, int32_t* scratch, int N, musaStream_t stream) {
  if (N <= 0) {
    musaMemsetAsync(out, 0, sizeof(int32_t), stream);
    return;
  }
  int num_blocks = (N + 511) / 512;
  if (num_blocks == 1) {
    scan_block_kernel<<<1, 256, 0, stream>>>(in, out, nullptr, N);
    return;
  }
  int32_t* block_sums = scratch;
  int32_t* block_offs = scratch + num_blocks;
  scan_block_kernel<<<num_blocks, 256, 0, stream>>>(in, out, block_sums, N);
  // num_blocks <= 512 covers N <= 262,144 (way above any N_q*H*B)
  scan_block_kernel<<<1, 256, 0, stream>>>(block_sums, block_offs, nullptr, num_blocks);
  scan_add_offsets_kernel<<<num_blocks, 256, 0, stream>>>(out, block_offs, N);
}

}  // namespace

extern "C" {

int bsa_pack_valid_bits(const uint8_t* valid, uint32_t* bits, int32_t B, int32_t S, void* stream_ptr) {
  musaStream_t stream    = reinterpret_cast<musaStream_t>(stream_ptr);
  int          num_sub64 = (S + 63) / 64;
  if (B <= 0 || num_sub64 <= 0) return 0;
  dim3 grid(num_sub64, B);
  pack_valid_bits_kernel<<<grid, 64, 0, stream>>>(valid, bits, B, S, num_sub64);
  return static_cast<int>(musaGetLastError());
}

int bsa_block_sizes_to_bits(const int32_t* block_sizes,
                            uint32_t*      bits,
                            int32_t        B,
                            int32_t        N_blk,
                            int32_t        block_size,
                            int32_t        broadcast_batch,
                            void*          stream_ptr) {
  musaStream_t stream = reinterpret_cast<musaStream_t>(stream_ptr);
  if (block_size != 64 && block_size != 128) return -1;
  int total = B * N_blk * (block_size / 64);
  if (total <= 0) return 0;
  int grid = (total + 255) / 256;
  block_sizes_to_bits_kernel<<<grid, 256, 0, stream>>>(block_sizes, bits, B, N_blk, block_size, broadcast_batch);
  return static_cast<int>(musaGetLastError());
}

int bsa_sort_work_order_desc(
    const int32_t* counts, int32_t* work_order, int32_t* scratch_2050, int32_t N, void* stream_ptr) {
  musaStream_t stream = reinterpret_cast<musaStream_t>(stream_ptr);
  if (N <= 0) return 0;
  int32_t* bucket_counts  = scratch_2050;
  int32_t* bucket_offsets = scratch_2050 + kNumBuckets;
  musaMemsetAsync(bucket_counts, 0, kNumBuckets * sizeof(int32_t), stream);
  int grid = (N + 255) / 256;
  bucket_hist_kernel<<<grid, 256, 0, stream>>>(counts, bucket_counts, N);
  bucket_prefix_1025_kernel<<<1, 1, 0, stream>>>(bucket_counts, bucket_offsets);
  bucket_scatter_kernel<<<grid, 256, 0, stream>>>(counts, bucket_offsets, work_order, N);
  return static_cast<int>(musaGetLastError());
}

int bsa_mask_count_and_scan(const uint8_t* selected,       // [BH, N_q, N_kv]
                            int32_t*       q_counts,       // [BH * N_q]
                            int32_t*       k_counts,       // [BH * N_kv]
                            int32_t*       q2k_indptr,     // [BH * N_q + 1]
                            int32_t*       k2q_indptr,     // [BH * N_kv + 1]
                            int32_t*       q_work_order,   // [BH * N_q] (optional/nullptr)
                            int32_t*       kv_work_order,  // [BH * N_kv] (optional/nullptr)
                            int32_t*       scratch,  // at least max(2050, 2*ceil(max(BH*N_q,BH*N_kv)/512)+2) int32
                            int32_t        BH,
                            int32_t        N_q,
                            int32_t        N_kv,
                            void*          stream_ptr) {
  musaStream_t stream  = reinterpret_cast<musaStream_t>(stream_ptr);
  int          total_q = BH * N_q;
  int          total_k = BH * N_kv;
  musaMemsetAsync(q_counts, 0, (size_t)total_q * sizeof(int32_t), stream);
  musaMemsetAsync(k_counts, 0, (size_t)total_k * sizeof(int32_t), stream);
  if (BH > 0 && N_q > 0 && N_kv > 0) {
    dim3 grid((N_q + 127) / 128, (N_kv + 127) / 128, BH);
    mask_count_rows_cols_tiled_kernel<<<grid, 256, 0, stream>>>(
        selected, nullptr, q_counts, k_counts, BH, 1, N_q, N_kv);
  }
  launch_exclusive_scan(q_counts, q2k_indptr, scratch, total_q, stream);
  launch_exclusive_scan(k_counts, k2q_indptr, scratch, total_k, stream);
  launch_hybrid_work_order(q_counts, q_work_order, scratch, BH, N_q, stream);
  launch_hybrid_work_order(k_counts, kv_work_order, scratch, BH, N_kv, stream);
  return static_cast<int>(musaGetLastError());
}

int bsa_mask_fill_csr_csc(const uint8_t* selected,
                          const int32_t* q2k_indptr,
                          int32_t*       q2k_indices,
                          const int32_t* k2q_indptr,
                          int32_t*       k2q_indices,
                          int32_t        BH,
                          int32_t        N_q,
                          int32_t        N_kv,
                          void*          stream_ptr) {
  musaStream_t stream        = reinterpret_cast<musaStream_t>(stream_ptr);
  int          total_q       = BH * N_q;
  int          total_k       = BH * N_kv;
  int          warps_per_blk = 8;  // 256 threads
  if (q2k_indices != nullptr && total_q > 0) {
    int grid_q = (total_q + warps_per_blk - 1) / warps_per_blk;
    mask_fill_csr_kernel<<<grid_q, 256, 0, stream>>>(
        selected, nullptr, nullptr, q2k_indptr, q2k_indices, BH, 1, N_q, N_kv);
  }
  if (k2q_indices != nullptr && total_k > 0) {
    dim3 grid_k((N_kv + 127) / 128, BH);
    mask_fill_csc_coalesced_kernel<<<grid_k, 256, 0, stream>>>(
        selected, nullptr, k2q_indptr, k2q_indices, BH, 1, N_q, N_kv);
  }
  return static_cast<int>(musaGetLastError());
}

int bsa_q2k_to_k2q_count_and_scan(const int32_t* q2k_indices,
                                  const int32_t* q2k_indptr,
                                  const int32_t* q2k_num,
                                  int32_t        max_sel,
                                  int32_t*       k_counts,
                                  int32_t*       k2q_indptr,
                                  int32_t*       kv_work_order,
                                  int32_t*       scratch,
                                  int32_t        BH,
                                  int32_t        N_q,
                                  int32_t        N_kv,
                                  void*          stream_ptr) {
  musaStream_t stream  = reinterpret_cast<musaStream_t>(stream_ptr);
  int          total_q = BH * N_q;
  int          total_k = BH * N_kv;
  musaMemsetAsync(k_counts, 0, (size_t)total_k * sizeof(int32_t), stream);
  if (total_q > 0) {
    q2k_count_k_kernel<<<total_q, 64, 0, stream>>>(q2k_indices, q2k_indptr, q2k_num, max_sel, k_counts, BH, N_q, N_kv);
  }
  launch_exclusive_scan(k_counts, k2q_indptr, scratch, total_k, stream);
  launch_hybrid_work_order(k_counts, kv_work_order, scratch, BH, N_kv, stream);
  return static_cast<int>(musaGetLastError());
}

int bsa_q2k_to_k2q_fill(const int32_t* q2k_indices,
                        const int32_t* q2k_indptr,
                        const int32_t* q2k_num,
                        int32_t        max_sel,
                        const int32_t* k2q_indptr,
                        int32_t*       col_cursors,  // [BH * N_kv] scratch
                        int32_t*       k2q_indices,
                        int32_t        BH,
                        int32_t        N_q,
                        int32_t        N_kv,
                        void*          stream_ptr) {
  musaStream_t stream  = reinterpret_cast<musaStream_t>(stream_ptr);
  int          total_q = BH * N_q;
  int          total_k = BH * N_kv;
  if (total_k > 0) {
    musaMemcpyAsync(col_cursors, k2q_indptr, (size_t)total_k * sizeof(int32_t), musaMemcpyDeviceToDevice, stream);
  }
  if (total_q > 0) {
    q2k_scatter_k2q_kernel<<<total_q, 64, 0, stream>>>(
        q2k_indices, q2k_indptr, q2k_num, max_sel, col_cursors, k2q_indices, BH, N_q, N_kv);
  }
  return static_cast<int>(musaGetLastError());
}

int bsa_bwd_preprocess_delta(const void*     out,
                             const void*     dout,
                             float*          delta,
                             const uint32_t* q_valid_bits,
                             int32_t         B,
                             int32_t         H,
                             int32_t         S_q,
                             int32_t         dtype,
                             void*           stream_ptr) {
  musaStream_t stream     = reinterpret_cast<musaStream_t>(stream_ptr);
  int          total_rows = B * H * S_q;
  if (total_rows <= 0) return 0;
  int num_sub_q     = (S_q + 63) / 64;
  int warps_per_blk = 8;
  int grid          = (total_rows + warps_per_blk - 1) / warps_per_blk;
  bwd_preprocess_delta_d128_kernel<<<grid, 256, 0, stream>>>(
      out, dout, delta, q_valid_bits, B, H, S_q, num_sub_q, dtype);
  return static_cast<int>(musaGetLastError());
}

int bsa_dq_fp32_to_out(const float*    dq_fp32,
                       void*           dq_out,
                       const uint32_t* q_valid_bits,
                       int32_t         B,
                       int32_t         H,
                       int32_t         S_q,
                       int32_t         dtype,
                       void*           stream_ptr) {
  musaStream_t stream    = reinterpret_cast<musaStream_t>(stream_ptr);
  int64_t      total_vec = (int64_t)B * H * S_q * 32;
  if (total_vec <= 0) return 0;
  int num_sub_q = (S_q + 63) / 64;
  int grid      = static_cast<int>((total_vec + 255) / 256);
  dq_fp32_to_out_d128_kernel<<<grid, 256, 0, stream>>>(reinterpret_cast<const float4*>(dq_fp32),
                                                       reinterpret_cast<uint2*>(dq_out),
                                                       q_valid_bits,
                                                       B,
                                                       H,
                                                       S_q,
                                                       num_sub_q,
                                                       dtype);
  return static_cast<int>(musaGetLastError());
}

int bsa_mask_count_and_scan_bt(const uint8_t* selected,
                               const int8_t*  block_types,
                               int32_t*       row_counts,
                               int32_t*       col_counts,
                               int32_t*       q2k_indptr,
                               int32_t*       k2q_indptr,
                               int32_t*       q_work_order,
                               int32_t*       kv_work_order,
                               int32_t*       scratch,
                               int32_t        BH,
                               int32_t        H,
                               int32_t        N_q,
                               int32_t        N_kv,
                               void*          stream_ptr) {
  musaStream_t stream  = reinterpret_cast<musaStream_t>(stream_ptr);
  int          total_q = BH * N_q;
  int          total_k = BH * N_kv;
  musaMemsetAsync(row_counts, 0, (size_t)total_q * sizeof(int32_t), stream);
  musaMemsetAsync(col_counts, 0, (size_t)total_k * sizeof(int32_t), stream);
  if (total_q > 0 && total_k > 0) {
    dim3 grid((N_q + 127) / 128, (N_kv + 127) / 128, BH);
    mask_count_rows_cols_tiled_kernel<<<grid, 256, 0, stream>>>(
        selected, block_types, row_counts, col_counts, BH, H, N_q, N_kv);
  }
  launch_exclusive_scan(row_counts, q2k_indptr, scratch, total_q, stream);
  launch_exclusive_scan(col_counts, k2q_indptr, scratch, total_k, stream);
  launch_hybrid_work_order(row_counts, q_work_order, scratch, BH, N_q, stream);
  launch_hybrid_work_order(col_counts, kv_work_order, scratch, BH, N_kv, stream);
  return static_cast<int>(musaGetLastError());
}

int bsa_mask_fill_csr_csc_bt(const uint8_t* selected,
                             const int8_t*  block_types,
                             const int32_t* q2k_indptr,
                             int32_t*       q2k_indices,
                             const int32_t* k2q_indptr,
                             int32_t*       k2q_indices,
                             int32_t        BH,
                             int32_t        H,
                             int32_t        N_q,
                             int32_t        N_kv,
                             void*          stream_ptr) {
  musaStream_t stream        = reinterpret_cast<musaStream_t>(stream_ptr);
  int          total_q       = BH * N_q;
  int          total_k       = BH * N_kv;
  int          warps_per_blk = 8;
  if (q2k_indices != nullptr && total_q > 0) {
    int grid_q = (total_q + warps_per_blk - 1) / warps_per_blk;
    mask_fill_csr_kernel<<<grid_q, 256, 0, stream>>>(
        selected, block_types, nullptr, q2k_indptr, q2k_indices, BH, H, N_q, N_kv);
  }
  if (k2q_indices != nullptr && total_k > 0) {
    dim3 grid_k((N_kv + 127) / 128, BH);
    mask_fill_csc_coalesced_kernel<<<grid_k, 256, 0, stream>>>(
        selected, block_types, k2q_indptr, k2q_indices, BH, H, N_q, N_kv);
  }
  return static_cast<int>(musaGetLastError());
}

int bsa_mask_fill_csr_csc_bt_vb(const uint8_t*  selected,
                                const int8_t*   block_types,
                                const uint32_t* kv_valid_bits,
                                const int32_t*  q2k_indptr,
                                int32_t*        q2k_indices,
                                const int32_t*  k2q_indptr,
                                int32_t*        k2q_indices,
                                int32_t         BH,
                                int32_t         H,
                                int32_t         N_q,
                                int32_t         N_kv,
                                void*           stream_ptr) {
  musaStream_t stream        = reinterpret_cast<musaStream_t>(stream_ptr);
  int          total_q       = BH * N_q;
  int          total_k       = BH * N_kv;
  int          warps_per_blk = 8;
  if (q2k_indices != nullptr && total_q > 0) {
    int grid_q = (total_q + warps_per_blk - 1) / warps_per_blk;
    mask_fill_csr_kernel<<<grid_q, 256, 0, stream>>>(
        selected, block_types, kv_valid_bits, q2k_indptr, q2k_indices, BH, H, N_q, N_kv);
  }
  if (k2q_indices != nullptr && total_k > 0) {
    dim3 grid_k((N_kv + 127) / 128, BH);
    mask_fill_csc_coalesced_kernel<<<grid_k, 256, 0, stream>>>(
        selected, block_types, k2q_indptr, k2q_indices, BH, H, N_q, N_kv);
  }
  return static_cast<int>(musaGetLastError());
}

}  // extern "C"
