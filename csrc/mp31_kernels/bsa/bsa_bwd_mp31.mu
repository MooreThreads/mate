// Production Pure MUSA C++ MP31 Block-Sparse Attention Backward Kernel
// 640-Thread 5-WS Fused 5-GEMM Engine (TME + SQMMA + DEGT4 Dynamic Queue + Split Streaming)
// ZERO TileLang / ZERO MATE runtime dependency.
//
// Supported configurations (Phase 1):
//   - Block sizes : (64, 64) zero-copy CSR; (128, 128), (128, 64), and dense k2q via GPU sub-64 expansion
//   - Head dim    : D = 128
//   - Dtypes      : BF16 (default packed 2xBF16 hardware atomicAdd; FP32 override via BSA_MP31_BWD_DQ_FP32=1)
//                   FP16 (exact FP32 atomicAdd)
//   - Attention   : MHA & GQA (H_q % H_kv == 0), causal=0/1, arbitrary S_q/S_kv, exact q/kv valid_bits

#include <musa_bf16.h>
#include <musa_fp16.h>

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <mutex>

#include "bsa_common.muh"

// Empirical A/B knobs (best defaults from sweeps)
#ifndef BWD5WS_QBAND_SHIFT
#define BWD5WS_QBAND_SHIFT 8  // Q-band size = 256 blocks
#endif
#ifndef BWD5WS_SKIP_INV_ATOMIC
#define BWD5WS_SKIP_INV_ATOMIC 1  // +11.2 TF on bin1024, +5.5 TF on bin512!
#endif
#ifndef BWD5WS_OVERLAP_DS_STORE
#define BWD5WS_OVERLAP_DS_STORE 1  // +8 to +13.5 TF!
#endif
#ifndef BWD5WS_PIPE_C1
#define BWD5WS_PIPE_C1 0  // A/B: 1 overlaps dQ[p-1] atomics with dK[p] SQMMA!
#endif
#ifndef BWD5WS_HINT_K
#define BWD5WS_HINT_K CACHE_ONCE
#endif
#ifndef BWD5WS_HINT_QA
#define BWD5WS_HINT_QA CACHE_NORMAL
#endif
#ifndef BWD5WS_HINT_QB
#define BWD5WS_HINT_QB CACHE_NORMAL
#endif
#ifndef BWD5WS_HINT_DOA
#define BWD5WS_HINT_DOA CACHE_NORMAL
#endif
#ifndef BWD5WS_HINT_DOB
#define BWD5WS_HINT_DOB CACHE_NORMAL
#endif

namespace bwd_5ws {

using namespace mute;
using namespace bsa_mp31;

static constexpr int kMaxBands   = 16;
static constexpr int kDegBuckets = 8;
static constexpr int kNumBuckets = kMaxBands * kDegBuckets;  // 128 fine buckets/head!

struct BwdScratch {
  std::mutex  mu;
  float*      delta_s      = nullptr;
  size_t      qtok_cap     = 0;
  float*      lse_log2_m   = nullptr;
  float*      dq_acc       = nullptr;
  size_t      dq_cap       = 0;  // ALWAYS kept clean-zeroed!
  int32_t*    task_col     = nullptr;
  size_t      task_cap     = 0;
  int32_t*    task_q0      = nullptr;
  int32_t*    task_q1      = nullptr;
  int32_t*    task_slot    = nullptr;
  int32_t*    col_sp_off   = nullptr;
  size_t      col_cap      = 0;
  int32_t*    col_sp_cnt   = nullptr;
  int32_t*    compact_cols = nullptr;
  int32_t*    head_nt      = nullptr;
  size_t      head_cap     = 0;
  int32_t*    head_ns      = nullptr;
  int32_t*    head_nc      = nullptr;
  int32_t*    head_t_off   = nullptr;
  int32_t*    head_s_off   = nullptr;
  int32_t*    head_c_off   = nullptr;
  int32_t*    head_bkt     = nullptr;  // [BH, 128]
  int32_t*    counters     = nullptr;  // [0]=total_tasks, [1]=total_slots, [2]=dyn_cursor, [3]=num_compact
  int32_t*    h_counters   = nullptr;  // pinned host [4]
  musaEvent_t ev_cnt       = nullptr;
  float*      part_dk      = nullptr;
  size_t      part_cap     = 0;
  float*      part_dv      = nullptr;

  // Sub-64 CSR expansion scratch (used only for block=128 or dense k2q_block_index)
  int32_t* sub64_cnt      = nullptr;
  size_t   sub64_col_cap  = 0;
  int32_t* sub64_indptr   = nullptr;
  int32_t* sub64_scan     = nullptr;
  size_t   sub64_scan_cap = 0;
  int32_t* sub64_idx      = nullptr;
  size_t   sub64_idx_cap  = 0;

  // GQA per-Q-head dK/dV staging scratch (used only when H_q > H_kv)
  void*  gqa_dk        = nullptr;
  size_t gqa_bytes_cap = 0;
  void*  gqa_dv        = nullptr;

  // Q-Outer (128, 64)/(128, 128) clean-zeroed dK/dV atomic accumulators
  float* dk_acc  = nullptr;
  size_t dkv_cap = 0;
  float* dv_acc  = nullptr;

  bool ensure_dkv_qouter(size_t need_qtok, size_t need_dkv, musaStream_t stream) {
    if (need_qtok > qtok_cap) {
      if (delta_s) musaFree(delta_s);
      if (lse_log2_m) musaFree(lse_log2_m);
      size_t alloc = std::max(need_qtok, size_t(4096));
      if (musaMalloc(&delta_s, alloc * sizeof(float)) != musaSuccess) return false;
      if (musaMalloc(&lse_log2_m, alloc * sizeof(float)) != musaSuccess) return false;
      qtok_cap = alloc;
    }
    if (need_dkv > dkv_cap) {
      if (dk_acc) musaFree(dk_acc);
      if (dv_acc) musaFree(dv_acc);
      size_t alloc = std::max(need_dkv, size_t(4096));
      if (musaMalloc(&dk_acc, alloc * sizeof(float)) != musaSuccess) return false;
      if (musaMalloc(&dv_acc, alloc * sizeof(float)) != musaSuccess) return false;
      musaMemsetAsync(dk_acc, 0, alloc * sizeof(float), stream);
      musaMemsetAsync(dv_acc, 0, alloc * sizeof(float), stream);
      dkv_cap = alloc;
    }
    return true;
  }

  bool ensure_base(size_t       need_qtok,
                   size_t       need_dq,
                   size_t       need_heads,
                   size_t       need_cols,
                   size_t       init_tasks,
                   size_t       init_parts,
                   musaStream_t stream) {
    if (need_qtok > qtok_cap) {
      if (delta_s) musaFree(delta_s);
      if (lse_log2_m) musaFree(lse_log2_m);
      size_t alloc = std::max(need_qtok, size_t(4096));
      if (musaMalloc(&delta_s, alloc * sizeof(float)) != musaSuccess) return false;
      if (musaMalloc(&lse_log2_m, alloc * sizeof(float)) != musaSuccess) return false;
      qtok_cap = alloc;
    }
    if (need_dq > dq_cap) {
      if (dq_acc) musaFree(dq_acc);
      size_t alloc = std::max(need_dq, size_t(4096));
      if (musaMalloc(&dq_acc, alloc * sizeof(float)) != musaSuccess) return false;
      musaMemsetAsync(dq_acc, 0, alloc * sizeof(float), stream);
      dq_cap = alloc;
    }
    if (need_heads > head_cap) {
      if (head_nt) musaFree(head_nt);
      if (head_ns) musaFree(head_ns);
      if (head_nc) musaFree(head_nc);
      if (head_t_off) musaFree(head_t_off);
      if (head_s_off) musaFree(head_s_off);
      if (head_c_off) musaFree(head_c_off);
      if (head_bkt) musaFree(head_bkt);
      size_t alloc = std::max(need_heads, size_t(64));
      if (musaMalloc(&head_nt, alloc * sizeof(int32_t)) != musaSuccess) return false;
      if (musaMalloc(&head_ns, alloc * sizeof(int32_t)) != musaSuccess) return false;
      if (musaMalloc(&head_nc, alloc * sizeof(int32_t)) != musaSuccess) return false;
      if (musaMalloc(&head_t_off, alloc * sizeof(int32_t)) != musaSuccess) return false;
      if (musaMalloc(&head_s_off, alloc * sizeof(int32_t)) != musaSuccess) return false;
      if (musaMalloc(&head_c_off, alloc * sizeof(int32_t)) != musaSuccess) return false;
      if (musaMalloc(&head_bkt, alloc * kNumBuckets * sizeof(int32_t)) != musaSuccess) return false;
      head_cap = alloc;
    }
    if (need_cols > col_cap) {
      if (col_sp_off) musaFree(col_sp_off);
      if (col_sp_cnt) musaFree(col_sp_cnt);
      if (compact_cols) musaFree(compact_cols);
      size_t alloc = std::max(need_cols, size_t(4096));
      if (musaMalloc(&col_sp_off, alloc * sizeof(int32_t)) != musaSuccess) return false;
      if (musaMalloc(&col_sp_cnt, alloc * sizeof(int32_t)) != musaSuccess) return false;
      if (musaMalloc(&compact_cols, alloc * sizeof(int32_t)) != musaSuccess) return false;
      col_cap = alloc;
    }
    if (!ensure_tasks_parts(init_tasks, init_parts)) return false;
    if (!counters) {
      if (musaMalloc(&counters, 4 * sizeof(int32_t)) != musaSuccess) return false;
    }
    if (!h_counters) {
      if (musaMallocHost(&h_counters, 4 * sizeof(int32_t)) != musaSuccess) return false;
    }
    if (!ev_cnt) {
      if (musaEventCreateWithFlags(&ev_cnt, musaEventDisableTiming) != musaSuccess) return false;
    }
    return true;
  }

  bool ensure_tasks_parts(size_t need_tasks, size_t need_parts) {
    if (need_tasks > task_cap) {
      if (task_col) musaFree(task_col);
      if (task_q0) musaFree(task_q0);
      if (task_q1) musaFree(task_q1);
      if (task_slot) musaFree(task_slot);
      size_t alloc = std::max(need_tasks, size_t(8192));
      if (musaMalloc(&task_col, alloc * sizeof(int32_t)) != musaSuccess) return false;
      if (musaMalloc(&task_q0, alloc * sizeof(int32_t)) != musaSuccess) return false;
      if (musaMalloc(&task_q1, alloc * sizeof(int32_t)) != musaSuccess) return false;
      if (musaMalloc(&task_slot, alloc * sizeof(int32_t)) != musaSuccess) return false;
      task_cap = alloc;
    }
    if (need_parts > part_cap) {
      if (part_dk) musaFree(part_dk);
      if (part_dv) musaFree(part_dv);
      size_t alloc = std::max(need_parts, size_t(1024));
      if (musaMalloc(&part_dk, alloc * 64 * 128 * sizeof(float)) != musaSuccess) return false;
      if (musaMalloc(&part_dv, alloc * 64 * 128 * sizeof(float)) != musaSuccess) return false;
      part_cap = alloc;
    }
    return true;
  }

  bool ensure_sub64_cols(size_t need_cols) {
    if (need_cols > sub64_col_cap) {
      if (sub64_cnt) musaFree(sub64_cnt);
      if (sub64_indptr) musaFree(sub64_indptr);
      size_t alloc = std::max(need_cols, size_t(4096));
      if (musaMalloc(&sub64_cnt, alloc * sizeof(int32_t)) != musaSuccess) return false;
      if (musaMalloc(&sub64_indptr, (alloc + 1) * sizeof(int32_t)) != musaSuccess) return false;
      sub64_col_cap = alloc;
    }
    size_t need_scan = ((need_cols + 511) / 512) * 2 + 16;
    if (need_scan > sub64_scan_cap) {
      if (sub64_scan) musaFree(sub64_scan);
      size_t alloc = std::max(need_scan, size_t(1024));
      if (musaMalloc(&sub64_scan, alloc * sizeof(int32_t)) != musaSuccess) return false;
      sub64_scan_cap = alloc;
    }
    return true;
  }

  bool ensure_sub64_idx(size_t need_nnz) {
    if (need_nnz > sub64_idx_cap) {
      if (sub64_idx) musaFree(sub64_idx);
      size_t alloc = std::max(need_nnz, size_t(4096));
      if (musaMalloc(&sub64_idx, alloc * sizeof(int32_t)) != musaSuccess) return false;
      sub64_idx_cap = alloc;
    }
    return true;
  }

  bool ensure_gqa(size_t need_bytes) {
    if (need_bytes > gqa_bytes_cap) {
      if (gqa_dk) musaFree(gqa_dk);
      if (gqa_dv) musaFree(gqa_dv);
      if (musaMalloc(&gqa_dk, need_bytes) != musaSuccess) return false;
      if (musaMalloc(&gqa_dv, need_bytes) != musaSuccess) return false;
      gqa_bytes_cap = need_bytes;
    }
    return true;
  }
};

static BwdScratch& get_scratch() {
  static BwdScratch s[16];
  int               dev = 0;
  musaGetDevice(&dev);
  return s[(dev >= 0 && dev < 16) ? dev : 0];
}

// =============================================================================
// Burst-4 MP31 SIMD helpers
// =============================================================================
MUTLASS_DEVICE float4 b4_fma_svv(float s, float4 a, float4 b) {
#if defined(__MUSA_ARCH__) && (__MUSA_ARCH__ >= 310)
  return ::fma(s, a, b);
#else
  return make_float4(fmaf(s, a.x, b.x), fmaf(s, a.y, b.y), fmaf(s, a.z, b.z), fmaf(s, a.w, b.w));
#endif
}

MUTLASS_DEVICE float4 b4_mul_vv(float4 a, float4 b) {
#if defined(__MUSA_ARCH__) && (__MUSA_ARCH__ >= 310)
  return ::mul(a, b);
#else
  return make_float4(a.x * b.x, a.y * b.y, a.z * b.z, a.w * b.w);
#endif
}

MUTLASS_DEVICE float4 b4_add_sv(float s, float4 v) {
#if defined(__MUSA_ARCH__) && (__MUSA_ARCH__ >= 310)
  return ::add(s, v);
#else
  return make_float4(s + v.x, s + v.y, s + v.z, s + v.w);
#endif
}

MUTLASS_DEVICE float4 b4_add_vv(float4 a, float4 b) {
#if defined(__MUSA_ARCH__) && (__MUSA_ARCH__ >= 310)
  return ::add(a, b);
#else
  return make_float4(a.x + b.x, a.y + b.y, a.z + b.z, a.w + b.w);
#endif
}

template <class Element>
MUTLASS_DEVICE uint4 pack8_direct_u4(float4 lo, float4 hi) {
  uint4 out;
  if constexpr (std::is_same_v<Element, mutlass::bfloat16_t>) {
    auto v0 = __float42bfloat164_rn(lo);
    auto v1 = __float42bfloat164_rn(hi);
    __builtin_memcpy(&out.x, &v0, 8);
    __builtin_memcpy(&out.z, &v1, 8);
  } else {
    auto v0 = __float42half4_rn(lo);
    auto v1 = __float42half4_rn(hi);
    __builtin_memcpy(&out.x, &v0, 8);
    __builtin_memcpy(&out.z, &v1, 8);
  }
  return out;
}

template <class Element>
MUTLASS_DEVICE Element f32_to_elem(float a) {
  if constexpr (std::is_same_v<Element, mutlass::bfloat16_t>) {
    __mt_bfloat16 v = __float2bfloat16_rn(a);
    Element       out;
    __builtin_memcpy(&out, &v, 2);
    return out;
  } else {
    __half  v = __float2half_rn(a);
    Element out;
    __builtin_memcpy(&out, &v, 2);
    return out;
  }
}

// =============================================================================
// Fused Preprocess Kernel: delta_scaled + lse_log2_masked
// =============================================================================
template <class Element>
__global__ void __launch_bounds__(256) preprocess_delta_lse_kernel(Element const* __restrict__ ptr_out,
                                                                   Element const* __restrict__ ptr_dout,
                                                                   float const* __restrict__ ptr_lse,
                                                                   float const* __restrict__ ptr_lse_log2,
                                                                   uint32_t const* __restrict__ q_valid_bits,
                                                                   float* __restrict__ out_delta_s,
                                                                   float* __restrict__ out_lse_log2_m,
                                                                   int32_t H_q,
                                                                   int32_t S_q,
                                                                   int32_t num_q_sub64,
                                                                   float   softmax_scale) {
  int32_t const row_in_cta = threadIdx.x >> 4;
  int32_t const lane16     = threadIdx.x & 15;
  int32_t const q_tok      = int32_t(blockIdx.x) * 16 + row_in_cta;
  int32_t const bh         = int32_t(blockIdx.y);
  if (q_tok >= S_q) return;

  int32_t const b     = bh / H_q;
  bool          valid = true;
  if (q_valid_bits != nullptr) {
    int64_t  wbase = (int64_t(b) * num_q_sub64 + (q_tok >> 6)) * 2;
    uint32_t w     = q_valid_bits[wbase + ((q_tok >> 5) & 1)];
    valid          = (((w >> (q_tok & 31)) & 1u) != 0u);
  }

  float sum = 0.0f;
  if (valid) {
    int64_t                    base   = (int64_t(bh) * S_q + q_tok) * 128 + lane16 * 8;
    uint4                      o_u4   = *reinterpret_cast<uint4 const*>(ptr_out + base);
    uint4                      do_u4  = *reinterpret_cast<uint4 const*>(ptr_dout + base);
    mutlass::Array<Element, 8> o_arr  = *reinterpret_cast<mutlass::Array<Element, 8> const*>(&o_u4);
    mutlass::Array<Element, 8> do_arr = *reinterpret_cast<mutlass::Array<Element, 8> const*>(&do_u4);
    mutlass::NumericArrayConverter<float, Element, 8> to_f32;
    auto                                              of  = to_f32(o_arr);
    auto                                              dof = to_f32(do_arr);
    MUTLASS_PRAGMA_UNROLL
    for (int i = 0; i < 8; ++i) sum = fmaf(of[i], dof[i], sum);
  }
  sum += __shfl_xor_sync(0xffffffffu, sum, 8);
  sum += __shfl_xor_sync(0xffffffffu, sum, 4);
  sum += __shfl_xor_sync(0xffffffffu, sum, 2);
  sum += __shfl_xor_sync(0xffffffffu, sum, 1);

  if (lane16 == 0) {
    int64_t         idx    = int64_t(bh) * S_q + q_tok;
    constexpr float kLog2E = 1.4426950408889634074f;
    float           lse_l2 = (ptr_lse_log2 != nullptr) ? ptr_lse_log2[idx] : (ptr_lse[idx] * kLog2E);
    bool            lse_ok = valid && (lse_l2 > -1e29f) && (lse_l2 < 1e29f);
    out_lse_log2_m[idx]    = lse_ok ? lse_l2 : 1e30f;
    out_delta_s[idx]       = lse_ok ? (sum * softmax_scale) : 0.0f;
  }
}

// =============================================================================
// Track B: Ultra-Fast Zero-Global-Thread0 STABLE Parallel GPU Task Builder
//   sched_mode:
//     0 = BASE Q-band=256 (16 bands x 8 deg_desc) [shared_base_v3 exact]
//     1 = DEGT4_q64 (4 deg_desc tiers x 32 Q-bands of width 64, unclamped up to N=2048!) [CHAMPION!]
//     2 = DEGT4_q64_snake (4 deg_desc tiers x 32 Q-bands, boustrophedon snake across tiers)
//     3 = DEGT4_q32 (4 deg_desc tiers x 32 Q-bands of width 32/64 adaptive)
//     4 = QBAND64_d4 (32 Q-bands of width 64 x 4 deg_desc)
//     5 = QBAND128_d8 (16 Q-bands of width 128 x 8 deg_desc)
// =============================================================================
MUTLASS_DEVICE int32_t
task_bucket_id_v4(int32_t q_mid, int32_t len, int32_t split_th, int32_t N_q, int32_t sched_mode) {
  if (sched_mode == 0) {
    // Original shared_base_v3: 16 bands (shift=8) x 8 deg_desc
    int32_t band   = min(q_mid >> 8, 15);
    int32_t q_step = max((split_th + 7) >> 3, 1);
    int32_t db     = 7 - min((len - 1) / q_step, 7);
    return band * 8 + db;
  }
  if (sched_mode == 1 || sched_mode == 2) {
    // CHAMPION DEGT4_q64: 4 deg_desc tiers x 32 Q-bands (=128 buckets)!
    // Adaptive shift so all N_q blocks fit unclamped into 32 bands:
    //   N_q <= 1024 -> shift=5 (width=32, 32 bands = 1024) or shift=6 (width=64, 16 bands)?
    //   Keep width=64 (shift=6) for N_q <= 2048 (covers bin512 N=828 & bin1024 N=1596 unclamped!),
    //   shift=7 for N_q <= 4096, shift=8 for N_q > 4096.
    int32_t qshift = (N_q <= 2048) ? 6 : ((N_q <= 4096) ? 7 : 8);
    int32_t q_step = max((split_th + 3) >> 2, 1);
    int32_t tier   = 3 - min((len - 1) / q_step, 3);
    int32_t band   = min(q_mid >> qshift, 31);
    if (sched_mode == 2 && (tier & 1)) band = 31 - band;
    return tier * 32 + band;
  }
  if (sched_mode == 3) {
    // DEGT4_adaptive32: width=32 for N_q<=1024, width=64 for N_q<=2048
    int32_t qshift = (N_q <= 1024) ? 5 : ((N_q <= 2048) ? 6 : 7);
    int32_t q_step = max((split_th + 3) >> 2, 1);
    int32_t tier   = 3 - min((len - 1) / q_step, 3);
    int32_t band   = min(q_mid >> qshift, 31);
    return tier * 32 + band;
  }
  if (sched_mode == 4) {
    // QBAND64_d4: 32 Q-bands (width=64) x 4 deg_desc
    int32_t qshift = (N_q <= 2048) ? 6 : 7;
    int32_t band   = min(q_mid >> qshift, 31);
    int32_t q_step = max((split_th + 3) >> 2, 1);
    int32_t db     = 3 - min((len - 1) / q_step, 3);
    return band * 4 + db;
  }
  if (sched_mode == 6) {
    // DEGT3_q64: 3 deg_desc tiers x 42 Q-bands (width=64, covers N<=2688 unclamped!) = 126 buckets
    int32_t qshift = (N_q <= 2688) ? 6 : 7;
    int32_t q_step = max((split_th + 2) / 3, 1);
    int32_t tier   = 2 - min((len - 1) / q_step, 2);
    int32_t band   = min(q_mid >> qshift, 41);
    return tier * 42 + band;
  }
  if (sched_mode == 7) {
    // DEGT6_q64: 6 deg_desc tiers x 21 Q-bands (width=64/128) = 126 buckets
    int32_t qshift = (N_q <= 1344) ? 6 : 7;
    int32_t q_step = max((split_th + 5) / 6, 1);
    int32_t tier   = 5 - min((len - 1) / q_step, 5);
    int32_t band   = min(q_mid >> qshift, 20);
    return tier * 21 + band;
  }
  if (sched_mode == 8) {
    // DEGT4_fix16: 4 balanced degree tiers (>=48, 32..47, 16..31, 1..15) x 32 Q-bands (width=64)!
    // Keeps tiers perfectly balanced even when split_th=80/96/112!
    int32_t qshift = (N_q <= 2048) ? 6 : ((N_q <= 4096) ? 7 : 8);
    int32_t tier   = 3 - min((len - 1) >> 4, 3);
    int32_t band   = min(q_mid >> qshift, 31);
    return tier * 32 + band;
  }
  // sched_mode == 5: QBAND128_d8 (16 Q-bands width=128 x 8 deg_desc)
  int32_t qshift = (N_q <= 2048) ? 7 : 8;
  int32_t band   = min(q_mid >> qshift, 15);
  int32_t q_step = max((split_th + 7) >> 3, 1);
  int32_t db     = 7 - min((len - 1) / q_step, 7);
  return band * 8 + db;
}

__global__ void __launch_bounds__(256) build_qband_tasks_pass1_kernel(int32_t const* __restrict__ k2q_indices,
                                                                      int32_t const* __restrict__ k2q_indptr,
                                                                      int32_t* __restrict__ head_nt,
                                                                      int32_t* __restrict__ head_ns,
                                                                      int32_t* __restrict__ head_nc,
                                                                      int32_t* __restrict__ head_bkt,
                                                                      int32_t N_q,
                                                                      int32_t N_kv,
                                                                      int32_t split_th,
                                                                      int32_t split_ch,
                                                                      int32_t sched_mode) {
  int32_t const bh  = int32_t(blockIdx.x);
  int32_t const tid = int32_t(threadIdx.x);

  __shared__ int32_t s_bkt[kNumBuckets];
  __shared__ int32_t s_nt, s_ns, s_nc;
  if (tid < kNumBuckets) s_bkt[tid] = 0;
  if (tid == 0) {
    s_nt = 0;
    s_ns = 0;
    s_nc = 0;
  }
  __syncthreads();

  int32_t       loc_nt = 0, loc_ns = 0, loc_nc = 0;
  int32_t const col_base = bh * N_kv;
  for (int32_t kb = tid; kb < N_kv; kb += 256) {
    int32_t const col = col_base + kb;
    int32_t const beg = k2q_indptr[col];
    int32_t const end = k2q_indptr[col + 1];
    int32_t const deg = end - beg;
    if (deg <= 0) {
      loc_nc += 1;
      continue;
    }
    if (deg <= split_th) {
      loc_nt += 1;
      int32_t q_mid = k2q_indices[(beg + end) >> 1];
      atomicAdd(&s_bkt[task_bucket_id_v4(q_mid, deg, split_th, N_q, sched_mode)], 1);
    } else {
      int32_t const nt = (deg + split_ch - 1) / split_ch;
      int32_t const ch = (deg + nt - 1) / nt;
      loc_nt += nt;
      loc_ns += nt;
      loc_nc += 1;
      for (int32_t sp = 0; sp < nt; ++sp) {
        int32_t const i0    = beg + sp * ch;
        int32_t const j0    = min(end, i0 + ch);
        int32_t       q_mid = k2q_indices[(i0 + j0) >> 1];
        atomicAdd(&s_bkt[task_bucket_id_v4(q_mid, j0 - i0, split_th, N_q, sched_mode)], 1);
      }
    }
  }
  if (loc_nt) atomicAdd(&s_nt, loc_nt);
  if (loc_ns) atomicAdd(&s_ns, loc_ns);
  if (loc_nc) atomicAdd(&s_nc, loc_nc);
  __syncthreads();

  if (tid < kNumBuckets) {
    head_bkt[bh * kNumBuckets + tid] = s_bkt[tid];
  }
  if (tid == 0) {
    head_nt[bh] = s_nt;
    head_ns[bh] = s_ns;
    head_nc[bh] = s_nc;
  }
}

__global__ void __launch_bounds__(256) prefix_heads_kernel(int32_t const* __restrict__ head_nt,
                                                           int32_t const* __restrict__ head_ns,
                                                           int32_t const* __restrict__ head_nc,
                                                           int32_t* __restrict__ head_t_off,
                                                           int32_t* __restrict__ head_s_off,
                                                           int32_t* __restrict__ head_c_off,
                                                           int32_t* __restrict__ counters,
                                                           int32_t BH_q) {
  if (threadIdx.x != 0) return;
  int32_t t_sum = 0, s_sum = 0, c_sum = 0;
  for (int32_t h = 0; h < BH_q; ++h) {
    head_t_off[h] = t_sum;
    head_s_off[h] = s_sum;
    head_c_off[h] = c_sum;
    t_sum += head_nt[h];
    s_sum += head_ns[h];
    c_sum += head_nc[h];
  }
  counters[0] = t_sum;
  counters[1] = s_sum;
  counters[2] = 0;
  counters[3] = c_sum;
}

__global__ void __launch_bounds__(256) build_qband_tasks_pass2_stable_kernel(int32_t const* __restrict__ k2q_indices,
                                                                             int32_t const* __restrict__ k2q_indptr,
                                                                             int32_t const* __restrict__ head_t_off,
                                                                             int32_t const* __restrict__ head_s_off,
                                                                             int32_t const* __restrict__ head_c_off,
                                                                             int32_t const* __restrict__ head_bkt,
                                                                             int32_t* __restrict__ task_col,
                                                                             int32_t* __restrict__ task_q0,
                                                                             int32_t* __restrict__ task_q1,
                                                                             int32_t* __restrict__ task_slot,
                                                                             int32_t* __restrict__ col_sp_off,
                                                                             int32_t* __restrict__ col_sp_cnt,
                                                                             int32_t* __restrict__ compact_cols,
                                                                             int32_t N_q,
                                                                             int32_t N_kv,
                                                                             int32_t split_th,
                                                                             int32_t split_ch,
                                                                             int32_t sched_mode) {
  int32_t const bh  = int32_t(blockIdx.x);
  int32_t const tid = int32_t(threadIdx.x);

  constexpr int      kSpCap = 1024;
  __shared__ int32_t s_bkt_cur[kNumBuckets];
  __shared__ int32_t s_slot_cur, s_comp_cur, s_sp_total;
  __shared__ int32_t s_beg[256];
  __shared__ int32_t s_end[256];
  __shared__ int32_t s_nt[256];
  __shared__ int32_t s_bkt0[256];
  __shared__ int32_t s_pos0[256];
  __shared__ int32_t s_sl0[256];
  __shared__ int32_t s_cpos[256];
  __shared__ int32_t s_sp_off[256];
  __shared__ int32_t s_sp_bkt[kSpCap];
  __shared__ int32_t s_sp_pos[kSpCap];

  if (tid == 0) {
    int32_t acc = head_t_off[bh];
    for (int i = 0; i < kNumBuckets; ++i) {
      s_bkt_cur[i] = acc;
      acc += head_bkt[bh * kNumBuckets + i];
    }
    s_slot_cur = head_s_off[bh];
    s_comp_cur = head_c_off[bh];
  }
  __syncthreads();

  int32_t const col_base = bh * N_kv;
  for (int32_t kb0 = 0; kb0 < N_kv; kb0 += 256) {
    if (tid == 0) s_sp_total = 0;
    __syncthreads();

    int32_t const kb       = kb0 + tid;
    int32_t const valid_kb = (kb < N_kv);
    int32_t       beg = 0, end = 0, deg = 0, nt = 0, bkt0 = -1, sp_off = -1;
    if (valid_kb) {
      int32_t const col = col_base + kb;
      beg               = k2q_indptr[col];
      end               = k2q_indptr[col + 1];
      deg               = end - beg;
      if (deg > 0) {
        if (deg <= split_th) {
          nt   = 1;
          bkt0 = task_bucket_id_v4(k2q_indices[(beg + end) >> 1], deg, split_th, N_q, sched_mode);
        } else {
          nt          = (deg + split_ch - 1) / split_ch;
          int32_t off = atomicAdd(&s_sp_total, nt);
          if (off + nt <= kSpCap) {
            sp_off           = off;
            int32_t const ch = (deg + nt - 1) / nt;
            for (int32_t sp = 0; sp < nt; ++sp) {
              int32_t const i0   = beg + sp * ch;
              int32_t const j0   = min(end, i0 + ch);
              s_sp_bkt[off + sp] = task_bucket_id_v4(k2q_indices[(i0 + j0) >> 1], j0 - i0, split_th, N_q, sched_mode);
            }
          }
        }
      }
    }
    s_beg[tid]    = beg;
    s_end[tid]    = end;
    s_nt[tid]     = nt;
    s_bkt0[tid]   = bkt0;
    s_sp_off[tid] = sp_off;
    __syncthreads();

    // Thread 0 assigns EXACT STABLE monotonic-kb positions PURELY IN SMEM (0 global R/W in normal case!)
    if (tid == 0) {
      int32_t const lim = min(256, N_kv - kb0);
      for (int32_t i = 0; i < lim; ++i) {
        int32_t const nti = s_nt[i];
        if (nti == 0) {
          s_cpos[i] = s_comp_cur++;
        } else if (nti == 1) {
          s_pos0[i] = s_bkt_cur[s_bkt0[i]]++;
          s_sl0[i]  = 0;
          s_cpos[i] = -1;
        } else {
          int32_t const s0 = s_slot_cur;
          s_slot_cur += nti;
          s_sl0[i]          = s0;
          s_cpos[i]         = s_comp_cur++;
          int32_t const off = s_sp_off[i];
          if (off >= 0) {
            for (int32_t sp = 0; sp < nti; ++sp) {
              s_sp_pos[off + sp] = s_bkt_cur[s_sp_bkt[off + sp]]++;
            }
          } else {
            // Ultra-rare overflow fallback (>1024 split chunks in 256 cols)
            int32_t const bi = s_beg[i], ei = s_end[i], di = ei - bi;
            int32_t const ch  = (di + nti - 1) / nti;
            int32_t const col = col_base + kb0 + i;
            for (int32_t sp = 0; sp < nti; ++sp) {
              int32_t const i0  = bi + sp * ch;
              int32_t const j0  = min(ei, i0 + ch);
              int32_t const b   = task_bucket_id_v4(k2q_indices[(i0 + j0) >> 1], j0 - i0, split_th, N_q, sched_mode);
              int32_t const pos = s_bkt_cur[b]++;
              task_col[pos]     = col;
              task_q0[pos]      = i0;
              task_q1[pos]      = j0;
              task_slot[pos]    = s0 + sp;
            }
          }
        }
      }
    }
    __syncthreads();

    // ALL 256 threads scatter ALL global writes in parallel (single-task + split-task + compact_cols)!
    if (valid_kb) {
      int32_t const col = col_base + kb;
      if (nt == 0) {
        col_sp_off[col]           = 0;
        col_sp_cnt[col]           = 0;
        compact_cols[s_cpos[tid]] = col;
      } else if (nt == 1) {
        col_sp_off[col]   = 0;
        col_sp_cnt[col]   = 0;
        int32_t const pos = s_pos0[tid];
        task_col[pos]     = col;
        task_q0[pos]      = beg;
        task_q1[pos]      = end;
        task_slot[pos]    = -1;
      } else {
        int32_t const s0          = s_sl0[tid];
        col_sp_off[col]           = s0;
        col_sp_cnt[col]           = nt;
        compact_cols[s_cpos[tid]] = col;
        if (sp_off >= 0) {
          int32_t const ch = (deg + nt - 1) / nt;
          for (int32_t sp = 0; sp < nt; ++sp) {
            int32_t const i0  = beg + sp * ch;
            int32_t const j0  = min(end, i0 + ch);
            int32_t const pos = s_sp_pos[sp_off + sp];
            task_col[pos]     = col;
            task_q0[pos]      = i0;
            task_q1[pos]      = j0;
            task_slot[pos]    = s0 + sp;
          }
        }
      }
    }
    __syncthreads();
  }
}

__global__ void __launch_bounds__(256) build_qband_tasks_pass2_atomic_kernel(int32_t const* __restrict__ k2q_indices,
                                                                             int32_t const* __restrict__ k2q_indptr,
                                                                             int32_t const* __restrict__ head_t_off,
                                                                             int32_t const* __restrict__ head_s_off,
                                                                             int32_t const* __restrict__ head_c_off,
                                                                             int32_t const* __restrict__ head_bkt,
                                                                             int32_t* __restrict__ task_col,
                                                                             int32_t* __restrict__ task_q0,
                                                                             int32_t* __restrict__ task_q1,
                                                                             int32_t* __restrict__ task_slot,
                                                                             int32_t* __restrict__ col_sp_off,
                                                                             int32_t* __restrict__ col_sp_cnt,
                                                                             int32_t* __restrict__ compact_cols,
                                                                             int32_t N_q,
                                                                             int32_t N_kv,
                                                                             int32_t split_th,
                                                                             int32_t split_ch,
                                                                             int32_t sched_mode) {
  int32_t const bh  = int32_t(blockIdx.x);
  int32_t const tid = int32_t(threadIdx.x);

  __shared__ int32_t s_bkt_cur[kNumBuckets];
  __shared__ int32_t s_slot_cur, s_comp_cur;

  if (tid == 0) {
    int32_t acc = head_t_off[bh];
    for (int i = 0; i < kNumBuckets; ++i) {
      s_bkt_cur[i] = acc;
      acc += head_bkt[bh * kNumBuckets + i];
    }
    s_slot_cur = head_s_off[bh];
    s_comp_cur = head_c_off[bh];
  }
  __syncthreads();

  int32_t const col_base = bh * N_kv;
  for (int32_t kb = tid; kb < N_kv; kb += 256) {
    int32_t const col = col_base + kb;
    int32_t const beg = k2q_indptr[col];
    int32_t const end = k2q_indptr[col + 1];
    int32_t const deg = end - beg;
    if (deg <= 0) {
      col_sp_off[col]    = 0;
      col_sp_cnt[col]    = 0;
      int32_t cpos       = atomicAdd(&s_comp_cur, 1);
      compact_cols[cpos] = col;
    } else if (deg <= split_th) {
      col_sp_off[col] = 0;
      col_sp_cnt[col] = 0;
      int32_t b       = task_bucket_id_v4(k2q_indices[(beg + end) >> 1], deg, split_th, N_q, sched_mode);
      int32_t pos     = atomicAdd(&s_bkt_cur[b], 1);
      task_col[pos]   = col;
      task_q0[pos]    = beg;
      task_q1[pos]    = end;
      task_slot[pos]  = -1;
    } else {
      int32_t const nt   = (deg + split_ch - 1) / split_ch;
      int32_t const ch   = (deg + nt - 1) / nt;
      int32_t const s0   = atomicAdd(&s_slot_cur, nt);
      int32_t const cpos = atomicAdd(&s_comp_cur, 1);
      col_sp_off[col]    = s0;
      col_sp_cnt[col]    = nt;
      compact_cols[cpos] = col;
      for (int32_t sp = 0; sp < nt; ++sp) {
        int32_t const i0  = beg + sp * ch;
        int32_t const j0  = min(end, i0 + ch);
        int32_t const b   = task_bucket_id_v4(k2q_indices[(i0 + j0) >> 1], j0 - i0, split_th, N_q, sched_mode);
        int32_t const pos = atomicAdd(&s_bkt_cur[b], 1);
        task_col[pos]     = col;
        task_q0[pos]      = i0;
        task_q1[pos]      = j0;
        task_slot[pos]    = s0 + sp;
      }
    }
  }
}

template <class Element>
__global__ void __launch_bounds__(1024) reduce_compact_cols_kernel(float const* __restrict__ part_dk,
                                                                   float const* __restrict__ part_dv,
                                                                   int32_t const* __restrict__ compact_cols,
                                                                   int32_t const* __restrict__ col_sp_off,
                                                                   int32_t const* __restrict__ col_sp_cnt,
                                                                   Element* __restrict__ ptr_dk,
                                                                   Element* __restrict__ ptr_dv,
                                                                   int32_t num_compact,
                                                                   int32_t N_kv,
                                                                   int32_t S_kv) {
  int const idx = int(blockIdx.x);
  if (idx >= num_compact) return;
  int const col    = compact_cols[idx];
  int const cnt    = col_sp_cnt[col];
  int const bh     = col / N_kv;
  int const kb     = col - bh * N_kv;
  int const k_tok0 = kb * 64;
  int const tid    = int(threadIdx.x);
  int const col_g  = tid & 15;
  int const loc_r  = tid >> 4;  // 0..63 (1 row per 16 threads, ZERO loop!)
  int const row    = k_tok0 + loc_r;
  if (row >= S_kv) return;

  int64_t const off = (int64_t(bh) * S_kv + row) * 128 + col_g * 8;
  if (cnt <= 0) {
    uint4 z = make_uint4(0u, 0u, 0u, 0u);
    __stcs(reinterpret_cast<uint4*>(ptr_dk + off), z);
    __stcs(reinterpret_cast<uint4*>(ptr_dv + off), z);
    return;
  }

  int const     sp_off = col_sp_off[col];
  float4        dk_lo = make_float4(0.f, 0.f, 0.f, 0.f), dk_hi = make_float4(0.f, 0.f, 0.f, 0.f);
  float4        dv_lo = make_float4(0.f, 0.f, 0.f, 0.f), dv_hi = make_float4(0.f, 0.f, 0.f, 0.f);
  int64_t const elem_in_tile = int64_t(loc_r) * 128 + col_g * 8;
  for (int p = 0; p < cnt; ++p) {
    int64_t const p_off = int64_t(sp_off + p) * (64 * 128) + elem_in_tile;
    dk_lo               = b4_add_vv(dk_lo, *reinterpret_cast<float4 const*>(part_dk + p_off));
    dk_hi               = b4_add_vv(dk_hi, *reinterpret_cast<float4 const*>(part_dk + p_off + 4));
    dv_lo               = b4_add_vv(dv_lo, *reinterpret_cast<float4 const*>(part_dv + p_off));
    dv_hi               = b4_add_vv(dv_hi, *reinterpret_cast<float4 const*>(part_dv + p_off + 4));
  }
  __stcs(reinterpret_cast<uint4*>(ptr_dk + off), pack8_direct_u4<Element>(dk_lo, dk_hi));
  __stcs(reinterpret_cast<uint4*>(ptr_dv + off), pack8_direct_u4<Element>(dv_lo, dv_hi));
}

template <class Element>
__global__ void __launch_bounds__(256) reduce_split_kv_and_zero_kernel(float const* __restrict__ part_dk,
                                                                       float const* __restrict__ part_dv,
                                                                       int32_t const* __restrict__ k2q_indptr,
                                                                       int32_t const* __restrict__ col_sp_off,
                                                                       int32_t const* __restrict__ col_sp_cnt,
                                                                       Element* __restrict__ ptr_dk,
                                                                       Element* __restrict__ ptr_dv,
                                                                       int32_t N_kv,
                                                                       int32_t S_kv) {
  int const col = int(blockIdx.x);
  int const deg = k2q_indptr[col + 1] - k2q_indptr[col];
  int const cnt = col_sp_cnt[col];
  if (deg > 0 && cnt == 0) return;

  int const bh     = col / N_kv;
  int const kb     = col - bh * N_kv;
  int const k_tok0 = kb * 64;
  int const tid    = int(threadIdx.x);
  int const col_g  = tid & 15;
  int const r0     = tid >> 4;

  if (deg <= 0) {
    uint4 z = make_uint4(0u, 0u, 0u, 0u);
    MUTLASS_PRAGMA_UNROLL
    for (int s = 0; s < 4; ++s) {
      int const row = k_tok0 + r0 + s * 16;
      if (row < S_kv) {
        int64_t off = (int64_t(bh) * S_kv + row) * 128 + col_g * 8;
        __stcs(reinterpret_cast<uint4*>(ptr_dk + off), z);
        __stcs(reinterpret_cast<uint4*>(ptr_dv + off), z);
      }
    }
    return;
  }

  int const sp_off = col_sp_off[col];
  MUTLASS_PRAGMA_UNROLL
  for (int s = 0; s < 4; ++s) {
    int const loc_r = r0 + s * 16;
    int const row   = k_tok0 + loc_r;
    if (row < S_kv) {
      float4        dk_lo = make_float4(0.f, 0.f, 0.f, 0.f), dk_hi = make_float4(0.f, 0.f, 0.f, 0.f);
      float4        dv_lo = make_float4(0.f, 0.f, 0.f, 0.f), dv_hi = make_float4(0.f, 0.f, 0.f, 0.f);
      int64_t const elem_in_tile = int64_t(loc_r) * 128 + col_g * 8;
      for (int p = 0; p < cnt; ++p) {
        int64_t const p_off = int64_t(sp_off + p) * (64 * 128) + elem_in_tile;
        dk_lo               = b4_add_vv(dk_lo, *reinterpret_cast<float4 const*>(part_dk + p_off));
        dk_hi               = b4_add_vv(dk_hi, *reinterpret_cast<float4 const*>(part_dk + p_off + 4));
        dv_lo               = b4_add_vv(dv_lo, *reinterpret_cast<float4 const*>(part_dv + p_off));
        dv_hi               = b4_add_vv(dv_hi, *reinterpret_cast<float4 const*>(part_dv + p_off + 4));
      }
      int64_t off = (int64_t(bh) * S_kv + row) * 128 + col_g * 8;
      __stcs(reinterpret_cast<uint4*>(ptr_dk + off), pack8_direct_u4<Element>(dk_lo, dk_hi));
      __stcs(reinterpret_cast<uint4*>(ptr_dv + off), pack8_direct_u4<Element>(dv_lo, dv_hi));
    }
  }
}

__global__ void __launch_bounds__(256) zero_dq_acc_u4_kernel(uint4* __restrict__ dq_acc_u4, int64_t total_u4) {
  int64_t const idx = int64_t(blockIdx.x) * 256 + threadIdx.x;
  if (idx >= total_u4) return;
  __stcs(dq_acc_u4 + idx, make_uint4(0u, 0u, 0u, 0u));
}

template <class Element, bool ZeroInPlace>
__global__ void __launch_bounds__(256)
    finalize_dq_kernel(float* __restrict__ dq_acc, Element* __restrict__ ptr_dq, int64_t total_vec8) {
  int64_t const idx = int64_t(blockIdx.x) * 256 + threadIdx.x;
  if (idx >= total_vec8) return;
  float4 const lo = *reinterpret_cast<float4 const*>(dq_acc + idx * 8);
  float4 const hi = *reinterpret_cast<float4 const*>(dq_acc + idx * 8 + 4);
  if constexpr (ZeroInPlace) {
    uint4 const z = make_uint4(0u, 0u, 0u, 0u);
    __stcs(reinterpret_cast<uint4*>(dq_acc + idx * 8), z);
    __stcs(reinterpret_cast<uint4*>(dq_acc + idx * 8 + 4), z);
  }
  __stcs(reinterpret_cast<uint4*>(ptr_dq) + idx, pack8_direct_u4<Element>(lo, hi));
}

template <class Element>
__global__ void __launch_bounds__(256)
    finalize_dq_bf2_kernel(float const* __restrict__ dq_acc, Element* __restrict__ ptr_dq, int64_t total_rows) {
  __shared__ Element s_row[32][128];
  int32_t const      r_loc  = threadIdx.x >> 3;  // 0..31
  int32_t const      k_lane = threadIdx.x & 7;   // 0..7
  int64_t const      row0   = int64_t(blockIdx.x) * 32;
  int64_t const      row    = row0 + r_loc;
  if (row < total_rows) {
    uint32_t const* const acc_u32 = reinterpret_cast<uint32_t const*>(dq_acc) + row * 64 + k_lane;
    MUTLASS_PRAGMA_UNROLL
    for (int m = 0; m < 8; ++m) {
      uint32_t raw = acc_u32[m * 8];
      if constexpr (std::is_same_v<Element, mutlass::bfloat16_t>) {
        uint16_t lo16 = raw & 0xffffu;
        uint16_t hi16 = raw >> 16;
        Element  e0, e1;
        __builtin_memcpy(&e0, &lo16, 2);
        __builtin_memcpy(&e1, &hi16, 2);
        s_row[r_loc][(2 * m + 0) * 8 + k_lane] = e0;
        s_row[r_loc][(2 * m + 1) * 8 + k_lane] = e1;
      } else {
        __mt_bfloat162 b2;
        __builtin_memcpy(&b2, &raw, 4);
        float2 f2                              = __bfloat1622float2(b2);
        s_row[r_loc][(2 * m + 0) * 8 + k_lane] = f32_to_elem<Element>(f2.x);
        s_row[r_loc][(2 * m + 1) * 8 + k_lane] = f32_to_elem<Element>(f2.y);
      }
    }
  }
  __syncthreads();
  int32_t const c16 = threadIdx.x & 15;
  int32_t const r16 = threadIdx.x >> 4;
  MUTLASS_PRAGMA_UNROLL
  for (int p = 0; p < 2; ++p) {
    int32_t const rr = r16 + p * 16;
    int64_t const gr = row0 + rr;
    if (gr < total_rows) {
      uint4 v = reinterpret_cast<uint4 const*>(s_row[rr])[c16];
      __stcs(reinterpret_cast<uint4*>(ptr_dq) + gr * 16 + c16, v);
    }
  }
}

// =============================================================================
// Sub-64 CSR Expansion (for block_size=(128,128), (128,64), and dense k2q_block_index)
// =============================================================================
__global__ void __launch_bounds__(256) expand_k2q_count_sub64_kernel(int32_t const* __restrict__ k2q_indices,
                                                                     int32_t const* __restrict__ k2q_indptr,
                                                                     int32_t const* __restrict__ k2q_num,
                                                                     int32_t k2q_max_sel,
                                                                     int32_t* __restrict__ out_cnt,
                                                                     int32_t BH_q,
                                                                     int32_t N_q_blk,
                                                                     int32_t N_kv_blk,
                                                                     int32_t N_q_64,
                                                                     int32_t N_kv_64,
                                                                     int32_t sub_m,
                                                                     int32_t sub_n) {
  int32_t const col64 = int32_t(blockIdx.x) * 256 + int32_t(threadIdx.x);
  if (col64 >= BH_q * N_kv_64) return;
  int32_t const bh     = col64 / N_kv_64;
  int32_t const kb64   = col64 - bh * N_kv_64;
  int32_t const kb_blk = kb64 / sub_n;
  if (kb_blk >= N_kv_blk) {
    out_cnt[col64] = 0;
    return;
  }
  int32_t const src_col = bh * N_kv_blk + kb_blk;
  int32_t       beg, cnt;
  if (k2q_indptr != nullptr) {
    beg = k2q_indptr[src_col];
    cnt = k2q_indptr[src_col + 1] - beg;
  } else {
    beg = src_col * k2q_max_sel;
    cnt = (k2q_num != nullptr) ? k2q_num[src_col] : k2q_max_sel;
  }
  int32_t c = 0;
  for (int32_t i = 0; i < cnt; ++i) {
    int32_t qb_blk = k2q_indices[beg + i];
    if (qb_blk >= 0 && qb_blk < N_q_blk) {
      int32_t q0 = qb_blk * sub_m;
      int32_t q1 = min(q0 + sub_m, N_q_64);
      c += max(0, q1 - q0);
    }
  }
  out_cnt[col64] = c;
}

__global__ void __launch_bounds__(256) sub64_scan_block_kernel(int32_t const* __restrict__ in,
                                                               int32_t* __restrict__ out,
                                                               int32_t* __restrict__ block_sums,
                                                               int32_t N) {
  __shared__ int32_t s[512];
  int32_t const      bid  = int32_t(blockIdx.x);
  int32_t const      tid  = int32_t(threadIdx.x);
  int32_t const      base = bid * 512;
  int32_t const      i0   = base + tid;
  int32_t const      i1   = base + tid + 256;
  s[tid]                  = (i0 < N) ? in[i0] : 0;
  s[tid + 256]            = (i1 < N) ? in[i1] : 0;
  __syncthreads();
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

__global__ void __launch_bounds__(256)
    sub64_scan_add_kernel(int32_t* __restrict__ out, int32_t const* __restrict__ block_offs, int32_t N) {
  int32_t const bid = int32_t(blockIdx.x);
  int32_t const tid = int32_t(threadIdx.x);
  int32_t const off = block_offs[bid];
  int32_t const i0  = bid * 512 + tid;
  int32_t const i1  = bid * 512 + tid + 256;
  if (i0 < N) out[i0] += off;
  if (i1 < N) out[i1] += off;
  if (bid == int32_t(gridDim.x) - 1 && tid == 0) {
    out[N] = block_offs[gridDim.x];
  }
}

__global__ void __launch_bounds__(256) expand_k2q_fill_sub64_kernel(int32_t const* __restrict__ k2q_indices,
                                                                    int32_t const* __restrict__ k2q_indptr,
                                                                    int32_t const* __restrict__ k2q_num,
                                                                    int32_t k2q_max_sel,
                                                                    int32_t const* __restrict__ out_indptr,
                                                                    int32_t* __restrict__ out_indices,
                                                                    int32_t BH_q,
                                                                    int32_t N_q_blk,
                                                                    int32_t N_kv_blk,
                                                                    int32_t N_q_64,
                                                                    int32_t N_kv_64,
                                                                    int32_t sub_m,
                                                                    int32_t sub_n) {
  int32_t const col64 = int32_t(blockIdx.x) * 256 + int32_t(threadIdx.x);
  if (col64 >= BH_q * N_kv_64) return;
  int32_t const bh     = col64 / N_kv_64;
  int32_t const kb64   = col64 - bh * N_kv_64;
  int32_t const kb_blk = kb64 / sub_n;
  if (kb_blk >= N_kv_blk) return;
  int32_t const src_col = bh * N_kv_blk + kb_blk;
  int32_t       beg, cnt;
  if (k2q_indptr != nullptr) {
    beg = k2q_indptr[src_col];
    cnt = k2q_indptr[src_col + 1] - beg;
  } else {
    beg = src_col * k2q_max_sel;
    cnt = (k2q_num != nullptr) ? k2q_num[src_col] : k2q_max_sel;
  }
  int32_t pos = out_indptr[col64];
  for (int32_t i = 0; i < cnt; ++i) {
    int32_t qb_blk = k2q_indices[beg + i];
    if (qb_blk >= 0 && qb_blk < N_q_blk) {
      int32_t q0 = qb_blk * sub_m;
      int32_t q1 = min(q0 + sub_m, N_q_64);
      for (int32_t q = q0; q < q1; ++q) {
        out_indices[pos++] = q;
      }
    }
  }
}

template <class Element>
__global__ void __launch_bounds__(256) gqa_reduce_dkv_kernel(Element const* __restrict__ dk_q,
                                                             Element const* __restrict__ dv_q,
                                                             Element* __restrict__ dk_kv,
                                                             Element* __restrict__ dv_kv,
                                                             int32_t B,
                                                             int32_t H_kv,
                                                             int32_t gqa_ratio,
                                                             int32_t S_kv) {
  int64_t const vec_idx   = int64_t(blockIdx.x) * 256 + threadIdx.x;
  int64_t const total_vec = int64_t(B) * H_kv * S_kv * 16;
  if (vec_idx >= total_vec) return;

  int32_t const d16    = int32_t(vec_idx & 15);
  int64_t const row_kv = vec_idx >> 4;
  int32_t const s      = int32_t(row_kv % S_kv);
  int32_t const bh_kv  = int32_t(row_kv / S_kv);
  int32_t const b      = bh_kv / H_kv;
  int32_t const h_kv   = bh_kv - b * H_kv;
  int32_t const H_q    = H_kv * gqa_ratio;

  mutlass::NumericArrayConverter<float, Element, 8> to_f32;
  float                                             k_acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
  float                                             v_acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};

  for (int32_t g = 0; g < gqa_ratio; ++g) {
    int32_t const              bh_q  = b * H_q + h_kv * gqa_ratio + g;
    int64_t const              q_off = (int64_t(bh_q) * S_kv + s) * 16 + d16;
    uint4                      ku    = reinterpret_cast<uint4 const*>(dk_q)[q_off];
    uint4                      vu    = reinterpret_cast<uint4 const*>(dv_q)[q_off];
    mutlass::Array<Element, 8> ka    = *reinterpret_cast<mutlass::Array<Element, 8> const*>(&ku);
    mutlass::Array<Element, 8> va    = *reinterpret_cast<mutlass::Array<Element, 8> const*>(&vu);
    auto                       kf    = to_f32(ka);
    auto                       vf    = to_f32(va);
    MUTLASS_PRAGMA_UNROLL
    for (int j = 0; j < 8; ++j) {
      k_acc[j] += kf[j];
      v_acc[j] += vf[j];
    }
  }
  float4 klo                               = make_float4(k_acc[0], k_acc[1], k_acc[2], k_acc[3]);
  float4 khi                               = make_float4(k_acc[4], k_acc[5], k_acc[6], k_acc[7]);
  float4 vlo                               = make_float4(v_acc[0], v_acc[1], v_acc[2], v_acc[3]);
  float4 vhi                               = make_float4(v_acc[4], v_acc[5], v_acc[6], v_acc[7]);
  reinterpret_cast<uint4*>(dk_kv)[vec_idx] = pack8_direct_u4<Element>(klo, khi);
  reinterpret_cast<uint4*>(dv_kv)[vec_idx] = pack8_direct_u4<Element>(vlo, vhi);
}

// =============================================================================
// 5-WS (640-Thread) SQMMA & Dual-Layout Hardware TME Types
// =============================================================================
template <class Element>
struct Mma5WsSelector;

template <>
struct Mma5WsSelector<mutlass::bfloat16_t> {
  using Op_S_dP  = MP31_32x64x64_F32BF16BF16_SS<TCE::Major::K, TCE::Major::K>;
  using Op_dV_dK = MP31_64x64x64_F32BF16BF16_SS<TCE::Major::MN, TCE::Major::MN>;
  using Op_dQ    = MP31_32x128x64_F32BF16BF16_SS<TCE::Major::K, TCE::Major::MN>;
};

template <>
struct Mma5WsSelector<mutlass::half_t> {
  using Op_S_dP  = MP31_32x64x64_F32F16F16_SS<TCE::Major::K, TCE::Major::K>;
  using Op_dV_dK = MP31_64x64x64_F32F16F16_SS<TCE::Major::MN, TCE::Major::MN>;
  using Op_dQ    = MP31_32x128x64_F32F16F16_SS<TCE::Major::K, TCE::Major::MN>;
};

template <class Element>
struct Bwd5WsTypes {
  using Sel = Mma5WsSelector<Element>;

  using SmemAtomKD     = mute::MP31::SQMMA::Layout_SL256_SS256_SG16_Atom<64, 128, Element, TCE::Major::K>;
  using SmemAtomDK     = mute::MP31::SQMMA::Layout_SL256_SS256_SG32_Atom<128, 64, Element, TCE::Major::MN>;
  using SmemAtom64x64K = mute::MP31::SQMMA::Layout_SL256_SS256_SG16_Atom<64, 64, Element, TCE::Major::K>;
  using SmemAtom64x64M = mute::MP31::SQMMA::Layout_SL256_SS256_SG32_Atom<64, 64, Element, TCE::Major::MN>;

  using SmemLayoutQa  = decltype(tile_to_shape(SmemAtomKD{}, make_shape(_64{}, _128{}, _2{})));
  using SmemLayoutQbH = decltype(tile_to_shape(SmemAtom64x64M{}, make_shape(_64{}, _64{}, _2{})));
  using SmemLayoutdSt = decltype(tile_to_shape(SmemAtom64x64M{}, make_shape(_64{}, _64{}, _2{})));
  using SmemLayoutdS  = decltype(tile_to_shape(SmemAtom64x64K{}, make_shape(_64{}, _64{}, _2{})));

  using TiledMma_S_dP  = decltype(make_tiled_mma(MMA_Atom<typename Sel::Op_S_dP>{}, Layout<Shape<_2, _1, _1>>{}));
  using TiledMma_dV_dK = decltype(make_tiled_mma(MMA_Atom<typename Sel::Op_dV_dK>{}, Layout<Shape<_1, _1, _1>>{}));
  using TiledMma_dQ    = decltype(make_tiled_mma(MMA_Atom<typename Sel::Op_dQ>{}, Layout<Shape<_2, _1, _1>>{}));

  using Shape3D    = Shape<int32_t, int32_t, int32_t>;
  using Stride3D_K = Stride<int64_t, _1, int64_t>;
  using Stride3D_M = Stride<_1, int64_t, int64_t>;

  using TME_K_32   = decltype(make_tme_copy<TME::CacheHint::BWD5WS_HINT_K, TME::CacheHint::BWD5WS_HINT_K>(
      MP31_TME_LOAD{},
      make_tensor(
          make_gmem_ptr(static_cast<Element const*>(nullptr)), repeat_like(Stride3D_M{}, int32_t(0)), Stride3D_M{}),
      SmemAtomDK{}));
  using TME_Qa_16  = decltype(make_tme_copy<TME::CacheHint::BWD5WS_HINT_QA, TME::CacheHint::BWD5WS_HINT_QA>(
      MP31_TME_LOAD{},
      make_tensor(
          make_gmem_ptr(static_cast<Element const*>(nullptr)), repeat_like(Stride3D_K{}, int32_t(0)), Stride3D_K{}),
      SmemAtomKD{}));
  using TME_Qb_32  = decltype(make_tme_copy<TME::CacheHint::BWD5WS_HINT_QB, TME::CacheHint::BWD5WS_HINT_QB>(
      MP31_TME_LOAD{},
      make_tensor(
          make_gmem_ptr(static_cast<Element const*>(nullptr)), repeat_like(Stride3D_M{}, int32_t(0)), Stride3D_M{}),
      SmemAtom64x64M{}));
  using TME_dOa_16 = decltype(make_tme_copy<TME::CacheHint::BWD5WS_HINT_DOA, TME::CacheHint::BWD5WS_HINT_DOA>(
      MP31_TME_LOAD{},
      make_tensor(
          make_gmem_ptr(static_cast<Element const*>(nullptr)), repeat_like(Stride3D_K{}, int32_t(0)), Stride3D_K{}),
      SmemAtomKD{}));
  using TME_dOb_32 = decltype(make_tme_copy<TME::CacheHint::BWD5WS_HINT_DOB, TME::CacheHint::BWD5WS_HINT_DOB>(
      MP31_TME_LOAD{},
      make_tensor(
          make_gmem_ptr(static_cast<Element const*>(nullptr)), repeat_like(Stride3D_M{}, int32_t(0)), Stride3D_M{}),
      SmemAtom64x64M{}));

  static constexpr int kTileBytes = 64 * 128 * int(sizeof(Element));  // 16384 B
};

template <class Element>
struct Bwd5WsParams {
  using T = Bwd5WsTypes<Element>;
  typename T::TME_K_32   tme_k_32;
  typename T::TME_Qa_16  tme_qa_16;
  typename T::TME_Qb_32  tme_qb_32;
  typename T::TME_dOa_16 tme_doa_16;
  typename T::TME_dOb_32 tme_dob_32;
  typename T::Shape3D    shape_k_32;
  typename T::Shape3D    shape_q_16;
  typename T::Shape3D    shape_q_32;

  Element const* ptr_k;
  Element const* ptr_v;
  float const*   ptr_lse_log2_m;
  float const*   ptr_delta_s;
  Element*       ptr_dk;
  Element*       ptr_dv;
  float*         ptr_part_dk;
  float*         ptr_part_dv;
  float*         ptr_dq_acc;

  int32_t const* k2q_indices;
  int32_t const* task_col;
  int32_t const* task_q0;
  int32_t const* task_q1;
  int32_t const* task_slot;
  int32_t*       counters;

  uint32_t const* kv_valid_bits;

  int32_t B, H_q, H_kv, gqa_ratio;
  int32_t S_q, S_kv;
  int32_t N_q, N_kv;
  int32_t num_kv_sub64;
  float   softmax_scale;
  float   softmax_scale_log2;
};

// =============================================================================
// 5-WS (640-Thread) 2x-Unrolled Compile-Time Stage Pipeline Kernel (v3)
// =============================================================================
template <class Element, bool IsCausal, bool UseBf2Atomic>
__global__ __launch_bounds__(640, 1) void bwd_5ws_kernel(__grid_constant__ Bwd5WsParams<Element> const params) {
  using T = Bwd5WsTypes<Element>;

  struct alignas(4096) SharedStorage {
    mute::array_aligned<Element, 64 * 128, 4096>     smem_k_32;    // 16 KiB
    mute::array_aligned<Element, 64 * 128, 4096>     smem_kt_16;   // 16 KiB
    mute::array_aligned<Element, 64 * 128, 4096>     smem_vt_16;   // 16 KiB
    mute::array_aligned<Element, 2 * 64 * 128, 4096> smem_qa;      // 32 KiB
    mute::array_aligned<Element, 2 * 64 * 64, 4096>  smem_qb_lo;   // 16 KiB
    mute::array_aligned<Element, 2 * 64 * 64, 4096>  smem_qb_hi;   // 16 KiB
    mute::array_aligned<Element, 64 * 128, 4096>     smem_doa;     // 16 KiB
    mute::array_aligned<Element, 64 * 64, 4096>      smem_dob_lo;  //  8 KiB
    mute::array_aligned<Element, 64 * 64, 4096>      smem_dob_hi;  //  8 KiB
    mute::array_aligned<Element, 64 * 64, 4096>      smem_pt;      //  8 KiB
    mute::array_aligned<Element, 2 * 64 * 64, 4096>  smem_dst;     // 16 KiB
    mute::array_aligned<Element, 2 * 64 * 64, 4096>  smem_ds;      // 16 KiB
  };
  // Total SMEM = EXACTLY 184 KiB!

  extern __shared__ __align__(4096) uint8_t smem_raw[];
  SharedStorage&                            smem = *reinterpret_cast<SharedStorage*>(smem_raw);

  mutlass::arch::allocate_async_barriers(25);
  constexpr uint32_t kBarPtEmpty   = 24;  // arr=8
  constexpr uint32_t kBarK32Full   = 1;   // arr=1
  constexpr uint32_t kBarKv16Full  = 2;   // arr=4
  constexpr uint32_t kBarQaFull0   = 3;   // arr=1
  constexpr uint32_t kBarQaFull1   = 4;   // arr=1
  constexpr uint32_t kBarQaEmpty0  = 5;   // arr=8
  constexpr uint32_t kBarQaEmpty1  = 6;   // arr=8
  constexpr uint32_t kBarQbFull0   = 7;   // arr=1
  constexpr uint32_t kBarQbFull1   = 8;   // arr=1
  constexpr uint32_t kBarQbEmpty0  = 9;   // arr=8
  constexpr uint32_t kBarQbEmpty1  = 10;  // arr=8
  constexpr uint32_t kBarDoaFull   = 11;  // arr=1
  constexpr uint32_t kBarDoaEmpty  = 12;  // arr=8
  constexpr uint32_t kBarDobFull   = 13;  // arr=1
  constexpr uint32_t kBarDobEmpty  = 14;  // arr=8
  constexpr uint32_t kBarPtReady   = 15;  // arr=8
  constexpr uint32_t kBarDstFull0  = 16;  // arr=8
  constexpr uint32_t kBarDstFull1  = 17;  // arr=8
  constexpr uint32_t kBarDstEmpty0 = 18;  // arr=8
  constexpr uint32_t kBarDstEmpty1 = 19;  // arr=8
  constexpr uint32_t kBarDsFull0   = 20;  // arr=8
  constexpr uint32_t kBarDsFull1   = 21;  // arr=8
  constexpr uint32_t kBarDsEmpty0  = 22;  // arr=8
  constexpr uint32_t kBarDsEmpty1  = 23;  // arr=8

  int32_t const tid = int32_t(threadIdx.x);
  int32_t       t_id;
  if constexpr (true) {
    int32_t* s_tid = reinterpret_cast<int32_t*>(smem_raw + sizeof(SharedStorage));
    if (tid == 0) *s_tid = atomicAdd(&params.counters[2], 1);
    __syncthreads();
    t_id = *s_tid;
  } else {
    t_id = int32_t(blockIdx.x);
  }
  int32_t const total_tasks = params.counters[0];
  if (t_id >= total_tasks) return;

  int32_t const col  = params.task_col[t_id];
  int32_t const q0   = params.task_q0[t_id];
  int32_t const q1   = params.task_q1[t_id];
  int32_t const slot = params.task_slot[t_id];
  if (q0 >= q1) return;

  if (tid < 32) {
    mutlass::arch::AsyncTransactionBarrier::init(kBarK32Full, 1, 0);
    mutlass::arch::AsyncBarrier::init(kBarKv16Full, 4, 0);
    mutlass::arch::AsyncTransactionBarrier::init(kBarQaFull0, 1, 0);
    mutlass::arch::AsyncTransactionBarrier::init(kBarQaFull1, 1, 0);
    mutlass::arch::AsyncBarrier::init(kBarQaEmpty0, 8, 0);
    mutlass::arch::AsyncBarrier::init(kBarQaEmpty1, 8, 0);
    mutlass::arch::AsyncTransactionBarrier::init(kBarQbFull0, 1, 0);
    mutlass::arch::AsyncTransactionBarrier::init(kBarQbFull1, 1, 0);
    mutlass::arch::AsyncBarrier::init(kBarQbEmpty0, 8, 0);
    mutlass::arch::AsyncBarrier::init(kBarQbEmpty1, 8, 0);
    mutlass::arch::AsyncTransactionBarrier::init(kBarDoaFull, 1, 0);
    mutlass::arch::AsyncBarrier::init(kBarDoaEmpty, 8, 0);
    mutlass::arch::AsyncTransactionBarrier::init(kBarDobFull, 1, 0);
    mutlass::arch::AsyncBarrier::init(kBarDobEmpty, 8, 0);
    mutlass::arch::AsyncBarrier::init(kBarPtReady, 8, 0);
    mutlass::arch::AsyncBarrier::init(kBarDstFull0, 8, 0);
    mutlass::arch::AsyncBarrier::init(kBarDstFull1, 8, 0);
    mutlass::arch::AsyncBarrier::init(kBarDstEmpty0, 8, 0);
    mutlass::arch::AsyncBarrier::init(kBarDstEmpty1, 8, 0);
    mutlass::arch::AsyncBarrier::init(kBarDsFull0, 8, 0);
    mutlass::arch::AsyncBarrier::init(kBarDsFull1, 8, 0);
    mutlass::arch::AsyncBarrier::init(kBarDsEmpty0, 8, 0);
    mutlass::arch::AsyncBarrier::init(kBarDsEmpty1, 8, 0);
    mutlass::arch::AsyncBarrier::init(kBarPtEmpty, 8, 0);
  }
  __syncthreads();

  int32_t const bh_q    = col / params.N_kv;
  int32_t const kb      = col - bh_q * params.N_kv;
  int32_t const b       = bh_q / params.H_q;
  int32_t const hq      = bh_q - b * params.H_q;
  int32_t const bh_kv   = b * params.H_kv + (hq / params.gqa_ratio);
  int32_t const k_tok0  = kb * 64;
  int32_t const n_steps = q1 - q0;

  Tensor sK_32   = make_tensor(make_smem_ptr(smem.smem_k_32.data()), typename T::SmemAtomDK{});
  Tensor sKt_16  = make_tensor(make_smem_ptr(smem.smem_kt_16.data()), typename T::SmemAtomKD{});
  Tensor sVt_16  = make_tensor(make_smem_ptr(smem.smem_vt_16.data()), typename T::SmemAtomKD{});
  Tensor sQa     = make_tensor(make_smem_ptr(smem.smem_qa.data()), typename T::SmemLayoutQa{});
  Tensor sQb_lo  = make_tensor(make_smem_ptr(smem.smem_qb_lo.data()), typename T::SmemLayoutQbH{});
  Tensor sQb_hi  = make_tensor(make_smem_ptr(smem.smem_qb_hi.data()), typename T::SmemLayoutQbH{});
  Tensor sdOa    = make_tensor(make_smem_ptr(smem.smem_doa.data()), typename T::SmemAtomKD{});
  Tensor sdOb_lo = make_tensor(make_smem_ptr(smem.smem_dob_lo.data()), typename T::SmemAtom64x64M{});
  Tensor sdOb_hi = make_tensor(make_smem_ptr(smem.smem_dob_hi.data()), typename T::SmemAtom64x64M{});
  Tensor sPt     = make_tensor(make_smem_ptr(smem.smem_pt.data()), typename T::SmemAtom64x64M{});
  Tensor sdSt    = make_tensor(make_smem_ptr(smem.smem_dst.data()), typename T::SmemLayoutdSt{});
  Tensor sdS     = make_tensor(make_smem_ptr(smem.smem_ds.data()), typename T::SmemLayoutdS{});

  // ===========================================================================
  // ROLE 3: PRODUCER WARPSQUAD (tid 512..639)
  // ===========================================================================
  if (tid >= 512) {
    int32_t const p_lane = tid - 512;

    if (p_lane < 32) {
      Tensor mK_32  = params.tme_k_32.get_tme_tensor(params.shape_k_32);
      Tensor gK_32  = local_tile(mK_32, Shape<_128, _64, _1>{}, make_coord(_0{}, kb, bh_kv));
      auto   sl_k32 = params.tme_k_32.get_slice(_0{});
      mutlass::arch::AsyncTransactionBarrier::arrive_and_expect_tx(kBarK32Full, T::kTileBytes);
      copy(params.tme_k_32.with(kBarK32Full), sl_k32.partition_S(gK_32(_, _, _0{})), sl_k32.partition_D(sK_32));
    }

    int32_t const        col8        = p_lane & 15;
    int32_t const        r_p0        = p_lane >> 4;
    Element const* const k_base      = params.ptr_k + int64_t(bh_kv) * params.S_kv * 128;
    Element const* const v_base      = params.ptr_v + int64_t(bh_kv) * params.S_kv * 128;
    uint32_t const       kt_base_row = cast_smem_ptr_to_uint(smem.smem_kt_16.data()) >> 8;
    uint32_t const       vt_base_row = cast_smem_ptr_to_uint(smem.smem_vt_16.data()) >> 8;
    uint4* const         kt_u4       = reinterpret_cast<uint4*>(smem.smem_kt_16.data());
    uint4* const         vt_u4       = reinterpret_cast<uint4*>(smem.smem_vt_16.data());

    if (k_tok0 + 64 <= params.S_kv) {
      MUTLASS_PRAGMA_UNROLL
      for (int i = 0; i < 8; ++i) {
        int32_t const dst_r                                        = i * 8 + r_p0;
        int32_t const src_r                                        = (dst_r & 7) * 8 + (dst_r >> 3);
        int64_t const goff                                         = int64_t(k_tok0 + src_r) * 128 + col8 * 8;
        uint4 const   kv                                           = *reinterpret_cast<uint4 const*>(k_base + goff);
        uint4 const   vv                                           = *reinterpret_cast<uint4 const*>(v_base + goff);
        kt_u4[dst_r * 16 + (col8 ^ ((kt_base_row + dst_r) & 15u))] = kv;
        vt_u4[dst_r * 16 + (col8 ^ ((vt_base_row + dst_r) & 15u))] = vv;
      }
    } else {
      uint4 const z4 = make_uint4(0u, 0u, 0u, 0u);
      MUTLASS_PRAGMA_UNROLL
      for (int i = 0; i < 8; ++i) {
        int32_t const dst_r = i * 8 + r_p0;
        int32_t const src_r = (dst_r & 7) * 8 + (dst_r >> 3);
        int32_t const k_tok = k_tok0 + src_r;
        uint4         kv = z4, vv = z4;
        if (k_tok < params.S_kv) {
          int64_t const goff = int64_t(k_tok) * 128 + col8 * 8;
          kv                 = *reinterpret_cast<uint4 const*>(k_base + goff);
          vv                 = *reinterpret_cast<uint4 const*>(v_base + goff);
        }
        kt_u4[dst_r * 16 + (col8 ^ ((kt_base_row + dst_r) & 15u))] = kv;
        vt_u4[dst_r * 16 + (col8 ^ ((vt_base_row + dst_r) & 15u))] = vv;
      }
    }
    __threadfence_block();
    mutlass::arch::AsyncBarrier::arrive(kBarKv16Full);

    if (p_lane >= 32) return;

    Tensor mQa  = params.tme_qa_16.get_tme_tensor(params.shape_q_16);
    Tensor mQb  = params.tme_qb_32.get_tme_tensor(params.shape_q_32);
    Tensor mdOa = params.tme_doa_16.get_tme_tensor(params.shape_q_16);
    Tensor mdOb = params.tme_dob_32.get_tme_tensor(params.shape_q_32);

    auto sl_qa  = params.tme_qa_16.get_slice(_0{});
    auto sl_qb  = params.tme_qb_32.get_slice(_0{});
    auto sl_doa = params.tme_doa_16.get_slice(_0{});
    auto sl_dob = params.tme_dob_32.get_slice(_0{});

    auto tQa_s    = sl_qa.partition_D(sQa);
    auto tQb_lo_s = sl_qb.partition_D(sQb_lo);
    auto tQb_hi_s = sl_qb.partition_D(sQb_hi);
    auto tdOa_s   = sl_doa.partition_D(sdOa);
    auto tdOb_los = sl_dob.partition_D(sdOb_lo);
    auto tdOb_his = sl_dob.partition_D(sdOb_hi);

    auto prod_step = [&](int32_t qb, auto st_c, uint32_t ph) {
      constexpr int      S     = decltype(st_c)::value;
      constexpr uint32_t bQaF  = (S == 0 ? kBarQaFull0 : kBarQaFull1);
      constexpr uint32_t bQaE  = (S == 0 ? kBarQaEmpty0 : kBarQaEmpty1);
      constexpr uint32_t bQbF  = (S == 0 ? kBarQbFull0 : kBarQbFull1);
      constexpr uint32_t bQbE  = (S == 0 ? kBarQbEmpty0 : kBarQbEmpty1);
      uint32_t const     ph_1s = (S == 0) ? 1u : 0u;

      mutlass::arch::AsyncBarrier::wait(bQaE, ph ^ 1u);
      {
        Tensor gQa = local_tile(mQa, Shape<_64, _128, _1>{}, make_coord(qb, _0{}, bh_q));
        mutlass::arch::AsyncTransactionBarrier::arrive_and_expect_tx(bQaF, T::kTileBytes);
        copy(params.tme_qa_16.with(bQaF), sl_qa.partition_S(gQa(_, _, _0{})), tQa_s(_, _, _, st_c));
      }

#if 1  // Verified champion: Qa -> Qb -> dOa -> dOb L2 reuse
      mutlass::arch::AsyncBarrier::wait(bQbE, ph ^ 1u);
      {
        Tensor gQb0 = local_tile(mQb, Shape<_64, _64, _1>{}, make_coord(_0{}, qb, bh_q));
        Tensor gQb1 = local_tile(mQb, Shape<_64, _64, _1>{}, make_coord(_1{}, qb, bh_q));
        mutlass::arch::AsyncTransactionBarrier::arrive_and_expect_tx(bQbF, T::kTileBytes);
        copy(params.tme_qb_32.with(bQbF), sl_qb.partition_S(gQb0(_, _, _0{})), tQb_lo_s(_, _, _, st_c));
        copy(params.tme_qb_32.with(bQbF), sl_qb.partition_S(gQb1(_, _, _0{})), tQb_hi_s(_, _, _, st_c));
      }

      mutlass::arch::AsyncBarrier::wait(kBarDoaEmpty, ph_1s);
      {
        Tensor gdOa = local_tile(mdOa, Shape<_64, _128, _1>{}, make_coord(qb, _0{}, bh_q));
        mutlass::arch::AsyncTransactionBarrier::arrive_and_expect_tx(kBarDoaFull, T::kTileBytes);
        copy(params.tme_doa_16.with(kBarDoaFull), sl_doa.partition_S(gdOa(_, _, _0{})), tdOa_s);
      }

      mutlass::arch::AsyncBarrier::wait(kBarDobEmpty, ph_1s);
      {
        Tensor gdOb0 = local_tile(mdOb, Shape<_64, _64, _1>{}, make_coord(_0{}, qb, bh_q));
        Tensor gdOb1 = local_tile(mdOb, Shape<_64, _64, _1>{}, make_coord(_1{}, qb, bh_q));
        mutlass::arch::AsyncTransactionBarrier::arrive_and_expect_tx(kBarDobFull, T::kTileBytes);
        copy(params.tme_dob_32.with(kBarDobFull), sl_dob.partition_S(gdOb0(_, _, _0{})), tdOb_los);
        copy(params.tme_dob_32.with(kBarDobFull), sl_dob.partition_S(gdOb1(_, _, _0{})), tdOb_his);
      }
#else
      mutlass::arch::AsyncBarrier::wait(kBarDoaEmpty, ph_1s);
      {
        Tensor gdOa = local_tile(mdOa, Shape<_64, _128, _1>{}, make_coord(qb, _0{}, bh_q));
        mutlass::arch::AsyncTransactionBarrier::arrive_and_expect_tx(kBarDoaFull, T::kTileBytes);
        copy(params.tme_doa_16.with(kBarDoaFull), sl_doa.partition_S(gdOa(_, _, _0{})), tdOa_s);
      }

      mutlass::arch::AsyncBarrier::wait(kBarDobEmpty, ph_1s);
      {
        Tensor gdOb0 = local_tile(mdOb, Shape<_64, _64, _1>{}, make_coord(_0{}, qb, bh_q));
        Tensor gdOb1 = local_tile(mdOb, Shape<_64, _64, _1>{}, make_coord(_1{}, qb, bh_q));
        mutlass::arch::AsyncTransactionBarrier::arrive_and_expect_tx(kBarDobFull, T::kTileBytes);
        copy(params.tme_dob_32.with(kBarDobFull), sl_dob.partition_S(gdOb0(_, _, _0{})), tdOb_los);
        copy(params.tme_dob_32.with(kBarDobFull), sl_dob.partition_S(gdOb1(_, _, _0{})), tdOb_his);
      }

      mutlass::arch::AsyncBarrier::wait(bQbE, ph ^ 1u);
      {
        Tensor gQb0 = local_tile(mQb, Shape<_64, _64, _1>{}, make_coord(_0{}, qb, bh_q));
        Tensor gQb1 = local_tile(mQb, Shape<_64, _64, _1>{}, make_coord(_1{}, qb, bh_q));
        mutlass::arch::AsyncTransactionBarrier::arrive_and_expect_tx(bQbF, T::kTileBytes);
        copy(params.tme_qb_32.with(bQbF), sl_qb.partition_S(gQb0(_, _, _0{})), tQb_lo_s(_, _, _, st_c));
        copy(params.tme_qb_32.with(bQbF), sl_qb.partition_S(gQb1(_, _, _0{})), tQb_hi_s(_, _, _, st_c));
      }
#endif
    };

    uint32_t      ph = 0u;
    int32_t const n2 = n_steps >> 1;
    MUTLASS_PRAGMA_NO_UNROLL
    for (int32_t s2 = 0; s2 < n2; ++s2) {
      prod_step(params.k2q_indices[q0 + s2 * 2 + 0], _0{}, ph);
      prod_step(params.k2q_indices[q0 + s2 * 2 + 1], _1{}, ph);
      ph ^= 1u;
    }
    if (n_steps & 1) {
      prod_step(params.k2q_indices[q1 - 1], _0{}, ph);
    }
    return;
  }

  int32_t const ws_id   = (tid >> 7) & 1;
  int32_t const lane128 = tid & 127;
  int32_t const r_in16  = lane128 >> 3;
  int32_t const k_lane  = lane128 & 7;
  int32_t const q_r0    = ws_id * 32 + r_in16;
  int32_t const q_r1    = q_r0 + 16;

  // ===========================================================================
  // ROLE 1: CONSUMER GROUP C0 (tid 0..255, 2 WS): S, dP, exp2, dV, dS
  // ===========================================================================
  if (tid < 256) {
    typename T::TiledMma_S_dP  mma_s;
    typename T::TiledMma_dV_dK mma_dv;
    auto                       thr_s  = mma_s.get_thread_slice(tid);
    auto                       thr_dv = mma_dv.get_thread_slice(lane128);

    Tensor tSrQa  = thr_s.partition_fragment_A(sQa);
    Tensor tSrKt  = thr_s.partition_fragment_B(sKt_16);
    Tensor tSrdOa = thr_s.partition_fragment_A(sdOa);
    Tensor tSrVt  = thr_s.partition_fragment_B(sVt_16);

    Tensor         tVrPt     = thr_dv.partition_fragment_A(sPt);
    Element* const dob_ptr   = (ws_id == 0) ? smem.smem_dob_lo.data() : smem.smem_dob_hi.data();
    Tensor         sdOb_mine = make_tensor(make_smem_ptr(dob_ptr), typename T::SmemAtom64x64M{});
    Tensor         tVrdOb    = thr_dv.partition_fragment_B(sdOb_mine);

    uint4* const spt_p0  = reinterpret_cast<uint4*>(&sPt(k_lane * 8, q_r0));
    uint4* const spt_p1  = reinterpret_cast<uint4*>(&sPt(k_lane * 8, q_r1));
    Tensor       dst_s0  = sdSt(_, _, _0{});
    Tensor       dst_s1  = sdSt(_, _, _1{});
    Tensor       ds_s0   = sdS(_, _, _0{});
    Tensor       ds_s1   = sdS(_, _, _1{});
    uint4* const dst0_p0 = reinterpret_cast<uint4*>(&dst_s0(k_lane * 8, q_r0));
    uint4* const dst0_p1 = reinterpret_cast<uint4*>(&dst_s0(k_lane * 8, q_r1));
    uint4* const dst1_p0 = reinterpret_cast<uint4*>(&dst_s1(k_lane * 8, q_r0));
    uint4* const dst1_p1 = reinterpret_cast<uint4*>(&dst_s1(k_lane * 8, q_r1));
    uint4* const ds0_p0  = reinterpret_cast<uint4*>(&ds_s0(q_r0, k_lane * 8));
    uint4* const ds0_p1  = reinterpret_cast<uint4*>(&ds_s0(q_r1, k_lane * 8));
    uint4* const ds1_p0  = reinterpret_cast<uint4*>(&ds_s1(q_r0, k_lane * 8));
    uint4* const ds1_p1  = reinterpret_cast<uint4*>(&ds_s1(q_r1, k_lane * 8));

    uint32_t kv_lo = 0xffffffffu, kv_hi = 0xffffffffu;
    if (params.kv_valid_bits != nullptr) {
      int64_t off = (int64_t(b) * params.num_kv_sub64 + kb) * 2;
      kv_lo       = params.kv_valid_bits[off];
      kv_hi       = params.kv_valid_bits[off + 1];
    }
    if (k_tok0 + 64 > params.S_kv) {
      int rem = params.S_kv - k_tok0;
      if (rem <= 0) {
        kv_lo = 0u;
        kv_hi = 0u;
      } else if (rem < 32) {
        kv_lo &= ((1u << rem) - 1u);
        kv_hi = 0u;
      } else if (rem < 64) {
        kv_hi &= ((1u << (rem - 32)) - 1u);
      }
    }
    uint32_t const kw_c      = (k_lane < 4) ? kv_lo : kv_hi;
    int32_t const  ksh       = (k_lane & 3) * 8;
    float4 const   k_bias_lo = make_float4((((kw_c >> (ksh + 0)) & 1u) ? 0.0f : -1e30f),
                                         (((kw_c >> (ksh + 1)) & 1u) ? 0.0f : -1e30f),
                                         (((kw_c >> (ksh + 2)) & 1u) ? 0.0f : -1e30f),
                                         (((kw_c >> (ksh + 3)) & 1u) ? 0.0f : -1e30f));
    float4 const   k_bias_hi = make_float4((((kw_c >> (ksh + 4)) & 1u) ? 0.0f : -1e30f),
                                         (((kw_c >> (ksh + 5)) & 1u) ? 0.0f : -1e30f),
                                         (((kw_c >> (ksh + 6)) & 1u) ? 0.0f : -1e30f),
                                         (((kw_c >> (ksh + 7)) & 1u) ? 0.0f : -1e30f));

    Tensor acc_dv = partition_fragment_C(mma_dv, Shape<_64, _64>{});
    clear(acc_dv);
    Tensor acc_s  = partition_fragment_C(mma_s, Shape<_64, _64>{});
    Tensor acc_dp = partition_fragment_C(mma_s, Shape<_64, _64>{});
    Tensor s_mn   = make_tensor(acc_s.data(), layout_acc_mn(mma_s, acc_s.layout()));
    Tensor dp_mn  = make_tensor(acc_dp.data(), layout_acc_mn(mma_s, acc_dp.layout()));

    mutlass::arch::AsyncBarrier::wait(kBarKv16Full, 0u);

    float const        sc      = params.softmax_scale;
    float const        sc_log2 = params.softmax_scale_log2;
    float const* const lse_bh  = params.ptr_lse_log2_m + int64_t(bh_q) * params.S_q;
    float const* const del_bh  = params.ptr_delta_s + int64_t(bh_q) * params.S_q;

    auto c0_step = [&](int32_t qb, auto st_c, uint32_t ph) {
      constexpr int      S     = decltype(st_c)::value;
      constexpr uint32_t bQaF  = (S == 0 ? kBarQaFull0 : kBarQaFull1);
      constexpr uint32_t bQaE  = (S == 0 ? kBarQaEmpty0 : kBarQaEmpty1);
      constexpr uint32_t bDstF = (S == 0 ? kBarDstFull0 : kBarDstFull1);
      constexpr uint32_t bDstE = (S == 0 ? kBarDstEmpty0 : kBarDstEmpty1);
      constexpr uint32_t bDsF  = (S == 0 ? kBarDsFull0 : kBarDsFull1);
      constexpr uint32_t bDsE  = (S == 0 ? kBarDsEmpty0 : kBarDsEmpty1);
      uint32_t const     ph_1s = (S == 0) ? 0u : 1u;

      int32_t const q_tok0 = qb * 64;
      int32_t const qt0    = q_tok0 + q_r0;
      int32_t const qt1    = q_tok0 + q_r1;
      float const   lse0   = (qt0 < params.S_q) ? lse_bh[qt0] : 1e30f;
      float const   lse1   = (qt1 < params.S_q) ? lse_bh[qt1] : 1e30f;
      float const   del0   = (qt0 < params.S_q) ? del_bh[qt0] : 0.0f;
      float const   del1   = (qt1 < params.S_q) ? del_bh[qt1] : 0.0f;

      mutlass::arch::AsyncTransactionBarrier::wait(bQaF, ph);
      mma_s.accumulate_ = MP31::SQMMA::ScaleOut::Zero;
      mute::gemm(mma_s, tSrQa(_, _, _0{}, st_c), tSrKt(_, _, _0{}), acc_s);
      mma_s.accumulate_ = MP31::SQMMA::ScaleOut::One;
      mute::gemm(mma_s, tSrQa(_, _, _1{}, st_c), tSrKt(_, _, _1{}), acc_s);
      bsa_mp31::warpsquad_commit_batch();

      mutlass::arch::AsyncTransactionBarrier::wait(kBarDoaFull, ph_1s);
      mma_s.accumulate_ = MP31::SQMMA::ScaleOut::Zero;
      mute::gemm(mma_s, tSrdOa(_, _, _0{}), tSrVt(_, _, _0{}), acc_dp);
      mma_s.accumulate_ = MP31::SQMMA::ScaleOut::One;
      mute::gemm(mma_s, tSrdOa(_, _, _1{}), tSrVt(_, _, _1{}), acc_dp);
      bsa_mp31::warpsquad_commit_batch();

      bsa_mp31::warpsquad_wait<1>();
      mutlass::arch::AsyncBarrier::arrive(bQaE);

      float4 p0_lo = b4_fma_svv(sc_log2,
                                make_float4(s_mn(_0{}, _0{}), s_mn(_0{}, _1{}), s_mn(_0{}, _2{}), s_mn(_0{}, _3{})),
                                b4_add_sv(-lse0, k_bias_lo));
      float4 p0_hi = b4_fma_svv(sc_log2,
                                make_float4(s_mn(_0{}, _4{}), s_mn(_0{}, _5{}), s_mn(_0{}, _6{}), s_mn(_0{}, _7{})),
                                b4_add_sv(-lse0, k_bias_hi));
      float4 p1_lo = b4_fma_svv(sc_log2,
                                make_float4(s_mn(_1{}, _0{}), s_mn(_1{}, _1{}), s_mn(_1{}, _2{}), s_mn(_1{}, _3{})),
                                b4_add_sv(-lse1, k_bias_lo));
      float4 p1_hi = b4_fma_svv(sc_log2,
                                make_float4(s_mn(_1{}, _4{}), s_mn(_1{}, _5{}), s_mn(_1{}, _6{}), s_mn(_1{}, _7{})),
                                b4_add_sv(-lse1, k_bias_hi));

      if constexpr (IsCausal) {
        int32_t const kc0 = k_tok0 + k_lane * 8;
        p0_lo.x           = (kc0 + 0 <= qt0) ? p0_lo.x : -1e30f;
        p0_lo.y           = (kc0 + 1 <= qt0) ? p0_lo.y : -1e30f;
        p0_lo.z           = (kc0 + 2 <= qt0) ? p0_lo.z : -1e30f;
        p0_lo.w           = (kc0 + 3 <= qt0) ? p0_lo.w : -1e30f;
        p0_hi.x           = (kc0 + 4 <= qt0) ? p0_hi.x : -1e30f;
        p0_hi.y           = (kc0 + 5 <= qt0) ? p0_hi.y : -1e30f;
        p0_hi.z           = (kc0 + 6 <= qt0) ? p0_hi.z : -1e30f;
        p0_hi.w           = (kc0 + 7 <= qt0) ? p0_hi.w : -1e30f;
        p1_lo.x           = (kc0 + 0 <= qt1) ? p1_lo.x : -1e30f;
        p1_lo.y           = (kc0 + 1 <= qt1) ? p1_lo.y : -1e30f;
        p1_lo.z           = (kc0 + 2 <= qt1) ? p1_lo.z : -1e30f;
        p1_lo.w           = (kc0 + 3 <= qt1) ? p1_lo.w : -1e30f;
        p1_hi.x           = (kc0 + 4 <= qt1) ? p1_hi.x : -1e30f;
        p1_hi.y           = (kc0 + 5 <= qt1) ? p1_hi.y : -1e30f;
        p1_hi.z           = (kc0 + 6 <= qt1) ? p1_hi.z : -1e30f;
        p1_hi.w           = (kc0 + 7 <= qt1) ? p1_hi.w : -1e30f;
      }

      mute::fast_exp2(p0_lo, p0_lo);
      mute::fast_exp2(p0_hi, p0_hi);
      mute::fast_exp2(p1_lo, p1_lo);
      mute::fast_exp2(p1_hi, p1_hi);

      mutlass::arch::AsyncBarrier::wait(kBarPtEmpty, ph_1s ^ 1u);
      *spt_p0 = pack8_direct_u4<Element>(p0_lo, p0_hi);
      *spt_p1 = pack8_direct_u4<Element>(p1_lo, p1_hi);

      bsa_mp31::warpsquad_wait<0>();
      mutlass::arch::AsyncBarrier::arrive(kBarDoaEmpty);

      __threadfence_block();
      mutlass::arch::AsyncBarrier::arrive(kBarPtReady);
      mutlass::arch::AsyncBarrier::wait(kBarPtReady, ph_1s);

      mutlass::arch::AsyncBarrier::wait(bDstE, ph ^ 1u);
      mutlass::arch::AsyncBarrier::wait(bDsE, ph ^ 1u);
      mutlass::arch::AsyncTransactionBarrier::wait(kBarDobFull, ph_1s);

      mute::gemm(mma_dv, tVrPt, tVrdOb, acc_dv);
      bsa_mp31::warpsquad_commit_batch();

      float4 const ds0_lo =
          b4_mul_vv(p0_lo,
                    b4_fma_svv(sc,
                               make_float4(dp_mn(_0{}, _0{}), dp_mn(_0{}, _1{}), dp_mn(_0{}, _2{}), dp_mn(_0{}, _3{})),
                               make_float4(-del0, -del0, -del0, -del0)));
      float4 const ds0_hi =
          b4_mul_vv(p0_hi,
                    b4_fma_svv(sc,
                               make_float4(dp_mn(_0{}, _4{}), dp_mn(_0{}, _5{}), dp_mn(_0{}, _6{}), dp_mn(_0{}, _7{})),
                               make_float4(-del0, -del0, -del0, -del0)));
      float4 const ds1_lo =
          b4_mul_vv(p1_lo,
                    b4_fma_svv(sc,
                               make_float4(dp_mn(_1{}, _0{}), dp_mn(_1{}, _1{}), dp_mn(_1{}, _2{}), dp_mn(_1{}, _3{})),
                               make_float4(-del1, -del1, -del1, -del1)));
      float4 const ds1_hi =
          b4_mul_vv(p1_hi,
                    b4_fma_svv(sc,
                               make_float4(dp_mn(_1{}, _4{}), dp_mn(_1{}, _5{}), dp_mn(_1{}, _6{}), dp_mn(_1{}, _7{})),
                               make_float4(-del1, -del1, -del1, -del1)));

      uint4 const pk0 = pack8_direct_u4<Element>(ds0_lo, ds0_hi);
      uint4 const pk1 = pack8_direct_u4<Element>(ds1_lo, ds1_hi);

      uint4* const dst_p0 = (S == 0) ? dst0_p0 : dst1_p0;
      uint4* const dst_p1 = (S == 0) ? dst0_p1 : dst1_p1;
      uint4* const ds_p0  = (S == 0) ? ds0_p0 : ds1_p0;
      uint4* const ds_p1  = (S == 0) ? ds0_p1 : ds1_p1;

      *dst_p0 = pk0;
      *dst_p1 = pk1;
      *ds_p0  = pk0;
      *ds_p1  = pk1;
      __threadfence_block();
      mutlass::arch::AsyncBarrier::arrive(bDstF);
      mutlass::arch::AsyncBarrier::arrive(bDsF);

      bsa_mp31::warpsquad_wait<0>();
      mutlass::arch::AsyncBarrier::arrive(kBarPtEmpty);
      mutlass::arch::AsyncBarrier::arrive(kBarDobEmpty);
    };

    uint32_t      ph = 0u;
    int32_t const n2 = n_steps >> 1;
    MUTLASS_PRAGMA_NO_UNROLL
    for (int32_t s2 = 0; s2 < n2; ++s2) {
      c0_step(params.k2q_indices[q0 + s2 * 2 + 0], _0{}, ph);
      c0_step(params.k2q_indices[q0 + s2 * 2 + 1], _1{}, ph);
      ph ^= 1u;
    }
    if (n_steps & 1) {
      c0_step(params.k2q_indices[q1 - 1], _0{}, ph);
    }

    // Epilogue: store dV
    Tensor        dv_mn       = make_tensor(acc_dv.data(), layout_acc_mn(mma_dv, acc_dv.layout()));
    int32_t const d_half_base = ws_id * 64 + k_lane;
    if (slot < 0) {
      int64_t const bh_base = int64_t(bh_q) * params.S_kv * 128;
      MUTLASS_PRAGMA_UNROLL
      for (int i = 0; i < 4; ++i) {
        int32_t const loc_r = i * 16 + r_in16;
        int32_t const row   = k_tok0 + loc_r;
        if (row < params.S_kv) {
          uint32_t const kw   = (loc_r < 32) ? kv_lo : kv_hi;
          float const    z    = (((kw >> (loc_r & 31)) & 1u) != 0u) ? 1.0f : 0.0f;
          int64_t const  roff = bh_base + int64_t(row) * 128 + d_half_base;
          MUTLASS_PRAGMA_UNROLL
          for (int j = 0; j < 8; ++j) {
            params.ptr_dv[roff + j * 8] = f32_to_elem<Element>(dv_mn(i, j) * z);
          }
        }
      }
    } else {
      float* const dst_p = params.ptr_part_dv + int64_t(slot) * (64 * 128);
      MUTLASS_PRAGMA_UNROLL
      for (int i = 0; i < 4; ++i) {
        int32_t const  loc_r = i * 16 + r_in16;
        uint32_t const kw    = (loc_r < 32) ? kv_lo : kv_hi;
        float const    z     = (((kw >> (loc_r & 31)) & 1u) != 0u) ? 1.0f : 0.0f;
        float* const   rptr  = dst_p + loc_r * 128 + d_half_base;
        MUTLASS_PRAGMA_UNROLL
        for (int j = 0; j < 8; ++j) {
          __stcs(rptr + j * 8, dv_mn(i, j) * z);
        }
      }
    }
    return;
  }

  // ===========================================================================
  // ROLE 2: CONSUMER GROUP C1 (tid 256..511, 2 WS): dK, dQ, dQ atomicAdd
  // ===========================================================================
  {
    int32_t const              c1_tid = tid - 256;
    typename T::TiledMma_dV_dK mma_dk;
    typename T::TiledMma_dQ    mma_dq;
    auto                       thr_dk = mma_dk.get_thread_slice(lane128);
    auto                       thr_dq = mma_dq.get_thread_slice(c1_tid);

    Tensor         tKrdSt   = thr_dk.partition_fragment_A(sdSt);
    Element* const qb_ptr   = (ws_id == 0) ? smem.smem_qb_lo.data() : smem.smem_qb_hi.data();
    Tensor         sQb_mine = make_tensor(make_smem_ptr(qb_ptr), typename T::SmemLayoutQbH{});
    Tensor         tKrQb    = thr_dk.partition_fragment_B(sQb_mine);
    Tensor         tQrdS    = thr_dq.partition_fragment_A(sdS);
    Tensor         tQrK32   = thr_dq.partition_fragment_B(sK_32);

    Tensor acc_dk = partition_fragment_C(mma_dk, Shape<_64, _64>{});
    clear(acc_dk);
    Tensor acc_dq = partition_fragment_C(mma_dq, Shape<_64, _128>{});
    Tensor dq_mn  = make_tensor(acc_dq.data(), layout_acc_mn(mma_dq, acc_dq.layout()));

    mutlass::arch::AsyncTransactionBarrier::wait(kBarK32Full, 0u);

    int64_t const      dq_bh_base = int64_t(bh_q) * params.S_q * 128;
    float const* const lse_bh     = params.ptr_lse_log2_m + int64_t(bh_q) * params.S_q;

    auto flush_dq = [&](int32_t qb_f) {
      int32_t const q_tok0 = qb_f * 64;
      int32_t const qt0    = q_tok0 + q_r0;
      int32_t const qt1    = q_tok0 + q_r1;
#if BWD5WS_SKIP_INV_ATOMIC
      bool const ok0 = (qt0 < params.S_q) && (lse_bh[qt0] < 1e29f);
      bool const ok1 = (qt1 < params.S_q) && (lse_bh[qt1] < 1e29f);
#else
      bool const ok0 = (qt0 < params.S_q);
      bool const ok1 = (qt1 < params.S_q);
#endif
      if constexpr (UseBf2Atomic) {
        int64_t const row_bh = int64_t(bh_q) * params.S_q;
        if (ok0) {
          float* dst0 = params.ptr_dq_acc + (row_bh + qt0) * 64 + k_lane;
          MUTLASS_PRAGMA_UNROLL
          for (int m = 0; m < 8; ++m) {
            __mt_bfloat162 b2 = __floats2bfloat162_rn(dq_mn(_0{}, 2 * m), dq_mn(_0{}, 2 * m + 1));
            float          pf;
            __builtin_memcpy(&pf, &b2, 4);
            __musa_atomic_add_bf32(dst0 + m * 8, pf);
          }
        }
        if (ok1) {
          float* dst1 = params.ptr_dq_acc + (row_bh + qt1) * 64 + k_lane;
          MUTLASS_PRAGMA_UNROLL
          for (int m = 0; m < 8; ++m) {
            __mt_bfloat162 b2 = __floats2bfloat162_rn(dq_mn(_1{}, 2 * m), dq_mn(_1{}, 2 * m + 1));
            float          pf;
            __builtin_memcpy(&pf, &b2, 4);
            __musa_atomic_add_bf32(dst1 + m * 8, pf);
          }
        }
      } else {
        if (ok0) {
          float* dst0 = params.ptr_dq_acc + dq_bh_base + int64_t(qt0) * 128 + k_lane;
          MUTLASS_PRAGMA_UNROLL
          for (int j = 0; j < 16; ++j) {
            atomicAdd(dst0 + j * 8, dq_mn(_0{}, j));
          }
        }
        if (ok1) {
          float* dst1 = params.ptr_dq_acc + dq_bh_base + int64_t(qt1) * 128 + k_lane;
          MUTLASS_PRAGMA_UNROLL
          for (int j = 0; j < 16; ++j) {
            atomicAdd(dst1 + j * 8, dq_mn(_1{}, j));
          }
        }
      }
    };

#if BWD5WS_PIPE_C1
    // Software-pipelined C1: dK[p] runs in parallel with dQ[p-1] atomicAdds!
    // Prologue: step 0
    int32_t prev_qb = params.k2q_indices[q0];
    {
      mutlass::arch::AsyncTransactionBarrier::wait(kBarQbFull0, 0u);
      mutlass::arch::AsyncBarrier::wait(kBarDstFull0, 0u);
      mute::gemm(mma_dk, tKrdSt(_, _, _, _0{}), tKrQb(_, _, _, _0{}), acc_dk);
      bsa_mp31::warpsquad_commit_batch();

      mutlass::arch::AsyncBarrier::wait(kBarDsFull0, 0u);
      mma_dq.accumulate_ = MP31::SQMMA::ScaleOut::Zero;
      mute::gemm(mma_dq, tQrdS(_, _, _, _0{}), tQrK32, acc_dq);
      bsa_mp31::warpsquad_commit_batch();

      bsa_mp31::warpsquad_wait<1>();
      mutlass::arch::AsyncBarrier::arrive(kBarQbEmpty0);
      mutlass::arch::AsyncBarrier::arrive(kBarDstEmpty0);
      bsa_mp31::warpsquad_wait<0>();
      mutlass::arch::AsyncBarrier::arrive(kBarDsEmpty0);
    }
    auto c1_pipe_step = [&](int32_t qb, auto st_c, uint32_t ph) {
      constexpr int      S     = decltype(st_c)::value;
      constexpr uint32_t bQbF  = (S == 0 ? kBarQbFull0 : kBarQbFull1);
      constexpr uint32_t bQbE  = (S == 0 ? kBarQbEmpty0 : kBarQbEmpty1);
      constexpr uint32_t bDstF = (S == 0 ? kBarDstFull0 : kBarDstFull1);
      constexpr uint32_t bDstE = (S == 0 ? kBarDstEmpty0 : kBarDstEmpty1);
      constexpr uint32_t bDsF  = (S == 0 ? kBarDsFull0 : kBarDsFull1);
      constexpr uint32_t bDsE  = (S == 0 ? kBarDsEmpty0 : kBarDsEmpty1);

      mutlass::arch::AsyncTransactionBarrier::wait(bQbF, ph);
      mutlass::arch::AsyncBarrier::wait(bDstF, ph);
      mute::gemm(mma_dk, tKrdSt(_, _, _, st_c), tKrQb(_, _, _, st_c), acc_dk);
      bsa_mp31::warpsquad_commit_batch();

      // Overlap previous step's dQ atomicAdds with current step's dK SQMMA!
      flush_dq(prev_qb);
      prev_qb = qb;

      bsa_mp31::warpsquad_wait<0>();
      mutlass::arch::AsyncBarrier::arrive(bQbE);
      mutlass::arch::AsyncBarrier::arrive(bDstE);

      mutlass::arch::AsyncBarrier::wait(bDsF, ph);
      mma_dq.accumulate_ = MP31::SQMMA::ScaleOut::Zero;
      mute::gemm(mma_dq, tQrdS(_, _, _, st_c), tQrK32, acc_dq);
      bsa_mp31::warpsquad_commit_batch();
      bsa_mp31::warpsquad_wait<0>();
      mutlass::arch::AsyncBarrier::arrive(bDsE);
    };
    if (n_steps > 1) {
      // Step 1 (stage 1, ph 0)
      c1_pipe_step(params.k2q_indices[q0 + 1], _1{}, 0u);
      uint32_t      ph  = 1u;
      int32_t const rem = n_steps - 2;
      int32_t const n2  = rem >> 1;
      MUTLASS_PRAGMA_NO_UNROLL
      for (int32_t s2 = 0; s2 < n2; ++s2) {
        c1_pipe_step(params.k2q_indices[q0 + 2 + s2 * 2 + 0], _0{}, ph);
        c1_pipe_step(params.k2q_indices[q0 + 2 + s2 * 2 + 1], _1{}, ph);
        ph ^= 1u;
      }
      if (rem & 1) {
        c1_pipe_step(params.k2q_indices[q1 - 1], _0{}, ph);
      }
    }
    flush_dq(prev_qb);
#else
    auto c1_step = [&](int32_t qb, auto st_c, uint32_t ph) {
      constexpr int      S     = decltype(st_c)::value;
      constexpr uint32_t bQbF  = (S == 0 ? kBarQbFull0 : kBarQbFull1);
      constexpr uint32_t bQbE  = (S == 0 ? kBarQbEmpty0 : kBarQbEmpty1);
      constexpr uint32_t bDstF = (S == 0 ? kBarDstFull0 : kBarDstFull1);
      constexpr uint32_t bDstE = (S == 0 ? kBarDstEmpty0 : kBarDstEmpty1);
      constexpr uint32_t bDsF  = (S == 0 ? kBarDsFull0 : kBarDsFull1);
      constexpr uint32_t bDsE  = (S == 0 ? kBarDsEmpty0 : kBarDsEmpty1);

      mutlass::arch::AsyncTransactionBarrier::wait(bQbF, ph);
      mutlass::arch::AsyncBarrier::wait(bDstF, ph);
      mute::gemm(mma_dk, tKrdSt(_, _, _, st_c), tKrQb(_, _, _, st_c), acc_dk);
      bsa_mp31::warpsquad_commit_batch();

      mutlass::arch::AsyncBarrier::wait(bDsF, ph);
      mma_dq.accumulate_ = MP31::SQMMA::ScaleOut::Zero;
      mute::gemm(mma_dq, tQrdS(_, _, _, st_c), tQrK32, acc_dq);
      bsa_mp31::warpsquad_commit_batch();

      bsa_mp31::warpsquad_wait<1>();
      mutlass::arch::AsyncBarrier::arrive(bQbE);
      mutlass::arch::AsyncBarrier::arrive(bDstE);

      bsa_mp31::warpsquad_wait<0>();
      mutlass::arch::AsyncBarrier::arrive(bDsE);

      flush_dq(qb);
    };

    uint32_t      ph = 0u;
    int32_t const n2 = n_steps >> 1;
    MUTLASS_PRAGMA_NO_UNROLL
    for (int32_t s2 = 0; s2 < n2; ++s2) {
      c1_step(params.k2q_indices[q0 + s2 * 2 + 0], _0{}, ph);
      c1_step(params.k2q_indices[q0 + s2 * 2 + 1], _1{}, ph);
      ph ^= 1u;
    }
    if (n_steps & 1) {
      c1_step(params.k2q_indices[q1 - 1], _0{}, ph);
    }
#endif

    // Epilogue: store dK
    uint32_t kv_lo = 0xffffffffu, kv_hi = 0xffffffffu;
    if (params.kv_valid_bits != nullptr) {
      int64_t off = (int64_t(b) * params.num_kv_sub64 + kb) * 2;
      kv_lo       = params.kv_valid_bits[off];
      kv_hi       = params.kv_valid_bits[off + 1];
    }
    if (k_tok0 + 64 > params.S_kv) {
      int rem = params.S_kv - k_tok0;
      if (rem <= 0) {
        kv_lo = 0u;
        kv_hi = 0u;
      } else if (rem < 32) {
        kv_lo &= ((1u << rem) - 1u);
        kv_hi = 0u;
      } else if (rem < 64) {
        kv_hi &= ((1u << (rem - 32)) - 1u);
      }
    }

    Tensor        dk_mn       = make_tensor(acc_dk.data(), layout_acc_mn(mma_dk, acc_dk.layout()));
    int32_t const d_half_base = ws_id * 64 + k_lane;
    if (slot < 0) {
      int64_t const bh_base = int64_t(bh_q) * params.S_kv * 128;
      MUTLASS_PRAGMA_UNROLL
      for (int i = 0; i < 4; ++i) {
        int32_t const loc_r = i * 16 + r_in16;
        int32_t const row   = k_tok0 + loc_r;
        if (row < params.S_kv) {
          uint32_t const kw   = (loc_r < 32) ? kv_lo : kv_hi;
          float const    z    = (((kw >> (loc_r & 31)) & 1u) != 0u) ? 1.0f : 0.0f;
          int64_t const  roff = bh_base + int64_t(row) * 128 + d_half_base;
          MUTLASS_PRAGMA_UNROLL
          for (int j = 0; j < 8; ++j) {
            params.ptr_dk[roff + j * 8] = f32_to_elem<Element>(dk_mn(i, j) * z);
          }
        }
      }
    } else {
      float* const dst_p = params.ptr_part_dk + int64_t(slot) * (64 * 128);
      MUTLASS_PRAGMA_UNROLL
      for (int i = 0; i < 4; ++i) {
        int32_t const  loc_r = i * 16 + r_in16;
        uint32_t const kw    = (loc_r < 32) ? kv_lo : kv_hi;
        float const    z     = (((kw >> (loc_r & 31)) & 1u) != 0u) ? 1.0f : 0.0f;
        float* const   rptr  = dst_p + loc_r * 128 + d_half_base;
        MUTLASS_PRAGMA_UNROLL
        for (int j = 0; j < 8; ++j) {
          __stcs(rptr + j * 8, dk_mn(i, j) * z);
        }
      }
    }
  }
}

}  // namespace bwd_5ws

#include "bsa_bwd_128x64.muh"
#include "bsa_bwd_128x64_qouter.muh"

namespace bwd_5ws {

// =============================================================================
// Host Launcher
// =============================================================================
static bool env_dq_fp32_enabled() {
  static bool const v = []() {
    const char* s = std::getenv("BSA_MP31_BWD_DQ_FP32");
    return (s != nullptr && s[0] == '1');
  }();
  return v;
}

static bool env_force_sub64_enabled() {
  static bool const v = []() {
    const char* s = std::getenv("BSA_MP31_BWD_FORCE_SUB64");
    return (s != nullptr && s[0] == '1');
  }();
  return v;
}

template <class Element, bool IsCausal, bool UseBf2Atomic>
static musaError_t launch_5ws_main_kernel(int32_t grid_nt, Bwd5WsParams<Element> const& params, musaStream_t stream) {
  constexpr int kSmemBytes   = 188 * 1024;
  static bool   attr_set[16] = {};
  int           dev          = 0;
  musaGetDevice(&dev);
  int const d_idx = (dev >= 0 && dev < 16) ? dev : 0;
  if (!attr_set[d_idx]) {
    musaFuncSetAttribute(reinterpret_cast<const void*>(bwd_5ws_kernel<Element, IsCausal, UseBf2Atomic>),
                         musaFuncAttributeMaxDynamicSharedMemorySize,
                         kSmemBytes);
    attr_set[d_idx] = true;
  }
  bwd_5ws_kernel<Element, IsCausal, UseBf2Atomic><<<grid_nt, 640, kSmemBytes, stream>>>(params);
  return musaGetLastError();
}

template <class Element>
static int launch_bsa_bwd_5ws_typed(const void*  q,
                                    const void*  k,
                                    const void*  v,
                                    const void*  out,
                                    const void*  dout,
                                    const float* lse,
                                    const float* /*delta_unused*/,
                                    void*          dq,
                                    void*          dk,
                                    void*          dv,
                                    float*         dq_accum_fp32,
                                    const int32_t* q2k_indices,
                                    const int32_t* q2k_indptr,
                                    const int32_t* q2k_num,
                                    int32_t        q2k_max_sel,
                                    const int32_t* k2q_indices,
                                    const int32_t* k2q_indptr,
                                    const int32_t* k2q_num,
                                    int32_t        k2q_max_sel,
                                    const int32_t* /*kv_work_order*/,
                                    const int32_t*  q_work_order,
                                    const uint32_t* q_valid_bits,
                                    const uint32_t* kv_valid_bits,
                                    int32_t         B,
                                    int32_t         H_q,
                                    int32_t         H_kv,
                                    int32_t         S_q,
                                    int32_t         S_kv,
                                    int32_t         block_m,
                                    int32_t         block_n,
                                    float           softmax_scale,
                                    int32_t         causal,
                                    musaStream_t    stream) {
  using T = Bwd5WsTypes<Element>;

  if ((block_m != 64 && block_m != 128) || (block_n != 64 && block_n != 128) || (block_m == 64 && block_n == 128)) {
    return -3;
  }

  int32_t const BH_q           = B * H_q;
  int32_t const BH_kv          = B * H_kv;
  int32_t const gqa_ratio      = H_q / H_kv;
  int32_t const N_q_64         = (S_q + 63) / 64;
  int32_t const N_kv_64        = (S_kv + 63) / 64;
  int32_t const N_q_blk        = (S_q + block_m - 1) / block_m;
  int32_t const N_kv_blk       = (S_kv + block_n - 1) / block_n;
  int32_t const total_cols     = BH_q * N_kv_64;
  bool const    use_native_128 = (block_m == 128) && !env_force_sub64_enabled();
  int32_t const N_q_eff        = use_native_128 ? N_q_blk : N_q_64;
  int32_t const ch             = use_native_128 ? BWD128_SPLIT_CH : 64;
  int32_t const th             = use_native_128 ? BWD128_SPLIT_TH : 64;
  int32_t const sched_mode     = use_native_128 ? BWD128_SCHED_MODE : 1;

  bool const use_internal_dq = (dq_accum_fp32 == nullptr);
  bool const use_bf2 = std::is_same_v<Element, mutlass::bfloat16_t> && use_internal_dq && !env_dq_fp32_enabled();

  auto&                       sc = get_scratch();
  std::lock_guard<std::mutex> lk(sc.mu);

  // ===========================================================================
  // FAST PATH: Native Q-Outer 7-WS (BQ=128, BKV=64/128) — ZERO k2q/split-KV/CPU-sync!
  // ===========================================================================
  if (use_native_128 && q2k_indices != nullptr && use_internal_dq) {
    size_t const need_qtok = size_t(BH_q) * size_t(S_q);
    size_t const need_dkv  = use_bf2 ? (size_t(BH_kv) * size_t(N_kv_64) * 4096) : (size_t(BH_kv) * size_t(S_kv) * 128);
    if (!sc.ensure_dkv_qouter(need_qtok, need_dkv, stream)) return -1;

    // 1. Fused Preprocess (delta_scaled + lse_log2_masked)
    {
      dim3 grid((S_q + 15) / 16, BH_q);
      preprocess_delta_lse_kernel<Element><<<grid, 256, 0, stream>>>(static_cast<Element const*>(out),
                                                                     static_cast<Element const*>(dout),
                                                                     lse,
                                                                     nullptr,
                                                                     q_valid_bits,
                                                                     sc.delta_s,
                                                                     sc.lse_log2_m,
                                                                     H_q,
                                                                     S_q,
                                                                     N_q_64,
                                                                     softmax_scale);
    }

    // 2. Build TME descriptors & launch 896-thread Q-Outer 7-WS kernel (ZERO CPU sync!)
    int32_t const total_q_tiles = BH_q * N_q_blk;
    if (total_q_tiles > 0) {
      using TQ       = BwdQ128Types<Element>;
      auto make_3d_k = [&](Element const* ptr, int32_t S, int32_t BH) {
        return make_tensor(
            make_gmem_ptr(ptr), make_shape(S, 128, BH), make_stride(int64_t(128), _1{}, int64_t(S) * 128));
      };
      auto make_3d_m = [&](Element const* ptr, int32_t S, int32_t BH) {
        return make_tensor(
            make_gmem_ptr(ptr), make_shape(128, S, BH), make_stride(_1{}, int64_t(128), int64_t(S) * 128));
      };
      int32_t const safe_S_kv = (S_kv > 0) ? S_kv : 1;
      auto          mK_4d     = make_tensor(
          make_gmem_ptr(static_cast<Element const*>(k)),
          make_shape(safe_S_kv, 128, H_kv, B),
          make_stride(int64_t(128), _1{}, int64_t(safe_S_kv) * 128, int64_t(H_kv) * int64_t(safe_S_kv) * 128));
      auto mV_4d = make_tensor(
          make_gmem_ptr(static_cast<Element const*>(v)),
          make_shape(safe_S_kv, 128, H_kv, B),
          make_stride(int64_t(128), _1{}, int64_t(safe_S_kv) * 128, int64_t(H_kv) * int64_t(safe_S_kv) * 128));

      auto tQ_k  = make_3d_k(static_cast<Element const*>(q), S_q, BH_q);
      auto tdO_k = make_3d_k(static_cast<Element const*>(dout), S_q, BH_q);
      auto tQ_m  = make_3d_m(static_cast<Element const*>(q), S_q, BH_q);
      auto tdO_m = make_3d_m(static_cast<Element const*>(dout), S_q, BH_q);
      auto tK_m  = make_3d_m(static_cast<Element const*>(k), S_kv, BH_kv);

      BwdQ128Params<Element> params_q{make_tme_copy<TME::CacheHint::BWDQ128_HINT_Q, TME::CacheHint::BWDQ128_HINT_Q>(
                                          MP31_TME_LOAD{}, tQ_k, typename TQ::SmemLayoutQa{}, Shape<_128, _128>{}),
                                      make_tme_copy<TME::CacheHint::BWDQ128_HINT_Q, TME::CacheHint::BWDQ128_HINT_Q>(
                                          MP31_TME_LOAD{}, tdO_k, typename TQ::SmemLayoutQa{}, Shape<_128, _128>{}),
                                      make_tme_copy<TME::CacheHint::BWDQ128_HINT_Q, TME::CacheHint::BWDQ128_HINT_Q>(
                                          MP31_TME_LOAD{}, tQ_m, typename TQ::SmemLayoutQb{}, Shape<_128, _128>{}),
                                      make_tme_copy<TME::CacheHint::BWDQ128_HINT_Q, TME::CacheHint::BWDQ128_HINT_Q>(
                                          MP31_TME_LOAD{}, tdO_m, typename TQ::SmemLayoutQb{}, Shape<_128, _128>{}),
                                      TQ::TmePermBuilderK::make_tme_copy(mK_4d),
                                      TQ::TmePermBuilderV::make_tme_copy(mV_4d),
                                      make_tme_copy<TME::CacheHint::BWDQ128_HINT_K, TME::CacheHint::BWDQ128_HINT_K>(
                                          MP31_TME_LOAD{}, tK_m, typename TQ::SmemAtomDK{}),
                                      make_shape(S_q, 128, BH_q),
                                      make_shape(128, S_q, BH_q),
                                      make_shape(128, S_kv, BH_kv),
                                      TQ::TmePermBuilderK::get_permuted_shape(mK_4d),
                                      sc.lse_log2_m,
                                      sc.delta_s,
                                      static_cast<Element*>(dq),
                                      sc.dk_acc,
                                      sc.dv_acc,
                                      q2k_indices,
                                      q2k_indptr,
                                      q2k_num,
                                      q_work_order,
                                      kv_valid_bits,
                                      B,
                                      H_q,
                                      H_kv,
                                      gqa_ratio,
                                      S_q,
                                      S_kv,
                                      N_q_blk,
                                      N_kv_blk,
                                      N_kv_64,
                                      q2k_max_sel,
                                      block_n / 64,
                                      softmax_scale,
                                      softmax_scale * 1.4426950408889634074f};

      musaError_t err;
      if constexpr (std::is_same_v<Element, mutlass::bfloat16_t>) {
        if (use_bf2) {
          err = causal ? launch_qouter_128x64_kernel<Element, true, true>(total_q_tiles, params_q, stream)
                       : launch_qouter_128x64_kernel<Element, false, true>(total_q_tiles, params_q, stream);
        } else {
          err = causal ? launch_qouter_128x64_kernel<Element, true, false>(total_q_tiles, params_q, stream)
                       : launch_qouter_128x64_kernel<Element, false, false>(total_q_tiles, params_q, stream);
        }
      } else {
        err = causal ? launch_qouter_128x64_kernel<Element, true, false>(total_q_tiles, params_q, stream)
                     : launch_qouter_128x64_kernel<Element, false, false>(total_q_tiles, params_q, stream);
      }
      if (err != musaSuccess) return int(err);
    }

    // 3. Fused 128B-Coalesced Finalize dK & dV + Dual-Buffer Streaming Zero
    if (use_bf2) {
      dim3 const grid_r(N_kv_64 * 2, BH_kv);
      finalize_dkv_bf2_coalesced_kernel<Element><<<grid_r, 256, 0, stream>>>(sc.dk_acc,
                                                                             sc.dv_acc,
                                                                             static_cast<Element*>(dk),
                                                                             static_cast<Element*>(dv),
                                                                             kv_valid_bits,
                                                                             H_kv,
                                                                             S_kv,
                                                                             N_kv_64);
      int64_t const total_u4 = int64_t(BH_kv) * int64_t(N_kv_64) * 1024;
      int const     grid_z   = int((total_u4 + 255) / 256);
      zero_dkv_acc_u4_kernel<<<grid_z, 256, 0, stream>>>(
          reinterpret_cast<uint4*>(sc.dk_acc), reinterpret_cast<uint4*>(sc.dv_acc), total_u4);
    } else {
      int64_t const total_vec8 = int64_t(BH_kv) * S_kv * 16;
      int const     grid_f     = int((total_vec8 + 255) / 256);
      finalize_dq_kernel<Element, false><<<grid_f, 256, 0, stream>>>(sc.dk_acc, static_cast<Element*>(dk), total_vec8);
      finalize_dq_kernel<Element, false><<<grid_f, 256, 0, stream>>>(sc.dv_acc, static_cast<Element*>(dv), total_vec8);
      int64_t const total_u4 = total_vec8 * 2;
      int const     grid_z   = int((total_u4 + 255) / 256);
      zero_dq_acc_u4_kernel<<<grid_z, 256, 0, stream>>>(reinterpret_cast<uint4*>(sc.dk_acc), total_u4);
      zero_dq_acc_u4_kernel<<<grid_z, 256, 0, stream>>>(reinterpret_cast<uint4*>(sc.dv_acc), total_u4);
    }
    return int(musaGetLastError());
  }

  size_t const need_qtok  = size_t(BH_q) * size_t(S_q);
  size_t const need_dq    = use_internal_dq ? (size_t(BH_q) * size_t(S_q) * (use_bf2 ? 64 : 128)) : 0;
  size_t const init_tasks = std::max(size_t(total_cols) * 4, size_t(8192));
  size_t const init_parts = std::max(size_t(total_cols) * 2 + 4096, size_t(8192));
  if (!sc.ensure_base(need_qtok, need_dq, size_t(BH_q), size_t(total_cols), init_tasks, init_parts, stream)) {
    return -1;
  }

  // 0. Expand k2q -> target CSR on GPU only when needed:
  //    - (64, 64) CSR: zero expansion!
  //    - (128, 64) CSR (native_128): zero expansion!
  //    - (128, 128) (native_128): only 2x KV split (sub_m=1, sub_n=2)!
  //    - dense k2q_indptr == nullptr: compact into target CSR!
  int32_t const* eff_k2q_indices = k2q_indices;
  int32_t const* eff_k2q_indptr  = k2q_indptr;
  int32_t const  sub_m           = use_native_128 ? 1 : (block_m / 64);
  int32_t const  sub_n           = block_n / 64;
  if (sub_m != 1 || sub_n != 1 || k2q_indptr == nullptr) {
    if (!sc.ensure_sub64_cols(size_t(total_cols))) return -1;
    expand_k2q_count_sub64_kernel<<<(total_cols + 255) / 256, 256, 0, stream>>>(k2q_indices,
                                                                                k2q_indptr,
                                                                                k2q_num,
                                                                                k2q_max_sel,
                                                                                sc.sub64_cnt,
                                                                                BH_q,
                                                                                N_q_blk,
                                                                                N_kv_blk,
                                                                                N_q_eff,
                                                                                N_kv_64,
                                                                                sub_m,
                                                                                sub_n);
    int32_t const nblk = (total_cols + 511) / 512;
    if (nblk <= 1) {
      sub64_scan_block_kernel<<<1, 256, 0, stream>>>(sc.sub64_cnt, sc.sub64_indptr, nullptr, total_cols);
    } else {
      int32_t* bsums = sc.sub64_scan;
      int32_t* boffs = sc.sub64_scan + nblk;
      sub64_scan_block_kernel<<<nblk, 256, 0, stream>>>(sc.sub64_cnt, sc.sub64_indptr, bsums, total_cols);
      sub64_scan_block_kernel<<<1, 256, 0, stream>>>(bsums, boffs, nullptr, nblk);
      sub64_scan_add_kernel<<<nblk, 256, 0, stream>>>(sc.sub64_indptr, boffs, total_cols);
    }
    int32_t h_nnz64 = 0;
    musaMemcpyAsync(&h_nnz64, sc.sub64_indptr + total_cols, sizeof(int32_t), musaMemcpyDeviceToHost, stream);
    musaStreamSynchronize(stream);
    if (!sc.ensure_sub64_idx(size_t(std::max(1, h_nnz64)))) return -1;
    if (h_nnz64 > 0) {
      expand_k2q_fill_sub64_kernel<<<(total_cols + 255) / 256, 256, 0, stream>>>(k2q_indices,
                                                                                 k2q_indptr,
                                                                                 k2q_num,
                                                                                 k2q_max_sel,
                                                                                 sc.sub64_indptr,
                                                                                 sc.sub64_idx,
                                                                                 BH_q,
                                                                                 N_q_blk,
                                                                                 N_kv_blk,
                                                                                 N_q_eff,
                                                                                 N_kv_64,
                                                                                 sub_m,
                                                                                 sub_n);
    }
    eff_k2q_indptr  = sc.sub64_indptr;
    eff_k2q_indices = sc.sub64_idx;
  }

  Element* dk_work = static_cast<Element*>(dk);
  Element* dv_work = static_cast<Element*>(dv);
  if (gqa_ratio > 1) {
    size_t const gqa_bytes = size_t(BH_q) * size_t(S_kv) * 128 * sizeof(Element);
    if (!sc.ensure_gqa(gqa_bytes)) return -1;
    dk_work = static_cast<Element*>(sc.gqa_dk);
    dv_work = static_cast<Element*>(sc.gqa_dv);
  }

  float* const dq_acc_ptr = use_internal_dq ? sc.dq_acc : dq_accum_fp32;

  // 1. Task Builder Pass 1 + Prefix + Async D2H Counter Read + Early Event
  build_qband_tasks_pass1_kernel<<<BH_q, 256, 0, stream>>>(eff_k2q_indices,
                                                           eff_k2q_indptr,
                                                           sc.head_nt,
                                                           sc.head_ns,
                                                           sc.head_nc,
                                                           sc.head_bkt,
                                                           N_q_eff,
                                                           N_kv_64,
                                                           th,
                                                           ch,
                                                           sched_mode);
  prefix_heads_kernel<<<1, 256, 0, stream>>>(
      sc.head_nt, sc.head_ns, sc.head_nc, sc.head_t_off, sc.head_s_off, sc.head_c_off, sc.counters, BH_q);
  musaMemcpyAsync(sc.h_counters, sc.counters, 4 * sizeof(int32_t), musaMemcpyDeviceToHost, stream);
  musaEventRecord(sc.ev_cnt, stream);

  // 2. Overlap Fused Preprocess (delta_scaled + lse_log2_masked) behind ev_cnt sync!
  {
    dim3 grid((S_q + 15) / 16, BH_q);
    preprocess_delta_lse_kernel<Element><<<grid, 256, 0, stream>>>(static_cast<Element const*>(out),
                                                                   static_cast<Element const*>(dout),
                                                                   lse,
                                                                   nullptr,
                                                                   q_valid_bits,
                                                                   sc.delta_s,
                                                                   sc.lse_log2_m,
                                                                   H_q,
                                                                   S_q,
                                                                   N_q_64,
                                                                   softmax_scale);
  }
  if (!use_internal_dq) {
    musaMemsetAsync(dq_acc_ptr, 0, size_t(BH_q) * size_t(S_q) * 128 * sizeof(float), stream);
  }

  musaEventSynchronize(sc.ev_cnt);
  int32_t const h_nt = sc.h_counters[0];
  int32_t const h_ns = sc.h_counters[1];
  int32_t const h_nc = sc.h_counters[3];
  if (!sc.ensure_tasks_parts(size_t(std::max(1, h_nt)), size_t(std::max(1, h_ns)))) {
    return -1;
  }

  // 1b. Task Builder Pass 2 (100% Parallel SMEM-Atomic Scatter)
  build_qband_tasks_pass2_atomic_kernel<<<BH_q, 256, 0, stream>>>(eff_k2q_indices,
                                                                  eff_k2q_indptr,
                                                                  sc.head_t_off,
                                                                  sc.head_s_off,
                                                                  sc.head_c_off,
                                                                  sc.head_bkt,
                                                                  sc.task_col,
                                                                  sc.task_q0,
                                                                  sc.task_q1,
                                                                  sc.task_slot,
                                                                  sc.col_sp_off,
                                                                  sc.col_sp_cnt,
                                                                  sc.compact_cols,
                                                                  N_q_eff,
                                                                  N_kv_64,
                                                                  th,
                                                                  ch,
                                                                  sched_mode);

  // 3. Build 3D TME Descriptors & Launch 640-Thread 5-WS Main Kernel
  if (h_nt > 0) {
    auto make_3d_k = [&](Element const* ptr, int32_t S, int32_t BH) {
      return make_tensor(make_gmem_ptr(ptr), make_shape(S, 128, BH), make_stride(int64_t(128), _1{}, int64_t(S) * 128));
    };
    auto make_3d_m = [&](Element const* ptr, int32_t S, int32_t BH) {
      return make_tensor(make_gmem_ptr(ptr), make_shape(128, S, BH), make_stride(_1{}, int64_t(128), int64_t(S) * 128));
    };

    auto tK_m  = make_3d_m(static_cast<Element const*>(k), S_kv, BH_kv);
    auto tQ_k  = make_3d_k(static_cast<Element const*>(q), S_q, BH_q);
    auto tQ_m  = make_3d_m(static_cast<Element const*>(q), S_q, BH_q);
    auto tdO_k = make_3d_k(static_cast<Element const*>(dout), S_q, BH_q);
    auto tdO_m = make_3d_m(static_cast<Element const*>(dout), S_q, BH_q);

    musaError_t err;
    if (use_native_128) {
      using T128 = Bwd128x64Types<Element>;
      Bwd128x64Params<Element> params128{
          make_tme_copy<TME::CacheHint::BWD128_HINT_K, TME::CacheHint::BWD128_HINT_K>(
              MP31_TME_LOAD{}, tK_m, typename T128::SmemAtomDK{}),
          make_tme_copy<TME::CacheHint::BWD128_HINT_QA, TME::CacheHint::BWD128_HINT_QA>(
              MP31_TME_LOAD{}, tQ_k, typename T128::SmemLayoutQa{}, Shape<_128, _128>{}),
          make_tme_copy<TME::CacheHint::BWD128_HINT_QB, TME::CacheHint::BWD128_HINT_QB>(
              MP31_TME_LOAD{}, tQ_m, typename T128::SmemAtomDK{}),
          make_tme_copy<TME::CacheHint::BWD128_HINT_DOA, TME::CacheHint::BWD128_HINT_DOA>(
              MP31_TME_LOAD{}, tdO_k, typename T128::SmemLayoutQa{}, Shape<_128, _128>{}),
          make_tme_copy<TME::CacheHint::BWD128_HINT_DOB, TME::CacheHint::BWD128_HINT_DOB>(
              MP31_TME_LOAD{}, tdO_m, typename T128::SmemAtomDK{}),
          make_shape(128, S_kv, BH_kv),
          make_shape(S_q, 128, BH_q),
          make_shape(128, S_q, BH_q),
          static_cast<Element const*>(k),
          static_cast<Element const*>(v),
          sc.lse_log2_m,
          sc.delta_s,
          dk_work,
          dv_work,
          sc.part_dk,
          sc.part_dv,
          dq_acc_ptr,
          eff_k2q_indices,
          sc.task_col,
          sc.task_q0,
          sc.task_q1,
          sc.task_slot,
          sc.counters,
          kv_valid_bits,
          B,
          H_q,
          H_kv,
          gqa_ratio,
          S_q,
          S_kv,
          N_q_eff,
          N_kv_64,
          N_kv_64,
          softmax_scale,
          softmax_scale * 1.4426950408889634074f};
      if constexpr (std::is_same_v<Element, mutlass::bfloat16_t>) {
        if (use_bf2) {
          err = causal ? launch_5ws_128x64_kernel<Element, true, true>(h_nt, params128, stream)
                       : launch_5ws_128x64_kernel<Element, false, true>(h_nt, params128, stream);
        } else {
          err = causal ? launch_5ws_128x64_kernel<Element, true, false>(h_nt, params128, stream)
                       : launch_5ws_128x64_kernel<Element, false, false>(h_nt, params128, stream);
        }
      } else {
        err = causal ? launch_5ws_128x64_kernel<Element, true, false>(h_nt, params128, stream)
                     : launch_5ws_128x64_kernel<Element, false, false>(h_nt, params128, stream);
      }
    } else {
      Bwd5WsParams<Element> params{make_tme_copy<TME::CacheHint::BWD5WS_HINT_K, TME::CacheHint::BWD5WS_HINT_K>(
                                       MP31_TME_LOAD{}, tK_m, typename T::SmemAtomDK{}),
                                   make_tme_copy<TME::CacheHint::BWD5WS_HINT_QA, TME::CacheHint::BWD5WS_HINT_QA>(
                                       MP31_TME_LOAD{}, tQ_k, typename T::SmemAtomKD{}),
                                   make_tme_copy<TME::CacheHint::BWD5WS_HINT_QB, TME::CacheHint::BWD5WS_HINT_QB>(
                                       MP31_TME_LOAD{}, tQ_m, typename T::SmemAtom64x64M{}),
                                   make_tme_copy<TME::CacheHint::BWD5WS_HINT_DOA, TME::CacheHint::BWD5WS_HINT_DOA>(
                                       MP31_TME_LOAD{}, tdO_k, typename T::SmemAtomKD{}),
                                   make_tme_copy<TME::CacheHint::BWD5WS_HINT_DOB, TME::CacheHint::BWD5WS_HINT_DOB>(
                                       MP31_TME_LOAD{}, tdO_m, typename T::SmemAtom64x64M{}),
                                   make_shape(128, S_kv, BH_kv),
                                   make_shape(S_q, 128, BH_q),
                                   make_shape(128, S_q, BH_q),
                                   static_cast<Element const*>(k),
                                   static_cast<Element const*>(v),
                                   sc.lse_log2_m,
                                   sc.delta_s,
                                   dk_work,
                                   dv_work,
                                   sc.part_dk,
                                   sc.part_dv,
                                   dq_acc_ptr,
                                   eff_k2q_indices,
                                   sc.task_col,
                                   sc.task_q0,
                                   sc.task_q1,
                                   sc.task_slot,
                                   sc.counters,
                                   kv_valid_bits,
                                   B,
                                   H_q,
                                   H_kv,
                                   gqa_ratio,
                                   S_q,
                                   S_kv,
                                   N_q_64,
                                   N_kv_64,
                                   N_kv_64,
                                   softmax_scale,
                                   softmax_scale * 1.4426950408889634074f};

      if constexpr (std::is_same_v<Element, mutlass::bfloat16_t>) {
        if (use_bf2) {
          err = causal ? launch_5ws_main_kernel<Element, true, true>(h_nt, params, stream)
                       : launch_5ws_main_kernel<Element, false, true>(h_nt, params, stream);
        } else {
          err = causal ? launch_5ws_main_kernel<Element, true, false>(h_nt, params, stream)
                       : launch_5ws_main_kernel<Element, false, false>(h_nt, params, stream);
        }
      } else {
        err = causal ? launch_5ws_main_kernel<Element, true, false>(h_nt, params, stream)
                     : launch_5ws_main_kernel<Element, false, false>(h_nt, params, stream);
      }
    }
    if (err != musaSuccess) return int(err);
  }

  // 4. Compact 1024-Thread Split-KV Reduction + Empty Column Zeroing
  if (h_nc > 0) {
    reduce_compact_cols_kernel<Element><<<h_nc, 1024, 0, stream>>>(
        sc.part_dk, sc.part_dv, sc.compact_cols, sc.col_sp_off, sc.col_sp_cnt, dk_work, dv_work, h_nc, N_kv_64, S_kv);
  }

  // 4b. GQA Reduction if H_q > H_kv
  if (gqa_ratio > 1) {
    int64_t const total_vec = int64_t(B) * H_kv * S_kv * 16;
    gqa_reduce_dkv_kernel<Element><<<int((total_vec + 255) / 256), 256, 0, stream>>>(
        dk_work, dv_work, static_cast<Element*>(dk), static_cast<Element*>(dv), B, H_kv, gqa_ratio, S_kv);
  }

  // 5. Split Streaming Finalize dQ + Zero Internal dQ Accumulator (1.45 TB/s peak HBM)
  if (use_bf2) {
    int64_t const total_rows = int64_t(BH_q) * S_q;
    finalize_dq_bf2_kernel<Element>
        <<<int((total_rows + 31) / 32), 256, 0, stream>>>(dq_acc_ptr, static_cast<Element*>(dq), total_rows);
    int64_t const total_u4 = int64_t(BH_q) * S_q * 16;
    zero_dq_acc_u4_kernel<<<int((total_u4 + 255) / 256), 256, 0, stream>>>(reinterpret_cast<uint4*>(dq_acc_ptr),
                                                                           total_u4);
  } else {
    int64_t const total_vec8 = int64_t(BH_q) * S_q * 16;
    finalize_dq_kernel<Element, false>
        <<<int((total_vec8 + 255) / 256), 256, 0, stream>>>(dq_acc_ptr, static_cast<Element*>(dq), total_vec8);
    if (use_internal_dq) {
      int64_t const total_u4 = total_vec8 * 2;
      zero_dq_acc_u4_kernel<<<int((total_u4 + 255) / 256), 256, 0, stream>>>(reinterpret_cast<uint4*>(dq_acc_ptr),
                                                                             total_u4);
    }
  }

  return int(musaGetLastError());
}

}  // namespace bwd_5ws

extern "C" int bsa_bwd_mp31_launch(const void*     q,
                                   const void*     k,
                                   const void*     v,
                                   const void*     out,
                                   const void*     dout,
                                   const float*    lse,
                                   const float*    delta,
                                   void*           dq,
                                   void*           dk,
                                   void*           dv,
                                   float*          dq_accum_fp32,
                                   const int32_t*  q2k_indices,
                                   const int32_t*  q2k_indptr,
                                   const int32_t*  q2k_num,
                                   int32_t         q2k_max_sel,
                                   const int32_t*  k2q_indices,
                                   const int32_t*  k2q_indptr,
                                   const int32_t*  k2q_num,
                                   int32_t         k2q_max_sel,
                                   const int32_t*  kv_work_order,
                                   const int32_t*  q_work_order,
                                   const uint32_t* q_valid_bits,
                                   const uint32_t* kv_valid_bits,
                                   int32_t         B,
                                   int32_t         H_q,
                                   int32_t         H_kv,
                                   int32_t         S_q,
                                   int32_t         S_kv,
                                   int32_t         block_m,
                                   int32_t         block_n,
                                   float           softmax_scale,
                                   int32_t         causal,
                                   int32_t         dtype,
                                   void*           stream_ptr) {
  if (B <= 0 || H_q <= 0 || H_kv <= 0 || (H_q % H_kv != 0) || S_q <= 0 || S_kv <= 0) {
    return -4;
  }
  musaStream_t stream = reinterpret_cast<musaStream_t>(stream_ptr);
  if (dtype == 0) {
    return bwd_5ws::launch_bsa_bwd_5ws_typed<mutlass::bfloat16_t>(q,
                                                                  k,
                                                                  v,
                                                                  out,
                                                                  dout,
                                                                  lse,
                                                                  delta,
                                                                  dq,
                                                                  dk,
                                                                  dv,
                                                                  dq_accum_fp32,
                                                                  q2k_indices,
                                                                  q2k_indptr,
                                                                  q2k_num,
                                                                  q2k_max_sel,
                                                                  k2q_indices,
                                                                  k2q_indptr,
                                                                  k2q_num,
                                                                  k2q_max_sel,
                                                                  kv_work_order,
                                                                  q_work_order,
                                                                  q_valid_bits,
                                                                  kv_valid_bits,
                                                                  B,
                                                                  H_q,
                                                                  H_kv,
                                                                  S_q,
                                                                  S_kv,
                                                                  block_m,
                                                                  block_n,
                                                                  softmax_scale,
                                                                  causal,
                                                                  stream);
  }
  if (dtype == 1) {
    return bwd_5ws::launch_bsa_bwd_5ws_typed<mutlass::half_t>(q,
                                                              k,
                                                              v,
                                                              out,
                                                              dout,
                                                              lse,
                                                              delta,
                                                              dq,
                                                              dk,
                                                              dv,
                                                              dq_accum_fp32,
                                                              q2k_indices,
                                                              q2k_indptr,
                                                              q2k_num,
                                                              q2k_max_sel,
                                                              k2q_indices,
                                                              k2q_indptr,
                                                              k2q_num,
                                                              k2q_max_sel,
                                                              kv_work_order,
                                                              q_work_order,
                                                              q_valid_bits,
                                                              kv_valid_bits,
                                                              B,
                                                              H_q,
                                                              H_kv,
                                                              S_q,
                                                              S_kv,
                                                              block_m,
                                                              block_n,
                                                              softmax_scale,
                                                              causal,
                                                              stream);
  }
  return -5;
}
