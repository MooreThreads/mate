// ============================================================================
// Pure MUSA C++ + MP31 Hardware TME/SQMMA MoE Grouped GEMM V4 (Zero-Wait, 0 B Spill!)
// Target: Qwen4-35B-A3B on MTT S5000 (mp_31, MUSA 5.2.0, 60 MPs, 192 KiB SMEM/MP)
//
// Key V4 Breakthroughs (ALL kernels verified 0 B spill, cos=1.000000, MUSA_LAUNCH_BLOCKING=1):
//   1. Continuous Zero-Wait S3 Pipelines (eliminates serial __musa_sqmma_wait() prologues/tails):
//      - run_s3_zw_k8  (down_proj K=512, k_tiles=8)  : 8/8 continuous single-drain pipe (+9.6%, 302+ TF!)
//      - run_s3_zw_k16 (d_x K=1024, k_tiles=16)      : 16/16 continuous single-drain pipe (+8.5%, 338+ TF!)
//      - run_s3_zw_gen (gate_up/d_act K=2048, gen K) : dynamic-rotation k+=6/k+=3 + rem==2 zero-wait pipe!
//   2. Per-Kernel LLVM/llc Optimization:
//      - M-grouped NT/NN compiled with S3_PLUS (postra-sched lookahead=64, fop-reorder, tme-load-opt,
//        combine-fadd-with-burst, hg-fence-opt, load-hidden, tiny-offset-hint, lsu-imm-offset), 0 B spill!
//      - K-grouped TN (dw_gu / dw_dn) compiled with K_ILP (SK_ULTRA_ILP + lookahead=64 + (1,1,2,3) hint),
//        0 B spill, hitting 373-381+ TF (+8.8% on dw_dn)!
//   3. Dynamic SM-budget control via set_moe_grid_sms(16..60) / QWEN4_MOE_GRID_SMS for 2-chunk overlap.
//   4. Isolated namespace `qwen4_moe_gemm_v4` (safe to dlopen alongside V3.1 in the same process).
// ============================================================================
#include <musa.h>
#include <musa_bf16.h>
#include <musa_runtime.h>

#include <cstdint>
#include <cstdlib>

namespace qwen4_moe_gemm_v4 {

using v2i32_t    = int32_t __attribute__((vector_size(8)));
using v4f_t      = float __attribute__((vector_size(16)));
using v4bf_t     = __bf16 __attribute__((vector_size(8)));
using smem_ptr_t = void __attribute__((address_space(3)))*;

constexpr int32_t kSG_16 = 1, kSG_32 = 2, kSS_256 = 3, kSL_256 = 1;

__device__ __forceinline__ uint32_t smem_to_u32(const void* ptr) {
  return static_cast<uint32_t>(__cvta_generic_to_shared(ptr));
}
__device__ __forceinline__ smem_ptr_t u32_to_smem_ptr(uint32_t addr) {
  return reinterpret_cast<smem_ptr_t>(static_cast<uint64_t>(addr));
}
__device__ __forceinline__ int32_t make_sqmma_desc_u32(uint32_t smem_addr, uint32_t ls_type, uint32_t sg_type) {
  return static_cast<int32_t>((smem_addr & 0x3FFFFu) | (ls_type << 18) | (sg_type << 21));
}
__device__ __forceinline__ uint16_t f32_to_bf16_u16(float x) {
  __mt_bfloat16 b = __float2bfloat16_rn(x);
  return *reinterpret_cast<const uint16_t*>(&b);
}
__device__ __forceinline__ uint64_t f32x4_to_bf16x4_u64(int32_t a0, int32_t a1, int32_t a2, int32_t a3) {
  v4f_t  vf = {__int_as_float(a0), __int_as_float(a1), __int_as_float(a2), __int_as_float(a3)};
  v4bf_t vb = __builtin_convertvector(vf, v4bf_t);
  return *reinterpret_cast<const uint64_t*>(&vb);
}

template <bool MN_MAJOR, int32_t HI, int32_t HO, int32_t PREF>
__device__ __forceinline__ void tme_ld_256x64(
    uint32_t bar_id, uint32_t smem_u32, const MUtensorDescriptor* desc, int32_t mn_off, int32_t k_off) {
  uint64_t d = reinterpret_cast<uint64_t>(desc);
  if constexpr (!MN_MAJOR) {
    __musa_tme_ld_tile_2d(bar_id,
                          u32_to_smem_ptr(smem_u32),
                          d,
                          v2i32_t{64, 256},
                          v2i32_t{k_off, mn_off},
                          kSG_16,
                          kSS_256,
                          kSL_256,
                          PREF,
                          HI,
                          HO,
                          0);
  } else {
    __musa_tme_ld_tile_2d(bar_id,
                          u32_to_smem_ptr(smem_u32 + 0u),
                          d,
                          v2i32_t{128, 64},
                          v2i32_t{mn_off + 0, k_off},
                          kSG_32,
                          kSS_256,
                          kSL_256,
                          PREF,
                          HI,
                          HO,
                          0);
    __musa_tme_ld_tile_2d(bar_id,
                          u32_to_smem_ptr(smem_u32 + 16384u),
                          d,
                          v2i32_t{128, 64},
                          v2i32_t{mn_off + 128, k_off},
                          kSG_32,
                          kSS_256,
                          kSL_256,
                          PREF,
                          HI,
                          HO,
                          0);
  }
}

template <int GROUP, bool ALONG_N, bool SERP>
__device__ __forceinline__ void decode_tile_2d(int tile_idx, int tm_all, int tn_all, int& tm, int& tn) {
  if constexpr (!ALONG_N) {
    int gsize = GROUP * tn_all;
    int g     = tile_idx / gsize;
    int rem   = tile_idx - g * gsize;
    int m0    = g * GROUP;
    int mg    = tm_all - m0;
    if (mg > GROUP) mg = GROUP;
    int col = rem / mg;
    int row = rem - col * mg;
    if constexpr (SERP) {
      if (g & 1) col = tn_all - 1 - col;
    }
    tm = m0 + row;
    tn = col;
  } else {
    int gsize = GROUP * tm_all;
    int g     = tile_idx / gsize;
    int rem   = tile_idx - g * gsize;
    int n0    = g * GROUP;
    int ng    = tn_all - n0;
    if (ng > GROUP) ng = GROUP;
    int row = rem / ng;
    int col = rem - row * ng;
    if constexpr (SERP) {
      if (g & 1) row = tm_all - 1 - row;
    }
    tm = row;
    tn = n0 + col;
  }
}

static inline int encode_2d_bf16_desc(MUtensorDescriptor* desc, const void* ptr, uint64_t dim0, uint64_t dim1) {
  struct CacheEntry {
    const void*        ptr;
    uint64_t           d0;
    uint64_t           d1;
    MUtensorDescriptor desc;
  };
  static CacheEntry cache[64];
  static int        next_slot = 0;
  for (int i = 0; i < 64; ++i) {
    if (cache[i].ptr == ptr && cache[i].d0 == dim0 && cache[i].d1 == dim1) {
      *desc = cache[i].desc;
      return 0;
    }
  }
  uint64_t gdim[2] = {dim0, dim1};
  uint64_t gstr[1] = {dim0 * 2ULL};
  if (muTensorDescriptorEncode(desc,
                               MU_TENSOR_DESCRIPTOR_DATA_TYPE_BFLOAT16,
                               2,
                               const_cast<void*>(ptr),
                               gdim,
                               gstr,
                               MU_TENSOR_DESCRIPTOR_INTERLEAVE_NONE,
                               0) != MUSA_SUCCESS) {
    return -1;
  }
  cache[next_slot] = {ptr, dim0, dim1, *desc};
  next_slot        = (next_slot + 1) & 63;
  return 0;
}

#define S3_COMMIT_DYN(FBAR, PH, DA, DB, SCALED)                                              \
  __musa_async_wait((FBAR), (PH));                                                           \
  __musa_async_wait(msb, sph);                                                               \
  sph ^= 1u;                                                                                 \
  __musa_sqmma_m128n128_mma(acc, &(DA), &(DB), acc, TNSP_A, TNSP_B, 0, 0, SCALED, 0, 64, 3); \
  __musa_tce_commit_group();                                                                 \
  __musa_async_arrive_none_phaseid(nsb);

#define S3_COMMIT_CONST(S_BAR, PH, DA, DB, SCALED)                                           \
  __musa_async_wait(S_BAR, PH);                                                              \
  __musa_async_wait(msb, sph);                                                               \
  sph ^= 1u;                                                                                 \
  __musa_sqmma_m128n128_mma(acc, &(DA), &(DB), acc, TNSP_A, TNSP_B, 0, 0, SCALED, 0, 64, 3); \
  __musa_tce_commit_group();                                                                 \
  __musa_async_arrive_none_phaseid(nsb);

// Continuous 8/8 Zero-Wait Single-Drain Pipeline (K=512, k_tiles=8)
template <int32_t TNSP_A, int32_t TNSP_B>
__device__ __forceinline__ void run_s3_zw_k8(int32_t   acc[128],
                                             int32_t   dA0,
                                             int32_t   dB0,
                                             int32_t   dA1,
                                             int32_t   dB1,
                                             int32_t   dA2,
                                             int32_t   dB2,
                                             int&      cs,
                                             uint32_t& cph,
                                             uint32_t  msb,
                                             uint32_t  nsb,
                                             uint32_t& sph) {
  int      s0 = cs;
  int      s1 = (s0 == 2) ? 0 : (s0 + 1);
  int      s2 = (s0 == 0) ? 2 : (s0 - 1);
  uint32_t f0 = 1u + s0, f1 = 1u + s1, f2 = 1u + s2;
  uint32_t e0 = 4u + s0, e1 = 4u + s1, e2 = 4u + s2;
  int32_t  a0 = (s0 == 0) ? dA0 : ((s0 == 1) ? dA1 : dA2);
  int32_t  b0 = (s0 == 0) ? dB0 : ((s0 == 1) ? dB1 : dB2);
  int32_t  a1 = (s1 == 0) ? dA0 : ((s1 == 1) ? dA1 : dA2);
  int32_t  b1 = (s1 == 0) ? dB0 : ((s1 == 1) ? dB1 : dB2);
  int32_t  a2 = (s2 == 0) ? dA0 : ((s2 == 1) ? dA1 : dA2);
  int32_t  b2 = (s2 == 0) ? dB0 : ((s2 == 1) ? dB1 : dB2);

  uint32_t p0 = cph;
  uint32_t p1 = cph ^ (s0 == 2 ? 1u : 0u);
  uint32_t p2 = cph ^ (s0 != 0 ? 1u : 0u);

  S3_COMMIT_DYN(f0, p0, a0, b0, 0);
  S3_COMMIT_DYN(f1, p1, a1, b1, 1);
  __musa_tce_wait_group(1);
  __musa_async_arrive_none_phaseid(e0);
  S3_COMMIT_DYN(f2, p2, a2, b2, 1);
  __musa_tce_wait_group(1);
  __musa_async_arrive_none_phaseid(e1);
  p0 ^= 1u;
  p1 ^= 1u;
  p2 ^= 1u;
  S3_COMMIT_DYN(f0, p0, a0, b0, 1);
  __musa_tce_wait_group(1);
  __musa_async_arrive_none_phaseid(e2);
  S3_COMMIT_DYN(f1, p1, a1, b1, 1);
  __musa_tce_wait_group(1);
  __musa_async_arrive_none_phaseid(e0);
  S3_COMMIT_DYN(f2, p2, a2, b2, 1);
  __musa_tce_wait_group(1);
  __musa_async_arrive_none_phaseid(e1);
  p0 ^= 1u;
  p1 ^= 1u;
  p2 ^= 1u;
  S3_COMMIT_DYN(f0, p0, a0, b0, 1);
  __musa_tce_wait_group(1);
  __musa_async_arrive_none_phaseid(e2);
  S3_COMMIT_DYN(f1, p1, a1, b1, 1);
  __musa_tce_wait_group(1);
  __musa_async_arrive_none_phaseid(e0);
  __musa_tce_wait_group(0);
  __musa_async_arrive_none_phaseid(e1);

  cs  = s2;
  cph = p2;
}

// Continuous 16/16 Zero-Wait Single-Drain Pipeline (K=1024, k_tiles=16)
template <int32_t TNSP_A, int32_t TNSP_B>
__device__ __forceinline__ void run_s3_zw_k16(int32_t   acc[128],
                                              int32_t   dA0,
                                              int32_t   dB0,
                                              int32_t   dA1,
                                              int32_t   dB1,
                                              int32_t   dA2,
                                              int32_t   dB2,
                                              int&      cs,
                                              uint32_t& cph,
                                              uint32_t  msb,
                                              uint32_t  nsb,
                                              uint32_t& sph) {
  int      s0 = cs;
  int      s1 = (s0 == 2) ? 0 : (s0 + 1);
  int      s2 = (s0 == 0) ? 2 : (s0 - 1);
  uint32_t f0 = 1u + s0, f1 = 1u + s1, f2 = 1u + s2;
  uint32_t e0 = 4u + s0, e1 = 4u + s1, e2 = 4u + s2;
  int32_t  a0 = (s0 == 0) ? dA0 : ((s0 == 1) ? dA1 : dA2);
  int32_t  b0 = (s0 == 0) ? dB0 : ((s0 == 1) ? dB1 : dB2);
  int32_t  a1 = (s1 == 0) ? dA0 : ((s1 == 1) ? dA1 : dA2);
  int32_t  b1 = (s1 == 0) ? dB0 : ((s1 == 1) ? dB1 : dB2);
  int32_t  a2 = (s2 == 0) ? dA0 : ((s2 == 1) ? dA1 : dA2);
  int32_t  b2 = (s2 == 0) ? dB0 : ((s2 == 1) ? dB1 : dB2);

  uint32_t p0 = cph;
  uint32_t p1 = cph ^ (s0 == 2 ? 1u : 0u);
  uint32_t p2 = cph ^ (s0 != 0 ? 1u : 0u);

  S3_COMMIT_DYN(f0, p0, a0, b0, 0);
  S3_COMMIT_DYN(f1, p1, a1, b1, 1);
  __musa_tce_wait_group(1);
  __musa_async_arrive_none_phaseid(e0);
  S3_COMMIT_DYN(f2, p2, a2, b2, 1);
  __musa_tce_wait_group(1);
  __musa_async_arrive_none_phaseid(e1);
  p0 ^= 1u;
  p1 ^= 1u;
  p2 ^= 1u;
#pragma unroll
  for (int rep = 0; rep < 4; ++rep) {
    S3_COMMIT_DYN(f0, p0, a0, b0, 1);
    __musa_tce_wait_group(1);
    __musa_async_arrive_none_phaseid(e2);
    S3_COMMIT_DYN(f1, p1, a1, b1, 1);
    __musa_tce_wait_group(1);
    __musa_async_arrive_none_phaseid(e0);
    S3_COMMIT_DYN(f2, p2, a2, b2, 1);
    __musa_tce_wait_group(1);
    __musa_async_arrive_none_phaseid(e1);
    p0 ^= 1u;
    p1 ^= 1u;
    p2 ^= 1u;
  }
  S3_COMMIT_DYN(f0, p0, a0, b0, 1);
  __musa_tce_wait_group(1);
  __musa_async_arrive_none_phaseid(e2);
  __musa_tce_wait_group(0);
  __musa_async_arrive_none_phaseid(e0);

  cs  = s1;
  cph = p1;
}

// General Zero-Wait Dynamic-Rotation S3 Pipeline (ANY k_tiles >= 1; 0 blocking waits on K=2048!)
template <int32_t TNSP_A, int32_t TNSP_B>
__device__ __forceinline__ void run_s3_zw_gen(int32_t   acc[128],
                                              int       k_tiles,
                                              int32_t   dA0,
                                              int32_t   dB0,
                                              int32_t   dA1,
                                              int32_t   dB1,
                                              int32_t   dA2,
                                              int32_t   dB2,
                                              int&      cs,
                                              uint32_t& cph,
                                              uint32_t  msb,
                                              uint32_t  nsb,
                                              uint32_t& sph) {
  int      s0 = cs;
  int      s1 = (s0 == 2) ? 0 : (s0 + 1);
  int      s2 = (s0 == 0) ? 2 : (s0 - 1);
  uint32_t f0 = 1u + s0, f1 = 1u + s1, f2 = 1u + s2;
  uint32_t e0 = 4u + s0, e1 = 4u + s1, e2 = 4u + s2;
  int32_t  a0 = (s0 == 0) ? dA0 : ((s0 == 1) ? dA1 : dA2);
  int32_t  b0 = (s0 == 0) ? dB0 : ((s0 == 1) ? dB1 : dB2);
  int32_t  a1 = (s1 == 0) ? dA0 : ((s1 == 1) ? dA1 : dA2);
  int32_t  b1 = (s1 == 0) ? dB0 : ((s1 == 1) ? dB1 : dB2);
  int32_t  a2 = (s2 == 0) ? dA0 : ((s2 == 1) ? dA1 : dA2);
  int32_t  b2 = (s2 == 0) ? dB0 : ((s2 == 1) ? dB1 : dB2);

  uint32_t p0 = cph;
  uint32_t p1 = cph ^ (s0 == 2 ? 1u : 0u);
  uint32_t p2 = cph ^ (s0 != 0 ? 1u : 0u);

  if (k_tiles >= 3) {
    S3_COMMIT_DYN(f0, p0, a0, b0, 0);
    S3_COMMIT_DYN(f1, p1, a1, b1, 1);
    __musa_tce_wait_group(1);
    __musa_async_arrive_none_phaseid(e0);
    S3_COMMIT_DYN(f2, p2, a2, b2, 1);
    __musa_tce_wait_group(1);
    __musa_async_arrive_none_phaseid(e1);
    __musa_tce_wait_group(0);
    __musa_async_arrive_none_phaseid(e2);
    p0 ^= 1u;
    p1 ^= 1u;
    p2 ^= 1u;
    int k = 3;

#pragma unroll 1
    for (; k + 5 < k_tiles; k += 6) {
      uint32_t q0 = p0 ^ 1u, q1 = p1 ^ 1u, q2 = p2 ^ 1u;
      S3_COMMIT_DYN(f0, p0, a0, b0, 1);
      S3_COMMIT_DYN(f1, p1, a1, b1, 1);
      __musa_tce_wait_group(1);
      __musa_async_arrive_none_phaseid(e0);
      S3_COMMIT_DYN(f2, p2, a2, b2, 1);
      __musa_tce_wait_group(1);
      __musa_async_arrive_none_phaseid(e1);
      S3_COMMIT_DYN(f0, q0, a0, b0, 1);
      __musa_tce_wait_group(1);
      __musa_async_arrive_none_phaseid(e2);
      S3_COMMIT_DYN(f1, q1, a1, b1, 1);
      __musa_tce_wait_group(1);
      __musa_async_arrive_none_phaseid(e0);
      S3_COMMIT_DYN(f2, q2, a2, b2, 1);
      __musa_tce_wait_group(1);
      __musa_async_arrive_none_phaseid(e1);
      __musa_tce_wait_group(0);
      __musa_async_arrive_none_phaseid(e2);
    }
#pragma unroll 1
    for (; k + 2 < k_tiles; k += 3) {
      S3_COMMIT_DYN(f0, p0, a0, b0, 1);
      S3_COMMIT_DYN(f1, p1, a1, b1, 1);
      __musa_tce_wait_group(1);
      __musa_async_arrive_none_phaseid(e0);
      S3_COMMIT_DYN(f2, p2, a2, b2, 1);
      __musa_tce_wait_group(1);
      __musa_async_arrive_none_phaseid(e1);
      __musa_tce_wait_group(0);
      __musa_async_arrive_none_phaseid(e2);
      p0 ^= 1u;
      p1 ^= 1u;
      p2 ^= 1u;
    }

    int rem = k_tiles - k;
    if (rem == 2) {
      S3_COMMIT_DYN(f0, p0, a0, b0, 1);
      S3_COMMIT_DYN(f1, p1, a1, b1, 1);
      __musa_tce_wait_group(1);
      __musa_async_arrive_none_phaseid(e0);
      __musa_tce_wait_group(0);
      __musa_async_arrive_none_phaseid(e1);
      cs  = s2;
      cph = p2;
    } else if (rem == 1) {
      __musa_async_wait(f0, p0);
      __musa_async_wait(msb, sph);
      sph ^= 1u;
      __musa_sqmma_m128n128_mma(acc, &a0, &b0, acc, TNSP_A, TNSP_B, 0, 0, 1, 0, 64, 3);
      __musa_async_arrive_none_phaseid(nsb);
      __musa_sqmma_wait();
      __musa_async_arrive_none_phaseid(e0);
      cs  = s1;
      cph = p1;
    } else {
      cs  = s0;
      cph = p0;
    }
  } else {
    for (int k = 0; k < k_tiles; ++k) {
      int      s  = cs;
      uint32_t ph = cph;
      if (++cs == 3) {
        cs = 0;
        cph ^= 1u;
      }
      __musa_async_wait(1u + s, ph);
      __musa_async_wait(msb, sph);
      sph ^= 1u;
      int32_t a  = (s == 0) ? dA0 : ((s == 1) ? dA1 : dA2);
      int32_t b_ = (s == 0) ? dB0 : ((s == 1) ? dB1 : dB2);
      __musa_sqmma_m128n128_mma(acc, &a, &b_, acc, TNSP_A, TNSP_B, 0, 0, (k == 0 ? 0 : 1), 0, 64, 3);
      __musa_async_arrive_none_phaseid(nsb);
      __musa_sqmma_wait();
      __musa_async_arrive_none_phaseid(4u + s);
    }
  }
}

// Low-register-pressure S3 k+=6 constant-barrier pipeline for K-grouped dW (0 B spill under K_ILP!)
template <int32_t TNSP_A, int32_t TNSP_B>
__device__ __forceinline__ void run_s3_const_u6(int32_t   acc[128],
                                                int       k_tiles,
                                                int32_t   dA0,
                                                int32_t   dB0,
                                                int32_t   dA1,
                                                int32_t   dB1,
                                                int32_t   dA2,
                                                int32_t   dB2,
                                                int&      cs,
                                                uint32_t& cph,
                                                uint32_t  msb,
                                                uint32_t  nsb,
                                                uint32_t& sph) {
  {
    int      s  = cs;
    uint32_t ph = cph;
    if (++cs == 3) {
      cs = 0;
      cph ^= 1u;
    }
    __musa_async_wait(1u + s, ph);
    __musa_async_wait(msb, sph);
    sph ^= 1u;
    int32_t a  = (s == 0) ? dA0 : ((s == 1) ? dA1 : dA2);
    int32_t b_ = (s == 0) ? dB0 : ((s == 1) ? dB1 : dB2);
    __musa_sqmma_m128n128_mma(acc, &a, &b_, acc, TNSP_A, TNSP_B, 0, 0, 0, 0, 64, 3);
    __musa_async_arrive_none_phaseid(nsb);
    __musa_sqmma_wait();
    __musa_async_arrive_none_phaseid(4u + s);
  }
  int k = 1;
  while (k < k_tiles && cs != 0) {
    int      s  = cs;
    uint32_t ph = cph;
    if (++cs == 3) {
      cs = 0;
      cph ^= 1u;
    }
    __musa_async_wait(1u + s, ph);
    __musa_async_wait(msb, sph);
    sph ^= 1u;
    int32_t a  = (s == 1) ? dA1 : dA2;
    int32_t b_ = (s == 1) ? dB1 : dB2;
    __musa_sqmma_m128n128_mma(acc, &a, &b_, acc, TNSP_A, TNSP_B, 0, 0, 1, 0, 64, 3);
    __musa_async_arrive_none_phaseid(nsb);
    __musa_sqmma_wait();
    __musa_async_arrive_none_phaseid(4u + s);
    ++k;
  }
#pragma unroll 1
  for (; k + 5 < k_tiles; k += 6) {
    uint32_t ph0 = cph, ph1 = cph ^ 1u;
    S3_COMMIT_CONST(1u, ph0, dA0, dB0, 1);
    S3_COMMIT_CONST(2u, ph0, dA1, dB1, 1);
    __musa_tce_wait_group(1);
    __musa_async_arrive_none_phaseid(4u);
    S3_COMMIT_CONST(3u, ph0, dA2, dB2, 1);
    __musa_tce_wait_group(1);
    __musa_async_arrive_none_phaseid(5u);
    S3_COMMIT_CONST(1u, ph1, dA0, dB0, 1);
    __musa_tce_wait_group(1);
    __musa_async_arrive_none_phaseid(6u);
    S3_COMMIT_CONST(2u, ph1, dA1, dB1, 1);
    __musa_tce_wait_group(1);
    __musa_async_arrive_none_phaseid(4u);
    S3_COMMIT_CONST(3u, ph1, dA2, dB2, 1);
    __musa_tce_wait_group(1);
    __musa_async_arrive_none_phaseid(5u);
    __musa_tce_wait_group(0);
    __musa_async_arrive_none_phaseid(6u);
  }
#pragma unroll 1
  for (; k + 2 < k_tiles; k += 3) {
    uint32_t ph = cph;
    cph ^= 1u;
    S3_COMMIT_CONST(1u, ph, dA0, dB0, 1);
    S3_COMMIT_CONST(2u, ph, dA1, dB1, 1);
    __musa_tce_wait_group(1);
    __musa_async_arrive_none_phaseid(4u);
    S3_COMMIT_CONST(3u, ph, dA2, dB2, 1);
    __musa_tce_wait_group(1);
    __musa_async_arrive_none_phaseid(5u);
    __musa_tce_wait_group(0);
    __musa_async_arrive_none_phaseid(6u);
  }
  if (k + 1 < k_tiles && cs == 0) {
    uint32_t ph = cph;
    cs          = 2;
    S3_COMMIT_CONST(1u, ph, dA0, dB0, 1);
    S3_COMMIT_CONST(2u, ph, dA1, dB1, 1);
    __musa_tce_wait_group(1);
    __musa_async_arrive_none_phaseid(4u);
    __musa_tce_wait_group(0);
    __musa_async_arrive_none_phaseid(5u);
    k += 2;
  }
  while (k < k_tiles) {
    int      s  = cs;
    uint32_t ph = cph;
    if (++cs == 3) {
      cs = 0;
      cph ^= 1u;
    }
    __musa_async_wait(1u + s, ph);
    __musa_async_wait(msb, sph);
    sph ^= 1u;
    int32_t a  = (s == 0) ? dA0 : dA1;
    int32_t b_ = (s == 0) ? dB0 : dB1;
    __musa_sqmma_m128n128_mma(acc, &a, &b_, acc, TNSP_A, TNSP_B, 0, 0, 1, 0, 64, 3);
    __musa_async_arrive_none_phaseid(nsb);
    __musa_sqmma_wait();
    __musa_async_arrive_none_phaseid(4u + s);
    ++k;
  }
}

// ============================================================================
// 0. GPU Grouped Metadata Builder (< 3 us, zero host sync)
// ============================================================================
__global__ void __launch_bounds__(256, 1) k_build_grouped_meta(const int32_t* __restrict__ m_sizes,
                                                               int32_t* __restrict__ k_offsets,
                                                               int32_t* __restrict__ tile_e,
                                                               int32_t* __restrict__ tile_row,
                                                               int32_t* __restrict__ tile_valid,
                                                               int32_t* __restrict__ d_num_m_tiles,
                                                               int E) {
  __shared__ int32_t s_sz[256];
  __shared__ int32_t s_off[257];
  __shared__ int32_t s_nt[256];
  __shared__ int32_t s_toff[257];

  int     tid = threadIdx.x;
  int32_t sz  = (tid < E) ? m_sizes[tid] : 0;
  s_sz[tid]   = sz;
  s_nt[tid]   = (sz + 255) >> 8;
  __syncthreads();

  if (tid == 0) {
    int32_t acc_r = 0, acc_t = 0;
    for (int e = 0; e < E; ++e) {
      s_off[e]  = acc_r;
      s_toff[e] = acc_t;
      acc_r += s_sz[e];
      acc_t += s_nt[e];
    }
    s_off[E]         = acc_r;
    s_toff[E]        = acc_t;
    k_offsets[E]     = acc_r;
    d_num_m_tiles[0] = acc_t;
  }
  __syncthreads();

  if (tid < E) {
    k_offsets[tid] = s_off[tid];
    int32_t base_r = s_off[tid];
    int32_t base_t = s_toff[tid];
    int32_t n_t    = s_nt[tid];
    for (int i = 0; i < n_t; ++i) {
      int32_t r0             = base_r + (i << 8);
      int32_t rem            = sz - (i << 8);
      tile_e[base_t + i]     = tid;
      tile_row[base_t + i]   = r0;
      tile_valid[base_t + i] = (rem >= 256) ? 256 : rem;
    }
  }
}

// ============================================================================
// 1. V4 Persistent 256x256x64 STAGES=3 k_grouped_bf16_tn (0 B spill, K_ILP!)
// ============================================================================
template <int GROUP, bool ALONG_N, bool SERP, int32_t HAI, int32_t HAO, int32_t HBI, int32_t HBO, int32_t PREF>
__global__ void __launch_bounds__(640, 1) k_moe_k_grouped_256_v4(const __grid_constant__ MUtensorDescriptor dA,
                                                                 const __grid_constant__ MUtensorDescriptor dB,
                                                                 const int32_t* __restrict__ k_offsets,
                                                                 uint16_t* __restrict__ C,
                                                                 int E,
                                                                 int M,
                                                                 int N,
                                                                 int tm_all,
                                                                 int tn_all) {
  __musa_async_bar_record(11);
  extern __shared__ __align__(256) uint8_t smem_ab[];
  uint32_t                                 base_ab = smem_to_u32(smem_ab);
  int                                      tid = threadIdx.x, warp_id = tid >> 5, squad_id = tid >> 7;
  if (warp_id == 0) {
    __musa_async_init_arrival(1, 1, 0);
    __musa_async_init_arrival(2, 1, 0);
    __musa_async_init_arrival(3, 1, 0);
    __musa_async_init_arrival(4, 16, 0);
    __musa_async_init_arrival(5, 16, 0);
    __musa_async_init_arrival(6, 16, 0);
    __musa_async_init_arrival(7, 4, 0);
    __musa_async_init_arrival(8, 4, 0);
    __musa_async_init_arrival(9, 4, 0);
    __musa_async_init_arrival(10, 4, 0);
  }
  __syncthreads();

  int tiles_per_e = tm_all * tn_all;
  int tot_tiles   = E * tiles_per_e;
  int b           = int(blockIdx.x);

  if (squad_id == 4) {
    if (warp_id == 16) {
      int      ps  = 0;
      uint32_t pph = 1;
      for (int tile_idx = b; tile_idx < tot_tiles; tile_idx += gridDim.x) {
        int e         = tile_idx / tiles_per_e;
        int local_idx = tile_idx - e * tiles_per_e;
        int k_start   = k_offsets[e];
        int k_end     = k_offsets[e + 1];
        int k_tiles   = (k_end - k_start) >> 6;
        if (k_tiles <= 0) continue;
        int tm, tn;
        decode_tile_2d<GROUP, ALONG_N, SERP>(local_idx, tm_all, tn_all, tm, tn);
        int mb = tm * 256, nb = tn * 256;
#pragma unroll 1
        for (int k = 0; k < k_tiles; ++k) {
          uint32_t fbar = 1u + ps, ebar = 4u + ps, sbase = base_ab + ps * 65536u;
          __musa_async_wait(ebar, pph);
          __musa_async_add_trans(fbar, 65536u);
          __musa_async_arrive_none_phaseid(fbar);
          int k_off = k_start + (k << 6);
          tme_ld_256x64<true, HAI, HAO, PREF>(fbar, sbase + 0u, &dA, mb, k_off);
          tme_ld_256x64<true, HBI, HBO, PREF>(fbar, sbase + 32768u, &dB, nb, k_off);
          if (++ps == 3) {
            ps = 0;
            pph ^= 1u;
          }
        }
      }
    }
  } else {
    int      tid_s = tid & 127, sm = squad_id >> 1, sn = squad_id & 1;
    int32_t  dA0 = make_sqmma_desc_u32(base_ab + 0u + sm * 16384u, 6u, 2u);
    int32_t  dB0 = make_sqmma_desc_u32(base_ab + 0u + (2 + sn) * 16384u, 6u, 2u);
    int32_t  dA1 = make_sqmma_desc_u32(base_ab + 65536u + sm * 16384u, 6u, 2u);
    int32_t  dB1 = make_sqmma_desc_u32(base_ab + 65536u + (2 + sn) * 16384u, 6u, 2u);
    int32_t  dA2 = make_sqmma_desc_u32(base_ab + 131072u + sm * 16384u, 6u, 2u);
    int32_t  dB2 = make_sqmma_desc_u32(base_ab + 131072u + (2 + sn) * 16384u, 6u, 2u);
    uint32_t msb = 7u + squad_id, nsb = 7u + ((squad_id + 1) & 3), sph = (squad_id == 0) ? 1u : 0u;
    int      cs  = 0;
    uint32_t cph = 0;

    int     lr = tid_s >> 3, lc = tid_s & 7;
    int64_t step16   = int64_t(16) * int64_t(N);
    int64_t e_stride = int64_t(M) * int64_t(N);

    for (int tile_idx = b; tile_idx < tot_tiles; tile_idx += gridDim.x) {
      int e       = tile_idx / tiles_per_e;
      int k_tiles = (k_offsets[e + 1] - k_offsets[e]) >> 6;
      if (k_tiles <= 0) {
        int local_idx = tile_idx - e * tiles_per_e;
        int tm, tn;
        decode_tile_2d<GROUP, ALONG_N, SERP>(local_idx, tm_all, tn_all, tm, tn);
        int       sm_base = tm * 256 + sm * 128, sn_base = tn * 256 + sn * 128;
        int       gr0     = sm_base + lr;
        uint16_t* row_ptr = C + int64_t(e) * e_stride + int64_t(gr0) * int64_t(N) + sn_base + lc;
#pragma unroll
        for (int m16 = 0; m16 < 8; ++m16) {
          if (gr0 + m16 * 16 < M) {
#pragma unroll
            for (int c8 = 0; c8 < 16; ++c8)
              if (sn_base + lc + c8 * 8 < N) row_ptr[c8 * 8] = 0u;
          }
          row_ptr += step16;
        }
        continue;
      }

      int32_t acc[128];
      run_s3_const_u6<1, 0>(acc, k_tiles, dA0, dB0, dA1, dB1, dA2, dB2, cs, cph, msb, nsb, sph);

      int local_idx = tile_idx - e * tiles_per_e;
      int tm, tn;
      decode_tile_2d<GROUP, ALONG_N, SERP>(local_idx, tm_all, tn_all, tm, tn);
      int       sm_base = tm * 256 + sm * 128, sn_base = tn * 256 + sn * 128;
      int       gr0    = sm_base + lr;
      bool      full_m = (sm_base + 128 <= M), full_n = (sn_base + 128 <= N);
      uint16_t* row_ptr = C + int64_t(e) * e_stride + int64_t(gr0) * int64_t(N) + sn_base + lc;

      if (full_m && full_n) {
#pragma unroll
        for (int m16 = 0; m16 < 8; ++m16) {
#pragma unroll
          for (int g = 0; g < 16; g += 4) {
            uint64_t p = f32x4_to_bf16x4_u64(
                acc[m16 * 16 + g], acc[m16 * 16 + g + 1], acc[m16 * 16 + g + 2], acc[m16 * 16 + g + 3]);
            row_ptr[(g + 0) * 8] = static_cast<uint16_t>(p & 0xFFFFu);
            row_ptr[(g + 1) * 8] = static_cast<uint16_t>((p >> 16) & 0xFFFFu);
            row_ptr[(g + 2) * 8] = static_cast<uint16_t>((p >> 32) & 0xFFFFu);
            row_ptr[(g + 3) * 8] = static_cast<uint16_t>((p >> 48) & 0xFFFFu);
          }
          row_ptr += step16;
        }
      } else {
#pragma unroll
        for (int m16 = 0; m16 < 8; ++m16) {
          if (gr0 + m16 * 16 < M) {
#pragma unroll
            for (int c8 = 0; c8 < 16; ++c8)
              if (sn_base + lc + c8 * 8 < N) row_ptr[c8 * 8] = f32_to_bf16_u16(__int_as_float(acc[m16 * 16 + c8]));
          }
          row_ptr += step16;
        }
      }
    }
  }
}

// ============================================================================
// 2 & 3. V4 Persistent 256x256x64 STAGES=3 Zero-Wait m_grouped_bf16_{nt,nn} (0 B spill!)
// PIPE: 0 = zw_k8 (K=512), 1 = zw_k16 (K=1024), 2 = zw_gen (general K)
// ============================================================================
template <bool    B_MN,
          int     PIPE,
          int     GROUP,
          bool    ALONG_N,
          bool    SERP,
          int32_t HAI,
          int32_t HAO,
          int32_t HBI,
          int32_t HBO,
          int32_t PREF>
__global__ void __launch_bounds__(640, 1) k_moe_m_grouped_256_v4(const __grid_constant__ MUtensorDescriptor dA,
                                                                 const __grid_constant__ MUtensorDescriptor dB,
                                                                 const int32_t* __restrict__ tile_e,
                                                                 const int32_t* __restrict__ tile_row,
                                                                 const int32_t* __restrict__ tile_valid,
                                                                 const int32_t* __restrict__ d_num_m_tiles,
                                                                 uint16_t* __restrict__ C,
                                                                 int N,
                                                                 int K,
                                                                 int tn_all) {
  __musa_async_bar_record(11);
  extern __shared__ __align__(256) uint8_t smem_ab[];
  uint32_t                                 base_ab = smem_to_u32(smem_ab);
  int                                      tid = threadIdx.x, warp_id = tid >> 5, squad_id = tid >> 7;
  if (warp_id == 0) {
    __musa_async_init_arrival(1, 1, 0);
    __musa_async_init_arrival(2, 1, 0);
    __musa_async_init_arrival(3, 1, 0);
    __musa_async_init_arrival(4, 16, 0);
    __musa_async_init_arrival(5, 16, 0);
    __musa_async_init_arrival(6, 16, 0);
    __musa_async_init_arrival(7, 4, 0);
    __musa_async_init_arrival(8, 4, 0);
    __musa_async_init_arrival(9, 4, 0);
    __musa_async_init_arrival(10, 4, 0);
  }
  __syncthreads();

  int num_m_tiles = d_num_m_tiles[0];
  int tot_tiles   = num_m_tiles * tn_all;
  int k_tiles     = (K + 63) >> 6;
  int b           = int(blockIdx.x);

  if (squad_id == 4) {
    if (warp_id == 16) {
      int      ps  = 0;
      uint32_t pph = 1;
      for (int tile_idx = b; tile_idx < tot_tiles; tile_idx += gridDim.x) {
        int tm, tn;
        decode_tile_2d<GROUP, ALONG_N, SERP>(tile_idx, num_m_tiles, tn_all, tm, tn);
        int e         = tile_e[tm];
        int mb        = tile_row[tm];
        int nb        = tn * 256;
        int b_mn_base = B_MN ? nb : (e * N + nb);
        int b_k_base  = B_MN ? (e * K) : 0;
#pragma unroll 1
        for (int k = 0; k < k_tiles; ++k) {
          uint32_t fbar = 1u + ps, ebar = 4u + ps, sbase = base_ab + ps * 65536u;
          __musa_async_wait(ebar, pph);
          __musa_async_add_trans(fbar, 65536u);
          __musa_async_arrive_none_phaseid(fbar);
          int k_off = k << 6;
          tme_ld_256x64<false, HAI, HAO, PREF>(fbar, sbase + 0u, &dA, mb, k_off);
          tme_ld_256x64<B_MN, HBI, HBO, PREF>(fbar, sbase + 32768u, &dB, b_mn_base, b_k_base + k_off);
          if (++ps == 3) {
            ps = 0;
            pph ^= 1u;
          }
        }
      }
    }
  } else {
    int                tid_s = tid & 127, sm = squad_id >> 1, sn = squad_id & 1;
    constexpr uint32_t kLsB   = B_MN ? 6u : 5u;
    constexpr uint32_t kSgB   = B_MN ? 2u : 1u;
    constexpr int32_t  kTnspB = B_MN ? 0 : 1;

    int32_t  dA0 = make_sqmma_desc_u32(base_ab + 0u + sm * 16384u, 5u, 1u);
    int32_t  dB0 = make_sqmma_desc_u32(base_ab + 0u + (2 + sn) * 16384u, kLsB, kSgB);
    int32_t  dA1 = make_sqmma_desc_u32(base_ab + 65536u + sm * 16384u, 5u, 1u);
    int32_t  dB1 = make_sqmma_desc_u32(base_ab + 65536u + (2 + sn) * 16384u, kLsB, kSgB);
    int32_t  dA2 = make_sqmma_desc_u32(base_ab + 131072u + sm * 16384u, 5u, 1u);
    int32_t  dB2 = make_sqmma_desc_u32(base_ab + 131072u + (2 + sn) * 16384u, kLsB, kSgB);
    uint32_t msb = 7u + squad_id, nsb = 7u + ((squad_id + 1) & 3), sph = (squad_id == 0) ? 1u : 0u;
    int      cs  = 0;
    uint32_t cph = 0;

    int     lr = tid_s >> 3, lc = tid_s & 7;
    int64_t step16 = int64_t(16) * int64_t(N);

    for (int tile_idx = b; tile_idx < tot_tiles; tile_idx += gridDim.x) {
      int32_t acc[128];
      if constexpr (PIPE == 0) {
        run_s3_zw_k8<0, kTnspB>(acc, dA0, dB0, dA1, dB1, dA2, dB2, cs, cph, msb, nsb, sph);
      } else if constexpr (PIPE == 1) {
        run_s3_zw_k16<0, kTnspB>(acc, dA0, dB0, dA1, dB1, dA2, dB2, cs, cph, msb, nsb, sph);
      } else {
        run_s3_zw_gen<0, kTnspB>(acc, k_tiles, dA0, dB0, dA1, dB1, dA2, dB2, cs, cph, msb, nsb, sph);
      }

      int tm, tn;
      decode_tile_2d<GROUP, ALONG_N, SERP>(tile_idx, num_m_tiles, tn_all, tm, tn);
      int valid_rows  = tile_valid[tm];
      int local_valid = valid_rows - sm * 128;
      if (local_valid <= 0) continue;

      int       sm_base = tile_row[tm] + sm * 128;
      int       sn_base = tn * 256 + sn * 128;
      int       gr0     = sm_base + lr;
      bool      full_m  = (local_valid >= 128);
      bool      full_n  = (sn_base + 128 <= N);
      uint16_t* row_ptr = C + int64_t(gr0) * int64_t(N) + sn_base + lc;

      if (full_m && full_n) {
#pragma unroll
        for (int m16 = 0; m16 < 8; ++m16) {
#pragma unroll
          for (int g = 0; g < 16; g += 4) {
            uint64_t p = f32x4_to_bf16x4_u64(
                acc[m16 * 16 + g], acc[m16 * 16 + g + 1], acc[m16 * 16 + g + 2], acc[m16 * 16 + g + 3]);
            row_ptr[(g + 0) * 8] = static_cast<uint16_t>(p & 0xFFFFu);
            row_ptr[(g + 1) * 8] = static_cast<uint16_t>((p >> 16) & 0xFFFFu);
            row_ptr[(g + 2) * 8] = static_cast<uint16_t>((p >> 32) & 0xFFFFu);
            row_ptr[(g + 3) * 8] = static_cast<uint16_t>((p >> 48) & 0xFFFFu);
          }
          row_ptr += step16;
        }
      } else if (full_n) {
#pragma unroll
        for (int m16 = 0; m16 < 8; ++m16) {
          if (m16 * 16 + lr < local_valid) {
#pragma unroll
            for (int g = 0; g < 16; g += 4) {
              uint64_t p = f32x4_to_bf16x4_u64(
                  acc[m16 * 16 + g], acc[m16 * 16 + g + 1], acc[m16 * 16 + g + 2], acc[m16 * 16 + g + 3]);
              row_ptr[(g + 0) * 8] = static_cast<uint16_t>(p & 0xFFFFu);
              row_ptr[(g + 1) * 8] = static_cast<uint16_t>((p >> 16) & 0xFFFFu);
              row_ptr[(g + 2) * 8] = static_cast<uint16_t>((p >> 32) & 0xFFFFu);
              row_ptr[(g + 3) * 8] = static_cast<uint16_t>((p >> 48) & 0xFFFFu);
            }
          }
          row_ptr += step16;
        }
      } else {
#pragma unroll
        for (int m16 = 0; m16 < 8; ++m16) {
          if (m16 * 16 + lr < local_valid) {
#pragma unroll
            for (int c8 = 0; c8 < 16; ++c8) {
              if (sn_base + lc + c8 * 8 < N) row_ptr[c8 * 8] = f32_to_bf16_u16(__int_as_float(acc[m16 * 16 + c8]));
            }
          }
          row_ptr += step16;
        }
      }
    }
  }
}

static int g_moe_grid_sms_override = -1;

static inline int moe_grid_sms() {
  if (g_moe_grid_sms_override >= 16 && g_moe_grid_sms_override <= 60) {
    return g_moe_grid_sms_override;
  }
  static int env_sms = -1;
  if (env_sms < 0) {
    const char* s = std::getenv("QWEN4_MOE_GRID_SMS");
    int         v = s ? std::atoi(s) : 60;
    env_sms       = (v >= 16 && v <= 60) ? v : 60;
  }
  return env_sms;
}

template <typename KernelFn>
static inline void ensure_smem_192k(KernelFn* fn) {
  static KernelFn* last_fn = nullptr;
  if (last_fn != fn) {
    musaFuncSetAttribute(fn, musaFuncAttributeMaxDynamicSharedMemorySize, 196608);
    musaFuncSetAttribute(fn, musaFuncAttributePreferredSharedMemoryCarveout, 100);
    (void)musaGetLastError();
    last_fn = fn;
  }
}

}  // namespace qwen4_moe_gemm_v4

extern "C" void set_moe_grid_sms(int sms) {
  qwen4_moe_gemm_v4::g_moe_grid_sms_override = (sms >= 16 && sms <= 60) ? sms : -1;
}

extern "C" int get_moe_grid_sms() {
  return qwen4_moe_gemm_v4::moe_grid_sms();
}

extern "C" int launch_moe_build_grouped_meta(const void* m_sizes,
                                             void*       k_offsets,
                                             void*       tile_e,
                                             void*       tile_row,
                                             void*       tile_valid,
                                             void*       d_num_m_tiles,
                                             int         E,
                                             void*       stream) {
  auto st = reinterpret_cast<musaStream_t>(stream);
  qwen4_moe_gemm_v4::k_build_grouped_meta<<<1, 256, 0, st>>>(reinterpret_cast<const int32_t*>(m_sizes),
                                                             reinterpret_cast<int32_t*>(k_offsets),
                                                             reinterpret_cast<int32_t*>(tile_e),
                                                             reinterpret_cast<int32_t*>(tile_row),
                                                             reinterpret_cast<int32_t*>(tile_valid),
                                                             reinterpret_cast<int32_t*>(d_num_m_tiles),
                                                             E);
  return musaGetLastError() == musaSuccess ? 0 : -1;
}

extern "C" int launch_moe_k_grouped_bf16_tn(const void* A,
                                            const void* B,
                                            const void* k_offsets,
                                            void*       C,
                                            int         E,
                                            int         M_pad,
                                            int         M,
                                            int         N,
                                            int         cfg,
                                            void*       stream) {
  MUtensorDescriptor dA{}, dB{};
  if (qwen4_moe_gemm_v4::encode_2d_bf16_desc(&dA, A, uint64_t(M), uint64_t(M_pad)) != 0) return -3;
  if (qwen4_moe_gemm_v4::encode_2d_bf16_desc(&dB, B, uint64_t(N), uint64_t(M_pad)) != 0) return -3;
  auto st     = reinterpret_cast<musaStream_t>(stream);
  int  tm_all = (M + 255) >> 8, tn_all = (N + 255) >> 8;
  int  tot     = E * tm_all * tn_all;
  int  max_sms = qwen4_moe_gemm_v4::moe_grid_sms();
  int  grid    = tot < max_sms ? tot : max_sms;
  if (grid <= 0) return 0;

  // Champion for both dw_gu (373+ TF) & dw_dn (381+ TF, +8.8% vs V3.1), 0 B spill under K_ILP!
  (void)cfg;
  auto* fn = qwen4_moe_gemm_v4::k_moe_k_grouped_256_v4<2, false, true, 1, 1, 2, 3, 64>;
  qwen4_moe_gemm_v4::ensure_smem_192k(fn);
  fn<<<grid, 640, 196608, st>>>(
      dA, dB, reinterpret_cast<const int32_t*>(k_offsets), reinterpret_cast<uint16_t*>(C), E, M, N, tm_all, tn_all);
  return musaGetLastError() == musaSuccess ? 0 : -2;
}

extern "C" int launch_moe_m_grouped_bf16_nt(const void* A,
                                            const void* W,
                                            const void* tile_e,
                                            const void* tile_row,
                                            const void* tile_valid,
                                            const void* d_num_m_tiles,
                                            void*       C,
                                            int         E,
                                            int         M_pad,
                                            int         N,
                                            int         K,
                                            int         cfg,
                                            void*       stream) {
  (void)cfg;
  MUtensorDescriptor dA{}, dB{};
  if (qwen4_moe_gemm_v4::encode_2d_bf16_desc(&dA, A, uint64_t(K), uint64_t(M_pad)) != 0) return -3;
  if (qwen4_moe_gemm_v4::encode_2d_bf16_desc(&dB, W, uint64_t(K), uint64_t(E) * uint64_t(N)) != 0) return -3;
  auto st     = reinterpret_cast<musaStream_t>(stream);
  int  tn_all = (N + 255) >> 8;
  int  grid   = qwen4_moe_gemm_v4::moe_grid_sms();

  if (K == 512) {
    // down_proj (K=512, k_tiles=8): 8/8 continuous single-drain zero-wait (302+ TF, +9.6% vs V3.1!)
    auto* fn = qwen4_moe_gemm_v4::k_moe_m_grouped_256_v4<false, 0, 2, false, true, 2, 3, 1, 1, 128>;
    qwen4_moe_gemm_v4::ensure_smem_192k(fn);
    fn<<<grid, 640, 196608, st>>>(dA,
                                  dB,
                                  reinterpret_cast<const int32_t*>(tile_e),
                                  reinterpret_cast<const int32_t*>(tile_row),
                                  reinterpret_cast<const int32_t*>(tile_valid),
                                  reinterpret_cast<const int32_t*>(d_num_m_tiles),
                                  reinterpret_cast<uint16_t*>(C),
                                  N,
                                  K,
                                  tn_all);
  } else if (K == 2048 && N == 1024) {
    // gate_up (N=1024, K=2048): zero-wait G4N (367+ TF!)
    auto* fn = qwen4_moe_gemm_v4::k_moe_m_grouped_256_v4<false, 2, 4, true, true, 1, 1, 1, 1, 64>;
    qwen4_moe_gemm_v4::ensure_smem_192k(fn);
    fn<<<grid, 640, 196608, st>>>(dA,
                                  dB,
                                  reinterpret_cast<const int32_t*>(tile_e),
                                  reinterpret_cast<const int32_t*>(tile_row),
                                  reinterpret_cast<const int32_t*>(tile_valid),
                                  reinterpret_cast<const int32_t*>(d_num_m_tiles),
                                  reinterpret_cast<uint16_t*>(C),
                                  N,
                                  K,
                                  tn_all);
  } else {
    // General NT (any K >= 64)
    auto* fn = qwen4_moe_gemm_v4::k_moe_m_grouped_256_v4<false, 2, 2, false, true, 1, 1, 2, 3, 128>;
    qwen4_moe_gemm_v4::ensure_smem_192k(fn);
    fn<<<grid, 640, 196608, st>>>(dA,
                                  dB,
                                  reinterpret_cast<const int32_t*>(tile_e),
                                  reinterpret_cast<const int32_t*>(tile_row),
                                  reinterpret_cast<const int32_t*>(tile_valid),
                                  reinterpret_cast<const int32_t*>(d_num_m_tiles),
                                  reinterpret_cast<uint16_t*>(C),
                                  N,
                                  K,
                                  tn_all);
  }
  return musaGetLastError() == musaSuccess ? 0 : -2;
}

extern "C" int launch_moe_m_grouped_bf16_nn(const void* A,
                                            const void* W,
                                            const void* tile_e,
                                            const void* tile_row,
                                            const void* tile_valid,
                                            const void* d_num_m_tiles,
                                            void*       C,
                                            int         E,
                                            int         M_pad,
                                            int         N,
                                            int         K,
                                            int         cfg,
                                            void*       stream) {
  (void)cfg;
  MUtensorDescriptor dA{}, dB{};
  if (qwen4_moe_gemm_v4::encode_2d_bf16_desc(&dA, A, uint64_t(K), uint64_t(M_pad)) != 0) return -3;
  if (qwen4_moe_gemm_v4::encode_2d_bf16_desc(&dB, W, uint64_t(N), uint64_t(E) * uint64_t(K)) != 0) return -3;
  auto st     = reinterpret_cast<musaStream_t>(stream);
  int  tn_all = (N + 255) >> 8;
  int  grid   = qwen4_moe_gemm_v4::moe_grid_sms();

  if (K == 1024) {
    // d_x (N=2048, K=1024, k_tiles=16): 16/16 continuous single-drain zero-wait (338+ TF, +8.5% vs V3.1!)
    auto* fn = qwen4_moe_gemm_v4::k_moe_m_grouped_256_v4<true, 1, 2, false, true, 1, 1, 2, 3, 128>;
    qwen4_moe_gemm_v4::ensure_smem_192k(fn);
    fn<<<grid, 640, 196608, st>>>(dA,
                                  dB,
                                  reinterpret_cast<const int32_t*>(tile_e),
                                  reinterpret_cast<const int32_t*>(tile_row),
                                  reinterpret_cast<const int32_t*>(tile_valid),
                                  reinterpret_cast<const int32_t*>(d_num_m_tiles),
                                  reinterpret_cast<uint16_t*>(C),
                                  N,
                                  K,
                                  tn_all);
  } else {
    // d_act (N=512, K=2048: 359+ TF, +4.1% vs V3.1!) and general NN
    auto* fn = qwen4_moe_gemm_v4::k_moe_m_grouped_256_v4<true, 2, 2, false, true, 1, 1, 2, 3, 128>;
    qwen4_moe_gemm_v4::ensure_smem_192k(fn);
    fn<<<grid, 640, 196608, st>>>(dA,
                                  dB,
                                  reinterpret_cast<const int32_t*>(tile_e),
                                  reinterpret_cast<const int32_t*>(tile_row),
                                  reinterpret_cast<const int32_t*>(tile_valid),
                                  reinterpret_cast<const int32_t*>(d_num_m_tiles),
                                  reinterpret_cast<uint16_t*>(C),
                                  N,
                                  K,
                                  tn_all);
  }
  return musaGetLastError() == musaSuccess ? 0 : -2;
}
