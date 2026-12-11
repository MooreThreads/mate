// MP31 Production Blockwise FP8 Mode B (1, 1, 128) Wgrad GEMM — Pure MUSA C++ + LLVM IR
// ZERO .mubin / mudnn / muBLAS / muBLASLt / MATE / Triton GEMM dependencies.
//
// Architecture (strict 0 B register spill, 0 B static SMEM across ALL kernels):
//   - Core Engine: U3_B128_EALO (128-bit v4f_t sA/sB Producer + 4-warp bar 11 lockstep
//     + Early eb_Alo releasing A_lo 16 KiB TME ~1200 cycles early right after tce_wait_group(1))
//   - 177L Full-Burst Consumer: SOA 4-Plane rB (16x LMA_LD_B128_BST1, 64x FMUL_BST4_SRC1,
//     64x FMUL_BST4_SRC01, 0 U32_3, 0 64-bank conflicts)
//   - Divisible-Swath L2 Auto-Dispatch (zero shape hardcoding):
//       tm >= 2*tn -> GROUP=2 (e.g. FF0/QKV); else GROUP=3 (e.g. FF2/OUT)
//   - Zero-Tax 2-Kernel Split-Tail SK (main k_modeb_dp + k_modeb_tail_sk with full-tile stcs
//     fast-path + ~5us k_modeb_prep_tail_c when beta != 1.0, 0 bytes workspace VRAM)
//   - Epilogue: beta=1.0 PREBAR4 + __musa_stcs_v4i32; beta=0.0 __musa_stcs_v4i32; BF16 RNE __musa_stcs_i64
//   - Full Generality: TN & NT layouts, FP32 & BF16 outputs, arbitrary alpha/beta, arbitrary M/N
//     (k_modeb_gen TME fallback + k_modeb_unaligned zero-TME pure FP8 E4M3FN decode fallback),
//     1e-18 scale-underflow immune, true zero-block safe, K >= 128 (K % 128 == 0).

#include <musa.h>
#include <musa_runtime.h>

#include <cstdint>

namespace fp8_mode_b {

using v2i32_t    = int32_t __attribute__((vector_size(8)));
using v4i_t      = int32_t __attribute__((vector_size(16)));
using v4f_t      = float __attribute__((vector_size(16)));
using smem_ptr_t = void __attribute__((address_space(3)))*;
using smem_f32_t = float __attribute__((address_space(3)))*;
using smem_v4f_t = v4f_t __attribute__((address_space(3)))*;

constexpr int32_t kSG_16 = 1, kSS_256 = 3, kSL_256 = 1, kTCE_E4M3E4M3 = 5;

__device__ __forceinline__ uint32_t smem_to_u32(const void* p) {
  return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}
__device__ __forceinline__ smem_ptr_t u32_to_smem_ptr(uint32_t a) {
  return reinterpret_cast<smem_ptr_t>(static_cast<uint64_t>(a));
}
__device__ __forceinline__ smem_f32_t u32_to_smem_f32(uint32_t a) {
  return reinterpret_cast<smem_f32_t>(static_cast<uint64_t>(a));
}
__device__ __forceinline__ int32_t make_sqmma_desc_u32(uint32_t a, uint32_t ls, uint32_t sg) {
  return static_cast<int32_t>((a & 0x3FFFFu) | (ls << 18) | (sg << 21));
}
__device__ __forceinline__ int perm_rB_soa128(int p) {
  return ((p >> 5) << 5) + ((p & 7) << 2) + ((p & 31) >> 3);
}

__device__ __forceinline__ uint16_t f32_to_bf16_rne(float x) {
  uint32_t u = __float_as_uint(x);
  u += 0x7FFFu + ((u >> 16) & 1u);
  return static_cast<uint16_t>(u >> 16);
}
__device__ __forceinline__ uint32_t pack_bf16x2_rne(float a, float b) {
  uint32_t ua = __float_as_uint(a), ub = __float_as_uint(b);
  ua += 0x7FFFu + ((ua >> 16) & 1u);
  ub += 0x7FFFu + ((ub >> 16) & 1u);
  return (ua >> 16) | (ub & 0xFFFF0000u);
}
__device__ __forceinline__ float bf16_to_f32(uint16_t h) {
  return __uint_as_float(uint32_t(h) << 16);
}

__device__ __forceinline__ float fp8_e4m3fn_to_f32(uint8_t x) {
  uint32_t s = uint32_t(x & 0x80u) << 24;
  uint32_t e = (x >> 3) & 0xFu;
  uint32_t m = x & 0x7u;
  if (e == 0u) {
    if (m == 0u) return __uint_as_float(s);
    float v = float(m) * (1.0f / 512.0f);
    return s ? -v : v;
  }
  if (e == 15u && m == 7u) return __uint_as_float(s | 0x7FC00000u);
  return __uint_as_float(s | ((e + 120u) << 23) | (m << 20));
}

__device__ __forceinline__ void tme_ld_A_lo(
    uint32_t bar, uint32_t smem_u32, const MUtensorDescriptor* desc, int32_t mn, int32_t k) {
  uint64_t d64 = reinterpret_cast<uint64_t>(desc);
  __musa_tme_ld_tile_2d(bar,
                        u32_to_smem_ptr(smem_u32 + 0u),
                        d64,
                        v2i32_t{64, 128},
                        v2i32_t{mn + 0, k},
                        kSG_16,
                        kSS_256,
                        kSL_256,
                        128,
                        1,
                        3,
                        0);
  __musa_tme_ld_tile_2d(bar,
                        u32_to_smem_ptr(smem_u32 + 16384u),
                        d64,
                        v2i32_t{64, 128},
                        v2i32_t{mn + 128, k},
                        kSG_16,
                        kSS_256,
                        kSL_256,
                        128,
                        1,
                        3,
                        0);
}
__device__ __forceinline__ void tme_ld_A_hi(
    uint32_t bar, uint32_t smem_u32, const MUtensorDescriptor* desc, int32_t mn, int32_t k) {
  uint64_t d64 = reinterpret_cast<uint64_t>(desc);
  __musa_tme_ld_tile_2d(bar,
                        u32_to_smem_ptr(smem_u32 + 8192u),
                        d64,
                        v2i32_t{64, 128},
                        v2i32_t{mn + 64, k},
                        kSG_16,
                        kSS_256,
                        kSL_256,
                        128,
                        1,
                        3,
                        0);
  __musa_tme_ld_tile_2d(bar,
                        u32_to_smem_ptr(smem_u32 + 24576u),
                        d64,
                        v2i32_t{64, 128},
                        v2i32_t{mn + 192, k},
                        kSG_16,
                        kSS_256,
                        kSL_256,
                        128,
                        1,
                        3,
                        0);
}
__device__ __forceinline__ void tme_ld_B(
    uint32_t bar, uint32_t smem_u32, const MUtensorDescriptor* desc, int32_t mn, int32_t k) {
  uint64_t d64 = reinterpret_cast<uint64_t>(desc);
  __musa_tme_ld_tile_2d(bar,
                        u32_to_smem_ptr(smem_u32 + 0u),
                        d64,
                        v2i32_t{128, 128},
                        v2i32_t{mn + 0, k},
                        kSG_16,
                        kSS_256,
                        kSL_256,
                        128,
                        2,
                        2,
                        0);
  __musa_tme_ld_tile_2d(bar,
                        u32_to_smem_ptr(smem_u32 + 16384u),
                        d64,
                        v2i32_t{128, 128},
                        v2i32_t{mn + 128, k},
                        kSG_16,
                        kSS_256,
                        kSL_256,
                        128,
                        2,
                        2,
                        0);
}
template <bool TN_MODE, bool IS_A>
__device__ __forceinline__ void tme_ld_gen(
    uint32_t bar, uint32_t smem_u32, const MUtensorDescriptor* desc, int32_t mn, int32_t k) {
  uint64_t d64 = reinterpret_cast<uint64_t>(desc);
  if constexpr (!TN_MODE) {
    __musa_tme_ld_tile_2d(bar,
                          u32_to_smem_ptr(smem_u32),
                          d64,
                          v2i32_t{128, 256},
                          v2i32_t{k, mn},
                          kSG_16,
                          kSS_256,
                          kSL_256,
                          128,
                          IS_A ? 1 : 2,
                          IS_A ? 3 : 2,
                          0);
  } else if constexpr (IS_A) {
    tme_ld_A_lo(bar, smem_u32, desc, mn, k);
    tme_ld_A_hi(bar, smem_u32, desc, mn, k);
  } else {
    tme_ld_B(bar, smem_u32, desc, mn, k);
  }
}

template <int GROUP>
__device__ __forceinline__ void decode_serp(int idx, int tm_all, int tn_all, int& tm, int& tn) {
  int gs = GROUP * tn_all, gid = idx / gs, fm = gid * GROUP, rem = tm_all - fm, cg = rem < GROUP ? rem : GROUP,
      ig = idx - gid * gs;
  int tr = ig / cg;
  tm     = fm + (ig - tr * cg);
  tn     = (gid & 1) ? (tn_all - 1 - tr) : tr;
}

static inline int encode_2d_fp8(MUtensorDescriptor* desc, const void* ptr, int mn, int K, bool tn_mode) {
  if (tn_mode) {
    uint64_t gdim[2] = {uint64_t(mn), uint64_t(K)}, gstr[1] = {uint64_t(mn)};
    return int(muTensorDescriptorEncode(desc,
                                        MU_TENSOR_DESCRIPTOR_DATA_TYPE_UINT8,
                                        2,
                                        const_cast<void*>(ptr),
                                        gdim,
                                        gstr,
                                        MU_TENSOR_DESCRIPTOR_INTERLEAVE_NONE,
                                        0ULL));
  } else {
    uint64_t gdim[2] = {uint64_t(K), uint64_t(mn)}, gstr[1] = {uint64_t(K)};
    return int(muTensorDescriptorEncode(desc,
                                        MU_TENSOR_DESCRIPTOR_DATA_TYPE_UINT8,
                                        2,
                                        const_cast<void*>(ptr),
                                        gdim,
                                        gstr,
                                        MU_TENSOR_DESCRIPTOR_INTERLEAVE_NONE,
                                        0ULL));
  }
}

__device__ __forceinline__ void do_scale_soa(int32_t acc[64], smem_f32_t my_ra, int ra_off, smem_v4f_t my_rb) {
  v4f_t rb0 = my_rb[0], rb1 = my_rb[8], rb2 = my_rb[16], rb3 = my_rb[24];
#pragma unroll
  for (int m16 = 0; m16 < 4; ++m16) {
    float rA = my_ra[ra_off + m16 * 16];
    v4f_t s0 = v4f_t{rA * rb0[0], rA * rb0[1], rA * rb0[2], rA * rb0[3]};
    v4f_t s1 = v4f_t{rA * rb1[0], rA * rb1[1], rA * rb1[2], rA * rb1[3]};
    v4f_t s2 = v4f_t{rA * rb2[0], rA * rb2[1], rA * rb2[2], rA * rb2[3]};
    v4f_t s3 = v4f_t{rA * rb3[0], rA * rb3[1], rA * rb3[2], rA * rb3[3]};
#pragma unroll
    for (int j = 0; j < 4; ++j) acc[m16 * 16 + 0 + j] = __float_as_int(__int_as_float(acc[m16 * 16 + 0 + j]) * s0[j]);
#pragma unroll
    for (int j = 0; j < 4; ++j) acc[m16 * 16 + 4 + j] = __float_as_int(__int_as_float(acc[m16 * 16 + 4 + j]) * s1[j]);
#pragma unroll
    for (int j = 0; j < 4; ++j) acc[m16 * 16 + 8 + j] = __float_as_int(__int_as_float(acc[m16 * 16 + 8 + j]) * s2[j]);
#pragma unroll
    for (int j = 0; j < 4; ++j) acc[m16 * 16 + 12 + j] = __float_as_int(__int_as_float(acc[m16 * 16 + 12 + j]) * s3[j]);
  }
}

// ============================================================================
// 1. Tail C Prep Kernel (~5 us, 0 B workspace VRAM, only runs when Split-Tail && beta != 1.0)
// ============================================================================
template <int GROUP>
__global__ void k_modeb_prep_tail_c(
    float* __restrict__ C, int M, int N, int tm_all, int tn_all, int dp_tiles, float beta) {
  int tile_idx = dp_tiles + int(blockIdx.x);
  int tm, tn;
  decode_serp<GROUP>(tile_idx, tm_all, tn_all, tm, tn);
  int   m_off = tm * 256, n_off = tn * 256;
  v4i_t z4 = v4i_t{0, 0, 0, 0};
  for (int idx4 = int(threadIdx.x); idx4 < 16384; idx4 += int(blockDim.x)) {
    int row = m_off + (idx4 >> 6), col = n_off + ((idx4 & 63) * 4);
    if (row < M && col < N) {
      float* gp = C + int64_t(row) * int64_t(N) + col;
      if (beta == 0.0f) {
        __musa_stcs_v4i32(z4, reinterpret_cast<v4i_t*>(gp));
      } else {
        v4f_t o = *reinterpret_cast<const v4f_t*>(gp);
        v4f_t v = v4f_t{beta * o[0], beta * o[1], beta * o[2], beta * o[3]};
        __musa_stcs_v4i32(*reinterpret_cast<const v4i_t*>(&v), reinterpret_cast<v4i_t*>(gp));
      }
    }
  }
}

// ============================================================================
// 2. Champion TN Fast-Path DP Kernel (U3_B128_EALO + SOA 177L + G2/G3)
//    OUT_MODE: 0 = FP32 beta=0.0 (stcs), 1 = FP32 beta=1.0 (PREBAR4+stcs), 2 = BF16 (RNE+stcs_i64)
// ============================================================================
template <int GROUP, int OUT_MODE>
__global__ __launch_bounds__(640, 1) void k_modeb_dp(const __grid_constant__ MUtensorDescriptor dA,
                                                     const __grid_constant__ MUtensorDescriptor dB,
                                                     const float* __restrict__ sA,
                                                     const float* __restrict__ sB,
                                                     void* __restrict__ C_raw,
                                                     int   M,
                                                     int   N,
                                                     int   K,
                                                     int   tm_all,
                                                     int   tn_all,
                                                     int   tot_tiles,
                                                     float alpha,
                                                     float beta) {
  __musa_async_bar_record(17);
  extern __shared__ __align__(256) uint8_t smem[];
  const uint32_t                           base    = smem_to_u32(smem);
  constexpr uint32_t                       kRBHalf = 128u, kRStage = 768u;
  smem_f32_t                               smem_r   = u32_to_smem_f32(base + 131072u);
  smem_f32_t                               smem_fin = u32_to_smem_f32(base + 139264u);

  const int tid = int(threadIdx.x), warp_id = tid >> 5, sq = tid >> 7, tid_s = tid & 127;
  const int k_tiles = K >> 7, b = int(blockIdx.x), G = int(gridDim.x);

  if (warp_id == 0) {
    __musa_async_init_arrival(1u, 1u, 0u);
    __musa_async_init_arrival(2u, 1u, 0u);
    __musa_async_init_arrival(9u, 4u, 0u);
    __musa_async_init_arrival(10u, 4u, 0u);
    __musa_async_init_arrival(11u, 4u, 0u);
    __musa_async_init_arrival(3u, 16u, 0u);
    __musa_async_init_arrival(4u, 16u, 0u);
    __musa_async_init_arrival(5u, 16u, 0u);
    __musa_async_init_arrival(8u, 16u, 0u);
    __musa_async_init_arrival(7u, 20u, 0u);
    __musa_async_init_arrival(12u, 4u, 0u);
    __musa_async_init_arrival(13u, 4u, 0u);
    __musa_async_init_arrival(14u, 4u, 0u);
    __musa_async_init_arrival(15u, 4u, 0u);
  }
  __syncthreads();

  if (sq == 4) {
    int      p_tid = tid_s;
    uint32_t pph = 1u, wph = 0u, tph = 0u;
    int      ps = 0;

    const bool is_sA  = (p_tid < 64);
    const int  q      = p_tid & 63;
    const bool is_hi  = ((q & 16) != 0);
    const int  b_half = q >> 5;
    const int  dst_b0 = perm_rB_soa128((q & 31) * 4);

    for (int tile_idx = b; tile_idx < tot_tiles; tile_idx += G) {
      int tm, tn;
      decode_serp<GROUP>(tile_idx, tm_all, tn_all, tm, tn);
      int m_off = tm * 256, n_off = tn * 256;
      int elem_off = is_sA ? ((m_off + q * 4 < M) ? (m_off + q * 4) : 0) : ((n_off + q * 4 < N) ? (n_off + q * 4) : 0);
      const float*  base_ptr = is_sA ? (sA + elem_off) : (sB + elem_off);
      const int64_t stride   = is_sA ? int64_t(M) : int64_t(N);

      v4f_t s_p = *reinterpret_cast<const v4f_t*>(base_ptr);
#pragma unroll
      for (int j = 0; j < 4; ++j)
        if (s_p[j] == 0.f) s_p[j] = 1.f;
      v4f_t sb_hi = s_p, rb_prev = v4f_t{1.f, 1.f, 1.f, 1.f};

      auto ws_b128 = [&](int      k,
                         uint32_t ph,
                         uint32_t fb_id,
                         uint32_t eb_id,
                         uint32_t eb_alo_id,
                         uint32_t sb_id,
                         uint32_t ab_off,
                         uint32_t r_off) __attribute__((always_inline)) {
        int   kn   = (k + 1 < k_tiles) ? (k + 1) : k;
        int   k_rd = (is_sA && is_hi) ? k : kn;
        v4f_t raw  = *reinterpret_cast<const v4f_t*>(base_ptr + int64_t(k_rd) * stride);
        v4f_t s_c;
#pragma unroll
        for (int j = 0; j < 4; ++j) s_c[j] = (raw[j] == 0.f) ? s_p[j] : raw[j];
        v4f_t v_hi = rb_prev;
        sb_hi      = s_p;
        v4f_t v_r;
#pragma unroll
        for (int j = 0; j < 4; ++j) v_r[j] = s_p[j] * __frcp_rn(s_c[j]);
        s_p     = s_c;
        rb_prev = v_r;

        __musa_async_arrive_none_phaseid(11u);
        __musa_async_wait(11u, wph);
        wph ^= 1u;
        if (warp_id == 16) {
          __musa_async_wait(eb_alo_id, ph);
          __musa_async_add_trans(fb_id, 16384u);
          tme_ld_A_lo(fb_id, base + ab_off, &dA, m_off, k * 128);
        }
        __musa_async_wait(eb_id, ph);
        if (warp_id == 16) {
          __musa_async_add_trans(fb_id, 49152u);
          __musa_async_arrive_none_phaseid(fb_id);
          tme_ld_A_hi(fb_id, base + ab_off, &dA, m_off, k * 128);
          tme_ld_B(fb_id, base + ab_off + 32768u, &dB, n_off, k * 128);
        }

        smem_f32_t sr = smem_r + r_off;
        if (is_sA) {
          *reinterpret_cast<smem_v4f_t>(sr + q * 4) = v_r;
        } else {
          smem_f32_t sr_lo = sr + 256u + uint32_t(b_half) * kRBHalf + uint32_t(dst_b0);
          smem_f32_t sr_hi = sr_lo + 2u * kRBHalf;
#pragma unroll
          for (int j = 0; j < 4; ++j) {
            sr_lo[j * 4] = v_r[j];
            sr_hi[j * 4] = v_hi[j];
          }
        }
        if (k == k_tiles - 1) {
          if (is_sA) {
            *reinterpret_cast<smem_v4f_t>(smem_fin + q * 4) = s_p;
          } else {
            v4f_t fin_b = v4f_t{sb_hi[0] * alpha, sb_hi[1] * alpha, sb_hi[2] * alpha, sb_hi[3] * alpha};
            *reinterpret_cast<smem_v4f_t>(smem_fin + 256 + q * 4) = fin_b;
          }
        }
        __threadfence_block();
        __musa_async_arrive_none_phaseid(sb_id);
      };

      int k = 0;
      if (ps == 1 && k < k_tiles) {
        ws_b128(k, pph, 2u, 4u, 8u, 10u, 65536u, kRStage);
        ps = 0;
        pph ^= 1u;
        ++k;
      }
#pragma unroll 1
      for (; k + 1 < k_tiles; k += 2) {
        ws_b128(k, pph, 1u, 3u, 5u, 9u, 0u, 0u);
        ws_b128(k + 1, pph, 2u, 4u, 8u, 10u, 65536u, kRStage);
        pph ^= 1u;
      }
      if (k < k_tiles) {
        ws_b128(k, pph, 1u, 3u, 5u, 9u, 0u, 0u);
        ps = 1;
      }
      __musa_async_arrive_none_phaseid(7u);
      __musa_async_wait(7u, tph);
      tph ^= 1u;
    }
    return;
  }

  int     sm = sq >> 1, sn = sq & 1, lr = tid_s >> 3, lc = tid_s & 7;
  int32_t dA0_lo = make_sqmma_desc_u32(base + 0u + uint32_t(sm) * 16384u, 4u, 1u);
  int32_t dA0_hi = dA0_lo + 8192;
  int32_t dB0    = make_sqmma_desc_u32(base + 32768u + uint32_t(sn) * 16384u, 5u, 1u);
  int32_t dA1_lo = dA0_lo + 65536, dA1_hi = dA0_hi + 65536, dB1 = dB0 + 65536;

  smem_f32_t my_ra_s0  = smem_r + 0u + uint32_t(sm * 128 + lr);
  smem_f32_t my_ra_s1  = smem_r + kRStage + uint32_t(sm * 128 + lr);
  smem_v4f_t my_rbl_s0 = reinterpret_cast<smem_v4f_t>(smem_r + 0u + 256u + uint32_t(sn * 128 + lc * 4));
  smem_v4f_t my_rbh_s0 = reinterpret_cast<smem_v4f_t>(smem_r + 0u + 256u + uint32_t((2 + sn) * 128 + lc * 4));
  smem_v4f_t my_rbl_s1 = reinterpret_cast<smem_v4f_t>(smem_r + kRStage + 256u + uint32_t(sn * 128 + lc * 4));
  smem_v4f_t my_rbh_s1 = reinterpret_cast<smem_v4f_t>(smem_r + kRStage + 256u + uint32_t((2 + sn) * 128 + lc * 4));

  uint32_t cph = 0u, tph = 0u;
  int      cs = 0;

  for (int tile_idx = b; tile_idx < tot_tiles; tile_idx += G) {
    int32_t acc_lo[64], acc_hi[64];
#pragma unroll
    for (int i = 0; i < 64; ++i) {
      acc_lo[i] = 0;
      acc_hi[i] = 0;
    }

    auto c_step = [&](uint32_t   ph,
                      uint32_t   fb_id,
                      uint32_t   sb_id,
                      uint32_t   eb_alo_id,
                      uint32_t   eb_id,
                      int32_t&   dAlo,
                      int32_t&   dAhi,
                      int32_t&   dBs,
                      smem_f32_t my_ra,
                      smem_v4f_t my_rbl,
                      smem_v4f_t my_rbh) __attribute__((always_inline)) {
      __musa_async_wait(fb_id, ph);
      __musa_async_wait(sb_id, ph);
      __musa_sqmma_m64n128_mma(acc_lo, &dAlo, &dBs, acc_lo, 1, 0, 0, 0, 1, 0, 128, kTCE_E4M3E4M3);
      __musa_tce_commit_group();
      do_scale_soa(acc_hi, my_ra, 64, my_rbh);
      __musa_sqmma_m64n128_mma(acc_hi, &dAhi, &dBs, acc_hi, 1, 0, 0, 0, 1, 0, 128, kTCE_E4M3E4M3);
      __musa_tce_commit_group();
      __musa_tce_wait_group(1);
      __musa_async_arrive_none_phaseid(eb_alo_id);
      do_scale_soa(acc_lo, my_ra, 0, my_rbl);
      __musa_tce_wait_group(0);
      __musa_async_arrive_none_phaseid(eb_id);
    };

    int k = 0;
    if (cs == 1 && k < k_tiles) {
      c_step(cph, 2u, 10u, 8u, 4u, dA1_lo, dA1_hi, dB1, my_ra_s1, my_rbl_s1, my_rbh_s1);
      cs = 0;
      cph ^= 1u;
      ++k;
    }
#pragma unroll 1
    for (; k + 1 < k_tiles; k += 2) {
      c_step(cph, 1u, 9u, 5u, 3u, dA0_lo, dA0_hi, dB0, my_ra_s0, my_rbl_s0, my_rbh_s0);
      c_step(cph, 2u, 10u, 8u, 4u, dA1_lo, dA1_hi, dB1, my_ra_s1, my_rbl_s1, my_rbh_s1);
      cph ^= 1u;
    }
    if (k < k_tiles) {
      c_step(cph, 1u, 9u, 5u, 3u, dA0_lo, dA0_hi, dB0, my_ra_s0, my_rbl_s0, my_rbh_s0);
      cs = 1;
    }

    uint32_t epi_base = base + 143360u + uint32_t(sq) * 8704u;
    uint32_t epi_bar = 12u + uint32_t(sq), epi_ph = 0u;
    int      tm, tn;
    decode_serp<GROUP>(tile_idx, tm_all, tn_all, tm, tn);
    int        m_off = tm * 256, n_off = tn * 256, sn_base = n_off + sn * 128;
    smem_f32_t fin_a = smem_fin + uint32_t(sm * 128 + lr), fin_b = smem_fin + 256u + uint32_t(sn * 128 + lc);
    smem_f32_t epi_f32 = u32_to_smem_f32(epi_base);
    int        r4 = tid_s >> 5, c4 = (tid_s & 31) * 4;

    auto flush16 = [&](const int32_t acc[64], int m_local_base, int m_base_idx) __attribute__((always_inline)) {
#pragma unroll
      for (int m16 = 0; m16 < 4; ++m16) {
        float      sa  = fin_a[(m_base_idx + m16) * 16];
        smem_f32_t dst = epi_f32 + lr * 136 + lc;
#pragma unroll
        for (int c = 0; c < 16; ++c) dst[c * 8] = (__int_as_float(acc[m16 * 16 + c]) * sa) * fin_b[c * 8];
        __threadfence_block();

        if constexpr (OUT_MODE == 1) {
          float* C  = reinterpret_cast<float*>(C_raw);
          int    r0 = m_off + m_local_base + m16 * 16 + r4;
          int    r1 = r0 + 4, r2 = r0 + 8, r3 = r0 + 12;
          bool   col_ok = (sn_base + c4) < N;
          float* gp0    = C + int64_t(r0) * int64_t(N) + sn_base + c4;
          float* gp1    = gp0 + int64_t(4) * int64_t(N);
          float* gp2    = gp0 + int64_t(8) * int64_t(N);
          float* gp3    = gp0 + int64_t(12) * int64_t(N);
          v4f_t  o0     = (col_ok && r0 < M) ? *reinterpret_cast<const v4f_t*>(gp0) : v4f_t{0, 0, 0, 0};
          v4f_t  o1     = (col_ok && r1 < M) ? *reinterpret_cast<const v4f_t*>(gp1) : v4f_t{0, 0, 0, 0};
          v4f_t  o2     = (col_ok && r2 < M) ? *reinterpret_cast<const v4f_t*>(gp2) : v4f_t{0, 0, 0, 0};
          v4f_t  o3     = (col_ok && r3 < M) ? *reinterpret_cast<const v4f_t*>(gp3) : v4f_t{0, 0, 0, 0};
          __musa_async_arrive_none_phaseid(epi_bar);
          __musa_async_wait(epi_bar, epi_ph);
          epi_ph ^= 1u;
          if (col_ok) {
            if (r0 < M) {
              v4f_t v = *reinterpret_cast<smem_v4f_t>(epi_f32 + (0 + r4) * 136 + c4);
              v       = v4f_t{v[0] + o0[0], v[1] + o0[1], v[2] + o0[2], v[3] + o0[3]};
              __musa_stcs_v4i32(*reinterpret_cast<const v4i_t*>(&v), reinterpret_cast<v4i_t*>(gp0));
            }
            if (r1 < M) {
              v4f_t v = *reinterpret_cast<smem_v4f_t>(epi_f32 + (4 + r4) * 136 + c4);
              v       = v4f_t{v[0] + o1[0], v[1] + o1[1], v[2] + o1[2], v[3] + o1[3]};
              __musa_stcs_v4i32(*reinterpret_cast<const v4i_t*>(&v), reinterpret_cast<v4i_t*>(gp1));
            }
            if (r2 < M) {
              v4f_t v = *reinterpret_cast<smem_v4f_t>(epi_f32 + (8 + r4) * 136 + c4);
              v       = v4f_t{v[0] + o2[0], v[1] + o2[1], v[2] + o2[2], v[3] + o2[3]};
              __musa_stcs_v4i32(*reinterpret_cast<const v4i_t*>(&v), reinterpret_cast<v4i_t*>(gp2));
            }
            if (r3 < M) {
              v4f_t v = *reinterpret_cast<smem_v4f_t>(epi_f32 + (12 + r4) * 136 + c4);
              v       = v4f_t{v[0] + o3[0], v[1] + o3[1], v[2] + o3[2], v[3] + o3[3]};
              __musa_stcs_v4i32(*reinterpret_cast<const v4i_t*>(&v), reinterpret_cast<v4i_t*>(gp3));
            }
          }
        } else if constexpr (OUT_MODE == 2) {
          uint16_t* C  = reinterpret_cast<uint16_t*>(C_raw);
          int       r8 = tid_s >> 4, c8 = (tid_s & 15) * 8;
          __musa_async_arrive_none_phaseid(epi_bar);
          __musa_async_wait(epi_bar, epi_ph);
          epi_ph ^= 1u;
#pragma unroll
          for (int rr = 0; rr < 16; rr += 8) {
            int row = m_off + m_local_base + m16 * 16 + rr + r8;
            if (row < M && (sn_base + c8) < N) {
              v4f_t     v0 = *reinterpret_cast<smem_v4f_t>(epi_f32 + (rr + r8) * 136 + c8);
              v4f_t     v1 = *reinterpret_cast<smem_v4f_t>(epi_f32 + (rr + r8) * 136 + c8 + 4);
              v4i_t     pk = v4i_t{int32_t(pack_bf16x2_rne(v0[0], v0[1])),
                               int32_t(pack_bf16x2_rne(v0[2], v0[3])),
                               int32_t(pack_bf16x2_rne(v1[0], v1[1])),
                               int32_t(pack_bf16x2_rne(v1[2], v1[3]))};
              uint16_t* gp = C + int64_t(row) * int64_t(N) + sn_base + c8;
              __musa_stcs_v4i32(pk, reinterpret_cast<v4i_t*>(gp));
            }
          }
        } else {
          float* C = reinterpret_cast<float*>(C_raw);
          __musa_async_arrive_none_phaseid(epi_bar);
          __musa_async_wait(epi_bar, epi_ph);
          epi_ph ^= 1u;
#pragma unroll
          for (int rr = 0; rr < 16; rr += 4) {
            int row = m_off + m_local_base + m16 * 16 + rr + r4;
            if (row < M && (sn_base + c4) < N) {
              v4f_t  v  = *reinterpret_cast<smem_v4f_t>(epi_f32 + (rr + r4) * 136 + c4);
              float* gp = C + int64_t(row) * int64_t(N) + sn_base + c4;
              __musa_stcs_v4i32(*reinterpret_cast<const v4i_t*>(&v), reinterpret_cast<v4i_t*>(gp));
            }
          }
        }
        __musa_async_arrive_none_phaseid(epi_bar);
        __musa_async_wait(epi_bar, epi_ph);
        epi_ph ^= 1u;
      }
    };
    flush16(acc_lo, sm * 128, 0);
    flush16(acc_hi, sm * 128 + 64, 4);
    __musa_async_arrive_none_phaseid(7u);
    __musa_async_wait(7u, tph);
    tph ^= 1u;
  }
}

// ============================================================================
// 3. Dedicated 0B-Spill B128_EALO Tail Stream-K Kernel (with full-tile stcs fast-path!)
// ============================================================================
template <int GROUP>
__global__ __launch_bounds__(640, 1) void k_modeb_tail_sk(const __grid_constant__ MUtensorDescriptor dA,
                                                          const __grid_constant__ MUtensorDescriptor dB,
                                                          const float* __restrict__ sA,
                                                          const float* __restrict__ sB,
                                                          float* __restrict__ C,
                                                          int   M,
                                                          int   N,
                                                          int   K,
                                                          int   tm_all,
                                                          int   tn_all,
                                                          int   dp_tiles,
                                                          int   rem_tiles,
                                                          float alpha) {
  __musa_async_bar_record(17);
  extern __shared__ __align__(256) uint8_t smem[];
  const uint32_t                           base    = smem_to_u32(smem);
  constexpr uint32_t                       kRBHalf = 128u, kRStage = 768u;
  smem_f32_t                               smem_r   = u32_to_smem_f32(base + 131072u);
  smem_f32_t                               smem_fin = u32_to_smem_f32(base + 139264u);

  const int tid = int(threadIdx.x), warp_id = tid >> 5, sq = tid >> 7, tid_s = tid & 127;
  const int k_tiles = K >> 7, b = int(blockIdx.x), G = int(gridDim.x);

  if (warp_id == 0) {
    __musa_async_init_arrival(1u, 1u, 0u);
    __musa_async_init_arrival(2u, 1u, 0u);
    __musa_async_init_arrival(9u, 4u, 0u);
    __musa_async_init_arrival(10u, 4u, 0u);
    __musa_async_init_arrival(11u, 4u, 0u);
    __musa_async_init_arrival(3u, 16u, 0u);
    __musa_async_init_arrival(4u, 16u, 0u);
    __musa_async_init_arrival(5u, 16u, 0u);
    __musa_async_init_arrival(8u, 16u, 0u);
    __musa_async_init_arrival(7u, 20u, 0u);
    __musa_async_init_arrival(12u, 4u, 0u);
    __musa_async_init_arrival(13u, 4u, 0u);
    __musa_async_init_arrival(14u, 4u, 0u);
    __musa_async_init_arrival(15u, 4u, 0u);
  }
  __syncthreads();

  int total_iters = rem_tiles * k_tiles;
  int it_start    = (b * total_iters) / G;
  int it_end      = ((b + 1) * total_iters) / G;
  if (it_start >= it_end) return;

  if (sq == 4) {
    int        p_tid = tid_s;
    uint32_t   pph = 1u, wph = 0u, tph = 0u;
    int        ps     = 0;
    const bool is_sA  = (p_tid < 64);
    const int  q      = p_tid & 63;
    const bool is_hi  = ((q & 16) != 0);
    const int  b_half = q >> 5;
    const int  dst_b0 = perm_rB_soa128((q & 31) * 4);
    int        cur    = it_start;
    while (cur < it_end) {
      int rel_tile = cur / k_tiles;
      int k_beg    = cur - rel_tile * k_tiles;
      int t_end    = (rel_tile + 1) * k_tiles;
      int k_end    = (it_end < t_end ? it_end : t_end) - rel_tile * k_tiles;
      int n_k      = k_end - k_beg;
      int tm, tn;
      decode_serp<GROUP>(dp_tiles + rel_tile, tm_all, tn_all, tm, tn);
      int m_off = tm * 256, n_off = tn * 256;
      int elem_off = is_sA ? ((m_off + q * 4 < M) ? (m_off + q * 4) : 0) : ((n_off + q * 4 < N) ? (n_off + q * 4) : 0);
      const float*  base_ptr = is_sA ? (sA + elem_off) : (sB + elem_off);
      const int64_t stride   = is_sA ? int64_t(M) : int64_t(N);
      v4f_t         s_p      = *reinterpret_cast<const v4f_t*>(base_ptr + int64_t(k_beg) * stride);
#pragma unroll
      for (int j = 0; j < 4; ++j)
        if (s_p[j] == 0.f) s_p[j] = 1.f;
      v4f_t sb_hi = s_p, rb_prev = v4f_t{1.f, 1.f, 1.f, 1.f};
      auto  ws_sk = [&](int      j,
                       uint32_t ph,
                       uint32_t fb_id,
                       uint32_t eb_id,
                       uint32_t eb_alo_id,
                       uint32_t sb_id,
                       uint32_t ab_off,
                       uint32_t r_off) __attribute__((always_inline)) {
        int   gk = k_beg + j, gkn = (j + 1 < n_k) ? (gk + 1) : gk;
        v4f_t raw = *reinterpret_cast<const v4f_t*>(base_ptr + int64_t((is_sA && is_hi) ? gk : gkn) * stride);
        v4f_t s_c;
#pragma unroll
        for (int c = 0; c < 4; ++c) s_c[c] = (raw[c] == 0.f) ? s_p[c] : raw[c];
        v4f_t v_hi = rb_prev;
        sb_hi      = s_p;
        v4f_t v_r;
#pragma unroll
        for (int c = 0; c < 4; ++c) v_r[c] = s_p[c] * __frcp_rn(s_c[c]);
        s_p     = s_c;
        rb_prev = v_r;
        __musa_async_arrive_none_phaseid(11u);
        __musa_async_wait(11u, wph);
        wph ^= 1u;
        if (warp_id == 16) {
          __musa_async_wait(eb_alo_id, ph);
          __musa_async_add_trans(fb_id, 16384u);
          tme_ld_A_lo(fb_id, base + ab_off, &dA, m_off, gk * 128);
        }
        __musa_async_wait(eb_id, ph);
        if (warp_id == 16) {
          __musa_async_add_trans(fb_id, 49152u);
          __musa_async_arrive_none_phaseid(fb_id);
          tme_ld_A_hi(fb_id, base + ab_off, &dA, m_off, gk * 128);
          tme_ld_B(fb_id, base + ab_off + 32768u, &dB, n_off, gk * 128);
        }
        smem_f32_t sr = smem_r + r_off;
        if (is_sA)
          *reinterpret_cast<smem_v4f_t>(sr + q * 4) = v_r;
        else {
          smem_f32_t sr_lo = sr + 256u + uint32_t(b_half) * kRBHalf + uint32_t(dst_b0), sr_hi = sr_lo + 2u * kRBHalf;
#pragma unroll
          for (int c = 0; c < 4; ++c) {
            sr_lo[c * 4] = v_r[c];
            sr_hi[c * 4] = v_hi[c];
          }
        }
        if (j == n_k - 1) {
          if (is_sA)
            *reinterpret_cast<smem_v4f_t>(smem_fin + q * 4) = s_p;
          else {
            v4f_t fin_b = v4f_t{sb_hi[0] * alpha, sb_hi[1] * alpha, sb_hi[2] * alpha, sb_hi[3] * alpha};
            *reinterpret_cast<smem_v4f_t>(smem_fin + 256 + q * 4) = fin_b;
          }
        }
        __threadfence_block();
        __musa_async_arrive_none_phaseid(sb_id);
      };
      int j = 0;
      if (ps == 1 && j < n_k) {
        ws_sk(j, pph, 2u, 4u, 8u, 10u, 65536u, kRStage);
        ps = 0;
        pph ^= 1u;
        ++j;
      }
#pragma unroll 1
      for (; j + 1 < n_k; j += 2) {
        ws_sk(j, pph, 1u, 3u, 5u, 9u, 0u, 0u);
        ws_sk(j + 1, pph, 2u, 4u, 8u, 10u, 65536u, kRStage);
        pph ^= 1u;
      }
      if (j < n_k) {
        ws_sk(j, pph, 1u, 3u, 5u, 9u, 0u, 0u);
        ps = 1;
      }
      __musa_async_arrive_none_phaseid(7u);
      __musa_async_wait(7u, tph);
      tph ^= 1u;
      cur += n_k;
    }
    return;
  }

  int        sm = sq >> 1, sn = sq & 1, lr = tid_s >> 3, lc = tid_s & 7;
  int32_t    dA0_lo = make_sqmma_desc_u32(base + 0u + uint32_t(sm) * 16384u, 4u, 1u), dA0_hi = dA0_lo + 8192;
  int32_t    dB0    = make_sqmma_desc_u32(base + 32768u + uint32_t(sn) * 16384u, 5u, 1u);
  int32_t    dA1_lo = dA0_lo + 65536, dA1_hi = dA0_hi + 65536, dB1 = dB0 + 65536;
  smem_f32_t my_ra_s0 = smem_r + 0u + uint32_t(sm * 128 + lr), my_ra_s1 = smem_r + kRStage + uint32_t(sm * 128 + lr);
  smem_v4f_t my_rbl_s0 = reinterpret_cast<smem_v4f_t>(smem_r + 256u + uint32_t(sn * 128 + lc * 4));
  smem_v4f_t my_rbh_s0 = reinterpret_cast<smem_v4f_t>(smem_r + 256u + uint32_t((2 + sn) * 128 + lc * 4));
  smem_v4f_t my_rbl_s1 = reinterpret_cast<smem_v4f_t>(smem_r + kRStage + 256u + uint32_t(sn * 128 + lc * 4));
  smem_v4f_t my_rbh_s1 = reinterpret_cast<smem_v4f_t>(smem_r + kRStage + 256u + uint32_t((2 + sn) * 128 + lc * 4));
  uint32_t   cph = 0u, tph = 0u;
  int        cs = 0, cur = it_start;
  while (cur < it_end) {
    int     rel_tile = cur / k_tiles;
    int     k_beg    = cur - rel_tile * k_tiles;
    int     t_end    = (rel_tile + 1) * k_tiles;
    int     k_end    = (it_end < t_end ? it_end : t_end) - rel_tile * k_tiles;
    int     n_k      = k_end - k_beg;
    int32_t acc_lo[64], acc_hi[64];
#pragma unroll
    for (int i = 0; i < 64; ++i) {
      acc_lo[i] = 0;
      acc_hi[i] = 0;
    }
    auto c_step = [&](uint32_t   ph,
                      uint32_t   fb_id,
                      uint32_t   sb_id,
                      uint32_t   eb_alo_id,
                      uint32_t   eb_id,
                      int32_t&   dAlo,
                      int32_t&   dAhi,
                      int32_t&   dBs,
                      smem_f32_t my_ra,
                      smem_v4f_t my_rbl,
                      smem_v4f_t my_rbh) __attribute__((always_inline)) {
      __musa_async_wait(fb_id, ph);
      __musa_async_wait(sb_id, ph);
      __musa_sqmma_m64n128_mma(acc_lo, &dAlo, &dBs, acc_lo, 1, 0, 0, 0, 1, 0, 128, kTCE_E4M3E4M3);
      __musa_tce_commit_group();
      do_scale_soa(acc_hi, my_ra, 64, my_rbh);
      __musa_sqmma_m64n128_mma(acc_hi, &dAhi, &dBs, acc_hi, 1, 0, 0, 0, 1, 0, 128, kTCE_E4M3E4M3);
      __musa_tce_commit_group();
      __musa_tce_wait_group(1);
      __musa_async_arrive_none_phaseid(eb_alo_id);
      do_scale_soa(acc_lo, my_ra, 0, my_rbl);
      __musa_tce_wait_group(0);
      __musa_async_arrive_none_phaseid(eb_id);
    };
    int j = 0;
    if (cs == 1 && j < n_k) {
      c_step(cph, 2u, 10u, 8u, 4u, dA1_lo, dA1_hi, dB1, my_ra_s1, my_rbl_s1, my_rbh_s1);
      cs = 0;
      cph ^= 1u;
      ++j;
    }
#pragma unroll 1
    for (; j + 1 < n_k; j += 2) {
      c_step(cph, 1u, 9u, 5u, 3u, dA0_lo, dA0_hi, dB0, my_ra_s0, my_rbl_s0, my_rbh_s0);
      c_step(cph, 2u, 10u, 8u, 4u, dA1_lo, dA1_hi, dB1, my_ra_s1, my_rbl_s1, my_rbh_s1);
      cph ^= 1u;
    }
    if (j < n_k) {
      c_step(cph, 1u, 9u, 5u, 3u, dA0_lo, dA0_hi, dB0, my_ra_s0, my_rbl_s0, my_rbh_s0);
      cs = 1;
    }
    uint32_t epi_base = base + 143360u + uint32_t(sq) * 8704u, epi_bar = 12u + uint32_t(sq), epi_ph = 0u;
    int      tm, tn;
    decode_serp<GROUP>(dp_tiles + rel_tile, tm_all, tn_all, tm, tn);
    int        m_off = tm * 256, n_off = tn * 256, sn_base = n_off + sn * 128, r4 = tid_s >> 5, c4 = (tid_s & 31) * 4;
    smem_f32_t fin_a = smem_fin + uint32_t(sm * 128 + lr), fin_b = smem_fin + 256u + uint32_t(sn * 128 + lc),
               epi_f32 = u32_to_smem_f32(epi_base);
    bool full_tile     = (n_k == k_tiles);
    auto flush_atomic  = [&](const int32_t acc[64], int m_local_base, int m_base_idx) __attribute__((always_inline)) {
#pragma unroll
      for (int m16 = 0; m16 < 4; ++m16) {
        float      sa  = fin_a[(m_base_idx + m16) * 16];
        smem_f32_t dst = epi_f32 + lr * 136 + lc;
#pragma unroll
        for (int c = 0; c < 16; ++c) dst[c * 8] = (__int_as_float(acc[m16 * 16 + c]) * sa) * fin_b[c * 8];
        __threadfence_block();
        __musa_async_arrive_none_phaseid(epi_bar);
        __musa_async_wait(epi_bar, epi_ph);
        epi_ph ^= 1u;
#pragma unroll
        for (int rr = 0; rr < 16; rr += 4) {
          int row = m_off + m_local_base + m16 * 16 + rr + r4;
          if (row < M && (sn_base + c4) < N) {
            v4f_t  v  = *reinterpret_cast<smem_v4f_t>(epi_f32 + (rr + r4) * 136 + c4);
            float* gp = C + int64_t(row) * int64_t(N) + sn_base + c4;
            if (full_tile) {
              v4f_t o = *reinterpret_cast<const v4f_t*>(gp);
              v       = v4f_t{v[0] + o[0], v[1] + o[1], v[2] + o[2], v[3] + o[3]};
              __musa_stcs_v4i32(*reinterpret_cast<const v4i_t*>(&v), reinterpret_cast<v4i_t*>(gp));
            } else {
              atomicAdd(gp + 0, v[0]);
              atomicAdd(gp + 1, v[1]);
              atomicAdd(gp + 2, v[2]);
              atomicAdd(gp + 3, v[3]);
            }
          }
        }
        __musa_async_arrive_none_phaseid(epi_bar);
        __musa_async_wait(epi_bar, epi_ph);
        epi_ph ^= 1u;
      }
    };
    flush_atomic(acc_lo, sm * 128, 0);
    flush_atomic(acc_hi, sm * 128 + 64, 4);
    __musa_async_arrive_none_phaseid(7u);
    __musa_async_wait(7u, tph);
    tph ^= 1u;
    cur += n_k;
  }
}

// ============================================================================
// 4. General TME Kernel (handles TN arbitrary beta/unaligned sA/sB/C AND NT FP32/BF16!)
// ============================================================================
template <bool TN_MODE, bool OUT_FP32>
__global__ __launch_bounds__(640, 1) void k_modeb_gen(const __grid_constant__ MUtensorDescriptor dA,
                                                      const __grid_constant__ MUtensorDescriptor dB,
                                                      const float* __restrict__ sA,
                                                      const float* __restrict__ sB,
                                                      void* __restrict__ C_raw,
                                                      int   M,
                                                      int   N,
                                                      int   K,
                                                      int   tm_all,
                                                      int   tn_all,
                                                      int   tot_tiles,
                                                      float alpha,
                                                      float beta) {
  __musa_async_bar_record(17);
  extern __shared__ __align__(256) uint8_t smem[];
  const uint32_t                           base    = smem_to_u32(smem);
  constexpr uint32_t                       kRBHalf = 128u, kRStage = 768u;
  smem_f32_t                               smem_r   = u32_to_smem_f32(base + 131072u);
  smem_f32_t                               smem_fin = u32_to_smem_f32(base + 139264u);

  const int tid = int(threadIdx.x), warp_id = tid >> 5, sq = tid >> 7, tid_s = tid & 127;
  const int k_tiles = K >> 7, b = int(blockIdx.x), G = int(gridDim.x);

  if (warp_id == 0) {
    __musa_async_init_arrival(1u, 1u, 0u);
    __musa_async_init_arrival(2u, 1u, 0u);
    __musa_async_init_arrival(9u, 4u, 0u);
    __musa_async_init_arrival(10u, 4u, 0u);
    __musa_async_init_arrival(11u, 4u, 0u);
    __musa_async_init_arrival(3u, 16u, 0u);
    __musa_async_init_arrival(4u, 16u, 0u);
    __musa_async_init_arrival(7u, 20u, 0u);
    __musa_async_init_arrival(12u, 4u, 0u);
    __musa_async_init_arrival(13u, 4u, 0u);
    __musa_async_init_arrival(14u, 4u, 0u);
    __musa_async_init_arrival(15u, 4u, 0u);
  }
  __syncthreads();

  if (sq == 4) {
    int      p_tid = tid_s;
    bool     is_hi = ((p_tid & 64) != 0);
    int      dst_b = perm_rB_soa128(p_tid);
    uint32_t pph = 1u, wph = 0u, tph = 0u;
    int      ps = 0;

    for (int tile_idx = b; tile_idx < tot_tiles; tile_idx += G) {
      int tm, tn;
      decode_serp<3>(tile_idx, tm_all, tn_all, tm, tn);
      int   m_off = tm * 256, n_off = tn * 256;
      int   row0  = (m_off + p_tid < M) ? (m_off + p_tid) : 0;
      int   row1  = (m_off + p_tid + 128 < M) ? (m_off + p_tid + 128) : 0;
      int   col0  = (n_off + p_tid < N) ? (n_off + p_tid) : 0;
      int   col1  = (n_off + p_tid + 128 < N) ? (n_off + p_tid + 128) : 0;
      float sa0_p = sA[row0], sa1_p = sA[row1], sb0_lo = sB[col0], sb1_lo = sB[col1];
      if (sa0_p == 0.f) sa0_p = 1.f;
      if (sa1_p == 0.f) sa1_p = 1.f;
      if (sb0_lo == 0.f) sb0_lo = 1.f;
      if (sb1_lo == 0.f) sb1_lo = 1.f;
      float sb0_hi = sb0_lo, sb1_hi = sb1_lo, rb0_prev = 1.f, rb1_prev = 1.f;

      auto ws_step =
          [&](int k, uint32_t ph, uint32_t fb_id, uint32_t eb_id, uint32_t sb_id, uint32_t ab_off, uint32_t r_off)
              __attribute__((always_inline)) {
                int   kn       = (k + 1 < k_tiles) ? (k + 1) : k;
                int   k_rd     = is_hi ? k : kn;
                float raw_a0   = sA[int64_t(k_rd) * int64_t(M) + row0];
                float raw_a1   = sA[int64_t(k_rd) * int64_t(M) + row1];
                float raw_b0   = sB[int64_t(kn) * int64_t(N) + col0];
                float raw_b1   = sB[int64_t(kn) * int64_t(N) + col1];
                float sa0_c    = (raw_a0 == 0.f) ? sa0_p : raw_a0;
                float sa1_c    = (raw_a1 == 0.f) ? sa1_p : raw_a1;
                float sb0_n    = (raw_b0 == 0.f) ? sb0_lo : raw_b0;
                float sb1_n    = (raw_b1 == 0.f) ? sb1_lo : raw_b1;
                float v_ra0    = sa0_p * __frcp_rn(sa0_c);
                sa0_p          = sa0_c;
                float v_ra1    = sa1_p * __frcp_rn(sa1_c);
                sa1_p          = sa1_c;
                float v_rb0_hi = rb0_prev;
                sb0_hi         = sb0_lo;
                float v_rb0_lo = sb0_lo * __frcp_rn(sb0_n);
                sb0_lo         = sb0_n;
                rb0_prev       = v_rb0_lo;
                float v_rb1_hi = rb1_prev;
                sb1_hi         = sb1_lo;
                float v_rb1_lo = sb1_lo * __frcp_rn(sb1_n);
                sb1_lo         = sb1_n;
                rb1_prev       = v_rb1_lo;
                __musa_async_arrive_none_phaseid(11u);
                __musa_async_wait(11u, wph);
                wph ^= 1u;
                __musa_async_wait(eb_id, ph);
                if (warp_id == 16) {
                  __musa_async_add_trans(fb_id, 65536u);
                  __musa_async_arrive_none_phaseid(fb_id);
                  tme_ld_gen<TN_MODE, true>(fb_id, base + ab_off, &dA, m_off, k * 128);
                  tme_ld_gen<TN_MODE, false>(fb_id, base + ab_off + 32768u, &dB, n_off, k * 128);
                }
                smem_f32_t sr                   = smem_r + r_off;
                sr[p_tid]                       = v_ra0;
                sr[p_tid + 128]                 = v_ra1;
                sr[256u + 0u * kRBHalf + dst_b] = v_rb0_lo;
                sr[256u + 1u * kRBHalf + dst_b] = v_rb1_lo;
                sr[256u + 2u * kRBHalf + dst_b] = v_rb0_hi;
                sr[256u + 3u * kRBHalf + dst_b] = v_rb1_hi;
                if (k == k_tiles - 1) {
                  smem_fin[p_tid]       = sa0_p;
                  smem_fin[p_tid + 128] = sa1_p;
                  smem_fin[256 + p_tid] = sb0_hi * alpha;
                  smem_fin[384 + p_tid] = sb1_hi * alpha;
                }
                __threadfence_block();
                __musa_async_arrive_none_phaseid(sb_id);
              };
      int k = 0;
      if (ps == 1 && k < k_tiles) {
        ws_step(k, pph, 2u, 4u, 10u, 65536u, kRStage);
        ps = 0;
        pph ^= 1u;
        ++k;
      }
#pragma unroll 1
      for (; k + 1 < k_tiles; k += 2) {
        ws_step(k, pph, 1u, 3u, 9u, 0u, 0u);
        ws_step(k + 1, pph, 2u, 4u, 10u, 65536u, kRStage);
        pph ^= 1u;
      }
      if (k < k_tiles) {
        ws_step(k, pph, 1u, 3u, 9u, 0u, 0u);
        ps = 1;
      }
      __musa_async_arrive_none_phaseid(7u);
      __musa_async_wait(7u, tph);
      tph ^= 1u;
    }
    return;
  }

  int                sm = sq >> 1, sn = sq & 1, lr = tid_s >> 3, lc = tid_s & 7;
  constexpr int32_t  kTnspA = TN_MODE ? 1 : 0;
  constexpr int32_t  kTnspB = TN_MODE ? 0 : 1;
  constexpr uint32_t kLsA   = TN_MODE ? 4u : 5u;
  int32_t            dA0_lo = make_sqmma_desc_u32(base + 0u + uint32_t(sm) * 16384u, kLsA, 1u);
  int32_t            dA0_hi = dA0_lo + 8192;
  int32_t            dB0    = make_sqmma_desc_u32(base + 32768u + uint32_t(sn) * 16384u, 5u, 1u);
  int32_t            dA1_lo = dA0_lo + 65536, dA1_hi = dA0_hi + 65536, dB1 = dB0 + 65536;
  smem_f32_t         my_ra_s0  = smem_r + 0u + uint32_t(sm * 128 + lr);
  smem_f32_t         my_ra_s1  = smem_r + kRStage + uint32_t(sm * 128 + lr);
  smem_v4f_t         my_rbl_s0 = reinterpret_cast<smem_v4f_t>(smem_r + 0u + 256u + uint32_t(sn * 128 + lc * 4));
  smem_v4f_t         my_rbh_s0 = reinterpret_cast<smem_v4f_t>(smem_r + 0u + 256u + uint32_t((2 + sn) * 128 + lc * 4));
  smem_v4f_t         my_rbl_s1 = reinterpret_cast<smem_v4f_t>(smem_r + kRStage + 256u + uint32_t(sn * 128 + lc * 4));
  smem_v4f_t my_rbh_s1 = reinterpret_cast<smem_v4f_t>(smem_r + kRStage + 256u + uint32_t((2 + sn) * 128 + lc * 4));
  uint32_t   cph = 0u, tph = 0u;
  int        cs = 0;

  for (int tile_idx = b; tile_idx < tot_tiles; tile_idx += G) {
    int32_t acc_lo[64], acc_hi[64];
#pragma unroll
    for (int i = 0; i < 64; ++i) {
      acc_lo[i] = 0;
      acc_hi[i] = 0;
    }

    auto c_step = [&](uint32_t   ph,
                      uint32_t   fb_id,
                      uint32_t   sb_id,
                      uint32_t   eb_id,
                      int32_t&   dAlo,
                      int32_t&   dAhi,
                      int32_t&   dBs,
                      smem_f32_t my_ra,
                      smem_v4f_t my_rbl,
                      smem_v4f_t my_rbh) __attribute__((always_inline)) {
      __musa_async_wait(fb_id, ph);
      __musa_async_wait(sb_id, ph);
      __musa_sqmma_m64n128_mma(acc_lo, &dAlo, &dBs, acc_lo, kTnspA, kTnspB, 0, 0, 1, 0, 128, kTCE_E4M3E4M3);
      __musa_tce_commit_group();
      do_scale_soa(acc_hi, my_ra, 64, my_rbh);
      __musa_sqmma_m64n128_mma(acc_hi, &dAhi, &dBs, acc_hi, kTnspA, kTnspB, 0, 0, 1, 0, 128, kTCE_E4M3E4M3);
      __musa_tce_commit_group();
      __musa_tce_wait_group(1);
      do_scale_soa(acc_lo, my_ra, 0, my_rbl);
      __musa_tce_wait_group(0);
      __musa_async_arrive_none_phaseid(eb_id);
    };
    int k = 0;
    if (cs == 1 && k < k_tiles) {
      c_step(cph, 2u, 10u, 4u, dA1_lo, dA1_hi, dB1, my_ra_s1, my_rbl_s1, my_rbh_s1);
      cs = 0;
      cph ^= 1u;
      ++k;
    }
#pragma unroll 1
    for (; k + 1 < k_tiles; k += 2) {
      c_step(cph, 1u, 9u, 3u, dA0_lo, dA0_hi, dB0, my_ra_s0, my_rbl_s0, my_rbh_s0);
      c_step(cph, 2u, 10u, 4u, dA1_lo, dA1_hi, dB1, my_ra_s1, my_rbl_s1, my_rbh_s1);
      cph ^= 1u;
    }
    if (k < k_tiles) {
      c_step(cph, 1u, 9u, 3u, dA0_lo, dA0_hi, dB0, my_ra_s0, my_rbl_s0, my_rbh_s0);
      cs = 1;
    }

    uint32_t epi_base = base + 143360u + uint32_t(sq) * 8704u;
    uint32_t epi_bar = 12u + uint32_t(sq), epi_ph = 0u;
    int      tm, tn;
    decode_serp<3>(tile_idx, tm_all, tn_all, tm, tn);
    int        sm_base = tm * 256 + sm * 128, sn_base = tn * 256 + sn * 128;
    smem_f32_t fin_a = smem_fin + uint32_t(sm * 128 + lr), fin_b = smem_fin + 256u + uint32_t(sn * 128 + lc);
    smem_f32_t epi_f32 = u32_to_smem_f32(epi_base);
    int        r4 = tid_s >> 5, c4 = (tid_s & 31) * 4;

    auto flush16 = [&](const int32_t acc[64], int m_local_base, int m_base_idx) __attribute__((always_inline)) {
#pragma unroll
      for (int m16 = 0; m16 < 4; ++m16) {
        float      sa  = fin_a[(m_base_idx + m16) * 16];
        smem_f32_t dst = epi_f32 + lr * 136 + lc;
#pragma unroll
        for (int c = 0; c < 16; ++c) dst[c * 8] = (__int_as_float(acc[m16 * 16 + c]) * sa) * fin_b[c * 8];
        __threadfence_block();
        __musa_async_arrive_none_phaseid(epi_bar);
        __musa_async_wait(epi_bar, epi_ph);
        epi_ph ^= 1u;
#pragma unroll
        for (int rr = 0; rr < 16; rr += 4) {
          int row = sm_base + m_local_base + m16 * 16 + rr + r4;
          if (row < M) {
#pragma unroll
            for (int j = 0; j < 4; ++j) {
              int col = sn_base + c4 + j;
              if (col < N) {
                float v = epi_f32[(rr + r4) * 136 + c4 + j];
                if constexpr (OUT_FP32) {
                  float* gp = reinterpret_cast<float*>(C_raw) + int64_t(row) * int64_t(N) + col;
                  if (beta != 0.0f) v += beta * (*gp);
                  *gp = v;
                } else {
                  uint16_t* gp = reinterpret_cast<uint16_t*>(C_raw) + int64_t(row) * int64_t(N) + col;
                  if (beta != 0.0f) v += beta * bf16_to_f32(*gp);
                  *gp = f32_to_bf16_rne(v);
                }
              }
            }
          }
        }
        __musa_async_arrive_none_phaseid(epi_bar);
        __musa_async_wait(epi_bar, epi_ph);
        epi_ph ^= 1u;
      }
    };
    flush16(acc_lo, 0, 0);
    flush16(acc_hi, 64, 4);
    __musa_async_arrive_none_phaseid(7u);
    __musa_async_wait(7u, tph);
    tph ^= 1u;
  }
}

// ============================================================================
// 5. Zero-TME Unaligned Fallback (arbitrary M, N, pointers, TN/NT, FP32/BF16, 0 B spill)
// ============================================================================
template <bool TN_MODE, bool OUT_FP32>
__global__ void k_modeb_unaligned(const uint8_t* __restrict__ A,
                                  const uint8_t* __restrict__ B,
                                  const float* __restrict__ sA,
                                  const float* __restrict__ sB,
                                  void* __restrict__ C_raw,
                                  int   M,
                                  int   N,
                                  int   K,
                                  float alpha,
                                  float beta) {
  int col = int(blockIdx.x) * 16 + int(threadIdx.x);
  int row = int(blockIdx.y) * 16 + int(threadIdx.y);
  if (row >= M || col >= N) return;
  int   k_tiles = K >> 7;
  float tot     = 0.0f;
  for (int kb = 0; kb < k_tiles; ++kb) {
    float sa  = sA[int64_t(kb) * int64_t(M) + row];
    float sb  = sB[int64_t(kb) * int64_t(N) + col];
    float blk = 0.0f;
    int   k0  = kb * 128;
    for (int kk = 0; kk < 128; ++kk) {
      uint8_t qa = TN_MODE ? A[int64_t(k0 + kk) * int64_t(M) + row] : A[int64_t(row) * int64_t(K) + (k0 + kk)];
      uint8_t qb = TN_MODE ? B[int64_t(k0 + kk) * int64_t(N) + col] : B[int64_t(col) * int64_t(K) + (k0 + kk)];
      blk += fp8_e4m3fn_to_f32(qa) * fp8_e4m3fn_to_f32(qb);
    }
    tot += blk * (sa * sb);
  }
  float out = tot * alpha;
  if constexpr (OUT_FP32) {
    float* gp = reinterpret_cast<float*>(C_raw) + int64_t(row) * int64_t(N) + col;
    if (beta != 0.0f) out += beta * (*gp);
    *gp = out;
  } else {
    uint16_t* gp = reinterpret_cast<uint16_t*>(C_raw) + int64_t(row) * int64_t(N) + col;
    if (beta != 0.0f) out += beta * bf16_to_f32(*gp);
    *gp = f32_to_bf16_rne(out);
  }
}

template <int GROUP, int OUT_MODE>
static void l_dp(const MUtensorDescriptor& dA,
                 const MUtensorDescriptor& dB,
                 const float*              sA,
                 const float*              sB,
                 void*                     C,
                 int                       M,
                 int                       N,
                 int                       K,
                 int                       tm,
                 int                       tn,
                 int                       n_tiles,
                 float                     alpha,
                 float                     beta,
                 musaStream_t              st) {
  if (n_tiles <= 0) return;
  int           grid  = (n_tiles < 60) ? n_tiles : 60;
  constexpr int kSmem = 184320;
  auto          fn    = k_modeb_dp<GROUP, OUT_MODE>;
  musaFuncSetAttribute(reinterpret_cast<const void*>(fn), musaFuncAttributeMaxDynamicSharedMemorySize, kSmem);
  fn<<<grid, 640, kSmem, st>>>(dA, dB, sA, sB, C, M, N, K, tm, tn, n_tiles, alpha, beta);
}

template <int GROUP, int OUT_MODE>
static void l_split(const MUtensorDescriptor& dA,
                    const MUtensorDescriptor& dB,
                    const float*              sA,
                    const float*              sB,
                    void*                     C,
                    int                       M,
                    int                       N,
                    int                       K,
                    int                       tm,
                    int                       tn,
                    int                       tot,
                    float                     alpha,
                    float                     beta,
                    musaStream_t              st) {
  int rem = tot % 60, dp_tiles = tot - rem, k_tiles = K >> 7;
  if (tot <= 60 || rem == 0 || k_tiles < 8) {
    l_dp<GROUP, OUT_MODE>(dA, dB, sA, sB, C, M, N, K, tm, tn, tot, alpha, beta, st);
    return;
  }
  l_dp<GROUP, OUT_MODE>(dA, dB, sA, sB, C, M, N, K, tm, tn, dp_tiles, alpha, beta, st);
  if (beta != 1.0f)
    k_modeb_prep_tail_c<GROUP><<<rem, 256, 0, st>>>(reinterpret_cast<float*>(C), M, N, tm, tn, dp_tiles, beta);
  constexpr int kSmem = 184320;
  auto          fsk   = k_modeb_tail_sk<GROUP>;
  musaFuncSetAttribute(reinterpret_cast<const void*>(fsk), musaFuncAttributeMaxDynamicSharedMemorySize, kSmem);
  fsk<<<60, 640, kSmem, st>>>(dA, dB, sA, sB, reinterpret_cast<float*>(C), M, N, K, tm, tn, dp_tiles, rem, alpha);
}

template <bool TN_MODE, bool OUT_FP32>
static void l_gen(const MUtensorDescriptor& dA,
                  const MUtensorDescriptor& dB,
                  const float*              sA,
                  const float*              sB,
                  void*                     C,
                  int                       M,
                  int                       N,
                  int                       K,
                  int                       tm,
                  int                       tn,
                  int                       tot,
                  float                     alpha,
                  float                     beta,
                  musaStream_t              st) {
  int           grid  = (tot < 60) ? tot : 60;
  constexpr int kSmem = 184320;
  auto          fn    = k_modeb_gen<TN_MODE, OUT_FP32>;
  musaFuncSetAttribute(reinterpret_cast<const void*>(fn), musaFuncAttributeMaxDynamicSharedMemorySize, kSmem);
  fn<<<grid, 640, kSmem, st>>>(dA, dB, sA, sB, C, M, N, K, tm, tn, tot, alpha, beta);
}

}  // namespace fp8_mode_b

// Primary Mode B C API:
//   mode 0: TN FP32 AUTO (recommended V0.6 Wgrad entry: b0/b1/general beta, arbitrary M/N)
//   mode 1: TN BF16 AUTO (RNE + stcs_i64, arbitrary M/N)
//   mode 2: NT FP32 AUTO (arbitrary M/N)
//   mode 3: NT BF16 AUTO (arbitrary M/N)
extern "C" int run_fp8_mode_b(int         mode,
                              const void* A,
                              const void* B,
                              const void* sA,
                              const void* sB,
                              void*       C,
                              int         M,
                              int         N,
                              int         K,
                              float       alpha,
                              float       beta,
                              void*       stream_ptr) {
  if (M <= 0 || N <= 0 || K <= 0 || (K & 127) != 0) return -1;
  using namespace fp8_mode_b;
  musaStream_t st  = reinterpret_cast<musaStream_t>(stream_ptr);
  const float* psA = reinterpret_cast<const float*>(sA);
  const float* psB = reinterpret_cast<const float*>(sB);

  bool tn_mode  = (mode == 0 || mode == 1);
  bool out_fp32 = (mode == 0 || mode == 2);
  if (mode < 0 || mode > 3) return -2;

  bool tme_ok = ((reinterpret_cast<uintptr_t>(A) & 15u) == 0u) && ((reinterpret_cast<uintptr_t>(B) & 15u) == 0u);
  if (tn_mode) tme_ok = tme_ok && ((M & 15) == 0) && ((N & 15) == 0);
  MUtensorDescriptor dA, dB;
  if (tme_ok) {
    if (encode_2d_fp8(&dA, A, M, K, tn_mode) != 0 || encode_2d_fp8(&dB, B, N, K, tn_mode) != 0) tme_ok = false;
  }

  if (!tme_ok) {
    dim3 blk(16, 16), grd((N + 15) / 16, (M + 15) / 16);
    if (tn_mode && out_fp32)
      k_modeb_unaligned<true, true>
          <<<grd, blk, 0, st>>>((const uint8_t*)A, (const uint8_t*)B, psA, psB, C, M, N, K, alpha, beta);
    else if (tn_mode && !out_fp32)
      k_modeb_unaligned<true, false>
          <<<grd, blk, 0, st>>>((const uint8_t*)A, (const uint8_t*)B, psA, psB, C, M, N, K, alpha, beta);
    else if (!tn_mode && out_fp32)
      k_modeb_unaligned<false, true>
          <<<grd, blk, 0, st>>>((const uint8_t*)A, (const uint8_t*)B, psA, psB, C, M, N, K, alpha, beta);
    else
      k_modeb_unaligned<false, false>
          <<<grd, blk, 0, st>>>((const uint8_t*)A, (const uint8_t*)B, psA, psB, C, M, N, K, alpha, beta);
    return musaGetLastError() == musaSuccess ? 0 : -3;
  }

  int  tm = (M + 255) >> 8, tn = (N + 255) >> 8, tot = tm * tn, rem = tot % 60, k_tiles = K >> 7;
  bool fast_ptr = ((reinterpret_cast<uintptr_t>(sA) & 15u) == 0u) && ((reinterpret_cast<uintptr_t>(sB) & 15u) == 0u) &&
                  ((reinterpret_cast<uintptr_t>(C) & 15u) == 0u);

  if (!tn_mode) {
    if (out_fp32)
      l_gen<false, true>(dA, dB, psA, psB, C, M, N, K, tm, tn, tot, alpha, beta, st);
    else
      l_gen<false, false>(dA, dB, psA, psB, C, M, N, K, tm, tn, tot, alpha, beta, st);
  } else if (!out_fp32) {
    // TN BF16
    if (!fast_ptr || beta != 0.0f) {
      l_gen<true, false>(dA, dB, psA, psB, C, M, N, K, tm, tn, tot, alpha, beta, st);
    } else if (tm >= 2 * tn) {
      l_dp<2, 2>(dA, dB, psA, psB, C, M, N, K, tm, tn, tot, alpha, beta, st);
    } else {
      l_dp<3, 2>(dA, dB, psA, psB, C, M, N, K, tm, tn, tot, alpha, beta, st);
    }
  } else {
    // TN FP32 Champion Auto-Dispatch
    if (!fast_ptr || (beta != 0.0f && beta != 1.0f)) {
      l_gen<true, true>(dA, dB, psA, psB, C, M, N, K, tm, tn, tot, alpha, beta, st);
    } else if (beta == 0.0f) {
      if (tm >= 2 * tn) {
        if (rem > 0 && rem <= 24 && tot > 60 && k_tiles >= 8)
          l_split<2, 0>(dA, dB, psA, psB, C, M, N, K, tm, tn, tot, alpha, beta, st);
        else
          l_dp<2, 0>(dA, dB, psA, psB, C, M, N, K, tm, tn, tot, alpha, beta, st);
      } else {
        if (rem > 0 && rem <= 24 && tot > 60 && k_tiles >= 8)
          l_split<3, 0>(dA, dB, psA, psB, C, M, N, K, tm, tn, tot, alpha, beta, st);
        else
          l_dp<3, 0>(dA, dB, psA, psB, C, M, N, K, tm, tn, tot, alpha, beta, st);
      }
    } else {
      // beta == 1.0f (V0.6 Wgrad +=)
      if (tm >= 2 * tn) {
        if (rem > 0 && rem <= 30 && tot > 60 && k_tiles >= 8)
          l_split<2, 1>(dA, dB, psA, psB, C, M, N, K, tm, tn, tot, alpha, beta, st);
        else
          l_dp<2, 1>(dA, dB, psA, psB, C, M, N, K, tm, tn, tot, alpha, beta, st);
      } else {
        if (rem > 0 && rem <= 24 && tot > 60 && k_tiles >= 8)
          l_split<3, 1>(dA, dB, psA, psB, C, M, N, K, tm, tn, tot, alpha, beta, st);
        else
          l_dp<3, 1>(dA, dB, psA, psB, C, M, N, K, tm, tn, tot, alpha, beta, st);
      }
    }
  }
  return musaGetLastError() == musaSuccess ? 0 : -4;
}

// Backward-compatible legacy alias for existing callers
extern "C" int run_v8_wg(int         mode,
                         const void* A,
                         const void* B,
                         const void* sA,
                         const void* sB,
                         void*       C,
                         int         M,
                         int         N,
                         int         K,
                         float       alpha,
                         float       beta,
                         void*       stream_ptr) {
  if (mode >= 10 && mode <= 14) return run_fp8_mode_b(0, A, B, sA, sB, C, M, N, K, alpha, beta, stream_ptr);
  if (mode == 20 || mode == 21) return run_fp8_mode_b(1, A, B, sA, sB, C, M, N, K, alpha, beta, stream_ptr);
  if (mode >= 0 && mode <= 4) return run_fp8_mode_b(3, A, B, sA, sB, C, M, N, K, alpha, beta, stream_ptr);
  return -1;
}
