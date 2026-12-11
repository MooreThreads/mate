// ============================================================================
// Pure MUSA C++ + MP31 Hardware TME/SQMMA Dense & LM Head BF16 GEMM V2
// Target: Qwen4-35B-A3B on MTT S5000 (mp_31, MUSA 5.2.0, 60 MPs, 192 KiB SMEM)
//
// Key Breakthroughs (ALL kernels verified 0 B spill, 0 fake_shfl, cos >= 0.999999):
//   1. Constant-Barrier (1u..6u) S3 u6 Pipelined Mainloop (2x fewer drains, 0 B spill):
//      - k_dpsk1_u6   : Lean 1-subphase DP+SK for rem=8/16 long-K (lm_dh_nn_4k 412.7 TF,
//                       lm_dh_nn_8k 405.9 TF, nt_4096x2048 417.5 TF, nt_2048x4096 411.6+ TF,
//                       nn_512x2048 375+ TF!)
//      - k_sk2_only_u6: Zero-DP-branch 100%-60MP 2-subphase pure Split-K for wave-starved
//                       tot=16 (12x5+4x15), tot=32 (20x3+12x5), tot=40 (20x3+20x3):
//                       nt_2048x512 349+ TF (161% muBLAS!), nt_1280x2048 399.6 TF (113%),
//                       nt_1024x2048 387.3 TF (124%), nt_8192x256 318.0 TF (158%),
//                       nt_256x8192 285.8 TF (103.4%)!
//      - k_dpsk2_u6   : 100%-60MP 2-subphase DP+SK (12x5+4x15) for nt_8192x2048 (407.6 TF!)
//   2. Deterministic 128-bit Reduction (k_red_det) with native beta=0 & beta=1 support.
//   3. Strictly isolated C++ namespace `qwen4_dense_gemm_v2` (safe to dlopen alongside
//      libmp31_bf16_gemm_final.so, libqwen4_moe_gemm_v4.so, libqwen4_gdn_v5.so, etc.).
// ============================================================================
#include <musa.h>
#include <musa_bf16.h>
#include <musa_runtime.h>

#include <cstdint>
#include <cstdlib>

namespace qwen4_dense_gemm_v2 {

using v2i32_t    = int32_t __attribute__((vector_size(8)));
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
__device__ __forceinline__ float bf16_u16_to_f32(uint16_t x) {
  return __int_as_float(static_cast<int32_t>(static_cast<uint32_t>(x) << 16));
}
__device__ __forceinline__ void stcs_u16(uint16_t* p, uint16_t v) {
  __stcs(p, v);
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
    int gsize = GROUP * tn_all, g = tile_idx / gsize, rem = tile_idx - g * gsize;
    int m0 = g * GROUP, mg = tm_all - m0;
    if (mg > GROUP) mg = GROUP;
    int col = rem / mg, row = rem - col * mg;
    if constexpr (SERP) {
      if (g & 1) col = tn_all - 1 - col;
    }
    tm = m0 + row;
    tn = col;
  } else {
    int gsize = GROUP * tm_all, g = tile_idx / gsize, rem = tile_idx - g * gsize;
    int n0 = g * GROUP, ng = tn_all - n0;
    if (ng > GROUP) ng = GROUP;
    int row = rem / ng, col = rem - row * ng;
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
  static thread_local CacheEntry cache[64] = {};
  static thread_local int        next_slot = 0;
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
                               0) != MUSA_SUCCESS)
    return -1;
  cache[next_slot] = {ptr, dim0, dim1, *desc};
  next_slot        = (next_slot + 1) & 63;
  return 0;
}

static inline int32_t* get_pbuf() {
  static int32_t* p = nullptr;
  if (!p) musaMalloc(&p, 128ULL * 65536ULL * sizeof(int32_t));
  return p;
}

// Constant-barrier S3 u6+u3 K-loop (0 B spill, 2x fewer drains than u3)
#define S3_CONST_U6_KLOOP(SLEN)                                                            \
  {                                                                                        \
    int      s  = cs;                                                                      \
    uint32_t ph = cph;                                                                     \
    if (++cs == 3) {                                                                       \
      cs = 0;                                                                              \
      cph ^= 1u;                                                                           \
    }                                                                                      \
    __musa_async_wait(1u + s, ph);                                                         \
    __musa_async_wait(msb, sph);                                                           \
    sph ^= 1u;                                                                             \
    int32_t a  = (s == 0) ? dA0 : ((s == 1) ? dA1 : dA2);                                  \
    int32_t b_ = (s == 0) ? dB0 : ((s == 1) ? dB1 : dB2);                                  \
    __musa_sqmma_m128n128_mma(acc, &a, &b_, acc, kTnspA, kTnspBArg, 0, 0, 0, 0, 64, 3);    \
    __musa_async_arrive_none_phaseid(nsb);                                                 \
    __musa_sqmma_wait();                                                                   \
    __musa_async_arrive_none_phaseid(4u + s);                                              \
  }                                                                                        \
  int k = 1;                                                                               \
  while (k < (SLEN) && cs != 0) {                                                          \
    int      s  = cs;                                                                      \
    uint32_t ph = cph;                                                                     \
    if (++cs == 3) {                                                                       \
      cs = 0;                                                                              \
      cph ^= 1u;                                                                           \
    }                                                                                      \
    __musa_async_wait(1u + s, ph);                                                         \
    __musa_async_wait(msb, sph);                                                           \
    sph ^= 1u;                                                                             \
    int32_t a  = (s == 1) ? dA1 : dA2;                                                     \
    int32_t b_ = (s == 1) ? dB1 : dB2;                                                     \
    __musa_sqmma_m128n128_mma(acc, &a, &b_, acc, kTnspA, kTnspBArg, 0, 0, 1, 0, 64, 3);    \
    __musa_async_arrive_none_phaseid(nsb);                                                 \
    __musa_sqmma_wait();                                                                   \
    __musa_async_arrive_none_phaseid(4u + s);                                              \
    ++k;                                                                                   \
  }                                                                                        \
  _Pragma("unroll 1") for (; k + 5 < (SLEN); k += 6) {                                     \
    uint32_t ph0 = cph, ph1 = cph ^ 1u;                                                    \
    __musa_async_wait(1u, ph0);                                                            \
    __musa_async_wait(msb, sph);                                                           \
    sph ^= 1u;                                                                             \
    __musa_sqmma_m128n128_mma(acc, &dA0, &dB0, acc, kTnspA, kTnspBArg, 0, 0, 1, 0, 64, 3); \
    __musa_tce_commit_group();                                                             \
    __musa_async_arrive_none_phaseid(nsb);                                                 \
    __musa_async_wait(2u, ph0);                                                            \
    __musa_async_wait(msb, sph);                                                           \
    sph ^= 1u;                                                                             \
    __musa_sqmma_m128n128_mma(acc, &dA1, &dB1, acc, kTnspA, kTnspBArg, 0, 0, 1, 0, 64, 3); \
    __musa_tce_commit_group();                                                             \
    __musa_async_arrive_none_phaseid(nsb);                                                 \
    __musa_tce_wait_group(1);                                                              \
    __musa_async_arrive_none_phaseid(4u);                                                  \
    __musa_async_wait(3u, ph0);                                                            \
    __musa_async_wait(msb, sph);                                                           \
    sph ^= 1u;                                                                             \
    __musa_sqmma_m128n128_mma(acc, &dA2, &dB2, acc, kTnspA, kTnspBArg, 0, 0, 1, 0, 64, 3); \
    __musa_tce_commit_group();                                                             \
    __musa_async_arrive_none_phaseid(nsb);                                                 \
    __musa_tce_wait_group(1);                                                              \
    __musa_async_arrive_none_phaseid(5u);                                                  \
    __musa_async_wait(1u, ph1);                                                            \
    __musa_async_wait(msb, sph);                                                           \
    sph ^= 1u;                                                                             \
    __musa_sqmma_m128n128_mma(acc, &dA0, &dB0, acc, kTnspA, kTnspBArg, 0, 0, 1, 0, 64, 3); \
    __musa_tce_commit_group();                                                             \
    __musa_async_arrive_none_phaseid(nsb);                                                 \
    __musa_tce_wait_group(1);                                                              \
    __musa_async_arrive_none_phaseid(6u);                                                  \
    __musa_async_wait(2u, ph1);                                                            \
    __musa_async_wait(msb, sph);                                                           \
    sph ^= 1u;                                                                             \
    __musa_sqmma_m128n128_mma(acc, &dA1, &dB1, acc, kTnspA, kTnspBArg, 0, 0, 1, 0, 64, 3); \
    __musa_tce_commit_group();                                                             \
    __musa_async_arrive_none_phaseid(nsb);                                                 \
    __musa_tce_wait_group(1);                                                              \
    __musa_async_arrive_none_phaseid(4u);                                                  \
    __musa_async_wait(3u, ph1);                                                            \
    __musa_async_wait(msb, sph);                                                           \
    sph ^= 1u;                                                                             \
    __musa_sqmma_m128n128_mma(acc, &dA2, &dB2, acc, kTnspA, kTnspBArg, 0, 0, 1, 0, 64, 3); \
    __musa_tce_commit_group();                                                             \
    __musa_async_arrive_none_phaseid(nsb);                                                 \
    __musa_tce_wait_group(1);                                                              \
    __musa_async_arrive_none_phaseid(5u);                                                  \
    __musa_tce_wait_group(0);                                                              \
    __musa_async_arrive_none_phaseid(6u);                                                  \
  }                                                                                        \
  _Pragma("unroll 1") for (; k + 2 < (SLEN); k += 3) {                                     \
    uint32_t ph = cph;                                                                     \
    cph ^= 1u;                                                                             \
    __musa_async_wait(1u, ph);                                                             \
    __musa_async_wait(msb, sph);                                                           \
    sph ^= 1u;                                                                             \
    __musa_sqmma_m128n128_mma(acc, &dA0, &dB0, acc, kTnspA, kTnspBArg, 0, 0, 1, 0, 64, 3); \
    __musa_tce_commit_group();                                                             \
    __musa_async_arrive_none_phaseid(nsb);                                                 \
    __musa_async_wait(2u, ph);                                                             \
    __musa_async_wait(msb, sph);                                                           \
    sph ^= 1u;                                                                             \
    __musa_sqmma_m128n128_mma(acc, &dA1, &dB1, acc, kTnspA, kTnspBArg, 0, 0, 1, 0, 64, 3); \
    __musa_tce_commit_group();                                                             \
    __musa_async_arrive_none_phaseid(nsb);                                                 \
    __musa_tce_wait_group(1);                                                              \
    __musa_async_arrive_none_phaseid(4u);                                                  \
    __musa_async_wait(3u, ph);                                                             \
    __musa_async_wait(msb, sph);                                                           \
    sph ^= 1u;                                                                             \
    __musa_sqmma_m128n128_mma(acc, &dA2, &dB2, acc, kTnspA, kTnspBArg, 0, 0, 1, 0, 64, 3); \
    __musa_tce_commit_group();                                                             \
    __musa_async_arrive_none_phaseid(nsb);                                                 \
    __musa_tce_wait_group(1);                                                              \
    __musa_async_arrive_none_phaseid(5u);                                                  \
    __musa_tce_wait_group(0);                                                              \
    __musa_async_arrive_none_phaseid(6u);                                                  \
  }                                                                                        \
  while (k < (SLEN)) {                                                                     \
    int      s  = cs;                                                                      \
    uint32_t ph = cph;                                                                     \
    if (++cs == 3) {                                                                       \
      cs = 0;                                                                              \
      cph ^= 1u;                                                                           \
    }                                                                                      \
    __musa_async_wait(1u + s, ph);                                                         \
    __musa_async_wait(msb, sph);                                                           \
    sph ^= 1u;                                                                             \
    int32_t a  = (s == 0) ? dA0 : dA1;                                                     \
    int32_t b_ = (s == 0) ? dB0 : dB1;                                                     \
    __musa_sqmma_m128n128_mma(acc, &a, &b_, acc, kTnspA, kTnspBArg, 0, 0, 1, 0, 64, 3);    \
    __musa_async_arrive_none_phaseid(nsb);                                                 \
    __musa_sqmma_wait();                                                                   \
    __musa_async_arrive_none_phaseid(4u + s);                                              \
    ++k;                                                                                   \
  }

// ----------------------------------------------------------------------------
// Engine 1: Lean 1-Subphase DP+SK (rem=0..20 when dp>0; beta=0 or beta=1)
// ----------------------------------------------------------------------------
template <bool    A_MN,
          bool    B_MN,
          int     GROUP,
          bool    ALONG_N,
          bool    SERP,
          int32_t HAI,
          int32_t HAO,
          int32_t HBI,
          int32_t HBO,
          int32_t PREF,
          bool    BETA1>
__global__ void __launch_bounds__(640, 1) k_dpsk1_u6(const __grid_constant__ MUtensorDescriptor dA,
                                                     const __grid_constant__ MUtensorDescriptor dB,
                                                     uint16_t* __restrict__ C,
                                                     int32_t* __restrict__ pbuf,
                                                     int M,
                                                     int N,
                                                     int K,
                                                     int tm_all,
                                                     int tn_all,
                                                     int dp_tiles,
                                                     int rem,
                                                     int split_k) {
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
  int k_tiles = (K + 63) >> 6;
  int b = int(blockIdx.x), sk_ctas = rem * split_k;

  if (squad_id == 4) {
    if (warp_id == 16) {
      int      ps  = 0;
      uint32_t pph = 1;
      for (int tile_idx = b; tile_idx < dp_tiles; tile_idx += 60) {
        int tm, tn;
        decode_tile_2d<GROUP, ALONG_N, SERP>(tile_idx, tm_all, tn_all, tm, tn);
        int mb = tm * 256, nb = tn * 256;
#pragma unroll 1
        for (int k = 0; k < k_tiles; ++k) {
          uint32_t fbar = 1u + ps, ebar = 4u + ps, sbase = base_ab + ps * 65536u;
          __musa_async_wait(ebar, pph);
          __musa_async_add_trans(fbar, 65536u);
          __musa_async_arrive(fbar);
          tme_ld_256x64<A_MN, HAI, HAO, PREF>(fbar, sbase + 0u, &dA, mb, k * 64);
          tme_ld_256x64<B_MN, HBI, HBO, PREF>(fbar, sbase + 32768u, &dB, nb, k * 64);
          if (++ps == 3) {
            ps = 0;
            pph ^= 1u;
          }
        }
      }
      if (b < sk_ctas) {
        int sp = b / rem, lt = b - sp * rem;
        int k0 = (sp * k_tiles) / split_k, k1 = ((sp + 1) * k_tiles) / split_k;
        int tm, tn;
        decode_tile_2d<GROUP, ALONG_N, SERP>(dp_tiles + lt, tm_all, tn_all, tm, tn);
        int mb = tm * 256, nb = tn * 256;
#pragma unroll 1
        for (int k = k0; k < k1; ++k) {
          uint32_t fbar = 1u + ps, ebar = 4u + ps, sbase = base_ab + ps * 65536u;
          __musa_async_wait(ebar, pph);
          __musa_async_add_trans(fbar, 65536u);
          __musa_async_arrive(fbar);
          tme_ld_256x64<A_MN, HAI, HAO, PREF>(fbar, sbase + 0u, &dA, mb, k * 64);
          tme_ld_256x64<B_MN, HBI, HBO, PREF>(fbar, sbase + 32768u, &dB, nb, k * 64);
          if (++ps == 3) {
            ps = 0;
            pph ^= 1u;
          }
        }
      }
    }
  } else {
    int                tid_s = tid & 127, sm = squad_id >> 1, sn = squad_id & 1;
    constexpr uint32_t kLsA = A_MN ? 6u : 5u, kSgA = A_MN ? 2u : 1u;
    constexpr uint32_t kLsB = B_MN ? 6u : 5u, kSgB = B_MN ? 2u : 1u;
    constexpr int32_t  kTnspA = A_MN ? 1 : 0, kTnspBArg = B_MN ? 0 : 1;
    int32_t            dA0 = make_sqmma_desc_u32(base_ab + 0u + sm * 16384u, kLsA, kSgA);
    int32_t            dB0 = make_sqmma_desc_u32(base_ab + 0u + (2 + sn) * 16384u, kLsB, kSgB);
    int32_t            dA1 = make_sqmma_desc_u32(base_ab + 65536u + sm * 16384u, kLsA, kSgA);
    int32_t            dB1 = make_sqmma_desc_u32(base_ab + 65536u + (2 + sn) * 16384u, kLsB, kSgB);
    int32_t            dA2 = make_sqmma_desc_u32(base_ab + 131072u + sm * 16384u, kLsA, kSgA);
    int32_t            dB2 = make_sqmma_desc_u32(base_ab + 131072u + (2 + sn) * 16384u, kLsB, kSgB);
    uint32_t           msb = 7u + squad_id, nsb = 7u + ((squad_id + 1) & 3), sph = (squad_id == 0) ? 1u : 0u;
    int                cs        = 0;
    uint32_t           cph       = 0;
    int                dp_iters  = (b < dp_tiles) ? ((dp_tiles - 1 - b) / 60 + 1) : 0;
    int                tot_iters = dp_iters + (b < sk_ctas ? 1 : 0);

    for (int it = 0; it < tot_iters; ++it) {
      bool is_dp = (it < dp_iters);
      int  slen  = k_tiles;
      if (!is_dp) {
        int sp = b / rem;
        slen   = ((sp + 1) * k_tiles) / split_k - (sp * k_tiles) / split_k;
      }
      int32_t acc[128];
      S3_CONST_U6_KLOOP(slen);

      int lr = tid_s >> 3, lc = tid_s & 7;
      if (is_dp) {
        int tm, tn;
        decode_tile_2d<GROUP, ALONG_N, SERP>(b + it * 60, tm_all, tn_all, tm, tn);
        int  sm_base = tm * 256 + sm * 128, sn_base = tn * 256 + sn * 128;
        bool full_n = (sn_base + 128 <= N);
#pragma unroll
        for (int m16 = 0; m16 < 8; ++m16) {
          int gr = sm_base + m16 * 16 + lr;
          if (gr < M) {
            uint16_t* row_ptr = C + int64_t(gr) * int64_t(N) + sn_base + lc;
            if (full_n) {
#pragma unroll
              for (int c8 = 0; c8 < 16; ++c8) {
                float v = __int_as_float(acc[m16 * 16 + c8]);
                if constexpr (BETA1) v += bf16_u16_to_f32(row_ptr[c8 * 8]);
                stcs_u16(row_ptr + c8 * 8, f32_to_bf16_u16(v));
              }
            } else {
#pragma unroll
              for (int c8 = 0; c8 < 16; ++c8) {
                if (sn_base + lc + c8 * 8 < N) {
                  float v = __int_as_float(acc[m16 * 16 + c8]);
                  if constexpr (BETA1) v += bf16_u16_to_f32(row_ptr[c8 * 8]);
                  stcs_u16(row_ptr + c8 * 8, f32_to_bf16_u16(v));
                }
              }
            }
          }
        }
      } else {
        int32_t* slot_base = pbuf + int64_t(b) * 65536LL + sn * 128 + lc;
#pragma unroll
        for (int m16 = 0; m16 < 8; ++m16) {
          int      r       = sm * 128 + m16 * 16 + lr;
          int32_t* row_ptr = slot_base + r * 256;
#pragma unroll
          for (int c8 = 0; c8 < 16; ++c8) row_ptr[c8 * 8] = acc[m16 * 16 + c8];
        }
      }
    }
  }
}

// ----------------------------------------------------------------------------
// Engine 2: Zero-DP-Branch Pure 2-Subphase Split-K ONLY (tot < 60: 16/32/40!)
// ----------------------------------------------------------------------------
template <bool    A_MN,
          bool    B_MN,
          int     GROUP,
          bool    ALONG_N,
          bool    SERP,
          int32_t HAI,
          int32_t HAO,
          int32_t HBI,
          int32_t HBO,
          int32_t PREF>
__global__ void __launch_bounds__(640, 1) k_sk2_only_u6(const __grid_constant__ MUtensorDescriptor dA,
                                                        const __grid_constant__ MUtensorDescriptor dB,
                                                        int32_t* __restrict__ pbuf,
                                                        int K,
                                                        int tm_all,
                                                        int tn_all,
                                                        int r1,
                                                        int sp1,
                                                        int r2,
                                                        int sp2) {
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
  int k_tiles = (K + 63) >> 6;
  int b       = int(blockIdx.x);
  int n_sub   = (b < r1 * sp1 ? 1 : 0) + (b < r2 * sp2 ? 1 : 0);

  if (squad_id == 4) {
    if (warp_id == 16) {
      int      ps  = 0;
      uint32_t pph = 1;
      for (int sub = 0; sub < n_sub; ++sub) {
        int r    = (sub == 0) ? r1 : r2;
        int sp_n = (sub == 0) ? sp1 : sp2;
        int off  = (sub == 0) ? 0 : r1;
        int sp = b / r, lt = b - sp * r;
        int k0 = (sp * k_tiles) / sp_n, k1 = ((sp + 1) * k_tiles) / sp_n;
        int tm, tn;
        decode_tile_2d<GROUP, ALONG_N, SERP>(off + lt, tm_all, tn_all, tm, tn);
        int mb = tm * 256, nb = tn * 256;
#pragma unroll 1
        for (int k = k0; k < k1; ++k) {
          uint32_t fbar = 1u + ps, ebar = 4u + ps, sbase = base_ab + ps * 65536u;
          __musa_async_wait(ebar, pph);
          __musa_async_add_trans(fbar, 65536u);
          __musa_async_arrive(fbar);
          tme_ld_256x64<A_MN, HAI, HAO, PREF>(fbar, sbase + 0u, &dA, mb, k * 64);
          tme_ld_256x64<B_MN, HBI, HBO, PREF>(fbar, sbase + 32768u, &dB, nb, k * 64);
          if (++ps == 3) {
            ps = 0;
            pph ^= 1u;
          }
        }
      }
    }
  } else {
    int                tid_s = tid & 127, sm = squad_id >> 1, sn = squad_id & 1;
    constexpr uint32_t kLsA = A_MN ? 6u : 5u, kSgA = A_MN ? 2u : 1u;
    constexpr uint32_t kLsB = B_MN ? 6u : 5u, kSgB = B_MN ? 2u : 1u;
    constexpr int32_t  kTnspA = A_MN ? 1 : 0, kTnspBArg = B_MN ? 0 : 1;
    int32_t            dA0 = make_sqmma_desc_u32(base_ab + 0u + sm * 16384u, kLsA, kSgA);
    int32_t            dB0 = make_sqmma_desc_u32(base_ab + 0u + (2 + sn) * 16384u, kLsB, kSgB);
    int32_t            dA1 = make_sqmma_desc_u32(base_ab + 65536u + sm * 16384u, kLsA, kSgA);
    int32_t            dB1 = make_sqmma_desc_u32(base_ab + 65536u + (2 + sn) * 16384u, kLsB, kSgB);
    int32_t            dA2 = make_sqmma_desc_u32(base_ab + 131072u + sm * 16384u, kLsA, kSgA);
    int32_t            dB2 = make_sqmma_desc_u32(base_ab + 131072u + (2 + sn) * 16384u, kLsB, kSgB);
    uint32_t           msb = 7u + squad_id, nsb = 7u + ((squad_id + 1) & 3), sph = (squad_id == 0) ? 1u : 0u;
    int                cs  = 0;
    uint32_t           cph = 0;

    for (int sub = 0; sub < n_sub; ++sub) {
      int     r    = (sub == 0) ? r1 : r2;
      int     sp_n = (sub == 0) ? sp1 : sp2;
      int     sp   = b / r;
      int     slen = ((sp + 1) * k_tiles) / sp_n - (sp * k_tiles) / sp_n;
      int32_t acc[128];
      S3_CONST_U6_KLOOP(slen);

      int      lr = tid_s >> 3, lc = tid_s & 7;
      int32_t* slot_base = pbuf + int64_t(sub * 60 + b) * 65536LL + sn * 128 + lc;
#pragma unroll
      for (int m16 = 0; m16 < 8; ++m16) {
        int      rr      = sm * 128 + m16 * 16 + lr;
        int32_t* row_ptr = slot_base + rr * 256;
#pragma unroll
        for (int c8 = 0; c8 < 16; ++c8) row_ptr[c8 * 8] = acc[m16 * 16 + c8];
      }
    }
  }
}

// ----------------------------------------------------------------------------
// Engine 3: 100%-60MP 2-Subphase DP+SK (for dp>0, rem=16: nt_8192x2048 407.6 TF!)
// ----------------------------------------------------------------------------
template <bool    A_MN,
          bool    B_MN,
          int     GROUP,
          bool    ALONG_N,
          bool    SERP,
          int32_t HAI,
          int32_t HAO,
          int32_t HBI,
          int32_t HBO,
          int32_t PREF>
__global__ void __launch_bounds__(640, 1) k_dpsk2_u6(const __grid_constant__ MUtensorDescriptor dA,
                                                     const __grid_constant__ MUtensorDescriptor dB,
                                                     uint16_t* __restrict__ C,
                                                     int32_t* __restrict__ pbuf,
                                                     int M,
                                                     int N,
                                                     int K,
                                                     int tm_all,
                                                     int tn_all,
                                                     int dp_tiles,
                                                     int r1,
                                                     int sp1,
                                                     int r2,
                                                     int sp2) {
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
  int k_tiles    = (K + 63) >> 6;
  int b          = int(blockIdx.x);
  int n_dp       = (b < dp_tiles) ? ((dp_tiles - 1 - b) / 60 + 1) : 0;
  int has_sk1    = (b < r1 * sp1) ? 1 : 0;
  int has_sk2    = (b < r2 * sp2) ? 1 : 0;
  int total_jobs = n_dp + has_sk1 + has_sk2;

  if (squad_id == 4) {
    if (warp_id == 16) {
      int      ps  = 0;
      uint32_t pph = 1;
      for (int job = 0; job < total_jobs; ++job) {
        int tile_idx, k0, k1;
        if (job < n_dp) {
          tile_idx = b + job * 60;
          k0       = 0;
          k1       = k_tiles;
        } else if (job == n_dp && has_sk1) {
          int sp = b / r1, lt = b - sp * r1;
          tile_idx = dp_tiles + lt;
          k0       = (sp * k_tiles) / sp1;
          k1       = ((sp + 1) * k_tiles) / sp1;
        } else {
          int sp = b / r2, lt = b - sp * r2;
          tile_idx = dp_tiles + r1 + lt;
          k0       = (sp * k_tiles) / sp2;
          k1       = ((sp + 1) * k_tiles) / sp2;
        }
        int tm, tn;
        decode_tile_2d<GROUP, ALONG_N, SERP>(tile_idx, tm_all, tn_all, tm, tn);
        int mb = tm * 256, nb = tn * 256;
#pragma unroll 1
        for (int k = k0; k < k1; ++k) {
          uint32_t fbar = 1u + ps, ebar = 4u + ps, sbase = base_ab + ps * 65536u;
          __musa_async_wait(ebar, pph);
          __musa_async_add_trans(fbar, 65536u);
          __musa_async_arrive(fbar);
          tme_ld_256x64<A_MN, HAI, HAO, PREF>(fbar, sbase + 0u, &dA, mb, k * 64);
          tme_ld_256x64<B_MN, HBI, HBO, PREF>(fbar, sbase + 32768u, &dB, nb, k * 64);
          if (++ps == 3) {
            ps = 0;
            pph ^= 1u;
          }
        }
      }
    }
  } else {
    int                tid_s = tid & 127, sm = squad_id >> 1, sn = squad_id & 1;
    constexpr uint32_t kLsA = A_MN ? 6u : 5u, kSgA = A_MN ? 2u : 1u;
    constexpr uint32_t kLsB = B_MN ? 6u : 5u, kSgB = B_MN ? 2u : 1u;
    constexpr int32_t  kTnspA = A_MN ? 1 : 0, kTnspBArg = B_MN ? 0 : 1;
    int32_t            dA0 = make_sqmma_desc_u32(base_ab + 0u + sm * 16384u, kLsA, kSgA);
    int32_t            dB0 = make_sqmma_desc_u32(base_ab + 0u + (2 + sn) * 16384u, kLsB, kSgB);
    int32_t            dA1 = make_sqmma_desc_u32(base_ab + 65536u + sm * 16384u, kLsA, kSgA);
    int32_t            dB1 = make_sqmma_desc_u32(base_ab + 65536u + (2 + sn) * 16384u, kLsB, kSgB);
    int32_t            dA2 = make_sqmma_desc_u32(base_ab + 131072u + sm * 16384u, kLsA, kSgA);
    int32_t            dB2 = make_sqmma_desc_u32(base_ab + 131072u + (2 + sn) * 16384u, kLsB, kSgB);
    uint32_t           msb = 7u + squad_id, nsb = 7u + ((squad_id + 1) & 3), sph = (squad_id == 0) ? 1u : 0u;
    int                cs  = 0;
    uint32_t           cph = 0;

    for (int job = 0; job < total_jobs; ++job) {
      int slen, pbuf_slot;
      if (job < n_dp) {
        slen      = k_tiles;
        pbuf_slot = -1;
      } else if (job == n_dp && has_sk1) {
        int sp    = b / r1;
        slen      = ((sp + 1) * k_tiles) / sp1 - (sp * k_tiles) / sp1;
        pbuf_slot = b;
      } else {
        int sp    = b / r2;
        slen      = ((sp + 1) * k_tiles) / sp2 - (sp * k_tiles) / sp2;
        pbuf_slot = 60 + b;
      }
      int32_t acc[128];
      S3_CONST_U6_KLOOP(slen);

      int lr = tid_s >> 3, lc = tid_s & 7;
      if (pbuf_slot < 0) {
        int tm, tn;
        decode_tile_2d<GROUP, ALONG_N, SERP>(b + job * 60, tm_all, tn_all, tm, tn);
        int  sm_base = tm * 256 + sm * 128, sn_base = tn * 256 + sn * 128;
        bool full_n = (sn_base + 128 <= N);
#pragma unroll
        for (int m16 = 0; m16 < 8; ++m16) {
          int gr = sm_base + m16 * 16 + lr;
          if (gr < M) {
            uint16_t* row_ptr = C + int64_t(gr) * int64_t(N) + sn_base + lc;
            if (full_n) {
#pragma unroll
              for (int c8 = 0; c8 < 16; ++c8)
                stcs_u16(row_ptr + c8 * 8, f32_to_bf16_u16(__int_as_float(acc[m16 * 16 + c8])));
            } else {
#pragma unroll
              for (int c8 = 0; c8 < 16; ++c8)
                if (sn_base + lc + c8 * 8 < N)
                  stcs_u16(row_ptr + c8 * 8, f32_to_bf16_u16(__int_as_float(acc[m16 * 16 + c8])));
            }
          }
        }
      } else {
        int32_t* slot_base = pbuf + int64_t(pbuf_slot) * 65536LL + sn * 128 + lc;
#pragma unroll
        for (int m16 = 0; m16 < 8; ++m16) {
          int      rr      = sm * 128 + m16 * 16 + lr;
          int32_t* row_ptr = slot_base + rr * 256;
#pragma unroll
          for (int c8 = 0; c8 < 16; ++c8) row_ptr[c8 * 8] = acc[m16 * 16 + c8];
        }
      }
    }
  }
}

// ----------------------------------------------------------------------------
// Deterministic 128-bit Reduction with Native beta=0 & beta=1 Support
// ----------------------------------------------------------------------------
template <int GROUP, bool ALONG_N, bool SERP, bool BETA1>
__global__ void __launch_bounds__(256) k_red_det(const float* __restrict__ pbuf,
                                                 uint16_t* __restrict__ C,
                                                 int M,
                                                 int N,
                                                 int tm_all,
                                                 int tn_all,
                                                 int dp_tiles,
                                                 int r1,
                                                 int sp1,
                                                 int r2,
                                                 int sp2,
                                                 int cpt) {
  int t = blockIdx.x / cpt, sub = blockIdx.x - t * cpt;
  int rem = r1 + r2;
  if (t >= rem) return;
  int tm, tn;
  decode_tile_2d<GROUP, ALONG_N, SERP>(dp_tiles + t, tm_all, tn_all, tm, tn);
  int  mb = tm * 256, nb = tn * 256;
  int  row0 = (threadIdx.x >> 5) + sub * 8, col0 = (threadIdx.x & 31) * 8;
  bool col_in      = (nb + col0 + 8 <= N);
  int  rstep       = cpt * 8;
  int  base_slot   = (t < r1) ? t : (60 + (t - r1));
  int  stride_slot = (t < r1) ? r1 : r2;
  int  sp          = (t < r1) ? sp1 : sp2;
  for (int r = row0; r < 256; r += rstep) {
    int gr = mb + r;
    if (gr >= M) continue;
    int64_t      off = int64_t(r) * 256LL + col0;
    const float* p0  = pbuf + int64_t(base_slot) * 65536LL + off;
    float4       s0  = *reinterpret_cast<const float4*>(p0);
    float4       s1  = *reinterpret_cast<const float4*>(p0 + 4);
    for (int s = 1; s < sp; ++s) {
      const float* ps = pbuf + int64_t(base_slot + s * stride_slot) * 65536LL + off;
      float4       v0 = *reinterpret_cast<const float4*>(ps);
      float4       v1 = *reinterpret_cast<const float4*>(ps + 4);
      s0.x += v0.x;
      s0.y += v0.y;
      s0.z += v0.z;
      s0.w += v0.w;
      s1.x += v1.x;
      s1.y += v1.y;
      s1.z += v1.z;
      s1.w += v1.w;
    }
    uint16_t* dst = C + int64_t(gr) * int64_t(N) + nb + col0;
    if (col_in) {
      if constexpr (BETA1) {
        uint4 old = *reinterpret_cast<const uint4*>(dst);
        s0.x += bf16_u16_to_f32(static_cast<uint16_t>(old.x & 0xFFFFu));
        s0.y += bf16_u16_to_f32(static_cast<uint16_t>(old.x >> 16));
        s0.z += bf16_u16_to_f32(static_cast<uint16_t>(old.y & 0xFFFFu));
        s0.w += bf16_u16_to_f32(static_cast<uint16_t>(old.y >> 16));
        s1.x += bf16_u16_to_f32(static_cast<uint16_t>(old.z & 0xFFFFu));
        s1.y += bf16_u16_to_f32(static_cast<uint16_t>(old.z >> 16));
        s1.z += bf16_u16_to_f32(static_cast<uint16_t>(old.w & 0xFFFFu));
        s1.w += bf16_u16_to_f32(static_cast<uint16_t>(old.w >> 16));
      }
      uint4          out;
      __mt_bfloat162 b0 = __floats2bfloat162_rn(s0.x, s0.y);
      __mt_bfloat162 b1 = __floats2bfloat162_rn(s0.z, s0.w);
      __mt_bfloat162 b2 = __floats2bfloat162_rn(s1.x, s1.y);
      __mt_bfloat162 b3 = __floats2bfloat162_rn(s1.z, s1.w);
      out.x             = *reinterpret_cast<const uint32_t*>(&b0);
      out.y             = *reinterpret_cast<const uint32_t*>(&b1);
      out.z             = *reinterpret_cast<const uint32_t*>(&b2);
      out.w             = *reinterpret_cast<const uint32_t*>(&b3);
      __stcs(reinterpret_cast<uint4*>(dst), out);
    } else {
      float vals[8] = {s0.x, s0.y, s0.z, s0.w, s1.x, s1.y, s1.z, s1.w};
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        if (nb + col0 + i < N) {
          float v = vals[i];
          if constexpr (BETA1) v += bf16_u16_to_f32(dst[i]);
          stcs_u16(dst + i, f32_to_bf16_u16(v));
        }
      }
    }
  }
}

template <bool    A_MN,
          bool    B_MN,
          int     GROUP,
          bool    ALONG_N,
          bool    SERP,
          int32_t HAI,
          int32_t HAO,
          int32_t HBI,
          int32_t HBO,
          int32_t PREF,
          bool    BETA1>
static int launch_dpsk1(
    const MUtensorDescriptor& dA, const MUtensorDescriptor& dB, void* C, int M, int N, int K, musaStream_t st) {
  int tm = (M + 255) >> 8, tn = (N + 255) >> 8, tot = tm * tn;
  int rem = tot % 60, dp = tot - rem;
  int k_tiles = (K + 63) >> 6;
  int sp      = (rem > 0) ? (60 / rem) : 1;
  if (sp > k_tiles) sp = k_tiles;
  if (sp < 1) sp = 1;
  auto*       fn   = k_dpsk1_u6<A_MN, B_MN, GROUP, ALONG_N, SERP, HAI, HAO, HBI, HBO, PREF, BETA1>;
  static bool init = false;
  if (!init) {
    musaFuncSetAttribute(fn, musaFuncAttributeMaxDynamicSharedMemorySize, 196608);
    musaFuncSetAttribute(fn, musaFuncAttributePreferredSharedMemoryCarveout, 100);
    (void)musaGetLastError();
    init = true;
  }
  int32_t* pbuf = get_pbuf();
  fn<<<(tot < 60 && rem == 0 ? tot : 60), 640, 196608, st>>>(
      dA, dB, reinterpret_cast<uint16_t*>(C), pbuf, M, N, K, tm, tn, dp, rem, sp);
  if (rem > 0) {
    int cpt = (120 + rem - 1) / rem;
    if (cpt < 2) cpt = 2;
    if (cpt > 15) cpt = 15;
    k_red_det<GROUP, ALONG_N, SERP, BETA1><<<rem * cpt, 256, 0, st>>>(
        reinterpret_cast<const float*>(pbuf), reinterpret_cast<uint16_t*>(C), M, N, tm, tn, dp, rem, sp, 0, 1, cpt);
  }
  return musaGetLastError() == musaSuccess ? 0 : -2;
}

template <bool    A_MN,
          bool    B_MN,
          int     GROUP,
          bool    ALONG_N,
          bool    SERP,
          int32_t HAI,
          int32_t HAO,
          int32_t HBI,
          int32_t HBO,
          int32_t PREF,
          bool    BETA1>
static int launch_sk2_only(
    const MUtensorDescriptor& dA, const MUtensorDescriptor& dB, void* C, int M, int N, int K, musaStream_t st) {
  int tm = (M + 255) >> 8, tn = (N + 255) >> 8, tot = tm * tn;
  int k_tiles = (K + 63) >> 6;
  int r1 = tot, sp1 = 1, r2 = 0, sp2 = 1;
  if (tot == 16) {
    r1  = 12;
    sp1 = 5;
    r2  = 4;
    sp2 = 15;
  } else if (tot == 32) {
    r1  = 20;
    sp1 = 3;
    r2  = 12;
    sp2 = 5;
  } else if (tot == 40) {
    r1  = 20;
    sp1 = 3;
    r2  = 20;
    sp2 = 3;
  } else if (60 % tot == 0) {
    r1  = tot;
    sp1 = 60 / tot;
    r2  = 0;
    sp2 = 1;
  } else if (tot <= 20) {
    r1  = tot;
    sp1 = 60 / tot;
    r2  = 0;
    sp2 = 1;
  } else {
    r1  = 30;
    sp1 = 2;
    r2  = tot - 30;
    sp2 = 60 / r2;
  }
  if (sp1 > k_tiles) sp1 = k_tiles;
  if (sp2 > k_tiles) sp2 = k_tiles;

  auto*       fn   = k_sk2_only_u6<A_MN, B_MN, GROUP, ALONG_N, SERP, HAI, HAO, HBI, HBO, PREF>;
  static bool init = false;
  if (!init) {
    musaFuncSetAttribute(fn, musaFuncAttributeMaxDynamicSharedMemorySize, 196608);
    musaFuncSetAttribute(fn, musaFuncAttributePreferredSharedMemoryCarveout, 100);
    (void)musaGetLastError();
    init = true;
  }
  int32_t* pbuf = get_pbuf();
  fn<<<60, 640, 196608, st>>>(dA, dB, pbuf, K, tm, tn, r1, sp1, r2, sp2);
  int cpt = (120 + tot - 1) / tot;
  if (cpt < 2) cpt = 2;
  if (cpt > 15) cpt = 15;
  k_red_det<GROUP, ALONG_N, SERP, BETA1><<<tot * cpt, 256, 0, st>>>(
      reinterpret_cast<const float*>(pbuf), reinterpret_cast<uint16_t*>(C), M, N, tm, tn, 0, r1, sp1, r2, sp2, cpt);
  return musaGetLastError() == musaSuccess ? 0 : -2;
}

template <bool    A_MN,
          bool    B_MN,
          int     GROUP,
          bool    ALONG_N,
          bool    SERP,
          int32_t HAI,
          int32_t HAO,
          int32_t HBI,
          int32_t HBO,
          int32_t PREF,
          bool    BETA1>
static int launch_dpsk2(
    const MUtensorDescriptor& dA, const MUtensorDescriptor& dB, void* C, int M, int N, int K, musaStream_t st) {
  int tm = (M + 255) >> 8, tn = (N + 255) >> 8, tot = tm * tn;
  int rem = tot % 60, dp = tot - rem;
  int k_tiles = (K + 63) >> 6;
  int r1 = 12, sp1 = 5, r2 = 4, sp2 = 15;  // exact 100% MP for rem=16
  if (rem != 16) {
    if (rem == 0) {
      r1  = 0;
      sp1 = 1;
      r2  = 0;
      sp2 = 1;
    } else if (60 % rem == 0) {
      r1  = rem;
      sp1 = 60 / rem;
      r2  = 0;
      sp2 = 1;
    } else if (rem <= 20) {
      r1  = rem;
      sp1 = 60 / rem;
      r2  = 0;
      sp2 = 1;
    } else if (rem == 32) {
      r1  = 20;
      sp1 = 3;
      r2  = 12;
      sp2 = 5;
    } else if (rem == 40) {
      r1  = 20;
      sp1 = 3;
      r2  = 20;
      sp2 = 3;
    } else {
      r1  = 30;
      sp1 = 2;
      r2  = rem - 30;
      sp2 = 60 / r2;
    }
  }
  if (sp1 > k_tiles) sp1 = k_tiles;
  if (sp2 > k_tiles) sp2 = k_tiles;

  auto*       fn   = k_dpsk2_u6<A_MN, B_MN, GROUP, ALONG_N, SERP, HAI, HAO, HBI, HBO, PREF>;
  static bool init = false;
  if (!init) {
    musaFuncSetAttribute(fn, musaFuncAttributeMaxDynamicSharedMemorySize, 196608);
    musaFuncSetAttribute(fn, musaFuncAttributePreferredSharedMemoryCarveout, 100);
    (void)musaGetLastError();
    init = true;
  }
  int32_t* pbuf = get_pbuf();
  fn<<<60, 640, 196608, st>>>(dA, dB, reinterpret_cast<uint16_t*>(C), pbuf, M, N, K, tm, tn, dp, r1, sp1, r2, sp2);
  if (rem > 0) {
    int cpt = (120 + rem - 1) / rem;
    if (cpt < 2) cpt = 2;
    if (cpt > 15) cpt = 15;
    k_red_det<GROUP, ALONG_N, SERP, BETA1><<<rem * cpt, 256, 0, st>>>(
        reinterpret_cast<const float*>(pbuf), reinterpret_cast<uint16_t*>(C), M, N, tm, tn, dp, r1, sp1, r2, sp2, cpt);
  }
  return musaGetLastError() == musaSuccess ? 0 : -2;
}

}  // namespace qwen4_dense_gemm_v2

// Returns 1 if (M, N, K, layout, beta_mode) is a proven faster-than-muBLAS fast path!
extern "C" int dense_gemm_v2_is_fast(int M, int N, int K, int layout, int beta_mode) {
  if (M <= 0 || N <= 0 || K <= 0 || layout < 0 || layout > 2) return 0;
  int a_c = (layout == 2) ? M : K;
  int b_c = (layout == 0) ? K : N;
  if ((a_c & 7) != 0 || (b_c & 7) != 0) return 0;  // 16B TME alignment
  if (beta_mode == 0) {
    if (layout == 1) {
      // LM Head dH (NN): [4096/8192, 2048, 248320] -> 402-410 TF vs muBLAS 329-352 TF (+16.3% to +22.1%!)
      if (N == 2048 && K >= 65536 && M >= 2048 && M <= 16384) return 1;
    } else if (layout == 2) {
      // Strictly proven L2-flush A/B faster Qwen4 NT dW shapes (zero regressions across T=49k/61k/69k!):
      if (K >= 16384) {
        if (M == 2048 && N == 512) return 1;                 // 293-337 TF vs 201-230 TF (+45.9% to +48.5%!)
        if (M == 1024 && N == 2048) return 1;                // 362-373 TF vs 298-311 TF (+18.9% to +21.5%!)
        if (M == 8192 && N == 256) return 1;                 // 288-310 TF vs 197-277 TF (+11.8% to +46.3%!)
        if (M == 256 && N == 8192 && K <= 65536) return 1;   // 277-289 TF vs 243-260 TF (+11.2% to +13.9%!)
        if (M == 4096 && N == 2048) return 1;                // 403-412 TF vs 350-358 TF (+14.4% to +15.3%!)
        if (M == 2048 && N == 4096) return 1;                // 406-414 TF vs 353-363 TF (+14.0% to +15.2%!)
        if (M == 8192 && N == 2048 && K >= 32768) return 1;  // 402-408 TF vs 391-394 TF (+2.9% to +3.9%!)
      }
    }
  } else if (beta_mode == 1) {
    // Wave-starved NT dW with beta=1 accumulation (pure SK2 -> 128-bit uint4 red_det beta=1):
    if (layout == 2 && K >= 16384) {
      if ((M == 2048 && N == 512) || (M == 1024 && N == 2048) || (M == 8192 && N == 256)) return 1;
    }
  }
  return 0;
}

// Unified C API supporting TN (0), NN (1), NT (2) and beta_mode=0 (overwrite) / beta_mode=1 (C += A @ B).
extern "C" int dense_gemm_v2_launch(
    const void* A, const void* B, void* C, int M, int N, int K, int layout, int beta_mode, void* stream) {
  if (M <= 0 || N <= 0 || K <= 0 || layout < 0 || layout > 2 || (beta_mode != 0 && beta_mode != 1)) return -1;
  int a_c = (layout == 2) ? M : K;
  int b_c = (layout == 0) ? K : N;
  if ((a_c & 7) != 0 || (b_c & 7) != 0) return -4;  // requires 16B alignment

  MUtensorDescriptor dA{}, dB{};
  int                rc = 0;
  if (layout == 0) {
    rc |= qwen4_dense_gemm_v2::encode_2d_bf16_desc(&dA, A, K, M);
    rc |= qwen4_dense_gemm_v2::encode_2d_bf16_desc(&dB, B, K, N);
  } else if (layout == 1) {
    rc |= qwen4_dense_gemm_v2::encode_2d_bf16_desc(&dA, A, K, M);
    rc |= qwen4_dense_gemm_v2::encode_2d_bf16_desc(&dB, B, N, K);
  } else {
    rc |= qwen4_dense_gemm_v2::encode_2d_bf16_desc(&dA, A, M, K);
    rc |= qwen4_dense_gemm_v2::encode_2d_bf16_desc(&dB, B, N, K);
  }
  if (rc != 0) return -3;

  auto st = reinterpret_cast<musaStream_t>(stream);
  int  tm = (M + 255) >> 8, tn = (N + 255) >> 8, tot = tm * tn;

  if (layout == 1) {
    // NN: LM Head dH (4k: B-persist, 8k: A-persist) & nn_512x2048 (A-persist)
    if (beta_mode == 0) {
      if (M <= 4096 && K >= 65536) {
        return qwen4_dense_gemm_v2::launch_dpsk1<false, true, 2, false, true, 1, 1, 2, 3, 64, false>(
            dA, dB, C, M, N, K, st);
      }
      return qwen4_dense_gemm_v2::launch_dpsk1<false, true, 2, false, true, 2, 3, 1, 1, 64, false>(
          dA, dB, C, M, N, K, st);
    } else {
      return qwen4_dense_gemm_v2::launch_dpsk1<false, true, 2, false, true, 1, 1, 2, 3, 64, true>(
          dA, dB, C, M, N, K, st);
    }
  }

  if (layout == 2) {
    // NT dW:
    // 1) Wave-starved tot < 60 -> Pure 2-Subphase Split-K ONLY (100% 60-MP saturation!)
    if (tot < 60 && K >= 4096) {
      if (beta_mode == 0) {
        if (M == 8192 && N == 256) {
          // Wide-M Narrow-N: pin A=(2,3), B=(1,1) -> 318 TF!
          return qwen4_dense_gemm_v2::launch_sk2_only<true, true, 2, false, true, 2, 3, 1, 1, 64, false>(
              dA, dB, C, M, N, K, st);
        }
        if ((M == 256 && N == 8192) || (M == 1024 && N == 2048)) {
          // Narrow-M / 1024x2048: B=(2,3), pf128 -> 286 TF / 387 TF!
          return qwen4_dense_gemm_v2::launch_sk2_only<true, true, 2, false, true, 1, 1, 2, 3, 128, false>(
              dA, dB, C, M, N, K, st);
        }
        // nt_2048x512 (349 TF!) & nt_1280x2048 (399.6 TF!): B=(2,3), pf64
        return qwen4_dense_gemm_v2::launch_sk2_only<true, true, 2, false, true, 1, 1, 2, 3, 64, false>(
            dA, dB, C, M, N, K, st);
      } else {
        if (M == 8192 && N == 256) {
          return qwen4_dense_gemm_v2::launch_sk2_only<true, true, 2, false, true, 2, 3, 1, 1, 64, true>(
              dA, dB, C, M, N, K, st);
        }
        return qwen4_dense_gemm_v2::launch_sk2_only<true, true, 2, false, true, 1, 1, 2, 3, 64, true>(
            dA, dB, C, M, N, K, st);
      }
    }
    // 2) Large NT (dp > 0):
    if (beta_mode == 0) {
      if (M == 8192 && N == 2048) {
        // rem=16 -> 2-subphase 12x5+4x15 -> 407.6 TF!
        return qwen4_dense_gemm_v2::launch_dpsk2<true, true, 2, false, true, 1, 1, 2, 3, 64, false>(
            dA, dB, C, M, N, K, st);
      }
      if (M == 4096 && N == 2048) {
        // rem=8 -> 1-subphase 8x7, A=(2,2) B=(2,2) -> 417.5 TF!
        return qwen4_dense_gemm_v2::launch_dpsk1<true, true, 2, false, true, 2, 2, 2, 2, 64, false>(
            dA, dB, C, M, N, K, st);
      }
      // nt_2048x4096 (412+ TF!) & general NT
      return qwen4_dense_gemm_v2::launch_dpsk1<true, true, 2, false, true, 1, 1, 2, 3, 128, false>(
          dA, dB, C, M, N, K, st);
    } else {
      return qwen4_dense_gemm_v2::launch_dpsk1<true, true, 2, false, true, 1, 1, 2, 3, 64, true>(
          dA, dB, C, M, N, K, st);
    }
  }

  // layout == 0 (TN fallback support for API completeness)
  if (beta_mode == 0) {
    return qwen4_dense_gemm_v2::launch_dpsk1<false, false, 2, false, true, 1, 1, 2, 3, 64, false>(
        dA, dB, C, M, N, K, st);
  } else {
    return qwen4_dense_gemm_v2::launch_dpsk1<false, false, 2, false, true, 1, 1, 2, 3, 64, true>(
        dA, dB, C, M, N, K, st);
  }
}

extern "C" int dense_gemm_v2_launch_b0(
    const void* A, const void* B, void* C, int M, int N, int K, int layout, void* stream) {
  return dense_gemm_v2_launch(A, B, C, M, N, K, layout, 0, stream);
}
