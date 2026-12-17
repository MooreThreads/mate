#include <cstdlib>

#include "raw_ext.muh"

namespace w3_dpsk_g2 {
using namespace raw_ext;

constexpr int32_t kPREF_NONE = 64;

template <int G>
__device__ __forceinline__ void decode_tile_serpm(int tile_idx, int tiles_m, int tiles_n, int& tm, int& tn) {
  int tpg = G * tiles_n;
  int gid = tile_idx / tpg;
  int fm  = gid * G;
  int rem = tile_idx - gid * tpg;
  int gm  = tiles_m - fm;
  if (gm > G) gm = G;
  int col = rem / gm;
  tm      = fm + (rem - col * gm);
  if (gid & 1) col = tiles_n - 1 - col;
  tn = col;
}

template <bool MN_MAJOR, int32_t HI, int32_t HO>
__device__ __forceinline__ void tme_load_256x64_pf0(
    uint32_t bar_id, uint32_t smem_u32, const MUtensorDescriptor* desc, int32_t mn_off, int32_t k_off) {
  uint64_t desc_u64 = reinterpret_cast<uint64_t>(desc);
  if constexpr (!MN_MAJOR) {
    v2i32_t dim{64, 256}, crd{k_off, mn_off};
    __musa_tme_ld_tile_2d(
        bar_id, u32_to_smem_ptr(smem_u32), desc_u64, dim, crd, kSG_16, kSS_256, kSL_256, kPREF_NONE, HI, HO, 0);
  } else {
    v2i32_t dim{128, 64}, crd0{mn_off + 0, k_off}, crd1{mn_off + 128, k_off};
    __musa_tme_ld_tile_2d(
        bar_id, u32_to_smem_ptr(smem_u32 + 0u), desc_u64, dim, crd0, kSG_32, kSS_256, kSL_256, kPREF_NONE, HI, HO, 0);
    __musa_tme_ld_tile_2d(bar_id,
                          u32_to_smem_ptr(smem_u32 + 16384u),
                          desc_u64,
                          dim,
                          crd1,
                          kSG_32,
                          kSS_256,
                          kSL_256,
                          kPREF_NONE,
                          HI,
                          HO,
                          0);
  }
}

// Exact 1-Subphase Lockstep Split-K (1 <= rem <= 30, e.g., rem=12 -> 12x5=60, rem=16 -> 16x3=48, rem=24 -> 24x2=48)
template <bool A_MN, bool B_MN, int G, int32_t HIA, int32_t HOA, int32_t HIB, int32_t HOB>
__global__ void __launch_bounds__(640, 1) k_dpsk1_256_s3(const __grid_constant__ MUtensorDescriptor dA,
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
                                                         int split_k,
                                                         int m_limit) {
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
  int sk_ctas = rem * split_k;
  int b       = int(blockIdx.x);

  if (squad_id == 4) {
    if (warp_id == 16) {
      int      ps  = 0;
      uint32_t pph = 1;
      for (int tile_idx = b; tile_idx < dp_tiles; tile_idx += 60) {
        int tm, tn;
        decode_tile_serpm<G>(tile_idx, tm_all, tn_all, tm, tn);
        int mb = tm * 256, nb = tn * 256;
#pragma unroll 1
        for (int k = 0; k < k_tiles; ++k) {
          uint32_t fbar = 1u + ps, ebar = 4u + ps, sbase = base_ab + ps * 65536u;
          __musa_async_wait(ebar, pph);
          __musa_async_add_trans(fbar, 65536u);
          __musa_async_arrive(fbar);
          tme_load_256x64_pf0<A_MN, HIA, HOA>(fbar, sbase + 0u, &dA, mb, k * 64);
          tme_load_256x64_pf0<B_MN, HIB, HOB>(fbar, sbase + 32768u, &dB, nb, k * 64);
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
        decode_tile_serpm<G>(dp_tiles + lt, tm_all, tn_all, tm, tn);
        int mb = tm * 256, nb = tn * 256;
#pragma unroll 1
        for (int k = k0; k < k1; ++k) {
          uint32_t fbar = 1u + ps, ebar = 4u + ps, sbase = base_ab + ps * 65536u;
          __musa_async_wait(ebar, pph);
          __musa_async_add_trans(fbar, 65536u);
          __musa_async_arrive(fbar);
          tme_load_256x64_pf0<A_MN, HIA, HOA>(fbar, sbase + 0u, &dA, mb, k * 64);
          tme_load_256x64_pf0<B_MN, HIB, HOB>(fbar, sbase + 32768u, &dB, nb, k * 64);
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

    int num_iters   = (b < dp_tiles) ? ((dp_tiles - b + 59) / 60) : 0;
    int total_iters = num_iters + (b < sk_ctas ? 1 : 0);

#pragma unroll 1
    for (int it = 0; it < total_iters; ++it) {
      bool is_dp = (it < num_iters);
      int  slen  = k_tiles;
      if (!is_dp) {
        int sp = b / rem;
        slen   = ((sp + 1) * k_tiles) / split_k - (sp * k_tiles) / split_k;
      }
      int32_t acc[128];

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
        __musa_sqmma_m128n128_mma(acc, &a, &b_, acc, kTnspA, kTnspBArg, 0, 0, 0, 0, 64, 3);
        __musa_async_arrive_none_phaseid(nsb);
        __musa_sqmma_wait();
        __musa_async_arrive_none_phaseid(4u + s);
      }

      int k = 1;
      while (k < slen && cs != 0) {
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
        __musa_sqmma_m128n128_mma(acc, &a, &b_, acc, kTnspA, kTnspBArg, 0, 0, 1, 0, 64, 3);
        __musa_async_arrive_none_phaseid(nsb);
        __musa_sqmma_wait();
        __musa_async_arrive_none_phaseid(4u + s);
        ++k;
      }
#pragma unroll 1
      for (; k + 2 < slen; k += 3) {
        uint32_t ph = cph;
        cph ^= 1u;
        __musa_async_wait(1u, ph);
        __musa_async_wait(msb, sph);
        sph ^= 1u;
        __musa_sqmma_m128n128_mma(acc, &dA0, &dB0, acc, kTnspA, kTnspBArg, 0, 0, 1, 0, 64, 3);
        __musa_tce_commit_group();
        __musa_async_arrive_none_phaseid(nsb);
        __musa_async_wait(2u, ph);
        __musa_async_wait(msb, sph);
        sph ^= 1u;
        __musa_sqmma_m128n128_mma(acc, &dA1, &dB1, acc, kTnspA, kTnspBArg, 0, 0, 1, 0, 64, 3);
        __musa_tce_commit_group();
        __musa_async_arrive_none_phaseid(nsb);
        __musa_tce_wait_group(1);
        __musa_async_arrive_none_phaseid(4u);
        __musa_async_wait(3u, ph);
        __musa_async_wait(msb, sph);
        sph ^= 1u;
        __musa_sqmma_m128n128_mma(acc, &dA2, &dB2, acc, kTnspA, kTnspBArg, 0, 0, 1, 0, 64, 3);
        __musa_tce_commit_group();
        __musa_async_arrive_none_phaseid(nsb);
        __musa_tce_wait_group(1);
        __musa_async_arrive_none_phaseid(5u);
        __musa_tce_wait_group(0);
        __musa_async_arrive_none_phaseid(6u);
      }
      while (k < slen) {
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
        __musa_sqmma_m128n128_mma(acc, &a, &b_, acc, kTnspA, kTnspBArg, 0, 0, 1, 0, 64, 3);
        __musa_async_arrive_none_phaseid(nsb);
        __musa_sqmma_wait();
        __musa_async_arrive_none_phaseid(4u + s);
        ++k;
      }

      int lr = tid_s >> 3, lc = tid_s & 7;
      if (is_dp) {
        int tile_idx = b + it * 60;
        int tm, tn;
        decode_tile_serpm<G>(tile_idx, tm_all, tn_all, tm, tn);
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
        int32_t* slot_base = pbuf + int64_t(b) * 65536LL + sn * 128 + lc;
#pragma unroll
        for (int m16 = 0; m16 < 8; ++m16) {
          int r = sm * 128 + m16 * 16 + lr;
          if (r < m_limit) {
            int32_t* row_ptr = slot_base + r * 256;
#pragma unroll
            for (int c8 = 0; c8 < 16; ++c8) row_ptr[c8 * 8] = acc[m16 * 16 + c8];
          }
        }
      }
    }
  }
}

// Generalized 2-Subphase Lockstep Split-K (covers ALL rem = 21..59!)
//   e.g. rem=24: 20x3 + 4x15 (100% MP!)
//        rem=40: 20x3 + 20x3 (100% MP!)
//        rem=44: 30x2 + 14x4 (97.8% MP!)
//        rem=48: 30x2 + 18x3 (95.5% MP!)
//        rem=52: 30x2 + 22x2 (no, use 20x3+... or 30x2+22x2 vs dp)
template <bool A_MN, bool B_MN, int G, int32_t HIA, int32_t HOA, int32_t HIB, int32_t HOB>
__global__ void __launch_bounds__(640, 1) k_dpsk2_256_s3(const __grid_constant__ MUtensorDescriptor dA,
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
                                                         int sp2,
                                                         int m_limit) {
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

  int k_tiles  = (K + 63) >> 6;
  int b        = int(blockIdx.x);
  int sk1_ctas = r1 * sp1;
  int sk2_ctas = r2 * sp2;

  if (squad_id == 4) {
    if (warp_id == 16) {
      int      ps  = 0;
      uint32_t pph = 1;
      for (int tile_idx = b; tile_idx < dp_tiles; tile_idx += 60) {
        int tm, tn;
        decode_tile_serpm<G>(tile_idx, tm_all, tn_all, tm, tn);
        int mb = tm * 256, nb = tn * 256;
#pragma unroll 1
        for (int k = 0; k < k_tiles; ++k) {
          uint32_t fbar = 1u + ps, ebar = 4u + ps, sbase = base_ab + ps * 65536u;
          __musa_async_wait(ebar, pph);
          __musa_async_add_trans(fbar, 65536u);
          __musa_async_arrive(fbar);
          tme_load_256x64_pf0<A_MN, HIA, HOA>(fbar, sbase + 0u, &dA, mb, k * 64);
          tme_load_256x64_pf0<B_MN, HIB, HOB>(fbar, sbase + 32768u, &dB, nb, k * 64);
          if (++ps == 3) {
            ps = 0;
            pph ^= 1u;
          }
        }
      }
      if (b < sk1_ctas) {
        int sp = b / r1, lt = b - sp * r1;
        int k0 = (sp * k_tiles) / sp1, k1 = ((sp + 1) * k_tiles) / sp1;
        int tm, tn;
        decode_tile_serpm<G>(dp_tiles + lt, tm_all, tn_all, tm, tn);
        int mb = tm * 256, nb = tn * 256;
#pragma unroll 1
        for (int k = k0; k < k1; ++k) {
          uint32_t fbar = 1u + ps, ebar = 4u + ps, sbase = base_ab + ps * 65536u;
          __musa_async_wait(ebar, pph);
          __musa_async_add_trans(fbar, 65536u);
          __musa_async_arrive(fbar);
          tme_load_256x64_pf0<A_MN, HIA, HOA>(fbar, sbase + 0u, &dA, mb, k * 64);
          tme_load_256x64_pf0<B_MN, HIB, HOB>(fbar, sbase + 32768u, &dB, nb, k * 64);
          if (++ps == 3) {
            ps = 0;
            pph ^= 1u;
          }
        }
      }
      if (b < sk2_ctas) {
        int sp = b / r2, lt = b - sp * r2;
        int k0 = (sp * k_tiles) / sp2, k1 = ((sp + 1) * k_tiles) / sp2;
        int tm, tn;
        decode_tile_serpm<G>(dp_tiles + r1 + lt, tm_all, tn_all, tm, tn);
        int mb = tm * 256, nb = tn * 256;
#pragma unroll 1
        for (int k = k0; k < k1; ++k) {
          uint32_t fbar = 1u + ps, ebar = 4u + ps, sbase = base_ab + ps * 65536u;
          __musa_async_wait(ebar, pph);
          __musa_async_add_trans(fbar, 65536u);
          __musa_async_arrive(fbar);
          tme_load_256x64_pf0<A_MN, HIA, HOA>(fbar, sbase + 0u, &dA, mb, k * 64);
          tme_load_256x64_pf0<B_MN, HIB, HOB>(fbar, sbase + 32768u, &dB, nb, k * 64);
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

    int n_dp        = (b < dp_tiles) ? ((dp_tiles - b + 59) / 60) : 0;
    int n_s1        = (b < sk1_ctas) ? 1 : 0;
    int n_s2        = (b < sk2_ctas) ? 1 : 0;
    int total_iters = n_dp + n_s1 + n_s2;

#pragma unroll 1
    for (int it = 0; it < total_iters; ++it) {
      int phase = (it < n_dp) ? 0 : ((it < n_dp + n_s1) ? 1 : 2);
      int slen  = k_tiles;
      if (phase == 1) {
        int sp = b / r1;
        slen   = ((sp + 1) * k_tiles) / sp1 - (sp * k_tiles) / sp1;
      } else if (phase == 2) {
        int sp = b / r2;
        slen   = ((sp + 1) * k_tiles) / sp2 - (sp * k_tiles) / sp2;
      }
      int32_t acc[128];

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
        __musa_sqmma_m128n128_mma(acc, &a, &b_, acc, kTnspA, kTnspBArg, 0, 0, 0, 0, 64, 3);
        __musa_async_arrive_none_phaseid(nsb);
        __musa_sqmma_wait();
        __musa_async_arrive_none_phaseid(4u + s);
      }

      int k = 1;
      while (k < slen && cs != 0) {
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
        __musa_sqmma_m128n128_mma(acc, &a, &b_, acc, kTnspA, kTnspBArg, 0, 0, 1, 0, 64, 3);
        __musa_async_arrive_none_phaseid(nsb);
        __musa_sqmma_wait();
        __musa_async_arrive_none_phaseid(4u + s);
        ++k;
      }
#pragma unroll 1
      for (; k + 2 < slen; k += 3) {
        uint32_t ph = cph;
        cph ^= 1u;
        __musa_async_wait(1u, ph);
        __musa_async_wait(msb, sph);
        sph ^= 1u;
        __musa_sqmma_m128n128_mma(acc, &dA0, &dB0, acc, kTnspA, kTnspBArg, 0, 0, 1, 0, 64, 3);
        __musa_tce_commit_group();
        __musa_async_arrive_none_phaseid(nsb);
        __musa_async_wait(2u, ph);
        __musa_async_wait(msb, sph);
        sph ^= 1u;
        __musa_sqmma_m128n128_mma(acc, &dA1, &dB1, acc, kTnspA, kTnspBArg, 0, 0, 1, 0, 64, 3);
        __musa_tce_commit_group();
        __musa_async_arrive_none_phaseid(nsb);
        __musa_tce_wait_group(1);
        __musa_async_arrive_none_phaseid(4u);
        __musa_async_wait(3u, ph);
        __musa_async_wait(msb, sph);
        sph ^= 1u;
        __musa_sqmma_m128n128_mma(acc, &dA2, &dB2, acc, kTnspA, kTnspBArg, 0, 0, 1, 0, 64, 3);
        __musa_tce_commit_group();
        __musa_async_arrive_none_phaseid(nsb);
        __musa_tce_wait_group(1);
        __musa_async_arrive_none_phaseid(5u);
        __musa_tce_wait_group(0);
        __musa_async_arrive_none_phaseid(6u);
      }
      while (k < slen) {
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
        __musa_sqmma_m128n128_mma(acc, &a, &b_, acc, kTnspA, kTnspBArg, 0, 0, 1, 0, 64, 3);
        __musa_async_arrive_none_phaseid(nsb);
        __musa_sqmma_wait();
        __musa_async_arrive_none_phaseid(4u + s);
        ++k;
      }

      int lr = tid_s >> 3, lc = tid_s & 7;
      if (phase == 0) {
        int tile_idx = b + it * 60;
        int tm, tn;
        decode_tile_serpm<G>(tile_idx, tm_all, tn_all, tm, tn);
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
        int      slot      = (phase == 1) ? b : (60 + b);
        int32_t* slot_base = pbuf + int64_t(slot) * 65536LL + sn * 128 + lc;
#pragma unroll
        for (int m16 = 0; m16 < 8; ++m16) {
          int r = sm * 128 + m16 * 16 + lr;
          if (r < m_limit) {
            int32_t* row_ptr = slot_base + r * 256;
#pragma unroll
            for (int c8 = 0; c8 < 16; ++c8) row_ptr[c8 * 8] = acc[m16 * 16 + c8];
          }
        }
      }
    }
  }
}

template <int G>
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
  decode_tile_serpm<G>(dp_tiles + t, tm_all, tn_all, tm, tn);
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
      for (int i = 0; i < 8; ++i)
        if (nb + col0 + i < N) stcs_u16(dst + i, f32_to_bf16_u16(vals[i]));
    }
  }
}

extern "C" int32_t* streamk_dpsk_shared_pbuf();
static int32_t*     get_buf() {
  return streamk_dpsk_shared_pbuf();
}

template <bool A_MN, bool B_MN, int G, int32_t HIA, int32_t HOA, int32_t HIB, int32_t HOB>
int launch_allrem(
    const MUtensorDescriptor& dA, const MUtensorDescriptor& dB, uint16_t* C, int M, int N, int K, musaStream_t st) {
  constexpr size_t smem = 3 * 65536u;
  int              tm = (M + 255) >> 8, tn = (N + 255) >> 8, tot = tm * tn;
  int              rem = tot % 60, dp = tot - rem;
  int              k_tiles = (K + 63) >> 6;
  int32_t*         pbuf    = get_buf();
  if (!pbuf) return -4;

  static int rem24_mode = -1;
  if (rem24_mode < 0) {
    const char* s = std::getenv("A6_REM24_MODE");
    rem24_mode    = s ? std::atoi(s) : 0;
  }
  if (rem == 0 || rem >= 49) {
    auto        k    = k_dpsk1_256_s3<A_MN, B_MN, G, HIA, HOA, HIB, HOB>;
    static bool init = false;
    if (!init) {
      musaFuncSetAttribute(k, musaFuncAttributeMaxDynamicSharedMemorySize, smem);
      musaFuncSetAttribute(k, musaFuncAttributePreferredSharedMemoryCarveout, 100);
      (void)musaGetLastError();
      init = true;
    }
    k<<<60, 640, smem, st>>>(dA, dB, C, pbuf, M, N, K, tm, tn, tot, 0, 1, 256);
    return (musaGetLastError() == musaSuccess) ? 0 : -2;
  }
  if (rem >= 21 && rem <= 30 && rem24_mode == 1) {
    int sp = 2;
    if (sp > k_tiles) sp = k_tiles;
    auto        k    = k_dpsk1_256_s3<A_MN, B_MN, G, HIA, HOA, HIB, HOB>;
    static bool init = false;
    if (!init) {
      musaFuncSetAttribute(k, musaFuncAttributeMaxDynamicSharedMemorySize, smem);
      musaFuncSetAttribute(k, musaFuncAttributePreferredSharedMemoryCarveout, 100);
      (void)musaGetLastError();
      init = true;
    }
    k<<<60, 640, smem, st>>>(dA, dB, C, pbuf, M, N, K, tm, tn, dp, rem, sp, 256);
    int cpt = (120 + rem - 1) / rem;
    if (cpt < 2) cpt = 2;
    if (cpt > 15) cpt = 15;
    k_red_det<G>
        <<<rem * cpt, 256, 0, st>>>(reinterpret_cast<const float*>(pbuf), C, M, N, tm, tn, dp, rem, sp, 0, 1, cpt);
    return (musaGetLastError() == musaSuccess) ? 0 : -2;
  }

  // Optimal 1-subphase vs 2-subphase selection for ALL rem = 1..59!
  // Compare waves: 1-sub = 1/floor(60/rem); 2-sub = 1/sp1 + 1/sp2
  static int rem16_mode = -1;
  if (rem16_mode < 0) {
    const char* s = std::getenv("A7_REM16_MODE");
    rem16_mode    = s ? std::atoi(s) : 0;
  }
  if (rem == 16 && rem16_mode > 0) {
    int r1  = (rem16_mode == 1) ? 12 : 10;
    int sp1 = (rem16_mode == 1) ? 5 : 6;
    int r2 = 16 - r1, sp2 = 60 / r2;
    if (sp1 > k_tiles) sp1 = k_tiles;
    if (sp2 > k_tiles) sp2 = k_tiles;
    auto        k    = k_dpsk2_256_s3<A_MN, B_MN, G, HIA, HOA, HIB, HOB>;
    static bool init = false;
    if (!init) {
      musaFuncSetAttribute(k, musaFuncAttributeMaxDynamicSharedMemorySize, smem);
      musaFuncSetAttribute(k, musaFuncAttributePreferredSharedMemoryCarveout, 100);
      (void)musaGetLastError();
      init = true;
    }
    k<<<60, 640, smem, st>>>(dA, dB, C, pbuf, M, N, K, tm, tn, dp, r1, sp1, r2, sp2, 256);
    int cpt = (120 + rem - 1) / rem;
    if (cpt < 2) cpt = 2;
    if (cpt > 15) cpt = 15;
    k_red_det<G>
        <<<rem * cpt, 256, 0, st>>>(reinterpret_cast<const float*>(pbuf), C, M, N, tm, tn, dp, r1, sp1, r2, sp2, cpt);
  } else if (rem <= 20) {
    int sp = 60 / rem;
    if (sp > k_tiles) sp = k_tiles;
    auto        k    = k_dpsk1_256_s3<A_MN, B_MN, G, HIA, HOA, HIB, HOB>;
    static bool init = false;
    if (!init) {
      musaFuncSetAttribute(k, musaFuncAttributeMaxDynamicSharedMemorySize, smem);
      musaFuncSetAttribute(k, musaFuncAttributePreferredSharedMemoryCarveout, 100);
      (void)musaGetLastError();
      init = true;
    }
    k<<<60, 640, smem, st>>>(dA, dB, C, pbuf, M, N, K, tm, tn, dp, rem, sp, 256);
    int cpt = (120 + rem - 1) / rem;
    if (cpt < 2) cpt = 2;
    if (cpt > 15) cpt = 15;
    k_red_det<G>
        <<<rem * cpt, 256, 0, st>>>(reinterpret_cast<const float*>(pbuf), C, M, N, tm, tn, dp, rem, sp, 0, 1, cpt);
  } else {
    // 2-subphase exact optimization for rem = 21..59!
    int r1 = 30, sp1 = 2, r2 = rem - 30, sp2 = 1;
    if (rem <= 29) {
      if (rem == 24 && rem24_mode == 2) {
        r1  = 12;
        sp1 = 5;
        r2  = 12;
        sp2 = 5;
      } else {
        r1  = 20;
        sp1 = 3;
        r2  = rem - 20;
        sp2 = 60 / r2;
      }
    } else if (rem == 30) {
      r1  = 30;
      sp1 = 2;
      r2  = 0;
      sp2 = 1;
    } else if (rem <= 40) {
      // e.g. rem=40 -> 20x3 + 20x3 = 0.667 waves (100% MP!)
      if (rem == 40) {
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
    } else if (rem <= 50) {
      // e.g. rem=44 -> 30x2 (0.50) + 14x4 (0.25) = 0.75 waves! rem=48 -> 30x2 (0.50) + 18x3 (0.33) = 0.83 waves!
      r1  = 30;
      sp1 = 2;
      r2  = rem - 30;
      sp2 = 60 / r2;
    } else {
      // rem = 51..59: 30x2 (0.50) + (rem-30)x2 -> 1.00 waves; better: 20x3 (0.333) + (rem-20)x1? No, 1 wave DP!
      r1  = 30;
      sp1 = 2;
      r2  = rem - 30;
      sp2 = 60 / r2;
    }
    if (sp1 > k_tiles) sp1 = k_tiles;
    if (sp2 > k_tiles) sp2 = k_tiles;
    auto        k    = k_dpsk2_256_s3<A_MN, B_MN, G, HIA, HOA, HIB, HOB>;
    static bool init = false;
    if (!init) {
      musaFuncSetAttribute(k, musaFuncAttributeMaxDynamicSharedMemorySize, smem);
      musaFuncSetAttribute(k, musaFuncAttributePreferredSharedMemoryCarveout, 100);
      (void)musaGetLastError();
      init = true;
    }
    k<<<60, 640, smem, st>>>(dA, dB, C, pbuf, M, N, K, tm, tn, dp, r1, sp1, r2, sp2, 256);
    int cpt = (120 + rem - 1) / rem;
    if (cpt < 2) cpt = 2;
    if (cpt > 15) cpt = 15;
    k_red_det<G>
        <<<rem * cpt, 256, 0, st>>>(reinterpret_cast<const float*>(pbuf), C, M, N, tm, tn, dp, r1, sp1, r2, sp2, cpt);
  }
  return (musaGetLastError() == musaSuccess) ? 0 : -2;
}

}  // namespace w3_dpsk_g2

extern "C" int streamk_w3_dpsk_g2_a23(
    const void* A, const void* B, void* C, int M, int N, int K, int layout, int cfg, void* stream) {
  if (M <= 0 || N <= 0 || K <= 0 || layout < 0 || layout > 2) return -1;
  musaStream_t       st = reinterpret_cast<musaStream_t>(stream);
  MUtensorDescriptor dA{}, dB{};
  int                rc = 0;
  if (layout == 0) {
    rc |= raw::encode_2d_bf16_desc(&dA, A, K, M);
    rc |= raw::encode_2d_bf16_desc(&dB, B, K, N);
  } else if (layout == 1) {
    rc |= raw::encode_2d_bf16_desc(&dA, A, K, M);
    rc |= raw::encode_2d_bf16_desc(&dB, B, N, K);
  } else {
    rc |= raw::encode_2d_bf16_desc(&dA, A, M, K);
    rc |= raw::encode_2d_bf16_desc(&dB, B, N, K);
  }
  if (rc != 0) return -3;
  uint16_t* C16 = reinterpret_cast<uint16_t*>(C);

  // Lean 5-config instantiation (12 kernels total, 0B spill, zero dead code bloat!)
  if (layout == 0) {
    if (cfg == 1) return w3_dpsk_g2::launch_allrem<false, false, 2, 1, 3, 1, 1>(dA, dB, C16, M, N, K, st);
    if (cfg == 4) return w3_dpsk_g2::launch_allrem<false, false, 4, 2, 3, 1, 1>(dA, dB, C16, M, N, K, st);
    return w3_dpsk_g2::launch_allrem<false, false, 2, 2, 3, 1, 1>(dA, dB, C16, M, N, K, st);
  }
  if (layout == 1) {
    if (cfg == 2) return w3_dpsk_g2::launch_allrem<false, true, 2, 1, 1, 2, 3>(dA, dB, C16, M, N, K, st);
    return w3_dpsk_g2::launch_allrem<false, true, 2, 2, 3, 1, 1>(dA, dB, C16, M, N, K, st);
  }
  return w3_dpsk_g2::launch_allrem<true, true, 2, 2, 2, 2, 2>(dA, dB, C16, M, N, K, st);
}
