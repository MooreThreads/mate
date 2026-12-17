#include "raw_common.muh"

#ifndef RAW_DP_NS
#define RAW_DP_NS raw_clean
#endif

namespace RAW_DP_NS {
using namespace raw;

// ============================================================================
// 640t WS (4C + 1P) 256x256x64 STAGES=3 (192 KiB SMEM, 192 regs/t, 0 B SPILL!)
// ============================================================================
template <bool A_MN, bool B_MN, int GROUP, bool ALONG_N, int32_t HA, int32_t HB>
__global__ void __launch_bounds__(640, 1) gemm_dp_ws_256x256_s3(const __grid_constant__ MUtensorDescriptor desc_A,
                                                                const __grid_constant__ MUtensorDescriptor desc_B,
                                                                uint16_t* __restrict__ C,
                                                                int M,
                                                                int N,
                                                                int K,
                                                                int tiles_m,
                                                                int tiles_n,
                                                                int total_tiles) {
  __musa_async_bar_record(11);
  extern __shared__ __align__(256) uint8_t smem_ab[];
  uint32_t                                 base_ab = smem_to_u32(smem_ab);

  int tid = threadIdx.x, warp_id = tid >> 5, squad_id = tid >> 7;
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

  if (squad_id == 4) {
    if (warp_id == 16) {
      int      ps  = 0;
      uint32_t pph = 1;
      for (int tile_idx = blockIdx.x; tile_idx < total_tiles; tile_idx += gridDim.x) {
        int tm, tn;
        decode_tile_swizzled<GROUP, ALONG_N>(tile_idx, tiles_m, tiles_n, tm, tn);
        int mb = tm * 256, nb = tn * 256;
#pragma unroll 1
        for (int k = 0; k < k_tiles; ++k) {
          uint32_t fbar = 1u + ps, ebar = 4u + ps, sbase = base_ab + ps * 65536u;
          __musa_async_wait(ebar, pph);
          __musa_async_add_trans(fbar, 65536u);
          __musa_async_arrive(fbar);
          int koff = k * 64;
          tme_load_256x64<A_MN, HA>(fbar, sbase + 0u, &desc_A, mb, koff);
          tme_load_256x64<B_MN, HB>(fbar, sbase + 32768u, &desc_B, nb, koff);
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

    int32_t dA0 = make_sqmma_desc_u32(base_ab + 0u + sm * 16384u, kLsA, kSgA);
    int32_t dB0 = make_sqmma_desc_u32(base_ab + 0u + (2 + sn) * 16384u, kLsB, kSgB);
    int32_t dA1 = make_sqmma_desc_u32(base_ab + 65536u + sm * 16384u, kLsA, kSgA);
    int32_t dB1 = make_sqmma_desc_u32(base_ab + 65536u + (2 + sn) * 16384u, kLsB, kSgB);
    int32_t dA2 = make_sqmma_desc_u32(base_ab + 131072u + sm * 16384u, kLsA, kSgA);
    int32_t dB2 = make_sqmma_desc_u32(base_ab + 131072u + (2 + sn) * 16384u, kLsB, kSgB);

    uint32_t msb = 7u + squad_id, nsb = 7u + ((squad_id + 1) & 3), sph = (squad_id == 0) ? 1u : 0u;
    int      cs  = 0;
    uint32_t cph = 0;

    for (int tile_idx = blockIdx.x; tile_idx < total_tiles; tile_idx += gridDim.x) {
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
        int32_t a = (s == 0) ? dA0 : ((s == 1) ? dA1 : dA2);
        int32_t b = (s == 0) ? dB0 : ((s == 1) ? dB1 : dB2);
        __musa_sqmma_m128n128_mma(acc, &a, &b, acc, kTnspA, kTnspBArg, 0, 0, 0, 0, 64, 3);
        __musa_async_arrive(nsb);
        __musa_sqmma_wait();
        __musa_async_arrive(4u + s);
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
        int32_t a = (s == 1) ? dA1 : dA2;
        int32_t b = (s == 1) ? dB1 : dB2;
        __musa_sqmma_m128n128_mma(acc, &a, &b, acc, kTnspA, kTnspBArg, 0, 0, 1, 0, 64, 3);
        __musa_async_arrive(nsb);
        __musa_sqmma_wait();
        __musa_async_arrive(4u + s);
        ++k;
      }

#pragma unroll 1
      for (; k + 2 < k_tiles; k += 3) {
        uint32_t ph = cph;
        cph ^= 1u;
        __musa_async_wait(1u, ph);
        __musa_async_wait(msb, sph);
        sph ^= 1u;
        __musa_sqmma_m128n128_mma(acc, &dA0, &dB0, acc, kTnspA, kTnspBArg, 0, 0, 1, 0, 64, 3);
        __musa_async_arrive(nsb);
        __musa_sqmma_wait();
        __musa_async_arrive(4u);
        __musa_async_wait(2u, ph);
        __musa_async_wait(msb, sph);
        sph ^= 1u;
        __musa_sqmma_m128n128_mma(acc, &dA1, &dB1, acc, kTnspA, kTnspBArg, 0, 0, 1, 0, 64, 3);
        __musa_async_arrive(nsb);
        __musa_sqmma_wait();
        __musa_async_arrive(5u);
        __musa_async_wait(3u, ph);
        __musa_async_wait(msb, sph);
        sph ^= 1u;
        __musa_sqmma_m128n128_mma(acc, &dA2, &dB2, acc, kTnspA, kTnspBArg, 0, 0, 1, 0, 64, 3);
        __musa_async_arrive(nsb);
        __musa_sqmma_wait();
        __musa_async_arrive(6u);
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
        int32_t a = (s == 0) ? dA0 : dA1;
        int32_t b = (s == 0) ? dB0 : dB1;
        __musa_sqmma_m128n128_mma(acc, &a, &b, acc, kTnspA, kTnspBArg, 0, 0, 1, 0, 64, 3);
        __musa_async_arrive(nsb);
        __musa_sqmma_wait();
        __musa_async_arrive(4u + s);
        ++k;
      }

      int tm, tn;
      decode_tile_swizzled<GROUP, ALONG_N>(tile_idx, tiles_m, tiles_n, tm, tn);
      int  sm_base = tm * 256 + sm * 128, sn_base = tn * 256 + sn * 128;
      int  lr = tid_s >> 3, lc = tid_s & 7;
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
    }
  }
}

// Lockstep L2-Atomic Split-K (0 B spill, K-lockstep L2 reuse, fits 100% in L2 for sm_ffn_dn!)
template <bool A_MN, bool B_MN, int32_t HA, int32_t HB>
__global__ void __launch_bounds__(640, 1) gemm_splitk_atm_256x256_s3(const __grid_constant__ MUtensorDescriptor desc_A,
                                                                     const __grid_constant__ MUtensorDescriptor desc_B,
                                                                     float* __restrict__ partial_buf,
                                                                     int K,
                                                                     int tiles_m,
                                                                     int tiles_n,
                                                                     int num_tiles,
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

  int k_tiles    = (K + 63) >> 6;
  int total_work = num_tiles * split_k;

  if (squad_id == 4) {
    if (warp_id == 16) {
      int      ps  = 0;
      uint32_t pph = 1;
      for (int w = blockIdx.x; w < total_work; w += gridDim.x) {
        int sp = w / num_tiles, lt = w - sp * num_tiles;
        int k0 = (sp * k_tiles) / split_k, k1 = ((sp + 1) * k_tiles) / split_k;
        int tm, tn;
        decode_tile_swizzled<4, false>(lt, tiles_m, tiles_n, tm, tn);
        int mb = tm * 256, nb = tn * 256;
#pragma unroll 1
        for (int k = k0; k < k1; ++k) {
          uint32_t fbar = 1u + ps, ebar = 4u + ps, sbase = base_ab + ps * 65536u;
          __musa_async_wait(ebar, pph);
          __musa_async_add_trans(fbar, 65536u);
          __musa_async_arrive(fbar);
          tme_load_256x64<A_MN, HA>(fbar, sbase + 0u, &desc_A, mb, k * 64);
          tme_load_256x64<B_MN, HB>(fbar, sbase + 32768u, &desc_B, nb, k * 64);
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

    for (int w = blockIdx.x; w < total_work; w += gridDim.x) {
      int     sp   = w / num_tiles;
      int     slen = ((sp + 1) * k_tiles) / split_k - (sp * k_tiles) / split_k;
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
        int32_t a = (s == 0) ? dA0 : ((s == 1) ? dA1 : dA2);
        int32_t b = (s == 0) ? dB0 : ((s == 1) ? dB1 : dB2);
        __musa_sqmma_m128n128_mma(acc, &a, &b, acc, kTnspA, kTnspBArg, 0, 0, 0, 0, 64, 3);
        __musa_async_arrive(nsb);
        __musa_sqmma_wait();
        __musa_async_arrive(4u + s);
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
        int32_t a = (s == 1) ? dA1 : dA2;
        int32_t b = (s == 1) ? dB1 : dB2;
        __musa_sqmma_m128n128_mma(acc, &a, &b, acc, kTnspA, kTnspBArg, 0, 0, 1, 0, 64, 3);
        __musa_async_arrive(nsb);
        __musa_sqmma_wait();
        __musa_async_arrive(4u + s);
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
        __musa_async_arrive(nsb);
        __musa_sqmma_wait();
        __musa_async_arrive(4u);
        __musa_async_wait(2u, ph);
        __musa_async_wait(msb, sph);
        sph ^= 1u;
        __musa_sqmma_m128n128_mma(acc, &dA1, &dB1, acc, kTnspA, kTnspBArg, 0, 0, 1, 0, 64, 3);
        __musa_async_arrive(nsb);
        __musa_sqmma_wait();
        __musa_async_arrive(5u);
        __musa_async_wait(3u, ph);
        __musa_async_wait(msb, sph);
        sph ^= 1u;
        __musa_sqmma_m128n128_mma(acc, &dA2, &dB2, acc, kTnspA, kTnspBArg, 0, 0, 1, 0, 64, 3);
        __musa_async_arrive(nsb);
        __musa_sqmma_wait();
        __musa_async_arrive(6u);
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
        int32_t a = (s == 0) ? dA0 : dA1;
        int32_t b = (s == 0) ? dB0 : dB1;
        __musa_sqmma_m128n128_mma(acc, &a, &b, acc, kTnspA, kTnspBArg, 0, 0, 1, 0, 64, 3);
        __musa_async_arrive(nsb);
        __musa_sqmma_wait();
        __musa_async_arrive(4u + s);
        ++k;
      }

      int    slot = w % num_tiles;
      int    lr = tid_s >> 3, lc = tid_s & 7;
      float* slot_base = partial_buf + int64_t(slot) * 65536LL + sn * 128 + lc;
#pragma unroll
      for (int m16 = 0; m16 < 8; ++m16) {
        int r = sm * 128 + m16 * 16 + lr;
        if (r < m_limit) {
          float* row_ptr = slot_base + r * 256;
#pragma unroll
          for (int c8 = 0; c8 < 16; ++c8) atomicAdd(row_ptr + c8 * 8, __int_as_float(acc[m16 * 16 + c8]));
        }
      }
    }
  }
}

__global__ void __launch_bounds__(256) f32_tiles_to_bf16(const float* __restrict__ partial_buf,
                                                         uint16_t* __restrict__ C,
                                                         int M,
                                                         int N,
                                                         int tiles_m,
                                                         int tiles_n,
                                                         int num_tiles,
                                                         int ctas_per_tile) {
  int lt = blockIdx.x / ctas_per_tile, sub = blockIdx.x - lt * ctas_per_tile;
  if (lt >= num_tiles) return;
  int tm, tn;
  decode_tile_swizzled<4, false>(lt, tiles_m, tiles_n, tm, tn);
  int  mb = tm * 256, nb = tn * 256;
  int  row0 = (threadIdx.x >> 5) + sub * 8, col0 = (threadIdx.x & 31) * 8;
  bool col_in = (nb + col0 + 8 <= N);
  int  rstep  = ctas_per_tile * 8;
  for (int r = row0; r < 256; r += rstep) {
    int gr = mb + r;
    if (gr >= M) continue;
    const float* p0  = partial_buf + int64_t(lt) * 65536LL + r * 256 + col0;
    float4       s0  = *reinterpret_cast<const float4*>(p0);
    float4       s1  = *reinterpret_cast<const float4*>(p0 + 4);
    uint16_t*    dst = C + int64_t(gr) * int64_t(N) + nb + col0;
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

static float* get_sk_buf() {
  static float* p = nullptr;
  if (!p) musaMalloc(&p, 64ULL * 65536ULL * sizeof(float));
  return p;
}

template <bool A_MN, bool B_MN, int GROUP, bool ALONG_N, int32_t HA, int32_t HB>
int launch_256_dp_impl(
    const MUtensorDescriptor& dA, const MUtensorDescriptor& dB, uint16_t* C, int M, int N, int K, musaStream_t st) {
  constexpr size_t smem = 3 * 65536u;
  auto             k    = gemm_dp_ws_256x256_s3<A_MN, B_MN, GROUP, ALONG_N, HA, HB>;
  static bool      init = false;
  if (!init) {
    musaFuncSetAttribute(k, musaFuncAttributeMaxDynamicSharedMemorySize, smem);
    musaFuncSetAttribute(k, musaFuncAttributePreferredSharedMemoryCarveout, 100);
    (void)musaGetLastError();
    init = true;
  }
  int tm = (M + 255) >> 8, tn = (N + 255) >> 8, tot = tm * tn;
  k<<<(tot < 60 ? tot : 60), 640, smem, st>>>(dA, dB, C, M, N, K, tm, tn, tot);
  return (musaGetLastError() == musaSuccess) ? 0 : -2;
}

int launch_256x256_s3(const MUtensorDescriptor& dA,
                      const MUtensorDescriptor& dB,
                      uint16_t*                 C,
                      int                       M,
                      int                       N,
                      int                       K,
                      int                       layout,
                      int                       cfg,
                      musaStream_t              st) {
  // cfg: 0=oo g4, 1=oo g8, 2=no g4 AlongN, 3=on g4, 4=nn g4, 5=splitk_atm (sp=5, no)
  if (cfg == 0) {
    if (layout == 0) return launch_256_dp_impl<false, false, 4, false, kHINT_ONCE, kHINT_ONCE>(dA, dB, C, M, N, K, st);
    if (layout == 1) return launch_256_dp_impl<false, true, 4, false, kHINT_ONCE, kHINT_ONCE>(dA, dB, C, M, N, K, st);
    return launch_256_dp_impl<true, true, 4, false, kHINT_ONCE, kHINT_ONCE>(dA, dB, C, M, N, K, st);
  } else if (cfg == 1) {
    if (layout == 0) return launch_256_dp_impl<false, false, 8, false, kHINT_ONCE, kHINT_ONCE>(dA, dB, C, M, N, K, st);
    if (layout == 1) return launch_256_dp_impl<false, true, 8, false, kHINT_ONCE, kHINT_ONCE>(dA, dB, C, M, N, K, st);
    return launch_256_dp_impl<true, true, 8, false, kHINT_ONCE, kHINT_ONCE>(dA, dB, C, M, N, K, st);
  } else if (cfg == 2) {
    if (layout == 0) return launch_256_dp_impl<false, false, 4, true, kHINT_NORMAL, kHINT_ONCE>(dA, dB, C, M, N, K, st);
    if (layout == 1) return launch_256_dp_impl<false, true, 4, true, kHINT_NORMAL, kHINT_ONCE>(dA, dB, C, M, N, K, st);
    return launch_256_dp_impl<true, true, 4, true, kHINT_NORMAL, kHINT_ONCE>(dA, dB, C, M, N, K, st);
  } else if (cfg == 3) {
    if (layout == 0)
      return launch_256_dp_impl<false, false, 4, false, kHINT_ONCE, kHINT_NORMAL>(dA, dB, C, M, N, K, st);
    if (layout == 1) return launch_256_dp_impl<false, true, 4, false, kHINT_ONCE, kHINT_NORMAL>(dA, dB, C, M, N, K, st);
    return launch_256_dp_impl<true, true, 4, false, kHINT_ONCE, kHINT_NORMAL>(dA, dB, C, M, N, K, st);
  } else if (cfg == 4) {
    if (layout == 0)
      return launch_256_dp_impl<false, false, 4, false, kHINT_NORMAL, kHINT_NORMAL>(dA, dB, C, M, N, K, st);
    if (layout == 1)
      return launch_256_dp_impl<false, true, 4, false, kHINT_NORMAL, kHINT_NORMAL>(dA, dB, C, M, N, K, st);
    return launch_256_dp_impl<true, true, 4, false, kHINT_NORMAL, kHINT_NORMAL>(dA, dB, C, M, N, K, st);
  } else {
    int tm = (M + 255) >> 8, tn = (N + 255) >> 8, tot = tm * tn;
    if (tot > 60) return launch_256_dp_impl<false, false, 4, false, kHINT_NORMAL, kHINT_ONCE>(dA, dB, C, M, N, K, st);
    constexpr size_t smem = 3 * 65536u;
    auto             k    = gemm_splitk_atm_256x256_s3<false, false, kHINT_NORMAL, kHINT_ONCE>;
    static bool      init = false;
    if (!init) {
      musaFuncSetAttribute(k, musaFuncAttributeMaxDynamicSharedMemorySize, smem);
      musaFuncSetAttribute(k, musaFuncAttributePreferredSharedMemoryCarveout, 100);
      (void)musaGetLastError();
      init = true;
    }
    float* pbuf = get_sk_buf();
    if (!pbuf) return -4;
    musaMemsetAsync(pbuf, 0, size_t(tot) * 65536ULL * sizeof(float), st);
    int sp = 5;
    k<<<60, 640, smem, st>>>(dA, dB, pbuf, K, tm, tn, tot, sp, 256);
    f32_tiles_to_bf16<<<tot * 4, 256, 0, st>>>(pbuf, C, M, N, tm, tn, tot, 4);
    return (musaGetLastError() == musaSuccess) ? 0 : -2;
  }
}

}  // namespace RAW_DP_NS
