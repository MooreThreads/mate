// Wave 2 Suite A Clean Standalone TU #1: Ultra-Folded Pipelined 256x256x64 STAGES=3 (0 B spill!)
// Combines:
//   - k+=3 pipelined __musa_tce_commit_group() + __musa_tce_wait_group(1)
//   - Hand-folded 1-IMUL_S64 epilogue + MOV_BST41 packing + PLAIN uint16_t L2 write-combining stores
//   - Compile-time CTA swizzle (G4 NormM, G2 SerpM, G4 SerpN) + Outer CACHE_PERSIST=3 / NORMAL + PREF=0/128
//   - Arbitrary 16B-aligned K (k_tiles = (K+63)>>6, NO K%64==0 restriction!) AND pre-encoded descriptor entrypoint!
#include <cstdlib>

#include "raw_ext.muh"

namespace w2_dp_ultra {
using namespace raw_ext;

using v4f_t  = float __attribute__((vector_size(16)));
using v4bf_t = __bf16 __attribute__((vector_size(8)));

__device__ __forceinline__ uint64_t f32x4_to_bf16x4_u64(int32_t a0, int32_t a1, int32_t a2, int32_t a3) {
  v4f_t  vf = {__int_as_float(a0), __int_as_float(a1), __int_as_float(a2), __int_as_float(a3)};
  v4bf_t vb = __builtin_convertvector(vf, v4bf_t);
  return *reinterpret_cast<const uint64_t*>(&vb);
}

template <bool MN_MAJOR, int32_t HI, int32_t HO, int32_t PREF>
__device__ __forceinline__ void tme_ld_256x64_p(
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
__device__ __forceinline__ void decode_tile_ct(int tile_idx, int tiles_m, int tiles_n, int& tile_m, int& tile_n) {
  if constexpr (!ALONG_N) {
    int group_size = GROUP * tiles_n;
    int group_id   = tile_idx / group_size;
    int first_m    = group_id * GROUP;
    int rem_m      = tiles_m - first_m;
    int cur_g      = rem_m < GROUP ? rem_m : GROUP;
    int in_group   = tile_idx - group_id * group_size;
    tile_m         = first_m + (in_group % cur_g);
    int tn_raw     = in_group / cur_g;
    tile_n         = (SERP && (group_id & 1)) ? (tiles_n - 1 - tn_raw) : tn_raw;
  } else {
    int group_size = GROUP * tiles_m;
    int group_id   = tile_idx / group_size;
    int first_n    = group_id * GROUP;
    int rem_n      = tiles_n - first_n;
    int cur_g      = rem_n < GROUP ? rem_n : GROUP;
    int in_group   = tile_idx - group_id * group_size;
    tile_n         = first_n + (in_group % cur_g);
    int tm_raw     = in_group / cur_g;
    tile_m         = (SERP && (group_id & 1)) ? (tiles_m - 1 - tm_raw) : tm_raw;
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
          int32_t PREF>
__global__ void __launch_bounds__(640, 1) k_dp_ultra_256_s3(const __grid_constant__ MUtensorDescriptor dA,
                                                            const __grid_constant__ MUtensorDescriptor dB,
                                                            uint16_t* __restrict__ C,
                                                            int M,
                                                            int N,
                                                            int K,
                                                            int tm_all,
                                                            int tn_all,
                                                            int tot_tiles) {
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

  if (squad_id == 4) {
    if (warp_id == 16) {
      int      ps  = 0;
      uint32_t pph = 1;
      for (int tile_idx = b; tile_idx < tot_tiles; tile_idx += gridDim.x) {
        int tm, tn;
        decode_tile_ct<GROUP, ALONG_N, SERP>(tile_idx, tm_all, tn_all, tm, tn);
        int mb = tm * 256, nb = tn * 256;
#pragma unroll 1
        for (int k = 0; k < k_tiles; ++k) {
          uint32_t fbar = 1u + ps, ebar = 4u + ps, sbase = base_ab + ps * 65536u;
          __musa_async_wait(ebar, pph);
          __musa_async_add_trans(fbar, 65536u);
          __musa_async_arrive_none_phaseid(fbar);
          tme_ld_256x64_p<A_MN, HAI, HAO, PREF>(fbar, sbase + 0u, &dA, mb, k * 64);
          tme_ld_256x64_p<B_MN, HBI, HBO, PREF>(fbar, sbase + 32768u, &dB, nb, k * 64);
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

    for (int tile_idx = b; tile_idx < tot_tiles; tile_idx += gridDim.x) {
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
        __musa_sqmma_m128n128_mma(acc, &a, &b_, acc, kTnspA, kTnspBArg, 0, 0, 1, 0, 64, 3);
        __musa_async_arrive_none_phaseid(nsb);
        __musa_sqmma_wait();
        __musa_async_arrive_none_phaseid(4u + s);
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
        __musa_sqmma_m128n128_mma(acc, &a, &b_, acc, kTnspA, kTnspBArg, 0, 0, 1, 0, 64, 3);
        __musa_async_arrive_none_phaseid(nsb);
        __musa_sqmma_wait();
        __musa_async_arrive_none_phaseid(4u + s);
        ++k;
      }

      int tm, tn;
      decode_tile_ct<GROUP, ALONG_N, SERP>(tile_idx, tm_all, tn_all, tm, tn);
      int       sm_base = tm * 256 + sm * 128, sn_base = tn * 256 + sn * 128;
      int       lr = tid_s >> 3, lc = tid_s & 7;
      int       gr0    = sm_base + lr;
      bool      full_m = (sm_base + 128 <= M), full_n = (sn_base + 128 <= N);
      uint16_t* row_ptr = C + int64_t(gr0) * int64_t(N) + sn_base + lc;
      int64_t   step16  = int64_t(16) * int64_t(N);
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
            if (full_n) {
#pragma unroll
              for (int g = 0; g < 16; g += 4) {
                uint64_t p = f32x4_to_bf16x4_u64(
                    acc[m16 * 16 + g], acc[m16 * 16 + g + 1], acc[m16 * 16 + g + 2], acc[m16 * 16 + g + 3]);
                row_ptr[(g + 0) * 8] = static_cast<uint16_t>(p & 0xFFFFu);
                row_ptr[(g + 1) * 8] = static_cast<uint16_t>((p >> 16) & 0xFFFFu);
                row_ptr[(g + 2) * 8] = static_cast<uint16_t>((p >> 32) & 0xFFFFu);
                row_ptr[(g + 3) * 8] = static_cast<uint16_t>((p >> 48) & 0xFFFFu);
              }
            } else {
#pragma unroll
              for (int c8 = 0; c8 < 16; ++c8) {
                if (sn_base + lc + c8 * 8 < N) row_ptr[c8 * 8] = f32_to_bf16_u16(__int_as_float(acc[m16 * 16 + c8]));
              }
            }
          }
          row_ptr += step16;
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
          int32_t PREF>
static int launch_desc(
    const MUtensorDescriptor& dA, const MUtensorDescriptor& dB, uint16_t* C, int M, int N, int K, musaStream_t st) {
  int         tm = (M + 255) >> 8, tn = (N + 255) >> 8, tot = tm * tn;
  auto*       fn   = k_dp_ultra_256_s3<A_MN, B_MN, GROUP, ALONG_N, SERP, HAI, HAO, HBI, HBO, PREF>;
  static bool init = false;
  if (!init) {
    musaFuncSetAttribute(fn, musaFuncAttributeMaxDynamicSharedMemorySize, 196608);
    musaFuncSetAttribute(fn, musaFuncAttributePreferredSharedMemoryCarveout, 100);
    (void)musaGetLastError();
    init = true;
  }
  fn<<<(tot < 60 ? tot : 60), 640, 196608, st>>>(dA, dB, C, M, N, K, tm, tn, tot);
  return musaGetLastError() == musaSuccess ? 0 : -2;
}

}  // namespace w2_dp_ultra

// cfg:
//   0 = G4 NormM pf0 OO    (dit_ffn_up_tn 96.4%, llm8b_up_tn 97.4%!)
//   1 = G2 SerpM pf0 OO    (dit_proj_tn 96.5%!)
//   2 = G2 SerpM pf128 OO  (llm70b_up_tn 98.6%, llm8b_dn_tn 97.1%!)
//   3 = G4 NormM pf0 ON    (dit_qkv_tn 97.6%!)
//   4 = G2 SerpM pf0 OP_B  (dit_ffn_dn_tn 99.3%!)
//   5 = G4 SerpN pf0 OP_B  (huge_m65536_tn!)
extern "C" int streamk_w2_256x256_s3_ultra_desc(const MUtensorDescriptor* dA,
                                                const MUtensorDescriptor* dB,
                                                void*                     C,
                                                int                       M,
                                                int                       N,
                                                int                       K,
                                                int                       layout,
                                                int                       cfg,
                                                void*                     stream) {
  auto      st  = reinterpret_cast<musaStream_t>(stream);
  uint16_t* C16 = reinterpret_cast<uint16_t*>(C);
  if (layout == 1)
    return w2_dp_ultra::launch_desc<false, true, 4, false, false, 1, 1, 1, 1, 0>(*dA, *dB, C16, M, N, K, st);
  if (layout == 2)
    return w2_dp_ultra::launch_desc<true, true, 4, false, false, 1, 1, 1, 1, 0>(*dA, *dB, C16, M, N, K, st);
  switch (cfg) {
    case 0:
      return w2_dp_ultra::launch_desc<false, false, 4, false, false, 1, 1, 1, 1, 0>(*dA, *dB, C16, M, N, K, st);
    case 1:
      return w2_dp_ultra::launch_desc<false, false, 2, false, true, 1, 1, 1, 1, 0>(*dA, *dB, C16, M, N, K, st);
    case 2:
      return w2_dp_ultra::launch_desc<false, false, 2, false, true, 1, 1, 1, 1, 128>(*dA, *dB, C16, M, N, K, st);
    case 3:
      return w2_dp_ultra::launch_desc<false, false, 4, false, false, 1, 1, 2, 2, 0>(*dA, *dB, C16, M, N, K, st);
    case 4:
      return w2_dp_ultra::launch_desc<false, false, 2, false, true, 1, 1, 2, 3, 0>(*dA, *dB, C16, M, N, K, st);
    case 5:
      return w2_dp_ultra::launch_desc<false, false, 4, true, true, 1, 1, 2, 3, 0>(*dA, *dB, C16, M, N, K, st);
    case 6:
      return w2_dp_ultra::launch_desc<false, false, 4, false, false, 2, 3, 0, 0, 128>(*dA, *dB, C16, M, N, K, st);
    case 7:
      return w2_dp_ultra::launch_desc<false, false, 4, false, false, 1, 1, 1, 1, 64>(*dA, *dB, C16, M, N, K, st);
    default:
      return w2_dp_ultra::launch_desc<false, false, 2, false, true, 1, 1, 1, 1, 64>(*dA, *dB, C16, M, N, K, st);
  }
}

extern "C" int streamk_w2_256x256_s3_ultra(
    const void* A, const void* B, void* C, int M, int N, int K, int layout, int cfg, void* stream) {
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
  return streamk_w2_256x256_s3_ultra_desc(&dA, &dB, C, M, N, K, layout, cfg, stream);
}

#ifdef STANDALONE_MAIN
extern "C" int bf16_gemm_launch(const void* A, const void* B, void* C, int M, int N, int K, int layout, void* stream) {
  static int cfg = -1;
  if (cfg < 0) {
    const char* s = std::getenv("W2_CFG");
    cfg           = s ? std::atoi(s) : -1;
  }
  int c = cfg;
  if (c < 0) {
    if (M >= 16384 && N <= 4096 && K <= 4096)
      c = 1;  // dit_proj_tn -> G2 SerpM pf0 OO
    else if (M >= 16384 && N <= 9216 && K <= 4096)
      c = 3;  // dit_qkv_tn -> G4 NormM pf0 ON
    else if (M >= 16384 && N <= 4096 && K >= 8192)
      c = 4;  // dit_ffn_dn_tn -> G2 SerpM pf0 OP_B
    else if (M <= 4096 && N >= 20000)
      c = 2;  // llm70b_up_tn -> G2 SerpM pf128 OO
    else
      c = 0;  // dit_ffn_up_tn, llm8b_up_tn -> G4 NormM pf0 OO
  }
  return streamk_w2_256x256_s3_ultra(A, B, C, M, N, K, layout, c, stream);
}
#endif
