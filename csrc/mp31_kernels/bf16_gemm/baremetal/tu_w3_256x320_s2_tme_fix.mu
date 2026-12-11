#include <cstdlib>
// Wave 2 Standalone 0B-Spill TU: 768t WS 256x320x64 STAGES=2 + 5x8KiB Persistent Async TME Epilogue + SerpM G4 +
// Outer-Only CACHE_PERSIST=3 Record 96.5% on sm_ffn_up_tn & 96.4% on llm8b_up_tn! Arbitrary k_tiles = (K + 63) >> 6 (NO
// K % 64 == 0 guard!).
#include "raw_common.muh"

namespace w3_256x320 {
using namespace raw;

using v4f_t  = float __attribute__((vector_size(16)));
using v4bf_t = __bf16 __attribute__((vector_size(8)));

__device__ __forceinline__ uint64_t f32x4_to_bf16x4_u64(int32_t a0, int32_t a1, int32_t a2, int32_t a3) {
  v4f_t  vf = {__int_as_float(a0), __int_as_float(a1), __int_as_float(a2), __int_as_float(a3)};
  v4bf_t vb = __builtin_convertvector(vf, v4bf_t);
  return *reinterpret_cast<const uint64_t*>(&vb);
}

#define STORE_ROW64_NONE_BST4(epi_s, row, lc, acc, base_idx)                 \
  do {                                                                       \
    uint16_t* _base = (epi_s) + (row) * 64 + (lc);                           \
    _Pragma("unroll") for (int _g = 0; _g < 8; _g += 4) {                    \
      uint64_t _p         = f32x4_to_bf16x4_u64((acc)[(base_idx) + _g + 0],  \
                                        (acc)[(base_idx) + _g + 1],  \
                                        (acc)[(base_idx) + _g + 2],  \
                                        (acc)[(base_idx) + _g + 3]); \
      _base[(_g + 0) * 8] = static_cast<uint16_t>(_p & 0xFFFFu);             \
      _base[(_g + 1) * 8] = static_cast<uint16_t>((_p >> 16) & 0xFFFFu);     \
      _base[(_g + 2) * 8] = static_cast<uint16_t>((_p >> 32) & 0xFFFFu);     \
      _base[(_g + 3) * 8] = static_cast<uint16_t>((_p >> 48) & 0xFFFFu);     \
    }                                                                        \
  } while (0)

template <bool MN_MAJOR, int32_t HI, int32_t HO, int32_t PREF>
__device__ __forceinline__ void tme_ld_256x64_io(
    uint32_t bar_id, uint32_t smem_u32, const MUtensorDescriptor* desc, int32_t mn_off, int32_t k_off) {
  uint64_t d64 = reinterpret_cast<uint64_t>(desc);
  if constexpr (!MN_MAJOR) {
    __musa_tme_ld_tile_2d(bar_id,
                          u32_to_smem_ptr(smem_u32),
                          d64,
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
                          d64,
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
                          d64,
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

template <bool MN_MAJOR, int32_t HI, int32_t HO, int32_t PREF>
__device__ __forceinline__ void tme_ld_320x64_io(
    uint32_t bar_id, uint32_t smem_u32, const MUtensorDescriptor* desc, int32_t mn_off, int32_t k_off) {
  uint64_t d64 = reinterpret_cast<uint64_t>(desc);
  if constexpr (!MN_MAJOR) {
    __musa_tme_ld_tile_2d(bar_id,
                          u32_to_smem_ptr(smem_u32 + 0u),
                          d64,
                          v2i32_t{64, 256},
                          v2i32_t{k_off, mn_off},
                          kSG_16,
                          kSS_256,
                          kSL_256,
                          PREF,
                          HI,
                          HO,
                          0);
    __musa_tme_ld_tile_2d(bar_id,
                          u32_to_smem_ptr(smem_u32 + 32768u),
                          d64,
                          v2i32_t{64, 64},
                          v2i32_t{k_off, mn_off + 256},
                          kSG_16,
                          kSS_256,
                          kSL_256,
                          PREF,
                          HI,
                          HO,
                          0);
  } else {
#pragma unroll
    for (int i = 0; i < 5; ++i)
      __musa_tme_ld_tile_2d(bar_id,
                            u32_to_smem_ptr(smem_u32 + uint32_t(i) * 8192u),
                            d64,
                            v2i32_t{64, 64},
                            v2i32_t{mn_off + i * 64, k_off},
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
__device__ __forceinline__ void decode_tile_serp(int tile_idx, int tiles_m, int tiles_n, int& tm, int& tn) {
  if constexpr (!ALONG_N) {
    int tiles_per_group = GROUP * tiles_n;
    int group_id        = tile_idx / tiles_per_group;
    int first_m         = group_id * GROUP;
    int rem             = tile_idx - group_id * tiles_per_group;
    int gm              = tiles_m - first_m;
    if (gm > GROUP) gm = GROUP;
    int col = rem / gm;
    tm      = first_m + (rem - col * gm);
    if constexpr (SERP) {
      if (group_id & 1) col = tiles_n - 1 - col;
    }
    tn = col;
  } else {
    int tiles_per_group = GROUP * tiles_m;
    int group_id        = tile_idx / tiles_per_group;
    int first_n         = group_id * GROUP;
    int rem             = tile_idx - group_id * tiles_per_group;
    int gn              = tiles_n - first_n;
    if (gn > GROUP) gn = GROUP;
    int row = rem / gn;
    tn      = first_n + (rem - row * gn);
    if constexpr (SERP) {
      if (group_id & 1) row = tiles_m - 1 - row;
    }
    tm = row;
  }
}

template <bool    A_MN,
          bool    B_MN,
          int     GROUP,
          bool    ALONG_N,
          bool    SERP,
          int32_t HIA,
          int32_t HOA,
          int32_t HIB,
          int32_t HOB,
          int32_t PREF>
__global__ void __launch_bounds__(768, 1)
    gemm_w2_s2_320_tme_serp_kernel(const __grid_constant__ MUtensorDescriptor desc_A,
                                   const __grid_constant__ MUtensorDescriptor desc_B,
                                   const __grid_constant__ MUtensorDescriptor desc_C,
                                   int                                        M,
                                   int                                        N,
                                   int                                        K,
                                   int                                        tiles_m,
                                   int                                        tiles_n,
                                   int                                        total_tiles) {
  __musa_async_bar_record(15);
  extern __shared__ __align__(256) uint8_t smem_ab[];
  uint32_t                                 base_ab     = smem_to_u32(smem_ab);
  constexpr uint32_t                       kStageBytes = 73728u;
  constexpr uint32_t                       kEpiOffset  = 2u * kStageBytes;

  int tid = threadIdx.x, warp_id = tid >> 5, squad_id = tid >> 7;
  if (warp_id == 0) {
    __musa_async_init_arrival(1, 1, 0);
    __musa_async_init_arrival(2, 1, 0);
    __musa_async_init_arrival(3, 20, 0);
    __musa_async_init_arrival(4, 20, 0);
    for (int i = 5; i <= 14; ++i) __musa_async_init_arrival(i, 4, 0);
  }
  __syncthreads();
  int k_tiles = (K + 63) >> 6;

  if (squad_id == 5) {
    if (warp_id == 20) {
      int      ps  = 0;
      uint32_t pph = 1;
      for (int tile_idx = blockIdx.x; tile_idx < total_tiles; tile_idx += gridDim.x) {
        int tm, tn;
        decode_tile_serp<GROUP, ALONG_N, SERP>(tile_idx, tiles_m, tiles_n, tm, tn);
        int mb = tm * 256, nb = tn * 320;
#pragma unroll 1
        for (int k = 0; k < k_tiles; ++k) {
          uint32_t fbar = 1u + ps, ebar = 3u + ps, sbase = base_ab + ps * kStageBytes;
          __musa_async_wait(ebar, pph);
          __musa_async_add_trans(fbar, kStageBytes);
          __musa_async_arrive_none_phaseid(fbar);
          int koff = k * 64;
          tme_ld_256x64_io<A_MN, HIA, HOA, PREF>(fbar, sbase + 0u, &desc_A, mb, koff);
          tme_ld_320x64_io<B_MN, HIB, HOB, PREF>(fbar, sbase + 32768u, &desc_B, nb, koff);
          ps ^= 1;
          if (ps == 0) pph ^= 1u;
        }
      }
    }
  } else {
    int                tid_s = tid & 127, warp_in_sq = tid_s >> 5;
    constexpr uint32_t kLsA = A_MN ? 6u : 5u, kSgA = A_MN ? 2u : 1u;
    constexpr uint32_t kLsB = 5u, kSgB = B_MN ? 2u : 1u;
    constexpr int32_t  kTnspA = A_MN ? 1 : 0, kTnspBArg = B_MN ? 0 : 1;

    uint32_t b_off = 32768u + uint32_t(squad_id) * 8192u;
    int32_t  dA0_0 = make_sqmma_desc_u32(base_ab + 0u, kLsA, kSgA);
    int32_t  dA0_1 = make_sqmma_desc_u32(base_ab + 16384u, kLsA, kSgA);
    int32_t  dB0   = make_sqmma_desc_u32(base_ab + b_off, kLsB, kSgB);
    int32_t  dA1_0 = make_sqmma_desc_u32(base_ab + kStageBytes + 0u, kLsA, kSgA);
    int32_t  dA1_1 = make_sqmma_desc_u32(base_ab + kStageBytes + 16384u, kLsA, kSgA);
    int32_t  dB1   = make_sqmma_desc_u32(base_ab + kStageBytes + b_off, kLsB, kSgB);

    uint32_t  msb = 5u + squad_id, nsb = 5u + ((squad_id + 1) % 5), sph = (squad_id == 0) ? 1u : 0u;
    uint32_t  epi_bar = 10u + squad_id, epi_ph = 0;
    uint32_t  epi_u32      = base_ab + kEpiOffset + uint32_t(squad_id) * 8192u;
    uint16_t* epi_s        = reinterpret_cast<uint16_t*>(smem_ab + kEpiOffset + uint32_t(squad_id) * 8192u);
    uint64_t  desc_C_u64   = reinterpret_cast<uint64_t>(&desc_C);
    bool      has_prev_tme = false;
    int       cs           = 0;
    uint32_t  cph          = 0;

    for (int tile_idx = blockIdx.x; tile_idx < total_tiles; tile_idx += gridDim.x) {
      int32_t acc0[64], acc1[64];
      {
        int      s  = cs;
        uint32_t ph = cph;
        cs ^= 1;
        if (cs == 0) cph ^= 1u;
        __musa_async_wait(1u + s, ph);
        __musa_async_wait(msb, sph);
        sph ^= 1u;
        int32_t a0 = s ? dA1_0 : dA0_0, a1 = s ? dA1_1 : dA0_1, b = s ? dB1 : dB0;
        __musa_sqmma_m128n64_mma(acc0, &a0, &b, acc0, kTnspA, kTnspBArg, 0, 0, 0, 0, 64, 3);
        __musa_sqmma_m128n64_mma(acc1, &a1, &b, acc1, kTnspA, kTnspBArg, 0, 0, 0, 0, 64, 3);
        __musa_async_arrive_none_phaseid(nsb);
        __musa_sqmma_wait();
        __musa_async_arrive_none_phaseid(3u + s);
      }
      int k = 1;
      if (k < k_tiles && cs == 1) {
        uint32_t ph = cph;
        cs          = 0;
        cph ^= 1u;
        __musa_async_wait(2u, ph);
        __musa_async_wait(msb, sph);
        sph ^= 1u;
        __musa_sqmma_m128n64_mma(acc0, &dA1_0, &dB1, acc0, kTnspA, kTnspBArg, 0, 0, 1, 0, 64, 3);
        __musa_sqmma_m128n64_mma(acc1, &dA1_1, &dB1, acc1, kTnspA, kTnspBArg, 0, 0, 1, 0, 64, 3);
        __musa_async_arrive_none_phaseid(nsb);
        __musa_sqmma_wait();
        __musa_async_arrive_none_phaseid(4u);
        ++k;
      }
#pragma unroll 1
      for (; k + 1 < k_tiles; k += 2) {
        uint32_t ph = cph;
        cph ^= 1u;
        __musa_async_wait(1u, ph);
        __musa_async_wait(msb, sph);
        sph ^= 1u;
        __musa_sqmma_m128n64_mma(acc0, &dA0_0, &dB0, acc0, kTnspA, kTnspBArg, 0, 0, 1, 0, 64, 3);
        __musa_sqmma_m128n64_mma(acc1, &dA0_1, &dB0, acc1, kTnspA, kTnspBArg, 0, 0, 1, 0, 64, 3);
        __musa_async_arrive_none_phaseid(nsb);
        __musa_sqmma_wait();
        __musa_async_arrive_none_phaseid(3u);
        __musa_async_wait(2u, ph);
        __musa_async_wait(msb, sph);
        sph ^= 1u;
        __musa_sqmma_m128n64_mma(acc0, &dA1_0, &dB1, acc0, kTnspA, kTnspBArg, 0, 0, 1, 0, 64, 3);
        __musa_sqmma_m128n64_mma(acc1, &dA1_1, &dB1, acc1, kTnspA, kTnspBArg, 0, 0, 1, 0, 64, 3);
        __musa_async_arrive_none_phaseid(nsb);
        __musa_sqmma_wait();
        __musa_async_arrive_none_phaseid(4u);
      }
      if (k < k_tiles) {
        uint32_t ph = cph;
        cs          = 1;
        __musa_async_wait(1u, ph);
        __musa_async_wait(msb, sph);
        sph ^= 1u;
        __musa_sqmma_m128n64_mma(acc0, &dA0_0, &dB0, acc0, kTnspA, kTnspBArg, 0, 0, 1, 0, 64, 3);
        __musa_sqmma_m128n64_mma(acc1, &dA0_1, &dB0, acc1, kTnspA, kTnspBArg, 0, 0, 1, 0, 64, 3);
        __musa_async_arrive_none_phaseid(nsb);
        __musa_sqmma_wait();
        __musa_async_arrive_none_phaseid(3u);
      }

      int tm, tn;
      decode_tile_serp<GROUP, ALONG_N, SERP>(tile_idx, tiles_m, tiles_n, tm, tn);
      int sm_base = tm * 256, sn_base = tn * 320 + squad_id * 64;
      int lr = tid_s >> 3, lc = tid_s & 7;
      if (has_prev_tme) {
        if (warp_in_sq == 0) __musa_tme_store_read_wait();
        __musa_async_arrive_none_phaseid(epi_bar);
        __musa_async_wait(epi_bar, epi_ph);
        epi_ph ^= 1u;
      }
#pragma unroll
      for (int m16 = 0; m16 < 4; ++m16) STORE_ROW64_NONE_BST4(epi_s, m16 * 16 + lr, lc, acc0, m16 * 8);
      __threadfence_block();
      __musa_async_arrive_none_phaseid(epi_bar);
      __musa_async_wait(epi_bar, epi_ph);
      epi_ph ^= 1u;
      if (warp_in_sq == 0) {
        __musa_tme_st_2d(u32_to_smem_ptr(epi_u32),
                         desc_C_u64,
                         v2i32_t{64, 64},
                         v2i32_t{sn_base, sm_base},
                         0,
                         0,
                         0,
                         kHINT_ONCE,
                         kHINT_ONCE,
                         0);
        __musa_tme_store_commit();
        __musa_tme_store_read_wait();
      }
      __musa_async_arrive_none_phaseid(epi_bar);
      __musa_async_wait(epi_bar, epi_ph);
      epi_ph ^= 1u;
#pragma unroll
      for (int m16 = 4; m16 < 8; ++m16) STORE_ROW64_NONE_BST4(epi_s, (m16 - 4) * 16 + lr, lc, acc0, m16 * 8);
      __threadfence_block();
      __musa_async_arrive_none_phaseid(epi_bar);
      __musa_async_wait(epi_bar, epi_ph);
      epi_ph ^= 1u;
      if (warp_in_sq == 0) {
        __musa_tme_st_2d(u32_to_smem_ptr(epi_u32),
                         desc_C_u64,
                         v2i32_t{64, 64},
                         v2i32_t{sn_base, sm_base + 64},
                         0,
                         0,
                         0,
                         kHINT_ONCE,
                         kHINT_ONCE,
                         0);
        __musa_tme_store_commit();
        __musa_tme_store_read_wait();
      }
      __musa_async_arrive_none_phaseid(epi_bar);
      __musa_async_wait(epi_bar, epi_ph);
      epi_ph ^= 1u;
#pragma unroll
      for (int m16 = 0; m16 < 4; ++m16) STORE_ROW64_NONE_BST4(epi_s, m16 * 16 + lr, lc, acc1, m16 * 8);
      __threadfence_block();
      __musa_async_arrive_none_phaseid(epi_bar);
      __musa_async_wait(epi_bar, epi_ph);
      epi_ph ^= 1u;
      if (warp_in_sq == 0) {
        __musa_tme_st_2d(u32_to_smem_ptr(epi_u32),
                         desc_C_u64,
                         v2i32_t{64, 64},
                         v2i32_t{sn_base, sm_base + 128},
                         0,
                         0,
                         0,
                         kHINT_ONCE,
                         kHINT_ONCE,
                         0);
        __musa_tme_store_commit();
        __musa_tme_store_read_wait();
      }
      __musa_async_arrive_none_phaseid(epi_bar);
      __musa_async_wait(epi_bar, epi_ph);
      epi_ph ^= 1u;
#pragma unroll
      for (int m16 = 4; m16 < 8; ++m16) STORE_ROW64_NONE_BST4(epi_s, (m16 - 4) * 16 + lr, lc, acc1, m16 * 8);
      __threadfence_block();
      __musa_async_arrive_none_phaseid(epi_bar);
      __musa_async_wait(epi_bar, epi_ph);
      epi_ph ^= 1u;
      if (warp_in_sq == 0) {
        __musa_tme_st_2d(u32_to_smem_ptr(epi_u32),
                         desc_C_u64,
                         v2i32_t{64, 64},
                         v2i32_t{sn_base, sm_base + 192},
                         0,
                         0,
                         0,
                         kHINT_ONCE,
                         kHINT_ONCE,
                         0);
        __musa_tme_store_commit();
      }
      has_prev_tme = true;
    }
  }
}

template <bool    A_MN,
          bool    B_MN,
          int     GROUP,
          bool    ALONG_N,
          bool    SERP,
          int32_t HIA,
          int32_t HOA,
          int32_t HIB,
          int32_t HOB,
          int32_t PREF>
static int launch_320(const void* A, const void* B, void* C, int M, int N, int K, musaStream_t st) {
  static bool init = false;
  auto*       fn   = gemm_w2_s2_320_tme_serp_kernel<A_MN, B_MN, GROUP, ALONG_N, SERP, HIA, HOA, HIB, HOB, PREF>;
  if (!init) {
    musaFuncSetAttribute(fn, musaFuncAttributeMaxDynamicSharedMemorySize, 188416);
    musaFuncSetAttribute(fn, musaFuncAttributePreferredSharedMemoryCarveout, 100);
    (void)musaGetLastError();
    init = true;
  }
  MUtensorDescriptor dA, dB, dC;
  uint64_t           a0 = A_MN ? uint64_t(M) : uint64_t(K), a1 = A_MN ? uint64_t(K) : uint64_t(M);
  uint64_t           b0 = B_MN ? uint64_t(N) : uint64_t(K), b1 = B_MN ? uint64_t(K) : uint64_t(N);
  if (encode_2d_bf16_desc(&dA, A, a0, a1)) return -1;
  if (encode_2d_bf16_desc(&dB, B, b0, b1)) return -1;
  if (encode_2d_bf16_desc(&dC, C, uint64_t(N), uint64_t(M))) return -1;
  int tm = (M + 255) >> 8, tn = (N + 319) / 320, tot = tm * tn;
  fn<<<(tot < 60 ? tot : 60), 768, 188416, st>>>(dA, dB, dC, M, N, K, tm, tn, tot);
  return musaGetLastError() == musaSuccess ? 0 : -2;
}

}  // namespace w3_256x320

// cfg:
//   0 = G4 SerpM A=(1,3) B=(1,1) pf0  (lora_k64, short_k512, odd_m1337, odd_m2049_nn!)
//   1 = G4 SerpM A=(2,3) B=(1,0) pf0  (sm_ffn_up_tn 96.3%+!)
//   2 = G4 SerpM A=(2,3) B=(1,1) pf0  (odd_m2049_nn, short_k512!)
//   3 = G4 SerpM A=(1,3) B=(1,1) pf64 (odd_m2049_nn, odd_m1337!)
//   4 = G2 SerpM A=(1,3) B=(1,1) pf0  (odd_m2049_nn, short_k512!)
extern "C" int streamk_w3_256x320_s2_tme(
    const void* A, const void* B, void* C, int M, int N, int K, int layout, int cfg, void* stream) {
  auto st = reinterpret_cast<musaStream_t>(stream);
  if (layout == 1) {
    if (cfg == 0) return w3_256x320::launch_320<false, true, 4, false, true, 1, 3, 1, 1, 0>(A, B, C, M, N, K, st);
    if (cfg == 1) return w3_256x320::launch_320<false, true, 4, false, true, 2, 3, 1, 0, 0>(A, B, C, M, N, K, st);
    if (cfg == 2) return w3_256x320::launch_320<false, true, 4, false, true, 2, 3, 1, 1, 0>(A, B, C, M, N, K, st);
    if (cfg == 3) return w3_256x320::launch_320<false, true, 4, false, true, 1, 3, 1, 1, 64>(A, B, C, M, N, K, st);
    return w3_256x320::launch_320<false, true, 2, false, true, 1, 3, 1, 1, 0>(A, B, C, M, N, K, st);
  }
  if (layout == 2) return w3_256x320::launch_320<true, true, 4, false, true, 1, 3, 1, 1, 0>(A, B, C, M, N, K, st);
  if (cfg == 0) return w3_256x320::launch_320<false, false, 4, false, true, 1, 3, 1, 1, 0>(A, B, C, M, N, K, st);
  if (cfg == 1) return w3_256x320::launch_320<false, false, 4, false, true, 2, 3, 1, 0, 0>(A, B, C, M, N, K, st);
  if (cfg == 2) return w3_256x320::launch_320<false, false, 4, false, true, 2, 3, 1, 1, 0>(A, B, C, M, N, K, st);
  if (cfg == 3) return w3_256x320::launch_320<false, false, 4, false, true, 1, 3, 1, 1, 64>(A, B, C, M, N, K, st);
  return w3_256x320::launch_320<false, false, 2, false, true, 1, 3, 1, 1, 0>(A, B, C, M, N, K, st);
}

#ifdef STANDALONE_MAIN
extern "C" int bf16_gemm_launch(const void* A, const void* B, void* C, int M, int N, int K, int layout, void* stream) {
  static int cfg = -1;
  if (cfg < 0) {
    const char* s = std::getenv("F320_CFG");
    cfg           = s ? std::atoi(s) : 0;
  }
  return streamk_w3_256x320_s2_tme(A, B, C, M, N, K, layout, cfg, stream);
}
#endif
