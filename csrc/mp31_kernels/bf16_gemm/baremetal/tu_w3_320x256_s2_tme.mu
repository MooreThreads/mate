// Wave 3 Clean Standalone TU: Bare-Metal 768t (1P+5C) 320x256x64 STAGES=2 + 40KiB Persistent Async TME-Store (0 B
// spill!) Exact transpose of 256x320: 5 Compute Squads along M (each does 2x m64n128 = 64x256 full FLOPs/hop, 128 acc
// regs!). Supports TN, NN, NT cleanly (arbitrary 16B-aligned K, NO K%64==0 guard!). Targets: llm8b_dn_tn (97.6%->99%+),
// odd_m1337_tn (exact 60 tiles = 1.000 wave!), odd_m2049_nn (112 tiles = 1.87 waves!),
//          huge_m65536_tn (exact 2460 tiles = 41.000 waves!), short_k512_tn!
#include <cstdlib>

#include "raw_common.muh"

namespace w3_320m {
using namespace raw;

using v4f_t  = float __attribute__((vector_size(16)));
using v4bf_t = __bf16 __attribute__((vector_size(8)));

__device__ __forceinline__ uint64_t f32x4_to_bf16x4_u64(int32_t a0, int32_t a1, int32_t a2, int32_t a3) {
  v4f_t  vf = {__int_as_float(a0), __int_as_float(a1), __int_as_float(a2), __int_as_float(a3)};
  v4bf_t vb = __builtin_convertvector(vf, v4bf_t);
  return *reinterpret_cast<const uint64_t*>(&vb);
}

#define STORE_ROW128_320M(epi_s, row, lc, acc, base_idx)                     \
  do {                                                                       \
    uint16_t* _base = (epi_s) + (row) * 128 + (lc);                          \
    _Pragma("unroll") for (int _g = 0; _g < 16; _g += 4) {                   \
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
__device__ __forceinline__ void tme_ld_320x64(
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

template <bool MN_MAJOR, int32_t HI, int32_t HO, int32_t PREF>
__device__ __forceinline__ void tme_ld_256x64(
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

template <int GROUP, bool ALONG_N, bool SERP>
__device__ __forceinline__ void decode_tile_320m(int tile_idx, int tiles_m, int tiles_n, int& tm, int& tn) {
  if constexpr (!ALONG_N) {
    int tpg = GROUP * tiles_n, gid = tile_idx / tpg, fm = gid * GROUP;
    int rem = tile_idx - gid * tpg, gm = tiles_m - fm;
    if (gm > GROUP) gm = GROUP;
    int col = rem / gm;
    tm      = fm + (rem - col * gm);
    if constexpr (SERP) {
      if (gid & 1) col = tiles_n - 1 - col;
    }
    tn = col;
  } else {
    int tpg = GROUP * tiles_m, gid = tile_idx / tpg, fn = gid * GROUP;
    int rem = tile_idx - gid * tpg, gn = tiles_n - fn;
    if (gn > GROUP) gn = GROUP;
    int row = rem / gn;
    tn      = fn + (rem - row * gn);
    if constexpr (SERP) {
      if (gid & 1) row = tiles_m - 1 - row;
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
__global__ void __launch_bounds__(768, 1) gemm_w3_320x256_s2_tme(const __grid_constant__ MUtensorDescriptor desc_A,
                                                                 const __grid_constant__ MUtensorDescriptor desc_B,
                                                                 const __grid_constant__ MUtensorDescriptor desc_C,
                                                                 int                                        M,
                                                                 int                                        N,
                                                                 int                                        K,
                                                                 int                                        tiles_m,
                                                                 int                                        tiles_n,
                                                                 int total_tiles) {
  __musa_async_bar_record(15);
  extern __shared__ __align__(256) uint8_t smem_ab[];
  uint32_t                                 base_ab     = smem_to_u32(smem_ab);
  constexpr uint32_t                       kBytesA     = 40960u;  // 320 x 64 x 2B
  constexpr uint32_t                       kStageBytes = 73728u;  // 40 KiB A + 32 KiB B = 72 KiB
  constexpr uint32_t kEpiOffset = 2u * kStageBytes;               // 144 KiB -> 5 x 8 KiB = 40 KiB (total 184 KiB!)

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
        decode_tile_320m<GROUP, ALONG_N, SERP>(tile_idx, tiles_m, tiles_n, tm, tn);
        int mb = tm * 320, nb = tn * 256;
#pragma unroll 1
        for (int k = 0; k < k_tiles; ++k) {
          uint32_t fbar = 1u + ps, ebar = 3u + ps, sbase = base_ab + ps * kStageBytes;
          __musa_async_wait(ebar, pph);
          __musa_async_add_trans(fbar, kStageBytes);
          __musa_async_arrive_none_phaseid(fbar);
          int koff = k * 64;
          tme_ld_320x64<A_MN, HIA, HOA, PREF>(fbar, sbase + 0u, &desc_A, mb, koff);
          tme_ld_256x64<B_MN, HIB, HOB, PREF>(fbar, sbase + kBytesA, &desc_B, nb, koff);
          ps ^= 1;
          if (ps == 0) pph ^= 1u;
        }
      }
    }
  } else {
    int tid_s = tid & 127, warp_in_sq = tid_s >> 5;
    // Note: for A_MN, each 64x64 block is 64 cols wide -> kLsA=5u (64 BF16 = 128B stride)!
    constexpr uint32_t kLsA = 5u, kSgA = A_MN ? 2u : 1u;
    constexpr uint32_t kLsB = B_MN ? 6u : 5u, kSgB = B_MN ? 2u : 1u;
    constexpr int32_t  kTnspA = A_MN ? 1 : 0, kTnspBArg = B_MN ? 0 : 1;

    uint32_t a_off = uint32_t(squad_id) * 8192u;
    int32_t  dA0   = make_sqmma_desc_u32(base_ab + 0u + a_off, kLsA, kSgA);
    int32_t  dB0_0 = make_sqmma_desc_u32(base_ab + 0u + kBytesA + 0u, kLsB, kSgB);
    int32_t  dB0_1 = make_sqmma_desc_u32(base_ab + 0u + kBytesA + 16384u, kLsB, kSgB);
    int32_t  dA1   = make_sqmma_desc_u32(base_ab + kStageBytes + a_off, kLsA, kSgA);
    int32_t  dB1_0 = make_sqmma_desc_u32(base_ab + kStageBytes + kBytesA, kLsB, kSgB);
    int32_t  dB1_1 = make_sqmma_desc_u32(base_ab + kStageBytes + kBytesA + 16384u, kLsB, kSgB);

    uint32_t  msb = 5u + squad_id, nsb = 5u + ((squad_id == 4) ? 0u : (squad_id + 1u));
    uint32_t  sph     = (squad_id == 0) ? 1u : 0u;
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
        int32_t a = s ? dA1 : dA0, b0 = s ? dB1_0 : dB0_0, b1 = s ? dB1_1 : dB0_1;
        __musa_sqmma_m64n128_mma(acc0, &a, &b0, acc0, kTnspA, kTnspBArg, 0, 0, 0, 0, 64, 3);
        __musa_sqmma_m64n128_mma(acc1, &a, &b1, acc1, kTnspA, kTnspBArg, 0, 0, 0, 0, 64, 3);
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
        __musa_sqmma_m64n128_mma(acc0, &dA1, &dB1_0, acc0, kTnspA, kTnspBArg, 0, 0, 1, 0, 64, 3);
        __musa_sqmma_m64n128_mma(acc1, &dA1, &dB1_1, acc1, kTnspA, kTnspBArg, 0, 0, 1, 0, 64, 3);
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
        __musa_sqmma_m64n128_mma(acc0, &dA0, &dB0_0, acc0, kTnspA, kTnspBArg, 0, 0, 1, 0, 64, 3);
        __musa_sqmma_m64n128_mma(acc1, &dA0, &dB0_1, acc1, kTnspA, kTnspBArg, 0, 0, 1, 0, 64, 3);
        __musa_async_arrive_none_phaseid(nsb);
        __musa_sqmma_wait();
        __musa_async_arrive_none_phaseid(3u);
        __musa_async_wait(2u, ph);
        __musa_async_wait(msb, sph);
        sph ^= 1u;
        __musa_sqmma_m64n128_mma(acc0, &dA1, &dB1_0, acc0, kTnspA, kTnspBArg, 0, 0, 1, 0, 64, 3);
        __musa_sqmma_m64n128_mma(acc1, &dA1, &dB1_1, acc1, kTnspA, kTnspBArg, 0, 0, 1, 0, 64, 3);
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
        __musa_sqmma_m64n128_mma(acc0, &dA0, &dB0_0, acc0, kTnspA, kTnspBArg, 0, 0, 1, 0, 64, 3);
        __musa_sqmma_m64n128_mma(acc1, &dA0, &dB0_1, acc1, kTnspA, kTnspBArg, 0, 0, 1, 0, 64, 3);
        __musa_async_arrive_none_phaseid(nsb);
        __musa_sqmma_wait();
        __musa_async_arrive_none_phaseid(3u);
      }

      int tm, tn;
      decode_tile_320m<GROUP, ALONG_N, SERP>(tile_idx, tiles_m, tiles_n, tm, tn);
      int sm_base = tm * 320 + squad_id * 64, sn_base = tn * 256;
      int lr = tid_s >> 3, lc = tid_s & 7;
      if (has_prev_tme) {
        if (warp_in_sq == 0) __musa_tme_store_read_wait();
        __musa_async_arrive_none_phaseid(epi_bar);
        __musa_async_wait(epi_bar, epi_ph);
        epi_ph ^= 1u;
      }
      // Strip 0: rows 0..31, cols 0..127 (8 KiB)
      STORE_ROW128_320M(epi_s, 0 + lr, lc, acc0, 0);
      STORE_ROW128_320M(epi_s, 16 + lr, lc, acc0, 16);
      __threadfence_block();
      __musa_async_arrive_none_phaseid(epi_bar);
      __musa_async_wait(epi_bar, epi_ph);
      epi_ph ^= 1u;
      if (warp_in_sq == 0) {
        __musa_tme_st_2d(u32_to_smem_ptr(epi_u32),
                         desc_C_u64,
                         v2i32_t{128, 32},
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
      // Strip 1: rows 32..63, cols 0..127
      STORE_ROW128_320M(epi_s, 0 + lr, lc, acc0, 32);
      STORE_ROW128_320M(epi_s, 16 + lr, lc, acc0, 48);
      __threadfence_block();
      __musa_async_arrive_none_phaseid(epi_bar);
      __musa_async_wait(epi_bar, epi_ph);
      epi_ph ^= 1u;
      if (warp_in_sq == 0) {
        __musa_tme_st_2d(u32_to_smem_ptr(epi_u32),
                         desc_C_u64,
                         v2i32_t{128, 32},
                         v2i32_t{sn_base, sm_base + 32},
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
      // Strip 2: rows 0..31, cols 128..255
      STORE_ROW128_320M(epi_s, 0 + lr, lc, acc1, 0);
      STORE_ROW128_320M(epi_s, 16 + lr, lc, acc1, 16);
      __threadfence_block();
      __musa_async_arrive_none_phaseid(epi_bar);
      __musa_async_wait(epi_bar, epi_ph);
      epi_ph ^= 1u;
      if (warp_in_sq == 0) {
        __musa_tme_st_2d(u32_to_smem_ptr(epi_u32),
                         desc_C_u64,
                         v2i32_t{128, 32},
                         v2i32_t{sn_base + 128, sm_base},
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
      // Strip 3: rows 32..63, cols 128..255 (overlapped with NEXT tile!)
      STORE_ROW128_320M(epi_s, 0 + lr, lc, acc1, 32);
      STORE_ROW128_320M(epi_s, 16 + lr, lc, acc1, 48);
      __threadfence_block();
      __musa_async_arrive_none_phaseid(epi_bar);
      __musa_async_wait(epi_bar, epi_ph);
      epi_ph ^= 1u;
      if (warp_in_sq == 0) {
        __musa_tme_st_2d(u32_to_smem_ptr(epi_u32),
                         desc_C_u64,
                         v2i32_t{128, 32},
                         v2i32_t{sn_base + 128, sm_base + 32},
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
static int launch_320m(const void* A, const void* B, void* C, int M, int N, int K, musaStream_t st) {
  static bool init = false;
  auto*       fn   = gemm_w3_320x256_s2_tme<A_MN, B_MN, GROUP, ALONG_N, SERP, HIA, HOA, HIB, HOB, PREF>;
  if (!init) {
    musaFuncSetAttribute(fn, musaFuncAttributeMaxDynamicSharedMemorySize, 188416);
    musaFuncSetAttribute(fn, musaFuncAttributePreferredSharedMemoryCarveout, 100);
    (void)musaGetLastError();
    init = true;
  }
  MUtensorDescriptor dA{}, dB{}, dC{};
  uint64_t           a0 = A_MN ? uint64_t(M) : uint64_t(K), a1 = A_MN ? uint64_t(K) : uint64_t(M);
  uint64_t           b0 = B_MN ? uint64_t(N) : uint64_t(K), b1 = B_MN ? uint64_t(K) : uint64_t(N);
  if (encode_2d_bf16_desc(&dA, A, a0, a1)) return -3;
  if (encode_2d_bf16_desc(&dB, B, b0, b1)) return -3;
  if (encode_2d_bf16_desc(&dC, C, uint64_t(N), uint64_t(M))) return -3;
  int tm = (M + 319) / 320, tn = (N + 255) >> 8, tot = tm * tn;
  fn<<<(tot < 60 ? tot : 60), 768, 188416, st>>>(dA, dB, dC, M, N, K, tm, tn, tot);
  return musaGetLastError() == musaSuccess ? 0 : -2;
}

}  // namespace w3_320m

extern "C" int streamk_w3_320x256_s2_tme(
    const void* A, const void* B, void* C, int M, int N, int K, int layout, int cfg, void* stream) {
  auto st = reinterpret_cast<musaStream_t>(stream);
  if (layout == 1) {
    if (cfg == 0) return w3_320m::launch_320m<false, true, 4, false, true, 1, 3, 1, 1, 0>(A, B, C, M, N, K, st);
    if (cfg == 1) return w3_320m::launch_320m<false, true, 4, false, true, 2, 3, 1, 1, 64>(A, B, C, M, N, K, st);
    return w3_320m::launch_320m<false, true, 2, false, true, 1, 3, 1, 1, 0>(A, B, C, M, N, K, st);
  }
  if (layout == 2) return w3_320m::launch_320m<true, true, 4, false, true, 1, 3, 1, 1, 64>(A, B, C, M, N, K, st);
  if (cfg == 0)
    return w3_320m::launch_320m<false, false, 4, false, true, 1, 3, 1, 1, 0>(
        A, B, C, M, N, K, st);  // G4 SerpM A=(1,3) pf0
  if (cfg == 1)
    return w3_320m::launch_320m<false, false, 4, false, true, 1, 3, 1, 1, 64>(
        A, B, C, M, N, K, st);  // G4 SerpM A=(1,3) pf64
  if (cfg == 2)
    return w3_320m::launch_320m<false, false, 2, false, true, 1, 3, 1, 1, 0>(
        A, B, C, M, N, K, st);  // G2 SerpM A=(1,3) pf0
  if (cfg == 3)
    return w3_320m::launch_320m<false, false, 2, false, true, 1, 3, 1, 1, 64>(
        A, B, C, M, N, K, st);  // G2 SerpM A=(1,3) pf64
  return w3_320m::launch_320m<false, false, 4, false, true, 2, 3, 1, 0, 0>(
      A, B, C, M, N, K, st);  // G4 SerpM A=(2,3) B=(1,0) pf0
}

#ifdef STANDALONE_MAIN
extern "C" int bf16_gemm_launch(const void* A, const void* B, void* C, int M, int N, int K, int layout, void* stream) {
  static int cfg = -1;
  if (cfg < 0) {
    const char* s = std::getenv("M320_CFG");
    cfg           = s ? std::atoi(s) : 0;
  }
  return streamk_w3_320x256_s2_tme(A, B, C, M, N, K, layout, cfg, stream);
}
#endif
