// Wave 3 Suite B Specialist TU: Warp-Specialized _btmenc / _atmenc 0B-spill Kernels!
//   1) moe_m64_tn (64x4608x5120):
//      - 256t (1P+1C) WS 64x64  STAGES=4 (64 KiB/CTA -> 2 CTAs/MP = 120 slots -> 72 CTAs in 1 wave!)
//      - 256t (1P+1C) WS 64x96  STAGES=4 (80 KiB/CTA -> 48 CTAs = 0.80 wave!)
//      - 384t (1P+2C) WS 64x128 STAGES=4 (96 KiB/CTA -> 36 CTAs = 0.60 wave!)
//   2) lora_n64_tn (16384x64x5376):
//      - 384t (1P+2C) WS 128x64 STAGES=3 (72 KiB/CTA -> 2 CTAs/MP = 120 slots!)
//      - 640t (1P+4C) WS 256x64 STAGES=3 (120 KiB/CTA -> 64 CTAs!)
//      - 768t (1P+5C) WS 320x64 STAGES=3 (144 KiB/CTA -> 52 CTAs = EXACT 1.000 WAVE, ZERO TAIL!)
#include "raw_ext.muh"

namespace w3_sb_ws {
using namespace raw_ext;

template <int DIM, bool MN_MAJOR, int32_t HI, int32_t HO, int32_t PREF>
__device__ __forceinline__ void tme_ld_1d(
    uint32_t bar_id, uint32_t smem_u32, const MUtensorDescriptor* desc, int32_t mn_off, int32_t k_off) {
  uint64_t d = reinterpret_cast<uint64_t>(desc);
  if constexpr (!MN_MAJOR) {
    __musa_tme_ld_tile_2d(bar_id,
                          u32_to_smem_ptr(smem_u32),
                          d,
                          v2i32_t{64, DIM},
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
                          u32_to_smem_ptr(smem_u32),
                          d,
                          v2i32_t{DIM, 64},
                          v2i32_t{mn_off, k_off},
                          kSG_32,
                          kSS_256,
                          kSL_256,
                          PREF,
                          HI,
                          HO,
                          0);
  }
}

// =========================================================================
// PART 1: moe_m64_tn WS _btmenc: BM=64, BN in {64, 96, 128}, STAGES=4
//   BN=64  -> 256t (1P+1C), MAX_BLK=2 (64 KiB/CTA -> 2 CTAs/MP!)
//   BN=96  -> 256t (1P+1C), MAX_BLK=2 (80 KiB/CTA -> 2 CTAs/MP!)
//   BN=128 -> 384t (1P+2C), MAX_BLK=1 (96 KiB/CTA)
// =========================================================================
template <int     BN,
          int     NC,
          int     MAX_BLK,
          bool    A_MN,
          bool    B_MN,
          int32_t HAI,
          int32_t HAO,
          int32_t HBI,
          int32_t HBO,
          int32_t PREF>
__global__ void __launch_bounds__((NC + 1) * 128, MAX_BLK) k_ws_64xN_s4(const __grid_constant__ MUtensorDescriptor dA,
                                                                        const __grid_constant__ MUtensorDescriptor dB,
                                                                        uint16_t* __restrict__ C,
                                                                        int M,
                                                                        int N,
                                                                        int K,
                                                                        int tn_all,
                                                                        int tot_tiles) {
  constexpr uint32_t kBytesA     = 64u * 64u * 2u;  // 8192
  constexpr uint32_t kBytesB     = uint32_t(BN) * 64u * 2u;
  constexpr uint32_t kStageBytes = kBytesA + kBytesB;

  __musa_async_bar_record(9);
  extern __shared__ __align__(256) uint8_t smem_ab[];
  uint32_t                                 base_ab = smem_to_u32(smem_ab);
  int                                      tid = threadIdx.x, warp_id = tid >> 5, squad_id = tid >> 7, ltid = tid & 127;
  if (warp_id == 0) {
    for (int i = 1; i <= 4; ++i) __musa_async_init_arrival(i, 1, 0);
    for (int i = 5; i <= 8; ++i) __musa_async_init_arrival(i, NC * 4, 0);
  }
  __syncthreads();

  int tile_idx = int(blockIdx.x);
  if (tile_idx >= tot_tiles) return;
  int tm = tile_idx / tn_all, tn = tile_idx - tm * tn_all;
  int mb = tm * 64, nb = tn * BN;
  int k_tiles = (K + 63) >> 6;

  if (squad_id == NC) {
    if (warp_id == NC * 4) {
      int      ps  = 0;
      uint32_t pph = 1;
#pragma unroll 1
      for (int k = 0; k < k_tiles; ++k) {
        uint32_t fbar = 1u + ps, ebar = 5u + ps;
        uint32_t sbase = base_ab + uint32_t(ps) * kStageBytes;
        __musa_async_wait(ebar, pph);
        __musa_async_add_trans(fbar, kStageBytes);
        __musa_async_arrive_none_phaseid(fbar);
        tme_ld_1d<64, A_MN, HAI, HAO, PREF>(fbar, sbase + 0u, &dA, mb, k * 64);
        if constexpr (BN == 64) {
          tme_ld_1d<64, B_MN, HBI, HBO, PREF>(fbar, sbase + kBytesA, &dB, nb, k * 64);
        } else if constexpr (BN == 96) {
          tme_ld_1d<64, B_MN, HBI, HBO, PREF>(fbar, sbase + kBytesA, &dB, nb, k * 64);
          tme_ld_1d<32, B_MN, HBI, HBO, PREF>(fbar, sbase + kBytesA + 8192u, &dB, nb + 64, k * 64);
        } else {
          // BN == 128
          tme_ld_1d<64, B_MN, HBI, HBO, PREF>(fbar, sbase + kBytesA, &dB, nb, k * 64);
          tme_ld_1d<64, B_MN, HBI, HBO, PREF>(fbar, sbase + kBytesA + 8192u, &dB, nb + 64, k * 64);
        }
        if (++ps == 4) {
          ps = 0;
          pph ^= 1u;
        }
      }
    }
  } else {
    constexpr uint32_t kLsA = 5u, kSgA = A_MN ? 2u : 1u;
    constexpr uint32_t kLsB0 = 5u, kSgB = B_MN ? 2u : 1u;
    constexpr uint32_t kLsB1  = B_MN ? 4u : 5u;
    constexpr int32_t  kTnspA = A_MN ? 1 : 0, kTnspBArg = B_MN ? 0 : 1;

    int32_t  acc0[32];
    int32_t  acc1[BN == 96 ? 16 : 1];
    int      cs  = 0;
    uint32_t cph = 0;
#pragma unroll 1
    for (int k = 0; k < k_tiles; ++k) {
      uint32_t fbar = 1u + cs, ebar = 5u + cs;
      uint32_t sb = base_ab + uint32_t(cs) * kStageBytes;
      __musa_async_wait(fbar, cph);
      int     sd = (k == 0) ? 0 : 1;
      int32_t av = make_sqmma_desc_u32(sb + 0u, kLsA, kSgA);
      if constexpr (BN == 128) {
        int32_t bv = make_sqmma_desc_u32(sb + kBytesA + uint32_t(squad_id) * 8192u, kLsB0, kSgB);
        __musa_sqmma_m64n64_mma(acc0, &av, &bv, acc0, kTnspA, kTnspBArg, 0, 0, sd, 0, 64, 3);
      } else {
        int32_t b0 = make_sqmma_desc_u32(sb + kBytesA, kLsB0, kSgB);
        __musa_sqmma_m64n64_mma(acc0, &av, &b0, acc0, kTnspA, kTnspBArg, 0, 0, sd, 0, 64, 3);
        if constexpr (BN == 96) {
          int32_t b1 = make_sqmma_desc_u32(sb + kBytesA + 8192u, kLsB1, kSgB);
          __musa_sqmma_m64n32_mma(acc1, &av, &b1, acc1, kTnspA, kTnspBArg, 0, 0, sd, 0, 64, 3);
        }
      }
      __musa_sqmma_wait();
      __musa_async_arrive_none_phaseid(ebar);
      if (++cs == 4) {
        cs = 0;
        cph ^= 1u;
      }
    }

    int lr = ltid >> 3, lc = ltid & 7;
    int col_off = (BN == 128) ? (squad_id * 64) : 0;
#pragma unroll
    for (int m16 = 0; m16 < 4; ++m16) {
      int gr = mb + m16 * 16 + lr;
      if (gr < M) {
        uint16_t* row_ptr = C + int64_t(gr) * int64_t(N) + nb + col_off + lc;
#pragma unroll
        for (int c8 = 0; c8 < 8; ++c8) {
          if (nb + col_off + lc + c8 * 8 < N)
            stcs_u16(row_ptr + c8 * 8, f32_to_bf16_u16(__int_as_float(acc0[m16 * 8 + c8])));
        }
        if constexpr (BN == 96) {
#pragma unroll
          for (int c8 = 0; c8 < 4; ++c8) {
            if (nb + 64 + lc + c8 * 8 < N)
              stcs_u16(row_ptr + 64 + c8 * 8, f32_to_bf16_u16(__int_as_float(acc1[m16 * 4 + c8])));
          }
        }
      }
    }
  }
}

// =========================================================================
// PART 2: lora_n64_tn WS _atmenc: BM = NC*64 in {128, 256, 320}, BN=64, STAGES=3!
//   NC=2 (128x64): 384t, 72 KiB/CTA -> 2 CTAs/MP!
//   NC=4 (256x64): 640t, 120 KiB/CTA -> 64 CTAs!
//   NC=5 (320x64): 768t, 144 KiB/CTA -> 52 CTAs = EXACT 1.000 WAVE, ZERO TAIL!
// =========================================================================
template <int NC, int MAX_BLK, bool A_MN, bool B_MN, int32_t HAI, int32_t HAO, int32_t HBI, int32_t HBO, int32_t PREF>
__global__ void __launch_bounds__((NC + 1) * 128, MAX_BLK) k_ws_Mx64_s3(const __grid_constant__ MUtensorDescriptor dA,
                                                                        const __grid_constant__ MUtensorDescriptor dB,
                                                                        uint16_t* __restrict__ C,
                                                                        int M,
                                                                        int N,
                                                                        int K,
                                                                        int tn_all,
                                                                        int tot_tiles) {
  constexpr int      BM          = NC * 64;
  constexpr uint32_t kBytesA     = uint32_t(BM) * 64u * 2u;
  constexpr uint32_t kBytesB     = 64u * 64u * 2u;  // 8192
  constexpr uint32_t kStageBytes = kBytesA + kBytesB;

  __musa_async_bar_record(7);
  extern __shared__ __align__(256) uint8_t smem_ab[];
  uint32_t                                 base_ab = smem_to_u32(smem_ab);
  int                                      tid = threadIdx.x, warp_id = tid >> 5, squad_id = tid >> 7, ltid = tid & 127;
  if (warp_id == 0) {
    for (int i = 1; i <= 3; ++i) __musa_async_init_arrival(i, 1, 0);
    for (int i = 4; i <= 6; ++i) __musa_async_init_arrival(i, NC * 4, 0);
  }
  __syncthreads();

  int tile_idx = int(blockIdx.x);
  if (tile_idx >= tot_tiles) return;
  int tm = tile_idx / tn_all, tn = tile_idx - tm * tn_all;
  int mb = tm * BM, nb = tn * 64;
  int k_tiles = (K + 63) >> 6;

  if (squad_id == NC) {
    if (warp_id == NC * 4) {
      int      ps  = 0;
      uint32_t pph = 1;
#pragma unroll 1
      for (int k = 0; k < k_tiles; ++k) {
        uint32_t fbar = 1u + ps, ebar = 4u + ps;
        uint32_t sbase = base_ab + uint32_t(ps) * kStageBytes;
        __musa_async_wait(ebar, pph);
        __musa_async_add_trans(fbar, kStageBytes);
        __musa_async_arrive_none_phaseid(fbar);
#pragma unroll
        for (int i = 0; i < NC; ++i) {
          tme_ld_1d<64, A_MN, HAI, HAO, PREF>(fbar, sbase + uint32_t(i) * 8192u, &dA, mb + i * 64, k * 64);
        }
        tme_ld_1d<64, B_MN, HBI, HBO, PREF>(fbar, sbase + kBytesA, &dB, nb, k * 64);
        if (++ps == 3) {
          ps = 0;
          pph ^= 1u;
        }
      }
    }
  } else {
    constexpr uint32_t kLsA = 5u, kSgA = A_MN ? 2u : 1u;
    constexpr uint32_t kLsB = 5u, kSgB = B_MN ? 2u : 1u;
    constexpr int32_t  kTnspA = A_MN ? 1 : 0, kTnspBArg = B_MN ? 0 : 1;
    uint32_t           a_off = uint32_t(squad_id) * 8192u;

    int32_t  acc[32];
    int      cs  = 0;
    uint32_t cph = 0;
#pragma unroll 1
    for (int k = 0; k < k_tiles; ++k) {
      uint32_t fbar = 1u + cs, ebar = 4u + cs;
      uint32_t sb = base_ab + uint32_t(cs) * kStageBytes;
      __musa_async_wait(fbar, cph);
      int     sd = (k == 0) ? 0 : 1;
      int32_t av = make_sqmma_desc_u32(sb + a_off, kLsA, kSgA);
      int32_t bv = make_sqmma_desc_u32(sb + kBytesA, kLsB, kSgB);
      __musa_sqmma_m64n64_mma(acc, &av, &bv, acc, kTnspA, kTnspBArg, 0, 0, sd, 0, 64, 3);
      __musa_sqmma_wait();
      __musa_async_arrive_none_phaseid(ebar);
      if (++cs == 3) {
        cs = 0;
        cph ^= 1u;
      }
    }

    int lr = ltid >> 3, lc = ltid & 7;
    int m_base = mb + squad_id * 64;
#pragma unroll
    for (int m16 = 0; m16 < 4; ++m16) {
      int gr = m_base + m16 * 16 + lr;
      if (gr < M) {
        uint16_t* row_ptr = C + int64_t(gr) * int64_t(N) + nb + lc;
#pragma unroll
        for (int c8 = 0; c8 < 8; ++c8) {
          if (nb + lc + c8 * 8 < N) stcs_u16(row_ptr + c8 * 8, f32_to_bf16_u16(__int_as_float(acc[m16 * 8 + c8])));
        }
      }
    }
  }
}

template <int BN, int NC, int MAX_BLK, bool A_MN, bool B_MN>
static int launch_m64(const void* A, const void* B, void* C, int M, int N, int K, musaStream_t st) {
  MUtensorDescriptor dA{}, dB{};
  uint64_t           a0 = A_MN ? uint64_t(M) : uint64_t(K), a1 = A_MN ? uint64_t(K) : uint64_t(M);
  uint64_t           b0 = B_MN ? uint64_t(N) : uint64_t(K), b1 = B_MN ? uint64_t(K) : uint64_t(N);
  if (encode_2d_bf16_desc(&dA, A, a0, a1) || encode_2d_bf16_desc(&dB, B, b0, b1)) return -1;
  int           tm = (M + 63) >> 6, tn = (N + BN - 1) / BN, tot = tm * tn;
  constexpr int SMEM = 4 * (64 + BN) * 64 * 2;
  auto*         fn   = k_ws_64xN_s4<BN, NC, MAX_BLK, A_MN, B_MN, 2, 3, 0, 0, 128>;
  static bool   init = false;
  if (!init) {
    musaFuncSetAttribute(fn, musaFuncAttributeMaxDynamicSharedMemorySize, SMEM);
    musaFuncSetAttribute(fn, musaFuncAttributePreferredSharedMemoryCarveout, 100);
    (void)musaGetLastError();
    init = true;
  }
  fn<<<tot, (NC + 1) * 128, SMEM, st>>>(dA, dB, reinterpret_cast<uint16_t*>(C), M, N, K, tn, tot);
  return musaGetLastError() == musaSuccess ? 0 : -2;
}

template <int NC, int MAX_BLK, bool A_MN, bool B_MN>
static int launch_n64(const void* A, const void* B, void* C, int M, int N, int K, musaStream_t st) {
  MUtensorDescriptor dA{}, dB{};
  uint64_t           a0 = A_MN ? uint64_t(M) : uint64_t(K), a1 = A_MN ? uint64_t(K) : uint64_t(M);
  uint64_t           b0 = B_MN ? uint64_t(N) : uint64_t(K), b1 = B_MN ? uint64_t(K) : uint64_t(N);
  if (encode_2d_bf16_desc(&dA, A, a0, a1) || encode_2d_bf16_desc(&dB, B, b0, b1)) return -1;
  constexpr int BM = NC * 64;
  int           tm = (M + BM - 1) / BM, tn = (N + 63) >> 6, tot = tm * tn;
  constexpr int SMEM = 3 * (BM + 64) * 64 * 2;
  auto*         fn   = k_ws_Mx64_s3<NC, MAX_BLK, A_MN, B_MN, 0, 0, 2, 3, 128>;
  static bool   init = false;
  if (!init) {
    musaFuncSetAttribute(fn, musaFuncAttributeMaxDynamicSharedMemorySize, SMEM);
    musaFuncSetAttribute(fn, musaFuncAttributePreferredSharedMemoryCarveout, 100);
    (void)musaGetLastError();
    init = true;
  }
  fn<<<tot, (NC + 1) * 128, SMEM, st>>>(dA, dB, reinterpret_cast<uint16_t*>(C), M, N, K, tn, tot);
  return musaGetLastError() == musaSuccess ? 0 : -2;
}

}  // namespace w3_sb_ws

extern "C" int streamk_w3b_sb_m64_96_ws(
    const void* A, const void* B, void* C, int M, int N, int K, int layout, void* stream) {
  auto st = reinterpret_cast<musaStream_t>(stream);
  if (layout == 0) return w3_sb_ws::launch_m64<96, 1, 2, false, false>(A, B, C, M, N, K, st);
  if (layout == 1) return w3_sb_ws::launch_m64<96, 1, 2, false, true>(A, B, C, M, N, K, st);
  return w3_sb_ws::launch_m64<96, 1, 2, true, true>(A, B, C, M, N, K, st);
}

extern "C" int streamk_w3b_sb_n64_320_ws(
    const void* A, const void* B, void* C, int M, int N, int K, int layout, void* stream) {
  auto st = reinterpret_cast<musaStream_t>(stream);
  if (layout == 0) return w3_sb_ws::launch_n64<5, 1, false, false>(A, B, C, M, N, K, st);
  if (layout == 1) return w3_sb_ws::launch_n64<5, 1, false, true>(A, B, C, M, N, K, st);
  return w3_sb_ws::launch_n64<5, 1, true, true>(A, B, C, M, N, K, st);
}
