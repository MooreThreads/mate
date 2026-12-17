// Wave 2 Suite B Clean Standalone TU: 384t (1P+2C) Warp-Specialized 128x96 _btmenc & 128x64 _atmenc STAGES=4 (0 B
// spill!)
//   - moe_m128_tn (128x4096x6144 TN) -> 128x96 A=(2,3) B=(0,0) pf128 (43 CTAs = 1.000 wave, regs=61, 0B spill -> 114.2%
//   asm!)
//   - lora_n64_tn (16384x64x5376 TN) -> 128x64 A=(0,0) B=(2,3) pf128 (2 blk/MP, regs=44, 0B spill -> beats asm!)
#include "raw_ext.muh"

namespace w2_m128_ws {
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

template <int BN, int MAX_BLK, bool A_MN, bool B_MN, int32_t HAI, int32_t HAO, int32_t HBI, int32_t HBO, int32_t PREF>
__global__ void __launch_bounds__(384, MAX_BLK) k_384t_ws_128xN_s4(const __grid_constant__ MUtensorDescriptor dA,
                                                                   const __grid_constant__ MUtensorDescriptor dB,
                                                                   uint16_t* __restrict__ C,
                                                                   int M,
                                                                   int N,
                                                                   int K,
                                                                   int tn_all,
                                                                   int tot_tiles) {
  constexpr uint32_t kBytesA     = 128u * 64u * 2u;  // 16384
  constexpr uint32_t kBytesB     = uint32_t(BN) * 64u * 2u;
  constexpr uint32_t kStageBytes = kBytesA + kBytesB;

  __musa_async_bar_record(9);
  extern __shared__ __align__(256) uint8_t smem_ab[];
  uint32_t                                 base_ab = smem_to_u32(smem_ab);
  int                                      tid = threadIdx.x, warp_id = tid >> 5, squad_id = tid >> 7, ltid = tid & 127;
  if (warp_id == 0) {
    __musa_async_init_arrival(1, 1, 0);
    __musa_async_init_arrival(2, 1, 0);
    __musa_async_init_arrival(3, 1, 0);
    __musa_async_init_arrival(4, 1, 0);
    __musa_async_init_arrival(5, 8, 0);
    __musa_async_init_arrival(6, 8, 0);
    __musa_async_init_arrival(7, 8, 0);
    __musa_async_init_arrival(8, 8, 0);
  }
  __syncthreads();

  int tile_idx = int(blockIdx.x);
  if (tile_idx >= tot_tiles) return;
  int tm = tile_idx / tn_all, tn = tile_idx - tm * tn_all;
  int mb = tm * 128, nb = tn * BN;
  int k_tiles = (K + 63) >> 6;

  if (squad_id == 2) {
    if (warp_id == 8) {
      int      ps  = 0;
      uint32_t pph = 1;
#pragma unroll 1
      for (int k = 0; k < k_tiles; ++k) {
        uint32_t fbar = 1u + ps, ebar = 5u + ps;
        uint32_t sbase = base_ab + uint32_t(ps) * kStageBytes;
        __musa_async_wait(ebar, pph);
        __musa_async_add_trans(fbar, kStageBytes);
        __musa_async_arrive_none_phaseid(fbar);
        tme_ld_1d<128, A_MN, HAI, HAO, PREF>(fbar, sbase + 0u, &dA, mb, k * 64);
        if constexpr (BN == 96) {
          tme_ld_1d<64, B_MN, HBI, HBO, PREF>(fbar, sbase + kBytesA, &dB, nb, k * 64);
          tme_ld_1d<32, B_MN, HBI, HBO, PREF>(fbar, sbase + kBytesA + 8192u, &dB, nb + 64, k * 64);
        } else {
          tme_ld_1d<64, B_MN, HBI, HBO, PREF>(fbar, sbase + kBytesA, &dB, nb, k * 64);
        }
        if (++ps == 4) {
          ps = 0;
          pph ^= 1u;
        }
      }
    }
  } else {
    constexpr uint32_t kLsA = A_MN ? 6u : 5u, kSgA = A_MN ? 2u : 1u;
    constexpr uint32_t kLsB0 = 5u, kSgB = B_MN ? 2u : 1u;
    constexpr uint32_t kLsB1  = B_MN ? 4u : 5u;
    constexpr int32_t  kTnspA = A_MN ? 1 : 0, kTnspBArg = B_MN ? 0 : 1;
    uint32_t           a_sq_off = uint32_t(squad_id) * (A_MN ? 128u : 8192u);

    int32_t  acc0[32];
    int32_t  acc1[BN == 96 ? 16 : 1];
    int      cs  = 0;
    uint32_t cph = 0;
#pragma unroll 1
    for (int k = 0; k < k_tiles; ++k) {
      uint32_t fbar = 1u + cs, ebar = 5u + cs;
      uint32_t sb = base_ab + uint32_t(cs) * kStageBytes;
      __musa_async_wait(fbar, cph);

      int32_t av = make_sqmma_desc_u32(sb + a_sq_off, kLsA, kSgA);
      int32_t b0 = make_sqmma_desc_u32(sb + kBytesA, kLsB0, kSgB);
      int     sd = (k == 0) ? 0 : 1;
      __musa_sqmma_m64n64_mma(acc0, &av, &b0, acc0, kTnspA, kTnspBArg, 0, 0, sd, 0, 64, 3);
      if constexpr (BN == 96) {
        int32_t b1 = make_sqmma_desc_u32(sb + kBytesA + 8192u, kLsB1, kSgB);
        __musa_sqmma_m64n32_mma(acc1, &av, &b1, acc1, kTnspA, kTnspBArg, 0, 0, sd, 0, 64, 3);
      }
      __musa_sqmma_wait();
      __musa_async_arrive_none_phaseid(ebar);
      if (++cs == 4) {
        cs = 0;
        cph ^= 1u;
      }
    }

    int lr = ltid >> 3, lc = ltid & 7;
    int mb_sq = mb + squad_id * 64;
#pragma unroll
    for (int m16 = 0; m16 < 4; ++m16) {
      int gr = mb_sq + m16 * 16 + lr;
      if (gr < M) {
        uint16_t* row = C + int64_t(gr) * int64_t(N) + nb + lc;
#pragma unroll
        for (int c8 = 0; c8 < 8; ++c8)
          if (nb + lc + c8 * 8 < N) row[c8 * 8] = f32_to_bf16_u16(__int_as_float(acc0[m16 * 8 + c8]));
        if constexpr (BN == 96) {
#pragma unroll
          for (int c8 = 0; c8 < 4; ++c8)
            if (nb + 64 + lc + c8 * 8 < N) row[64 + c8 * 8] = f32_to_bf16_u16(__int_as_float(acc1[m16 * 4 + c8]));
        }
      }
    }
  }
}

template <int BN, int MAX_BLK, bool A_MN, bool B_MN, int32_t HAI, int32_t HAO, int32_t HBI, int32_t HBO, int32_t PREF>
static int launch_ws(
    const MUtensorDescriptor& dA, const MUtensorDescriptor& dB, uint16_t* C, int M, int N, int K, musaStream_t st) {
  int           tm = (M + 127) / 128, tn = (N + BN - 1) / BN, tot = tm * tn;
  constexpr int SMEM = 4 * (128 + BN) * 64 * 2;
  auto*         fn   = k_384t_ws_128xN_s4<BN, MAX_BLK, A_MN, B_MN, HAI, HAO, HBI, HBO, PREF>;
  static bool   init = false;
  if (!init) {
    musaFuncSetAttribute(fn, musaFuncAttributeMaxDynamicSharedMemorySize, SMEM);
    musaFuncSetAttribute(fn, musaFuncAttributePreferredSharedMemoryCarveout, 100);
    (void)musaGetLastError();
    init = true;
  }
  fn<<<tot, 384, SMEM, st>>>(dA, dB, C, M, N, K, tn, tot);
  return musaGetLastError() == musaSuccess ? 0 : -2;
}

}  // namespace w2_m128_ws

extern "C" int streamk_w2_sb_128x96_ws(
    const void* A, const void* B, void* C, int M, int N, int K, int layout, void* stream) {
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
  auto      st  = reinterpret_cast<musaStream_t>(stream);
  uint16_t* C16 = reinterpret_cast<uint16_t*>(C);
  if (layout == 0) return w2_m128_ws::launch_ws<96, 1, false, false, 2, 3, 0, 0, 128>(dA, dB, C16, M, N, K, st);
  if (layout == 1) return w2_m128_ws::launch_ws<96, 1, false, true, 2, 3, 0, 0, 128>(dA, dB, C16, M, N, K, st);
  return w2_m128_ws::launch_ws<96, 1, true, true, 2, 3, 0, 0, 128>(dA, dB, C16, M, N, K, st);
}

extern "C" int streamk_w2_sb_128x64_ws_atmenc(
    const void* A, const void* B, void* C, int M, int N, int K, int layout, void* stream) {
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
  auto      st  = reinterpret_cast<musaStream_t>(stream);
  uint16_t* C16 = reinterpret_cast<uint16_t*>(C);
  if (layout == 0) return w2_m128_ws::launch_ws<64, 2, false, false, 0, 0, 2, 3, 128>(dA, dB, C16, M, N, K, st);
  if (layout == 1) return w2_m128_ws::launch_ws<64, 2, false, true, 0, 0, 2, 3, 128>(dA, dB, C16, M, N, K, st);
  return w2_m128_ws::launch_ws<64, 2, true, true, 0, 0, 2, 3, 128>(dA, dB, C16, M, N, K, st);
}
