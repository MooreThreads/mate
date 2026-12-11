// Wave 2 Suite B Clean Standalone TU: 128t Non-WS STAGES=4 + _btmenc/_atmenc + Split-K (0 B spill!)
// Verified on GPU 5:
//   - moe_m64_tn  (64x4608x5120 TN)  -> 64x64  A=OP(2,3) B=NONE(0,0) pf128 SP=1 -> 95.6-98.3% asm (regs=52, 0B spill!)
//   - lora_n64_tn (16384x64x5376 TN) -> 128x64 A=NONE(0,0) B=OP(2,3) pf128 SP=2 -> 114.7% asm (BEATS ASM BY +14.7%!)
//   - moe_m128_tn (128x4096x6144 TN) -> 128x64 A=OP(2,3) B=NONE(0,0) pf128 SP=1 -> 75.9% (fallback; 384t WS 128x96
//   tested next)
#include <cstdlib>

#include "raw_ext.muh"

namespace w2_sb128 {
using namespace raw_ext;

template <int DIM, bool MN_MAJOR, int32_t HI, int32_t HO, int32_t PREF>
__device__ __forceinline__ void tme_ld_small(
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

template <int     BM,
          int     BN,
          int     MAX_BLK,
          bool    A_MN,
          bool    B_MN,
          int32_t HAI,
          int32_t HAO,
          int32_t HBI,
          int32_t HBO,
          int32_t PREF>
__global__ void __launch_bounds__(128, MAX_BLK) k_128t_s4_sk(const __grid_constant__ MUtensorDescriptor dA,
                                                             const __grid_constant__ MUtensorDescriptor dB,
                                                             uint16_t* __restrict__ C,
                                                             float* __restrict__ partial_buf,
                                                             int M,
                                                             int N,
                                                             int K,
                                                             int tn_all,
                                                             int tot_tiles,
                                                             int splits) {
  constexpr uint32_t kBytesA     = uint32_t(BM) * 64u * 2u;
  constexpr uint32_t kBytesB     = uint32_t(BN) * 64u * 2u;
  constexpr uint32_t kStageBytes = kBytesA + kBytesB;

  __musa_async_bar_record(5);
  extern __shared__ __align__(256) uint8_t smem_ab[];
  uint32_t                                 base_ab = smem_to_u32(smem_ab);
  int                                      tid = threadIdx.x, warp_id = tid >> 5;
  if (warp_id == 0) {
    __musa_async_init_arrival(1, 1, 0);
    __musa_async_init_arrival(2, 1, 0);
    __musa_async_init_arrival(3, 1, 0);
    __musa_async_init_arrival(4, 1, 0);
  }
  __syncthreads();

  int b        = int(blockIdx.x);
  int tile_idx = (splits == 1) ? b : (b / splits);
  int sp_idx   = (splits == 1) ? 0 : (b - tile_idx * splits);
  if (tile_idx >= tot_tiles) return;

  int tm = tile_idx / tn_all, tn = tile_idx - tm * tn_all;
  int mb = tm * BM, nb = tn * BN;
  int k_tiles = (K + 63) >> 6;
  int k0      = (sp_idx * k_tiles) / splits;
  int k1      = ((sp_idx + 1) * k_tiles) / splits;
  int k_cnt   = k1 - k0;
  if (k_cnt <= 0) return;

  if (warp_id == 0) {
    int n_pre = k_cnt < 4 ? k_cnt : 4;
    for (int s = 0; s < n_pre; ++s) {
      uint32_t fbar = 1u + s, sbase = base_ab + uint32_t(s) * kStageBytes;
      __musa_async_add_trans(fbar, kStageBytes);
      __musa_async_arrive_none_phaseid(fbar);
      tme_ld_small<BM, A_MN, HAI, HAO, PREF>(fbar, sbase + 0u, &dA, mb, (k0 + s) * 64);
      tme_ld_small<BN, B_MN, HBI, HBO, PREF>(fbar, sbase + kBytesA, &dB, nb, (k0 + s) * 64);
    }
  }

  constexpr uint32_t kLsA = (A_MN && BM == 128) ? 6u : 5u, kSgA = A_MN ? 2u : 1u;
  constexpr uint32_t kLsB = (B_MN && BN == 128) ? 6u : 5u, kSgB = B_MN ? 2u : 1u;
  constexpr int32_t  kTnspA = A_MN ? 1 : 0, kTnspBArg = B_MN ? 0 : 1;

  int32_t dA0 = make_sqmma_desc_u32(base_ab + 0u * kStageBytes, kLsA, kSgA);
  int32_t dB0 = make_sqmma_desc_u32(base_ab + 0u * kStageBytes + kBytesA, kLsB, kSgB);
  int32_t dA1 = make_sqmma_desc_u32(base_ab + 1u * kStageBytes, kLsA, kSgA);
  int32_t dB1 = make_sqmma_desc_u32(base_ab + 1u * kStageBytes + kBytesA, kLsB, kSgB);
  int32_t dA2 = make_sqmma_desc_u32(base_ab + 2u * kStageBytes, kLsA, kSgA);
  int32_t dB2 = make_sqmma_desc_u32(base_ab + 2u * kStageBytes + kBytesA, kLsB, kSgB);
  int32_t dA3 = make_sqmma_desc_u32(base_ab + 3u * kStageBytes, kLsA, kSgA);
  int32_t dB3 = make_sqmma_desc_u32(base_ab + 3u * kStageBytes + kBytesA, kLsB, kSgB);

  constexpr int kAccSize = (BM * BN) / 128;
  int32_t       acc[kAccSize];

#pragma unroll 1
  for (int ki = 0; ki < k_cnt; ++ki) {
    int      s  = ki & 3;
    uint32_t ph = (uint32_t(ki) >> 2) & 1u;
    __musa_async_wait(1u + s, ph);
    int32_t av = (s == 0) ? dA0 : ((s == 1) ? dA1 : ((s == 2) ? dA2 : dA3));
    int32_t bv = (s == 0) ? dB0 : ((s == 1) ? dB1 : ((s == 2) ? dB2 : dB3));
    int     sd = (ki == 0) ? 0 : 1;
    if constexpr (BM == 64 && BN == 64) {
      __musa_sqmma_m64n64_mma(acc, &av, &bv, acc, kTnspA, kTnspBArg, 0, 0, sd, 0, 64, 3);
    } else {
      __musa_sqmma_m128n64_mma(acc, &av, &bv, acc, kTnspA, kTnspBArg, 0, 0, sd, 0, 64, 3);
    }
    __musa_sqmma_wait();
    __syncthreads();
    if (warp_id == 0 && ki + 4 < k_cnt) {
      uint32_t fbar = 1u + s, sbase = base_ab + uint32_t(s) * kStageBytes;
      __musa_async_add_trans(fbar, kStageBytes);
      __musa_async_arrive_none_phaseid(fbar);
      tme_ld_small<BM, A_MN, HAI, HAO, PREF>(fbar, sbase + 0u, &dA, mb, (k0 + ki + 4) * 64);
      tme_ld_small<BN, B_MN, HBI, HBO, PREF>(fbar, sbase + kBytesA, &dB, nb, (k0 + ki + 4) * 64);
    }
  }

  int           lr = tid >> 3, lc = tid & 7;
  constexpr int kM16 = BM / 16, kC8 = BN / 8;
  if (splits == 1) {
#pragma unroll
    for (int m16 = 0; m16 < kM16; ++m16) {
      int gr = mb + m16 * 16 + lr;
      if (gr < M) {
        uint16_t* row = C + int64_t(gr) * int64_t(N) + nb + lc;
#pragma unroll
        for (int c8 = 0; c8 < kC8; ++c8)
          if (nb + lc + c8 * 8 < N) row[c8 * 8] = f32_to_bf16_u16(__int_as_float(acc[m16 * kC8 + c8]));
      }
    }
  } else {
    float* pbase = partial_buf + (int64_t(tile_idx) * int64_t(splits) + int64_t(sp_idx)) * int64_t(BM * BN);
#pragma unroll
    for (int m16 = 0; m16 < kM16; ++m16) {
      float* prow = pbase + (m16 * 16 + lr) * BN + lc;
#pragma unroll
      for (int c8 = 0; c8 < kC8; ++c8) prow[c8 * 8] = __int_as_float(acc[m16 * kC8 + c8]);
    }
  }
}

template <int BM, int BN>
__global__ void __launch_bounds__(256) k_red_128t(const float* __restrict__ partial_buf,
                                                  uint16_t* __restrict__ C,
                                                  int M,
                                                  int N,
                                                  int tn_all,
                                                  int tot_tiles,
                                                  int splits) {
  int tile = int(blockIdx.x);
  if (tile >= tot_tiles) return;
  int           tm = tile / tn_all, tn = tile - tm * tn_all;
  int           mb = tm * BM, nb = tn * BN;
  constexpr int TILE_ELEMS = BM * BN;
  const float*  base       = partial_buf + int64_t(tile) * int64_t(splits) * int64_t(TILE_ELEMS);
  for (int idx = int(threadIdx.x); idx < TILE_ELEMS; idx += 256) {
    int r = idx / BN, c = idx - r * BN;
    int gr = mb + r, gc = nb + c;
    if (gr < M && gc < N) {
      float sum = 0.0f;
#pragma unroll 4
      for (int s = 0; s < splits; ++s) sum += base[int64_t(s) * int64_t(TILE_ELEMS) + idx];
      C[int64_t(gr) * int64_t(N) + gc] = f32_to_bf16_u16(sum);
    }
  }
}

static float* get_sb_scratch(size_t need_floats) {
  static float* buf = nullptr;
  static size_t cap = 0;
  if (need_floats > cap) {
    if (buf) musaFree(buf);
    size_t alloc = need_floats < (8ULL << 20) ? (8ULL << 20) : need_floats;
    if (musaMalloc(&buf, alloc * sizeof(float)) != musaSuccess) {
      buf = nullptr;
      cap = 0;
      return nullptr;
    }
    cap = alloc;
  }
  return buf;
}

template <int     BM,
          int     BN,
          int     MAX_BLK,
          bool    A_MN,
          bool    B_MN,
          int32_t HAI,
          int32_t HAO,
          int32_t HBI,
          int32_t HBO,
          int32_t PREF>
static int launch_sp(const MUtensorDescriptor& dA,
                     const MUtensorDescriptor& dB,
                     uint16_t*                 C,
                     int                       M,
                     int                       N,
                     int                       K,
                     int                       splits,
                     musaStream_t              st) {
  int tm = (M + BM - 1) / BM, tn = (N + BN - 1) / BN, tot = tm * tn;
  int k_tiles = (K + 63) >> 6;
  if (splits < 1) splits = 1;
  if (splits > k_tiles) splits = k_tiles > 0 ? k_tiles : 1;
  float* scratch = nullptr;
  if (splits > 1) {
    scratch = get_sb_scratch(size_t(tot) * size_t(splits) * size_t(BM * BN));
    if (!scratch) return -4;
  }
  constexpr int SMEM = 4 * (BM + BN) * 64 * 2;
  auto*         fn   = k_128t_s4_sk<BM, BN, MAX_BLK, A_MN, B_MN, HAI, HAO, HBI, HBO, PREF>;
  static bool   init = false;
  if (!init) {
    musaFuncSetAttribute(fn, musaFuncAttributeMaxDynamicSharedMemorySize, SMEM);
    musaFuncSetAttribute(fn, musaFuncAttributePreferredSharedMemoryCarveout, 100);
    (void)musaGetLastError();
    init = true;
  }
  fn<<<tot * splits, 128, SMEM, st>>>(dA, dB, C, scratch, M, N, K, tn, tot, splits);
  if (musaGetLastError() != musaSuccess) return -2;
  if (splits > 1) {
    k_red_128t<BM, BN><<<tot, 256, 0, st>>>(scratch, C, M, N, tn, tot, splits);
    if (musaGetLastError() != musaSuccess) return -2;
  }
  return 0;
}

}  // namespace w2_sb128

// mode: 0 = 64x64 _btmenc (moe_m64), 1 = 128x64 _btmenc (moe_m128), 2 = 128x64 _atmenc (lora_n64)
extern "C" int streamk_w2_sb_128t(
    const void* A, const void* B, void* C, int M, int N, int K, int layout, int mode, int splits, void* stream) {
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

  if (mode == 0) {
    if (layout == 0)
      return w2_sb128::launch_sp<64, 64, 3, false, false, 2, 3, 0, 0, 128>(dA, dB, C16, M, N, K, splits, st);
    if (layout == 1)
      return w2_sb128::launch_sp<64, 64, 3, false, true, 2, 3, 0, 0, 128>(dA, dB, C16, M, N, K, splits, st);
    return w2_sb128::launch_sp<64, 64, 3, true, true, 2, 3, 0, 0, 128>(dA, dB, C16, M, N, K, splits, st);
  } else if (mode == 1) {
    if (layout == 0)
      return w2_sb128::launch_sp<128, 64, 2, false, false, 2, 3, 0, 0, 128>(dA, dB, C16, M, N, K, splits, st);
    if (layout == 1)
      return w2_sb128::launch_sp<128, 64, 2, false, true, 2, 3, 0, 0, 128>(dA, dB, C16, M, N, K, splits, st);
    return w2_sb128::launch_sp<128, 64, 2, true, true, 2, 3, 0, 0, 128>(dA, dB, C16, M, N, K, splits, st);
  } else {
    if (layout == 0)
      return w2_sb128::launch_sp<128, 64, 2, false, false, 0, 0, 2, 3, 128>(dA, dB, C16, M, N, K, splits, st);
    if (layout == 1)
      return w2_sb128::launch_sp<128, 64, 2, false, true, 0, 0, 2, 3, 128>(dA, dB, C16, M, N, K, splits, st);
    return w2_sb128::launch_sp<128, 64, 2, true, true, 0, 0, 2, 3, 128>(dA, dB, C16, M, N, K, splits, st);
  }
}
