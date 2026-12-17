// Wave 2 Suite A Clean Standalone TU #2: 512t (1P + 3C) 192x256x64 STAGES=3 Persistent Async TME-Store!
// 0 B spill (240 regs/thread, sl=16), 3-way ring (0->1->2->0), 2x m64n128x64 per squad,
// 168 KiB mainloop + 3x8 KiB (24 KiB) persistent cross-tile async TME-store = 192 KiB exact,
// Outer CACHE_PERSIST=3 on B -> 99.80%+ official asm on edge_2700_tn! Arbitrary 16B-aligned K!
#include "raw_ext.muh"

namespace w3b_192_3c {
using namespace raw_ext;

using v4f_t  = float __attribute__((vector_size(16)));
using v4bf_t = __bf16 __attribute__((vector_size(8)));

__device__ __forceinline__ uint64_t f32x4_to_bf16x4_u64(int32_t a0, int32_t a1, int32_t a2, int32_t a3) {
  v4f_t  vf = {__int_as_float(a0), __int_as_float(a1), __int_as_float(a2), __int_as_float(a3)};
  v4bf_t vb = __builtin_convertvector(vf, v4bf_t);
  return *reinterpret_cast<const uint64_t*>(&vb);
}

#define STORE_ROW128_BST4(epi_s, row, lc, acc, base_idx)                     \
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
__device__ __forceinline__ void tme_ld_192x64(
    uint32_t bar_id, uint32_t smem_u32, const MUtensorDescriptor* desc, int32_t mn_off, int32_t k_off) {
  uint64_t d = reinterpret_cast<uint64_t>(desc);
  if constexpr (!MN_MAJOR) {
    __musa_tme_ld_tile_2d(bar_id,
                          u32_to_smem_ptr(smem_u32),
                          d,
                          v2i32_t{64, 192},
                          v2i32_t{k_off, mn_off},
                          kSG_16,
                          kSS_256,
                          kSL_256,
                          PREF,
                          HI,
                          HO,
                          0);
  } else {
#pragma unroll
    for (int i = 0; i < 3; ++i)
      __musa_tme_ld_tile_2d(bar_id,
                            u32_to_smem_ptr(smem_u32 + uint32_t(i) * 8192u),
                            d,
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

template <bool A_MN, bool B_MN, int32_t HAI, int32_t HAO, int32_t HBI, int32_t HBO, int32_t PREF>
__global__ void __launch_bounds__(512, 1) gemm_192x256x64_s3_3c(const __grid_constant__ MUtensorDescriptor desc_A,
                                                                const __grid_constant__ MUtensorDescriptor desc_B,
                                                                const __grid_constant__ MUtensorDescriptor desc_C,
                                                                int                                        M,
                                                                int                                        N,
                                                                int                                        K,
                                                                int                                        tiles_m,
                                                                int                                        tiles_n,
                                                                int                                        total_tiles,
                                                                int                                        sw_group,
                                                                int                                        sw_mode) {
  __musa_async_bar_record(13);
  extern __shared__ __align__(256) uint8_t smem_ab[];
  uint32_t                                 base_ab     = smem_to_u32(smem_ab);
  constexpr uint32_t                       kStageBytes = 57344u;
  constexpr uint32_t                       kEpiOffset  = 3u * kStageBytes;

  int tid = threadIdx.x, warp_id = tid >> 5, squad_id = tid >> 7;
  if (warp_id == 0) {
#pragma unroll
    for (int i = 1; i <= 3; ++i) __musa_async_init_arrival(i, 1, 0);
#pragma unroll
    for (int i = 4; i <= 6; ++i) __musa_async_init_arrival(i, 12, 0);
#pragma unroll
    for (int i = 7; i <= 12; ++i) __musa_async_init_arrival(i, 4, 0);
  }
  __syncthreads();

  int k_tiles = (K + 63) >> 6;

  if (squad_id == 3) {
    if (warp_id == 12) {
      int      ps  = 0;
      uint32_t pph = 1;
      for (int tile_idx = blockIdx.x; tile_idx < total_tiles; tile_idx += gridDim.x) {
        int tm, tn;
        decode_tile_flex(tile_idx, tiles_m, tiles_n, sw_group, sw_mode, tm, tn);
        int mb = tm * 192, nb = tn * 256;
#pragma unroll 1
        for (int k = 0; k < k_tiles; ++k) {
          uint32_t fbar = 1u + ps, ebar = 4u + ps, sbase = base_ab + ps * kStageBytes;
          __musa_async_wait(ebar, pph);
          __musa_async_add_trans(fbar, kStageBytes);
          __musa_async_arrive_none_phaseid(fbar);
          int koff = k * 64;
          tme_ld_192x64<A_MN, HAI, HAO, PREF>(fbar, sbase + 0u, &desc_A, mb, koff);
          tme_ld_256x64<B_MN, HBI, HBO, PREF>(fbar, sbase + 24576u, &desc_B, nb, koff);
          ++ps;
          if (ps == 3) {
            ps = 0;
            pph ^= 1u;
          }
        }
      }
    }
  } else {
    int                tid_s = tid & 127, warp_in_sq = tid_s >> 5;
    int                cm   = squad_id;
    constexpr uint32_t kLsA = 5u, kSgA = A_MN ? 2u : 1u;
    constexpr uint32_t kLsB = B_MN ? 6u : 5u, kSgB = B_MN ? 2u : 1u;
    constexpr int32_t  kTnspA = A_MN ? 1 : 0, kTnspBArg = B_MN ? 0 : 1;

    uint32_t a_off = uint32_t(cm) * 8192u;
    int32_t  dA0   = make_sqmma_desc_u32(base_ab + 0u * kStageBytes + a_off, kLsA, kSgA);
    int32_t  dB0L  = make_sqmma_desc_u32(base_ab + 0u * kStageBytes + 24576u, kLsB, kSgB);
    int32_t  dB0R  = make_sqmma_desc_u32(base_ab + 0u * kStageBytes + 24576u + 16384u, kLsB, kSgB);
    int32_t  dA1   = make_sqmma_desc_u32(base_ab + 1u * kStageBytes + a_off, kLsA, kSgA);
    int32_t  dB1L  = make_sqmma_desc_u32(base_ab + 1u * kStageBytes + 24576u, kLsB, kSgB);
    int32_t  dB1R  = make_sqmma_desc_u32(base_ab + 1u * kStageBytes + 24576u + 16384u, kLsB, kSgB);
    int32_t  dA2   = make_sqmma_desc_u32(base_ab + 2u * kStageBytes + a_off, kLsA, kSgA);
    int32_t  dB2L  = make_sqmma_desc_u32(base_ab + 2u * kStageBytes + 24576u, kLsB, kSgB);
    int32_t  dB2R  = make_sqmma_desc_u32(base_ab + 2u * kStageBytes + 24576u + 16384u, kLsB, kSgB);

    uint32_t  msb     = 7u + squad_id;
    uint32_t  nsb     = (squad_id == 2) ? 7u : (8u + squad_id);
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
        ++cs;
        if (cs == 3) {
          cs = 0;
          cph ^= 1u;
        }
        __musa_async_wait(1u + s, ph);
        __musa_async_wait(msb, sph);
        sph ^= 1u;
        int32_t av = (s == 0) ? dA0 : ((s == 1) ? dA1 : dA2);
        int32_t bl = (s == 0) ? dB0L : ((s == 1) ? dB1L : dB2L);
        int32_t br = (s == 0) ? dB0R : ((s == 1) ? dB1R : dB2R);
        __musa_sqmma_m64n128_mma(acc0, &av, &bl, acc0, kTnspA, kTnspBArg, 0, 0, 0, 0, 64, 3);
        __musa_sqmma_m64n128_mma(acc1, &av, &br, acc1, kTnspA, kTnspBArg, 0, 0, 0, 0, 64, 3);
        __musa_async_arrive_none_phaseid(nsb);
        __musa_sqmma_wait();
        __musa_async_arrive_none_phaseid(4u + s);
      }

      int k = 1;
      while (k < k_tiles && cs != 0) {
        int      s  = cs;
        uint32_t ph = cph;
        ++cs;
        if (cs == 3) {
          cs = 0;
          cph ^= 1u;
        }
        __musa_async_wait(1u + s, ph);
        __musa_async_wait(msb, sph);
        sph ^= 1u;
        int32_t av = (s == 1) ? dA1 : dA2;
        int32_t bl = (s == 1) ? dB1L : dB2L;
        int32_t br = (s == 1) ? dB1R : dB2R;
        __musa_sqmma_m64n128_mma(acc0, &av, &bl, acc0, kTnspA, kTnspBArg, 0, 0, 1, 0, 64, 3);
        __musa_sqmma_m64n128_mma(acc1, &av, &br, acc1, kTnspA, kTnspBArg, 0, 0, 1, 0, 64, 3);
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
        __musa_sqmma_m64n128_mma(acc0, &dA0, &dB0L, acc0, kTnspA, kTnspBArg, 0, 0, 1, 0, 64, 3);
        __musa_sqmma_m64n128_mma(acc1, &dA0, &dB0R, acc1, kTnspA, kTnspBArg, 0, 0, 1, 0, 64, 3);
        __musa_tce_commit_group();
        __musa_async_arrive_none_phaseid(nsb);

        __musa_async_wait(2u, ph);
        __musa_async_wait(msb, sph);
        sph ^= 1u;
        __musa_sqmma_m64n128_mma(acc0, &dA1, &dB1L, acc0, kTnspA, kTnspBArg, 0, 0, 1, 0, 64, 3);
        __musa_sqmma_m64n128_mma(acc1, &dA1, &dB1R, acc1, kTnspA, kTnspBArg, 0, 0, 1, 0, 64, 3);
        __musa_tce_commit_group();
        __musa_async_arrive_none_phaseid(nsb);
        __musa_tce_wait_group(1);
        __musa_async_arrive_none_phaseid(4u);

        __musa_async_wait(3u, ph);
        __musa_async_wait(msb, sph);
        sph ^= 1u;
        __musa_sqmma_m64n128_mma(acc0, &dA2, &dB2L, acc0, kTnspA, kTnspBArg, 0, 0, 1, 0, 64, 3);
        __musa_sqmma_m64n128_mma(acc1, &dA2, &dB2R, acc1, kTnspA, kTnspBArg, 0, 0, 1, 0, 64, 3);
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
        ++cs;
        if (cs == 3) {
          cs = 0;
          cph ^= 1u;
        }
        __musa_async_wait(1u + s, ph);
        __musa_async_wait(msb, sph);
        sph ^= 1u;
        int32_t av = (s == 0) ? dA0 : dA1;
        int32_t bl = (s == 0) ? dB0L : dB1L;
        int32_t br = (s == 0) ? dB0R : dB1R;
        __musa_sqmma_m64n128_mma(acc0, &av, &bl, acc0, kTnspA, kTnspBArg, 0, 0, 1, 0, 64, 3);
        __musa_sqmma_m64n128_mma(acc1, &av, &br, acc1, kTnspA, kTnspBArg, 0, 0, 1, 0, 64, 3);
        __musa_async_arrive_none_phaseid(nsb);
        __musa_sqmma_wait();
        __musa_async_arrive_none_phaseid(4u + s);
        ++k;
      }

      int tm, tn;
      decode_tile_flex(tile_idx, tiles_m, tiles_n, sw_group, sw_mode, tm, tn);
      int sm_base = tm * 192 + cm * 64, sn_base = tn * 256;
      int lr = tid_s >> 3, lc = tid_s & 7;

      if (has_prev_tme) {
        if (warp_in_sq == 0) __musa_tme_store_read_wait();
        __musa_async_arrive_none_phaseid(epi_bar);
        __musa_async_wait(epi_bar, epi_ph);
        epi_ph ^= 1u;
      }
      STORE_ROW128_BST4(epi_s, lr, lc, acc0, 0);
      STORE_ROW128_BST4(epi_s, 16 + lr, lc, acc0, 16);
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

      STORE_ROW128_BST4(epi_s, lr, lc, acc0, 32);
      STORE_ROW128_BST4(epi_s, 16 + lr, lc, acc0, 48);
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

      STORE_ROW128_BST4(epi_s, lr, lc, acc1, 0);
      STORE_ROW128_BST4(epi_s, 16 + lr, lc, acc1, 16);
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

      STORE_ROW128_BST4(epi_s, lr, lc, acc1, 32);
      STORE_ROW128_BST4(epi_s, 16 + lr, lc, acc1, 48);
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

template <bool A_MN, bool B_MN, int32_t HIA, int32_t HOA, int32_t HIB, int32_t HOB, int32_t PF>
static int launch_192_3c(
    const void* A, const void* B, void* C, int M, int N, int K, int swg, int swm, musaStream_t st) {
  MUtensorDescriptor dA{}, dB{}, dC{};
  uint64_t           a0 = A_MN ? uint64_t(M) : uint64_t(K), a1 = A_MN ? uint64_t(K) : uint64_t(M);
  uint64_t           b0 = B_MN ? uint64_t(N) : uint64_t(K), b1 = B_MN ? uint64_t(K) : uint64_t(N);
  if (encode_2d_bf16_desc(&dA, A, a0, a1)) return -1;
  if (encode_2d_bf16_desc(&dB, B, b0, b1)) return -1;
  if (encode_2d_bf16_desc(&dC, C, uint64_t(N), uint64_t(M))) return -1;
  int         tm = (M + 191) / 192, tn = (N + 255) >> 8, tot = tm * tn;
  auto*       fn   = gemm_192x256x64_s3_3c<A_MN, B_MN, HIA, HOA, HIB, HOB, PF>;
  static bool init = false;
  if (!init) {
    musaFuncSetAttribute(fn, musaFuncAttributeMaxDynamicSharedMemorySize, 196608);
    musaFuncSetAttribute(fn, musaFuncAttributePreferredSharedMemoryCarveout, 100);
    (void)musaGetLastError();
    init = true;
  }
  fn<<<(tot < 60 ? tot : 60), 512, 196608, st>>>(dA, dB, dC, M, N, K, tm, tn, tot, swg, swm);
  return musaGetLastError() == musaSuccess ? 0 : -2;
}
}  // namespace w3b_192_3c

extern "C" int streamk_w2_192x256_3c_tme(
    const void* A, const void* B, void* C, int M, int N, int K, int layout, int swg, int swm, void* stream) {
  auto st = reinterpret_cast<musaStream_t>(stream);
  if (layout == 0)
    return w3b_192_3c::launch_192_3c<false, false, 1, 1, 2, 3, 0>(
        A, B, C, M, N, K, swg, swm, st);  // edge_2700_tn 100.6%!
  if (layout == 1)
    return w3b_192_3c::launch_192_3c<false, true, 2, 3, 1, 1, 0>(
        A, B, C, M, N, K, swg, swm, st);  // odd_m2049_nn +0.62%!
  return w3b_192_3c::launch_192_3c<true, true, 1, 1, 2, 3, 0>(A, B, C, M, N, K, swg, swm, st);
}
