// Wave 3 Standalone 0B-Spill TU: 768t WS 256x320x64 STAGES=2 + E=(0,0) C-Store L2 Bypass + PF=64 + fix_epi_smem_as3!
//   - sm_ffn_up_tn : 96.8% (+1.4% over w2c 95.4% / +2.0% over w3a 94.8%!)
//   - lora_k64_tn  : 103.6% (+4.3% over w3a 99.3%, beats asm!)
//   - odd_m1337_tn : 97.9% (+0.4..1.5% over w3a/w2c!)
#include "raw_common.muh"

namespace epi_w3_320eb {
using namespace raw;

using v4f_t  = float __attribute__((vector_size(16)));
using v4bf_t = __bf16 __attribute__((vector_size(8)));

__device__ __forceinline__ uint64_t f32x4_to_bf16x4_u64(int32_t a0, int32_t a1, int32_t a2, int32_t a3) {
  v4f_t  vf = {__int_as_float(a0), __int_as_float(a1), __int_as_float(a2), __int_as_float(a3)};
  v4bf_t vb = __builtin_convertvector(vf, v4bf_t);
  return *reinterpret_cast<const uint64_t*>(&vb);
}

#define STORE_ROW64_BST4(epi_s, row, lc, acc, base_idx)                      \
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

template <int GROUP, bool ALONG_N>
__device__ __forceinline__ void decode_tile_serp(int tile_idx, int tiles_m, int tiles_n, int& tm, int& tn) {
  if constexpr (!ALONG_N) {
    int tpg = GROUP * tiles_n, gid = tile_idx / tpg, fm = gid * GROUP, rem = tile_idx - gid * tpg;
    int gm = tiles_m - fm;
    if (gm > GROUP) gm = GROUP;
    int col = rem / gm;
    tm      = fm + (rem - col * gm);
    if (gid & 1) col = tiles_n - 1 - col;
    tn = col;
  } else {
    int tpg = GROUP * tiles_m, gid = tile_idx / tpg, fn = gid * GROUP, rem = tile_idx - gid * tpg;
    int gn = tiles_n - fn;
    if (gn > GROUP) gn = GROUP;
    int row = rem / gn;
    tn      = fn + (rem - row * gn);
    if (gid & 1) row = tiles_m - 1 - row;
    tm = row;
  }
}

template <int GROUP, bool ALONG_N, int32_t HIA, int32_t HOA, int32_t HIB, int32_t HOB, int32_t PREF>
__global__ void __launch_bounds__(768, 1) gemm_w3_320_eb_tn_kernel(const __grid_constant__ MUtensorDescriptor desc_A,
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
  constexpr uint32_t                       kStageBytes = 73728u;
  constexpr uint32_t                       kEpiOffset  = 147456u;

  int warp_id = threadIdx.x >> 5, squad_id = threadIdx.x >> 7;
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
      int      ps   = 0;
      uint32_t pph  = 1;
      uint64_t dA64 = reinterpret_cast<uint64_t>(&desc_A);
      uint64_t dB64 = reinterpret_cast<uint64_t>(&desc_B);
      for (int tile_idx = blockIdx.x; tile_idx < total_tiles; tile_idx += gridDim.x) {
        int tm, tn;
        decode_tile_serp<GROUP, ALONG_N>(tile_idx, tiles_m, tiles_n, tm, tn);
        int mb = tm * 256, nb = tn * 320;
#pragma unroll 1
        for (int k = 0; k < k_tiles; ++k) {
          uint32_t fbar = 1u + ps, ebar = 3u + ps, sbase = base_ab + uint32_t(ps) * kStageBytes;
          __musa_async_wait(ebar, pph);
          __musa_async_add_trans(fbar, kStageBytes);
          __musa_async_arrive_none_phaseid(fbar);
          int koff = k * 64;
          __musa_tme_ld_tile_2d(fbar,
                                u32_to_smem_ptr(sbase + 0u),
                                dA64,
                                v2i32_t{64, 256},
                                v2i32_t{koff, mb},
                                kSG_16,
                                kSS_256,
                                kSL_256,
                                PREF,
                                HIA,
                                HOA,
                                0);
          __musa_tme_ld_tile_2d(fbar,
                                u32_to_smem_ptr(sbase + 32768u),
                                dB64,
                                v2i32_t{64, 256},
                                v2i32_t{koff, nb},
                                kSG_16,
                                kSS_256,
                                kSL_256,
                                PREF,
                                HIB,
                                HOB,
                                0);
          __musa_tme_ld_tile_2d(fbar,
                                u32_to_smem_ptr(sbase + 65536u),
                                dB64,
                                v2i32_t{64, 64},
                                v2i32_t{koff, nb + 256},
                                kSG_16,
                                kSS_256,
                                kSL_256,
                                PREF,
                                HIB,
                                HOB,
                                0);
          ps ^= 1;
          if (ps == 0) pph ^= 1u;
        }
      }
    }
    return;
  }

  uint32_t msb = 5u + squad_id, nsb = 5u + ((squad_id + 1 == 5) ? 0 : (squad_id + 1));
  uint32_t epi_bar = 10u + squad_id, epi_ph = 0u;
  uint32_t sph = (squad_id == 0) ? 1u : 0u;
  int      cs  = 0;
  uint32_t cph = 0u;

  int32_t dA0_0 = make_sqmma_desc_u32(base_ab + 0u, 5u, 1u);
  int32_t dA0_1 = make_sqmma_desc_u32(base_ab + 16384u, 5u, 1u);
  int32_t dB0   = make_sqmma_desc_u32(base_ab + 32768u + uint32_t(squad_id) * 8192u, 5u, 1u);
  int32_t dA1_0 = make_sqmma_desc_u32(base_ab + kStageBytes + 0u, 5u, 1u);
  int32_t dA1_1 = make_sqmma_desc_u32(base_ab + kStageBytes + 16384u, 5u, 1u);
  int32_t dB1   = make_sqmma_desc_u32(base_ab + kStageBytes + 32768u + uint32_t(squad_id) * 8192u, 5u, 1u);

  int       tid_s = threadIdx.x & 127, lw = tid_s >> 5, lr = tid_s >> 3, lc = tid_s & 7;
  uint32_t  epi_u32    = base_ab + kEpiOffset + uint32_t(squad_id) * 8192u;
  uint16_t* epi_s      = reinterpret_cast<uint16_t*>(smem_ab + kEpiOffset + uint32_t(squad_id) * 8192u);
  uint64_t  desc_C_u64 = reinterpret_cast<uint64_t>(&desc_C);

  for (int tile_idx = blockIdx.x; tile_idx < total_tiles; tile_idx += gridDim.x) {
    int32_t acc0[64], acc1[64];
    {
      int      s  = cs;
      uint32_t ph = cph;
      cs ^= 1;
      if (cs == 0) cph ^= 1u;
      int32_t a0 = s ? dA1_0 : dA0_0, a1 = s ? dA1_1 : dA0_1, b = s ? dB1 : dB0;
      __musa_async_wait(1u + s, ph);
      __musa_async_wait(msb, sph);
      sph ^= 1u;
      __musa_sqmma_m128n64_mma(acc0, &a0, &b, acc0, 0, 1, 0, 0, 0, 0, 64, 3);
      __musa_sqmma_m128n64_mma(acc1, &a1, &b, acc1, 0, 1, 0, 0, 0, 0, 64, 3);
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
      __musa_sqmma_m128n64_mma(acc0, &dA1_0, &dB1, acc0, 0, 1, 0, 0, 1, 0, 64, 3);
      __musa_sqmma_m128n64_mma(acc1, &dA1_1, &dB1, acc1, 0, 1, 0, 0, 1, 0, 64, 3);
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
      __musa_sqmma_m128n64_mma(acc0, &dA0_0, &dB0, acc0, 0, 1, 0, 0, 1, 0, 64, 3);
      __musa_sqmma_m128n64_mma(acc1, &dA0_1, &dB0, acc1, 0, 1, 0, 0, 1, 0, 64, 3);
      __musa_async_arrive_none_phaseid(nsb);
      __musa_sqmma_wait();
      __musa_async_arrive_none_phaseid(3u);
      __musa_async_wait(2u, ph);
      __musa_async_wait(msb, sph);
      sph ^= 1u;
      __musa_sqmma_m128n64_mma(acc0, &dA1_0, &dB1, acc0, 0, 1, 0, 0, 1, 0, 64, 3);
      __musa_sqmma_m128n64_mma(acc1, &dA1_1, &dB1, acc1, 0, 1, 0, 0, 1, 0, 64, 3);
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
      __musa_sqmma_m128n64_mma(acc0, &dA0_0, &dB0, acc0, 0, 1, 0, 0, 1, 0, 64, 3);
      __musa_sqmma_m128n64_mma(acc1, &dA0_1, &dB0, acc1, 0, 1, 0, 0, 1, 0, 64, 3);
      __musa_async_arrive_none_phaseid(nsb);
      __musa_sqmma_wait();
      __musa_async_arrive_none_phaseid(3u);
    }

    int tm, tn;
    decode_tile_serp<GROUP, ALONG_N>(tile_idx, tiles_m, tiles_n, tm, tn);
    int sm_base = tm * 256, sn_base = tn * 320 + squad_id * 64;
    if (tile_idx != int(blockIdx.x)) {
      if (lw == 0) __musa_tme_store_read_wait();
      __musa_async_arrive_none_phaseid(epi_bar);
      __musa_async_wait(epi_bar, epi_ph);
      epi_ph ^= 1u;
    }
#pragma unroll
    for (int ch = 0; ch < 4; ++ch) {
      int32_t* acc   = (ch < 2) ? acc0 : acc1;
      int      m_off = (ch & 1) * 4;
#pragma unroll
      for (int m16 = 0; m16 < 4; ++m16) STORE_ROW64_BST4(epi_s, m16 * 16 + lr, lc, acc, (m_off + m16) * 8);
      __threadfence_block();
      __musa_async_arrive_none_phaseid(epi_bar);
      __musa_async_wait(epi_bar, epi_ph);
      epi_ph ^= 1u;
      if (lw == 0) {
        // E=(0,0) = CACHE_NONE, CACHE_NONE -> C bypasses L2, preventing eviction of pinned A/B!
        __musa_tme_st_2d(u32_to_smem_ptr(epi_u32),
                         desc_C_u64,
                         v2i32_t{64, 64},
                         v2i32_t{sn_base, sm_base + ch * 64},
                         0,
                         0,
                         0,
                         0,
                         0,
                         0);
        __musa_tme_store_commit();
        if (ch < 3) __musa_tme_store_read_wait();
      }
      if (ch < 3) {
        __musa_async_arrive_none_phaseid(epi_bar);
        __musa_async_wait(epi_bar, epi_ph);
        epi_ph ^= 1u;
      }
    }
  }
}

template <int GROUP, bool ALONG_N, int32_t HIA, int32_t HOA, int32_t HIB, int32_t HOB, int32_t PREF>
static int launch_320eb(const void* A, const void* B, void* C, int M, int N, int K, void* stream) {
  MUtensorDescriptor dA{}, dB{}, dC{};
  if (encode_2d_bf16_desc(&dA, A, K, M) || encode_2d_bf16_desc(&dB, B, K, N) || encode_2d_bf16_desc(&dC, C, N, M))
    return -3;
  int           tm = (M + 255) >> 8, tn = (N + 319) / 320, tot = tm * tn, grid = tot < 60 ? tot : 60;
  constexpr int kSmem = 188416;
  auto          k     = gemm_w3_320_eb_tn_kernel<GROUP, ALONG_N, HIA, HOA, HIB, HOB, PREF>;
  static bool   init  = false;
  if (!init) {
    musaFuncSetAttribute((const void*)k, musaFuncAttributeMaxDynamicSharedMemorySize, kSmem);
    musaFuncSetAttribute((const void*)k, musaFuncAttributePreferredSharedMemoryCarveout, 100);
    (void)musaGetLastError();
    init = true;
  }
  k<<<grid, 768, kSmem, reinterpret_cast<musaStream_t>(stream)>>>(dA, dB, dC, M, N, K, tm, tn, tot);
  return musaGetLastError() == musaSuccess ? 0 : -2;
}
}  // namespace epi_w3_320eb

extern "C" int epilogue_w3_320_eb_sm_a13(
    const void* A, const void* B, void* C, int M, int N, int K, int layout, void* stream) {
  if (layout != 0) return -1;
  return epi_w3_320eb::launch_320eb<4, false, 1, 3, 1, 1, 64>(A, B, C, M, N, K, stream);
}
extern "C" int epilogue_w3_320_eb_sm_a23(
    const void* A, const void* B, void* C, int M, int N, int K, int layout, void* stream) {
  if (layout != 0) return -1;
  return epi_w3_320eb::launch_320eb<4, false, 2, 3, 1, 1, 64>(A, B, C, M, N, K, stream);
}
extern "C" int epilogue_w3_320_eb_sn_b23(
    const void* A, const void* B, void* C, int M, int N, int K, int layout, void* stream) {
  if (layout != 0) return -1;
  return epi_w3_320eb::launch_320eb<4, true, 1, 1, 2, 3, 64>(A, B, C, M, N, K, stream);
}
