// MP31 Production Blockwise FP8 GEMM — Mode A: (1, 128, 128) (Fwd & dX)
// V109 WARP-SHFL-8 ULTRA — Pure MUSA C++ + LLVM IR (ZERO .mubin / muBLAS / mudnn / MATE / Triton).
// Strict 0 B register spill & 0 B static SMEM across ALL fast-path and general kernels!
//
// Architecture:
//   - 640t STAGES=3 (196,608 B dynamic SMEM, smem_B=0 via --mtgpu-alloc-shared-memory-from-zero)
//   - 2x m128n64 SQMMA (E4M3 x E4M3 -> FP32 acc) + msb/nsb ring barriers + tce_commit_group/wait_group(1)
//   - WARP-SHFL-8 distributed scale engine: 8 lanes in each row-group own 1 sA row each, broadcast via
//     native __musa_shfl_idx_sync_i32(..., 15367) (0 static SMEM, 8x-32x fewer sA L1 loads, ~25 fewer regs!)
//   - Single-RCP algebra: my_rv = (my_sa * sb) * __frcp_rn(ca * sb_n) (1 SFU RCP_FF / K-tile, 1e-18 cliff safe)
//   - Half-SHFL rv[8] caching + float4 (LDG_B128) 4XF4 / float2 2XF2 scale engines
//   - ROT16 branchless BF16 epilogue pack via SWPX + BIT_ROT_ROL + 2-op bitmask + __musa_stwt_i32
//   - Fast path: NT (G2 serpentine) & Native NN (P28 serpentine), arbitrary M, N % 256 == 0, even K/128, BF16, beta ==
//   0
//   - General fallback: WARP-SHFL-8 scalar-step (also strict 0 B spill!), arbitrary M/N/K (incl. K=128 & odd K/128),
//     beta != 0, FP32 & BF16 outputs, true zero blocks, scale underflow down to 1e-18+.

#include <musa.h>
#include <musa_bf16.h>
#include <musa_runtime.h>

#include <cstdint>

namespace fp8_mode_a {

using v2i32_t    = int32_t __attribute__((vector_size(8)));
using v4f_t      = float __attribute__((vector_size(16)));
using v4bf_t     = __bf16 __attribute__((vector_size(8)));
using smem_ptr_t = void __attribute__((address_space(3)))*;

constexpr int32_t kSG_16 = 1, kSS_256 = 3, kSL_256 = 1;
constexpr int32_t kTCE_E4M3E4M3 = 5;
// MP31 native SHFL_SYNC_IDX width=8 encoding: ((64 - (8 >> 1)) << 8) | (8 - 1) = 0x3C07 = 15367
constexpr int32_t kSHFL_W8_CTL = 15367;

__device__ __forceinline__ uint32_t smem_to_u32(const void* ptr) {
  return static_cast<uint32_t>(__cvta_generic_to_shared(ptr));
}
__device__ __forceinline__ smem_ptr_t u32_to_smem_ptr(uint32_t addr) {
  return reinterpret_cast<smem_ptr_t>(static_cast<uint64_t>(addr));
}
__device__ __forceinline__ int32_t make_sqmma_desc_u32(uint32_t addr, uint32_t ls, uint32_t sg) {
  return static_cast<int32_t>((addr & 0x3FFFFu) | (ls << 18) | (sg << 21));
}
__device__ __forceinline__ float shfl_idx8_f32(float v, int src) {
  return __int_as_float(__musa_shfl_idx_sync_i32(__float_as_int(v), src, kSHFL_W8_CTL));
}
__device__ __forceinline__ uint64_t f32x4_mul_to_bf16x4_u64(float sf, int32_t a0, int32_t a1, int32_t a2, int32_t a3) {
  v4f_t  vf = {__int_as_float(a0), __int_as_float(a1), __int_as_float(a2), __int_as_float(a3)};
  v4bf_t vb = __musa_mul_bff_bst4_sv(sf, vf);
  return *reinterpret_cast<const uint64_t*>(&vb);
}
__device__ __forceinline__ uint32_t pack_swpx_rot16(uint32_t me, uint32_t mask_me, uint32_t mask_rot) {
  uint32_t peer = __shfl_xor_sync(0xFFFFFFFFu, me, 1);
  uint32_t rot  = (peer << 16) | (peer >> 16);
  return (me & mask_me) | (rot & mask_rot);
}
__device__ __forceinline__ uint16_t f32_to_bf16_u16(float x) {
  __mt_bfloat16 b = __float2bfloat16(x);
  return __bfloat16_as_ushort(b);
}
__device__ __forceinline__ float bf16_u16_to_f32(uint16_t u) {
  return __int_as_float(int32_t(uint32_t(u) << 16));
}

template <int32_t HI, int32_t HO, int32_t PREF, int SPLIT_MODE>
__device__ __forceinline__ void tme_ld_nt(
    uint32_t bar, uint32_t smem_u32, const MUtensorDescriptor* desc, int32_t mn, int32_t k) {
  if constexpr (SPLIT_MODE == 1) {
    __musa_tme_ld_tile_2d(bar,
                          u32_to_smem_ptr(smem_u32 + 0u),
                          reinterpret_cast<uint64_t>(desc),
                          v2i32_t{128, 128},
                          v2i32_t{k, mn + 0},
                          kSG_16,
                          kSS_256,
                          kSL_256,
                          PREF,
                          HI,
                          HO,
                          0);
    __musa_tme_ld_tile_2d(bar,
                          u32_to_smem_ptr(smem_u32 + 16384u),
                          reinterpret_cast<uint64_t>(desc),
                          v2i32_t{128, 128},
                          v2i32_t{k, mn + 128},
                          kSG_16,
                          kSS_256,
                          kSL_256,
                          PREF,
                          HI,
                          HO,
                          0);
  } else {
    __musa_tme_ld_tile_2d(bar,
                          u32_to_smem_ptr(smem_u32 + 0u),
                          reinterpret_cast<uint64_t>(desc),
                          v2i32_t{128, 64},
                          v2i32_t{k, mn + 0},
                          kSG_16,
                          kSS_256,
                          kSL_256,
                          PREF,
                          HI,
                          HO,
                          0);
    __musa_tme_ld_tile_2d(bar,
                          u32_to_smem_ptr(smem_u32 + 8192u),
                          reinterpret_cast<uint64_t>(desc),
                          v2i32_t{128, 64},
                          v2i32_t{k, mn + 64},
                          kSG_16,
                          kSS_256,
                          kSL_256,
                          PREF,
                          HI,
                          HO,
                          0);
    __musa_tme_ld_tile_2d(bar,
                          u32_to_smem_ptr(smem_u32 + 16384u),
                          reinterpret_cast<uint64_t>(desc),
                          v2i32_t{128, 64},
                          v2i32_t{k, mn + 128},
                          kSG_16,
                          kSS_256,
                          kSL_256,
                          PREF,
                          HI,
                          HO,
                          0);
    __musa_tme_ld_tile_2d(bar,
                          u32_to_smem_ptr(smem_u32 + 24576u),
                          reinterpret_cast<uint64_t>(desc),
                          v2i32_t{128, 64},
                          v2i32_t{k, mn + 192},
                          kSG_16,
                          kSS_256,
                          kSL_256,
                          PREF,
                          HI,
                          HO,
                          0);
  }
}

template <int32_t HI, int32_t HO, int32_t PREF>
__device__ __forceinline__ void tme_ld_b_nn(
    uint32_t bar, uint32_t smem_u32, const MUtensorDescriptor* desc, int32_t n, int32_t k) {
  __musa_tme_ld_tile_2d(bar,
                        u32_to_smem_ptr(smem_u32 + 0u),
                        reinterpret_cast<uint64_t>(desc),
                        v2i32_t{64, 128},
                        v2i32_t{n + 0, k},
                        kSG_16,
                        kSS_256,
                        kSL_256,
                        PREF,
                        HI,
                        HO,
                        0);
  __musa_tme_ld_tile_2d(bar,
                        u32_to_smem_ptr(smem_u32 + 8192u),
                        reinterpret_cast<uint64_t>(desc),
                        v2i32_t{64, 128},
                        v2i32_t{n + 64, k},
                        kSG_16,
                        kSS_256,
                        kSL_256,
                        PREF,
                        HI,
                        HO,
                        0);
  __musa_tme_ld_tile_2d(bar,
                        u32_to_smem_ptr(smem_u32 + 16384u),
                        reinterpret_cast<uint64_t>(desc),
                        v2i32_t{64, 128},
                        v2i32_t{n + 128, k},
                        kSG_16,
                        kSS_256,
                        kSL_256,
                        PREF,
                        HI,
                        HO,
                        0);
  __musa_tme_ld_tile_2d(bar,
                        u32_to_smem_ptr(smem_u32 + 24576u),
                        reinterpret_cast<uint64_t>(desc),
                        v2i32_t{64, 128},
                        v2i32_t{n + 192, k},
                        kSG_16,
                        kSS_256,
                        kSL_256,
                        PREF,
                        HI,
                        HO,
                        0);
}

// TOPO > 0: N-panel serpentine of width TOPO (e.g. 28 for NN)
// TOPO <= 0: M-group serpentine of height G = (TOPO == 0 ? 2 : -TOPO) (G2 for NT)
template <int TOPO>
__device__ __forceinline__ void decode_tile(int idx, int tm_all, int tn_all, int& tm, int& tn) {
  if constexpr (TOPO <= 0) {
    constexpr int G  = (TOPO == 0) ? 2 : (-TOPO);
    int           gs = G * tn_all, gid = idx / gs, fm = gid * G;
    int           rem = tm_all - fm, cg = rem < G ? rem : G, ig = idx - gid * gs;
    int           tr = ig / cg;
    tm               = fm + (ig - tr * cg);
    tn               = (gid & 1) ? (tn_all - 1 - tr) : tr;
  } else {
    int p_tiles = TOPO * tm_all;
    int pid     = idx / p_tiles;
    int fn      = pid * TOPO;
    int rem     = tn_all - fn;
    int w       = rem < TOPO ? rem : TOPO;
    int in_p    = idx - pid * p_tiles;
    int r       = in_p / w;
    int c       = in_p - r * w;
    tm          = (pid & 1) ? (tm_all - 1 - r) : r;
    tn          = fn + c;
  }
}

static inline int encode_2d_fp8_k(MUtensorDescriptor* desc, const void* ptr, int mn, int K) {
  uint64_t gdim[2] = {uint64_t(K), uint64_t(mn)}, gstr[1] = {uint64_t(K)};
  return int(muTensorDescriptorEncode(desc,
                                      MU_TENSOR_DESCRIPTOR_DATA_TYPE_UINT8,
                                      2,
                                      const_cast<void*>(ptr),
                                      gdim,
                                      gstr,
                                      MU_TENSOR_DESCRIPTOR_INTERLEAVE_NONE,
                                      0ULL));
}
static inline int encode_2d_fp8_mn(MUtensorDescriptor* desc, const void* ptr, int K, int N) {
  uint64_t gdim[2] = {uint64_t(N), uint64_t(K)}, gstr[1] = {uint64_t(N)};
  return int(muTensorDescriptorEncode(desc,
                                      MU_TENSOR_DESCRIPTOR_DATA_TYPE_UINT8,
                                      2,
                                      const_cast<void*>(ptr),
                                      gdim,
                                      gstr,
                                      MU_TENSOR_DESCRIPTOR_INTERLEAVE_NONE,
                                      0ULL));
}

// =========================================================================
// FAST-PATH KERNEL: WARP-SHFL-8 ULTRA (N % 256 == 0, BF16, beta == 0, arbitrary M)
// K_ENGINE: 0 = 2XF2_NOILV (k_tiles % 2 == 0), 2 = 4XF4_ILV (k_tiles % 4 == 0)
// =========================================================================
template <bool    B_NN,
          int     TOPO,
          int32_t PREF_A,
          int32_t PREF_B,
          int32_t HA_I,
          int32_t HA_O,
          int32_t HB_I,
          int32_t HB_O,
          int     K_ENGINE,
          bool    CACHE_RV>
__global__ void __launch_bounds__(640, 1) k_fp8_mode_a_shfl8_ultra(const __grid_constant__ MUtensorDescriptor dA,
                                                                   const __grid_constant__ MUtensorDescriptor dB,
                                                                   const float* __restrict__ sA_rm,
                                                                   const float* __restrict__ sB_rm,
                                                                   uint16_t* __restrict__ C,
                                                                   int   M,
                                                                   int   N,
                                                                   int   K,
                                                                   int   tm_all,
                                                                   int   tn_all,
                                                                   int   tot_tiles,
                                                                   float alpha) {
  __musa_async_bar_record(14);
  extern __shared__ __align__(256) uint8_t smem[];
  uint32_t                                 base_ab = smem_to_u32(smem);
  int                                      tid = int(threadIdx.x), warp_id = tid >> 5, squad_id = tid >> 7;
  if (warp_id == 0) {
    __musa_async_init_arrival(1, 2, 0);
    __musa_async_init_arrival(2, 2, 0);
    __musa_async_init_arrival(3, 2, 0);
    __musa_async_init_arrival(4, 16, 0);
    __musa_async_init_arrival(5, 16, 0);
    __musa_async_init_arrival(6, 16, 0);
    __musa_async_init_arrival(7, 4, 0);
    __musa_async_init_arrival(8, 4, 0);
    __musa_async_init_arrival(9, 4, 0);
    __musa_async_init_arrival(10, 4, 0);
  }
  __syncthreads();
  int k_tiles = K >> 7, b = int(blockIdx.x);

  if (squad_id == 4) {
    if (warp_id == 16 || warp_id == 17) {
      int      ps   = 0;
      uint32_t pph  = 1u;
      bool     is_a = (warp_id == 16);
      for (int tile_idx = b; tile_idx < tot_tiles; tile_idx += int(gridDim.x)) {
        int tm, tn;
        decode_tile<TOPO>(tile_idx, tm_all, tn_all, tm, tn);
        int mb = tm * 256, nb = tn * 256;
#pragma unroll 1
        for (int k = 0; k < k_tiles; ++k) {
          uint32_t fb = 1u + uint32_t(ps), eb = 4u + uint32_t(ps), sb = base_ab + uint32_t(ps) * 65536u;
          __musa_async_wait(eb, pph);
          __musa_async_add_trans(fb, 32768u);
          __musa_async_arrive_none_phaseid(fb);
          if (is_a)
            tme_ld_nt<HA_I, HA_O, PREF_A, 1>(fb, sb, &dA, mb, k * 128);
          else if constexpr (!B_NN)
            tme_ld_nt<HB_I, HB_O, PREF_B, 2>(fb, sb + 32768u, &dB, nb, k * 128);
          else
            tme_ld_b_nn<HB_I, HB_O, PREF_B>(fb, sb + 32768u, &dB, nb, k * 128);
          if (++ps == 3) {
            ps = 0;
            pph ^= 1u;
          }
        }
      }
    }
    return;
  }

  constexpr uint32_t kLsB   = B_NN ? 4u : 5u;
  constexpr int32_t  kTnspB = B_NN ? 0 : 1;
  constexpr bool     IS_ILV = (K_ENGINE == 1 || K_ENGINE == 2);
  constexpr bool     IS_F4  = (K_ENGINE == 2 || K_ENGINE == 3);

  int      sm = squad_id >> 1, sn = squad_id & 1;
  int32_t  dA0 = make_sqmma_desc_u32(base_ab + 0u + uint32_t(sm) * 16384u, 5u, 1u);
  int32_t  dB0 = make_sqmma_desc_u32(base_ab + 32768u + uint32_t(sn) * 16384u, kLsB, 1u);
  uint32_t msb = 7u + uint32_t(squad_id), nsb = 7u + uint32_t((squad_id + 1) & 3);
  uint32_t sph = (squad_id == 0) ? 1u : 0u;
  int      cs  = 0;
  uint32_t cph = 0u;

  for (int tile_idx = b; tile_idx < tot_tiles; tile_idx += int(gridDim.x)) {
    int32_t my_offA, offB;
    {
      int t0 = int(threadIdx.x), sq0 = t0 >> 7, ts0 = t0 & 127;
      int lr0 = ts0 >> 3, lc0 = ts0 & 7;
      int tm, tn;
      decode_tile<TOPO>(tile_idx, tm_all, tn_all, tm, tn);
      int my_row = tm * 256 + (sq0 >> 1) * 128 + lr0 + lc0 * 16;
      int n_blks = (N + 127) >> 7, b_blk = (tn * 256 + (sq0 & 1) * 128) >> 7;
      if (b_blk >= n_blks) b_blk = 0;
      my_offA = (my_row < M) ? (my_row * k_tiles) : 0;
      offB    = b_blk * k_tiles;
    }

    float my_sa, sb;
    float my_c1 = 1.f, my_c2 = 1.f, my_c3 = 1.f;
    float rb_c1 = 1.f, rb_c2 = 1.f, rb_c3 = 1.f;
    float my_rv_prev = 1.f;
    float rv_prev[8];
    if constexpr (IS_ILV && CACHE_RV) {
#pragma unroll
      for (int i = 0; i < 8; ++i) rv_prev[i] = 1.f;
    }

    if constexpr (IS_F4) {
      float4 fb4 = *reinterpret_cast<const float4*>(sB_rm + offB);
      sb         = (fb4.x == 0.f) ? 1.f : fb4.x;
      rb_c1      = fb4.y;
      rb_c2      = fb4.z;
      rb_c3      = fb4.w;
      float4 fa4 = *reinterpret_cast<const float4*>(sA_rm + my_offA);
      my_sa      = (fa4.x == 0.f) ? 1.f : fa4.x;
      my_c1      = fa4.y;
      my_c2      = fa4.z;
      my_c3      = fa4.w;
    } else {
      float2 fb01 = *reinterpret_cast<const float2*>(sB_rm + offB);
      sb          = (fb01.x == 0.f) ? 1.f : fb01.x;
      rb_c1       = fb01.y;
      float2 fa01 = *reinterpret_cast<const float2*>(sA_rm + my_offA);
      my_sa       = (fa01.x == 0.f) ? 1.f : fa01.x;
      my_c1       = fa01.y;
    }

    int32_t acc_lo[64], acc_hi[64];
#pragma unroll
    for (int i = 0; i < 64; ++i) {
      acc_lo[i] = 0;
      acc_hi[i] = 0;
    }

    auto exec_step = [&](int src_slot, int kn) __attribute__((always_inline)) {
      int      st = cs;
      uint32_t ph = cph;
      if (++cs == 3) {
        cs = 0;
        cph ^= 1u;
      }
      uint32_t fb = 1u + uint32_t(st), eb = 4u + uint32_t(st);
      int32_t  dAs = dA0 + (st << 16), dBlo = dB0 + (st << 16), dBhi = dBlo + 8192;
      __musa_async_wait(fb, ph);
      __musa_async_wait(msb, sph);
      sph ^= 1u;

      if constexpr (IS_ILV) {
        __musa_sqmma_m128n64_mma(acc_lo, &dAs, &dBlo, acc_lo, 0, kTnspB, 0, 0, 1, 0, 128, kTCE_E4M3E4M3);
        __musa_tce_commit_group();
        if constexpr (CACHE_RV) {
#pragma unroll
          for (int m16 = 0; m16 < 8; ++m16) {
            float rv = rv_prev[m16];
#pragma unroll
            for (int g = 0; g < 8; ++g) acc_hi[m16 * 8 + g] = __float_as_int(__int_as_float(acc_hi[m16 * 8 + g]) * rv);
          }
        } else {
#pragma unroll
          for (int m16 = 0; m16 < 8; ++m16) {
            float rv = shfl_idx8_f32(my_rv_prev, m16);
#pragma unroll
            for (int g = 0; g < 8; ++g) acc_hi[m16 * 8 + g] = __float_as_int(__int_as_float(acc_hi[m16 * 8 + g]) * rv);
          }
        }
        __musa_sqmma_m128n64_mma(acc_hi, &dAs, &dBhi, acc_hi, 0, kTnspB, 0, 0, 1, 0, 128, kTCE_E4M3E4M3);
        __musa_tce_commit_group();
        __musa_async_arrive_none_phaseid(nsb);

        float rb, raw_a;
        if constexpr (IS_F4) {
          if (src_slot == 0) {
            float4 fb4 = *reinterpret_cast<const float4*>(sB_rm + offB + kn);
            rb         = fb4.x;
            rb_c1      = fb4.y;
            rb_c2      = fb4.z;
            rb_c3      = fb4.w;
            float4 fa4 = *reinterpret_cast<const float4*>(sA_rm + my_offA + kn);
            raw_a      = fa4.x;
            my_c1      = fa4.y;
            my_c2      = fa4.z;
            my_c3      = fa4.w;
          } else if (src_slot == 1) {
            rb    = rb_c1;
            raw_a = my_c1;
          } else if (src_slot == 2) {
            rb    = rb_c2;
            raw_a = my_c2;
          } else {
            rb    = rb_c3;
            raw_a = my_c3;
          }
        } else {
          if (src_slot == 0) {
            float2 fb2 = *reinterpret_cast<const float2*>(sB_rm + offB + kn);
            rb         = fb2.x;
            rb_c1      = fb2.y;
            float2 fa2 = *reinterpret_cast<const float2*>(sA_rm + my_offA + kn);
            raw_a      = fa2.x;
            my_c1      = fa2.y;
          } else {
            rb    = rb_c1;
            raw_a = my_c1;
          }
        }

        __musa_tce_wait_group(1);
        float sb_n = (rb == 0.f) ? sb : rb;
        float ca   = (raw_a == 0.f) ? my_sa : raw_a;
        my_rv_prev = (my_sa * sb) * __frcp_rn(ca * sb_n);
        sb         = sb_n;
        my_sa      = ca;

#pragma unroll
        for (int m16 = 0; m16 < 8; ++m16) {
          float rv = shfl_idx8_f32(my_rv_prev, m16);
          if constexpr (CACHE_RV) rv_prev[m16] = rv;
#pragma unroll
          for (int g = 0; g < 8; ++g) acc_lo[m16 * 8 + g] = __float_as_int(__int_as_float(acc_lo[m16 * 8 + g]) * rv);
        }
        __musa_tce_wait_group(0);
        __musa_sqmma_wait();
        __musa_async_arrive_none_phaseid(eb);
      } else {
        __musa_sqmma_m128n64_mma(acc_lo, &dAs, &dBlo, acc_lo, 0, kTnspB, 0, 0, 1, 0, 128, kTCE_E4M3E4M3);
        __musa_tce_commit_group();
        __musa_sqmma_m128n64_mma(acc_hi, &dAs, &dBhi, acc_hi, 0, kTnspB, 0, 0, 1, 0, 128, kTCE_E4M3E4M3);
        __musa_tce_commit_group();
        __musa_async_arrive_none_phaseid(nsb);

        float rb, raw_a;
        if constexpr (IS_F4) {
          if (src_slot == 0) {
            float4 fb4 = *reinterpret_cast<const float4*>(sB_rm + offB + kn);
            rb         = fb4.x;
            rb_c1      = fb4.y;
            rb_c2      = fb4.z;
            rb_c3      = fb4.w;
            float4 fa4 = *reinterpret_cast<const float4*>(sA_rm + my_offA + kn);
            raw_a      = fa4.x;
            my_c1      = fa4.y;
            my_c2      = fa4.z;
            my_c3      = fa4.w;
          } else if (src_slot == 1) {
            rb    = rb_c1;
            raw_a = my_c1;
          } else if (src_slot == 2) {
            rb    = rb_c2;
            raw_a = my_c2;
          } else {
            rb    = rb_c3;
            raw_a = my_c3;
          }
        } else {
          if (src_slot == 0) {
            float2 fb2 = *reinterpret_cast<const float2*>(sB_rm + offB + kn);
            rb         = fb2.x;
            rb_c1      = fb2.y;
            float2 fa2 = *reinterpret_cast<const float2*>(sA_rm + my_offA + kn);
            raw_a      = fa2.x;
            my_c1      = fa2.y;
          } else {
            rb    = rb_c1;
            raw_a = my_c1;
          }
        }

        __musa_tce_wait_group(1);
        float sb_n  = (rb == 0.f) ? sb : rb;
        float ca    = (raw_a == 0.f) ? my_sa : raw_a;
        float my_rv = (my_sa * sb) * __frcp_rn(ca * sb_n);
        sb          = sb_n;
        my_sa       = ca;

        float rvc[8];
#pragma unroll
        for (int m16 = 0; m16 < 8; ++m16) {
          float rv = shfl_idx8_f32(my_rv, m16);
          if constexpr (CACHE_RV) rvc[m16] = rv;
#pragma unroll
          for (int g = 0; g < 8; ++g) acc_lo[m16 * 8 + g] = __float_as_int(__int_as_float(acc_lo[m16 * 8 + g]) * rv);
        }
        __musa_tce_wait_group(0);
        __musa_sqmma_wait();
        __musa_async_arrive_none_phaseid(eb);
        asm volatile("" ::: "memory");
#pragma unroll
        for (int m16 = 0; m16 < 8; ++m16) {
          float rv = CACHE_RV ? rvc[m16] : shfl_idx8_f32(my_rv, m16);
#pragma unroll
          for (int g = 0; g < 8; ++g) acc_hi[m16 * 8 + g] = __float_as_int(__int_as_float(acc_hi[m16 * 8 + g]) * rv);
        }
      }
    };

    if constexpr (IS_F4) {
      exec_step(1, 0);
      exec_step(2, 0);
      exec_step(3, 0);
#pragma unroll 1
      for (int k = 3; k + 4 < k_tiles; k += 4) {
        exec_step(0, k + 1);
        exec_step(1, 0);
        exec_step(2, 0);
        exec_step(3, 0);
      }
    } else {
      exec_step(1, 0);
#pragma unroll 1
      for (int k = 1; k + 2 < k_tiles; k += 2) {
        exec_step(0, k + 1);
        exec_step(1, 0);
      }
    }

    // Last K-tile (SKIP_LAST)
    {
      int      s  = cs;
      uint32_t ph = cph;
      if (++cs == 3) {
        cs = 0;
        cph ^= 1u;
      }
      uint32_t fb = 1u + uint32_t(s), eb = 4u + uint32_t(s);
      int32_t  dAs = dA0 + (s << 16), dBlo = dB0 + (s << 16), dBhi = dBlo + 8192;
      __musa_async_wait(fb, ph);
      __musa_async_wait(msb, sph);
      sph ^= 1u;
      if constexpr (IS_ILV) {
        __musa_sqmma_m128n64_mma(acc_lo, &dAs, &dBlo, acc_lo, 0, kTnspB, 0, 0, 1, 0, 128, kTCE_E4M3E4M3);
        __musa_tce_commit_group();
        if constexpr (CACHE_RV) {
#pragma unroll
          for (int m16 = 0; m16 < 8; ++m16) {
            float rv = rv_prev[m16];
#pragma unroll
            for (int g = 0; g < 8; ++g) acc_hi[m16 * 8 + g] = __float_as_int(__int_as_float(acc_hi[m16 * 8 + g]) * rv);
          }
        } else {
#pragma unroll
          for (int m16 = 0; m16 < 8; ++m16) {
            float rv = shfl_idx8_f32(my_rv_prev, m16);
#pragma unroll
            for (int g = 0; g < 8; ++g) acc_hi[m16 * 8 + g] = __float_as_int(__int_as_float(acc_hi[m16 * 8 + g]) * rv);
          }
        }
        __musa_sqmma_m128n64_mma(acc_hi, &dAs, &dBhi, acc_hi, 0, kTnspB, 0, 0, 1, 0, 128, kTCE_E4M3E4M3);
        __musa_tce_commit_group();
        __musa_async_arrive_none_phaseid(nsb);
        __musa_tce_wait_group(0);
        __musa_sqmma_wait();
        __musa_async_arrive_none_phaseid(eb);
      } else {
        __musa_sqmma_m128n64_mma(acc_lo, &dAs, &dBlo, acc_lo, 0, kTnspB, 0, 0, 1, 0, 128, kTCE_E4M3E4M3);
        __musa_sqmma_m128n64_mma(acc_hi, &dAs, &dBhi, acc_hi, 0, kTnspB, 0, 0, 1, 0, 128, kTCE_E4M3E4M3);
        __musa_async_arrive_none_phaseid(nsb);
        __musa_sqmma_wait();
        __musa_async_arrive_none_phaseid(eb);
      }
    }

    // ROT16 + SWPX Coalesced BF16 STWT Epilogue
    int tm_e, tn_e;
    decode_tile<TOPO>(tile_idx, tm_all, tn_all, tm_e, tn_e);
    int       te = int(threadIdx.x), sqe = te >> 7, tse = te & 127;
    int       lre = tse >> 3, lce = tse & 7;
    int       gr_e    = tm_e * 256 + (sqe >> 1) * 128 + lre;
    int       sn_base = tn_e * 256 + (sqe & 1) * 128;
    uint32_t* row32 =
        reinterpret_cast<uint32_t*>(C + int64_t(gr_e) * int64_t(N) + sn_base) + ((lce & 1) * 4) + (lce >> 1);
    int64_t  step16_32 = int64_t(8) * int64_t(N);
    float    sb_a      = sb * alpha;
    uint32_t mask_me   = (lce & 1) ? 0xFFFF0000u : 0x0000FFFFu;
    uint32_t mask_rot  = ~mask_me;

    auto emit32_row = [&](int m16, uint32_t* rp, bool do_st) __attribute__((always_inline)) {
      float    sf = shfl_idx8_f32(my_sa, m16) * sb_a;
      uint64_t p0 = f32x4_mul_to_bf16x4_u64(
          sf, acc_lo[m16 * 8 + 0], acc_lo[m16 * 8 + 1], acc_lo[m16 * 8 + 2], acc_lo[m16 * 8 + 3]);
      uint64_t p1 = f32x4_mul_to_bf16x4_u64(
          sf, acc_lo[m16 * 8 + 4], acc_lo[m16 * 8 + 5], acc_lo[m16 * 8 + 6], acc_lo[m16 * 8 + 7]);
      uint64_t q0 = f32x4_mul_to_bf16x4_u64(
          sf, acc_hi[m16 * 8 + 0], acc_hi[m16 * 8 + 1], acc_hi[m16 * 8 + 2], acc_hi[m16 * 8 + 3]);
      uint64_t q1 = f32x4_mul_to_bf16x4_u64(
          sf, acc_hi[m16 * 8 + 4], acc_hi[m16 * 8 + 5], acc_hi[m16 * 8 + 6], acc_hi[m16 * 8 + 7]);
      uint32_t w0 = pack_swpx_rot16(uint32_t(p0), mask_me, mask_rot);
      uint32_t w1 = pack_swpx_rot16(uint32_t(p0 >> 32), mask_me, mask_rot);
      uint32_t w2 = pack_swpx_rot16(uint32_t(p1), mask_me, mask_rot);
      uint32_t w3 = pack_swpx_rot16(uint32_t(p1 >> 32), mask_me, mask_rot);
      uint32_t w4 = pack_swpx_rot16(uint32_t(q0), mask_me, mask_rot);
      uint32_t w5 = pack_swpx_rot16(uint32_t(q0 >> 32), mask_me, mask_rot);
      uint32_t w6 = pack_swpx_rot16(uint32_t(q1), mask_me, mask_rot);
      uint32_t w7 = pack_swpx_rot16(uint32_t(q1 >> 32), mask_me, mask_rot);
      if (do_st) {
        __musa_stwt_i32(w0, rp + 0);
        __musa_stwt_i32(w1, rp + 8);
        __musa_stwt_i32(w2, rp + 16);
        __musa_stwt_i32(w3, rp + 24);
        __musa_stwt_i32(w4, rp + 32);
        __musa_stwt_i32(w5, rp + 40);
        __musa_stwt_i32(w6, rp + 48);
        __musa_stwt_i32(w7, rp + 56);
      }
    };
    if (tm_e * 256 + 256 <= M) {
#pragma unroll
      for (int m16 = 0; m16 < 8; ++m16) {
        emit32_row(m16, row32, true);
        row32 += step16_32;
      }
    } else {
#pragma unroll
      for (int m16 = 0; m16 < 8; ++m16) {
        emit32_row(m16, row32, (gr_e + m16 * 16) < M);
        row32 += step16_32;
      }
    }
  }
}

// =========================================================================
// GENERAL FALLBACK KERNEL: WARP-SHFL-8 (strict 0 B spill!)
// Handles arbitrary M, arbitrary N (incl. N%256!=0), arbitrary K (incl. K=128 & odd K/128),
// beta != 0, and BF16 or FP32 outputs.
// =========================================================================
template <bool B_NN, bool OUT_FP32>
__global__ void __launch_bounds__(640, 1) k_fp8_mode_a_shfl8_general(const __grid_constant__ MUtensorDescriptor dA,
                                                                     const __grid_constant__ MUtensorDescriptor dB,
                                                                     const float* __restrict__ sA_rm,
                                                                     const float* __restrict__ sB_rm,
                                                                     void* __restrict__ C_void,
                                                                     int   M,
                                                                     int   N,
                                                                     int   K,
                                                                     int   tm_all,
                                                                     int   tn_all,
                                                                     int   tot_tiles,
                                                                     float alpha,
                                                                     float beta) {
  __musa_async_bar_record(14);
  extern __shared__ __align__(256) uint8_t smem[];
  uint32_t                                 base_ab = smem_to_u32(smem);
  int                                      tid = int(threadIdx.x), warp_id = tid >> 5, squad_id = tid >> 7;
  if (warp_id == 0) {
    __musa_async_init_arrival(1, 2, 0);
    __musa_async_init_arrival(2, 2, 0);
    __musa_async_init_arrival(3, 2, 0);
    __musa_async_init_arrival(4, 16, 0);
    __musa_async_init_arrival(5, 16, 0);
    __musa_async_init_arrival(6, 16, 0);
    __musa_async_init_arrival(7, 4, 0);
    __musa_async_init_arrival(8, 4, 0);
    __musa_async_init_arrival(9, 4, 0);
    __musa_async_init_arrival(10, 4, 0);
  }
  __syncthreads();
  int k_tiles = K >> 7, b = int(blockIdx.x);

  constexpr int TOPO = B_NN ? 28 : 0;
  if (squad_id == 4) {
    if (warp_id == 16 || warp_id == 17) {
      int      ps   = 0;
      uint32_t pph  = 1u;
      bool     is_a = (warp_id == 16);
      for (int tile_idx = b; tile_idx < tot_tiles; tile_idx += int(gridDim.x)) {
        int tm, tn;
        decode_tile<TOPO>(tile_idx, tm_all, tn_all, tm, tn);
        int mb = tm * 256, nb = tn * 256;
#pragma unroll 1
        for (int k = 0; k < k_tiles; ++k) {
          uint32_t fb = 1u + uint32_t(ps), eb = 4u + uint32_t(ps), sb = base_ab + uint32_t(ps) * 65536u;
          __musa_async_wait(eb, pph);
          __musa_async_add_trans(fb, 32768u);
          __musa_async_arrive_none_phaseid(fb);
          if (is_a)
            tme_ld_nt<1, 1, 64, 1>(fb, sb, &dA, mb, k * 128);
          else if constexpr (!B_NN)
            tme_ld_nt<2, 3, 64, 2>(fb, sb + 32768u, &dB, nb, k * 128);
          else
            tme_ld_b_nn<2, 3, 64>(fb, sb + 32768u, &dB, nb, k * 128);
          if (++ps == 3) {
            ps = 0;
            pph ^= 1u;
          }
        }
      }
    }
    return;
  }

  constexpr uint32_t kLsB   = B_NN ? 4u : 5u;
  constexpr int32_t  kTnspB = B_NN ? 0 : 1;
  int                sm = squad_id >> 1, sn = squad_id & 1;
  int32_t            dA0 = make_sqmma_desc_u32(base_ab + 0u + uint32_t(sm) * 16384u, 5u, 1u);
  int32_t            dB0 = make_sqmma_desc_u32(base_ab + 32768u + uint32_t(sn) * 16384u, kLsB, 1u);
  uint32_t           msb = 7u + uint32_t(squad_id), nsb = 7u + uint32_t((squad_id + 1) & 3);
  uint32_t           sph = (squad_id == 0) ? 1u : 0u;
  int                cs  = 0;
  uint32_t           cph = 0u;

  for (int tile_idx = b; tile_idx < tot_tiles; tile_idx += int(gridDim.x)) {
    int32_t my_offA, offB;
    {
      int t0 = int(threadIdx.x), sq0 = t0 >> 7, ts0 = t0 & 127;
      int lr0 = ts0 >> 3, lc0 = ts0 & 7;
      int tm, tn;
      decode_tile<TOPO>(tile_idx, tm_all, tn_all, tm, tn);
      int my_row = tm * 256 + (sq0 >> 1) * 128 + lr0 + lc0 * 16;
      int n_blks = (N + 127) >> 7, b_blk = (tn * 256 + (sq0 & 1) * 128) >> 7;
      if (b_blk >= n_blks) b_blk = 0;
      my_offA = (my_row < M) ? (my_row * k_tiles) : 0;
      offB    = b_blk * k_tiles;
    }

    float b0 = sB_rm[offB], a0 = sA_rm[my_offA];
    float sb    = (b0 == 0.f) ? 1.f : b0;
    float my_sa = (a0 == 0.f) ? 1.f : a0;

    int32_t acc_lo[64], acc_hi[64];
#pragma unroll
    for (int i = 0; i < 64; ++i) {
      acc_lo[i] = 0;
      acc_hi[i] = 0;
    }

#pragma unroll 1
    for (int k = 0; k < k_tiles; ++k) {
      int      st = cs;
      uint32_t ph = cph;
      if (++cs == 3) {
        cs = 0;
        cph ^= 1u;
      }
      uint32_t fb = 1u + uint32_t(st), eb = 4u + uint32_t(st);
      int32_t  dAs = dA0 + (st << 16), dBlo = dB0 + (st << 16), dBhi = dBlo + 8192;
      __musa_async_wait(fb, ph);
      __musa_async_wait(msb, sph);
      sph ^= 1u;
      __musa_sqmma_m128n64_mma(acc_lo, &dAs, &dBlo, acc_lo, 0, kTnspB, 0, 0, 1, 0, 128, kTCE_E4M3E4M3);
      __musa_sqmma_m128n64_mma(acc_hi, &dAs, &dBhi, acc_hi, 0, kTnspB, 0, 0, 1, 0, 128, kTCE_E4M3E4M3);
      __musa_async_arrive_none_phaseid(nsb);
      __musa_sqmma_wait();
      __musa_async_arrive_none_phaseid(eb);

      if (k + 1 < k_tiles) {
        float rb    = sB_rm[offB + k + 1];
        float raw_a = sA_rm[my_offA + k + 1];
        float sb_n  = (rb == 0.f) ? sb : rb;
        float ca    = (raw_a == 0.f) ? my_sa : raw_a;
        float my_rv = (my_sa * sb) * __frcp_rn(ca * sb_n);
        sb          = sb_n;
        my_sa       = ca;
#pragma unroll
        for (int m16 = 0; m16 < 8; ++m16) {
          float rv = shfl_idx8_f32(my_rv, m16);
#pragma unroll
          for (int g = 0; g < 8; ++g) {
            acc_lo[m16 * 8 + g] = __float_as_int(__int_as_float(acc_lo[m16 * 8 + g]) * rv);
            acc_hi[m16 * 8 + g] = __float_as_int(__int_as_float(acc_hi[m16 * 8 + g]) * rv);
          }
        }
      }
    }

    int tm_e, tn_e;
    decode_tile<TOPO>(tile_idx, tm_all, tn_all, tm_e, tn_e);
    int     te = int(threadIdx.x), sqe = te >> 7, tse = te & 127;
    int     lre = tse >> 3, lce = tse & 7;
    int     gr_e    = tm_e * 256 + (sqe >> 1) * 128 + lre;
    int     sn_base = tn_e * 256 + (sqe & 1) * 128;
    float   sb_a    = sb * alpha;
    int64_t step16  = int64_t(16) * int64_t(N);

    if constexpr (OUT_FP32) {
      float* row_ptr = reinterpret_cast<float*>(C_void) + int64_t(gr_e) * int64_t(N) + sn_base + lce;
#pragma unroll
      for (int m16 = 0; m16 < 8; ++m16) {
        // Uniform SHFL across all 8 lanes before row guard!
        float sf = shfl_idx8_f32(my_sa, m16) * sb_a;
        if (gr_e + m16 * 16 < M) {
#pragma unroll
          for (int c = 0; c < 8; ++c) {
            if (sn_base + lce + c * 8 < N) {
              float v        = __int_as_float(acc_lo[m16 * 8 + c]) * sf + (beta != 0.f ? beta * row_ptr[c * 8] : 0.f);
              row_ptr[c * 8] = v;
            }
            if (sn_base + lce + 64 + c * 8 < N) {
              float v = __int_as_float(acc_hi[m16 * 8 + c]) * sf + (beta != 0.f ? beta * row_ptr[64 + c * 8] : 0.f);
              row_ptr[64 + c * 8] = v;
            }
          }
        }
        row_ptr += step16;
      }
    } else {
      uint16_t* row_ptr = reinterpret_cast<uint16_t*>(C_void) + int64_t(gr_e) * int64_t(N) + sn_base + lce;
      bool      full_n  = (sn_base + 128 <= N);
#pragma unroll
      for (int m16 = 0; m16 < 8; ++m16) {
        // Uniform SHFL across all 8 lanes before row guard!
        float sf = shfl_idx8_f32(my_sa, m16) * sb_a;
        if (gr_e + m16 * 16 < M) {
          if (full_n && beta == 0.f) {
#pragma unroll
            for (int g = 0; g < 8; g += 4) {
              uint64_t p0 = f32x4_mul_to_bf16x4_u64(
                  sf, acc_lo[m16 * 8 + g], acc_lo[m16 * 8 + g + 1], acc_lo[m16 * 8 + g + 2], acc_lo[m16 * 8 + g + 3]);
              row_ptr[(g + 0) * 8] = uint16_t(p0);
              row_ptr[(g + 1) * 8] = uint16_t(p0 >> 16);
              row_ptr[(g + 2) * 8] = uint16_t(p0 >> 32);
              row_ptr[(g + 3) * 8] = uint16_t(p0 >> 48);
              uint64_t p1          = f32x4_mul_to_bf16x4_u64(
                  sf, acc_hi[m16 * 8 + g], acc_hi[m16 * 8 + g + 1], acc_hi[m16 * 8 + g + 2], acc_hi[m16 * 8 + g + 3]);
              row_ptr[64 + (g + 0) * 8] = uint16_t(p1);
              row_ptr[64 + (g + 1) * 8] = uint16_t(p1 >> 16);
              row_ptr[64 + (g + 2) * 8] = uint16_t(p1 >> 32);
              row_ptr[64 + (g + 3) * 8] = uint16_t(p1 >> 48);
            }
          } else {
#pragma unroll
            for (int c = 0; c < 8; ++c) {
              if (sn_base + lce + c * 8 < N) {
                float v = __int_as_float(acc_lo[m16 * 8 + c]) * sf +
                          (beta != 0.f ? beta * bf16_u16_to_f32(row_ptr[c * 8]) : 0.f);
                row_ptr[c * 8] = f32_to_bf16_u16(v);
              }
              if (sn_base + lce + 64 + c * 8 < N) {
                float v = __int_as_float(acc_hi[m16 * 8 + c]) * sf +
                          (beta != 0.f ? beta * bf16_u16_to_f32(row_ptr[64 + c * 8]) : 0.f);
                row_ptr[64 + c * 8] = f32_to_bf16_u16(v);
              }
            }
          }
        }
        row_ptr += step16;
      }
    }
  }
}

}  // namespace fp8_mode_a

extern "C" int run_fp8_mode_a(int         mode,
                              const void* A,
                              const void* B,
                              const void* sA_rm,
                              const void* sB_rm,
                              void*       C,
                              int         M,
                              int         N,
                              int         K,
                              float       alpha,
                              float       beta,
                              void*       stream_ptr) {
  if (M <= 0 || N <= 0 || K <= 0 || (K & 127) != 0) return -1;
  musaStream_t       st = reinterpret_cast<musaStream_t>(stream_ptr);
  MUtensorDescriptor dA, dB;
  if (fp8_mode_a::encode_2d_fp8_k(&dA, A, M, K) != 0) return -2;
  bool is_nn = (mode == 4 || mode == 5 || mode == 6 || mode == 8);
  int  rc_b  = is_nn ? fp8_mode_a::encode_2d_fp8_mn(&dB, B, K, N) : fp8_mode_a::encode_2d_fp8_k(&dB, B, N, K);
  if (rc_b != 0) return -3;
  int  tm = (M + 255) >> 8, tn = (N + 255) >> 8, tot = tm * tn, g = (tot < 60 ? tot : 60);
  int  k_tiles = K >> 7;
  bool align16 = (((uintptr_t)sA_rm & 15u) == 0u) && (((uintptr_t)sB_rm & 15u) == 0u);
  bool align8  = (((uintptr_t)sA_rm & 7u) == 0u) && (((uintptr_t)sB_rm & 7u) == 0u);
  bool fast_n  = ((N & 255) == 0) && (beta == 0.f);
  bool can_f4  = fast_n && align16 && ((k_tiles & 3) == 0) && (k_tiles >= 4);
  bool can_f2  = fast_n && align8 && ((k_tiles & 1) == 0) && (k_tiles >= 2);

  auto L_fast = [&](auto* fn) {
    musaFuncSetAttribute(fn, musaFuncAttributeMaxDynamicSharedMemorySize, 196608);
    musaFuncSetAttribute(fn, musaFuncAttributePreferredSharedMemoryCarveout, 100);
    (void)musaGetLastError();
    fn<<<g, 640, 196608, st>>>(
        dA, dB, (const float*)sA_rm, (const float*)sB_rm, (uint16_t*)C, M, N, K, tm, tn, tot, alpha);
  };
  auto L_gen = [&](auto* fn) {
    musaFuncSetAttribute(fn, musaFuncAttributeMaxDynamicSharedMemorySize, 196608);
    musaFuncSetAttribute(fn, musaFuncAttributePreferredSharedMemoryCarveout, 100);
    (void)musaGetLastError();
    fn<<<g, 640, 196608, st>>>(dA, dB, (const float*)sA_rm, (const float*)sB_rm, C, M, N, K, tm, tn, tot, alpha, beta);
  };

  switch (mode) {
    case 0:
    case 1:
    case 7:
      if (can_f4)
        L_fast(fp8_mode_a::k_fp8_mode_a_shfl8_ultra<false, 0, 64, 64, 1, 1, 2, 3, 2, true>);
      else if (can_f2)
        L_fast(fp8_mode_a::k_fp8_mode_a_shfl8_ultra<false, 0, 64, 64, 1, 1, 2, 3, 0, true>);
      else
        L_gen(fp8_mode_a::k_fp8_mode_a_shfl8_general<false, false>);
      break;
    case 2:
      L_gen(fp8_mode_a::k_fp8_mode_a_shfl8_general<false, false>);
      break;
    case 3:
      L_gen(fp8_mode_a::k_fp8_mode_a_shfl8_general<false, true>);
      break;
    case 4:
    case 8:
      if (can_f4)
        L_fast(fp8_mode_a::k_fp8_mode_a_shfl8_ultra<true, 28, 64, 64, 1, 1, 2, 3, 2, true>);
      else if (can_f2)
        L_fast(fp8_mode_a::k_fp8_mode_a_shfl8_ultra<true, 28, 64, 64, 1, 1, 2, 3, 0, true>);
      else
        L_gen(fp8_mode_a::k_fp8_mode_a_shfl8_general<true, false>);
      break;
    case 5:
      L_gen(fp8_mode_a::k_fp8_mode_a_shfl8_general<true, false>);
      break;
    case 6:
      L_gen(fp8_mode_a::k_fp8_mode_a_shfl8_general<true, true>);
      break;
    default:
      return -4;
  }
  musaError_t err = musaGetLastError();
  return err == musaSuccess ? 0 : int(err);
}
