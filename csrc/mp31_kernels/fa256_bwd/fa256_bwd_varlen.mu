// =============================================================================
// Production Packed Varlen FA256 BWD for MTT S5000 (MP31)
// Inputs: Q, O, dO, dQ [total_q, H_q, 256]; K, V, dK, dV [total_k, H_kv, 256]
//         cu_seqlens_q [B+1] int32, cu_seqlens_k [B+1] int32
//         softmax_lse with arbitrary (lse_stride_h, lse_stride_s)
// Supports BOTH:
//   1. High-MFU 1-kernel A3 (packed 2xBF16/FP16 atomic OR exact FP32 atomic)
//   2. 100% Bit-Exact Deterministic 2-kernel (split_dkdv + split_dq, ZERO atomics)
// =============================================================================

#include "fa256_bwd_common.muh"

namespace fa256_prod_varlen {

using namespace mute;
using namespace fa256_mp31;

template <class Element>
struct VarlenSel;

template <>
struct VarlenSel<mutlass::bfloat16_t> {
  using Op_S_dP        = MP31_32x128x64_F32BF16BF16_SS<TCE::Major::K, TCE::Major::K>;
  using Op_dV_dK       = MP31_128x64x64_F32BF16BF16_SS<TCE::Major::MN, TCE::Major::MN>;
  using Op_dQ_A3       = MP31_64x64x64_F32BF16BF16_SS<TCE::Major::K, TCE::Major::MN>;
  using Op_64x64x64_KK = MP31_64x64x64_F32BF16BF16_SS<TCE::Major::K, TCE::Major::K>;
  using Op_128x128_KM  = MP31_128x128x64_F32BF16BF16_SS<TCE::Major::K, TCE::Major::MN>;
};

template <>
struct VarlenSel<mutlass::half_t> {
  using Op_S_dP        = MP31_32x128x64_F32F16F16_SS<TCE::Major::K, TCE::Major::K>;
  using Op_dV_dK       = MP31_128x64x64_F32F16F16_SS<TCE::Major::MN, TCE::Major::MN>;
  using Op_dQ_A3       = MP31_64x64x64_F32F16F16_SS<TCE::Major::K, TCE::Major::MN>;
  using Op_64x64x64_KK = MP31_64x64x64_F32F16F16_SS<TCE::Major::K, TCE::Major::K>;
  using Op_128x128_KM  = MP31_128x128x64_F32F16F16_SS<TCE::Major::K, TCE::Major::MN>;
};

using Tme3D_B16 = mute::MP31_TME_LOAD_3D<mute::TME::SmemSwizzleGranularity::B16,
                                         mute::TME::SmemSwizzleStride::B256,
                                         mute::TME::SmemSwizzleLine::B256,
                                         mute::TME::CacheHint::CACHE_NORMAL,
                                         mute::TME::CacheHint::CACHE_PERSIST,
                                         mute::PrefetchSize::B64>;

using Tme3D_B32 = mute::MP31_TME_LOAD_3D<mute::TME::SmemSwizzleGranularity::B32,
                                         mute::TME::SmemSwizzleStride::B256,
                                         mute::TME::SmemSwizzleLine::B256,
                                         mute::TME::CacheHint::CACHE_NORMAL,
                                         mute::TME::CacheHint::CACHE_PERSIST,
                                         mute::PrefetchSize::B64>;

MUTLASS_DEVICE float4 mask_le_lim4_s8(float4 v, int32_t k_base, int32_t lim) {
  v.x = (k_base + 0 <= lim) ? v.x : -1e30f;
  v.y = (k_base + 8 <= lim) ? v.y : -1e30f;
  v.z = (k_base + 16 <= lim) ? v.z : -1e30f;
  v.w = (k_base + 24 <= lim) ? v.w : -1e30f;
  return v;
}

template <class Element,
          bool UsePackedAtomic,
          bool IsAligned,
          int  HalfIdx,
          int  RStart = 0,
          int  REnd   = 4,
          class DqMnTensor>
MUTLASS_DEVICE void flush_dq_half_acc_varlen(DqMnTensor const& dq_mn,
                                             float* __restrict__ ptr_dq_acc,
                                             int64_t bh_row,
                                             int32_t q_tok0,
                                             int32_t S_q_b,
                                             int32_t r_in16,
                                             int32_t k_lane,
                                             int32_t ws_in_grp) {
  if constexpr (UsePackedAtomic) {
    uint32_t* const base = reinterpret_cast<uint32_t*>(ptr_dq_acc) + HalfIdx * 64 + ws_in_grp * 32 + k_lane;
    MUTLASS_PRAGMA_UNROLL
    for (int r = RStart; r < REnd; ++r) {
      int32_t const qt = q_tok0 + r_in16 + r * 16;
      if (IsAligned || qt < S_q_b) {
        uint32_t* const p = base + (bh_row + qt) * 128;
        MUTLASS_PRAGMA_UNROLL
        for (int m = 0; m < 4; ++m) {
          atomic_add_packed_pair<Element>(p + m * 8, dq_mn(r, 2 * m + 0), dq_mn(r, 2 * m + 1));
        }
      }
    }
  } else {
    float* const base = ptr_dq_acc + HalfIdx * 128 + ws_in_grp * 64 + k_lane;
    MUTLASS_PRAGMA_UNROLL
    for (int r = RStart; r < REnd; ++r) {
      int32_t const qt = q_tok0 + r_in16 + r * 16;
      if (IsAligned || qt < S_q_b) {
        float* const p = base + (bh_row + qt) * 256;
        MUTLASS_PRAGMA_UNROLL
        for (int c = 0; c < 8; ++c) {
          atomicAdd(p + c * 8, dq_mn(r, c));
        }
      }
    }
  }
}

// =============================================================================
// 1. High-MFU Varlen 1-Kernel A3 (packed atomic OR exact FP32 atomic)
// =============================================================================
template <class Element>
struct VarlenA3Params {
  MUtensorDescriptor desc_q;
  MUtensorDescriptor desc_do;
  MUtensorDescriptor desc_k;

  Element const* ptr_k;
  Element const* ptr_v;
  float const*   ptr_lse_log2;
  float const*   ptr_delta_s;
  Element*       ptr_dk;
  Element*       ptr_dv;
  float*         ptr_dq_acc;

  int32_t const* cu_seqlens_q;
  int32_t const* cu_seqlens_k;

  int32_t B, H_q, H_kv, gqa_ratio;
  int32_t total_q, total_k;
  int32_t N_kv_max;
  int32_t head_grp;
  int32_t k_chunk;
  float   softmax_scale;
  float   softmax_scale_log2;
};

template <class Element, bool IsCausal, bool IsAligned, bool UsePackedAtomic>
__global__ __launch_bounds__(512, 1) void fa256_bwd_varlen_a3_kernel(
    __grid_constant__ VarlenA3Params<Element> const params) {
  mutlass::arch::allocate_async_barriers(30);

  using Sel                         = VarlenSel<Element>;
  using TiledMma_S_dP               = decltype(make_tiled_mma(typename Sel::Op_S_dP{}, Layout<Shape<_1, _1, _1>>{}));
  using TiledMma_dV_dK              = decltype(make_tiled_mma(typename Sel::Op_dV_dK{}, Layout<Shape<_1, _1, _1>>{}));
  using TiledMma_dQ                 = decltype(make_tiled_mma(typename Sel::Op_dQ_A3{}, Layout<Shape<_1, _1, _1>>{}));
  using SG                          = MP31::SQMMA::SwizzleGranularityType;
  using LS                          = MP31::SQMMA::LeadingStrideType;
  constexpr uint32_t kHalfTileBytes = 64u * 128u * sizeof(Element);

  struct alignas(4096) SharedStorage {
    mute::array_aligned<Element, 128 * 128, 4096> smem_kt_0;
    mute::array_aligned<Element, 128 * 128, 4096> smem_kt_1;
    mute::array_aligned<Element, 128 * 128, 4096> smem_vt_0;
    mute::array_aligned<Element, 128 * 128, 4096> smem_vt_1;
    mute::array_aligned<Element, 64 * 128, 4096>  smem_pt_ds;
    mute::array_aligned<Element, 64 * 128, 4096>  smem_b0;
    mute::array_aligned<Element, 64 * 128, 4096>  smem_b1;
    mute::array_aligned<Element, 64 * 128, 4096>  smem_b2;
  };
  static_assert(sizeof(SharedStorage) == 192 * 1024, "SMEM must be 192 KiB");

  extern __shared__ __align__(4096) uint8_t smem_raw[];
  SharedStorage&                            smem = *reinterpret_cast<SharedStorage*>(smem_raw);

  int32_t const tid = int32_t(threadIdx.x);
  int32_t       kb = 0, bh_q = 0;

  if constexpr (!IsCausal) {
    kb   = int32_t(blockIdx.x);
    bh_q = int32_t(blockIdx.y);
  } else {
    int32_t const BH_q           = params.B * params.H_q;
    int32_t const lin            = int32_t(blockIdx.x);
    int32_t const tiles_per_band = params.k_chunk * BH_q;
    int32_t const band           = lin / tiles_per_band;
    int32_t const rem            = lin - band * tiles_per_band;
    int32_t const kb0            = band * params.k_chunk;
    int32_t const band_k         = min(params.k_chunk, params.N_kv_max - kb0);
    if (kb0 + band_k >= params.N_kv_max) {
      kb   = kb0 + (rem / BH_q);
      bh_q = rem % BH_q;
    } else {
      int32_t const tiles_per_hg = band_k * params.head_grp;
      int32_t const hg_idx       = rem / tiles_per_hg;
      int32_t const rem2         = rem - hg_idx * tiles_per_hg;
      int32_t const h0           = hg_idx * params.head_grp;
      int32_t const hg_sz        = min(params.head_grp, BH_q - h0);
      int32_t const k_in         = rem2 / hg_sz;
      int32_t const h_in         = rem2 - k_in * hg_sz;
      kb                         = kb0 + k_in;
      bh_q                       = h0 + h_in;
    }
  }

  int32_t const b_idx  = bh_q / params.H_q;
  int32_t const h_q    = bh_q - b_idx * params.H_q;
  int32_t const h_kv   = h_q / params.gqa_ratio;
  int32_t const k_tok0 = kb * 128;

  int32_t const q_off  = params.cu_seqlens_q[b_idx];
  int32_t const S_q_b  = params.cu_seqlens_q[b_idx + 1] - q_off;
  int32_t const k_off  = params.cu_seqlens_k[b_idx];
  int32_t const S_kv_b = params.cu_seqlens_k[b_idx + 1] - k_off;

  if (k_tok0 >= S_kv_b) return;

  int32_t const N_q_b           = (S_q_b + 63) / 64;
  int32_t const causal_offset_b = S_kv_b - S_q_b;

  int32_t       qb_start    = 0;
  int32_t const qb_end      = N_q_b;
  int32_t       qb_diag_end = 0;
  if constexpr (IsCausal) {
    int32_t const q_min      = k_tok0 - causal_offset_b;
    qb_start                 = (q_min > 0) ? (q_min >> 6) : 0;
    int32_t const q_max_diag = k_tok0 + 127 - causal_offset_b;
    qb_diag_end              = (q_max_diag >= 0) ? min(qb_end, (q_max_diag >> 6) + 1) : 0;
  }
  int32_t const n_steps = qb_end - qb_start;

  if (n_steps <= 0) {
    bool const    dkv_direct = (params.gqa_ratio == 1);
    int64_t const dkv_base_u4 =
        dkv_direct ? ((int64_t(k_off) * params.H_q + h_q) * 32) : ((int64_t(h_q) * params.total_k + k_off) * 32);
    int64_t const dkv_stride_u4 = dkv_direct ? (int64_t(params.H_q) * 32) : 32LL;
    uint4 const   z4            = make_uint4(0u, 0u, 0u, 0u);
    for (int32_t idx = tid; idx < 128 * 32; idx += 512) {
      int32_t const r     = idx >> 5;
      int32_t const c     = idx & 31;
      int32_t const k_tok = k_tok0 + r;
      if (k_tok < S_kv_b) {
        int64_t const u4_off = dkv_base_u4 + int64_t(k_tok) * dkv_stride_u4 + c;
        __stcs(reinterpret_cast<uint4*>(params.ptr_dk) + u4_off, z4);
        __stcs(reinterpret_cast<uint4*>(params.ptr_dv) + u4_off, z4);
      }
    }
    return;
  }

  // N_q_b >= 1 is guaranteed here!
  int32_t const qb_off_nc = IsCausal ? 0 : ((kb * 2) % N_q_b);

  constexpr uint32_t kBarQkLoFull    = 1;
  constexpr uint32_t kBarQkHiFull    = 2;
  constexpr uint32_t kBarQkLoEmpty   = 3;
  constexpr uint32_t kBarQkHiEmpty   = 4;
  constexpr uint32_t kBarDokLoFull   = 5;
  constexpr uint32_t kBarDokHiFull   = 6;
  constexpr uint32_t kBarDokLoEmpty  = 7;
  constexpr uint32_t kBarDomnLoFull  = 8;
  constexpr uint32_t kBarDomnHiFull  = 9;
  constexpr uint32_t kBarDomnLoEmpty = 10;
  constexpr uint32_t kBarDomnHiEmpty = 11;
  constexpr uint32_t kBarQmnLoFull   = 12;
  constexpr uint32_t kBarQmnHiFull   = 13;
  constexpr uint32_t kBarQmnLoEmpty  = 14;
  constexpr uint32_t kBarQmnHiEmpty  = 15;
  constexpr uint32_t kBarK0Full      = 16;
  constexpr uint32_t kBarK1Full      = 17;
  constexpr uint32_t kBarK2Full      = 18;
  constexpr uint32_t kBarK3Full      = 19;
  constexpr uint32_t kBarK0Empty     = 20;
  constexpr uint32_t kBarK1Empty     = 21;
  constexpr uint32_t kBarK2Empty     = 22;
  constexpr uint32_t kBarK3Empty     = 23;
  constexpr uint32_t kBarPtReady     = 24;
  constexpr uint32_t kBarDstFull     = 25;
  constexpr uint32_t kBarDsFull      = 26;
  constexpr uint32_t kBarDsEmpty     = 27;
  constexpr uint32_t kBarEpiC0       = 28;
  constexpr uint32_t kBarEpiC1       = 29;

  if (tid == 0) {
    MUTLASS_PRAGMA_UNROLL
    for (uint32_t b = 1; b <= 29; ++b) {
      mutlass::arch::AsyncBarrier::init(b, 8, 0);
    }
  }
  __syncthreads_lm();

  // PROLOGUE: load permuted K & V for sequence b into SG16 SMEM
  {
    int32_t const        col8          = tid & 15;
    int32_t const        r0            = tid >> 4;
    int64_t const        kv_head_off   = (int64_t(k_off) * params.H_kv + h_kv) * 256;
    int64_t const        kv_row_stride = int64_t(params.H_kv) * 256;
    Element const* const k_base        = params.ptr_k + kv_head_off;
    Element const* const v_base        = params.ptr_v + kv_head_off;
    uint4* const         kt0_u4        = reinterpret_cast<uint4*>(smem.smem_kt_0.data());
    uint4* const         kt1_u4        = reinterpret_cast<uint4*>(smem.smem_kt_1.data());
    uint4* const         vt0_u4        = reinterpret_cast<uint4*>(smem.smem_vt_0.data());
    uint4* const         vt1_u4        = reinterpret_cast<uint4*>(smem.smem_vt_1.data());

    if (k_tok0 + 128 <= S_kv_b) {
      MUTLASS_PRAGMA_UNROLL
      for (int i = 0; i < 4; ++i) {
        int32_t const  dst_r    = i * 32 + r0;
        int32_t const  src_r    = (dst_r & 7) * 16 + (dst_r >> 3);
        int64_t const  goff0    = int64_t(k_tok0 + src_r) * kv_row_stride + col8 * 8;
        int64_t const  goff1    = goff0 + 128;
        uint4 const    k0       = *reinterpret_cast<uint4 const*>(k_base + goff0);
        uint4 const    k1       = *reinterpret_cast<uint4 const*>(k_base + goff1);
        uint4 const    v0       = *reinterpret_cast<uint4 const*>(v_base + goff0);
        uint4 const    v1       = *reinterpret_cast<uint4 const*>(v_base + goff1);
        uint32_t const sw       = uint32_t(col8) ^ (uint32_t(dst_r) & 15u);
        kt0_u4[dst_r * 16 + sw] = k0;
        kt1_u4[dst_r * 16 + sw] = k1;
        vt0_u4[dst_r * 16 + sw] = v0;
        vt1_u4[dst_r * 16 + sw] = v1;
      }
    } else {
      uint4 const z4 = make_uint4(0u, 0u, 0u, 0u);
      MUTLASS_PRAGMA_UNROLL
      for (int i = 0; i < 4; ++i) {
        int32_t const dst_r = i * 32 + r0;
        int32_t const src_r = (dst_r & 7) * 16 + (dst_r >> 3);
        int32_t const k_tok = k_tok0 + src_r;
        uint4         k0 = z4, k1 = z4, v0 = z4, v1 = z4;
        if (k_tok < S_kv_b) {
          int64_t const goff0 = int64_t(k_tok) * kv_row_stride + col8 * 8;
          int64_t const goff1 = goff0 + 128;
          k0                  = *reinterpret_cast<uint4 const*>(k_base + goff0);
          k1                  = *reinterpret_cast<uint4 const*>(k_base + goff1);
          v0                  = *reinterpret_cast<uint4 const*>(v_base + goff0);
          v1                  = *reinterpret_cast<uint4 const*>(v_base + goff1);
        }
        uint32_t const sw       = uint32_t(col8) ^ (uint32_t(dst_r) & 15u);
        kt0_u4[dst_r * 16 + sw] = k0;
        kt1_u4[dst_r * 16 + sw] = k1;
        vt0_u4[dst_r * 16 + sw] = v0;
        vt1_u4[dst_r * 16 + sw] = v1;
      }
    }
  }
  __syncthreads_lm();

  int32_t const lane128   = tid & 127;
  int32_t const ws_in_grp = (tid >> 7) & 1;
  int32_t const r_in16    = lane128 >> 3;
  int32_t const k_lane    = lane128 & 7;

  // Pack (b_idx, h_kv, h_q) into ONE 32-bit register; XOR with licm_z blocks LLVM LICM hoisting!
  // Keep q_off / k_off in 2 scalar regs (zero cu_seqlens pointer derefs inside hot loop!).
  uint32_t const packed_bh = (uint32_t(b_idx) << 16) | (uint32_t(h_kv) << 8) | uint32_t(h_q);
  auto           get_hq    = [&](int32_t lz)
                    __attribute__((always_inline)) -> int32_t { return int32_t((packed_bh ^ uint32_t(lz)) & 0xFFu); };
  auto get_qx0 = [&](int32_t lz) __attribute__((always_inline)) -> int32_t {
    return int32_t(((packed_bh ^ uint32_t(lz)) & 0xFFu) << 8);
  };
  auto get_kx0 = [&](int32_t lz) __attribute__((always_inline)) -> int32_t {
    return int32_t((((packed_bh ^ uint32_t(lz)) >> 8) & 0xFFu) << 8);
  };
  int32_t const k_y_base0 = k_off + k_tok0;
  int32_t const k_y_base1 = k_off + ((IsAligned || (k_tok0 + 64 < S_kv_b)) ? (k_tok0 + 64) : 0);

  TiledMma_dV_dK mma_dkv;
  Tensor         acc_dkv_0 = partition_fragment_C(mma_dkv, Shape<_128, _64>{});
  Tensor         acc_dkv_1 = partition_fragment_C(mma_dkv, Shape<_128, _64>{});
  clear(acc_dkv_0);
  clear(acc_dkv_1);
  mma_dkv.accumulate_ = MP31::SQMMA::ScaleOut::One;

  int32_t const dBaseK = make_sqmma_desc_i32<SG::SWIZZLE_GRANULARITY_B16, LS::B256>(smem.smem_kt_0.data());
  int32_t const dBaseM = make_sqmma_desc_i32<SG::SWIZZLE_GRANULARITY_B32, LS::B256>(smem.smem_pt_ds.data());

  int64_t const bh_row_off = int64_t(h_q) * params.total_q + q_off;

  // ROLE 1: C0 (tid 0..255)
  if (tid < 256) {
    TiledMma_S_dP mma_s;
    Tensor        acc_s  = partition_fragment_C(mma_s, Shape<_32, _128>{});
    Tensor        acc_dp = partition_fragment_C(mma_s, Shape<_32, _128>{});
    Tensor        s_mn   = make_tensor(acc_s.data(), layout_acc_mn(mma_s, acc_s.layout()));
    Tensor        dp_mn  = make_tensor(acc_dp.data(), layout_acc_mn(mma_s, acc_dp.layout()));

    uint4* const pt_u4  = reinterpret_cast<uint4*>(smem.smem_pt_ds.data());
    uint4* const dst_u4 = reinterpret_cast<uint4*>(smem.smem_b0.data());

    int32_t const  q_r0     = ws_in_grp * 32 + r_in16;
    int32_t const  q_r1     = q_r0 + 16;
    uint32_t const sw0_sg32 = uint32_t(k_lane) ^ (uint32_t(q_r0) & 7u);
    uint32_t const sw1_sg32 = uint32_t(k_lane) ^ (uint32_t(q_r1) & 7u);
    uint32_t const m0_sg16  = uint32_t(q_r0) & 15u;
    uint32_t const m1_sg16  = uint32_t(q_r1) & 15u;

    float const   sc_log2  = params.softmax_scale_log2;
    float const   sc       = params.softmax_scale;
    int32_t const ws_k_off = ws_in_grp * 32 * 256;
    int32_t const ws_m_off = ws_in_grp * 128;

    int32_t const k_max_rel  = (S_kv_b - 1) - (k_tok0 + (k_lane << 4));
    int32_t const c_rel_base = q_r0 + causal_offset_b - k_tok0 - (k_lane << 4);

    {
      int32_t const q_y_step0 = q_off + (IsCausal ? qb_start : qb_off_nc) * 64;
      if (tid == 0) {
        int32_t const qx0 = get_qx0(0);
        mutlass::arch::AsyncTransactionBarrier::expect_transaction(kBarQkLoFull, kHalfTileBytes);
        Tme3D_B16::copy(&params.desc_q, kBarQkLoFull, smem.smem_b0.data(), qx0, q_y_step0, 0, 128, 64, 1);
      }
      mutlass::arch::AsyncBarrier::arrive(kBarQkLoFull);
      if (tid == 0) {
        int32_t const qx0 = get_qx0(0);
        mutlass::arch::AsyncTransactionBarrier::expect_transaction(kBarQkHiFull, kHalfTileBytes);
        Tme3D_B16::copy(&params.desc_q, kBarQkHiFull, smem.smem_b1.data(), qx0 + 128, q_y_step0, 0, 128, 64, 1);
      }
      mutlass::arch::AsyncBarrier::arrive(kBarQkHiFull);
      if (tid == 0) {
        int32_t const qx0 = get_qx0(0);
        mutlass::arch::AsyncTransactionBarrier::expect_transaction(kBarDokLoFull, kHalfTileBytes);
        Tme3D_B16::copy(&params.desc_do, kBarDokLoFull, smem.smem_b2.data(), qx0, q_y_step0, 0, 128, 64, 1);
      }
      mutlass::arch::AsyncBarrier::arrive(kBarDokLoFull);
    }

    uint32_t ph = 0u;
    MUTLASS_PRAGMA_NO_UNROLL
    for (int32_t step = 0; step < n_steps; ++step) {
      int32_t qb;
      if constexpr (IsCausal) {
        qb = qb_start + step;
      } else {
        int32_t const s = qb_off_nc + step;
        qb              = (s < N_q_b) ? s : (s - N_q_b);
      }
      int32_t const q_tok0 = qb * 64;
      int32_t const licm_z = (params.B == -999) ? step : 0;
      int32_t const baseK  = dBaseK + licm_z;
      int32_t const baseM  = dBaseM + licm_z;

      float lse0 = 0.0f, lse1 = 0.0f, del0 = 0.0f, del1 = 0.0f;
      if constexpr (IsAligned && !IsCausal) {
        int64_t const row0 = bh_row_off + q_tok0 + q_r0;
        lse0               = params.ptr_lse_log2[row0];
        lse1               = params.ptr_lse_log2[row0 + 16];
        del0               = params.ptr_delta_s[row0];
        del1               = params.ptr_delta_s[row0 + 16];
      }

      mutlass::arch::AsyncTransactionBarrier::wait(kBarQkLoFull, ph);
      {
        int32_t const dA  = baseK + 147456 + ws_k_off;
        int32_t const dB  = baseK;
        mma_s.accumulate_ = MP31::SQMMA::ScaleOut::Zero;
        mute::gemm(mma_s, wrap_sqmma_desc(dA), wrap_sqmma_desc(dB), acc_s);
        mma_s.accumulate_ = MP31::SQMMA::ScaleOut::One;
        mute::gemm(mma_s, wrap_sqmma_desc(dA + 128), wrap_sqmma_desc(dB + 128), acc_s);
        fa256_mp31::warpsquad_commit_batch();
      }

      if constexpr (IsAligned && IsCausal) {
        int64_t const row0 = bh_row_off + q_tok0 + q_r0;
        lse0               = params.ptr_lse_log2[row0];
        lse1               = params.ptr_lse_log2[row0 + 16];
      } else if constexpr (!IsAligned) {
        int32_t const qt0 = q_tok0 + q_r0;
        int32_t const qt1 = qt0 + 16;
        lse0              = (qt0 < S_q_b) ? params.ptr_lse_log2[bh_row_off + qt0] : 1e30f;
        lse1              = (qt1 < S_q_b) ? params.ptr_lse_log2[bh_row_off + qt1] : 1e30f;
      }

      mutlass::arch::AsyncTransactionBarrier::wait(kBarQkHiFull, ph);
      {
        int32_t const dA = baseK + 163840 + ws_k_off;
        int32_t const dB = baseK + 32768;
        mute::gemm(mma_s, wrap_sqmma_desc(dA), wrap_sqmma_desc(dB), acc_s);
        mute::gemm(mma_s, wrap_sqmma_desc(dA + 128), wrap_sqmma_desc(dB + 128), acc_s);
        fa256_mp31::warpsquad_commit_batch();
      }
      fa256_mp31::warpsquad_wait<1>();
      mutlass::arch::AsyncBarrier::arrive(kBarQkLoEmpty);

      mutlass::arch::AsyncTransactionBarrier::wait(kBarDokLoFull, ph);
      {
        int32_t const dA  = baseK + 180224 + ws_k_off;
        int32_t const dB  = baseK + 65536;
        mma_s.accumulate_ = MP31::SQMMA::ScaleOut::Zero;
        mute::gemm(mma_s, wrap_sqmma_desc(dA), wrap_sqmma_desc(dB), acc_dp);
        mma_s.accumulate_ = MP31::SQMMA::ScaleOut::One;
        mute::gemm(mma_s, wrap_sqmma_desc(dA + 128), wrap_sqmma_desc(dB + 128), acc_dp);
        fa256_mp31::warpsquad_commit_batch();
      }
      fa256_mp31::warpsquad_wait<1>();
      mutlass::arch::AsyncBarrier::arrive(kBarQkHiEmpty);

      {
        float const nl0  = -lse0;
        float const nl1  = -lse1;
        int32_t     rel0 = 16;
        int32_t     rel1 = 16;
        if constexpr (IsAligned && IsCausal) {
          rel0 = (qb < qb_diag_end) ? (q_tok0 + c_rel_base) : 16;
          rel1 = rel0 + 16;
        } else if constexpr (!IsAligned) {
          rel0 = k_max_rel;
          rel1 = k_max_rel;
          if constexpr (IsCausal) {
            if (qb < qb_diag_end) {
              int32_t const c0 = q_tok0 + c_rel_base;
              int32_t const c1 = c0 + 16;
              rel0             = (c0 < k_max_rel) ? c0 : k_max_rel;
              rel1             = (c1 < k_max_rel) ? c1 : k_max_rel;
            }
          }
        }
        MUTLASS_PRAGMA_UNROLL
        for (int g = 0; g < 4; ++g) {
          float4 v0 = make_float4(fmaf(sc_log2, s_mn(_0{}, g * 4 + 0), nl0),
                                  fmaf(sc_log2, s_mn(_0{}, g * 4 + 1), nl0),
                                  fmaf(sc_log2, s_mn(_0{}, g * 4 + 2), nl0),
                                  fmaf(sc_log2, s_mn(_0{}, g * 4 + 3), nl0));
          float4 v1 = make_float4(fmaf(sc_log2, s_mn(_1{}, g * 4 + 0), nl1),
                                  fmaf(sc_log2, s_mn(_1{}, g * 4 + 1), nl1),
                                  fmaf(sc_log2, s_mn(_1{}, g * 4 + 2), nl1),
                                  fmaf(sc_log2, s_mn(_1{}, g * 4 + 3), nl1));
          if constexpr (IsCausal || !IsAligned) {
            v0.x = (g * 4 + 0 <= rel0) ? v0.x : -1e30f;
            v0.y = (g * 4 + 1 <= rel0) ? v0.y : -1e30f;
            v0.z = (g * 4 + 2 <= rel0) ? v0.z : -1e30f;
            v0.w = (g * 4 + 3 <= rel0) ? v0.w : -1e30f;
            v1.x = (g * 4 + 0 <= rel1) ? v1.x : -1e30f;
            v1.y = (g * 4 + 1 <= rel1) ? v1.y : -1e30f;
            v1.z = (g * 4 + 2 <= rel1) ? v1.z : -1e30f;
            v1.w = (g * 4 + 3 <= rel1) ? v1.w : -1e30f;
          }
          mute::fast_exp2(v0, v0);
          mute::fast_exp2(v1, v1);
          s_mn(_0{}, g * 4 + 0) = v0.x;
          s_mn(_0{}, g * 4 + 1) = v0.y;
          s_mn(_0{}, g * 4 + 2) = v0.z;
          s_mn(_0{}, g * 4 + 3) = v0.w;
          s_mn(_1{}, g * 4 + 0) = v1.x;
          s_mn(_1{}, g * 4 + 1) = v1.y;
          s_mn(_1{}, g * 4 + 2) = v1.z;
          s_mn(_1{}, g * 4 + 3) = v1.w;
        }
      }

      mutlass::arch::AsyncTransactionBarrier::wait(kBarDokHiFull, ph);
      {
        int32_t const dA = baseK + 147456 + ws_k_off;
        int32_t const dB = baseK + 98304;
        mute::gemm(mma_s, wrap_sqmma_desc(dA), wrap_sqmma_desc(dB), acc_dp);
        mute::gemm(mma_s, wrap_sqmma_desc(dA + 128), wrap_sqmma_desc(dB + 128), acc_dp);
        fa256_mp31::warpsquad_commit_batch();
      }
      if constexpr (IsAligned && IsCausal) {
        int64_t const row0 = bh_row_off + q_tok0 + q_r0;
        del0               = params.ptr_delta_s[row0];
        del1               = params.ptr_delta_s[row0 + 16];
      } else if constexpr (!IsAligned) {
        int32_t const qt0_d = q_tok0 + q_r0;
        del0                = (qt0_d < S_q_b) ? params.ptr_delta_s[bh_row_off + qt0_d] : 0.0f;
        del1                = (qt0_d + 16 < S_q_b) ? params.ptr_delta_s[bh_row_off + qt0_d + 16] : 0.0f;
      }

      fa256_mp31::warpsquad_wait<1>();
      mutlass::arch::AsyncBarrier::arrive(kBarDokLoEmpty);

      if (step > 0) {
        mutlass::arch::AsyncBarrier::wait(kBarDsEmpty, ph ^ 1u);
      }
      pt_u4[q_r0 * 16 + sw0_sg32 * 2 + 0] =
          pack8_direct_u4<Element>(make_float4(s_mn(_0{}, 0), s_mn(_0{}, 1), s_mn(_0{}, 2), s_mn(_0{}, 3)),
                                   make_float4(s_mn(_0{}, 4), s_mn(_0{}, 5), s_mn(_0{}, 6), s_mn(_0{}, 7)));
      pt_u4[q_r0 * 16 + sw0_sg32 * 2 + 1] =
          pack8_direct_u4<Element>(make_float4(s_mn(_0{}, 8), s_mn(_0{}, 9), s_mn(_0{}, 10), s_mn(_0{}, 11)),
                                   make_float4(s_mn(_0{}, 12), s_mn(_0{}, 13), s_mn(_0{}, 14), s_mn(_0{}, 15)));
      pt_u4[q_r1 * 16 + sw1_sg32 * 2 + 0] =
          pack8_direct_u4<Element>(make_float4(s_mn(_1{}, 0), s_mn(_1{}, 1), s_mn(_1{}, 2), s_mn(_1{}, 3)),
                                   make_float4(s_mn(_1{}, 4), s_mn(_1{}, 5), s_mn(_1{}, 6), s_mn(_1{}, 7)));
      pt_u4[q_r1 * 16 + sw1_sg32 * 2 + 1] =
          pack8_direct_u4<Element>(make_float4(s_mn(_1{}, 8), s_mn(_1{}, 9), s_mn(_1{}, 10), s_mn(_1{}, 11)),
                                   make_float4(s_mn(_1{}, 12), s_mn(_1{}, 13), s_mn(_1{}, 14), s_mn(_1{}, 15)));
      mp31_lma_wait();
      mutlass::arch::AsyncBarrier::arrive(kBarPtReady);

      mutlass::arch::AsyncBarrier::wait(kBarPtReady, ph);
      mutlass::arch::AsyncTransactionBarrier::wait(kBarDomnLoFull, ph);
      mute::gemm(mma_dkv, wrap_sqmma_desc(baseM), wrap_sqmma_desc(baseM + 32768 + ws_m_off), acc_dkv_0);
      fa256_mp31::warpsquad_commit_batch();

      fa256_mp31::warpsquad_wait<1>();

      uint4 dsu0_lo, dsu0_hi, dsu1_lo, dsu1_hi;
      {
        float const nd0 = -del0;
        float const nd1 = -del1;
        dsu0_lo         = pack8_direct_u4<Element>(make_float4(s_mn(_0{}, 0) * fmaf(sc, dp_mn(_0{}, 0), nd0),
                                                       s_mn(_0{}, 1) * fmaf(sc, dp_mn(_0{}, 1), nd0),
                                                       s_mn(_0{}, 2) * fmaf(sc, dp_mn(_0{}, 2), nd0),
                                                       s_mn(_0{}, 3) * fmaf(sc, dp_mn(_0{}, 3), nd0)),
                                           make_float4(s_mn(_0{}, 4) * fmaf(sc, dp_mn(_0{}, 4), nd0),
                                                       s_mn(_0{}, 5) * fmaf(sc, dp_mn(_0{}, 5), nd0),
                                                       s_mn(_0{}, 6) * fmaf(sc, dp_mn(_0{}, 6), nd0),
                                                       s_mn(_0{}, 7) * fmaf(sc, dp_mn(_0{}, 7), nd0)));
        dsu0_hi         = pack8_direct_u4<Element>(make_float4(s_mn(_0{}, 8) * fmaf(sc, dp_mn(_0{}, 8), nd0),
                                                       s_mn(_0{}, 9) * fmaf(sc, dp_mn(_0{}, 9), nd0),
                                                       s_mn(_0{}, 10) * fmaf(sc, dp_mn(_0{}, 10), nd0),
                                                       s_mn(_0{}, 11) * fmaf(sc, dp_mn(_0{}, 11), nd0)),
                                           make_float4(s_mn(_0{}, 12) * fmaf(sc, dp_mn(_0{}, 12), nd0),
                                                       s_mn(_0{}, 13) * fmaf(sc, dp_mn(_0{}, 13), nd0),
                                                       s_mn(_0{}, 14) * fmaf(sc, dp_mn(_0{}, 14), nd0),
                                                       s_mn(_0{}, 15) * fmaf(sc, dp_mn(_0{}, 15), nd0)));
        dsu1_lo         = pack8_direct_u4<Element>(make_float4(s_mn(_1{}, 0) * fmaf(sc, dp_mn(_1{}, 0), nd1),
                                                       s_mn(_1{}, 1) * fmaf(sc, dp_mn(_1{}, 1), nd1),
                                                       s_mn(_1{}, 2) * fmaf(sc, dp_mn(_1{}, 2), nd1),
                                                       s_mn(_1{}, 3) * fmaf(sc, dp_mn(_1{}, 3), nd1)),
                                           make_float4(s_mn(_1{}, 4) * fmaf(sc, dp_mn(_1{}, 4), nd1),
                                                       s_mn(_1{}, 5) * fmaf(sc, dp_mn(_1{}, 5), nd1),
                                                       s_mn(_1{}, 6) * fmaf(sc, dp_mn(_1{}, 6), nd1),
                                                       s_mn(_1{}, 7) * fmaf(sc, dp_mn(_1{}, 7), nd1)));
        dsu1_hi         = pack8_direct_u4<Element>(make_float4(s_mn(_1{}, 8) * fmaf(sc, dp_mn(_1{}, 8), nd1),
                                                       s_mn(_1{}, 9) * fmaf(sc, dp_mn(_1{}, 9), nd1),
                                                       s_mn(_1{}, 10) * fmaf(sc, dp_mn(_1{}, 10), nd1),
                                                       s_mn(_1{}, 11) * fmaf(sc, dp_mn(_1{}, 11), nd1)),
                                           make_float4(s_mn(_1{}, 12) * fmaf(sc, dp_mn(_1{}, 12), nd1),
                                                       s_mn(_1{}, 13) * fmaf(sc, dp_mn(_1{}, 13), nd1),
                                                       s_mn(_1{}, 14) * fmaf(sc, dp_mn(_1{}, 14), nd1),
                                                       s_mn(_1{}, 15) * fmaf(sc, dp_mn(_1{}, 15), nd1)));
      }
      mutlass::arch::AsyncTransactionBarrier::wait(kBarDomnHiFull, ph);
      mute::gemm(mma_dkv, wrap_sqmma_desc(baseM), wrap_sqmma_desc(baseM + 49152 + ws_m_off), acc_dkv_1);
      fa256_mp31::warpsquad_commit_batch();

      fa256_mp31::warpsquad_wait<1>();
      mutlass::arch::AsyncBarrier::arrive(kBarDomnLoEmpty);

      {
        dst_u4[q_r0 * 16 + sw0_sg32 * 2 + 0] = dsu0_lo;
        dst_u4[q_r0 * 16 + sw0_sg32 * 2 + 1] = dsu0_hi;
        dst_u4[q_r1 * 16 + sw1_sg32 * 2 + 0] = dsu1_lo;
        dst_u4[q_r1 * 16 + sw1_sg32 * 2 + 1] = dsu1_hi;
      }
      mp31_lma_wait();
      mutlass::arch::AsyncBarrier::arrive(kBarDstFull);

      fa256_mp31::warpsquad_wait<0>();
      mutlass::arch::AsyncBarrier::arrive(kBarDomnHiEmpty);
      mutlass::arch::AsyncBarrier::wait(kBarDomnHiEmpty, ph);

      if (tid == 0) {
        mutlass::arch::AsyncTransactionBarrier::expect_transaction(kBarQmnHiFull, kHalfTileBytes);
        Tme3D_B32::copy(
            &params.desc_q, kBarQmnHiFull, smem.smem_b2.data(), get_qx0(licm_z) + 128, q_off + q_tok0, 0, 128, 64, 1);
      }
      mutlass::arch::AsyncBarrier::arrive(kBarQmnHiFull);

      {
        pt_u4[q_r0 * 16 + (uint32_t(k_lane * 2 + 0) ^ m0_sg16)] = dsu0_lo;
        pt_u4[q_r0 * 16 + (uint32_t(k_lane * 2 + 1) ^ m0_sg16)] = dsu0_hi;
        pt_u4[q_r1 * 16 + (uint32_t(k_lane * 2 + 0) ^ m1_sg16)] = dsu1_lo;
        pt_u4[q_r1 * 16 + (uint32_t(k_lane * 2 + 1) ^ m1_sg16)] = dsu1_hi;
      }
      mp31_lma_wait();
      mutlass::arch::AsyncBarrier::arrive(kBarDsFull);

      {
        int32_t const ky0 = k_y_base0 + licm_z;
        int32_t const ky1 = k_y_base1 + licm_z;

        mutlass::arch::AsyncBarrier::wait(kBarQmnLoEmpty, ph);
        if (tid == 0) {
          mutlass::arch::AsyncTransactionBarrier::expect_transaction(kBarK0Full, kHalfTileBytes);
          Tme3D_B32::copy(&params.desc_k, kBarK0Full, smem.smem_b1.data(), get_kx0(licm_z), ky0, 0, 128, 64, 1);
        }
        mutlass::arch::AsyncBarrier::arrive(kBarK0Full);

        mutlass::arch::AsyncBarrier::wait(kBarQmnHiEmpty, ph);
        if (tid == 0) {
          mutlass::arch::AsyncTransactionBarrier::expect_transaction(kBarK1Full, kHalfTileBytes);
          Tme3D_B32::copy(&params.desc_k, kBarK1Full, smem.smem_b2.data(), get_kx0(licm_z), ky1, 0, 128, 64, 1);
        }
        mutlass::arch::AsyncBarrier::arrive(kBarK1Full);

        if (tid == 0) {
          mutlass::arch::AsyncTransactionBarrier::expect_transaction(kBarK2Full, kHalfTileBytes);
          Tme3D_B32::copy(&params.desc_k, kBarK2Full, smem.smem_b0.data(), get_kx0(licm_z) + 128, ky0, 0, 128, 64, 1);
        }
        mutlass::arch::AsyncBarrier::arrive(kBarK2Full);

        mutlass::arch::AsyncBarrier::wait(kBarK0Empty, ph);
        if (tid == 0) {
          mutlass::arch::AsyncTransactionBarrier::expect_transaction(kBarK3Full, kHalfTileBytes);
          Tme3D_B32::copy(&params.desc_k, kBarK3Full, smem.smem_b1.data(), get_kx0(licm_z) + 128, ky1, 0, 128, 64, 1);
        }
        mutlass::arch::AsyncBarrier::arrive(kBarK3Full);
      }

      if (step + 1 < n_steps) {
        int32_t qb_n;
        if constexpr (IsCausal) {
          qb_n = qb + 1;
        } else {
          int32_t const nx = qb + 1;
          qb_n             = (nx < N_q_b) ? nx : 0;
        }
        int32_t const qy_n = q_off + qb_n * 64 + licm_z;

        mutlass::arch::AsyncBarrier::wait(kBarK1Empty, ph);
        if (tid == 0) {
          mutlass::arch::AsyncTransactionBarrier::expect_transaction(kBarDokLoFull, kHalfTileBytes);
          Tme3D_B16::copy(&params.desc_do, kBarDokLoFull, smem.smem_b2.data(), get_qx0(licm_z), qy_n, 0, 128, 64, 1);
        }
        mutlass::arch::AsyncBarrier::arrive(kBarDokLoFull);

        mutlass::arch::AsyncBarrier::wait(kBarK2Empty, ph);
        if (tid == 0) {
          mutlass::arch::AsyncTransactionBarrier::expect_transaction(kBarQkLoFull, kHalfTileBytes);
          Tme3D_B16::copy(&params.desc_q, kBarQkLoFull, smem.smem_b0.data(), get_qx0(licm_z), qy_n, 0, 128, 64, 1);
        }
        mutlass::arch::AsyncBarrier::arrive(kBarQkLoFull);
      }

      ph ^= 1u;
    }

    Tensor         dv0_mn = make_tensor(acc_dkv_0.data(), layout_acc_mn(mma_dkv, acc_dkv_0.layout()));
    Tensor         dv1_mn = make_tensor(acc_dkv_1.data(), layout_acc_mn(mma_dkv, acc_dkv_1.layout()));
    Element* const s_dv   = smem.smem_vt_0.data();
    MUTLASS_PRAGMA_UNROLL
    for (int r = 0; r < 8; ++r) {
      int32_t const kr = r_in16 + r * 16;
      MUTLASS_PRAGMA_UNROLL
      for (int c = 0; c < 8; ++c) {
        s_dv[kr * 256 + ws_in_grp * 64 + c * 8 + k_lane]       = f32_to_elem<Element>(dv0_mn(r, c));
        s_dv[kr * 256 + 128 + ws_in_grp * 64 + c * 8 + k_lane] = f32_to_elem<Element>(dv1_mn(r, c));
      }
    }
    mp31_lma_wait();
    mutlass::arch::AsyncBarrier::sync(kBarEpiC0);

    int32_t const c32           = tid & 31;
    int32_t const r8            = tid >> 5;
    int32_t const epi_b         = int32_t(packed_bh >> 16);
    int32_t const epi_hq        = get_hq(0);
    int32_t const epi_koff      = params.cu_seqlens_k[epi_b];
    int32_t const epi_skv       = params.cu_seqlens_k[epi_b + 1] - epi_koff;
    bool const    dkv_direct    = (params.gqa_ratio == 1);
    int64_t const dkv_base_u4   = dkv_direct ? ((int64_t(epi_koff) * params.H_q + epi_hq) * 32)
                                             : ((int64_t(epi_hq) * params.total_k + epi_koff) * 32);
    int64_t const dkv_stride_u4 = dkv_direct ? (int64_t(params.H_q) * 32) : 32LL;
    MUTLASS_PRAGMA_UNROLL
    for (int p = 0; p < 16; ++p) {
      int32_t const kr    = p * 8 + r8;
      int32_t const k_tok = k_tok0 + kr;
      if (IsAligned || k_tok < epi_skv) {
        uint4 const v = reinterpret_cast<uint4 const*>(s_dv + kr * 256)[c32];
        __stcs(reinterpret_cast<uint4*>(params.ptr_dv) + dkv_base_u4 + int64_t(k_tok) * dkv_stride_u4 + c32, v);
      }
    }
    return;
  }

  // ROLE 2: C1 (tid 256..511)
  {
    int32_t const ltid = tid - 256;

    TiledMma_dQ mma_dq;
    Tensor      acc_dq_lo = partition_fragment_C(mma_dq, Shape<_64, _64>{});
    Tensor      acc_dq_hi = partition_fragment_C(mma_dq, Shape<_64, _64>{});
    Tensor      dq_lo_mn  = make_tensor(acc_dq_lo.data(), layout_acc_mn(mma_dq, acc_dq_lo.layout()));
    Tensor      dq_hi_mn  = make_tensor(acc_dq_hi.data(), layout_acc_mn(mma_dq, acc_dq_hi.layout()));

    int32_t const ws_m_off    = ws_in_grp * 128;
    int32_t       prev_q_tok0 = 0;

    uint32_t ph = 0u;
    MUTLASS_PRAGMA_NO_UNROLL
    for (int32_t step = 0; step < n_steps; ++step) {
      int32_t qb;
      if constexpr (IsCausal) {
        qb = qb_start + step;
      } else {
        int32_t const s = qb_off_nc + step;
        qb              = (s < N_q_b) ? s : (s - N_q_b);
      }
      int32_t const q_tok0 = qb * 64;
      int32_t const q_y    = q_off + q_tok0;
      int32_t const licm_z = (params.B == -999) ? step : 0;
      int32_t const baseK  = dBaseK + licm_z;
      int32_t const baseM  = dBaseM + licm_z;

      if (step > 0) {
        flush_dq_half_acc_varlen<Element, UsePackedAtomic, IsAligned, 0, 0, 2>(
            dq_lo_mn, params.ptr_dq_acc, bh_row_off, prev_q_tok0, S_q_b, r_in16, k_lane, ws_in_grp);
      }
      mutlass::arch::AsyncBarrier::wait(kBarQkLoEmpty, ph);
      if (tid == 256) {
        mutlass::arch::AsyncTransactionBarrier::expect_transaction(kBarDokHiFull, kHalfTileBytes);
        Tme3D_B16::copy(&params.desc_do, kBarDokHiFull, smem.smem_b0.data(), get_qx0(licm_z) + 128, q_y, 0, 128, 64, 1);
      }
      mutlass::arch::AsyncBarrier::arrive(kBarDokHiFull);

      if (step > 0) {
        flush_dq_half_acc_varlen<Element, UsePackedAtomic, IsAligned, 0, 2, 4>(
            dq_lo_mn, params.ptr_dq_acc, bh_row_off, prev_q_tok0, S_q_b, r_in16, k_lane, ws_in_grp);
      }
      mutlass::arch::AsyncBarrier::wait(kBarQkHiEmpty, ph);
      if (tid == 256) {
        mutlass::arch::AsyncTransactionBarrier::expect_transaction(kBarDomnLoFull, kHalfTileBytes);
        Tme3D_B32::copy(&params.desc_do, kBarDomnLoFull, smem.smem_b1.data(), get_qx0(licm_z), q_y, 0, 128, 64, 1);
      }
      mutlass::arch::AsyncBarrier::arrive(kBarDomnLoFull);

      if (step > 0) {
        flush_dq_half_acc_varlen<Element, UsePackedAtomic, IsAligned, 1, 0, 2>(
            dq_hi_mn, params.ptr_dq_acc, bh_row_off, prev_q_tok0, S_q_b, r_in16, k_lane, ws_in_grp);
      }
      mutlass::arch::AsyncBarrier::wait(kBarDokLoEmpty, ph);
      if (tid == 256) {
        mutlass::arch::AsyncTransactionBarrier::expect_transaction(kBarDomnHiFull, kHalfTileBytes);
        Tme3D_B32::copy(
            &params.desc_do, kBarDomnHiFull, smem.smem_b2.data(), get_qx0(licm_z) + 128, q_y, 0, 128, 64, 1);
      }
      mutlass::arch::AsyncBarrier::arrive(kBarDomnHiFull);

      if (step > 0) {
        flush_dq_half_acc_varlen<Element, UsePackedAtomic, IsAligned, 1, 2, 4>(
            dq_hi_mn, params.ptr_dq_acc, bh_row_off, prev_q_tok0, S_q_b, r_in16, k_lane, ws_in_grp);
      }
      mutlass::arch::AsyncBarrier::wait(kBarDomnLoEmpty, ph);
      if (tid == 256) {
        mutlass::arch::AsyncTransactionBarrier::expect_transaction(kBarQmnLoFull, kHalfTileBytes);
        Tme3D_B32::copy(&params.desc_q, kBarQmnLoFull, smem.smem_b1.data(), get_qx0(licm_z), q_y, 0, 128, 64, 1);
      }
      mutlass::arch::AsyncBarrier::arrive(kBarQmnLoFull);

      mutlass::arch::AsyncBarrier::wait(kBarDstFull, ph);
      mutlass::arch::AsyncTransactionBarrier::wait(kBarQmnLoFull, ph);
      mute::gemm(mma_dkv, wrap_sqmma_desc(baseM + 16384), wrap_sqmma_desc(baseM + 32768 + ws_m_off), acc_dkv_0);
      fa256_mp31::warpsquad_commit_batch();

      mutlass::arch::AsyncTransactionBarrier::wait(kBarQmnHiFull, ph);
      mute::gemm(mma_dkv, wrap_sqmma_desc(baseM + 16384), wrap_sqmma_desc(baseM + 49152 + ws_m_off), acc_dkv_1);
      fa256_mp31::warpsquad_commit_batch();

      fa256_mp31::warpsquad_wait<1>();
      mutlass::arch::AsyncBarrier::arrive(kBarQmnLoEmpty);
      fa256_mp31::warpsquad_wait<0>();
      mutlass::arch::AsyncBarrier::arrive(kBarQmnHiEmpty);

      mutlass::arch::AsyncBarrier::wait(kBarDsFull, ph);
      mutlass::arch::AsyncTransactionBarrier::wait(kBarK0Full, ph);
      mma_dq.accumulate_ = MP31::SQMMA::ScaleOut::Zero;
      mute::gemm(mma_dq, wrap_sqmma_desc(baseK + 131072), wrap_sqmma_desc(baseM + 32768 + ws_m_off), acc_dq_lo);
      fa256_mp31::warpsquad_commit_batch();

      mutlass::arch::AsyncTransactionBarrier::wait(kBarK1Full, ph);
      mma_dq.accumulate_ = MP31::SQMMA::ScaleOut::One;
      mute::gemm(mma_dq, wrap_sqmma_desc(baseK + 131072 + 128), wrap_sqmma_desc(baseM + 49152 + ws_m_off), acc_dq_lo);
      fa256_mp31::warpsquad_commit_batch();

      fa256_mp31::warpsquad_wait<1>();
      mutlass::arch::AsyncBarrier::arrive(kBarK0Empty);

      mutlass::arch::AsyncTransactionBarrier::wait(kBarK2Full, ph);
      mma_dq.accumulate_ = MP31::SQMMA::ScaleOut::Zero;
      mute::gemm(mma_dq, wrap_sqmma_desc(baseK + 131072), wrap_sqmma_desc(baseM + 16384 + ws_m_off), acc_dq_hi);
      fa256_mp31::warpsquad_commit_batch();

      fa256_mp31::warpsquad_wait<1>();
      mutlass::arch::AsyncBarrier::arrive(kBarK1Empty);

      mutlass::arch::AsyncTransactionBarrier::wait(kBarK3Full, ph);
      mma_dq.accumulate_ = MP31::SQMMA::ScaleOut::One;
      mute::gemm(mma_dq, wrap_sqmma_desc(baseK + 131072 + 128), wrap_sqmma_desc(baseM + 32768 + ws_m_off), acc_dq_hi);
      fa256_mp31::warpsquad_commit_batch();

      fa256_mp31::warpsquad_wait<1>();
      mutlass::arch::AsyncBarrier::arrive(kBarK2Empty);

      fa256_mp31::warpsquad_wait<0>();
      mutlass::arch::AsyncBarrier::arrive(kBarDsEmpty);

      if (step + 1 < n_steps) {
        int32_t qb_n;
        if constexpr (IsCausal) {
          qb_n = qb + 1;
        } else {
          int32_t const nx = qb + 1;
          qb_n             = (nx < N_q_b) ? nx : 0;
        }
        mutlass::arch::AsyncBarrier::arrive(kBarK3Empty);
        mutlass::arch::AsyncBarrier::wait(kBarK3Empty, ph);
        if (tid == 256) {
          int32_t const qy_n = q_off + qb_n * 64 + licm_z;
          mutlass::arch::AsyncTransactionBarrier::expect_transaction(kBarQkHiFull, kHalfTileBytes);
          Tme3D_B16::copy(
              &params.desc_q, kBarQkHiFull, smem.smem_b1.data(), get_qx0(licm_z) + 128, qy_n, 0, 128, 64, 1);
        }
        mutlass::arch::AsyncBarrier::arrive(kBarQkHiFull);
      }

      prev_q_tok0 = q_tok0;
      ph ^= 1u;
    }

    flush_dq_half_acc_varlen<Element, UsePackedAtomic, IsAligned, 0>(
        dq_lo_mn, params.ptr_dq_acc, bh_row_off, prev_q_tok0, S_q_b, r_in16, k_lane, ws_in_grp);
    flush_dq_half_acc_varlen<Element, UsePackedAtomic, IsAligned, 1>(
        dq_hi_mn, params.ptr_dq_acc, bh_row_off, prev_q_tok0, S_q_b, r_in16, k_lane, ws_in_grp);

    Tensor         dk0_mn = make_tensor(acc_dkv_0.data(), layout_acc_mn(mma_dkv, acc_dkv_0.layout()));
    Tensor         dk1_mn = make_tensor(acc_dkv_1.data(), layout_acc_mn(mma_dkv, acc_dkv_1.layout()));
    Element* const s_dk   = smem.smem_kt_0.data();
    MUTLASS_PRAGMA_UNROLL
    for (int r = 0; r < 8; ++r) {
      int32_t const kr = r_in16 + r * 16;
      MUTLASS_PRAGMA_UNROLL
      for (int c = 0; c < 8; ++c) {
        s_dk[kr * 256 + ws_in_grp * 64 + c * 8 + k_lane]       = f32_to_elem<Element>(dk0_mn(r, c));
        s_dk[kr * 256 + 128 + ws_in_grp * 64 + c * 8 + k_lane] = f32_to_elem<Element>(dk1_mn(r, c));
      }
    }
    mp31_lma_wait();
    mutlass::arch::AsyncBarrier::sync(kBarEpiC1);

    int32_t const c32           = ltid & 31;
    int32_t const r8            = ltid >> 5;
    int32_t const epi_b         = int32_t(packed_bh >> 16);
    int32_t const epi_hq        = get_hq(0);
    int32_t const epi_koff      = params.cu_seqlens_k[epi_b];
    int32_t const epi_skv       = params.cu_seqlens_k[epi_b + 1] - epi_koff;
    bool const    dkv_direct    = (params.gqa_ratio == 1);
    int64_t const dkv_base_u4   = dkv_direct ? ((int64_t(epi_koff) * params.H_q + epi_hq) * 32)
                                             : ((int64_t(epi_hq) * params.total_k + epi_koff) * 32);
    int64_t const dkv_stride_u4 = dkv_direct ? (int64_t(params.H_q) * 32) : 32LL;
    MUTLASS_PRAGMA_UNROLL
    for (int p = 0; p < 16; ++p) {
      int32_t const kr    = p * 8 + r8;
      int32_t const k_tok = k_tok0 + kr;
      if (IsAligned || k_tok < epi_skv) {
        uint4 const v = reinterpret_cast<uint4 const*>(s_dk + kr * 256)[c32];
        __stcs(reinterpret_cast<uint4*>(params.ptr_dk) + dkv_base_u4 + int64_t(k_tok) * dkv_stride_u4 + c32, v);
      }
    }
  }
}

// =============================================================================
// 2. 100% Bit-Exact Deterministic Varlen 2-Kernel (split_dkdv + split_dq)
// =============================================================================
template <class Element>
struct VarlenDkdvParams {
  MUtensorDescriptor desc_q;
  MUtensorDescriptor desc_do;

  Element const* ptr_k;
  Element const* ptr_v;
  float const*   ptr_lse_log2;
  float const*   ptr_delta_s;
  Element*       ptr_dk;
  Element*       ptr_dv;

  int32_t const* cu_seqlens_q;
  int32_t const* cu_seqlens_k;

  int32_t B, H_q, H_kv, gqa_ratio;
  int32_t total_q, total_k;
  int32_t N_kv_max;
  int32_t head_grp;
  int32_t k_chunk;
  float   softmax_scale;
  float   softmax_scale_log2;
};

template <class Element, bool IsCausal>
__global__ __launch_bounds__(512, 1) void split_dkdv_varlen_kernel(
    __grid_constant__ VarlenDkdvParams<Element> const params) {
  mutlass::arch::allocate_async_barriers(20);

  using Sel                         = VarlenSel<Element>;
  using TiledMma_S_dP               = decltype(make_tiled_mma(typename Sel::Op_S_dP{}, Layout<Shape<_1, _1, _1>>{}));
  using TiledMma_dV_dK              = decltype(make_tiled_mma(typename Sel::Op_dV_dK{}, Layout<Shape<_1, _1, _1>>{}));
  using SG                          = MP31::SQMMA::SwizzleGranularityType;
  using LS                          = MP31::SQMMA::LeadingStrideType;
  constexpr uint32_t kHalfTileBytes = 64u * 128u * sizeof(Element);

  struct alignas(4096) SharedStorage {
    mute::array_aligned<Element, 128 * 128, 4096> smem_kt_0;
    mute::array_aligned<Element, 128 * 128, 4096> smem_kt_1;
    mute::array_aligned<Element, 128 * 128, 4096> smem_vt_0;
    mute::array_aligned<Element, 128 * 128, 4096> smem_vt_1;
    mute::array_aligned<Element, 64 * 128, 4096>  smem_s0;
    mute::array_aligned<Element, 64 * 128, 4096>  smem_s1;
    mute::array_aligned<Element, 64 * 128, 4096>  smem_s2;
    mute::array_aligned<Element, 64 * 128, 4096>  smem_s3;
  };
  static_assert(sizeof(SharedStorage) == 192 * 1024, "SMEM must be 192 KiB");

  extern __shared__ __align__(4096) uint8_t smem_raw[];
  SharedStorage&                            smem = *reinterpret_cast<SharedStorage*>(smem_raw);

  int32_t const tid = int32_t(threadIdx.x);
  int32_t       kb = 0, bh_q = 0;

  if constexpr (!IsCausal) {
    kb   = int32_t(blockIdx.x);
    bh_q = int32_t(blockIdx.y);
  } else {
    int32_t const BH_q           = params.B * params.H_q;
    int32_t const lin            = int32_t(blockIdx.x);
    int32_t const tiles_per_band = params.k_chunk * BH_q;
    int32_t const band           = lin / tiles_per_band;
    int32_t const rem            = lin - band * tiles_per_band;
    int32_t const kb0            = band * params.k_chunk;
    int32_t const band_k         = min(params.k_chunk, params.N_kv_max - kb0);
    if (kb0 + band_k >= params.N_kv_max) {
      kb   = kb0 + (rem / BH_q);
      bh_q = rem % BH_q;
    } else {
      int32_t const tiles_per_hg = band_k * params.head_grp;
      int32_t const hg_idx       = rem / tiles_per_hg;
      int32_t const rem2         = rem - hg_idx * tiles_per_hg;
      int32_t const h0           = hg_idx * params.head_grp;
      int32_t const hg_sz        = min(params.head_grp, BH_q - h0);
      int32_t const k_in         = rem2 / hg_sz;
      int32_t const h_in         = rem2 - k_in * hg_sz;
      kb                         = kb0 + k_in;
      bh_q                       = h0 + h_in;
    }
  }

  int32_t const b_idx  = bh_q / params.H_q;
  int32_t const h_q    = bh_q - b_idx * params.H_q;
  int32_t const h_kv   = h_q / params.gqa_ratio;
  int32_t const k_tok0 = kb * 128;

  int32_t const q_off  = params.cu_seqlens_q[b_idx];
  int32_t const S_q_b  = params.cu_seqlens_q[b_idx + 1] - q_off;
  int32_t const k_off  = params.cu_seqlens_k[b_idx];
  int32_t const S_kv_b = params.cu_seqlens_k[b_idx + 1] - k_off;

  if (k_tok0 >= S_kv_b) return;

  int32_t const N_q_b           = (S_q_b + 63) / 64;
  int32_t const causal_offset_b = S_kv_b - S_q_b;

  int32_t       qb_start    = 0;
  int32_t const qb_end      = N_q_b;
  int32_t       qb_diag_end = 0;
  if constexpr (IsCausal) {
    int32_t const q_min      = k_tok0 - causal_offset_b;
    qb_start                 = (q_min > 0) ? (q_min >> 6) : 0;
    int32_t const q_max_diag = k_tok0 + 127 - causal_offset_b;
    qb_diag_end              = (q_max_diag >= 0) ? min(qb_end, (q_max_diag >> 6) + 1) : 0;
  }
  int32_t const n_steps = qb_end - qb_start;

  if (n_steps <= 0) {
    bool const    dkv_direct = (params.gqa_ratio == 1);
    int64_t const dkv_base_u4 =
        dkv_direct ? ((int64_t(k_off) * params.H_q + h_q) * 32) : ((int64_t(h_q) * params.total_k + k_off) * 32);
    int64_t const dkv_stride_u4 = dkv_direct ? (int64_t(params.H_q) * 32) : 32LL;
    uint4 const   z4            = make_uint4(0u, 0u, 0u, 0u);
    for (int32_t idx = tid; idx < 128 * 32; idx += 512) {
      int32_t const r     = idx >> 5;
      int32_t const c     = idx & 31;
      int32_t const k_tok = k_tok0 + r;
      if (k_tok < S_kv_b) {
        int64_t const u4_off = dkv_base_u4 + int64_t(k_tok) * dkv_stride_u4 + c;
        __stcs(reinterpret_cast<uint4*>(params.ptr_dk) + u4_off, z4);
        __stcs(reinterpret_cast<uint4*>(params.ptr_dv) + u4_off, z4);
      }
    }
    return;
  }

  constexpr uint32_t kBarQkLoFull    = 1;
  constexpr uint32_t kBarQkHiFull    = 2;
  constexpr uint32_t kBarDokLoFull   = 3;
  constexpr uint32_t kBarDokHiFull   = 4;
  constexpr uint32_t kBarQkHiEmpty   = 5;
  constexpr uint32_t kBarDokHiEmpty  = 6;
  constexpr uint32_t kBarDomnLoFull  = 7;
  constexpr uint32_t kBarDomnHiFull  = 8;
  constexpr uint32_t kBarDomnLoEmpty = 9;
  constexpr uint32_t kBarDomnHiEmpty = 10;
  constexpr uint32_t kBarQmnLoFull   = 11;
  constexpr uint32_t kBarQmnHiFull   = 12;
  constexpr uint32_t kBarPtReady     = 13;
  constexpr uint32_t kBarDstFull     = 14;
  constexpr uint32_t kBarS13FreeC1   = 16;
  constexpr uint32_t kBarEpiC0       = 17;
  constexpr uint32_t kBarEpiC1       = 18;

  if (tid == 0) {
    MUTLASS_PRAGMA_UNROLL
    for (uint32_t b = 1; b <= 18; ++b) {
      mutlass::arch::AsyncBarrier::init(b, 8, 0);
    }
  }
  __syncthreads_lm();

  {
    int32_t const        col8          = tid & 15;
    int32_t const        r0            = tid >> 4;
    int64_t const        kv_head_off   = (int64_t(k_off) * params.H_kv + h_kv) * 256;
    int64_t const        kv_row_stride = int64_t(params.H_kv) * 256;
    Element const* const k_base        = params.ptr_k + kv_head_off;
    Element const* const v_base        = params.ptr_v + kv_head_off;
    uint4* const         kt0_u4        = reinterpret_cast<uint4*>(smem.smem_kt_0.data());
    uint4* const         kt1_u4        = reinterpret_cast<uint4*>(smem.smem_kt_1.data());
    uint4* const         vt0_u4        = reinterpret_cast<uint4*>(smem.smem_vt_0.data());
    uint4* const         vt1_u4        = reinterpret_cast<uint4*>(smem.smem_vt_1.data());

    if (k_tok0 + 128 <= S_kv_b) {
      MUTLASS_PRAGMA_UNROLL
      for (int i = 0; i < 4; ++i) {
        int32_t const  dst_r    = i * 32 + r0;
        int32_t const  src_r    = (dst_r & 7) * 16 + (dst_r >> 3);
        int64_t const  goff0    = int64_t(k_tok0 + src_r) * kv_row_stride + col8 * 8;
        int64_t const  goff1    = goff0 + 128;
        uint4 const    k0       = *reinterpret_cast<uint4 const*>(k_base + goff0);
        uint4 const    k1       = *reinterpret_cast<uint4 const*>(k_base + goff1);
        uint4 const    v0       = *reinterpret_cast<uint4 const*>(v_base + goff0);
        uint4 const    v1       = *reinterpret_cast<uint4 const*>(v_base + goff1);
        uint32_t const sw       = uint32_t(col8) ^ (uint32_t(dst_r) & 15u);
        kt0_u4[dst_r * 16 + sw] = k0;
        kt1_u4[dst_r * 16 + sw] = k1;
        vt0_u4[dst_r * 16 + sw] = v0;
        vt1_u4[dst_r * 16 + sw] = v1;
      }
    } else {
      uint4 const z4 = make_uint4(0u, 0u, 0u, 0u);
      MUTLASS_PRAGMA_UNROLL
      for (int i = 0; i < 4; ++i) {
        int32_t const dst_r = i * 32 + r0;
        int32_t const src_r = (dst_r & 7) * 16 + (dst_r >> 3);
        int32_t const k_tok = k_tok0 + src_r;
        uint4         k0 = z4, k1 = z4, v0 = z4, v1 = z4;
        if (k_tok < S_kv_b) {
          int64_t const goff0 = int64_t(k_tok) * kv_row_stride + col8 * 8;
          int64_t const goff1 = goff0 + 128;
          k0                  = *reinterpret_cast<uint4 const*>(k_base + goff0);
          k1                  = *reinterpret_cast<uint4 const*>(k_base + goff1);
          v0                  = *reinterpret_cast<uint4 const*>(v_base + goff0);
          v1                  = *reinterpret_cast<uint4 const*>(v_base + goff1);
        }
        uint32_t const sw       = uint32_t(col8) ^ (uint32_t(dst_r) & 15u);
        kt0_u4[dst_r * 16 + sw] = k0;
        kt1_u4[dst_r * 16 + sw] = k1;
        vt0_u4[dst_r * 16 + sw] = v0;
        vt1_u4[dst_r * 16 + sw] = v1;
      }
    }
  }
  __syncthreads_lm();

  int32_t const lane128   = tid & 127;
  int32_t const ws_in_grp = (tid >> 7) & 1;
  int32_t const r_in16    = lane128 >> 3;
  int32_t const k_lane    = lane128 & 7;
  int32_t const q_x0      = h_q * 256;

  TiledMma_dV_dK mma_dkv;
  Tensor         acc_dkv_0 = partition_fragment_C(mma_dkv, Shape<_128, _64>{});
  Tensor         acc_dkv_1 = partition_fragment_C(mma_dkv, Shape<_128, _64>{});
  clear(acc_dkv_0);
  clear(acc_dkv_1);
  mma_dkv.accumulate_ = MP31::SQMMA::ScaleOut::One;

  int32_t const dBaseK = make_sqmma_desc_i32<SG::SWIZZLE_GRANULARITY_B16, LS::B256>(smem.smem_kt_0.data());
  int32_t const dBaseM = make_sqmma_desc_i32<SG::SWIZZLE_GRANULARITY_B32, LS::B256>(smem.smem_s0.data());

  if (tid < 256) {
    TiledMma_S_dP mma_s;
    Tensor        acc_s  = partition_fragment_C(mma_s, Shape<_32, _128>{});
    Tensor        acc_dp = partition_fragment_C(mma_s, Shape<_32, _128>{});
    Tensor        s_mn   = make_tensor(acc_s.data(), layout_acc_mn(mma_s, acc_s.layout()));
    Tensor        dp_mn  = make_tensor(acc_dp.data(), layout_acc_mn(mma_s, acc_dp.layout()));

    uint4* const pt_u4  = reinterpret_cast<uint4*>(smem.smem_s0.data());
    uint4* const dst_u4 = reinterpret_cast<uint4*>(smem.smem_s1.data());

    int32_t const  q_r0     = ws_in_grp * 32 + r_in16;
    int32_t const  q_r1     = q_r0 + 16;
    uint32_t const sw0_sg32 = uint32_t(k_lane) ^ (uint32_t(q_r0) & 7u);
    uint32_t const sw1_sg32 = uint32_t(k_lane) ^ (uint32_t(q_r1) & 7u);

    float const   sc_log2    = params.softmax_scale_log2;
    float const   sc         = params.softmax_scale;
    int64_t const bh_row_off = int64_t(h_q) * params.total_q + q_off;
    int32_t const ws_k_off   = ws_in_grp * 32 * 256;
    int32_t const ws_m_off   = ws_in_grp * 128;

    int32_t const kc0    = k_tok0 + k_lane * 16;
    int32_t const kv_max = S_kv_b - 1;
    int32_t const q_max  = S_q_b - 1;

    {
      int32_t const q_y0 = q_off + qb_start * 64;
      if (tid == 0) {
        mutlass::arch::AsyncTransactionBarrier::expect_transaction(kBarQkLoFull, kHalfTileBytes);
        Tme3D_B16::copy(&params.desc_q, kBarQkLoFull, smem.smem_s0.data(), q_x0, q_y0, 0, 128, 64, 1);
        mutlass::arch::AsyncTransactionBarrier::expect_transaction(kBarQkHiFull, kHalfTileBytes);
        Tme3D_B16::copy(&params.desc_q, kBarQkHiFull, smem.smem_s2.data(), q_x0 + 128, q_y0, 0, 128, 64, 1);
        mutlass::arch::AsyncTransactionBarrier::expect_transaction(kBarDokLoFull, kHalfTileBytes);
        Tme3D_B16::copy(&params.desc_do, kBarDokLoFull, smem.smem_s1.data(), q_x0, q_y0, 0, 128, 64, 1);
        mutlass::arch::AsyncTransactionBarrier::expect_transaction(kBarDokHiFull, kHalfTileBytes);
        Tme3D_B16::copy(&params.desc_do, kBarDokHiFull, smem.smem_s3.data(), q_x0 + 128, q_y0, 0, 128, 64, 1);
      }
      mutlass::arch::AsyncBarrier::arrive(kBarQkLoFull);
      mutlass::arch::AsyncBarrier::arrive(kBarQkHiFull);
      mutlass::arch::AsyncBarrier::arrive(kBarDokLoFull);
      mutlass::arch::AsyncBarrier::arrive(kBarDokHiFull);
    }

    uint32_t ph = 0u;
    MUTLASS_PRAGMA_NO_UNROLL
    for (int32_t step = 0; step < n_steps; ++step) {
      int32_t const qb     = qb_start + step;
      int32_t const q_tok0 = qb * 64;
      int32_t const licm_z = (params.B == -999) ? step : 0;
      int32_t const baseK  = dBaseK + licm_z;
      int32_t const baseM  = dBaseM + licm_z;

      int32_t const qt0      = q_tok0 + q_r0;
      int32_t const qt1      = qt0 + 16;
      int32_t const qt0_safe = (qt0 < S_q_b) ? qt0 : q_max;
      int32_t const qt1_safe = (qt1 < S_q_b) ? qt1 : q_max;
      float const   lse0     = (qt0 < S_q_b) ? params.ptr_lse_log2[bh_row_off + qt0_safe] : 1e30f;
      float const   lse1     = (qt1 < S_q_b) ? params.ptr_lse_log2[bh_row_off + qt1_safe] : 1e30f;
      float const   del0     = (qt0 < S_q_b) ? params.ptr_delta_s[bh_row_off + qt0_safe] : 0.0f;
      float const   del1     = (qt1 < S_q_b) ? params.ptr_delta_s[bh_row_off + qt1_safe] : 0.0f;
      int32_t       lim0     = kv_max;
      int32_t       lim1     = kv_max;
      if constexpr (IsCausal) {
        if (qb < qb_diag_end) {
          int32_t const c0 = qt0 + causal_offset_b;
          int32_t const c1 = qt1 + causal_offset_b;
          lim0             = (c0 < kv_max) ? c0 : kv_max;
          lim1             = (c1 < kv_max) ? c1 : kv_max;
        }
      }

      mutlass::arch::AsyncTransactionBarrier::wait(kBarQkLoFull, ph);
      {
        int32_t const dA  = baseK + 131072 + ws_k_off;
        int32_t const dB  = baseK;
        mma_s.accumulate_ = MP31::SQMMA::ScaleOut::Zero;
        mute::gemm(mma_s, wrap_sqmma_desc(dA), wrap_sqmma_desc(dB), acc_s);
        mma_s.accumulate_ = MP31::SQMMA::ScaleOut::One;
        mute::gemm(mma_s, wrap_sqmma_desc(dA + 128), wrap_sqmma_desc(dB + 128), acc_s);
        fa256_mp31::warpsquad_commit_batch();
      }
      mutlass::arch::AsyncTransactionBarrier::wait(kBarQkHiFull, ph);
      {
        int32_t const dA = baseK + 163840 + ws_k_off;
        int32_t const dB = baseK + 32768;
        mute::gemm(mma_s, wrap_sqmma_desc(dA), wrap_sqmma_desc(dB), acc_s);
        mute::gemm(mma_s, wrap_sqmma_desc(dA + 128), wrap_sqmma_desc(dB + 128), acc_s);
        fa256_mp31::warpsquad_commit_batch();
      }
      fa256_mp31::warpsquad_wait<1>();

      mutlass::arch::AsyncTransactionBarrier::wait(kBarDokLoFull, ph);
      {
        int32_t const dA  = baseK + 147456 + ws_k_off;
        int32_t const dB  = baseK + 65536;
        mma_s.accumulate_ = MP31::SQMMA::ScaleOut::Zero;
        mute::gemm(mma_s, wrap_sqmma_desc(dA), wrap_sqmma_desc(dB), acc_dp);
        mma_s.accumulate_ = MP31::SQMMA::ScaleOut::One;
        mute::gemm(mma_s, wrap_sqmma_desc(dA + 128), wrap_sqmma_desc(dB + 128), acc_dp);
        fa256_mp31::warpsquad_commit_batch();
      }
      fa256_mp31::warpsquad_wait<1>();
      mutlass::arch::AsyncBarrier::arrive(kBarQkHiEmpty);

      {
        float const nl0 = -lse0;
        float const nl1 = -lse1;
        MUTLASS_PRAGMA_UNROLL
        for (int g = 0; g < 4; ++g) {
          float4 v0 = make_float4(fmaf(sc_log2, s_mn(_0{}, g * 4 + 0), nl0),
                                  fmaf(sc_log2, s_mn(_0{}, g * 4 + 1), nl0),
                                  fmaf(sc_log2, s_mn(_0{}, g * 4 + 2), nl0),
                                  fmaf(sc_log2, s_mn(_0{}, g * 4 + 3), nl0));
          float4 v1 = make_float4(fmaf(sc_log2, s_mn(_1{}, g * 4 + 0), nl1),
                                  fmaf(sc_log2, s_mn(_1{}, g * 4 + 1), nl1),
                                  fmaf(sc_log2, s_mn(_1{}, g * 4 + 2), nl1),
                                  fmaf(sc_log2, s_mn(_1{}, g * 4 + 3), nl1));
          v0.x      = (kc0 + g * 4 + 0 <= lim0) ? v0.x : -1e30f;
          v0.y      = (kc0 + g * 4 + 1 <= lim0) ? v0.y : -1e30f;
          v0.z      = (kc0 + g * 4 + 2 <= lim0) ? v0.z : -1e30f;
          v0.w      = (kc0 + g * 4 + 3 <= lim0) ? v0.w : -1e30f;
          v1.x      = (kc0 + g * 4 + 0 <= lim1) ? v1.x : -1e30f;
          v1.y      = (kc0 + g * 4 + 1 <= lim1) ? v1.y : -1e30f;
          v1.z      = (kc0 + g * 4 + 2 <= lim1) ? v1.z : -1e30f;
          v1.w      = (kc0 + g * 4 + 3 <= lim1) ? v1.w : -1e30f;
          mute::fast_exp2(v0, v0);
          mute::fast_exp2(v1, v1);
          s_mn(_0{}, g * 4 + 0) = v0.x;
          s_mn(_0{}, g * 4 + 1) = v0.y;
          s_mn(_0{}, g * 4 + 2) = v0.z;
          s_mn(_0{}, g * 4 + 3) = v0.w;
          s_mn(_1{}, g * 4 + 0) = v1.x;
          s_mn(_1{}, g * 4 + 1) = v1.y;
          s_mn(_1{}, g * 4 + 2) = v1.z;
          s_mn(_1{}, g * 4 + 3) = v1.w;
        }
        pt_u4[q_r0 * 16 + sw0_sg32 * 2 + 0] =
            pack8_direct_u4<Element>(make_float4(s_mn(_0{}, 0), s_mn(_0{}, 1), s_mn(_0{}, 2), s_mn(_0{}, 3)),
                                     make_float4(s_mn(_0{}, 4), s_mn(_0{}, 5), s_mn(_0{}, 6), s_mn(_0{}, 7)));
        pt_u4[q_r0 * 16 + sw0_sg32 * 2 + 1] =
            pack8_direct_u4<Element>(make_float4(s_mn(_0{}, 8), s_mn(_0{}, 9), s_mn(_0{}, 10), s_mn(_0{}, 11)),
                                     make_float4(s_mn(_0{}, 12), s_mn(_0{}, 13), s_mn(_0{}, 14), s_mn(_0{}, 15)));
        pt_u4[q_r1 * 16 + sw1_sg32 * 2 + 0] =
            pack8_direct_u4<Element>(make_float4(s_mn(_1{}, 0), s_mn(_1{}, 1), s_mn(_1{}, 2), s_mn(_1{}, 3)),
                                     make_float4(s_mn(_1{}, 4), s_mn(_1{}, 5), s_mn(_1{}, 6), s_mn(_1{}, 7)));
        pt_u4[q_r1 * 16 + sw1_sg32 * 2 + 1] =
            pack8_direct_u4<Element>(make_float4(s_mn(_1{}, 8), s_mn(_1{}, 9), s_mn(_1{}, 10), s_mn(_1{}, 11)),
                                     make_float4(s_mn(_1{}, 12), s_mn(_1{}, 13), s_mn(_1{}, 14), s_mn(_1{}, 15)));
      }
      mp31_lma_wait();
      mutlass::arch::AsyncBarrier::arrive(kBarPtReady);

      mutlass::arch::AsyncTransactionBarrier::wait(kBarDokHiFull, ph);
      {
        int32_t const dA = baseK + 180224 + ws_k_off;
        int32_t const dB = baseK + 98304;
        mute::gemm(mma_s, wrap_sqmma_desc(dA), wrap_sqmma_desc(dB), acc_dp);
        mute::gemm(mma_s, wrap_sqmma_desc(dA + 128), wrap_sqmma_desc(dB + 128), acc_dp);
        fa256_mp31::warpsquad_commit_batch();
      }
      fa256_mp31::warpsquad_wait<1>();

      mutlass::arch::AsyncBarrier::wait(kBarPtReady, ph);
      mutlass::arch::AsyncTransactionBarrier::wait(kBarDomnLoFull, ph);
      mute::gemm(mma_dkv, wrap_sqmma_desc(baseM), wrap_sqmma_desc(baseM + 32768 + ws_m_off), acc_dkv_0);
      fa256_mp31::warpsquad_commit_batch();

      fa256_mp31::warpsquad_wait<1>();
      mutlass::arch::AsyncBarrier::arrive(kBarDokHiEmpty);

      {
        float const nd0 = -del0;
        float const nd1 = -del1;
        dst_u4[q_r0 * 16 + sw0_sg32 * 2 + 0] =
            pack8_direct_u4<Element>(make_float4(s_mn(_0{}, 0) * fmaf(sc, dp_mn(_0{}, 0), nd0),
                                                 s_mn(_0{}, 1) * fmaf(sc, dp_mn(_0{}, 1), nd0),
                                                 s_mn(_0{}, 2) * fmaf(sc, dp_mn(_0{}, 2), nd0),
                                                 s_mn(_0{}, 3) * fmaf(sc, dp_mn(_0{}, 3), nd0)),
                                     make_float4(s_mn(_0{}, 4) * fmaf(sc, dp_mn(_0{}, 4), nd0),
                                                 s_mn(_0{}, 5) * fmaf(sc, dp_mn(_0{}, 5), nd0),
                                                 s_mn(_0{}, 6) * fmaf(sc, dp_mn(_0{}, 6), nd0),
                                                 s_mn(_0{}, 7) * fmaf(sc, dp_mn(_0{}, 7), nd0)));
        dst_u4[q_r0 * 16 + sw0_sg32 * 2 + 1] =
            pack8_direct_u4<Element>(make_float4(s_mn(_0{}, 8) * fmaf(sc, dp_mn(_0{}, 8), nd0),
                                                 s_mn(_0{}, 9) * fmaf(sc, dp_mn(_0{}, 9), nd0),
                                                 s_mn(_0{}, 10) * fmaf(sc, dp_mn(_0{}, 10), nd0),
                                                 s_mn(_0{}, 11) * fmaf(sc, dp_mn(_0{}, 11), nd0)),
                                     make_float4(s_mn(_0{}, 12) * fmaf(sc, dp_mn(_0{}, 12), nd0),
                                                 s_mn(_0{}, 13) * fmaf(sc, dp_mn(_0{}, 13), nd0),
                                                 s_mn(_0{}, 14) * fmaf(sc, dp_mn(_0{}, 14), nd0),
                                                 s_mn(_0{}, 15) * fmaf(sc, dp_mn(_0{}, 15), nd0)));
        dst_u4[q_r1 * 16 + sw1_sg32 * 2 + 0] =
            pack8_direct_u4<Element>(make_float4(s_mn(_1{}, 0) * fmaf(sc, dp_mn(_1{}, 0), nd1),
                                                 s_mn(_1{}, 1) * fmaf(sc, dp_mn(_1{}, 1), nd1),
                                                 s_mn(_1{}, 2) * fmaf(sc, dp_mn(_1{}, 2), nd1),
                                                 s_mn(_1{}, 3) * fmaf(sc, dp_mn(_1{}, 3), nd1)),
                                     make_float4(s_mn(_1{}, 4) * fmaf(sc, dp_mn(_1{}, 4), nd1),
                                                 s_mn(_1{}, 5) * fmaf(sc, dp_mn(_1{}, 5), nd1),
                                                 s_mn(_1{}, 6) * fmaf(sc, dp_mn(_1{}, 6), nd1),
                                                 s_mn(_1{}, 7) * fmaf(sc, dp_mn(_1{}, 7), nd1)));
        dst_u4[q_r1 * 16 + sw1_sg32 * 2 + 1] =
            pack8_direct_u4<Element>(make_float4(s_mn(_1{}, 8) * fmaf(sc, dp_mn(_1{}, 8), nd1),
                                                 s_mn(_1{}, 9) * fmaf(sc, dp_mn(_1{}, 9), nd1),
                                                 s_mn(_1{}, 10) * fmaf(sc, dp_mn(_1{}, 10), nd1),
                                                 s_mn(_1{}, 11) * fmaf(sc, dp_mn(_1{}, 11), nd1)),
                                     make_float4(s_mn(_1{}, 12) * fmaf(sc, dp_mn(_1{}, 12), nd1),
                                                 s_mn(_1{}, 13) * fmaf(sc, dp_mn(_1{}, 13), nd1),
                                                 s_mn(_1{}, 14) * fmaf(sc, dp_mn(_1{}, 14), nd1),
                                                 s_mn(_1{}, 15) * fmaf(sc, dp_mn(_1{}, 15), nd1)));
      }
      mp31_lma_wait();
      mutlass::arch::AsyncBarrier::arrive(kBarDstFull);

      mutlass::arch::AsyncTransactionBarrier::wait(kBarDomnHiFull, ph);
      mute::gemm(mma_dkv, wrap_sqmma_desc(baseM), wrap_sqmma_desc(baseM + 49152 + ws_m_off), acc_dkv_1);
      fa256_mp31::warpsquad_commit_batch();

      fa256_mp31::warpsquad_wait<1>();
      mutlass::arch::AsyncBarrier::arrive(kBarDomnLoEmpty);

      fa256_mp31::warpsquad_wait<0>();
      mutlass::arch::AsyncBarrier::arrive(kBarDomnHiEmpty);
      mutlass::arch::AsyncBarrier::wait(kBarDomnHiEmpty, ph);

      if (tid == 0) {
        mutlass::arch::AsyncTransactionBarrier::expect_transaction(kBarQmnHiFull, kHalfTileBytes);
        Tme3D_B32::copy(&params.desc_q, kBarQmnHiFull, smem.smem_s3.data(), q_x0 + 128, q_off + q_tok0, 0, 128, 64, 1);
      }
      mutlass::arch::AsyncBarrier::arrive(kBarQmnHiFull);

      if (step + 1 < n_steps) {
        int32_t const q_next = q_off + (qb + 1) * 64 + licm_z;
        if (tid == 0) {
          mutlass::arch::AsyncTransactionBarrier::expect_transaction(kBarQkLoFull, kHalfTileBytes);
          Tme3D_B16::copy(&params.desc_q, kBarQkLoFull, smem.smem_s0.data(), q_x0, q_next, 0, 128, 64, 1);
        }
        mutlass::arch::AsyncBarrier::arrive(kBarQkLoFull);
      }

      ph ^= 1u;
    }

    Tensor         dv0_mn = make_tensor(acc_dkv_0.data(), layout_acc_mn(mma_dkv, acc_dkv_0.layout()));
    Tensor         dv1_mn = make_tensor(acc_dkv_1.data(), layout_acc_mn(mma_dkv, acc_dkv_1.layout()));
    Element* const s_dv   = smem.smem_vt_0.data();
    MUTLASS_PRAGMA_UNROLL
    for (int r = 0; r < 8; ++r) {
      int32_t const kr = r_in16 + r * 16;
      MUTLASS_PRAGMA_UNROLL
      for (int c = 0; c < 8; ++c) {
        s_dv[kr * 256 + ws_in_grp * 64 + c * 8 + k_lane]       = f32_to_elem<Element>(dv0_mn(r, c));
        s_dv[kr * 256 + 128 + ws_in_grp * 64 + c * 8 + k_lane] = f32_to_elem<Element>(dv1_mn(r, c));
      }
    }
    mp31_lma_wait();
    mutlass::arch::AsyncBarrier::sync(kBarEpiC0);

    int32_t const c32        = tid & 31;
    int32_t const r8         = tid >> 5;
    bool const    dkv_direct = (params.gqa_ratio == 1);
    int64_t const dkv_base_u4 =
        dkv_direct ? ((int64_t(k_off) * params.H_q + h_q) * 32) : ((int64_t(h_q) * params.total_k + k_off) * 32);
    int64_t const dkv_stride_u4 = dkv_direct ? (int64_t(params.H_q) * 32) : 32LL;
    MUTLASS_PRAGMA_UNROLL
    for (int p = 0; p < 16; ++p) {
      int32_t const kr    = p * 8 + r8;
      int32_t const k_tok = k_tok0 + kr;
      if (k_tok < S_kv_b) {
        uint4 const v = reinterpret_cast<uint4 const*>(s_dv + kr * 256)[c32];
        __stcs(reinterpret_cast<uint4*>(params.ptr_dv) + dkv_base_u4 + int64_t(k_tok) * dkv_stride_u4 + c32, v);
      }
    }
    return;
  }

  {
    int32_t const ltid     = tid - 256;
    int32_t const ws_m_off = ws_in_grp * 128;

    uint32_t ph = 0u;
    MUTLASS_PRAGMA_NO_UNROLL
    for (int32_t step = 0; step < n_steps; ++step) {
      int32_t const qb     = qb_start + step;
      int32_t const q_y    = q_off + qb * 64;
      int32_t const licm_z = (params.B == -999) ? step : 0;
      int32_t const baseM  = dBaseM + licm_z;

      mutlass::arch::AsyncBarrier::wait(kBarQkHiEmpty, ph);
      if (tid == 256) {
        mutlass::arch::AsyncTransactionBarrier::expect_transaction(kBarDomnLoFull, kHalfTileBytes);
        Tme3D_B32::copy(&params.desc_do, kBarDomnLoFull, smem.smem_s2.data(), q_x0, q_y, 0, 128, 64, 1);
      }
      mutlass::arch::AsyncBarrier::arrive(kBarDomnLoFull);

      mutlass::arch::AsyncBarrier::wait(kBarDokHiEmpty, ph);
      if (tid == 256) {
        mutlass::arch::AsyncTransactionBarrier::expect_transaction(kBarDomnHiFull, kHalfTileBytes);
        Tme3D_B32::copy(&params.desc_do, kBarDomnHiFull, smem.smem_s3.data(), q_x0 + 128, q_y, 0, 128, 64, 1);
      }
      mutlass::arch::AsyncBarrier::arrive(kBarDomnHiFull);

      mutlass::arch::AsyncBarrier::wait(kBarDomnLoEmpty, ph);
      if (tid == 256) {
        mutlass::arch::AsyncTransactionBarrier::expect_transaction(kBarQmnLoFull, kHalfTileBytes);
        Tme3D_B32::copy(&params.desc_q, kBarQmnLoFull, smem.smem_s2.data(), q_x0, q_y, 0, 128, 64, 1);
      }
      mutlass::arch::AsyncBarrier::arrive(kBarQmnLoFull);

      mutlass::arch::AsyncBarrier::wait(kBarDstFull, ph);
      mutlass::arch::AsyncTransactionBarrier::wait(kBarQmnLoFull, ph);
      mute::gemm(mma_dkv, wrap_sqmma_desc(baseM + 16384), wrap_sqmma_desc(baseM + 32768 + ws_m_off), acc_dkv_0);
      fa256_mp31::warpsquad_commit_batch();

      mutlass::arch::AsyncTransactionBarrier::wait(kBarQmnHiFull, ph);
      mute::gemm(mma_dkv, wrap_sqmma_desc(baseM + 16384), wrap_sqmma_desc(baseM + 49152 + ws_m_off), acc_dkv_1);
      fa256_mp31::warpsquad_commit_batch();

      fa256_mp31::warpsquad_wait<0>();
      if (step + 1 < n_steps) {
        int32_t const q_next = q_off + (qb + 1) * 64 + licm_z;
        mutlass::arch::AsyncBarrier::arrive(kBarS13FreeC1);
        mutlass::arch::AsyncBarrier::wait(kBarS13FreeC1, ph);
        if (tid == 256) {
          mutlass::arch::AsyncTransactionBarrier::expect_transaction(kBarQkHiFull, kHalfTileBytes);
          Tme3D_B16::copy(&params.desc_q, kBarQkHiFull, smem.smem_s2.data(), q_x0 + 128, q_next, 0, 128, 64, 1);
          mutlass::arch::AsyncTransactionBarrier::expect_transaction(kBarDokLoFull, kHalfTileBytes);
          Tme3D_B16::copy(&params.desc_do, kBarDokLoFull, smem.smem_s1.data(), q_x0, q_next, 0, 128, 64, 1);
          mutlass::arch::AsyncTransactionBarrier::expect_transaction(kBarDokHiFull, kHalfTileBytes);
          Tme3D_B16::copy(&params.desc_do, kBarDokHiFull, smem.smem_s3.data(), q_x0 + 128, q_next, 0, 128, 64, 1);
        }
        mutlass::arch::AsyncBarrier::arrive(kBarQkHiFull);
        mutlass::arch::AsyncBarrier::arrive(kBarDokLoFull);
        mutlass::arch::AsyncBarrier::arrive(kBarDokHiFull);
      }

      ph ^= 1u;
    }

    Tensor         dk0_mn = make_tensor(acc_dkv_0.data(), layout_acc_mn(mma_dkv, acc_dkv_0.layout()));
    Tensor         dk1_mn = make_tensor(acc_dkv_1.data(), layout_acc_mn(mma_dkv, acc_dkv_1.layout()));
    Element* const s_dk   = smem.smem_kt_0.data();
    MUTLASS_PRAGMA_UNROLL
    for (int r = 0; r < 8; ++r) {
      int32_t const kr = r_in16 + r * 16;
      MUTLASS_PRAGMA_UNROLL
      for (int c = 0; c < 8; ++c) {
        s_dk[kr * 256 + ws_in_grp * 64 + c * 8 + k_lane]       = f32_to_elem<Element>(dk0_mn(r, c));
        s_dk[kr * 256 + 128 + ws_in_grp * 64 + c * 8 + k_lane] = f32_to_elem<Element>(dk1_mn(r, c));
      }
    }
    mp31_lma_wait();
    mutlass::arch::AsyncBarrier::sync(kBarEpiC1);

    int32_t const c32        = ltid & 31;
    int32_t const r8         = ltid >> 5;
    bool const    dkv_direct = (params.gqa_ratio == 1);
    int64_t const dkv_base_u4 =
        dkv_direct ? ((int64_t(k_off) * params.H_q + h_q) * 32) : ((int64_t(h_q) * params.total_k + k_off) * 32);
    int64_t const dkv_stride_u4 = dkv_direct ? (int64_t(params.H_q) * 32) : 32LL;
    MUTLASS_PRAGMA_UNROLL
    for (int p = 0; p < 16; ++p) {
      int32_t const kr    = p * 8 + r8;
      int32_t const k_tok = k_tok0 + kr;
      if (k_tok < S_kv_b) {
        uint4 const v = reinterpret_cast<uint4 const*>(s_dk + kr * 256)[c32];
        __stcs(reinterpret_cast<uint4*>(params.ptr_dk) + dkv_base_u4 + int64_t(k_tok) * dkv_stride_u4 + c32, v);
      }
    }
  }
}

template <class Element>
struct VarlenDqParams {
  MUtensorDescriptor desc_k;
  MUtensorDescriptor desc_v;

  Element const* ptr_q;
  Element const* ptr_do;
  Element const* ptr_k;
  float const*   ptr_lse_log2;
  float const*   ptr_delta_s;
  Element*       ptr_dq;

  int32_t const* cu_seqlens_q;
  int32_t const* cu_seqlens_k;

  int32_t B, H_q, H_kv, gqa_ratio;
  int32_t total_q, total_k;
  int32_t N_q128_max;
  int32_t head_group, q_chunk, tail_chunk;
  float   softmax_scale;
  float   softmax_scale_log2;
};

template <class Element, bool IsCausal>
__global__ __launch_bounds__(640, 1) void split_dq_varlen_kernel(__grid_constant__ VarlenDqParams<Element> const p) {
  using Sel              = VarlenSel<Element>;
  using SmemAtom128x128K = mute::MP31::SQMMA::Layout_SL256_SS256_SG16_Atom<128, 128, Element, TCE::Major::K>;
  using SmemAtom64x128K  = mute::MP31::SQMMA::Layout_SL256_SS256_SG16_Atom<64, 128, Element, TCE::Major::K>;
  using SmemAtom128x64K  = mute::MP31::SQMMA::Layout_SL256_SS256_SG16_Atom<128, 64, Element, TCE::Major::K>;
  using SmemAtom128x64M  = mute::MP31::SQMMA::Layout_SL256_SS256_SG32_Atom<128, 64, Element, TCE::Major::MN>;
  using TiledMma_S_dP = decltype(make_tiled_mma(MMA_Atom<typename Sel::Op_64x64x64_KK>{}, Layout<Shape<_2, _1, _1>>{}));
  using TiledMma_dQ   = decltype(make_tiled_mma(MMA_Atom<typename Sel::Op_128x128_KM>{}, Layout<Shape<_1, _1, _1>>{}));
  constexpr int kTileBytes = 64 * 128 * int(sizeof(Element));

  struct alignas(4096) SharedStorage {
    mute::array_aligned<Element, 128 * 128, 4096> smem_q0;
    mute::array_aligned<Element, 128 * 128, 4096> smem_q1;
    mute::array_aligned<Element, 128 * 128, 4096> smem_do0;
    mute::array_aligned<Element, 128 * 128, 4096> smem_do1;
    mute::array_aligned<Element, 128 * 64, 4096>  smem_ds;
    mute::array_aligned<Element, 64 * 128, 4096>  smem_buf0;
    mute::array_aligned<Element, 64 * 128, 4096>  smem_buf1;
    mute::array_aligned<Element, 64 * 128, 4096>  smem_buf2;
  };
  static_assert(sizeof(SharedStorage) == 196608, "dQ SMEM must be 192 KiB");

  extern __shared__ __align__(4096) uint8_t smem_raw[];
  SharedStorage&                            smem = *reinterpret_cast<SharedStorage*>(smem_raw);

  mutlass::arch::allocate_async_barriers(19);
  constexpr uint32_t kBarKt0Ready    = 1;
  constexpr uint32_t kBarKt1Ready    = 2;
  constexpr uint32_t kBarVt0Ready    = 3;
  constexpr uint32_t kBarVt1Ready    = 4;
  constexpr uint32_t kBarK0Ready     = 5;
  constexpr uint32_t kBarK1Ready     = 6;
  constexpr uint32_t kBarKt0Free     = 7;
  constexpr uint32_t kBarKt1Free     = 8;
  constexpr uint32_t kBarVt0C0Free   = 9;
  constexpr uint32_t kBarVt0ProdSync = 10;
  constexpr uint32_t kBarVt1Free     = 11;
  constexpr uint32_t kBarK0C0Free    = 12;
  constexpr uint32_t kBarVt0C1Free   = 13;
  constexpr uint32_t kBarDsReady     = 14;
  constexpr uint32_t kBarDsFree      = 15;
  constexpr uint32_t kBarEpiWs2      = 16;
  constexpr uint32_t kBarEpiWs3      = 17;
  constexpr uint32_t kBarK1Free      = 18;

  int32_t const tid  = int32_t(threadIdx.x);
  int32_t const BH_q = p.B * p.H_q;
  int32_t const bid  = int32_t(blockIdx.x);
  int32_t       qb, bh_q;

  if constexpr (IsCausal) {
    int32_t const qc         = p.q_chunk;
    int32_t const tail_start = max(0, p.N_q128_max - p.tail_chunk);
    int32_t const main_ctas  = tail_start * BH_q;
    int32_t       r_qb;
    if (bid >= main_ctas) {
      int32_t const rem = bid - main_ctas;
      r_qb              = tail_start + (rem / BH_q);
      bh_q              = rem - (r_qb - tail_start) * BH_q;
    } else {
      int32_t const chunk_ctas = qc * BH_q;
      int32_t const chunk_id   = bid / chunk_ctas;
      int32_t const in_chunk   = bid - chunk_id * chunk_ctas;
      int32_t const q_c0       = chunk_id * qc;
      int32_t const qc_cur     = min(qc, tail_start - q_c0);
      int32_t const hg         = p.head_group;
      int32_t const grp_sz     = hg * qc_cur;
      int32_t const grp_id     = in_chunk / grp_sz;
      int32_t const in_grp     = in_chunk - grp_id * grp_sz;
      int32_t const h0         = grp_id * hg;
      int32_t const h_cnt      = min(hg, BH_q - h0);
      int32_t const q_loc      = in_grp / h_cnt;
      bh_q                     = h0 + (in_grp - q_loc * h_cnt);
      r_qb                     = q_c0 + q_loc;
    }
    qb = p.N_q128_max - 1 - r_qb;
  } else {
    int32_t const hg     = p.head_group;
    int32_t const grp_sz = hg * p.N_q128_max;
    int32_t const grp_id = bid / grp_sz;
    int32_t const in_grp = bid - grp_id * grp_sz;
    int32_t const h0     = grp_id * hg;
    int32_t const h_cnt  = min(hg, BH_q - h0);
    qb                   = in_grp / h_cnt;
    bh_q                 = h0 + (in_grp - qb * h_cnt);
  }

  int32_t const b      = bh_q / p.H_q;
  int32_t const h_q    = bh_q - b * p.H_q;
  int32_t const h_kv   = h_q / p.gqa_ratio;
  int32_t const q_tok0 = qb * 128;

  int32_t const q_off  = p.cu_seqlens_q[b];
  int32_t const S_q_b  = p.cu_seqlens_q[b + 1] - q_off;
  int32_t const k_off  = p.cu_seqlens_k[b];
  int32_t const S_kv_b = p.cu_seqlens_k[b + 1] - k_off;

  if (q_tok0 >= S_q_b) return;

  int32_t const N_kv64_b     = (S_kv_b + 63) / 64;
  int32_t const causal_shift = S_kv_b - S_q_b;
  int32_t       kb_end       = N_kv64_b;
  if constexpr (IsCausal) {
    int32_t const q_max = min(q_tok0 + 127, S_q_b - 1);
    int32_t const k_max = min(S_kv_b - 1, q_max + causal_shift);
    kb_end              = (k_max >= 0) ? ((k_max + 64) >> 6) : 0;
    if (kb_end > N_kv64_b) kb_end = N_kv64_b;
  }

  int64_t const dq_base_u4   = (int64_t(q_off) * p.H_q + h_q) * 32;
  int64_t const dq_stride_u4 = int64_t(p.H_q) * 32;

  if (kb_end <= 0) {
    uint4 const z4 = make_uint4(0u, 0u, 0u, 0u);
    for (int32_t idx = tid; idx < 128 * 32; idx += 640) {
      int32_t const r = idx >> 5, c = idx & 31, row = q_tok0 + r;
      if (row < S_q_b) {
        __stcs(reinterpret_cast<uint4*>(p.ptr_dq) + dq_base_u4 + int64_t(row) * dq_stride_u4 + c, z4);
      }
    }
    return;
  }

  Tensor sQ0    = make_tensor(make_smem_ptr(smem.smem_q0.data()), SmemAtom128x128K{});
  Tensor sQ1    = make_tensor(make_smem_ptr(smem.smem_q1.data()), SmemAtom128x128K{});
  Tensor sdO0   = make_tensor(make_smem_ptr(smem.smem_do0.data()), SmemAtom128x128K{});
  Tensor sdO1   = make_tensor(make_smem_ptr(smem.smem_do1.data()), SmemAtom128x128K{});
  Tensor sdS    = make_tensor(make_smem_ptr(smem.smem_ds.data()), SmemAtom128x64K{});
  Tensor sBuf0K = make_tensor(make_smem_ptr(smem.smem_buf0.data()), SmemAtom64x128K{});
  Tensor sBuf1K = make_tensor(make_smem_ptr(smem.smem_buf1.data()), SmemAtom64x128K{});
  Tensor sK32_0 = make_tensor(make_smem_ptr(smem.smem_buf0.data()), SmemAtom128x64M{});
  Tensor sK32_1 = make_tensor(make_smem_ptr(smem.smem_buf2.data()), SmemAtom128x64M{});

  if (tid == 0) {
    mutlass::arch::AsyncTransactionBarrier::init(kBarKt0Ready, 1, 0);
    mutlass::arch::AsyncTransactionBarrier::init(kBarKt1Ready, 1, 0);
    mutlass::arch::AsyncTransactionBarrier::init(kBarVt0Ready, 1, 0);
    mutlass::arch::AsyncTransactionBarrier::init(kBarVt1Ready, 1, 0);
    mutlass::arch::AsyncBarrier::init(kBarK0Ready, 4, 0);
    mutlass::arch::AsyncBarrier::init(kBarK1Ready, 4, 0);
    mutlass::arch::AsyncBarrier::init(kBarKt0Free, 8, 0);
    mutlass::arch::AsyncBarrier::init(kBarKt1Free, 8, 0);
    mutlass::arch::AsyncBarrier::init(kBarVt0C0Free, 8, 0);
    mutlass::arch::AsyncBarrier::init(kBarVt0ProdSync, 4, 0);
    mutlass::arch::AsyncBarrier::init(kBarVt1Free, 8, 0);
    mutlass::arch::AsyncBarrier::init(kBarK0C0Free, 8, 0);
    mutlass::arch::AsyncBarrier::init(kBarVt0C1Free, 4, 0);
    mutlass::arch::AsyncBarrier::init(kBarDsReady, 8, 0);
    mutlass::arch::AsyncBarrier::init(kBarDsFree, 8, 0);
    mutlass::arch::AsyncBarrier::init(kBarEpiWs2, 4, 0);
    mutlass::arch::AsyncBarrier::init(kBarEpiWs3, 4, 0);
    mutlass::arch::AsyncBarrier::init(kBarK1Free, 4, 0);
  }

  {
    int64_t const        q_head_off   = (int64_t(q_off) * p.H_q + h_q) * 256;
    int64_t const        q_row_stride = int64_t(p.H_q) * 256;
    Element const* const q_base       = p.ptr_q + q_head_off;
    Element const* const do_base      = p.ptr_do + q_head_off;
    uint4 const          z4           = make_uint4(0u, 0u, 0u, 0u);
    bool const           full_q       = (q_tok0 + 128 <= S_q_b);
    for (int32_t idx = tid; idx < 128 * 32; idx += 640) {
      int32_t const r = idx >> 5, vec32 = idx & 31, q_tok = q_tok0 + r;
      uint4         qv = z4, dov = z4;
      if (full_q || (q_tok < S_q_b)) {
        int64_t const goff = int64_t(q_tok) * q_row_stride + vec32 * 8;
        qv                 = *reinterpret_cast<uint4 const*>(q_base + goff);
        dov                = *reinterpret_cast<uint4 const*>(do_base + goff);
      }
      if (vec32 < 16) {
        *reinterpret_cast<uint4*>(&sQ0(r, vec32 * 8))  = qv;
        *reinterpret_cast<uint4*>(&sdO0(r, vec32 * 8)) = dov;
      } else {
        *reinterpret_cast<uint4*>(&sQ1(r, (vec32 - 16) * 8))  = qv;
        *reinterpret_cast<uint4*>(&sdO1(r, (vec32 - 16) * 8)) = dov;
      }
    }
  }
  __syncthreads_lm();

  int32_t const k_x0 = h_kv * 256;

  // ROLE 3: PRODUCER (tid 512..639) — pure 1-warp TME feeder (zero SMEM read/write race!)
  if (tid >= 512) {
    int32_t const p_lane = tid - 512;
    if (p_lane < 32) {
      mutlass::arch::AsyncTransactionBarrier::arrive_and_expect_tx(kBarKt0Ready, kTileBytes);
      Tme3D_B16::copy(&p.desc_k, kBarKt0Ready, smem.smem_buf0.data(), k_x0, k_off, 0, 128, 64, 1);
      mutlass::arch::AsyncTransactionBarrier::arrive_and_expect_tx(kBarKt1Ready, kTileBytes);
      Tme3D_B16::copy(&p.desc_k, kBarKt1Ready, smem.smem_buf1.data(), k_x0 + 128, k_off, 0, 128, 64, 1);
      mutlass::arch::AsyncBarrier::wait(kBarVt0C0Free, 0u);
      mutlass::arch::AsyncBarrier::wait(kBarVt1Free, 0u);

      uint32_t ph = 0u;
      MUTLASS_PRAGMA_NO_UNROLL
      for (int32_t kb = 0; kb < kb_end; ++kb) {
        int32_t const k_cur  = k_off + kb * 64;
        int32_t const k_next = k_off + ((kb + 1 < kb_end) ? (kb * 64 + 64) : (kb * 64));

        mutlass::arch::AsyncTransactionBarrier::arrive_and_expect_tx(kBarVt1Ready, kTileBytes);
        Tme3D_B16::copy(&p.desc_v, kBarVt1Ready, smem.smem_buf1.data(), k_x0 + 128, k_cur, 0, 128, 64, 1);

        mutlass::arch::AsyncBarrier::wait(kBarVt0C1Free, ph);
        mutlass::arch::AsyncTransactionBarrier::arrive_and_expect_tx(kBarVt0Ready, kTileBytes);
        Tme3D_B16::copy(&p.desc_v, kBarVt0Ready, smem.smem_buf0.data(), k_x0, k_cur, 0, 128, 64, 1);

        mutlass::arch::AsyncBarrier::wait(kBarKt1Free, ph);
        mutlass::arch::AsyncTransactionBarrier::arrive_and_expect_tx(kBarKt1Ready, kTileBytes);
        Tme3D_B16::copy(&p.desc_k, kBarKt1Ready, smem.smem_buf1.data(), k_x0 + 128, k_next, 0, 128, 64, 1);

        mutlass::arch::AsyncBarrier::wait(kBarKt0Free, ph);
        mutlass::arch::AsyncTransactionBarrier::arrive_and_expect_tx(kBarKt0Ready, kTileBytes);
        Tme3D_B16::copy(&p.desc_k, kBarKt0Ready, smem.smem_buf0.data(), k_x0, k_next, 0, 128, 64, 1);

        mutlass::arch::AsyncBarrier::wait(kBarVt1Free, ph ^ 1u);
        ph ^= 1u;
      }
    }
    return;
  }

  // ROLE 1: C0 (tid 0..255) — safe 1x loop for arbitrary odd/even kb_end per sequence
  if (tid < 256) {
    int32_t const ws_id   = tid >> 7;
    int32_t const lane128 = tid & 127;
    int32_t const r_in16  = lane128 >> 3;
    int32_t const k_lane  = lane128 & 7;

    TiledMma_S_dP mma_s;
    auto          thr_s = mma_s.get_thread_slice(tid);

    Tensor tSrQ0  = thr_s.partition_fragment_A(sQ0);
    Tensor tSrQ1  = thr_s.partition_fragment_A(sQ1);
    Tensor tSrdO0 = thr_s.partition_fragment_A(sdO0);
    Tensor tSrdO1 = thr_s.partition_fragment_A(sdO1);
    Tensor tSrB0  = thr_s.partition_fragment_B(sBuf0K);
    Tensor tSrB1  = thr_s.partition_fragment_B(sBuf1K);

    int32_t const loc_r0 = ws_id * 64 + r_in16;
    int32_t const qt0    = q_tok0 + loc_r0 + 0;
    int32_t const qt1    = q_tok0 + loc_r0 + 16;
    int32_t const qt2    = q_tok0 + loc_r0 + 32;
    int32_t const qt3    = q_tok0 + loc_r0 + 48;

    float const* const lse_bh = p.ptr_lse_log2 + int64_t(h_q) * p.total_q + q_off;
    float const* const del_bh = p.ptr_delta_s + int64_t(h_q) * p.total_q + q_off;
    int32_t const      sq_m1  = S_q_b - 1;

    float const lse0 = (qt0 < S_q_b) ? lse_bh[min(qt0, sq_m1)] : 1e30f;
    float const lse1 = (qt1 < S_q_b) ? lse_bh[min(qt1, sq_m1)] : 1e30f;
    float const lse2 = (qt2 < S_q_b) ? lse_bh[min(qt2, sq_m1)] : 1e30f;
    float const lse3 = (qt3 < S_q_b) ? lse_bh[min(qt3, sq_m1)] : 1e30f;

    float const del0 = (qt0 < S_q_b) ? del_bh[min(qt0, sq_m1)] : 0.0f;
    float const del1 = (qt1 < S_q_b) ? del_bh[min(qt1, sq_m1)] : 0.0f;
    float const del2 = (qt2 < S_q_b) ? del_bh[min(qt2, sq_m1)] : 0.0f;
    float const del3 = (qt3 < S_q_b) ? del_bh[min(qt3, sq_m1)] : 0.0f;

    int32_t const lim0 = IsCausal ? min(S_kv_b - 1, qt0 + causal_shift) : (S_kv_b - 1);
    int32_t const lim1 = IsCausal ? min(S_kv_b - 1, qt1 + causal_shift) : (S_kv_b - 1);
    int32_t const lim2 = IsCausal ? min(S_kv_b - 1, qt2 + causal_shift) : (S_kv_b - 1);
    int32_t const lim3 = IsCausal ? min(S_kv_b - 1, qt3 + causal_shift) : (S_kv_b - 1);

    Tensor acc_s0 = partition_fragment_C(mma_s, Shape<_128, _64>{});
    Tensor acc_dp = partition_fragment_C(mma_s, Shape<_128, _64>{});
    Tensor acc_s1 = partition_fragment_C(mma_s, Shape<_128, _64>{});
    Tensor s0_mn  = make_tensor(acc_s0.data(), layout_acc_mn(mma_s, acc_s0.layout()));
    Tensor dp_mn  = make_tensor(acc_dp.data(), layout_acc_mn(mma_s, acc_dp.layout()));

    float const sc      = p.softmax_scale;
    float const sc_log2 = p.softmax_scale_log2;

    mutlass::arch::AsyncTransactionBarrier::wait(kBarKt0Ready, 0u);
    mma_s.accumulate_ = MP31::SQMMA::ScaleOut::Zero;
    mute::gemm(mma_s, tSrQ0(_, _, _0{}), tSrB0(_, _, _0{}), acc_s0);
    mma_s.accumulate_ = MP31::SQMMA::ScaleOut::One;
    mute::gemm(mma_s, tSrQ0(_, _, _1{}), tSrB0(_, _, _1{}), acc_s0);
    fa256_mp31::warpsquad_commit_batch();
    fa256_mp31::warpsquad_wait<0>();
    mutlass::arch::AsyncBarrier::arrive(kBarVt0C0Free);

    mutlass::arch::AsyncTransactionBarrier::wait(kBarKt1Ready, 0u);
    mute::gemm(mma_s, tSrQ1(_, _, _0{}), tSrB1(_, _, _0{}), acc_s0);
    mute::gemm(mma_s, tSrQ1(_, _, _1{}), tSrB1(_, _, _1{}), acc_s0);
    fa256_mp31::warpsquad_commit_batch();
    fa256_mp31::warpsquad_wait<0>();
    mutlass::arch::AsyncBarrier::arrive(kBarVt1Free);

    uint32_t ph = 0u;
    MUTLASS_PRAGMA_NO_UNROLL
    for (int32_t kb = 0; kb < kb_end; ++kb) {
      int32_t const k_str8_0 = kb * 64 + k_lane;

      mutlass::arch::AsyncTransactionBarrier::wait(kBarVt1Ready, ph);
      mma_s.accumulate_ = MP31::SQMMA::ScaleOut::Zero;
      mute::gemm(mma_s, tSrdO1(_, _, _0{}), tSrB1(_, _, _0{}), acc_dp);
      mma_s.accumulate_ = MP31::SQMMA::ScaleOut::One;
      mute::gemm(mma_s, tSrdO1(_, _, _1{}), tSrB1(_, _, _1{}), acc_dp);
      fa256_mp31::warpsquad_commit_batch();

      auto exp2_s_row = [&](auto r_idx, float lse_v, int32_t lim) {
        float4 const nlse = make_float4(-lse_v, -lse_v, -lse_v, -lse_v);
        float4       lo   = b4_fma_svv(
            sc_log2, make_float4(s0_mn(r_idx, _0{}), s0_mn(r_idx, _1{}), s0_mn(r_idx, _2{}), s0_mn(r_idx, _3{})), nlse);
        float4 hi = b4_fma_svv(
            sc_log2, make_float4(s0_mn(r_idx, _4{}), s0_mn(r_idx, _5{}), s0_mn(r_idx, _6{}), s0_mn(r_idx, _7{})), nlse);
        lo = mask_le_lim4_s8(lo, k_str8_0, lim);
        hi = mask_le_lim4_s8(hi, k_str8_0 + 32, lim);
        mute::fast_exp2(lo, lo);
        mute::fast_exp2(hi, hi);
        s0_mn(r_idx, _0{}) = lo.x;
        s0_mn(r_idx, _1{}) = lo.y;
        s0_mn(r_idx, _2{}) = lo.z;
        s0_mn(r_idx, _3{}) = lo.w;
        s0_mn(r_idx, _4{}) = hi.x;
        s0_mn(r_idx, _5{}) = hi.y;
        s0_mn(r_idx, _6{}) = hi.z;
        s0_mn(r_idx, _7{}) = hi.w;
      };
      exp2_s_row(_0{}, lse0, lim0);
      exp2_s_row(_1{}, lse1, lim1);
      exp2_s_row(_2{}, lse2, lim2);
      exp2_s_row(_3{}, lse3, lim3);

      fa256_mp31::warpsquad_wait<0>();
      mutlass::arch::AsyncBarrier::arrive(kBarKt1Free);

      mutlass::arch::AsyncTransactionBarrier::wait(kBarVt0Ready, ph);
      mute::gemm(mma_s, tSrdO0(_, _, _0{}), tSrB0(_, _, _0{}), acc_dp);
      mute::gemm(mma_s, tSrdO0(_, _, _1{}), tSrB0(_, _, _1{}), acc_dp);
      fa256_mp31::warpsquad_commit_batch();
      fa256_mp31::warpsquad_wait<0>();
      mutlass::arch::AsyncBarrier::arrive(kBarKt0Free);

      mutlass::arch::AsyncTransactionBarrier::wait(kBarKt1Ready, ph ^ 1u);
      mma_s.accumulate_ = MP31::SQMMA::ScaleOut::Zero;
      mute::gemm(mma_s, tSrQ1(_, _, _0{}), tSrB1(_, _, _0{}), acc_s1);
      mma_s.accumulate_ = MP31::SQMMA::ScaleOut::One;
      mute::gemm(mma_s, tSrQ1(_, _, _1{}), tSrB1(_, _, _1{}), acc_s1);
      fa256_mp31::warpsquad_commit_batch();

      auto compute_ds_row = [&](auto r_idx, float del_v) {
        float4 const nd = make_float4(-del_v, -del_v, -del_v, -del_v);
        float4       lo = b4_mul_vv(
            make_float4(s0_mn(r_idx, _0{}), s0_mn(r_idx, _1{}), s0_mn(r_idx, _2{}), s0_mn(r_idx, _3{})),
            b4_fma_svv(
                sc, make_float4(dp_mn(r_idx, _0{}), dp_mn(r_idx, _1{}), dp_mn(r_idx, _2{}), dp_mn(r_idx, _3{})), nd));
        float4 hi = b4_mul_vv(
            make_float4(s0_mn(r_idx, _4{}), s0_mn(r_idx, _5{}), s0_mn(r_idx, _6{}), s0_mn(r_idx, _7{})),
            b4_fma_svv(
                sc, make_float4(dp_mn(r_idx, _4{}), dp_mn(r_idx, _5{}), dp_mn(r_idx, _6{}), dp_mn(r_idx, _7{})), nd));
        dp_mn(r_idx, _0{}) = lo.x;
        dp_mn(r_idx, _1{}) = lo.y;
        dp_mn(r_idx, _2{}) = lo.z;
        dp_mn(r_idx, _3{}) = lo.w;
        dp_mn(r_idx, _4{}) = hi.x;
        dp_mn(r_idx, _5{}) = hi.y;
        dp_mn(r_idx, _6{}) = hi.z;
        dp_mn(r_idx, _7{}) = hi.w;
      };
      compute_ds_row(_0{}, del0);
      compute_ds_row(_1{}, del1);
      compute_ds_row(_2{}, del2);
      compute_ds_row(_3{}, del3);

      fa256_mp31::warpsquad_wait<0>();
      mutlass::arch::AsyncBarrier::arrive(kBarVt1Free);

      mutlass::arch::AsyncTransactionBarrier::wait(kBarKt0Ready, ph ^ 1u);
      mute::gemm(mma_s, tSrQ0(_, _, _0{}), tSrB0(_, _, _0{}), acc_s1);
      mute::gemm(mma_s, tSrQ0(_, _, _1{}), tSrB0(_, _, _1{}), acc_s1);
      fa256_mp31::warpsquad_commit_batch();

      mutlass::arch::AsyncBarrier::wait(kBarDsFree, ph ^ 1u);
      auto store_ds_row = [&](auto r_idx, int32_t r_off) {
        *reinterpret_cast<uint4*>(&sdS(loc_r0 + r_off, k_lane * 8)) = pack8_direct_u4<Element>(
            make_float4(dp_mn(r_idx, _0{}), dp_mn(r_idx, _1{}), dp_mn(r_idx, _2{}), dp_mn(r_idx, _3{})),
            make_float4(dp_mn(r_idx, _4{}), dp_mn(r_idx, _5{}), dp_mn(r_idx, _6{}), dp_mn(r_idx, _7{})));
      };
      store_ds_row(_0{}, 0);
      store_ds_row(_1{}, 16);
      store_ds_row(_2{}, 32);
      store_ds_row(_3{}, 48);
      fa256_mp31::warpsquad_wait<0>();
      mp31_lma_wait();
      mutlass::arch::AsyncBarrier::arrive(kBarDsReady);
      mutlass::arch::AsyncBarrier::arrive(kBarK0C0Free);

      MUTLASS_PRAGMA_UNROLL
      for (int i = 0; i < size(acc_s0); ++i) acc_s0(i) = acc_s1(i);
      ph ^= 1u;
    }
    return;
  }

  // ROLE 2: WS2 (d=0..127) & WS3 (d=128..255)
  {
    int32_t const is_ws3  = (tid - 256) >> 7;
    int32_t const lane128 = tid & 127;
    int32_t const r_in16  = lane128 >> 3;
    int32_t const k_lane  = lane128 & 7;

    TiledMma_dQ mma_dq;
    auto        thr_dq = mma_dq.get_thread_slice(lane128);
    Tensor      tQrdS  = thr_dq.partition_fragment_A(sdS);
    Tensor      acc_dq = partition_fragment_C(mma_dq, Shape<_128, _128>{});
    clear(acc_dq);

    if (is_ws3 == 0) {
      mutlass::arch::AsyncBarrier::arrive(kBarVt0C1Free);
      Tensor               tQrK0         = thr_dq.partition_fragment_B(sK32_0);
      int64_t const        kv_head_off   = (int64_t(k_off) * p.H_kv + h_kv) * 256;
      int64_t const        kv_row_stride = int64_t(p.H_kv) * 256;
      Element const* const k_base        = p.ptr_k + kv_head_off;
      uint4 const          z4            = make_uint4(0u, 0u, 0u, 0u);
      int32_t const        d_vec         = lane128 & 15;
      int32_t const        k_sub         = lane128 >> 4;
      uint32_t             ph            = 0u;
      MUTLASS_PRAGMA_NO_UNROLL
      for (int32_t kb = 0; kb < kb_end; ++kb) {
        int32_t const k_tok0  = kb * 64;
        bool const    full_kb = (k_tok0 + 64 <= S_kv_b);
        uint4         kv_reg[8];
        MUTLASS_PRAGMA_UNROLL
        for (int it = 0; it < 8; ++it) {
          int32_t const dst_k  = it * 8 + k_sub;
          int32_t const orig_k = ((dst_k & 7) << 3) + (dst_k >> 3);
          int32_t const k_tok  = k_tok0 + orig_k;
          kv_reg[it]           = (full_kb || (k_tok < S_kv_b))
                                     ? *reinterpret_cast<uint4 const*>(k_base + int64_t(k_tok) * kv_row_stride + d_vec * 8)
                                     : z4;
        }
        mutlass::arch::AsyncBarrier::wait(kBarK0C0Free, ph);
        MUTLASS_PRAGMA_UNROLL
        for (int it = 0; it < 8; ++it) {
          *reinterpret_cast<uint4*>(&sK32_0(d_vec * 8, it * 8 + k_sub)) = kv_reg[it];
        }
        mp31_lma_wait();
        mutlass::arch::AsyncBarrier::arrive(kBarK0Ready);
        mutlass::arch::AsyncBarrier::wait(kBarK0Ready, ph);

        mutlass::arch::AsyncBarrier::wait(kBarDsReady, ph);
        mute::gemm(mma_dq, tQrdS, tQrK0, acc_dq);
        fa256_mp31::warpsquad_commit_batch();
        fa256_mp31::warpsquad_wait<0>();
        mutlass::arch::AsyncBarrier::arrive(kBarVt0C1Free);
        mutlass::arch::AsyncBarrier::arrive(kBarDsFree);
        ph ^= 1u;
      }
    } else {
      Tensor               tQrK1         = thr_dq.partition_fragment_B(sK32_1);
      int64_t const        kv_head_off   = (int64_t(k_off) * p.H_kv + h_kv) * 256;
      int64_t const        kv_row_stride = int64_t(p.H_kv) * 256;
      Element const* const k_base        = p.ptr_k + kv_head_off + 128;
      uint4 const          z4            = make_uint4(0u, 0u, 0u, 0u);
      int32_t const        d_vec         = lane128 & 15;
      int32_t const        k_sub         = lane128 >> 4;
      uint32_t             ph            = 0u;
      MUTLASS_PRAGMA_NO_UNROLL
      for (int32_t kb = 0; kb < kb_end; ++kb) {
        int32_t const k_tok0  = kb * 64;
        bool const    full_kb = (k_tok0 + 64 <= S_kv_b);
        uint4         kv_reg[8];
        MUTLASS_PRAGMA_UNROLL
        for (int it = 0; it < 8; ++it) {
          int32_t const dst_k  = it * 8 + k_sub;
          int32_t const orig_k = ((dst_k & 7) << 3) + (dst_k >> 3);
          int32_t const k_tok  = k_tok0 + orig_k;
          kv_reg[it]           = (full_kb || (k_tok < S_kv_b))
                                     ? *reinterpret_cast<uint4 const*>(k_base + int64_t(k_tok) * kv_row_stride + d_vec * 8)
                                     : z4;
        }
        mutlass::arch::AsyncBarrier::wait(kBarK0C0Free, ph);
        MUTLASS_PRAGMA_UNROLL
        for (int it = 0; it < 8; ++it) {
          *reinterpret_cast<uint4*>(&sK32_1(d_vec * 8, it * 8 + k_sub)) = kv_reg[it];
        }
        mp31_lma_wait();
        mutlass::arch::AsyncBarrier::arrive(kBarK1Ready);
        mutlass::arch::AsyncBarrier::wait(kBarK1Ready, ph);

        mutlass::arch::AsyncBarrier::wait(kBarDsReady, ph);
        mute::gemm(mma_dq, tQrdS, tQrK1, acc_dq);
        fa256_mp31::warpsquad_commit_batch();
        fa256_mp31::warpsquad_wait<0>();
        mutlass::arch::AsyncBarrier::arrive(kBarDsFree);
        ph ^= 1u;
      }
    }

    Element* const s_out = (is_ws3 == 0) ? smem.smem_do0.data() : smem.smem_do1.data();
    Tensor         mn    = make_tensor(acc_dq.data(), layout_acc_mn(mma_dq, acc_dq.layout()));
    MUTLASS_PRAGMA_UNROLL
    for (int i = 0; i < 8; ++i) {
      int32_t const qr = i * 16 + r_in16;
      MUTLASS_PRAGMA_UNROLL
      for (int j = 0; j < 16; ++j) {
        s_out[qr * 128 + j * 8 + k_lane] = f32_to_elem<Element>(mn(i, j));
      }
    }
    mp31_lma_wait();
    mutlass::arch::AsyncBarrier::sync(is_ws3 == 0 ? kBarEpiWs2 : kBarEpiWs3);

    int32_t const c16         = lane128 & 15;
    int32_t const r8          = lane128 >> 4;
    int64_t const out_base_u4 = dq_base_u4 + is_ws3 * 16;
    MUTLASS_PRAGMA_UNROLL
    for (int pass = 0; pass < 16; ++pass) {
      int32_t const qr  = pass * 8 + r8;
      int32_t const row = q_tok0 + qr;
      if (row < S_q_b) {
        uint4 const v = reinterpret_cast<uint4 const*>(s_out + qr * 128)[c16];
        __stcs(reinterpret_cast<uint4*>(p.ptr_dq) + out_base_u4 + int64_t(row) * dq_stride_u4 + c16, v);
      }
    }
  }
}

// =============================================================================
// Host Launchers: Varlen A3 & Varlen DET
// =============================================================================
template <class Element, bool IsCausal, bool UsePackedAtomic>
static int launch_varlen_a3_typed(Element const* ptr_q,
                                  Element const* ptr_k,
                                  Element const* ptr_v,
                                  Element const* ptr_o,
                                  Element const* ptr_do,
                                  float const*   ptr_lse,
                                  Element*       ptr_dq,
                                  Element*       ptr_dk,
                                  Element*       ptr_dv,
                                  int32_t const* cu_seqlens_q,
                                  int32_t const* cu_seqlens_k,
                                  int32_t        B,
                                  int32_t        H_q,
                                  int32_t        H_kv,
                                  int32_t        total_q,
                                  int32_t        total_k,
                                  int32_t        max_seqlen_q,
                                  int32_t        max_seqlen_k,
                                  int64_t        lse_stride_h,
                                  int64_t        lse_stride_s,
                                  float          softmax_scale,
                                  musaStream_t   stream) {
  if (B <= 0 || (total_q == 0 && total_k == 0)) return 0;
  if (total_q == 0) {
    musaMemsetAsync(ptr_dk, 0, size_t(total_k) * H_kv * 256 * sizeof(Element), stream);
    musaMemsetAsync(ptr_dv, 0, size_t(total_k) * H_kv * 256 * sizeof(Element), stream);
    return int(musaGetLastError());
  }
  if (total_k == 0) {
    musaMemsetAsync(ptr_dq, 0, size_t(total_q) * H_q * 256 * sizeof(Element), stream);
    return int(musaGetLastError());
  }

  int dev = 0;
  musaGetDevice(&dev);

  int64_t const q_rows         = int64_t(H_q) * total_q;
  int64_t const dq_floats      = UsePackedAtomic ? (q_rows * 128) : (q_rows * 256);
  bool const    is_gqa         = (H_q != H_kv);
  int64_t const kv_stage_bytes = is_gqa ? (int64_t(H_q) * total_k * 256 * sizeof(Element)) : 0;

  Fa256Workspace* ws = nullptr;
  musaError_t     e  = ensure_fa256_workspace(dev, q_rows, dq_floats, kv_stage_bytes, stream, &ws);
  if (e != musaSuccess) return int(e);

  {
    dim3 const g_pre(uint32_t((total_q + 7) / 8), uint32_t(H_q), 1u);
    preprocess_delta_lse_layout_kernel<Element, true><<<g_pre, dim3(256), 0, stream>>>(ptr_o,
                                                                                       ptr_do,
                                                                                       ptr_lse,
                                                                                       ws->delta_s,
                                                                                       ws->lse_log2,
                                                                                       1,
                                                                                       H_q,
                                                                                       total_q,
                                                                                       0,
                                                                                       lse_stride_h,
                                                                                       lse_stride_s,
                                                                                       softmax_scale);
  }

  VarlenA3Params<Element> params{};
  if (make_tme_3d_varlen(&params.desc_q, ptr_q, total_q, H_q) != MUSA_SUCCESS) return -101;
  if (make_tme_3d_varlen(&params.desc_do, ptr_do, total_q, H_q) != MUSA_SUCCESS) return -102;
  if (make_tme_3d_varlen(&params.desc_k, ptr_k, total_k, H_kv) != MUSA_SUCCESS) return -103;

  int32_t const BH_q      = B * H_q;
  int32_t const N_kv_max  = max(1, (max_seqlen_k + 127) / 128);
  int32_t const gqa_ratio = H_q / H_kv;
  int32_t       head_grp  = (max_seqlen_k >= 16384) ? 2 : 4;
  int32_t k_chunk = (max_seqlen_k >= 16384) ? 32 : ((max_seqlen_k >= 8192) ? 16 : ((max_seqlen_k >= 4096) ? 4 : 8));
  head_grp        = max(1, min(head_grp, BH_q));
  k_chunk         = max(1, min(k_chunk, N_kv_max));

  params.ptr_k              = ptr_k;
  params.ptr_v              = ptr_v;
  params.ptr_lse_log2       = ws->lse_log2;
  params.ptr_delta_s        = ws->delta_s;
  params.ptr_dk             = is_gqa ? reinterpret_cast<Element*>(ws->dk_stage) : ptr_dk;
  params.ptr_dv             = is_gqa ? reinterpret_cast<Element*>(ws->dv_stage) : ptr_dv;
  params.ptr_dq_acc         = ws->dq_acc;
  params.cu_seqlens_q       = cu_seqlens_q;
  params.cu_seqlens_k       = cu_seqlens_k;
  params.B                  = B;
  params.H_q                = H_q;
  params.H_kv               = H_kv;
  params.gqa_ratio          = gqa_ratio;
  params.total_q            = total_q;
  params.total_k            = total_k;
  params.N_kv_max           = N_kv_max;
  params.head_grp           = head_grp;
  params.k_chunk            = k_chunk;
  params.softmax_scale      = softmax_scale;
  params.softmax_scale_log2 = softmax_scale * kLog2e;

  constexpr size_t kSmemBytes  = 192 * 1024;
  bool             all_aligned = false;
  if (B <= 64 && (total_q & 63) == 0 && (total_k & 127) == 0 && (max_seqlen_q & 63) == 0 && (max_seqlen_k & 127) == 0) {
    int32_t      h_cq[65], h_ck[65];
    size_t const nb = size_t(B + 1) * sizeof(int32_t);
    if (musaMemcpyAsync(h_cq, cu_seqlens_q, nb, musaMemcpyDeviceToHost, stream) == musaSuccess &&
        musaMemcpyAsync(h_ck, cu_seqlens_k, nb, musaMemcpyDeviceToHost, stream) == musaSuccess &&
        musaStreamSynchronize(stream) == musaSuccess) {
      all_aligned = true;
      for (int32_t i = 0; i <= B; ++i) {
        if ((h_cq[i] & 63) != 0 || (h_ck[i] & 127) != 0) {
          all_aligned = false;
          break;
        }
      }
    }
  }

  dim3 grid = IsCausal ? dim3(uint32_t(BH_q * N_kv_max), 1u, 1u) : dim3(uint32_t(N_kv_max), uint32_t(BH_q), 1u);
  if (all_aligned) {
    auto       fn           = fa256_bwd_varlen_a3_kernel<Element, IsCausal, true, UsePackedAtomic>;
    static int s_init_a[16] = {0};
    if (!s_init_a[dev & 15]) {
      musaFuncSetAttribute(
          reinterpret_cast<void const*>(fn), musaFuncAttributeMaxDynamicSharedMemorySize, int(kSmemBytes));
      s_init_a[dev & 15] = 1;
    }
    fn<<<grid, dim3(512), kSmemBytes, stream>>>(params);
  } else {
    auto       fn           = fa256_bwd_varlen_a3_kernel<Element, IsCausal, false, UsePackedAtomic>;
    static int s_init_u[16] = {0};
    if (!s_init_u[dev & 15]) {
      musaFuncSetAttribute(
          reinterpret_cast<void const*>(fn), musaFuncAttributeMaxDynamicSharedMemorySize, int(kSmemBytes));
      s_init_u[dev & 15] = 1;
    }
    fn<<<grid, dim3(512), kSmemBytes, stream>>>(params);
  }

  dim3 const g_fin(uint32_t((total_q + 7) / 8), uint32_t(H_q), 1u);
  if constexpr (UsePackedAtomic) {
    finalize_and_zero_dq_packed_layout_kernel<Element, true>
        <<<g_fin, dim3(256), 0, stream>>>(ws->dq_acc, ptr_dq, H_q, total_q);
  } else {
    finalize_and_zero_dq_f32_layout_kernel<Element, true>
        <<<g_fin, dim3(256), 0, stream>>>(ws->dq_acc, ptr_dq, H_q, total_q);
  }

  if (is_gqa) {
    dim3 const g_gqa(uint32_t((total_k + 7) / 8), uint32_t(H_kv), 1u);
    gqa_reduce_dkv_d256_layout_kernel<Element, true>
        <<<g_gqa, dim3(256), 0, stream>>>(reinterpret_cast<Element const*>(ws->dk_stage),
                                          reinterpret_cast<Element const*>(ws->dv_stage),
                                          ptr_dk,
                                          ptr_dv,
                                          H_kv,
                                          gqa_ratio,
                                          total_k);
  }

  return int(musaGetLastError());
}

template <class Element, bool IsCausal>
static int launch_varlen_det_typed(Element const* ptr_q,
                                   Element const* ptr_k,
                                   Element const* ptr_v,
                                   Element const* ptr_o,
                                   Element const* ptr_do,
                                   float const*   ptr_lse,
                                   Element*       ptr_dq,
                                   Element*       ptr_dk,
                                   Element*       ptr_dv,
                                   int32_t const* cu_seqlens_q,
                                   int32_t const* cu_seqlens_k,
                                   int32_t        B,
                                   int32_t        H_q,
                                   int32_t        H_kv,
                                   int32_t        total_q,
                                   int32_t        total_k,
                                   int32_t        max_seqlen_q,
                                   int32_t        max_seqlen_k,
                                   int64_t        lse_stride_h,
                                   int64_t        lse_stride_s,
                                   float          softmax_scale,
                                   musaStream_t   stream) {
  if (B <= 0 || (total_q == 0 && total_k == 0)) return 0;
  if (total_q == 0) {
    musaMemsetAsync(ptr_dk, 0, size_t(total_k) * H_kv * 256 * sizeof(Element), stream);
    musaMemsetAsync(ptr_dv, 0, size_t(total_k) * H_kv * 256 * sizeof(Element), stream);
    return int(musaGetLastError());
  }
  if (total_k == 0) {
    musaMemsetAsync(ptr_dq, 0, size_t(total_q) * H_q * 256 * sizeof(Element), stream);
    return int(musaGetLastError());
  }

  int dev = 0;
  musaGetDevice(&dev);

  int64_t const q_rows         = int64_t(H_q) * total_q;
  bool const    is_gqa         = (H_q != H_kv);
  int64_t const kv_stage_bytes = is_gqa ? (int64_t(H_q) * total_k * 256 * sizeof(Element)) : 0;

  Fa256Workspace* ws = nullptr;
  musaError_t     e  = ensure_fa256_workspace(dev, q_rows, 0, kv_stage_bytes, stream, &ws);
  if (e != musaSuccess) return int(e);

  int32_t const BH_q      = B * H_q;
  int32_t const gqa_ratio = H_q / H_kv;
  float const   sc_log2   = softmax_scale * kLog2e;

  {
    dim3 const g_pre(uint32_t((total_q + 7) / 8), uint32_t(H_q), 1u);
    preprocess_delta_lse_layout_kernel<Element, true><<<g_pre, dim3(256), 0, stream>>>(ptr_o,
                                                                                       ptr_do,
                                                                                       ptr_lse,
                                                                                       ws->delta_s,
                                                                                       ws->lse_log2,
                                                                                       1,
                                                                                       H_q,
                                                                                       total_q,
                                                                                       0,
                                                                                       lse_stride_h,
                                                                                       lse_stride_s,
                                                                                       softmax_scale);
  }

  constexpr size_t kSmemBytes = 192 * 1024;

  // Kernel 1: split_dkdv_varlen_kernel
  {
    VarlenDkdvParams<Element> p{};
    if (make_tme_3d_varlen(&p.desc_q, ptr_q, total_q, H_q) != MUSA_SUCCESS) return -101;
    if (make_tme_3d_varlen(&p.desc_do, ptr_do, total_q, H_q) != MUSA_SUCCESS) return -102;

    int32_t const N_kv_max = max(1, (max_seqlen_k + 127) / 128);
    int32_t       head_grp = (max_seqlen_k >= 16384) ? ((gqa_ratio >= 4) ? 4 : 2) : 4;
    int32_t k_chunk = (max_seqlen_k >= 16384) ? 32 : ((max_seqlen_k >= 8192) ? 16 : ((max_seqlen_k >= 4096) ? 4 : 8));
    head_grp        = max(1, min(head_grp, BH_q));
    k_chunk         = max(1, min(k_chunk, N_kv_max));

    p.ptr_k              = ptr_k;
    p.ptr_v              = ptr_v;
    p.ptr_lse_log2       = ws->lse_log2;
    p.ptr_delta_s        = ws->delta_s;
    p.ptr_dk             = is_gqa ? reinterpret_cast<Element*>(ws->dk_stage) : ptr_dk;
    p.ptr_dv             = is_gqa ? reinterpret_cast<Element*>(ws->dv_stage) : ptr_dv;
    p.cu_seqlens_q       = cu_seqlens_q;
    p.cu_seqlens_k       = cu_seqlens_k;
    p.B                  = B;
    p.H_q                = H_q;
    p.H_kv               = H_kv;
    p.gqa_ratio          = gqa_ratio;
    p.total_q            = total_q;
    p.total_k            = total_k;
    p.N_kv_max           = N_kv_max;
    p.head_grp           = head_grp;
    p.k_chunk            = k_chunk;
    p.softmax_scale      = softmax_scale;
    p.softmax_scale_log2 = sc_log2;

    auto       fn          = split_dkdv_varlen_kernel<Element, IsCausal>;
    static int s_init1[16] = {0};
    if (!s_init1[dev & 15]) {
      musaFuncSetAttribute(
          reinterpret_cast<void const*>(fn), musaFuncAttributeMaxDynamicSharedMemorySize, int(kSmemBytes));
      s_init1[dev & 15] = 1;
    }
    dim3 grid = IsCausal ? dim3(uint32_t(BH_q * N_kv_max), 1u, 1u) : dim3(uint32_t(N_kv_max), uint32_t(BH_q), 1u);
    fn<<<grid, dim3(512), kSmemBytes, stream>>>(p);

    if (is_gqa) {
      dim3 const g_gqa(uint32_t((total_k + 7) / 8), uint32_t(H_kv), 1u);
      gqa_reduce_dkv_d256_layout_kernel<Element, true>
          <<<g_gqa, dim3(256), 0, stream>>>(reinterpret_cast<Element const*>(ws->dk_stage),
                                            reinterpret_cast<Element const*>(ws->dv_stage),
                                            ptr_dk,
                                            ptr_dv,
                                            H_kv,
                                            gqa_ratio,
                                            total_k);
    }
  }

  // Kernel 2: split_dq_varlen_kernel
  {
    VarlenDqParams<Element> p{};
    if (make_tme_3d_varlen(&p.desc_k, ptr_k, total_k, H_kv) != MUSA_SUCCESS) return -103;
    if (make_tme_3d_varlen(&p.desc_v, ptr_v, total_k, H_kv) != MUSA_SUCCESS) return -104;

    int32_t const N_q128_max = max(1, (max_seqlen_q + 127) / 128);
    int32_t       q_chunk = 64, tail_chunk = 16;
    if (N_q128_max >= 128) {
      q_chunk    = 64;
      tail_chunk = 24;
    } else if (N_q128_max >= 64) {
      q_chunk    = 32;
      tail_chunk = 16;
    } else {
      q_chunk    = max(1, min(16, N_q128_max));
      tail_chunk = max(1, min(8, N_q128_max));
    }
    int32_t const hg_q = max(1, min(BH_q, gqa_ratio));

    p.ptr_q              = ptr_q;
    p.ptr_do             = ptr_do;
    p.ptr_k              = ptr_k;
    p.ptr_lse_log2       = ws->lse_log2;
    p.ptr_delta_s        = ws->delta_s;
    p.ptr_dq             = ptr_dq;
    p.cu_seqlens_q       = cu_seqlens_q;
    p.cu_seqlens_k       = cu_seqlens_k;
    p.B                  = B;
    p.H_q                = H_q;
    p.H_kv               = H_kv;
    p.gqa_ratio          = gqa_ratio;
    p.total_q            = total_q;
    p.total_k            = total_k;
    p.N_q128_max         = N_q128_max;
    p.head_group         = hg_q;
    p.q_chunk            = min(q_chunk, N_q128_max);
    p.tail_chunk         = min(tail_chunk, N_q128_max);
    p.softmax_scale      = softmax_scale;
    p.softmax_scale_log2 = sc_log2;

    auto       fn          = split_dq_varlen_kernel<Element, IsCausal>;
    static int s_init2[16] = {0};
    if (!s_init2[dev & 15]) {
      musaFuncSetAttribute(
          reinterpret_cast<void const*>(fn), musaFuncAttributeMaxDynamicSharedMemorySize, int(kSmemBytes));
      s_init2[dev & 15] = 1;
    }
    fn<<<dim3(uint32_t(N_q128_max * BH_q)), dim3(640), kSmemBytes, stream>>>(p);
  }

  return int(musaGetLastError());
}

template <class Element>
static int dispatch_varlen_a3(void const* q,
                              void const* k,
                              void const* v,
                              void const* o,
                              void const* d_o,
                              void const* lse,
                              void*       dq,
                              void*       dk,
                              void*       dv,
                              void const* cu_q,
                              void const* cu_k,
                              int32_t     B,
                              int32_t     H_q,
                              int32_t     H_kv,
                              int32_t     total_q,
                              int32_t     total_k,
                              int32_t     max_seqlen_q,
                              int32_t     max_seqlen_k,
                              int64_t     lse_sh,
                              int64_t     lse_ss,
                              float       scale,
                              int32_t     is_causal,
                              int32_t     use_packed,
                              void*       stream_ptr) {
  auto  st  = reinterpret_cast<musaStream_t>(stream_ptr);
  auto* pq  = reinterpret_cast<Element const*>(q);
  auto* pk  = reinterpret_cast<Element const*>(k);
  auto* pv  = reinterpret_cast<Element const*>(v);
  auto* po  = reinterpret_cast<Element const*>(o);
  auto* pdo = reinterpret_cast<Element const*>(d_o);
  auto* pl  = reinterpret_cast<float const*>(lse);
  auto* pdq = reinterpret_cast<Element*>(dq);
  auto* pdk = reinterpret_cast<Element*>(dk);
  auto* pdv = reinterpret_cast<Element*>(dv);
  auto* pcq = reinterpret_cast<int32_t const*>(cu_q);
  auto* pck = reinterpret_cast<int32_t const*>(cu_k);
  if (is_causal) {
    return use_packed ? launch_varlen_a3_typed<Element, true, true>(pq,
                                                                    pk,
                                                                    pv,
                                                                    po,
                                                                    pdo,
                                                                    pl,
                                                                    pdq,
                                                                    pdk,
                                                                    pdv,
                                                                    pcq,
                                                                    pck,
                                                                    B,
                                                                    H_q,
                                                                    H_kv,
                                                                    total_q,
                                                                    total_k,
                                                                    max_seqlen_q,
                                                                    max_seqlen_k,
                                                                    lse_sh,
                                                                    lse_ss,
                                                                    scale,
                                                                    st)
                      : launch_varlen_a3_typed<Element, true, false>(pq,
                                                                     pk,
                                                                     pv,
                                                                     po,
                                                                     pdo,
                                                                     pl,
                                                                     pdq,
                                                                     pdk,
                                                                     pdv,
                                                                     pcq,
                                                                     pck,
                                                                     B,
                                                                     H_q,
                                                                     H_kv,
                                                                     total_q,
                                                                     total_k,
                                                                     max_seqlen_q,
                                                                     max_seqlen_k,
                                                                     lse_sh,
                                                                     lse_ss,
                                                                     scale,
                                                                     st);
  }
  return use_packed ? launch_varlen_a3_typed<Element, false, true>(pq,
                                                                   pk,
                                                                   pv,
                                                                   po,
                                                                   pdo,
                                                                   pl,
                                                                   pdq,
                                                                   pdk,
                                                                   pdv,
                                                                   pcq,
                                                                   pck,
                                                                   B,
                                                                   H_q,
                                                                   H_kv,
                                                                   total_q,
                                                                   total_k,
                                                                   max_seqlen_q,
                                                                   max_seqlen_k,
                                                                   lse_sh,
                                                                   lse_ss,
                                                                   scale,
                                                                   st)
                    : launch_varlen_a3_typed<Element, false, false>(pq,
                                                                    pk,
                                                                    pv,
                                                                    po,
                                                                    pdo,
                                                                    pl,
                                                                    pdq,
                                                                    pdk,
                                                                    pdv,
                                                                    pcq,
                                                                    pck,
                                                                    B,
                                                                    H_q,
                                                                    H_kv,
                                                                    total_q,
                                                                    total_k,
                                                                    max_seqlen_q,
                                                                    max_seqlen_k,
                                                                    lse_sh,
                                                                    lse_ss,
                                                                    scale,
                                                                    st);
}

template <class Element>
static int dispatch_varlen_det(void const* q,
                               void const* k,
                               void const* v,
                               void const* o,
                               void const* d_o,
                               void const* lse,
                               void*       dq,
                               void*       dk,
                               void*       dv,
                               void const* cu_q,
                               void const* cu_k,
                               int32_t     B,
                               int32_t     H_q,
                               int32_t     H_kv,
                               int32_t     total_q,
                               int32_t     total_k,
                               int32_t     max_seqlen_q,
                               int32_t     max_seqlen_k,
                               int64_t     lse_sh,
                               int64_t     lse_ss,
                               float       scale,
                               int32_t     is_causal,
                               void*       stream_ptr) {
  auto  st  = reinterpret_cast<musaStream_t>(stream_ptr);
  auto* pq  = reinterpret_cast<Element const*>(q);
  auto* pk  = reinterpret_cast<Element const*>(k);
  auto* pv  = reinterpret_cast<Element const*>(v);
  auto* po  = reinterpret_cast<Element const*>(o);
  auto* pdo = reinterpret_cast<Element const*>(d_o);
  auto* pl  = reinterpret_cast<float const*>(lse);
  auto* pdq = reinterpret_cast<Element*>(dq);
  auto* pdk = reinterpret_cast<Element*>(dk);
  auto* pdv = reinterpret_cast<Element*>(dv);
  auto* pcq = reinterpret_cast<int32_t const*>(cu_q);
  auto* pck = reinterpret_cast<int32_t const*>(cu_k);
  return is_causal ? launch_varlen_det_typed<Element, true>(pq,
                                                            pk,
                                                            pv,
                                                            po,
                                                            pdo,
                                                            pl,
                                                            pdq,
                                                            pdk,
                                                            pdv,
                                                            pcq,
                                                            pck,
                                                            B,
                                                            H_q,
                                                            H_kv,
                                                            total_q,
                                                            total_k,
                                                            max_seqlen_q,
                                                            max_seqlen_k,
                                                            lse_sh,
                                                            lse_ss,
                                                            scale,
                                                            st)
                   : launch_varlen_det_typed<Element, false>(pq,
                                                             pk,
                                                             pv,
                                                             po,
                                                             pdo,
                                                             pl,
                                                             pdq,
                                                             pdk,
                                                             pdv,
                                                             pcq,
                                                             pck,
                                                             B,
                                                             H_q,
                                                             H_kv,
                                                             total_q,
                                                             total_k,
                                                             max_seqlen_q,
                                                             max_seqlen_k,
                                                             lse_sh,
                                                             lse_ss,
                                                             scale,
                                                             st);
}

}  // namespace fa256_prod_varlen

extern "C" {

int fa256_bwd_varlen_a3_bf16(void const* q,
                             void const* k,
                             void const* v,
                             void const* o,
                             void const* d_o,
                             void const* lse,
                             void*       dq,
                             void*       dk,
                             void*       dv,
                             void const* cu_q,
                             void const* cu_k,
                             int32_t     B,
                             int32_t     H_q,
                             int32_t     H_kv,
                             int32_t     total_q,
                             int32_t     total_k,
                             int32_t     max_seqlen_q,
                             int32_t     max_seqlen_k,
                             int64_t     lse_sh,
                             int64_t     lse_ss,
                             float       scale,
                             int32_t     is_causal,
                             int32_t     use_packed,
                             void*       stream_ptr) {
  return fa256_prod_varlen::dispatch_varlen_a3<mutlass::bfloat16_t>(q,
                                                                    k,
                                                                    v,
                                                                    o,
                                                                    d_o,
                                                                    lse,
                                                                    dq,
                                                                    dk,
                                                                    dv,
                                                                    cu_q,
                                                                    cu_k,
                                                                    B,
                                                                    H_q,
                                                                    H_kv,
                                                                    total_q,
                                                                    total_k,
                                                                    max_seqlen_q,
                                                                    max_seqlen_k,
                                                                    lse_sh,
                                                                    lse_ss,
                                                                    scale,
                                                                    is_causal,
                                                                    use_packed,
                                                                    stream_ptr);
}

int fa256_bwd_varlen_a3_fp16(void const* q,
                             void const* k,
                             void const* v,
                             void const* o,
                             void const* d_o,
                             void const* lse,
                             void*       dq,
                             void*       dk,
                             void*       dv,
                             void const* cu_q,
                             void const* cu_k,
                             int32_t     B,
                             int32_t     H_q,
                             int32_t     H_kv,
                             int32_t     total_q,
                             int32_t     total_k,
                             int32_t     max_seqlen_q,
                             int32_t     max_seqlen_k,
                             int64_t     lse_sh,
                             int64_t     lse_ss,
                             float       scale,
                             int32_t     is_causal,
                             int32_t     use_packed,
                             void*       stream_ptr) {
  return fa256_prod_varlen::dispatch_varlen_a3<mutlass::half_t>(q,
                                                                k,
                                                                v,
                                                                o,
                                                                d_o,
                                                                lse,
                                                                dq,
                                                                dk,
                                                                dv,
                                                                cu_q,
                                                                cu_k,
                                                                B,
                                                                H_q,
                                                                H_kv,
                                                                total_q,
                                                                total_k,
                                                                max_seqlen_q,
                                                                max_seqlen_k,
                                                                lse_sh,
                                                                lse_ss,
                                                                scale,
                                                                is_causal,
                                                                use_packed,
                                                                stream_ptr);
}

int fa256_bwd_varlen_det_bf16(void const* q,
                              void const* k,
                              void const* v,
                              void const* o,
                              void const* d_o,
                              void const* lse,
                              void*       dq,
                              void*       dk,
                              void*       dv,
                              void const* cu_q,
                              void const* cu_k,
                              int32_t     B,
                              int32_t     H_q,
                              int32_t     H_kv,
                              int32_t     total_q,
                              int32_t     total_k,
                              int32_t     max_seqlen_q,
                              int32_t     max_seqlen_k,
                              int64_t     lse_sh,
                              int64_t     lse_ss,
                              float       scale,
                              int32_t     is_causal,
                              void*       stream_ptr) {
  return fa256_prod_varlen::dispatch_varlen_det<mutlass::bfloat16_t>(q,
                                                                     k,
                                                                     v,
                                                                     o,
                                                                     d_o,
                                                                     lse,
                                                                     dq,
                                                                     dk,
                                                                     dv,
                                                                     cu_q,
                                                                     cu_k,
                                                                     B,
                                                                     H_q,
                                                                     H_kv,
                                                                     total_q,
                                                                     total_k,
                                                                     max_seqlen_q,
                                                                     max_seqlen_k,
                                                                     lse_sh,
                                                                     lse_ss,
                                                                     scale,
                                                                     is_causal,
                                                                     stream_ptr);
}

int fa256_bwd_varlen_det_fp16(void const* q,
                              void const* k,
                              void const* v,
                              void const* o,
                              void const* d_o,
                              void const* lse,
                              void*       dq,
                              void*       dk,
                              void*       dv,
                              void const* cu_q,
                              void const* cu_k,
                              int32_t     B,
                              int32_t     H_q,
                              int32_t     H_kv,
                              int32_t     total_q,
                              int32_t     total_k,
                              int32_t     max_seqlen_q,
                              int32_t     max_seqlen_k,
                              int64_t     lse_sh,
                              int64_t     lse_ss,
                              float       scale,
                              int32_t     is_causal,
                              void*       stream_ptr) {
  return fa256_prod_varlen::dispatch_varlen_det<mutlass::half_t>(q,
                                                                 k,
                                                                 v,
                                                                 o,
                                                                 d_o,
                                                                 lse,
                                                                 dq,
                                                                 dk,
                                                                 dv,
                                                                 cu_q,
                                                                 cu_k,
                                                                 B,
                                                                 H_q,
                                                                 H_kv,
                                                                 total_q,
                                                                 total_k,
                                                                 max_seqlen_q,
                                                                 max_seqlen_k,
                                                                 lse_sh,
                                                                 lse_ss,
                                                                 scale,
                                                                 is_causal,
                                                                 stream_ptr);
}

}  // extern "C"
