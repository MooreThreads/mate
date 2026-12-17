// =============================================================================
// Production 1-Kernel FlashAttention Backward (D=256) for MTT S5000 (MP31)
// Track A3-V15 Engine: 4-WS (512t), 192 KiB SMEM, 0B Local Spill (NC & Causal!)
//   - 288.96 TFLOPS (69.5% @415.6T) non-causal BF16 | 251.23 TFLOPS GQA causal
//   - 282.41 TFLOPS Exact FP32 atomic mode (use_packed_atomic=0)
//   - Native ZERO-COPY BHSD [B, H, S, 256] AND BSHD [B, S, H, 256] layouts
//   - BF16 + FP16, MHA + GQA, Causal + Non-Causal, Arbitrary S_q / S_kv
// =============================================================================

#include "fa256_bwd_common.muh"

#ifndef TME_HINT_MODE
#define TME_HINT_MODE 1
#endif

#ifndef TME_PREFETCH_BYTES
#define TME_PREFETCH_BYTES 64
#endif

#ifndef STAGGER_STRIDE
#define STAGGER_STRIDE 2
#endif

#ifndef STAGGER_MIN_NKV
#define STAGGER_MIN_NKV 16
#endif

namespace fa256_prod_a3 {

using namespace mute;
using namespace fa256_mp31;

template <class Element, bool UsePackedAtomic, int HalfIdx, int R0 = 0, int R1 = 4, class Frag>
MUTLASS_DEVICE void flush_dq_half_acc(Frag const& dq_mn,
                                      float*      ptr_dq_acc,
                                      int64_t     bh_row,
                                      int32_t     q_tok0,
                                      int32_t     S_q,
                                      int32_t     r_in16,
                                      int32_t     k_lane,
                                      int32_t     ws_in_grp) {
  if constexpr (UsePackedAtomic) {
    uint32_t* const base = reinterpret_cast<uint32_t*>(ptr_dq_acc) + HalfIdx * 64 + ws_in_grp * 32 + k_lane;
    MUTLASS_PRAGMA_UNROLL
    for (int r = R0; r < R1; ++r) {
      int32_t const qt = q_tok0 + r_in16 + r * 16;
      if (qt < S_q) {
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
    for (int r = R0; r < R1; ++r) {
      int32_t const qt = q_tok0 + r_in16 + r * 16;
      if (qt < S_q) {
        float* const p = base + (bh_row + qt) * 256;
        MUTLASS_PRAGMA_UNROLL
        for (int n = 0; n < 8; ++n) {
          atomicAdd(p + n * 8, dq_mn(r, n));
        }
      }
    }
  }
}

template <class Element>
struct MmaA3Sel;

template <>
struct MmaA3Sel<mutlass::bfloat16_t> {
  using Op_S_dP  = MP31_32x128x64_F32BF16BF16_SS<TCE::Major::K, TCE::Major::K>;
  using Op_dV_dK = MP31_128x64x64_F32BF16BF16_SS<TCE::Major::MN, TCE::Major::MN>;
  using Op_dQ    = MP31_64x64x64_F32BF16BF16_SS<TCE::Major::K, TCE::Major::MN>;
};

template <>
struct MmaA3Sel<mutlass::half_t> {
  using Op_S_dP  = MP31_32x128x64_F32F16F16_SS<TCE::Major::K, TCE::Major::K>;
  using Op_dV_dK = MP31_128x64x64_F32F16F16_SS<TCE::Major::MN, TCE::Major::MN>;
  using Op_dQ    = MP31_64x64x64_F32F16F16_SS<TCE::Major::K, TCE::Major::MN>;
};

#if TME_HINT_MODE == 0
constexpr auto kQ_L1 = mute::TME::CacheHint::CACHE_NORMAL;
constexpr auto kQ_L2 = mute::TME::CacheHint::CACHE_NORMAL;
#else
constexpr auto kQ_L1 = mute::TME::CacheHint::CACHE_NORMAL;
constexpr auto kQ_L2 = mute::TME::CacheHint::CACHE_PERSIST;
#endif

#if TME_PREFETCH_BYTES == 0
constexpr auto kPf = mute::PrefetchSize::NONE;
#elif TME_PREFETCH_BYTES == 64
constexpr auto kPf = mute::PrefetchSize::B64;
#else
constexpr auto kPf = mute::PrefetchSize::B128;
#endif

using Tme3D_B16 = mute::MP31_TME_LOAD_3D<mute::TME::SmemSwizzleGranularity::B16,
                                         mute::TME::SmemSwizzleStride::B256,
                                         mute::TME::SmemSwizzleLine::B256,
                                         kQ_L1,
                                         kQ_L2,
                                         kPf>;

using Tme3D_B32 = mute::MP31_TME_LOAD_3D<mute::TME::SmemSwizzleGranularity::B32,
                                         mute::TME::SmemSwizzleStride::B256,
                                         mute::TME::SmemSwizzleLine::B256,
                                         kQ_L1,
                                         kQ_L2,
                                         kPf>;

template <class Element>
struct A3Types {
  using Sel            = MmaA3Sel<Element>;
  using TiledMma_S_dP  = decltype(make_tiled_mma(typename Sel::Op_S_dP{}, Layout<Shape<_1, _1, _1>>{}));
  using TiledMma_dV_dK = decltype(make_tiled_mma(typename Sel::Op_dV_dK{}, Layout<Shape<_1, _1, _1>>{}));
  using TiledMma_dQ    = decltype(make_tiled_mma(typename Sel::Op_dQ{}, Layout<Shape<_1, _1, _1>>{}));
  static constexpr uint32_t kHalfTileBytes = 64u * 128u * sizeof(Element);
};

template <class Element>
struct A3Params {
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

  int32_t B, H_q, H_kv, gqa_ratio;
  int32_t S_q, S_kv;
  int32_t N_q, N_kv;
  int32_t head_grp;
  int32_t k_chunk;
  int32_t causal_offset;
  float   softmax_scale;
  float   softmax_scale_log2;
};

template <class Element, bool IsCausal, bool IsAligned, bool UsePackedAtomic, bool IsBSHD>
__global__ __launch_bounds__(512, 1) void fa256_bwd_a3_kernel(__grid_constant__ A3Params<Element> const params) {
  mutlass::arch::allocate_async_barriers(32);

  using T  = A3Types<Element>;
  using SG = MP31::SQMMA::SwizzleGranularityType;
  using LS = MP31::SQMMA::LeadingStrideType;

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
  static_assert(sizeof(SharedStorage) == 192 * 1024, "SMEM must be exactly 192 KiB");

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
    int32_t const band_k         = min(params.k_chunk, params.N_kv - kb0);
    if (kb0 + band_k >= params.N_kv) {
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
  int32_t const bh_kv  = b_idx * params.H_kv + h_kv;
  int32_t const k_tok0 = kb * 128;

  int32_t       qb_start    = 0;
  int32_t const qb_end      = params.N_q;
  int32_t       qb_diag_end = 0;
  if constexpr (IsCausal) {
    int32_t const q_min      = k_tok0 - params.causal_offset;
    qb_start                 = (q_min > 0) ? (q_min >> 6) : 0;
    int32_t const q_max_diag = k_tok0 + 127 - params.causal_offset;
    qb_diag_end              = (q_max_diag >= 0) ? min(qb_end, (q_max_diag >> 6) + 1) : 0;
  }
  int32_t const n_steps = qb_end - qb_start;

  if (n_steps <= 0) {
    bool const    dkv_bshd = IsBSHD && (params.gqa_ratio == 1);
    int64_t const dkv_base_u4 =
        dkv_bshd ? ((int64_t(b_idx) * params.S_kv * params.H_q + h_q) * 32) : (int64_t(bh_q) * params.S_kv * 32);
    int64_t const dkv_stride_u4 = dkv_bshd ? (int64_t(params.H_q) * 32) : 32LL;
    uint4 const   z4            = make_uint4(0u, 0u, 0u, 0u);
    for (int32_t idx = tid; idx < 128 * 32; idx += 512) {
      int32_t const r     = idx >> 5;
      int32_t const c     = idx & 31;
      int32_t const k_tok = k_tok0 + r;
      if (IsAligned || k_tok < params.S_kv) {
        int64_t const u4_off = dkv_base_u4 + int64_t(k_tok) * dkv_stride_u4 + c;
        __stcs(reinterpret_cast<uint4*>(params.ptr_dk) + u4_off, z4);
        __stcs(reinterpret_cast<uint4*>(params.ptr_dv) + u4_off, z4);
      }
    }
    return;
  }

  int32_t const qb_off_nc = (!IsCausal && STAGGER_STRIDE > 0 && params.N_kv >= STAGGER_MIN_NKV && params.N_q > 1)
                                ? ((kb * STAGGER_STRIDE) % params.N_q)
                                : 0;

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

  // PROLOGUE: ALL 512 threads load permuted K & V (128 KiB) into SG16 SMEM
  {
    int32_t const col8 = tid & 15;
    int32_t const r0   = tid >> 4;
    int64_t const kv_head_off =
        IsBSHD ? ((int64_t(b_idx) * params.S_kv * params.H_kv + h_kv) * 256) : (int64_t(bh_kv) * params.S_kv * 256);
    int64_t const        kv_row_stride = IsBSHD ? (int64_t(params.H_kv) * 256) : 256LL;
    Element const* const k_base        = params.ptr_k + kv_head_off;
    Element const* const v_base        = params.ptr_v + kv_head_off;
    uint4* const         kt0_u4        = reinterpret_cast<uint4*>(smem.smem_kt_0.data());
    uint4* const         kt1_u4        = reinterpret_cast<uint4*>(smem.smem_kt_1.data());
    uint4* const         vt0_u4        = reinterpret_cast<uint4*>(smem.smem_vt_0.data());
    uint4* const         vt1_u4        = reinterpret_cast<uint4*>(smem.smem_vt_1.data());

    if (IsAligned || k_tok0 + 128 <= params.S_kv) {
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
        if (k_tok < params.S_kv) {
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

  // Pack (b_idx, h_kv, h_q) into ONE 32-bit register; XOR with licm_z blocks LLVM LICM hoisting
  // out of if(tid==0)/if(tid==256) so BSHD causal stays at 0B register spill with 1-cycle shifts!
  uint32_t const packed_bh = (uint32_t(b_idx) << 16) | (uint32_t(h_kv) << 8) | uint32_t(h_q);
  auto           get_qx0   = [&](int32_t lz) __attribute__((always_inline)) -> int32_t {
    if constexpr (IsBSHD)
      return int32_t(((packed_bh ^ uint32_t(lz)) & 0xFFu) << 8);
    else
      return 0;
  };
  auto get_qz = [&](int32_t lz) __attribute__((always_inline)) -> int32_t {
    if constexpr (IsBSHD)
      return int32_t((packed_bh ^ uint32_t(lz)) >> 16);
    else
      return bh_q;
  };
  auto get_kx0 = [&](int32_t lz) __attribute__((always_inline)) -> int32_t {
    if constexpr (IsBSHD)
      return int32_t((((packed_bh ^ uint32_t(lz)) >> 8) & 0xFFu) << 8);
    else
      return 0;
  };
  auto get_kz = [&](int32_t lz) __attribute__((always_inline)) -> int32_t {
    if constexpr (IsBSHD)
      return int32_t((packed_bh ^ uint32_t(lz)) >> 16);
    else
      return bh_kv;
  };

  typename T::TiledMma_dV_dK mma_dkv;
  Tensor                     acc_dkv_0 = partition_fragment_C(mma_dkv, Shape<_128, _64>{});
  Tensor                     acc_dkv_1 = partition_fragment_C(mma_dkv, Shape<_128, _64>{});
  clear(acc_dkv_0);
  clear(acc_dkv_1);
  mma_dkv.accumulate_ = MP31::SQMMA::ScaleOut::One;

  int32_t const dBaseK = make_sqmma_desc_i32<SG::SWIZZLE_GRANULARITY_B16, LS::B256>(smem.smem_kt_0.data());
  int32_t const dBaseM = make_sqmma_desc_i32<SG::SWIZZLE_GRANULARITY_B32, LS::B256>(smem.smem_pt_ds.data());

  // ===========================================================================
  // ROLE 1: CONSUMER C0 (WS0+WS1, tid 0..255)
  // ===========================================================================
  if (tid < 256) {
    typename T::TiledMma_S_dP mma_s;
    Tensor                    acc_s  = partition_fragment_C(mma_s, Shape<_32, _128>{});
    Tensor                    acc_dp = partition_fragment_C(mma_s, Shape<_32, _128>{});
    Tensor                    s_mn   = make_tensor(acc_s.data(), layout_acc_mn(mma_s, acc_s.layout()));
    Tensor                    dp_mn  = make_tensor(acc_dp.data(), layout_acc_mn(mma_s, acc_dp.layout()));

    uint4* const pt_u4  = reinterpret_cast<uint4*>(smem.smem_pt_ds.data());
    uint4* const dst_u4 = reinterpret_cast<uint4*>(smem.smem_b0.data());

    int32_t const  q_r0     = ws_in_grp * 32 + r_in16;
    int32_t const  q_r1     = q_r0 + 16;
    uint32_t const sw0_sg32 = uint32_t(k_lane) ^ (uint32_t(q_r0) & 7u);
    uint32_t const sw1_sg32 = uint32_t(k_lane) ^ (uint32_t(q_r1) & 7u);
    uint32_t const m0_sg16  = uint32_t(q_r0) & 15u;
    uint32_t const m1_sg16  = uint32_t(q_r1) & 15u;

    int32_t const k_tok1     = (IsAligned || (k_tok0 + 64 < params.S_kv)) ? (k_tok0 + 64) : 0;
    float const   sc_log2    = params.softmax_scale_log2;
    float const   sc         = params.softmax_scale;
    int64_t const bh_row_off = int64_t(bh_q) * params.S_q;
    int32_t const ws_k_off   = ws_in_grp * 32 * 256;
    int32_t const ws_m_off   = ws_in_grp * 128;

    int32_t const c_rel_base = q_r0 + params.causal_offset - k_tok0 - (k_lane << 4);
    int32_t const kc0        = k_tok0 + k_lane * 16;
    int32_t const kv_max     = params.S_kv - 1;
    int32_t const q_max      = params.S_q - 1;

    // Prologue: fire step 0 Q_k_lo (B0), Q_k_hi (B1), dO_k_lo (B2)
    {
      int32_t const q_y_step0 = (IsCausal ? qb_start : qb_off_nc) * 64;
      if (tid == 0) {
        int32_t const qx0 = get_qx0(0);
        int32_t const qz  = get_qz(0);
        mutlass::arch::AsyncTransactionBarrier::expect_transaction(kBarQkLoFull, T::kHalfTileBytes);
        Tme3D_B16::copy(&params.desc_q, kBarQkLoFull, smem.smem_b0.data(), qx0, q_y_step0, qz, 128, 64, 1);
      }
      mutlass::arch::AsyncBarrier::arrive(kBarQkLoFull);

      if (tid == 0) {
        int32_t const qx0 = get_qx0(0);
        int32_t const qz  = get_qz(0);
        mutlass::arch::AsyncTransactionBarrier::expect_transaction(kBarQkHiFull, T::kHalfTileBytes);
        Tme3D_B16::copy(&params.desc_q, kBarQkHiFull, smem.smem_b1.data(), qx0 + 128, q_y_step0, qz, 128, 64, 1);
      }
      mutlass::arch::AsyncBarrier::arrive(kBarQkHiFull);

      if (tid == 0) {
        int32_t const qx0 = get_qx0(0);
        int32_t const qz  = get_qz(0);
        mutlass::arch::AsyncTransactionBarrier::expect_transaction(kBarDokLoFull, T::kHalfTileBytes);
        Tme3D_B16::copy(&params.desc_do, kBarDokLoFull, smem.smem_b2.data(), qx0, q_y_step0, qz, 128, 64, 1);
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
        qb              = (s < params.N_q) ? s : (s - params.N_q);
      }
      int32_t const q_tok0 = qb * 64;
      int32_t const licm_z = (params.B == -999) ? step : 0;
      int32_t const baseK  = dBaseK + licm_z;
      int32_t const baseM  = dBaseM + licm_z;

      float   lse0 = 0.0f, lse1 = 0.0f, del0 = 0.0f, del1 = 0.0f;
      int32_t lim0 = kv_max;
      int32_t lim1 = kv_max;
      if constexpr (IsAligned && !IsCausal) {
        int64_t const row0 = bh_row_off + q_tok0 + q_r0;
        lse0               = params.ptr_lse_log2[row0];
        lse1               = params.ptr_lse_log2[row0 + 16];
        del0               = params.ptr_delta_s[row0];
        del1               = params.ptr_delta_s[row0 + 16];
      } else if constexpr (!IsAligned) {
        int32_t const qt0      = q_tok0 + q_r0;
        int32_t const qt1      = qt0 + 16;
        int32_t const qt0_safe = (qt0 < params.S_q) ? qt0 : q_max;
        int32_t const qt1_safe = (qt1 < params.S_q) ? qt1 : q_max;
        lse0                   = (qt0 < params.S_q) ? params.ptr_lse_log2[bh_row_off + qt0_safe] : 1e30f;
        lse1                   = (qt1 < params.S_q) ? params.ptr_lse_log2[bh_row_off + qt1_safe] : 1e30f;
        del0                   = (qt0 < params.S_q) ? params.ptr_delta_s[bh_row_off + qt0_safe] : 0.0f;
        del1                   = (qt1 < params.S_q) ? params.ptr_delta_s[bh_row_off + qt1_safe] : 0.0f;
        if constexpr (IsCausal) {
          if (qb < qb_diag_end) {
            int32_t const c0 = qt0 + params.causal_offset;
            int32_t const c1 = qt1 + params.causal_offset;
            lim0             = (c0 < kv_max) ? c0 : kv_max;
            lim1             = (c1 < kv_max) ? c1 : kv_max;
          }
        }
      }

      // 1a. S_lo (B0 + kt_0 -> acc_s) [1]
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
      }

      // 1b. S_hi (B1 + kt_1 -> acc_s) [2]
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

      // 2a. dP_lo (B2 + vt_0 -> acc_dp) BACK-TO-BACK [2]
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

      // P = exp2(S * sc_log2 - lse) OVERLAPPED WITH dP_lo
      {
        float const nl0  = -lse0;
        float const nl1  = -lse1;
        int32_t     rel0 = 16;
        int32_t     rel1 = 16;
        if constexpr (IsCausal && IsAligned) {
          rel0 = (qb < qb_diag_end) ? (q_tok0 + c_rel_base) : 16;
          rel1 = rel0 + 16;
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
          if constexpr (IsCausal && IsAligned) {
            v0.x = (g * 4 + 0 <= rel0) ? v0.x : -1e30f;
            v0.y = (g * 4 + 1 <= rel0) ? v0.y : -1e30f;
            v0.z = (g * 4 + 2 <= rel0) ? v0.z : -1e30f;
            v0.w = (g * 4 + 3 <= rel0) ? v0.w : -1e30f;
            v1.x = (g * 4 + 0 <= rel1) ? v1.x : -1e30f;
            v1.y = (g * 4 + 1 <= rel1) ? v1.y : -1e30f;
            v1.z = (g * 4 + 2 <= rel1) ? v1.z : -1e30f;
            v1.w = (g * 4 + 3 <= rel1) ? v1.w : -1e30f;
          } else if constexpr (!IsAligned) {
            v0.x = (kc0 + g * 4 + 0 <= lim0) ? v0.x : -1e30f;
            v0.y = (kc0 + g * 4 + 1 <= lim0) ? v0.y : -1e30f;
            v0.z = (kc0 + g * 4 + 2 <= lim0) ? v0.z : -1e30f;
            v0.w = (kc0 + g * 4 + 3 <= lim0) ? v0.w : -1e30f;
            v1.x = (kc0 + g * 4 + 0 <= lim1) ? v1.x : -1e30f;
            v1.y = (kc0 + g * 4 + 1 <= lim1) ? v1.y : -1e30f;
            v1.z = (kc0 + g * 4 + 2 <= lim1) ? v1.z : -1e30f;
            v1.w = (kc0 + g * 4 + 3 <= lim1) ? v1.w : -1e30f;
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

      // 2b. dP_hi (B0 + vt_1 -> acc_dp) [2]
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
      }

      fa256_mp31::warpsquad_wait<1>();
      mutlass::arch::AsyncBarrier::arrive(kBarDokLoEmpty);

      // Write P^T to smem_pt_ds OVERLAPPED WITH dP_hi
      mutlass::arch::AsyncBarrier::wait(kBarDsEmpty, ph ^ 1u);
      {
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

      // 3a. dV_lo (pt_ds + B1 -> acc_dkv_0) BACK-TO-BACK [2]
      mutlass::arch::AsyncBarrier::wait(kBarPtReady, ph);
      mutlass::arch::AsyncTransactionBarrier::wait(kBarDomnLoFull, ph);
      mute::gemm(mma_dkv, wrap_sqmma_desc(baseM), wrap_sqmma_desc(baseM + 32768 + ws_m_off), acc_dkv_0);
      fa256_mp31::warpsquad_commit_batch();

      fa256_mp31::warpsquad_wait<1>();

      // Compute dS math OVERLAPPED WITH dV_lo
      uint4 pk0_0, pk0_1, pk1_0, pk1_1;
      {
        float const nd0 = -del0;
        float const nd1 = -del1;
        pk0_0           = pack8_direct_u4<Element>(make_float4(s_mn(_0{}, 0) * fmaf(sc, dp_mn(_0{}, 0), nd0),
                                                     s_mn(_0{}, 1) * fmaf(sc, dp_mn(_0{}, 1), nd0),
                                                     s_mn(_0{}, 2) * fmaf(sc, dp_mn(_0{}, 2), nd0),
                                                     s_mn(_0{}, 3) * fmaf(sc, dp_mn(_0{}, 3), nd0)),
                                         make_float4(s_mn(_0{}, 4) * fmaf(sc, dp_mn(_0{}, 4), nd0),
                                                     s_mn(_0{}, 5) * fmaf(sc, dp_mn(_0{}, 5), nd0),
                                                     s_mn(_0{}, 6) * fmaf(sc, dp_mn(_0{}, 6), nd0),
                                                     s_mn(_0{}, 7) * fmaf(sc, dp_mn(_0{}, 7), nd0)));
        pk0_1           = pack8_direct_u4<Element>(make_float4(s_mn(_0{}, 8) * fmaf(sc, dp_mn(_0{}, 8), nd0),
                                                     s_mn(_0{}, 9) * fmaf(sc, dp_mn(_0{}, 9), nd0),
                                                     s_mn(_0{}, 10) * fmaf(sc, dp_mn(_0{}, 10), nd0),
                                                     s_mn(_0{}, 11) * fmaf(sc, dp_mn(_0{}, 11), nd0)),
                                         make_float4(s_mn(_0{}, 12) * fmaf(sc, dp_mn(_0{}, 12), nd0),
                                                     s_mn(_0{}, 13) * fmaf(sc, dp_mn(_0{}, 13), nd0),
                                                     s_mn(_0{}, 14) * fmaf(sc, dp_mn(_0{}, 14), nd0),
                                                     s_mn(_0{}, 15) * fmaf(sc, dp_mn(_0{}, 15), nd0)));
        pk1_0           = pack8_direct_u4<Element>(make_float4(s_mn(_1{}, 0) * fmaf(sc, dp_mn(_1{}, 0), nd1),
                                                     s_mn(_1{}, 1) * fmaf(sc, dp_mn(_1{}, 1), nd1),
                                                     s_mn(_1{}, 2) * fmaf(sc, dp_mn(_1{}, 2), nd1),
                                                     s_mn(_1{}, 3) * fmaf(sc, dp_mn(_1{}, 3), nd1)),
                                         make_float4(s_mn(_1{}, 4) * fmaf(sc, dp_mn(_1{}, 4), nd1),
                                                     s_mn(_1{}, 5) * fmaf(sc, dp_mn(_1{}, 5), nd1),
                                                     s_mn(_1{}, 6) * fmaf(sc, dp_mn(_1{}, 6), nd1),
                                                     s_mn(_1{}, 7) * fmaf(sc, dp_mn(_1{}, 7), nd1)));
        pk1_1           = pack8_direct_u4<Element>(make_float4(s_mn(_1{}, 8) * fmaf(sc, dp_mn(_1{}, 8), nd1),
                                                     s_mn(_1{}, 9) * fmaf(sc, dp_mn(_1{}, 9), nd1),
                                                     s_mn(_1{}, 10) * fmaf(sc, dp_mn(_1{}, 10), nd1),
                                                     s_mn(_1{}, 11) * fmaf(sc, dp_mn(_1{}, 11), nd1)),
                                         make_float4(s_mn(_1{}, 12) * fmaf(sc, dp_mn(_1{}, 12), nd1),
                                                     s_mn(_1{}, 13) * fmaf(sc, dp_mn(_1{}, 13), nd1),
                                                     s_mn(_1{}, 14) * fmaf(sc, dp_mn(_1{}, 14), nd1),
                                                     s_mn(_1{}, 15) * fmaf(sc, dp_mn(_1{}, 15), nd1)));
      }

      // 3b. dV_hi (pt_ds + B2 -> acc_dkv_1) [2]
      mutlass::arch::AsyncTransactionBarrier::wait(kBarDomnHiFull, ph);
      mute::gemm(mma_dkv, wrap_sqmma_desc(baseM), wrap_sqmma_desc(baseM + 49152 + ws_m_off), acc_dkv_1);
      fa256_mp31::warpsquad_commit_batch();

      fa256_mp31::warpsquad_wait<1>();
      mutlass::arch::AsyncBarrier::arrive(kBarDomnLoEmpty);

      // Write dS^T into B0 OVERLAPPED WITH dV_hi
      {
        dst_u4[q_r0 * 16 + sw0_sg32 * 2 + 0] = pk0_0;
        dst_u4[q_r0 * 16 + sw0_sg32 * 2 + 1] = pk0_1;
        dst_u4[q_r1 * 16 + sw1_sg32 * 2 + 0] = pk1_0;
        dst_u4[q_r1 * 16 + sw1_sg32 * 2 + 1] = pk1_1;
      }
      mp31_lma_wait();
      mutlass::arch::AsyncBarrier::arrive(kBarDstFull);

      fa256_mp31::warpsquad_wait<0>();
      mutlass::arch::AsyncBarrier::arrive(kBarDomnHiEmpty);
      mutlass::arch::AsyncBarrier::wait(kBarDomnHiEmpty, ph);

      // C0 fires Q_mn_hi -> B2 IMMEDIATELY while C1 runs dK_lo
      if (tid == 0) {
        mutlass::arch::AsyncTransactionBarrier::expect_transaction(kBarQmnHiFull, T::kHalfTileBytes);
        Tme3D_B32::copy(&params.desc_q,
                        kBarQmnHiFull,
                        smem.smem_b2.data(),
                        get_qx0(licm_z) + 128,
                        q_tok0,
                        get_qz(licm_z),
                        128,
                        64,
                        1);
      }
      mutlass::arch::AsyncBarrier::arrive(kBarQmnHiFull);

      // Write dS (SG16) to smem_pt_ds
      {
        pt_u4[q_r0 * 16 + (uint32_t(k_lane * 2 + 0) ^ m0_sg16)] = pk0_0;
        pt_u4[q_r0 * 16 + (uint32_t(k_lane * 2 + 1) ^ m0_sg16)] = pk0_1;
        pt_u4[q_r1 * 16 + (uint32_t(k_lane * 2 + 0) ^ m1_sg16)] = pk1_0;
        pt_u4[q_r1 * 16 + (uint32_t(k_lane * 2 + 1) ^ m1_sg16)] = pk1_1;
      }
      mp31_lma_wait();
      mutlass::arch::AsyncBarrier::arrive(kBarDsFull);

      // 4. 3-SLOT RING FEED: K0->B1, (K1->B2 + K2->B0), K3->B1
      {
        int32_t const ky0 = k_tok0 + licm_z;
        int32_t const ky1 = k_tok1 + licm_z;

        mutlass::arch::AsyncBarrier::wait(kBarQmnLoEmpty, ph);
        if (tid == 0) {
          mutlass::arch::AsyncTransactionBarrier::expect_transaction(kBarK0Full, T::kHalfTileBytes);
          Tme3D_B32::copy(
              &params.desc_k, kBarK0Full, smem.smem_b1.data(), get_kx0(licm_z), ky0, get_kz(licm_z), 128, 64, 1);
        }
        mutlass::arch::AsyncBarrier::arrive(kBarK0Full);

        mutlass::arch::AsyncBarrier::wait(kBarQmnHiEmpty, ph);
        if (tid == 0) {
          mutlass::arch::AsyncTransactionBarrier::expect_transaction(kBarK1Full, T::kHalfTileBytes);
          Tme3D_B32::copy(
              &params.desc_k, kBarK1Full, smem.smem_b2.data(), get_kx0(licm_z), ky1, get_kz(licm_z), 128, 64, 1);
        }
        mutlass::arch::AsyncBarrier::arrive(kBarK1Full);

        if (tid == 0) {
          mutlass::arch::AsyncTransactionBarrier::expect_transaction(kBarK2Full, T::kHalfTileBytes);
          Tme3D_B32::copy(
              &params.desc_k, kBarK2Full, smem.smem_b0.data(), get_kx0(licm_z) + 128, ky0, get_kz(licm_z), 128, 64, 1);
        }
        mutlass::arch::AsyncBarrier::arrive(kBarK2Full);

        mutlass::arch::AsyncBarrier::wait(kBarK0Empty, ph);
        if (tid == 0) {
          mutlass::arch::AsyncTransactionBarrier::expect_transaction(kBarK3Full, T::kHalfTileBytes);
          Tme3D_B32::copy(
              &params.desc_k, kBarK3Full, smem.smem_b1.data(), get_kx0(licm_z) + 128, ky1, get_kz(licm_z), 128, 64, 1);
        }
        mutlass::arch::AsyncBarrier::arrive(kBarK3Full);
      }

      // 5. Prefetch NEXT step: dO_k_lo(next)->B2 at K1Empty, Q_k_lo(next)->B0 at K2Empty
      if (step + 1 < n_steps) {
        int32_t qb_n;
        if constexpr (IsCausal) {
          qb_n = qb + 1;
        } else {
          int32_t const nx = qb + 1;
          qb_n             = (nx < params.N_q) ? nx : 0;
        }
        int32_t const qy_n = qb_n * 64 + licm_z;

        mutlass::arch::AsyncBarrier::wait(kBarK1Empty, ph);
        if (tid == 0) {
          mutlass::arch::AsyncTransactionBarrier::expect_transaction(kBarDokLoFull, T::kHalfTileBytes);
          Tme3D_B16::copy(
              &params.desc_do, kBarDokLoFull, smem.smem_b2.data(), get_qx0(licm_z), qy_n, get_qz(licm_z), 128, 64, 1);
        }
        mutlass::arch::AsyncBarrier::arrive(kBarDokLoFull);

        mutlass::arch::AsyncBarrier::wait(kBarK2Empty, ph);
        if (tid == 0) {
          mutlass::arch::AsyncTransactionBarrier::expect_transaction(kBarQkLoFull, T::kHalfTileBytes);
          Tme3D_B16::copy(
              &params.desc_q, kBarQkLoFull, smem.smem_b0.data(), get_qx0(licm_z), qy_n, get_qz(licm_z), 128, 64, 1);
        }
        mutlass::arch::AsyncBarrier::arrive(kBarQkLoFull);
      }

      ph ^= 1u;
    }

    // Epilogue dV via idle smem_vt_0+1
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

    int32_t const c32      = tid & 31;
    int32_t const r8       = tid >> 5;
    bool const    dkv_bshd = IsBSHD && (params.gqa_ratio == 1);
    int32_t const epi_b    = int32_t(packed_bh >> 16);
    int32_t const epi_h    = int32_t(packed_bh & 0xFFu);
    int64_t const dkv_base_u4 =
        dkv_bshd ? ((int64_t(epi_b) * params.S_kv * params.H_q + epi_h) * 32) : (int64_t(bh_q) * params.S_kv * 32);
    int64_t const dkv_stride_u4 = dkv_bshd ? (int64_t(params.H_q) * 32) : 32LL;
    MUTLASS_PRAGMA_UNROLL
    for (int p = 0; p < 16; ++p) {
      int32_t const kr    = p * 8 + r8;
      int32_t const k_tok = k_tok0 + kr;
      if (IsAligned || k_tok < params.S_kv) {
        uint4 const v = reinterpret_cast<uint4 const*>(s_dv + kr * 256)[c32];
        __stcs(reinterpret_cast<uint4*>(params.ptr_dv) + dkv_base_u4 + int64_t(k_tok) * dkv_stride_u4 + c32, v);
      }
    }
    return;
  }

  // ===========================================================================
  // ROLE 2: CONSUMER C1 (WS2+WS3, tid 256..511)
  // ===========================================================================
  {
    int32_t const ltid = tid - 256;

    typename T::TiledMma_dQ mma_dq;
    Tensor                  acc_dq_lo = partition_fragment_C(mma_dq, Shape<_64, _64>{});
    Tensor                  acc_dq_hi = partition_fragment_C(mma_dq, Shape<_64, _64>{});
    Tensor                  dq_lo_mn  = make_tensor(acc_dq_lo.data(), layout_acc_mn(mma_dq, acc_dq_lo.layout()));
    Tensor                  dq_hi_mn  = make_tensor(acc_dq_hi.data(), layout_acc_mn(mma_dq, acc_dq_hi.layout()));

    int32_t const ws_m_off    = ws_in_grp * 128;
    int64_t const bh_row      = int64_t(bh_q) * params.S_q;
    int32_t       prev_q_tok0 = 0;

    uint32_t ph = 0u;
    MUTLASS_PRAGMA_NO_UNROLL
    for (int32_t step = 0; step < n_steps; ++step) {
      int32_t qb;
      if constexpr (IsCausal) {
        qb = qb_start + step;
      } else {
        int32_t const s = qb_off_nc + step;
        qb              = (s < params.N_q) ? s : (s - params.N_q);
      }
      int32_t const q_tok0 = qb * 64;
      int32_t const licm_z = (params.B == -999) ? step : 0;
      int32_t const baseK  = dBaseK + licm_z;
      int32_t const baseM  = dBaseM + licm_z;

      // Gap 1 (during S_lo): 8 atomics (dQ_lo r=0..1)
      if (step > 0) {
        flush_dq_half_acc<Element, UsePackedAtomic, 0, 0, 2>(
            dq_lo_mn, params.ptr_dq_acc, bh_row, prev_q_tok0, params.S_q, r_in16, k_lane, ws_in_grp);
      }
      mutlass::arch::AsyncBarrier::wait(kBarQkLoEmpty, ph);
      if (tid == 256) {
        mutlass::arch::AsyncTransactionBarrier::expect_transaction(kBarDokHiFull, T::kHalfTileBytes);
        Tme3D_B16::copy(&params.desc_do,
                        kBarDokHiFull,
                        smem.smem_b0.data(),
                        get_qx0(licm_z) + 128,
                        q_tok0,
                        get_qz(licm_z),
                        128,
                        64,
                        1);
      }
      mutlass::arch::AsyncBarrier::arrive(kBarDokHiFull);

      // Gap 2 (during S_hi): 8 atomics (dQ_lo r=2..3)
      if (step > 0) {
        flush_dq_half_acc<Element, UsePackedAtomic, 0, 2, 4>(
            dq_lo_mn, params.ptr_dq_acc, bh_row, prev_q_tok0, params.S_q, r_in16, k_lane, ws_in_grp);
      }
      mutlass::arch::AsyncBarrier::wait(kBarQkHiEmpty, ph);
      if (tid == 256) {
        mutlass::arch::AsyncTransactionBarrier::expect_transaction(kBarDomnLoFull, T::kHalfTileBytes);
        Tme3D_B32::copy(
            &params.desc_do, kBarDomnLoFull, smem.smem_b1.data(), get_qx0(licm_z), q_tok0, get_qz(licm_z), 128, 64, 1);
      }
      mutlass::arch::AsyncBarrier::arrive(kBarDomnLoFull);

      // Gap 3 (during dP_lo + exp2): 8 atomics (dQ_hi r=0..1)
      if (step > 0) {
        flush_dq_half_acc<Element, UsePackedAtomic, 1, 0, 2>(
            dq_hi_mn, params.ptr_dq_acc, bh_row, prev_q_tok0, params.S_q, r_in16, k_lane, ws_in_grp);
      }
      mutlass::arch::AsyncBarrier::wait(kBarDokLoEmpty, ph);
      if (tid == 256) {
        mutlass::arch::AsyncTransactionBarrier::expect_transaction(kBarDomnHiFull, T::kHalfTileBytes);
        Tme3D_B32::copy(&params.desc_do,
                        kBarDomnHiFull,
                        smem.smem_b2.data(),
                        get_qx0(licm_z) + 128,
                        q_tok0,
                        get_qz(licm_z),
                        128,
                        64,
                        1);
      }
      mutlass::arch::AsyncBarrier::arrive(kBarDomnHiFull);

      // Gap 4 (during dP_hi + P^T + dV_lo): 8 atomics (dQ_hi r=2..3)
      if (step > 0) {
        flush_dq_half_acc<Element, UsePackedAtomic, 1, 2, 4>(
            dq_hi_mn, params.ptr_dq_acc, bh_row, prev_q_tok0, params.S_q, r_in16, k_lane, ws_in_grp);
      }
      mutlass::arch::AsyncBarrier::wait(kBarDomnLoEmpty, ph);
      if (tid == 256) {
        mutlass::arch::AsyncTransactionBarrier::expect_transaction(kBarQmnLoFull, T::kHalfTileBytes);
        Tme3D_B32::copy(
            &params.desc_q, kBarQmnLoFull, smem.smem_b1.data(), get_qx0(licm_z), q_tok0, get_qz(licm_z), 128, 64, 1);
      }
      mutlass::arch::AsyncBarrier::arrive(kBarQmnLoFull);

      // dK += dS^T (B0) @ Q_mn (B1, B2)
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

      // CONTINUOUS 4-SQMMA dQ STREAM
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
          qb_n             = (nx < params.N_q) ? nx : 0;
        }
        int32_t const qy_n = qb_n * 64 + licm_z;
        mutlass::arch::AsyncBarrier::arrive(kBarK3Empty);
        mutlass::arch::AsyncBarrier::wait(kBarK3Empty, ph);
        if (tid == 256) {
          mutlass::arch::AsyncTransactionBarrier::expect_transaction(kBarQkHiFull, T::kHalfTileBytes);
          Tme3D_B16::copy(&params.desc_q,
                          kBarQkHiFull,
                          smem.smem_b1.data(),
                          get_qx0(licm_z) + 128,
                          qy_n,
                          get_qz(licm_z),
                          128,
                          64,
                          1);
        }
        mutlass::arch::AsyncBarrier::arrive(kBarQkHiFull);
      }

      prev_q_tok0 = q_tok0;
      ph ^= 1u;
    }

    flush_dq_half_acc<Element, UsePackedAtomic, 0>(
        dq_lo_mn, params.ptr_dq_acc, bh_row, prev_q_tok0, params.S_q, r_in16, k_lane, ws_in_grp);
    flush_dq_half_acc<Element, UsePackedAtomic, 1>(
        dq_hi_mn, params.ptr_dq_acc, bh_row, prev_q_tok0, params.S_q, r_in16, k_lane, ws_in_grp);

    // Epilogue dK via idle smem_kt_0+1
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

    int32_t const c32      = ltid & 31;
    int32_t const r8       = ltid >> 5;
    bool const    dkv_bshd = IsBSHD && (params.gqa_ratio == 1);
    int32_t const epi_b    = int32_t(packed_bh >> 16);
    int32_t const epi_h    = int32_t(packed_bh & 0xFFu);
    int64_t const dkv_base_u4 =
        dkv_bshd ? ((int64_t(epi_b) * params.S_kv * params.H_q + epi_h) * 32) : (int64_t(bh_q) * params.S_kv * 32);
    int64_t const dkv_stride_u4 = dkv_bshd ? (int64_t(params.H_q) * 32) : 32LL;
    MUTLASS_PRAGMA_UNROLL
    for (int p = 0; p < 16; ++p) {
      int32_t const kr    = p * 8 + r8;
      int32_t const k_tok = k_tok0 + kr;
      if (IsAligned || k_tok < params.S_kv) {
        uint4 const v = reinterpret_cast<uint4 const*>(s_dk + kr * 256)[c32];
        __stcs(reinterpret_cast<uint4*>(params.ptr_dk) + dkv_base_u4 + int64_t(k_tok) * dkv_stride_u4 + c32, v);
      }
    }
  }
}

template <class Element, bool IsCausal, bool IsAligned, bool UsePackedAtomic, bool IsBSHD>
static int launch_a3_typed(Element const* ptr_q,
                           Element const* ptr_k,
                           Element const* ptr_v,
                           Element const* ptr_o,
                           Element const* ptr_do,
                           float const*   ptr_lse,
                           Element*       ptr_dq,
                           Element*       ptr_dk,
                           Element*       ptr_dv,
                           int32_t        B,
                           int32_t        H_q,
                           int32_t        H_kv,
                           int32_t        S_q,
                           int32_t        S_kv,
                           int64_t        lse_stride_b,
                           int64_t        lse_stride_h,
                           int64_t        lse_stride_s,
                           float          softmax_scale,
                           musaStream_t   stream) {
  int dev = 0;
  musaGetDevice(&dev);

  int32_t const BH_q           = B * H_q;
  int32_t const BH_kv          = B * H_kv;
  int64_t const q_rows         = int64_t(BH_q) * S_q;
  int64_t const dq_floats      = UsePackedAtomic ? (q_rows * 128) : (q_rows * 256);
  bool const    is_gqa         = (H_q != H_kv);
  int64_t const kv_stage_bytes = is_gqa ? (int64_t(BH_q) * S_kv * 256 * sizeof(Element)) : 0;

  Fa256Workspace* ws = nullptr;
  musaError_t     e  = ensure_fa256_workspace(dev, q_rows, dq_floats, kv_stage_bytes, stream, &ws);
  if (e != musaSuccess) return int(e);

  {
    dim3 const g_pre(uint32_t((S_q + 7) / 8), uint32_t(BH_q), 1u);
    preprocess_delta_lse_layout_kernel<Element, IsBSHD><<<g_pre, dim3(256), 0, stream>>>(ptr_o,
                                                                                         ptr_do,
                                                                                         ptr_lse,
                                                                                         ws->delta_s,
                                                                                         ws->lse_log2,
                                                                                         B,
                                                                                         H_q,
                                                                                         S_q,
                                                                                         lse_stride_b,
                                                                                         lse_stride_h,
                                                                                         lse_stride_s,
                                                                                         softmax_scale);
  }

  A3Params<Element> params{};
  MUresult          mr;
  if constexpr (IsBSHD) {
    mr = make_tme_3d_bshd_batched(&params.desc_q, ptr_q, B, S_q, H_q);
    if (mr != MUSA_SUCCESS) return -101;
    mr = make_tme_3d_bshd_batched(&params.desc_do, ptr_do, B, S_q, H_q);
    if (mr != MUSA_SUCCESS) return -102;
    mr = make_tme_3d_bshd_batched(&params.desc_k, ptr_k, B, S_kv, H_kv);
    if (mr != MUSA_SUCCESS) return -103;
  } else {
    mr = make_tme_3d_bhsd(&params.desc_q, ptr_q, BH_q, S_q);
    if (mr != MUSA_SUCCESS) return -101;
    mr = make_tme_3d_bhsd(&params.desc_do, ptr_do, BH_q, S_q);
    if (mr != MUSA_SUCCESS) return -102;
    mr = make_tme_3d_bhsd(&params.desc_k, ptr_k, BH_kv, S_kv);
    if (mr != MUSA_SUCCESS) return -103;
  }

  int32_t const N_kv      = (S_kv + 127) / 128;
  int32_t const gqa_ratio = H_q / H_kv;
  int32_t       head_grp  = (S_kv >= 16384) ? 2 : 4;
  int32_t       k_chunk   = (S_kv >= 16384) ? 32 : ((S_kv >= 8192) ? 16 : ((S_kv >= 4096) ? 4 : 8));
  head_grp                = max(1, min(head_grp, BH_q));
  k_chunk                 = max(1, min(k_chunk, N_kv));

  params.ptr_k        = ptr_k;
  params.ptr_v        = ptr_v;
  params.ptr_lse_log2 = ws->lse_log2;
  params.ptr_delta_s  = ws->delta_s;
  params.ptr_dk       = is_gqa ? reinterpret_cast<Element*>(ws->dk_stage) : ptr_dk;
  params.ptr_dv       = is_gqa ? reinterpret_cast<Element*>(ws->dv_stage) : ptr_dv;
  params.ptr_dq_acc   = ws->dq_acc;

  params.B                  = B;
  params.H_q                = H_q;
  params.H_kv               = H_kv;
  params.gqa_ratio          = gqa_ratio;
  params.S_q                = S_q;
  params.S_kv               = S_kv;
  params.N_q                = (S_q + 63) / 64;
  params.N_kv               = N_kv;
  params.head_grp           = head_grp;
  params.k_chunk            = k_chunk;
  params.causal_offset      = S_kv - S_q;
  params.softmax_scale      = softmax_scale;
  params.softmax_scale_log2 = softmax_scale * kLog2e;

  constexpr size_t kSmemBytes = 192 * 1024;
  auto             fn         = fa256_bwd_a3_kernel<Element, IsCausal, IsAligned, UsePackedAtomic, IsBSHD>;
  static int       s_init[16] = {0};
  if (!s_init[dev & 15]) {
    musaFuncSetAttribute(
        reinterpret_cast<void const*>(fn), musaFuncAttributeMaxDynamicSharedMemorySize, int(kSmemBytes));
    s_init[dev & 15] = 1;
  }

  dim3 grid = IsCausal ? dim3(uint32_t(BH_q * N_kv), 1u, 1u) : dim3(uint32_t(N_kv), uint32_t(BH_q), 1u);
  fn<<<grid, dim3(512), kSmemBytes, stream>>>(params);

  dim3 const g_fin(uint32_t((S_q + 7) / 8), uint32_t(BH_q), 1u);
  if constexpr (UsePackedAtomic) {
    finalize_and_zero_dq_packed_layout_kernel<Element, IsBSHD>
        <<<g_fin, dim3(256), 0, stream>>>(ws->dq_acc, ptr_dq, H_q, S_q);
  } else {
    finalize_and_zero_dq_f32_layout_kernel<Element, IsBSHD>
        <<<g_fin, dim3(256), 0, stream>>>(ws->dq_acc, ptr_dq, H_q, S_q);
  }

  if (is_gqa) {
    dim3 const g_gqa(uint32_t((S_kv + 7) / 8), uint32_t(BH_kv), 1u);
    gqa_reduce_dkv_d256_layout_kernel<Element, IsBSHD>
        <<<g_gqa, dim3(256), 0, stream>>>(reinterpret_cast<Element const*>(ws->dk_stage),
                                          reinterpret_cast<Element const*>(ws->dv_stage),
                                          ptr_dk,
                                          ptr_dv,
                                          H_kv,
                                          gqa_ratio,
                                          S_kv);
  }

  return int(musaGetLastError());
}

template <class Element, bool IsBSHD>
static int dispatch_a3_layout(Element const* pq,
                              Element const* pk,
                              Element const* pv,
                              Element const* po,
                              Element const* pdo,
                              float const*   pl,
                              Element*       pdq,
                              Element*       pdk,
                              Element*       pdv,
                              int32_t        B,
                              int32_t        H_q,
                              int32_t        H_kv,
                              int32_t        S_q,
                              int32_t        S_kv,
                              int64_t        lsb,
                              int64_t        lsh,
                              int64_t        lss,
                              float          scale,
                              int32_t        is_causal,
                              int32_t        use_packed,
                              musaStream_t   stream) {
  bool const aligned = ((S_q & 63) == 0) && ((S_kv & 127) == 0);
  if (is_causal) {
    if (aligned) {
      return use_packed
                 ? launch_a3_typed<Element, true, true, true, IsBSHD>(
                       pq, pk, pv, po, pdo, pl, pdq, pdk, pdv, B, H_q, H_kv, S_q, S_kv, lsb, lsh, lss, scale, stream)
                 : launch_a3_typed<Element, true, true, false, IsBSHD>(
                       pq, pk, pv, po, pdo, pl, pdq, pdk, pdv, B, H_q, H_kv, S_q, S_kv, lsb, lsh, lss, scale, stream);
    }
    return use_packed
               ? launch_a3_typed<Element, true, false, true, IsBSHD>(
                     pq, pk, pv, po, pdo, pl, pdq, pdk, pdv, B, H_q, H_kv, S_q, S_kv, lsb, lsh, lss, scale, stream)
               : launch_a3_typed<Element, true, false, false, IsBSHD>(
                     pq, pk, pv, po, pdo, pl, pdq, pdk, pdv, B, H_q, H_kv, S_q, S_kv, lsb, lsh, lss, scale, stream);
  }
  if (aligned) {
    return use_packed
               ? launch_a3_typed<Element, false, true, true, IsBSHD>(
                     pq, pk, pv, po, pdo, pl, pdq, pdk, pdv, B, H_q, H_kv, S_q, S_kv, lsb, lsh, lss, scale, stream)
               : launch_a3_typed<Element, false, true, false, IsBSHD>(
                     pq, pk, pv, po, pdo, pl, pdq, pdk, pdv, B, H_q, H_kv, S_q, S_kv, lsb, lsh, lss, scale, stream);
  }
  return use_packed
             ? launch_a3_typed<Element, false, false, true, IsBSHD>(
                   pq, pk, pv, po, pdo, pl, pdq, pdk, pdv, B, H_q, H_kv, S_q, S_kv, lsb, lsh, lss, scale, stream)
             : launch_a3_typed<Element, false, false, false, IsBSHD>(
                   pq, pk, pv, po, pdo, pl, pdq, pdk, pdv, B, H_q, H_kv, S_q, S_kv, lsb, lsh, lss, scale, stream);
}

template <class Element>
static int dispatch_a3(void const* q,
                       void const* k,
                       void const* v,
                       void const* o,
                       void const* d_o,
                       void const* lse,
                       void*       dq,
                       void*       dk,
                       void*       dv,
                       int32_t     B,
                       int32_t     H_q,
                       int32_t     H_kv,
                       int32_t     S_q,
                       int32_t     S_kv,
                       int64_t     lsb,
                       int64_t     lsh,
                       int64_t     lss,
                       float       scale,
                       int32_t     is_causal,
                       int32_t     use_packed,
                       int32_t     is_bshd,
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
  return is_bshd ? dispatch_a3_layout<Element, true>(pq,
                                                     pk,
                                                     pv,
                                                     po,
                                                     pdo,
                                                     pl,
                                                     pdq,
                                                     pdk,
                                                     pdv,
                                                     B,
                                                     H_q,
                                                     H_kv,
                                                     S_q,
                                                     S_kv,
                                                     lsb,
                                                     lsh,
                                                     lss,
                                                     scale,
                                                     is_causal,
                                                     use_packed,
                                                     st)
                 : dispatch_a3_layout<Element, false>(pq,
                                                      pk,
                                                      pv,
                                                      po,
                                                      pdo,
                                                      pl,
                                                      pdq,
                                                      pdk,
                                                      pdv,
                                                      B,
                                                      H_q,
                                                      H_kv,
                                                      S_q,
                                                      S_kv,
                                                      lsb,
                                                      lsh,
                                                      lss,
                                                      scale,
                                                      is_causal,
                                                      use_packed,
                                                      st);
}

}  // namespace fa256_prod_a3

extern "C" {

int fa256_bwd_a3_bf16(void const* q,
                      void const* k,
                      void const* v,
                      void const* o,
                      void const* d_o,
                      void const* lse,
                      void*       dq,
                      void*       dk,
                      void*       dv,
                      int32_t     B,
                      int32_t     H_q,
                      int32_t     H_kv,
                      int32_t     S_q,
                      int32_t     S_kv,
                      int64_t     lsb,
                      int64_t     lsh,
                      int64_t     lss,
                      float       scale,
                      int32_t     is_causal,
                      int32_t     use_packed,
                      int32_t     is_bshd,
                      void*       stream_ptr) {
  return fa256_prod_a3::dispatch_a3<mutlass::bfloat16_t>(q,
                                                         k,
                                                         v,
                                                         o,
                                                         d_o,
                                                         lse,
                                                         dq,
                                                         dk,
                                                         dv,
                                                         B,
                                                         H_q,
                                                         H_kv,
                                                         S_q,
                                                         S_kv,
                                                         lsb,
                                                         lsh,
                                                         lss,
                                                         scale,
                                                         is_causal,
                                                         use_packed,
                                                         is_bshd,
                                                         stream_ptr);
}

int fa256_bwd_a3_fp16(void const* q,
                      void const* k,
                      void const* v,
                      void const* o,
                      void const* d_o,
                      void const* lse,
                      void*       dq,
                      void*       dk,
                      void*       dv,
                      int32_t     B,
                      int32_t     H_q,
                      int32_t     H_kv,
                      int32_t     S_q,
                      int32_t     S_kv,
                      int64_t     lsb,
                      int64_t     lsh,
                      int64_t     lss,
                      float       scale,
                      int32_t     is_causal,
                      int32_t     use_packed,
                      int32_t     is_bshd,
                      void*       stream_ptr) {
  return fa256_prod_a3::dispatch_a3<mutlass::half_t>(q,
                                                     k,
                                                     v,
                                                     o,
                                                     d_o,
                                                     lse,
                                                     dq,
                                                     dk,
                                                     dv,
                                                     B,
                                                     H_q,
                                                     H_kv,
                                                     S_q,
                                                     S_kv,
                                                     lsb,
                                                     lsh,
                                                     lss,
                                                     scale,
                                                     is_causal,
                                                     use_packed,
                                                     is_bshd,
                                                     stream_ptr);
}

}  // extern "C"
