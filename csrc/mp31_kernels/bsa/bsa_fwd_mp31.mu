// Extreme-throughput MP31 MUSA C++ Block-Sparse Attention FORWARD kernel.
// Round 6 Architecture:
//   - Multi-Tile Shared Producer WarpSquad (TilesPerCTA = 1/2/3): 1 Producer WS drives
//     2x128-row tiles (4 full m64 Consumer WS, 640 th/MP -> 204 regs/th, ZERO SPILLS!)
//     or 2-3x64-row tiles (3-6 Consumer WS, 512-896 th/MP, ZERO SPILLS!)
//   - Fused MP31 hardware Burst-4 __exp2f_bf / __exp2f_hf + fma_fbff/fhff Online Softmax
//     (zero scalar float2bfloat16 conversions, zero p_frag stack allocas!)
//   - QK-overlapped Burst-4 rescale_o + PV-overlapped Burst-4 Softmax + Early release_q
//   - Coalesced 128-bit uint4 Epilogue strictly inside each WarpSquad's disjoint smem_p slice
// Supports (block_m, block_n) in {(64,64), (128,128), (128,64)}, BF16 & FP16,
// CSR & dense q2k, q/kv 64-bit validity masks, top-left causal masking, and GQA.

#include <algorithm>
#include <cstdint>
#include <limits>
#include <type_traits>

#include "bsa_common.muh"

// Tunable compile-time architecture defaults (overridable via -D for A/B sweeps)
#ifndef BSA_FWD_64_TILES_PER_CTA
#define BSA_FWD_64_TILES_PER_CTA 3
#endif
#ifndef BSA_FWD_64_CONSUMERS
#define BSA_FWD_64_CONSUMERS 2
#endif
#ifndef BSA_FWD_64_KSTAGES
#define BSA_FWD_64_KSTAGES 1
#endif
#ifndef BSA_FWD_64_VSTAGES
#define BSA_FWD_64_VSTAGES 1
#endif
#ifndef BSA_FWD_64_MIN_BLOCKS
#define BSA_FWD_64_MIN_BLOCKS 1
#endif
#ifndef BSA_FWD_64_BAR_RATIO
#define BSA_FWD_64_BAR_RATIO 2
#endif

#ifndef BSA_FWD_128_TILES_PER_CTA
#define BSA_FWD_128_TILES_PER_CTA 2
#endif
#ifndef BSA_FWD_128_CONSUMERS
#define BSA_FWD_128_CONSUMERS 2
#endif
#ifndef BSA_FWD_128_KSTAGES
#define BSA_FWD_128_KSTAGES 1
#endif
#ifndef BSA_FWD_128_VSTAGES
#define BSA_FWD_128_VSTAGES 1
#endif
#ifndef BSA_FWD_128_MIN_BLOCKS
#define BSA_FWD_128_MIN_BLOCKS 1
#endif
#ifndef BSA_FWD_128_BAR_RATIO
#define BSA_FWD_128_BAR_RATIO 2
#endif

// 1 = hardware fused __exp2f_bf/__exp2f_hf + fma_fbff/fhff (zero float2bfloat16!)
// 0 = FP32 __exp2f + branchless packed RNE BF16 / half2 conversion
#ifndef BSA_FWD_FUSED_EXP2
#define BSA_FWD_FUSED_EXP2 1
#endif

// Cache hint selection: 0=NORMAL, 1=ONCE, 2=PERSIST
// Empirical A/B on MP31: CACHE_NORMAL avoids L2 pinning regressions on bin64 (+32 TFLOPS) & bin32 (+5 TFLOPS)
#ifndef BSA_FWD_Q_CACHE_HINT
#define BSA_FWD_Q_CACHE_HINT 0
#endif
#ifndef BSA_FWD_KV_CACHE_HINT
#define BSA_FWD_KV_CACHE_HINT 0
#endif

// 1 = adaptive block_m=64 dispatch (T3C2 K1V1 static for S_kv<=16384, T2C2 K2V2 Q1KV2 DynQueue for S_kv>16384)
#ifndef BSA_FWD_64_ADAPTIVE
#define BSA_FWD_64_ADAPTIVE 1
#endif

// Streaming non-allocating O store to avoid evicting hot K/V from L2: 0=normal, 1=__stcs, 2=__stwt
#ifndef BSA_FWD_STREAMING_O
#define BSA_FWD_STREAMING_O 1
#endif

// Causal alignment when S_q != S_kv:
// 0 = top-left aligned:     kv_pos <= q_pos                (PyTorch SDPA / bsa_mp31 spec)
// 1 = bottom-right aligned: kv_pos <= q_pos + (S_kv - S_q) (FlashAttention / MATE)
#ifndef BSA_FWD_CAUSAL_BOTTOM_RIGHT
#define BSA_FWD_CAUSAL_BOTTOM_RIGHT 0
#endif

namespace bsa_mp31 {

using namespace mute;

template <int HintCode>
struct CacheHintSelect {
  static constexpr TME::CacheHint value =
      (HintCode == 1) ? TME::CacheHint::CACHE_ONCE
                      : ((HintCode == 2) ? TME::CacheHint::CACHE_PERSIST : TME::CacheHint::CACHE_NORMAL);
};

// Ultra-compact 1-register Consumer pipeline helper (saves ~20 regs vs 3x Mp31TmePipeline+State!)
template <uint32_t Stages, uint32_t BarRatio, uint32_t OffsetFromSlot>
struct ConsumerFastPipe {
  static constexpr uint32_t Ring       = Stages * BarRatio;
  static constexpr bool     IsPow2Ring = (Ring > 0) && ((Ring & (Ring - 1)) == 0);
  static constexpr uint32_t Log2Ring   = (Ring == 1)    ? 0u
                                         : (Ring == 2)  ? 1u
                                         : (Ring == 4)  ? 2u
                                         : (Ring == 8)  ? 3u
                                         : (Ring == 16) ? 4u
                                                        : 0u;

  MUTLASS_DEVICE static constexpr auto stage_idx(uint32_t st) {
    if constexpr (Stages == 1) {
      return _0{};
    } else if constexpr ((Stages & (Stages - 1)) == 0) {
      return static_cast<int>(st & (Stages - 1));
    } else {
      return static_cast<int>(st % Stages);
    }
  }

  MUTLASS_DEVICE static void wait(uint32_t slot_bar_base, uint32_t st) {
    uint32_t const bar_idx = IsPow2Ring ? (st & (Ring - 1)) : (st % Ring);
    uint32_t const phase   = IsPow2Ring ? ((st >> Log2Ring) & 1u) : ((st / Ring) & 1u);
    mutlass::arch::AsyncTransactionBarrier::wait(slot_bar_base + OffsetFromSlot + bar_idx, phase);
  }

  MUTLASS_DEVICE static void release(uint32_t slot_bar_base, uint32_t st) {
    uint32_t const bar_idx = IsPow2Ring ? ((st + Stages) & (Ring - 1)) : ((st + Stages) % Ring);
    mutlass::arch::AsyncBarrier::arrive(slot_bar_base + OffsetFromSlot + Ring + bar_idx);
  }
};

// Burst-4 SIMD helpers
MUTLASS_DEVICE float4 bsa_mul_sv4(float s, float4 v) {
#if defined(__MUSA_ARCH__) && (__MUSA_ARCH__ >= 310)
  return ::mul(s, v);
#else
  return make_float4(s * v.x, s * v.y, s * v.z, s * v.w);
#endif
}

MUTLASS_DEVICE float4 bsa_fma_svs4(float a, float4 b, float c) {
#if defined(__MUSA_ARCH__) && (__MUSA_ARCH__ >= 310)
  return ::fma(a, b, c);
#else
  return make_float4(fmaf(a, b.x, c), fmaf(a, b.y, c), fmaf(a, b.z, c), fmaf(a, b.w, c));
#endif
}

// Hardware fused exp2(float4) -> 4x Element (packed as uint2) + FP32 sum4 accumulation
template <class Element>
MUTLASS_DEVICE uint2 bsa_exp2_elem4_and_acc(float4 v, float4& sum4, bool first_j) {
#if defined(__MUSA_ARCH__) && (__MUSA_ARCH__ >= 310) && (BSA_FWD_FUSED_EXP2 == 1)
  float4 const ones = make_float4(1.0f, 1.0f, 1.0f, 1.0f);
  if constexpr (std::is_same_v<Element, mutlass::bfloat16_t>) {
    __mt_bfloat164 p4 = ::__exp2f_bf(v);
    if (first_j) {
      sum4 = ::fma(p4, ones, make_float4(0.0f, 0.0f, 0.0f, 0.0f));
    } else {
      sum4 = ::fma(p4, ones, sum4);
    }
    uint2 out;
    __builtin_memcpy(&out, &p4, sizeof(out));
    return out;
  } else {
    __half4 p4 = ::__exp2f_hf(v);
    if (first_j) {
      sum4 = ::fma(p4, ones, make_float4(0.0f, 0.0f, 0.0f, 0.0f));
    } else {
      sum4 = ::fma(p4, ones, sum4);
    }
    uint2 out;
    __builtin_memcpy(&out, &p4, sizeof(out));
    return out;
  }
#else
  mute::fast_exp2(v, v);
  if (first_j) {
    sum4 = v;
  } else {
    mute::add(sum4, v, sum4);
  }
  if constexpr (std::is_same_v<Element, mutlass::bfloat16_t>) {
    // Fast branchless RNE FP32 -> BF16 pack (P in [0, 1], always finite non-negative)
    uint32_t const u0 = __float_as_uint(v.x);
    uint32_t const u1 = __float_as_uint(v.y);
    uint32_t const u2 = __float_as_uint(v.z);
    uint32_t const u3 = __float_as_uint(v.w);
    uint32_t const p0 = ((u0 + 0x7FFFu + ((u0 >> 16) & 1u)) >> 16) | ((u1 + 0x7FFFu + ((u1 >> 16) & 1u)) & 0xFFFF0000u);
    uint32_t const p1 = ((u2 + 0x7FFFu + ((u2 >> 16) & 1u)) >> 16) | ((u3 + 0x7FFFu + ((u3 >> 16) & 1u)) & 0xFFFF0000u);
    return make_uint2(p0, p1);
  } else {
    __half4 h4 = __float42half4_rn(v);
    uint2   out;
    __builtin_memcpy(&out, &h4, sizeof(out));
    return out;
  }
#endif
}

// -----------------------------------------------------------------------------
// Fused Zero-Convert Burst-4 SIMD Branchless Online Softmax
//   Directly returns packed uint4[Rows] in registers (ZERO stack allocas!)
// -----------------------------------------------------------------------------
template <int Rows, class Element>
struct OnlineSoftmaxFused {
  using TensorT  = decltype(make_tensor<float>(Shape<Int<Rows>>{}));
  using PRegType = decltype(make_tensor<uint4>(Shape<Int<Rows>>{}));
  TensorT     row_max;
  TensorT     row_sum;
  float const sm_scale_log2;

  MUTLASS_DEVICE explicit OnlineSoftmaxFused(float scale) : sm_scale_log2(scale * kLog2e) {
  }

  template <bool IsFirst, bool CheckInf, class AccQK, class TiledMmaQK>
  MUTLASS_DEVICE auto online_softmax_to_p(AccQK const& acc_qk, PRegType& p_reg, TiledMmaQK const& tiled_mma_qk) {
    Tensor acc_qk_mn = make_tensor(acc_qk.data(), layout_acc_mn(tiled_mma_qk, acc_qk.layout()));
    static_assert(size<0>(acc_qk_mn) == Rows);
    static_assert(size<1>(acc_qk_mn) == 8);
    static_assert(Rows == 2 || Rows == 4);

    Tensor correction_scales = make_tensor<float>(Shape<Int<Rows>>{});
    Tensor row_max_prev      = make_tensor<float>(Shape<Int<Rows>>{});

    // 1. Burst-4 SIMD thread-local max
    MUTLASS_PRAGMA_UNROLL
    for (int i = 0; i < size<0>(acc_qk_mn); ++i) {
      if constexpr (!IsFirst) {
        row_max_prev(i) = row_max(i);
      }
      float4 max4 = make_float4(acc_qk_mn(i, _0{}), acc_qk_mn(i, _1{}), acc_qk_mn(i, _2{}), acc_qk_mn(i, _3{}));
      float4 vec1 = make_float4(acc_qk_mn(i, _4{}), acc_qk_mn(i, _5{}), acc_qk_mn(i, _6{}), acc_qk_mn(i, _7{}));
      mute::max(max4, max4, vec1);
      float2 max2;
      mute::max(max2, make_float2(max4.x, max4.y), make_float2(max4.z, max4.w));
      float cur_max = fmaxf(max2.x, max2.y);
      if constexpr (!IsFirst) {
        cur_max = fmaxf(row_max(i), cur_max);
      }
      row_max(i) = cur_max;
    }

    // 2. Warp N-reduction for row_max
    auto          reduction_target = reduction_target_n(tiled_mma_qk);
    constexpr int red_rank         = decltype(rank(reduction_target))::value;
    for_each(make_seq<red_rank>{}, [&](auto r) {
      MUTLASS_PRAGMA_UNROLL
      for (int j = 1; j < shape<r>(reduction_target); j *= 2) {
        MUTLASS_PRAGMA_UNROLL
        for (int i = 0; i < size<0>(acc_qk_mn); ++i) {
          row_max(i) = fmaxf(row_max(i), __shfl_xor_sync(uint32_t(-1), row_max(i), stride<r>(reduction_target) * j));
        }
      }
    });

    // 3. Vectorized correction_scales (1 single burst fast_exp2 for all Rows!)
    constexpr float kNegInf = -std::numeric_limits<float>::infinity();
    if constexpr (!IsFirst) {
      if constexpr (Rows == 4) {
        float d0, d1, d2, d3;
        bool  z0 = false, z1 = false, z2 = false, z3 = false;
        if constexpr (CheckInf) {
          z0 = (row_max(_0{}) == kNegInf) || (row_max_prev(_0{}) == kNegInf);
          z1 = (row_max(_1{}) == kNegInf) || (row_max_prev(_1{}) == kNegInf);
          z2 = (row_max(_2{}) == kNegInf) || (row_max_prev(_2{}) == kNegInf);
          z3 = (row_max(_3{}) == kNegInf) || (row_max_prev(_3{}) == kNegInf);
          d0 = z0 ? 0.0f : (row_max_prev(_0{}) - row_max(_0{}));
          d1 = z1 ? 0.0f : (row_max_prev(_1{}) - row_max(_1{}));
          d2 = z2 ? 0.0f : (row_max_prev(_2{}) - row_max(_2{}));
          d3 = z3 ? 0.0f : (row_max_prev(_3{}) - row_max(_3{}));
        } else {
          d0 = row_max_prev(_0{}) - row_max(_0{});
          d1 = row_max_prev(_1{}) - row_max(_1{});
          d2 = row_max_prev(_2{}) - row_max(_2{});
          d3 = row_max_prev(_3{}) - row_max(_3{});
        }
        float4 c4 = bsa_mul_sv4(sm_scale_log2, make_float4(d0, d1, d2, d3));
        mute::fast_exp2(c4, c4);
        correction_scales(_0{}) = z0 ? 0.0f : c4.x;
        correction_scales(_1{}) = z1 ? 0.0f : c4.y;
        correction_scales(_2{}) = z2 ? 0.0f : c4.z;
        correction_scales(_3{}) = z3 ? 0.0f : c4.w;
      } else {
        float d0, d1;
        bool  z0 = false, z1 = false;
        if constexpr (CheckInf) {
          z0 = (row_max(_0{}) == kNegInf) || (row_max_prev(_0{}) == kNegInf);
          z1 = (row_max(_1{}) == kNegInf) || (row_max_prev(_1{}) == kNegInf);
          d0 = z0 ? 0.0f : (row_max_prev(_0{}) - row_max(_0{}));
          d1 = z1 ? 0.0f : (row_max_prev(_1{}) - row_max(_1{}));
        } else {
          d0 = row_max_prev(_0{}) - row_max(_0{});
          d1 = row_max_prev(_1{}) - row_max(_1{});
        }
        float2 c2 = make_float2(d0 * sm_scale_log2, d1 * sm_scale_log2);
        mute::fast_exp2(c2, c2);
        correction_scales(_0{}) = z0 ? 0.0f : c2.x;
        correction_scales(_1{}) = z1 ? 0.0f : c2.y;
      }
      MUTLASS_PRAGMA_UNROLL
      for (int i = 0; i < Rows; ++i) {
        row_sum(i) = correction_scales(i) * row_sum(i);
      }
    } else {
      MUTLASS_PRAGMA_UNROLL
      for (int i = 0; i < Rows; ++i) {
        correction_scales(i) = 1.0f;
      }
    }

    // 4. Fused Burst-4 FMA + exp2-to-Element + FP32 row_sum -> packs directly into uint4 registers!
    MUTLASS_PRAGMA_UNROLL
    for (int i = 0; i < size<0>(acc_qk_mn); ++i) {
      float const rmax          = row_max(i);
      bool const  all_neg_inf   = CheckInf ? (rmax == kNegInf) : false;
      float const neg_scale_max = all_neg_inf ? 0.0f : -(rmax * sm_scale_log2);

      float4 sum4 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
      float4 v0   = make_float4(acc_qk_mn(i, _0{}), acc_qk_mn(i, _1{}), acc_qk_mn(i, _2{}), acc_qk_mn(i, _3{}));
      v0          = bsa_fma_svs4(sm_scale_log2, v0, neg_scale_max);
      uint2 pk_lo = bsa_exp2_elem4_and_acc<Element>(v0, sum4, true);

      float4 v1   = make_float4(acc_qk_mn(i, _4{}), acc_qk_mn(i, _5{}), acc_qk_mn(i, _6{}), acc_qk_mn(i, _7{}));
      v1          = bsa_fma_svs4(sm_scale_log2, v1, neg_scale_max);
      uint2 pk_hi = bsa_exp2_elem4_and_acc<Element>(v1, sum4, false);

      p_reg(i) = make_uint4(pk_lo.x, pk_lo.y, pk_hi.x, pk_hi.y);

      float2 sum2;
      mute::add(sum2, make_float2(sum4.x, sum4.y), make_float2(sum4.z, sum4.w));
      float const row_sum_block = sum2.x + sum2.y;
      row_sum(i)                = IsFirst ? row_sum_block : (row_sum(i) + row_sum_block);
    }
    return correction_scales;
  }

  template <class AccPV, class TiledMmaPV>
  MUTLASS_DEVICE void rescale_o(AccPV& acc_pv, TiledMmaPV const& tiled_mma_pv, TensorT const& correction_scales) {
    Tensor acc_pv_mn = make_tensor(acc_pv.data(), layout_acc_mn(tiled_mma_pv, acc_pv.layout()));
    static_assert(size<0>(acc_pv_mn) == Rows);
    MUTLASS_PRAGMA_UNROLL
    for (int i = 0; i < size<0>(acc_pv_mn); ++i) {
      float const c = correction_scales(i);
      MUTLASS_PRAGMA_UNROLL
      for (int j = 0; j < size<1>(acc_pv_mn); j += 4) {
        float4 v = make_float4(acc_pv_mn(i, j + 0), acc_pv_mn(i, j + 1), acc_pv_mn(i, j + 2), acc_pv_mn(i, j + 3));
        v        = bsa_mul_sv4(c, v);
        acc_pv_mn(i, j + 0) = v.x;
        acc_pv_mn(i, j + 1) = v.y;
        acc_pv_mn(i, j + 2) = v.z;
        acc_pv_mn(i, j + 3) = v.w;
      }
    }
  }

  template <class AccPV, class TiledMmaPV>
  MUTLASS_DEVICE auto tail(AccPV& acc_pv, TiledMmaPV const& tiled_mma_pv, float sm_scale) {
    Tensor acc_pv_mn = make_tensor(acc_pv.data(), layout_acc_mn(tiled_mma_pv, acc_pv.layout()));

    auto          reduction_target = reduction_target_n(tiled_mma_pv);
    constexpr int red_rank         = decltype(rank(reduction_target))::value;
    for_each(make_seq<red_rank>{}, [&](auto r) {
      MUTLASS_PRAGMA_UNROLL
      for (int j = 1; j < shape<r>(reduction_target); j *= 2) {
        MUTLASS_PRAGMA_UNROLL
        for (int i = 0; i < size<0>(acc_pv_mn); ++i) {
          row_sum(i) = row_sum(i) + __shfl_xor_sync(uint32_t(-1), row_sum(i), stride<r>(reduction_target) * j);
        }
      }
    });

    Tensor lse = make_fragment_like(row_sum);
    MUTLASS_PRAGMA_UNROLL
    for (int i = 0; i < size<0>(acc_pv_mn); ++i) {
      float const sum   = row_sum(i);
      bool const  empty = (sum == 0.0f || sum != sum || row_max(i) == -std::numeric_limits<float>::infinity());
      float const inv   = empty ? 0.0f : __frcp_rn(sum);
      lse(i)            = empty ? -std::numeric_limits<float>::infinity() : (row_max(i) * sm_scale + __logf(sum));
      MUTLASS_PRAGMA_UNROLL
      for (int j = 0; j < size<1>(acc_pv_mn); j += 4) {
        float4 v = make_float4(acc_pv_mn(i, j + 0), acc_pv_mn(i, j + 1), acc_pv_mn(i, j + 2), acc_pv_mn(i, j + 3));
        v        = bsa_mul_sv4(inv, v);
        acc_pv_mn(i, j + 0) = v.x;
        acc_pv_mn(i, j + 1) = v.y;
        acc_pv_mn(i, j + 2) = v.z;
        acc_pv_mn(i, j + 3) = v.w;
      }
    }
    return lse;
  }
};

// -----------------------------------------------------------------------------
// Kernel Configuration & Types (Multi-Tile Shared Producer WS, TileN = 64)
// -----------------------------------------------------------------------------
template <class Element_,
          int  TileM_,
          int  BlockN_,
          int  TilesPerCTA_,
          int  ConsumersPerTile_,
          int  StagesK_,
          int  StagesV_,
          int  BarPerStageRatio_,
          bool IsCausal_,
          bool UnmaskedFastPath_,
          int  MinBlocksPerMP_,
          int  QHintCode_   = BSA_FWD_Q_CACHE_HINT,
          int  KVHintCode_  = BSA_FWD_KV_CACHE_HINT,
          bool UseDynQueue_ = false>
struct BsaFwdTraits {
  using Element            = Element_;
  using ElementAccumulator = float;

  static constexpr int  TileM            = TileM_;
  static constexpr int  TileN            = 64;
  static constexpr int  HeadDim          = 128;
  static constexpr int  BlockN           = BlockN_;
  static constexpr int  SubBlocksPerKV   = BlockN / TileN;  // 1 or 2
  static constexpr int  SubBlocksPerQ    = TileM / 64;      // 1 or 2
  static constexpr int  TilesPerCTA      = TilesPerCTA_;
  static constexpr int  ConsumersPerTile = ConsumersPerTile_;
  static constexpr int  QStages          = 1;
  static constexpr int  StagesK          = StagesK_;
  static constexpr int  StagesV          = StagesV_;
  static constexpr int  BarPerStageRatio = BarPerStageRatio_;
  static constexpr bool IsCausal         = IsCausal_;
  static constexpr bool UnmaskedFastPath = UnmaskedFastPath_;
  static constexpr int  MinBlocksPerMP   = MinBlocksPerMP_;
  static constexpr bool UseDynQueue      = UseDynQueue_;

  static_assert(!(IsCausal && UnmaskedFastPath), "Causal cannot use UnmaskedFastPath");

  static_assert(TileM == 64 || TileM == 128);
  static_assert(BlockN == 64 || BlockN == 128);
  static_assert(TilesPerCTA >= 1 && TilesPerCTA <= 4);
  static_assert(TileM % ConsumersPerTile == 0);
  static_assert((TileM / ConsumersPerTile) == 32 || (TileM / ConsumersPerTile) == 64);

  // 1 SHARED Producer WarpSquad (Warps 0..TilesPerCTA-1 active!) + TilesPerCTA * ConsumersPerTile Consumer WS!
  static constexpr int NumProducerWarps       = mutlass::NumWarpsPerWarpSquad;  // 4
  static constexpr int NumConsumerWarpsTile   = ConsumersPerTile * mutlass::NumWarpsPerWarpSquad;
  static constexpr int NumConsumerThreadsTile = NumConsumerWarpsTile * mutlass::NumThreadsPerWarp;
  static constexpr int NumProducerThreads     = NumProducerWarps * mutlass::NumThreadsPerWarp;
  static constexpr int NumConsumerThreads     = TilesPerCTA * NumConsumerThreadsTile;
  static constexpr int NumThreads             = NumProducerThreads + NumConsumerThreads;
  static_assert(NumThreads <= 1024);

  using TileShapeQK = Shape<Int<TileM>, Int<TileN>, Int<HeadDim>>;
  using TileShapePV = Shape<Int<TileM>, Int<HeadDim>, Int<TileN>>;
  using AtomLayout  = Layout<Shape<Int<ConsumersPerTile>, _1, _1>>;

  using TiledMmaQK = decltype(mute::make_tiled_mma(mute::MP31::SQMMA::ss_op_selector<Element,
                                                                                     Element,
                                                                                     ElementAccumulator,
                                                                                     TileShapeQK,
                                                                                     TCE::Major::K,
                                                                                     TCE::Major::K,
                                                                                     Int<TileM / ConsumersPerTile>>(),
                                                   AtomLayout{}));

  using TiledMmaPV = decltype(mute::make_tiled_mma(mute::MP31::SQMMA::ss_op_selector<Element,
                                                                                     Element,
                                                                                     ElementAccumulator,
                                                                                     TileShapePV,
                                                                                     TCE::Major::K,
                                                                                     TCE::Major::MN,
                                                                                     Int<TileM / ConsumersPerTile>>(),
                                                   AtomLayout{}));

  static_assert(decltype(size(TiledMmaQK{}))::value == NumConsumerThreadsTile);
  static_assert(decltype(size(TiledMmaPV{}))::value == NumConsumerThreadsTile);

  using SmemAtomLayoutQ =
      decltype(mutlass::gemm::collective::detail::
                   ss_smem_selector_A<TCE::Major::K, Element, typename TiledMmaQK::Atom::MMA_Op, TileShapeQK>());
  using SmemAtomLayoutK =
      decltype(mutlass::gemm::collective::detail::
                   ss_smem_selector_B<TCE::Major::K, Element, typename TiledMmaQK::Atom::MMA_Op, TileShapeQK>());
  using SmemAtomLayoutP =
      decltype(mutlass::gemm::collective::detail::
                   ss_smem_selector_A<TCE::Major::K, Element, typename TiledMmaPV::Atom::MMA_Op, TileShapePV>());
  using SmemAtomLayoutV =
      decltype(mutlass::gemm::collective::detail::
                   ss_smem_selector_B<TCE::Major::MN, Element, typename TiledMmaPV::Atom::MMA_Op, TileShapePV>());

  using SmemLayoutQ = decltype(tile_to_shape(SmemAtomLayoutQ{}, make_shape(Int<TileM>{}, Int<HeadDim>{})));
  using SmemLayoutK =
      decltype(tile_to_shape(SmemAtomLayoutK{}, make_shape(Int<TileN>{}, Int<HeadDim>{}, Int<StagesK>{})));
  using SmemLayoutP = decltype(tile_to_shape(SmemAtomLayoutP{}, make_shape(Int<TileM>{}, Int<TileN>{})));
  using SmemLayoutV =
      decltype(tile_to_shape(SmemAtomLayoutV{}, make_shape(Int<HeadDim>{}, Int<TileN>{}, Int<StagesV>{})));

  using ShapeQKV  = Shape<int32_t, int32_t, int32_t, int32_t>;  // (S, D, H, B)
  using StrideQKV = Stride<int64_t, _1, int64_t, int64_t>;
  using ShapeV    = Shape<int32_t, int32_t, int32_t, int32_t>;  // (D, S_kv, H_kv, B)
  using StrideV   = Stride<_1, int64_t, int64_t, int64_t>;

  static constexpr TME::CacheHint QHint  = CacheHintSelect<QHintCode_>::value;
  static constexpr TME::CacheHint KVHint = CacheHintSelect<KVHintCode_>::value;

  using TmeLoadKeyBuilder = Mp31KeyLoadPermuteBuilder<Element, SmemLayoutK, StrideQKV, KVHint, KVHint, 128>;
  using TmeKTileShape     = typename TmeLoadKeyBuilder::TmeKTileShape;
  using PermutedShapeK    = decltype(TmeLoadKeyBuilder::get_permuted_shape(make_tensor(
      make_gmem_ptr(static_cast<Element const*>(nullptr)), repeat_like(StrideQKV{}, int32_t(0)), StrideQKV{})));

  using TME_Q = decltype(make_tme_copy<QHint, QHint>(
      MP31_TME_LOAD{},
      make_tensor(
          make_gmem_ptr(static_cast<Element const*>(nullptr)), repeat_like(StrideQKV{}, int32_t(0)), StrideQKV{}),
      SmemLayoutQ{},
      Shape<Int<TileM>, Int<HeadDim>>{}));
  using TME_K = typename TmeLoadKeyBuilder::TME_K;
  using TME_V = decltype(make_tme_copy<KVHint, KVHint>(
      MP31_TME_LOAD{},
      make_tensor(make_gmem_ptr(static_cast<Element const*>(nullptr)), repeat_like(StrideV{}, int32_t(0)), StrideV{}),
      take<0, 2>(SmemLayoutV{})));

  using FragmentTypeR2S   = typename TmeLoadKeyBuilder::FragmentType;  // uint128_t
  using PermuteTileForQK  = Tile<Underscore, typename TmeLoadKeyBuilder::MmaPermuteTile, Underscore>;
  using PermuteTiledMmaQK = decltype(convert_to_permuted_mma(TiledMmaQK{}, PermuteTileForQK{}));
  using R2SCopyAtom       = Copy_Atom<UniversalCopy<FragmentTypeR2S>, Element>;
  using R2STiledCopy      = decltype(make_tiled_copy_C(R2SCopyAtom{}, PermuteTiledMmaQK{}));

  using PipeQ = Mp31TmePipeline<QStages, BarPerStageRatio>;
  using PipeK = Mp31TmePipeline<StagesK, BarPerStageRatio>;
  using PipeV = Mp31TmePipeline<StagesV, BarPerStageRatio>;

  static constexpr uint32_t BarsPerSlot =
      PipeQ::NumBarriers + PipeK::NumBarriers + PipeV::NumBarriers + (UseDynQueue ? 2u : 0u);
  static constexpr uint32_t TotalBarriers =
      TilesPerCTA * BarsPerSlot + mutlass::arch::AsyncBarrier::ReservedAsyncBarrierCount;

  static_assert(TotalBarriers <= mutlass::arch::AsyncBarrier::HardwareMaxNumAsyncTransactionBarriers);
  static_assert(MinBlocksPerMP * TotalBarriers <= mutlass::arch::AsyncBarrier::HardwareMaxNumAsyncTransactionBarriers);

  static constexpr uint32_t TmeBytesQ = static_cast<uint32_t>(TileM * HeadDim * sizeof(Element));
  static constexpr uint32_t TmeBytesK = static_cast<uint32_t>(TileN * HeadDim * sizeof(Element));
  static constexpr uint32_t TmeBytesV = static_cast<uint32_t>(HeadDim * TileN * sizeof(Element));

  struct alignas(256) TileSlotStorage {
    alignas(256) Element smem_q[cosize_v<SmemLayoutQ>];
    alignas(256) Element smem_p[cosize_v<SmemLayoutP>];
    alignas(256) Element smem_k[cosize_v<SmemLayoutK>];
    alignas(256) Element smem_v[cosize_v<SmemLayoutV>];
  };

  struct alignas(256) SharedStorage {
    TileSlotStorage slots[TilesPerCTA];
    alignas(16) int32_t tile_steps[TilesPerCTA];
    alignas(16) int32_t tile_unmasked_prefix[TilesPerCTA];
    alignas(16) uint64_t kv_masks[TilesPerCTA][StagesK];
    alignas(16) int32_t kv_sub_ids[TilesPerCTA][StagesK];
    alignas(16) int32_t slot_work_idx[TilesPerCTA];
  };

  static constexpr size_t SmemBytes = sizeof(SharedStorage);
  static_assert(SmemBytes * MinBlocksPerMP <= 192 * 1024, "SMEM exceeds 192 KiB per MP for MinBlocksPerMP");

  static constexpr int SmemPElemsPerWS   = cosize_v<SmemLayoutP> / ConsumersPerTile;
  static constexpr int EpilogueRowStride = (4 * 4 * (HeadDim + 8) <= SmemPElemsPerWS) ? (HeadDim + 8) : HeadDim;
  static_assert(4 * 4 * EpilogueRowStride <= SmemPElemsPerWS);

  struct Params {
    TME_Q          tme_load_Q;
    TME_K          tme_load_K;
    TME_V          tme_load_V;
    ShapeQKV       shape_Q;
    PermutedShapeK permuted_shape_K;
    ShapeV         shape_V;

    Element*        ptr_O;
    float*          ptr_LSE;
    float*          ptr_LSE_log2;
    int32_t const*  q2k_indices;
    int32_t const*  q2k_indptr;
    int32_t const*  q2k_num;
    int32_t const*  work_order;
    int32_t*        work_ctr;
    uint32_t const* q_valid_bits;
    uint32_t const* kv_valid_bits;

    int32_t B;
    int32_t H_q;
    int32_t H_kv;
    int32_t head_ratio;
    int32_t S_q;
    int32_t S_kv;
    int32_t N_q;
    int32_t num_q_sub64;
    int32_t num_kv_sub64;
    int32_t max_sel;
    int32_t total_tiles;
    int32_t causal_offset;
    float   softmax_scale;
  };
};

// -----------------------------------------------------------------------------
// Helper: Lockstep sparse sub-block iterator
// -----------------------------------------------------------------------------
template <class Traits>
struct SparseSubBlockIter {
  int32_t const*  q2k_indices;
  uint32_t const* kv_valid_bits;
  int64_t         slot;
  int64_t         slot_end;
  int             sub_idx;
  int             batch_idx;
  int             num_kv_sub64;
  int             S_kv;
  int             max_causal_k;

  MUTLASS_DEVICE SparseSubBlockIter(int32_t const*  indices,
                                    uint32_t const* kv_bits,
                                    int64_t         start,
                                    int64_t         end,
                                    int             b,
                                    int             n_kv_sub64,
                                    int             s_kv,
                                    int             max_k)
      : q2k_indices(indices),
        kv_valid_bits(kv_bits),
        slot(start),
        slot_end(end),
        sub_idx(0),
        batch_idx(b),
        num_kv_sub64(n_kv_sub64),
        S_kv(s_kv),
        max_causal_k(max_k) {
  }

  MUTLASS_DEVICE bool next(int& out_sub_kv, uint64_t& out_kv_mask) {
    while (slot < slot_end) {
      int const kv_blk = q2k_indices[slot];
      if constexpr (Traits::SubBlocksPerKV == 1) {
        ++slot;
        int const sub_kv = kv_blk;
        if (sub_kv < 0 || sub_kv >= num_kv_sub64) {
          continue;
        }
        if constexpr (Traits::IsCausal) {
          if (sub_kv * Traits::TileN > max_causal_k) {
            continue;
          }
        }
        uint64_t const mask = load_64_valid_mask(kv_valid_bits, batch_idx, sub_kv, num_kv_sub64, S_kv);
        if (mask == 0ULL) {
          continue;
        }
        out_sub_kv  = sub_kv;
        out_kv_mask = mask;
        return true;
      } else {
        int const s = sub_idx;
        ++sub_idx;
        if (sub_idx == Traits::SubBlocksPerKV) {
          sub_idx = 0;
          ++slot;
        }
        if (kv_blk < 0) {
          if (s == 0) {
            sub_idx = 0;
            ++slot;
          }
          continue;
        }
        int const sub_kv = kv_blk * Traits::SubBlocksPerKV + s;
        if (sub_kv >= num_kv_sub64) {
          continue;
        }
        if constexpr (Traits::IsCausal) {
          if (sub_kv * Traits::TileN > max_causal_k) {
            continue;
          }
        }
        uint64_t const mask = load_64_valid_mask(kv_valid_bits, batch_idx, sub_kv, num_kv_sub64, S_kv);
        if (mask == 0ULL) {
          continue;
        }
        out_sub_kv  = sub_kv;
        out_kv_mask = mask;
        return true;
      }
    }
    return false;
  }
};

// -----------------------------------------------------------------------------
// Helper: Decode work tile metadata
// -----------------------------------------------------------------------------
template <class Traits>
MUTLASS_DEVICE void decode_tile(typename Traits::Params const& params,
                                int                            work_idx,
                                int&                           b,
                                int&                           h_q,
                                int&                           h_kv,
                                int&                           m_blk,
                                int64_t&                       slot_start,
                                int64_t&                       slot_end,
                                bool&                          tile_q_valid) {
  int const tile_id = (params.work_order != nullptr) ? params.work_order[work_idx] : work_idx;
  m_blk             = tile_id % params.N_q;
  int const bh      = tile_id / params.N_q;
  h_q               = bh % params.H_q;
  b                 = bh / params.H_q;
  h_kv              = (params.head_ratio == 1) ? h_q : (h_q / params.head_ratio);

  if (params.q2k_indptr != nullptr) {
    slot_start = static_cast<int64_t>(params.q2k_indptr[tile_id]);
    slot_end   = static_cast<int64_t>(params.q2k_indptr[tile_id + 1]);
  } else {
    slot_start    = static_cast<int64_t>(tile_id) * static_cast<int64_t>(params.max_sel);
    int const cnt = (params.q2k_num != nullptr) ? params.q2k_num[tile_id] : params.max_sel;
    slot_end      = slot_start + static_cast<int64_t>(cnt > 0 ? cnt : 0);
  }

  if (params.q_valid_bits == nullptr) {
    tile_q_valid = (m_blk * Traits::TileM < params.S_q);
  } else {
    uint64_t m0 =
        load_64_valid_mask(params.q_valid_bits, b, m_blk * Traits::SubBlocksPerQ + 0, params.num_q_sub64, params.S_q);
    if constexpr (Traits::SubBlocksPerQ == 2) {
      uint64_t m1  = load_64_valid_mask(params.q_valid_bits, b, m_blk * 2 + 1, params.num_q_sub64, params.S_q);
      tile_q_valid = ((m0 | m1) != 0ULL);
    } else {
      tile_q_valid = (m0 != 0ULL);
    }
  }
}

// -----------------------------------------------------------------------------
// Helper: Fast coalesced zero-output + -inf LSE store for empty/invalid tiles
// -----------------------------------------------------------------------------
template <class Traits>
MUTLASS_DEVICE void store_empty_tile(typename Traits::Params const& params, int b, int h_q, int m_blk, int local_tid) {
  int64_t const bh_idx  = static_cast<int64_t>(b) * params.H_q + h_q;
  int64_t const row_off = bh_idx * static_cast<int64_t>(params.S_q);
  int const     q_base  = m_blk * Traits::TileM;

  using Element              = typename Traits::Element;
  constexpr int VecsPerRow   = Traits::HeadDim / 8;
  constexpr int RowsPerIter  = Traits::NumConsumerThreadsTile / VecsPerRow;
  int const     vec_col      = local_tid % VecsPerRow;
  int const     row_in_group = local_tid / VecsPerRow;
  uint4 const   zero4        = make_uint4(0u, 0u, 0u, 0u);
  Element*      o_base       = params.ptr_O + row_off * static_cast<int64_t>(Traits::HeadDim);

  MUTLASS_PRAGMA_UNROLL
  for (int r = row_in_group; r < Traits::TileM; r += RowsPerIter) {
    int const q_tok = q_base + r;
    if (q_tok < params.S_q) {
      uint4* dst   = reinterpret_cast<uint4*>(o_base + static_cast<int64_t>(q_tok) * Traits::HeadDim);
      dst[vec_col] = zero4;
    }
  }

  if (local_tid < Traits::TileM) {
    int const q_tok = q_base + local_tid;
    if (q_tok < params.S_q) {
      constexpr float kNegInf         = -std::numeric_limits<float>::infinity();
      params.ptr_LSE[row_off + q_tok] = kNegInf;
      if (params.ptr_LSE_log2 != nullptr) {
        params.ptr_LSE_log2[row_off + q_tok] = kNegInf;
      }
    }
  }
}

// -----------------------------------------------------------------------------
// Main Multi-Tile Shared-Producer Warp-Specialized Forward Kernel
// -----------------------------------------------------------------------------
template <class Traits>
__global__ __launch_bounds__(Traits::NumThreads,
                             Traits::MinBlocksPerMP) void bsa_fwd_mp31_kernel(__grid_constant__
                                                                              typename Traits::Params const params) {
  extern __shared__ char smem_buf[];
  using SharedStorage = typename Traits::SharedStorage;
  using Element       = typename Traits::Element;
  using PipeQ         = typename Traits::PipeQ;
  using PipeK         = typename Traits::PipeK;
  using PipeV         = typename Traits::PipeV;
  using TiledMmaQK    = typename Traits::TiledMmaQK;
  using TiledMmaPV    = typename Traits::TiledMmaPV;
  using R2STiledCopy  = typename Traits::R2STiledCopy;
  using TmeKeyBuilder = typename Traits::TmeLoadKeyBuilder;

  SharedStorage& shared_storage = *reinterpret_cast<SharedStorage*>(smem_buf);

  mutlass::arch::allocate_async_barriers(Traits::TotalBarriers);

  int const tid            = static_cast<int>(threadIdx.x);
  int const warp_idx       = tid / mutlass::NumThreadsPerWarp;
  int const warp_squad_idx = warp_idx / mutlass::NumWarpsPerWarpSquad;

  // Initialize ALL TilesPerCTA slots' pipelines in Warp 0 (fast loop, 1 syncthreads)
  typename PipeQ::Params pq_params{Traits::TmeBytesQ, Traits::NumConsumerWarpsTile, 1};
  typename PipeK::Params pk_params{Traits::TmeBytesK, Traits::NumConsumerWarpsTile, 1};
  typename PipeV::Params pv_params{Traits::TmeBytesV, Traits::NumConsumerWarpsTile, 1};

  if (warp_idx == 0) {
    MUTLASS_PRAGMA_UNROLL
    for (int t = 0; t < Traits::TilesPerCTA; ++t) {
      uint32_t const base = static_cast<uint32_t>(t) * Traits::BarsPerSlot;
      PipeQ          init_q(pq_params, base, 1);
      PipeK          init_k(pk_params, base + PipeQ::NumBarriers, 1);
      PipeV          init_v(pv_params, base + PipeQ::NumBarriers + PipeK::NumBarriers, 1);
      (void)init_q;
      (void)init_k;
      (void)init_v;
      if constexpr (Traits::UseDynQueue) {
        uint32_t const w_base = base + mutlass::arch::AsyncBarrier::ReservedAsyncBarrierCount + PipeQ::NumBarriers +
                                PipeK::NumBarriers + PipeV::NumBarriers;
        mutlass::arch::AsyncBarrier::init(w_base, 1u, 0u);
        mutlass::arch::AsyncBarrier::init(w_base + 1u, Traits::NumConsumerWarpsTile, 0u);
      }
    }
  }
  __syncthreads();

  int const total_stride = static_cast<int>(gridDim.x) * Traits::TilesPerCTA;

  if (warp_squad_idx == 0) {
    // =========================================================================
    // SHARED PRODUCER WARP-SQUAD: Warp t (0..TilesPerCTA-1) drives tile slot t!
    // =========================================================================
    if (warp_idx >= Traits::TilesPerCTA) {
      return;
    }
    int const      slot_t   = warp_idx;
    uint32_t const bar_base = static_cast<uint32_t>(slot_t) * Traits::BarsPerSlot;
    // init_warps = 0 so constructor does NOT re-initialize barriers!
    PipeQ pipe_q(pq_params, bar_base, 0);
    PipeK pipe_k(pk_params, bar_base + PipeQ::NumBarriers, 0);
    PipeV pipe_v(pv_params, bar_base + PipeQ::NumBarriers + PipeK::NumBarriers, 0);

    auto pipe_q_write = make_producer_start_state<PipeQ>();
    auto pipe_k_write = make_producer_start_state<PipeK>();
    auto pipe_v_write = make_producer_start_state<PipeV>();

    auto&  slot_smem = shared_storage.slots[slot_t];
    Tensor sQ        = make_tensor(make_smem_ptr(slot_smem.smem_q), typename Traits::SmemLayoutQ{});
    Tensor sK        = make_tensor(make_smem_ptr(slot_smem.smem_k), typename Traits::SmemLayoutK{});
    Tensor sV        = make_tensor(make_smem_ptr(slot_smem.smem_v), typename Traits::SmemLayoutV{});

    auto   cta_tme_Q = params.tme_load_Q.get_slice(0);
    auto   cta_tme_K = params.tme_load_K.get_slice(0);
    auto   cta_tme_V = params.tme_load_V.get_slice(0);
    Tensor tQsQ      = group_modes<0, 3>(cta_tme_Q.partition_D(sQ));
    Tensor tKsK      = group_modes<0, 3>(cta_tme_K.partition_D(sK));
    Tensor tVsV      = group_modes<0, 3>(cta_tme_V.partition_D(sV));

    uint32_t const w_bar_ready = bar_base + mutlass::arch::AsyncBarrier::ReservedAsyncBarrierCount +
                                 PipeQ::NumBarriers + PipeK::NumBarriers + PipeV::NumBarriers;
    uint32_t const w_bar_done    = w_bar_ready + 1u;
    uint32_t       w_phase       = 1u;
    int            next_work_idx = static_cast<int>(blockIdx.x) * Traits::TilesPerCTA + slot_t;
    MUTLASS_PRAGMA_NO_UNROLL
    while (true) {
      int work_idx = next_work_idx;
      if constexpr (Traits::UseDynQueue) {
        mutlass::arch::AsyncBarrier::wait(w_bar_done, w_phase);
        if ((tid & 31) == 0) {
          work_idx                             = atomicAdd(params.work_ctr, 1);
          shared_storage.slot_work_idx[slot_t] = work_idx;
        }
        __threadfence_block();
        work_idx = __shfl_sync(0xFFFFFFFFu, work_idx, 0);
        mutlass::arch::AsyncBarrier::arrive(w_bar_ready);
        w_phase ^= 1u;
      } else {
        next_work_idx += total_stride;
      }
      if (work_idx >= params.total_tiles) {
        break;
      }
#if defined(__MUSA_ARCH__) && (__MUSA_ARCH__ >= 310)
      __musa_loop_transparent_outermost();
#endif
      int     b, h_q, h_kv, m_blk;
      int64_t slot_start, slot_end;
      bool    tile_q_valid;
      decode_tile<Traits>(params, work_idx, b, h_q, h_kv, m_blk, slot_start, slot_end, tile_q_valid);

      if (!tile_q_valid || slot_start >= slot_end || params.num_kv_sub64 == 0) {
        continue;
      }

      int const max_q_tok    = (m_blk * Traits::TileM + Traits::TileM - 1 < params.S_q)
                                   ? (m_blk * Traits::TileM + Traits::TileM - 1)
                                   : (params.S_q - 1);
      int const max_causal_k = max_q_tok + params.causal_offset;

      int32_t num_steps       = 0;
      int32_t unmasked_prefix = 0;
      bool    all_slots_exact = false;
      if constexpr (Traits::UnmaskedFastPath) {
        int const lane = tid & 31;
        MUTLASS_PRAGMA_NO_UNROLL
        for (int64_t base = slot_start; base < slot_end; base += 32) {
          int64_t const s = base + lane;
          int32_t       c = 0;
          if (s < slot_end) {
            int const kv_blk = params.q2k_indices[s];
            if constexpr (Traits::SubBlocksPerKV == 1) {
              c = (kv_blk >= 0 && kv_blk < params.num_kv_sub64) ? 1 : 0;
            } else {
              if (kv_blk >= 0) {
                int const base_sub = kv_blk * Traits::SubBlocksPerKV;
                c = (base_sub < params.num_kv_sub64 ? 1 : 0) + (base_sub + 1 < params.num_kv_sub64 ? 1 : 0);
              }
            }
          }
          if constexpr (Traits::SubBlocksPerKV == 1) {
            num_steps += __popc(__ballot_sync(0xFFFFFFFFu, c != 0));
          } else {
            MUTLASS_PRAGMA_UNROLL
            for (int off = 16; off > 0; off >>= 1) {
              c += __shfl_xor_sync(0xFFFFFFFFu, c, off);
            }
            num_steps += c;
          }
        }
        all_slots_exact = (Traits::SubBlocksPerKV == 1) && (num_steps == static_cast<int32_t>(slot_end - slot_start));
      } else if constexpr (Traits::SubBlocksPerKV == 1) {
        // 32-lane warp-parallel scan: 25x faster than serial count_iter!
        int const lane        = tid & 31;
        bool      prefix_open = (!Traits::IsCausal);
        MUTLASS_PRAGMA_NO_UNROLL
        for (int64_t base = slot_start; base < slot_end; base += 32) {
          int64_t const s          = base + lane;
          bool          active     = false;
          bool          full_valid = false;
          if (s < slot_end) {
            int const kv_blk = params.q2k_indices[s];
            if (kv_blk >= 0 && kv_blk < params.num_kv_sub64) {
              if constexpr (Traits::IsCausal) {
                if (kv_blk * Traits::TileN <= max_causal_k) {
                  uint64_t const m =
                      load_64_valid_mask(params.kv_valid_bits, b, kv_blk, params.num_kv_sub64, params.S_kv);
                  active = (m != 0ULL);
                }
              } else {
                uint64_t const m =
                    load_64_valid_mask(params.kv_valid_bits, b, kv_blk, params.num_kv_sub64, params.S_kv);
                active     = (m != 0ULL);
                full_valid = (m == ~0ULL);
              }
            }
          }
          uint32_t const act_ballot = __ballot_sync(0xFFFFFFFFu, active);
          if constexpr (!Traits::IsCausal) {
            if (prefix_open) {
              uint32_t const partial_ballot = __ballot_sync(0xFFFFFFFFu, active && !full_valid);
              if (partial_ballot == 0u) {
                unmasked_prefix += __popc(act_ballot);
              } else {
                int const      first_partial = __ffs(partial_ballot) - 1;
                uint32_t const before_mask   = (first_partial == 0) ? 0u : ((1u << first_partial) - 1u);
                unmasked_prefix += __popc(act_ballot & before_mask);
                prefix_open = false;
              }
            }
          }
          num_steps += __popc(act_ballot);
        }
        all_slots_exact = (!Traits::IsCausal) && (num_steps == static_cast<int32_t>(slot_end - slot_start));
      } else {
        SparseSubBlockIter<Traits> count_iter(params.q2k_indices,
                                              params.kv_valid_bits,
                                              slot_start,
                                              slot_end,
                                              b,
                                              params.num_kv_sub64,
                                              params.S_kv,
                                              max_causal_k);
        int                        tmp_sub;
        uint64_t                   tmp_mask;
        bool                       in_prefix = (!Traits::IsCausal);
        MUTLASS_PRAGMA_NO_UNROLL
        while (count_iter.next(tmp_sub, tmp_mask)) {
          if constexpr (!Traits::IsCausal) {
            if (in_prefix && tmp_mask == ~0ULL) {
              ++unmasked_prefix;
            } else {
              in_prefix = false;
            }
          }
          ++num_steps;
        }
      }

      Tensor mQ   = params.tme_load_Q.get_tme_tensor(params.shape_Q)(_, _, h_q, b);
      Tensor gQ   = local_tile(mQ, Shape<Int<Traits::TileM>, Int<Traits::HeadDim>>{}, make_coord(m_blk, _0{}));
      Tensor tQgQ = group_modes<0, 3>(cta_tme_Q.partition_S(gQ));

      pipe_q.producer_acquire(pipe_q_write);
      if ((tid & 31) == 0) {
        shared_storage.tile_steps[slot_t] = num_steps;
        if constexpr (!Traits::UnmaskedFastPath && !Traits::IsCausal) {
          shared_storage.tile_unmasked_prefix[slot_t] = unmasked_prefix;
        }
      }
      __threadfence_block();
      uint32_t const bar_q = pipe_q.producer_get_barrier_id(pipe_q_write);
      copy(params.tme_load_Q.with(bar_q), tQgQ, tQsQ);
      ++pipe_q_write;

      if (num_steps <= 0) {
        continue;
      }

      Tensor mK   = params.tme_load_K.get_tme_tensor(params.permuted_shape_K)(_, _, h_kv, b);
      Tensor gK   = local_tile(mK, typename Traits::TmeKTileShape{}, make_coord(_, _0{}));
      Tensor tKgK = group_modes<0, 3>(cta_tme_K.partition_S(gK));

      Tensor mV   = params.tme_load_V.get_tme_tensor(params.shape_V)(_, _, h_kv, b);
      Tensor gV   = local_tile(mV, Shape<Int<Traits::HeadDim>, Int<Traits::TileN>>{}, make_coord(_0{}, _));
      Tensor tVgV = group_modes<0, 3>(cta_tme_V.partition_S(gV));

      if (all_slots_exact) {
        // Ultra-fast direct streaming: ZERO kv_valid_bits loads for the entire unmasked_prefix!
        int cur_sub_kv = params.q2k_indices[slot_start];
        pipe_k.producer_acquire(pipe_k_write);
        if constexpr (!Traits::UnmaskedFastPath && !Traits::IsCausal) {
          if (0 >= unmasked_prefix) {
            uint64_t const m0 =
                load_64_valid_mask(params.kv_valid_bits, b, cur_sub_kv, params.num_kv_sub64, params.S_kv);
            if ((tid & 31) == 0) {
              shared_storage.kv_masks[slot_t][pipe_k_write.index()] = m0;
            }
            __threadfence_block();
          }
        }
        uint32_t bar_k = pipe_k.producer_get_barrier_id(pipe_k_write);
        copy(params.tme_load_K.with(bar_k), tKgK(_, cur_sub_kv), tKsK(_, pipe_k_write.index()));
        ++pipe_k_write;

        int prev_sub_kv = cur_sub_kv;
        MUTLASS_PRAGMA_NO_UNROLL
        for (int32_t pstep = 1; pstep < num_steps; ++pstep) {
          cur_sub_kv = params.q2k_indices[slot_start + pstep];
          pipe_k.producer_acquire(pipe_k_write);
          if constexpr (!Traits::UnmaskedFastPath && !Traits::IsCausal) {
            if (pstep >= unmasked_prefix) {
              uint64_t const mp =
                  load_64_valid_mask(params.kv_valid_bits, b, cur_sub_kv, params.num_kv_sub64, params.S_kv);
              if ((tid & 31) == 0) {
                shared_storage.kv_masks[slot_t][pipe_k_write.index()] = mp;
              }
              __threadfence_block();
            }
          }
          bar_k = pipe_k.producer_get_barrier_id(pipe_k_write);
          copy(params.tme_load_K.with(bar_k), tKgK(_, cur_sub_kv), tKsK(_, pipe_k_write.index()));
          ++pipe_k_write;

          pipe_v.producer_acquire(pipe_v_write);
          uint32_t const bar_v = pipe_v.producer_get_barrier_id(pipe_v_write);
          copy(params.tme_load_V.with(bar_v), tVgV(_, prev_sub_kv), tVsV(_, pipe_v_write.index()));
          ++pipe_v_write;

          prev_sub_kv = cur_sub_kv;
        }

        pipe_v.producer_acquire(pipe_v_write);
        uint32_t const bar_v = pipe_v.producer_get_barrier_id(pipe_v_write);
        copy(params.tme_load_V.with(bar_v), tVgV(_, prev_sub_kv), tVsV(_, pipe_v_write.index()));
        ++pipe_v_write;
      } else {
        SparseSubBlockIter<Traits> iter(params.q2k_indices,
                                        params.kv_valid_bits,
                                        slot_start,
                                        slot_end,
                                        b,
                                        params.num_kv_sub64,
                                        params.S_kv,
                                        max_causal_k);

        int      cur_sub_kv;
        uint64_t cur_mask;
        if (!iter.next(cur_sub_kv, cur_mask)) {
          continue;
        }

        int32_t prod_step = 0;
        pipe_k.producer_acquire(pipe_k_write);
        if constexpr (!Traits::UnmaskedFastPath) {
          if (Traits::IsCausal || prod_step >= unmasked_prefix) {
            if ((tid & 31) == 0) {
              shared_storage.kv_masks[slot_t][pipe_k_write.index()] = cur_mask;
              if constexpr (Traits::IsCausal) {
                shared_storage.kv_sub_ids[slot_t][pipe_k_write.index()] = cur_sub_kv;
              }
            }
            __threadfence_block();
          }
        }
        uint32_t bar_k = pipe_k.producer_get_barrier_id(pipe_k_write);
        copy(params.tme_load_K.with(bar_k), tKgK(_, cur_sub_kv), tKsK(_, pipe_k_write.index()));
        ++pipe_k_write;
        ++prod_step;

        int prev_sub_kv = cur_sub_kv;
        MUTLASS_PRAGMA_NO_UNROLL
        while (iter.next(cur_sub_kv, cur_mask)) {
          pipe_k.producer_acquire(pipe_k_write);
          if constexpr (!Traits::UnmaskedFastPath) {
            if (Traits::IsCausal || prod_step >= unmasked_prefix) {
              if ((tid & 31) == 0) {
                shared_storage.kv_masks[slot_t][pipe_k_write.index()] = cur_mask;
                if constexpr (Traits::IsCausal) {
                  shared_storage.kv_sub_ids[slot_t][pipe_k_write.index()] = cur_sub_kv;
                }
              }
              __threadfence_block();
            }
          }
          bar_k = pipe_k.producer_get_barrier_id(pipe_k_write);
          copy(params.tme_load_K.with(bar_k), tKgK(_, cur_sub_kv), tKsK(_, pipe_k_write.index()));
          ++pipe_k_write;
          ++prod_step;

          pipe_v.producer_acquire(pipe_v_write);
          uint32_t const bar_v = pipe_v.producer_get_barrier_id(pipe_v_write);
          copy(params.tme_load_V.with(bar_v), tVgV(_, prev_sub_kv), tVsV(_, pipe_v_write.index()));
          ++pipe_v_write;

          prev_sub_kv = cur_sub_kv;
        }

        pipe_v.producer_acquire(pipe_v_write);
        uint32_t const bar_v = pipe_v.producer_get_barrier_id(pipe_v_write);
        copy(params.tme_load_V.with(bar_v), tVgV(_, prev_sub_kv), tVsV(_, pipe_v_write.index()));
        ++pipe_v_write;
      }
    }
  } else {
    // =========================================================================
    // CONSUMER WARP-SQUADS: Grouped into TilesPerCTA independent tile slots!
    //   Uses 1-register bit-packed ConsumerFastPipe (saves ~20 live regs!)
    // =========================================================================
    int const consumer_tid = tid - Traits::NumProducerThreads;
    int const slot_t       = consumer_tid / Traits::NumConsumerThreadsTile;
    int const local_tid    = consumer_tid % Traits::NumConsumerThreadsTile;

    using FastQ = ConsumerFastPipe<Traits::QStages, Traits::BarPerStageRatio, 0u>;
    using FastK = ConsumerFastPipe<Traits::StagesK, Traits::BarPerStageRatio, PipeQ::NumBarriers>;
    using FastV = ConsumerFastPipe<Traits::StagesV, Traits::BarPerStageRatio, PipeQ::NumBarriers + PipeK::NumBarriers>;

    uint32_t const slot_bar_base =
        static_cast<uint32_t>(slot_t) * Traits::BarsPerSlot + mutlass::arch::AsyncBarrier::ReservedAsyncBarrierCount;
    uint32_t q_st = 0u;
    uint32_t k_st = 0u;
    uint32_t v_st = 0u;

    auto&  slot_smem = shared_storage.slots[slot_t];
    Tensor sQ        = make_tensor(make_smem_ptr(slot_smem.smem_q), typename Traits::SmemLayoutQ{});
    Tensor sK        = make_tensor(make_smem_ptr(slot_smem.smem_k), typename Traits::SmemLayoutK{});
    Tensor sP        = make_tensor(make_smem_ptr(slot_smem.smem_p), typename Traits::SmemLayoutP{});
    Tensor sV        = make_tensor(make_smem_ptr(slot_smem.smem_v), typename Traits::SmemLayoutV{});

    TiledMmaQK tiled_mma_qk;
    TiledMmaPV tiled_mma_pv;
    ThrMMA     thr_mma_qk = tiled_mma_qk.get_thread_slice(local_tid);
    ThrMMA     thr_mma_pv = tiled_mma_pv.get_thread_slice(local_tid);

    Tensor tSrQ = thr_mma_qk.partition_fragment_A(sQ);
    Tensor tSrK = thr_mma_qk.partition_fragment_B(sK);
    Tensor tOrP = thr_mma_pv.partition_fragment_A(sP);
    Tensor tOrV = thr_mma_pv.partition_fragment_B(sV);

    R2STiledCopy tiled_copy_r2s;
    ThrCopy      thr_copy_r2s = tiled_copy_r2s.get_thread_slice(local_tid);
    Tensor       tPsP         = thr_copy_r2s.partition_D(sP);

    auto write_p_reg = [&](auto const& p_reg) {
      Tensor tPsP_u4 = recast<uint4>(tPsP);
      MUTLASS_PRAGMA_UNROLL
      for (int i = 0; i < size(tPsP_u4); ++i) {
        tPsP_u4(i) = p_reg(i);
      }
      __syncwarp();
    };

    uint32_t const c_bar_ready   = slot_bar_base + PipeQ::NumBarriers + PipeK::NumBarriers + PipeV::NumBarriers;
    uint32_t const c_bar_done    = c_bar_ready + 1u;
    uint32_t       c_phase       = 0u;
    int            next_work_idx = static_cast<int>(blockIdx.x) * Traits::TilesPerCTA + slot_t;
    MUTLASS_PRAGMA_NO_UNROLL
    while (true) {
      int work_idx = next_work_idx;
      if constexpr (Traits::UseDynQueue) {
        mutlass::arch::AsyncBarrier::wait(c_bar_ready, c_phase);
        work_idx = shared_storage.slot_work_idx[slot_t];
        __syncwarp();
        mutlass::arch::AsyncBarrier::arrive(c_bar_done);
        c_phase ^= 1u;
      } else {
        next_work_idx += total_stride;
      }
      if (work_idx >= params.total_tiles) {
        break;
      }
#if defined(__MUSA_ARCH__) && (__MUSA_ARCH__ >= 310)
      __musa_loop_transparent_outermost();
#endif
      int     b, h_q, h_kv, m_blk;
      int64_t slot_start, slot_end;
      bool    tile_q_valid;
      decode_tile<Traits>(params, work_idx, b, h_q, h_kv, m_blk, slot_start, slot_end, tile_q_valid);

      if (!tile_q_valid || slot_start >= slot_end || params.num_kv_sub64 == 0) {
        store_empty_tile<Traits>(params, b, h_q, m_blk, local_tid);
        continue;
      }

      Tensor acc_pv = partition_fragment_C(tiled_mma_pv, take<0, 2>(typename Traits::TileShapePV{}));
      clear(acc_pv);

      constexpr int                     Rows = decltype(size<0>(layout_acc_mn(tiled_mma_pv, acc_pv.layout())))::value;
      OnlineSoftmaxFused<Rows, Element> softmax(params.softmax_scale);

      Tensor correction_scales = make_tensor<float>(Shape<Int<Rows>>{});
      MUTLASS_PRAGMA_UNROLL
      for (int i = 0; i < Rows; ++i) {
        correction_scales(i) = 1.0f;
      }

      if constexpr (Traits::UnmaskedFastPath) {
        // =====================================================================
        // ULTRA-LEAN FAST PATH: ZERO SparseSubBlockIter, ZERO q2k_indices reads,
        // ZERO mask logic, ZERO (b,h,m) live across the inner loop!
        // =====================================================================
        FastQ::wait(slot_bar_base, q_st);
        int32_t const num_steps = shared_storage.tile_steps[slot_t];
        if (num_steps <= 0) {
          FastQ::release(slot_bar_base, q_st);
          ++q_st;
          store_empty_tile<Traits>(params, b, h_q, m_blk, local_tid);
          continue;
        }

        // First KV sub-block: QK_0 -> Fused Softmax+Pack -> R2S write sP
        {
          Tensor acc_qk = partition_fragment_C(tiled_mma_qk, take<0, 2>(typename Traits::TileShapeQK{}));
          clear(acc_qk);

          FastK::wait(slot_bar_base, k_st);
          mute::gemm(tiled_mma_qk, tSrQ, tSrK(_, _, _, FastK::stage_idx(k_st)), acc_qk);
          warpsquad_commit_batch();
          warpsquad_wait<0>();
          FastK::release(slot_bar_base, k_st);
          ++k_st;

          typename OnlineSoftmaxFused<Rows, Element>::PRegType p_reg;
          (void)softmax.template online_softmax_to_p<true, false>(acc_qk, p_reg, tiled_mma_qk);

          write_p_reg(p_reg);
        }

        // Steady-state overlapped loop: PURE counter loop!
        MUTLASS_PRAGMA_NO_UNROLL
        for (int32_t step = 1; step < num_steps; ++step) {
          Tensor acc_qk_next = partition_fragment_C(tiled_mma_qk, take<0, 2>(typename Traits::TileShapeQK{}));
          clear(acc_qk_next);

          FastK::wait(slot_bar_base, k_st);
          mute::gemm(tiled_mma_qk, tSrQ, tSrK(_, _, _, FastK::stage_idx(k_st)), acc_qk_next);
          warpsquad_commit_batch();

          softmax.rescale_o(acc_pv, tiled_mma_pv, correction_scales);

          FastV::wait(slot_bar_base, v_st);
          mute::gemm(tiled_mma_pv, tOrP, tOrV(_, _, _, FastV::stage_idx(v_st)), acc_pv);
          warpsquad_commit_batch();

          warpsquad_wait<1>();
          FastK::release(slot_bar_base, k_st);
          ++k_st;

          typename OnlineSoftmaxFused<Rows, Element>::PRegType p_reg;
          mute::copy(softmax.template online_softmax_to_p<false, false>(acc_qk_next, p_reg, tiled_mma_qk),
                     correction_scales);

          warpsquad_wait<0>();
          FastV::release(slot_bar_base, v_st);
          ++v_st;

          write_p_reg(p_reg);
        }
      } else {
        // =====================================================================
        // PRODUCER-FED MASKED / CAUSAL PATH:
        //   ZERO SparseSubBlockIter & ZERO q2k_indices/kv_valid_bits GMEM reads
        //   in Consumer! Producer streams tile_steps + kv_masks (+ kv_sub_ids)
        //   through SMEM alongside K TME -> matches UnmaskedFastPath speed!
        // =====================================================================
        FastQ::wait(slot_bar_base, q_st);
        int32_t const num_steps = shared_storage.tile_steps[slot_t];
        if (num_steps <= 0) {
          FastQ::release(slot_bar_base, q_st);
          ++q_st;
          store_empty_tile<Traits>(params, b, h_q, m_blk, local_tid);
          continue;
        }

        int const q_base = m_blk * Traits::TileM;

        auto apply_mask_branchless = [&](auto& acc_qk, int sub_kv, uint64_t kv_mask) {
          Tensor cQK      = make_identity_tensor(Shape<Int<Traits::TileM>, Int<Traits::TileN>>{});
          Tensor tCcQK    = thr_mma_qk.partition_C(cQK);
          Tensor tCcQK_mn = make_tensor(tCcQK.data(), layout_acc_mn(tiled_mma_qk, tCcQK.layout()));

          Tensor          acc_qk_mn = make_tensor(acc_qk.data(), layout_acc_mn(tiled_mma_qk, acc_qk.layout()));
          constexpr float kNegInf   = -std::numeric_limits<float>::infinity();
          if constexpr (!Traits::IsCausal) {
            MUTLASS_PRAGMA_UNROLL
            for (int n = 0; n < size<1>(acc_qk_mn); ++n) {
              int const  mma_col     = static_cast<int>(get<1>(tCcQK_mn(_0{}, n)));
              int const  logical_col = TmeKeyBuilder::mma_col_to_logical(mma_col);
              bool const keep        = ((kv_mask >> logical_col) & 1ULL) != 0ULL;
              MUTLASS_PRAGMA_UNROLL
              for (int m = 0; m < size<0>(acc_qk_mn); ++m) {
                acc_qk_mn(m, n) = keep ? acc_qk_mn(m, n) : kNegInf;
              }
            }
          } else {
            int const kv_base = sub_kv * Traits::TileN;
            MUTLASS_PRAGMA_UNROLL
            for (int m = 0; m < size<0>(acc_qk_mn); ++m) {
              int const q_tok   = q_base + static_cast<int>(get<0>(tCcQK_mn(m, _0{})));
              int const k_limit = q_tok + params.causal_offset;
              MUTLASS_PRAGMA_UNROLL
              for (int n = 0; n < size<1>(acc_qk_mn); ++n) {
                int const  mma_col     = static_cast<int>(get<1>(tCcQK_mn(m, n)));
                int const  logical_col = TmeKeyBuilder::mma_col_to_logical(mma_col);
                int const  k_tok       = kv_base + logical_col;
                bool const keep        = (k_tok <= k_limit) && (((kv_mask >> logical_col) & 1ULL) != 0ULL);
                acc_qk_mn(m, n)        = keep ? acc_qk_mn(m, n) : kNegInf;
              }
            }
          }
        };

        {
          Tensor acc_qk = partition_fragment_C(tiled_mma_qk, take<0, 2>(typename Traits::TileShapeQK{}));
          clear(acc_qk);

          FastK::wait(slot_bar_base, k_st);
          auto const     k_stage0    = FastK::stage_idx(k_st);
          uint64_t const cur_kv_mask = shared_storage.kv_masks[slot_t][k_stage0];
          int const      cur_sub_kv  = Traits::IsCausal ? shared_storage.kv_sub_ids[slot_t][k_stage0] : 0;
          mute::gemm(tiled_mma_qk, tSrQ, tSrK(_, _, _, k_stage0), acc_qk);
          warpsquad_commit_batch();
          warpsquad_wait<0>();
          FastK::release(slot_bar_base, k_st);
          ++k_st;

          typename OnlineSoftmaxFused<Rows, Element>::PRegType p_reg;
          if constexpr (!Traits::IsCausal) {
            int32_t const unmasked_prefix = shared_storage.tile_unmasked_prefix[slot_t];
            if (unmasked_prefix > 0) {
              (void)softmax.template online_softmax_to_p<true, false>(acc_qk, p_reg, tiled_mma_qk);
            } else {
              apply_mask_branchless(acc_qk, 0, cur_kv_mask);
              (void)softmax.template online_softmax_to_p<true, true>(acc_qk, p_reg, tiled_mma_qk);
            }
          } else {
            apply_mask_branchless(acc_qk, cur_sub_kv, cur_kv_mask);
            (void)softmax.template online_softmax_to_p<true, true>(acc_qk, p_reg, tiled_mma_qk);
          }

          write_p_reg(p_reg);
        }

        if constexpr (!Traits::IsCausal) {
          int32_t const unmasked_prefix = shared_storage.tile_unmasked_prefix[slot_t];

          // Loop 1: Zero-overhead unmasked prefix (99% of Direct64 VSA2 blocks!)
          MUTLASS_PRAGMA_NO_UNROLL
          for (int32_t step = 1; step < unmasked_prefix; ++step) {
            Tensor acc_qk_next = partition_fragment_C(tiled_mma_qk, take<0, 2>(typename Traits::TileShapeQK{}));
            clear(acc_qk_next);

            FastK::wait(slot_bar_base, k_st);
            mute::gemm(tiled_mma_qk, tSrQ, tSrK(_, _, _, FastK::stage_idx(k_st)), acc_qk_next);
            warpsquad_commit_batch();

            softmax.rescale_o(acc_pv, tiled_mma_pv, correction_scales);

            FastV::wait(slot_bar_base, v_st);
            mute::gemm(tiled_mma_pv, tOrP, tOrV(_, _, _, FastV::stage_idx(v_st)), acc_pv);
            warpsquad_commit_batch();

            warpsquad_wait<1>();
            FastK::release(slot_bar_base, k_st);
            ++k_st;

            typename OnlineSoftmaxFused<Rows, Element>::PRegType p_reg;
            mute::copy(softmax.template online_softmax_to_p<false, false>(acc_qk_next, p_reg, tiled_mma_qk),
                       correction_scales);

            warpsquad_wait<0>();
            FastV::release(slot_bar_base, v_st);
            ++v_st;

            write_p_reg(p_reg);
          }

          // Loop 2: Tail steps starting at first partially-masked KV block (e.g., only 1/75 step!)
          int32_t const masked_start = (unmasked_prefix > 0) ? unmasked_prefix : 1;
          MUTLASS_PRAGMA_NO_UNROLL
          for (int32_t step = masked_start; step < num_steps; ++step) {
            Tensor acc_qk_next = partition_fragment_C(tiled_mma_qk, take<0, 2>(typename Traits::TileShapeQK{}));
            clear(acc_qk_next);

            FastK::wait(slot_bar_base, k_st);
            auto const     k_stage     = FastK::stage_idx(k_st);
            uint64_t const cur_kv_mask = shared_storage.kv_masks[slot_t][k_stage];
            mute::gemm(tiled_mma_qk, tSrQ, tSrK(_, _, _, k_stage), acc_qk_next);
            warpsquad_commit_batch();

            softmax.rescale_o(acc_pv, tiled_mma_pv, correction_scales);

            FastV::wait(slot_bar_base, v_st);
            mute::gemm(tiled_mma_pv, tOrP, tOrV(_, _, _, FastV::stage_idx(v_st)), acc_pv);
            warpsquad_commit_batch();

            warpsquad_wait<1>();
            FastK::release(slot_bar_base, k_st);
            ++k_st;

            apply_mask_branchless(acc_qk_next, 0, cur_kv_mask);
            typename OnlineSoftmaxFused<Rows, Element>::PRegType p_reg;
            mute::copy(softmax.template online_softmax_to_p<false, true>(acc_qk_next, p_reg, tiled_mma_qk),
                       correction_scales);

            warpsquad_wait<0>();
            FastV::release(slot_bar_base, v_st);
            ++v_st;

            write_p_reg(p_reg);
          }
        } else {
          MUTLASS_PRAGMA_NO_UNROLL
          for (int32_t step = 1; step < num_steps; ++step) {
            Tensor acc_qk_next = partition_fragment_C(tiled_mma_qk, take<0, 2>(typename Traits::TileShapeQK{}));
            clear(acc_qk_next);

            FastK::wait(slot_bar_base, k_st);
            auto const     k_stage     = FastK::stage_idx(k_st);
            uint64_t const cur_kv_mask = shared_storage.kv_masks[slot_t][k_stage];
            int const      cur_sub_kv  = shared_storage.kv_sub_ids[slot_t][k_stage];
            mute::gemm(tiled_mma_qk, tSrQ, tSrK(_, _, _, k_stage), acc_qk_next);
            warpsquad_commit_batch();

            softmax.rescale_o(acc_pv, tiled_mma_pv, correction_scales);

            FastV::wait(slot_bar_base, v_st);
            mute::gemm(tiled_mma_pv, tOrP, tOrV(_, _, _, FastV::stage_idx(v_st)), acc_pv);
            warpsquad_commit_batch();

            warpsquad_wait<1>();
            FastK::release(slot_bar_base, k_st);
            ++k_st;

            apply_mask_branchless(acc_qk_next, cur_sub_kv, cur_kv_mask);
            typename OnlineSoftmaxFused<Rows, Element>::PRegType p_reg;
            mute::copy(softmax.template online_softmax_to_p<false, true>(acc_qk_next, p_reg, tiled_mma_qk),
                       correction_scales);

            warpsquad_wait<0>();
            FastV::release(slot_bar_base, v_st);
            ++v_st;

            write_p_reg(p_reg);
          }
        }
      }

      // Early release_q right before final PV_last + tail + epilogue!
      FastQ::release(slot_bar_base, q_st);
      ++q_st;

      softmax.rescale_o(acc_pv, tiled_mma_pv, correction_scales);

      // -----------------------------------------------------------------------
      // Final PV_last + Tail Normalization
      // -----------------------------------------------------------------------
      FastV::wait(slot_bar_base, v_st);
      mute::gemm(tiled_mma_pv, tOrP, tOrV(_, _, _, FastV::stage_idx(v_st)), acc_pv);
      warpsquad_commit_batch();
      warpsquad_wait<0>();
      FastV::release(slot_bar_base, v_st);
      ++v_st;

      Tensor lse = softmax.tail(acc_pv, tiled_mma_pv, params.softmax_scale);

      // -----------------------------------------------------------------------
      // Coalesced 128-bit Vectorized Epilogue (re-decode b,h,m to save loop regs!)
      // -----------------------------------------------------------------------
      int const tile_id_ep = (params.work_order != nullptr) ? params.work_order[work_idx] : work_idx;
      int const m_blk_ep   = tile_id_ep % params.N_q;
      int const bh_ep      = tile_id_ep / params.N_q;
      int const h_q_ep     = bh_ep % params.H_q;
      int const b_ep       = bh_ep / params.H_q;
      int const q_base_ep  = m_blk_ep * Traits::TileM;

      int const local_warp_ep = local_tid / mutlass::NumThreadsPerWarp;
      int const lane_id_ep    = local_tid % mutlass::NumThreadsPerWarp;
      int const local_ws_ep   = local_warp_ep / mutlass::NumWarpsPerWarpSquad;
      int const warp_in_ws_ep = local_warp_ep % mutlass::NumWarpsPerWarpSquad;
      Element*  warp_epilogue_buf =
          slot_smem.smem_p + local_ws_ep * Traits::SmemPElemsPerWS + warp_in_ws_ep * (4 * Traits::EpilogueRowStride);

      Tensor cO      = make_identity_tensor(Shape<Int<Traits::TileM>, Int<Traits::HeadDim>>{});
      Tensor tOcO    = thr_mma_pv.partition_C(cO);
      Tensor tOcO_mn = make_tensor(tOcO.data(), layout_acc_mn(tiled_mma_pv, tOcO.layout()));

      int64_t const bh_idx    = static_cast<int64_t>(b_ep) * params.H_q + h_q_ep;
      int64_t const row_off   = bh_idx * static_cast<int64_t>(params.S_q);
      Element*      o_base    = params.ptr_O + row_off * static_cast<int64_t>(Traits::HeadDim);
      Tensor        acc_pv_mn = make_tensor(acc_pv.data(), layout_acc_mn(tiled_mma_pv, acc_pv.layout()));

      constexpr float kNegInf   = -std::numeric_limits<float>::infinity();
      bool const      write_lse = (static_cast<int>(get<1>(tOcO_mn(_0{}, _0{}))) == 0);

      int const store_row_half = lane_id_ep >> 4;
      int const store_vec_col  = lane_id_ep & 15;

      MUTLASS_PRAGMA_UNROLL
      for (int i = 0; i < size<0>(acc_pv_mn); ++i) {
        int const      local_r = static_cast<int>(get<0>(tOcO_mn(i, _0{})));
        int const      q_tok   = q_base_ep + local_r;
        int const      q_sub64 = q_tok >> 6;
        uint64_t const q_mask64 =
            load_64_valid_mask(params.q_valid_bits, b_ep, q_sub64, params.num_q_sub64, params.S_q);
        bool const row_valid = ((q_mask64 >> (q_tok & 63)) & 1ULL) != 0ULL;
        int const  r_in_4    = local_r & 3;
        int const  r_group   = local_r & ~3;

        if (write_lse && q_tok < params.S_q) {
          float const lse_val             = row_valid ? lse(i) : kNegInf;
          params.ptr_LSE[row_off + q_tok] = lse_val;
          if (params.ptr_LSE_log2 != nullptr) {
            params.ptr_LSE_log2[row_off + q_tok] = (lse_val == kNegInf) ? kNegInf : (lse_val * kLog2e);
          }
        }

        Element* row_smem = warp_epilogue_buf + r_in_4 * Traits::EpilogueRowStride;
        MUTLASS_PRAGMA_UNROLL
        for (int j = 0; j < size<1>(acc_pv_mn); ++j) {
          int const col = static_cast<int>(get<1>(tOcO_mn(_0{}, j)));
          row_smem[col] = row_valid ? Element(acc_pv_mn(i, j)) : Element(0.0f);
        }
        __syncwarp();

        MUTLASS_PRAGMA_UNROLL
        for (int pass = 0; pass < 2; ++pass) {
          int const sub_r     = store_row_half + pass * 2;
          int const dst_q_tok = q_base_ep + r_group + sub_r;
          if (dst_q_tok < params.S_q) {
            uint4 const* src4 = reinterpret_cast<uint4 const*>(warp_epilogue_buf + sub_r * Traits::EpilogueRowStride);
            uint4*       dst4 = reinterpret_cast<uint4*>(o_base + static_cast<int64_t>(dst_q_tok) * Traits::HeadDim);
#if defined(__MUSA_ARCH__) && (__MUSA_ARCH__ >= 310) && (BSA_FWD_STREAMING_O == 1)
            __stcs(&dst4[store_vec_col], src4[store_vec_col]);
#elif defined(__MUSA_ARCH__) && (__MUSA_ARCH__ >= 310) && (BSA_FWD_STREAMING_O == 2)
            __stwt(&dst4[store_vec_col], src4[store_vec_col]);
#else
            dst4[store_vec_col] = src4[store_vec_col];
#endif
          }
        }
        __syncwarp();
      }
    }
  }
}

// -----------------------------------------------------------------------------
// Host Launch Dispatcher
// -----------------------------------------------------------------------------
static int32_t* get_dyn_work_ctr() {
  static int32_t* d_ctrs[16] = {nullptr};
  int             dev        = 0;
  if (musaGetDevice(&dev) != musaSuccess || dev < 0 || dev >= 16) {
    dev = 0;
  }
  if (d_ctrs[dev] == nullptr) {
    musaMalloc(&d_ctrs[dev], sizeof(int32_t));
  }
  return d_ctrs[dev];
}

static int get_mp_count() {
  static int cached_mps = 0;
  if (cached_mps == 0) {
    int dev = 0;
    if (musaGetDevice(&dev) == musaSuccess) {
      int mps = 0;
      if (musaDeviceGetAttribute(&mps, musaDevAttrMultiProcessorCount, dev) == musaSuccess && mps > 0) {
        cached_mps = mps;
      }
    }
    if (cached_mps == 0) {
      cached_mps = 60;
    }
  }
  return cached_mps;
}

template <class Traits>
static int launch_bsa_fwd_impl(const void*     q,
                               const void*     k,
                               const void*     v,
                               void*           out,
                               float*          out_lse,
                               float*          out_lse_log2,
                               const int32_t*  q2k_indices,
                               const int32_t*  q2k_indptr,
                               const int32_t*  q2k_num,
                               int32_t         max_sel,
                               const int32_t*  work_order,
                               const uint32_t* q_valid_bits,
                               const uint32_t* kv_valid_bits,
                               int32_t         B,
                               int32_t         H_q,
                               int32_t         H_kv,
                               int32_t         S_q,
                               int32_t         S_kv,
                               float           softmax_scale,
                               void*           stream_ptr) {
  using Element       = typename Traits::Element;
  using ShapeQKV      = typename Traits::ShapeQKV;
  using StrideQKV     = typename Traits::StrideQKV;
  using ShapeV        = typename Traits::ShapeV;
  using StrideV       = typename Traits::StrideV;
  using TmeKeyBuilder = typename Traits::TmeLoadKeyBuilder;

  int32_t const N_q          = (S_q + Traits::TileM - 1) / Traits::TileM;
  int32_t const num_q_sub64  = (S_q + 63) / 64;
  int32_t const num_kv_sub64 = (S_kv + 63) / 64;
  int32_t const total_tiles  = B * H_q * N_q;
  if (total_tiles <= 0) {
    return 0;
  }

  int32_t const safe_S_kv = (S_kv > 0) ? S_kv : 1;

  ShapeQKV const  shape_Q  = make_shape(S_q, int32_t(Traits::HeadDim), H_q, B);
  StrideQKV const stride_Q = make_stride(
      int64_t(Traits::HeadDim), _1{}, int64_t(S_q) * Traits::HeadDim, int64_t(H_q) * int64_t(S_q) * Traits::HeadDim);

  ShapeQKV const  shape_K  = make_shape(safe_S_kv, int32_t(Traits::HeadDim), H_kv, B);
  StrideQKV const stride_K = make_stride(int64_t(Traits::HeadDim),
                                         _1{},
                                         int64_t(safe_S_kv) * Traits::HeadDim,
                                         int64_t(H_kv) * int64_t(safe_S_kv) * Traits::HeadDim);

  ShapeV const  shape_V  = make_shape(int32_t(Traits::HeadDim), safe_S_kv, H_kv, B);
  StrideV const stride_V = make_stride(_1{},
                                       int64_t(Traits::HeadDim),
                                       int64_t(safe_S_kv) * Traits::HeadDim,
                                       int64_t(H_kv) * int64_t(safe_S_kv) * Traits::HeadDim);

  Tensor mQ = make_tensor(make_gmem_ptr(static_cast<Element const*>(q)), shape_Q, stride_Q);
  Tensor mK = make_tensor(make_gmem_ptr(static_cast<Element const*>(k)), shape_K, stride_K);
  Tensor mV = make_tensor(make_gmem_ptr(static_cast<Element const*>(v)), shape_V, stride_V);

  auto tme_load_Q = make_tme_copy<Traits::QHint, Traits::QHint>(
      MP31_TME_LOAD{}, mQ, typename Traits::SmemLayoutQ{}, Shape<Int<Traits::TileM>, Int<Traits::HeadDim>>{});
  auto tme_load_K       = TmeKeyBuilder::make_tme_copy(mK);
  auto permuted_shape_K = TmeKeyBuilder::get_permuted_shape(mK);
  auto tme_load_V =
      make_tme_copy<Traits::KVHint, Traits::KVHint>(MP31_TME_LOAD{}, mV, take<0, 2>(typename Traits::SmemLayoutV{}));

  int32_t const causal_offset = BSA_FWD_CAUSAL_BOTTOM_RIGHT ? (S_kv - S_q) : 0;

  typename Traits::Params params{
      tme_load_Q,
      tme_load_K,
      tme_load_V,
      shape_Q,
      permuted_shape_K,
      shape_V,
      static_cast<Element*>(out),
      out_lse,
      out_lse_log2,
      q2k_indices,
      q2k_indptr,
      q2k_num,
      work_order,
      Traits::UseDynQueue ? get_dyn_work_ctr() : nullptr,
      q_valid_bits,
      kv_valid_bits,
      B,
      H_q,
      H_kv,
      H_q / H_kv,
      S_q,
      S_kv,
      N_q,
      num_q_sub64,
      num_kv_sub64,
      max_sel,
      total_tiles,
      causal_offset,
      softmax_scale,
  };

  auto             kernel      = bsa_fwd_mp31_kernel<Traits>;
  constexpr size_t kReqMaxSmem = (Traits::SmemBytes * Traits::MinBlocksPerMP <= 188 * 1024)
                                     ? (Traits::SmemBytes * Traits::MinBlocksPerMP)
                                     : Traits::SmemBytes;
  if constexpr (kReqMaxSmem > 48 * 1024) {
    musaError_t attr_err =
        musaFuncSetAttribute(kernel, musaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(kReqMaxSmem));
    if (attr_err != musaSuccess) {
      return static_cast<int>(attr_err);
    }
  }

  int const          num_mps     = get_mp_count();
  int const          max_grid    = num_mps * Traits::MinBlocksPerMP;
  int const          needed_ctas = (total_tiles + Traits::TilesPerCTA - 1) / Traits::TilesPerCTA;
  int const          grid_x      = (needed_ctas < max_grid) ? needed_ctas : max_grid;
  musaStream_t const strm        = static_cast<musaStream_t>(stream_ptr);

  if constexpr (Traits::UseDynQueue) {
    musaError_t m_err = musaMemsetAsync(params.work_ctr, 0, sizeof(int32_t), strm);
    if (m_err != musaSuccess) {
      return static_cast<int>(m_err);
    }
  }
  kernel<<<dim3(grid_x, 1, 1), dim3(Traits::NumThreads, 1, 1), Traits::SmemBytes, strm>>>(params);
  musaError_t err = musaGetLastError();
  return (err == musaSuccess) ? 0 : static_cast<int>(err);
}

template <class Element, bool IsCausal, bool UnmaskedFastPath>
static int dispatch_block_shape(const void*     q,
                                const void*     k,
                                const void*     v,
                                void*           out,
                                float*          out_lse,
                                float*          out_lse_log2,
                                const int32_t*  q2k_indices,
                                const int32_t*  q2k_indptr,
                                const int32_t*  q2k_num,
                                int32_t         max_sel,
                                const int32_t*  work_order,
                                const uint32_t* q_valid_bits,
                                const uint32_t* kv_valid_bits,
                                int32_t         B,
                                int32_t         H_q,
                                int32_t         H_kv,
                                int32_t         S_q,
                                int32_t         S_kv,
                                int32_t         block_m,
                                int32_t         block_n,
                                float           softmax_scale,
                                void*           stream_ptr) {
  if (block_m == 64 && block_n == 64) {
#if BSA_FWD_64_ADAPTIVE
    if (S_kv > 16384) {
      // Long-memory bin512/bin1024+ champion (verified across 6 real 680k recordings x 7L):
      // 2-Tile Shared Producer + 4 m32 Consumer WS + Double-Buffered K2V2 + Q=ONCE, KV=PERSIST + Persistent Dynamic
      // Work-Queue
      using TraitsLongDyn = BsaFwdTraits<Element, 64, 64, 2, 2, 2, 2, 2, IsCausal, UnmaskedFastPath, 1, 1, 2, true>;
      return launch_bsa_fwd_impl<TraitsLongDyn>(q,
                                                k,
                                                v,
                                                out,
                                                out_lse,
                                                out_lse_log2,
                                                q2k_indices,
                                                q2k_indptr,
                                                q2k_num,
                                                max_sel,
                                                work_order,
                                                q_valid_bits,
                                                kv_valid_bits,
                                                B,
                                                H_q,
                                                H_kv,
                                                S_q,
                                                S_kv,
                                                softmax_scale,
                                                stream_ptr);
    }
#endif
    using Traits = BsaFwdTraits<Element,
                                64,
                                64,
                                BSA_FWD_64_TILES_PER_CTA,
                                BSA_FWD_64_CONSUMERS,
                                BSA_FWD_64_KSTAGES,
                                BSA_FWD_64_VSTAGES,
                                BSA_FWD_64_BAR_RATIO,
                                IsCausal,
                                UnmaskedFastPath,
                                BSA_FWD_64_MIN_BLOCKS,
                                BSA_FWD_Q_CACHE_HINT,
                                BSA_FWD_KV_CACHE_HINT>;
    return launch_bsa_fwd_impl<Traits>(q,
                                       k,
                                       v,
                                       out,
                                       out_lse,
                                       out_lse_log2,
                                       q2k_indices,
                                       q2k_indptr,
                                       q2k_num,
                                       max_sel,
                                       work_order,
                                       q_valid_bits,
                                       kv_valid_bits,
                                       B,
                                       H_q,
                                       H_kv,
                                       S_q,
                                       S_kv,
                                       softmax_scale,
                                       stream_ptr);
  }
  if (block_m == 128 && block_n == 128) {
    using Traits = BsaFwdTraits<Element,
                                128,
                                128,
                                BSA_FWD_128_TILES_PER_CTA,
                                BSA_FWD_128_CONSUMERS,
                                BSA_FWD_128_KSTAGES,
                                BSA_FWD_128_VSTAGES,
                                BSA_FWD_128_BAR_RATIO,
                                IsCausal,
                                UnmaskedFastPath,
                                BSA_FWD_128_MIN_BLOCKS,
                                1,
                                BSA_FWD_KV_CACHE_HINT>;
    return launch_bsa_fwd_impl<Traits>(q,
                                       k,
                                       v,
                                       out,
                                       out_lse,
                                       out_lse_log2,
                                       q2k_indices,
                                       q2k_indptr,
                                       q2k_num,
                                       max_sel,
                                       work_order,
                                       q_valid_bits,
                                       kv_valid_bits,
                                       B,
                                       H_q,
                                       H_kv,
                                       S_q,
                                       S_kv,
                                       softmax_scale,
                                       stream_ptr);
  }
  if (block_m == 128 && block_n == 64) {
    using Traits = BsaFwdTraits<Element,
                                128,
                                64,
                                BSA_FWD_128_TILES_PER_CTA,
                                BSA_FWD_128_CONSUMERS,
                                BSA_FWD_128_KSTAGES,
                                BSA_FWD_128_VSTAGES,
                                BSA_FWD_128_BAR_RATIO,
                                IsCausal,
                                UnmaskedFastPath,
                                BSA_FWD_128_MIN_BLOCKS,
                                1,
                                BSA_FWD_KV_CACHE_HINT>;
    return launch_bsa_fwd_impl<Traits>(q,
                                       k,
                                       v,
                                       out,
                                       out_lse,
                                       out_lse_log2,
                                       q2k_indices,
                                       q2k_indptr,
                                       q2k_num,
                                       max_sel,
                                       work_order,
                                       q_valid_bits,
                                       kv_valid_bits,
                                       B,
                                       H_q,
                                       H_kv,
                                       S_q,
                                       S_kv,
                                       softmax_scale,
                                       stream_ptr);
  }
  return -2;  // unsupported (block_m, block_n)
}

}  // namespace bsa_mp31

extern "C" int bsa_fwd_mp31_launch(const void*     q,
                                   const void*     k,
                                   const void*     v,
                                   void*           out,
                                   float*          out_lse,
                                   float*          out_lse_log2,
                                   const int32_t*  q2k_indices,
                                   const int32_t*  q2k_indptr,
                                   const int32_t*  q2k_num,
                                   int32_t         max_sel,
                                   const int32_t*  work_order,
                                   const uint32_t* q_valid_bits,
                                   const uint32_t* kv_valid_bits,
                                   int32_t         B,
                                   int32_t         H_q,
                                   int32_t         H_kv,
                                   int32_t         S_q,
                                   int32_t         S_kv,
                                   int32_t         block_m,
                                   int32_t         block_n,
                                   float           softmax_scale,
                                   int32_t         causal,
                                   int32_t         dtype,
                                   void*           stream_ptr) {
  if (B < 0 || H_q <= 0 || H_kv <= 0 || (H_q % H_kv) != 0 || S_q < 0 || S_kv < 0) {
    return -1;
  }
  if (B == 0 || S_q == 0) {
    return 0;
  }
  if (q == nullptr || out == nullptr || out_lse == nullptr) {
    return -1;
  }
  if (S_kv > 0 && (k == nullptr || v == nullptr)) {
    return -1;
  }
  if (q2k_indptr == nullptr && max_sel < 0) {
    return -1;
  }

  bool const unmasked_fast = (!causal) && (kv_valid_bits == nullptr) && ((S_kv & 63) == 0);

  if (dtype == 0) {
    if (causal) {
      return bsa_mp31::dispatch_block_shape<mutlass::bfloat16_t, true, false>(q,
                                                                              k,
                                                                              v,
                                                                              out,
                                                                              out_lse,
                                                                              out_lse_log2,
                                                                              q2k_indices,
                                                                              q2k_indptr,
                                                                              q2k_num,
                                                                              max_sel,
                                                                              work_order,
                                                                              q_valid_bits,
                                                                              kv_valid_bits,
                                                                              B,
                                                                              H_q,
                                                                              H_kv,
                                                                              S_q,
                                                                              S_kv,
                                                                              block_m,
                                                                              block_n,
                                                                              softmax_scale,
                                                                              stream_ptr);
    } else if (unmasked_fast) {
      return bsa_mp31::dispatch_block_shape<mutlass::bfloat16_t, false, true>(q,
                                                                              k,
                                                                              v,
                                                                              out,
                                                                              out_lse,
                                                                              out_lse_log2,
                                                                              q2k_indices,
                                                                              q2k_indptr,
                                                                              q2k_num,
                                                                              max_sel,
                                                                              work_order,
                                                                              q_valid_bits,
                                                                              kv_valid_bits,
                                                                              B,
                                                                              H_q,
                                                                              H_kv,
                                                                              S_q,
                                                                              S_kv,
                                                                              block_m,
                                                                              block_n,
                                                                              softmax_scale,
                                                                              stream_ptr);
    } else {
      return bsa_mp31::dispatch_block_shape<mutlass::bfloat16_t, false, false>(q,
                                                                               k,
                                                                               v,
                                                                               out,
                                                                               out_lse,
                                                                               out_lse_log2,
                                                                               q2k_indices,
                                                                               q2k_indptr,
                                                                               q2k_num,
                                                                               max_sel,
                                                                               work_order,
                                                                               q_valid_bits,
                                                                               kv_valid_bits,
                                                                               B,
                                                                               H_q,
                                                                               H_kv,
                                                                               S_q,
                                                                               S_kv,
                                                                               block_m,
                                                                               block_n,
                                                                               softmax_scale,
                                                                               stream_ptr);
    }
  } else if (dtype == 1) {
    if (causal) {
      return bsa_mp31::dispatch_block_shape<mutlass::half_t, true, false>(q,
                                                                          k,
                                                                          v,
                                                                          out,
                                                                          out_lse,
                                                                          out_lse_log2,
                                                                          q2k_indices,
                                                                          q2k_indptr,
                                                                          q2k_num,
                                                                          max_sel,
                                                                          work_order,
                                                                          q_valid_bits,
                                                                          kv_valid_bits,
                                                                          B,
                                                                          H_q,
                                                                          H_kv,
                                                                          S_q,
                                                                          S_kv,
                                                                          block_m,
                                                                          block_n,
                                                                          softmax_scale,
                                                                          stream_ptr);
    } else if (unmasked_fast) {
      return bsa_mp31::dispatch_block_shape<mutlass::half_t, false, true>(q,
                                                                          k,
                                                                          v,
                                                                          out,
                                                                          out_lse,
                                                                          out_lse_log2,
                                                                          q2k_indices,
                                                                          q2k_indptr,
                                                                          q2k_num,
                                                                          max_sel,
                                                                          work_order,
                                                                          q_valid_bits,
                                                                          kv_valid_bits,
                                                                          B,
                                                                          H_q,
                                                                          H_kv,
                                                                          S_q,
                                                                          S_kv,
                                                                          block_m,
                                                                          block_n,
                                                                          softmax_scale,
                                                                          stream_ptr);
    } else {
      return bsa_mp31::dispatch_block_shape<mutlass::half_t, false, false>(q,
                                                                           k,
                                                                           v,
                                                                           out,
                                                                           out_lse,
                                                                           out_lse_log2,
                                                                           q2k_indices,
                                                                           q2k_indptr,
                                                                           q2k_num,
                                                                           max_sel,
                                                                           work_order,
                                                                           q_valid_bits,
                                                                           kv_valid_bits,
                                                                           B,
                                                                           H_q,
                                                                           H_kv,
                                                                           S_q,
                                                                           S_kv,
                                                                           block_m,
                                                                           block_n,
                                                                           softmax_scale,
                                                                           stream_ptr);
    }
  }
  return -3;  // unsupported dtype
}
