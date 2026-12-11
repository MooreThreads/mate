#pragma once

#include <musa_bf16.h>
#include <musa_runtime.h>

#include <cstdint>
#include <cstring>
#include <type_traits>

#include "mute/arch/copy_mp31_tme.hpp"
#include "mute/arch/mma_mp31.hpp"
#include "mute/arch/mma_mp31_sqmma.hpp"
#include "mute/tensor.hpp"
#include "mutlass/arch/barrier.hpp"
#include "mutlass/bfloat16.h"
#include "mutlass/gemm/collective/collective_builder.hpp"
#include "mutlass/gemm/dispatch_policy.hpp"
#include "mutlass/gemm/gemm.h"
#include "mutlass/gemm/kernel/persistent_tile_scheduler.hpp"
#include "mutlass/kernel_hardware_info.hpp"
#include "mutlass/layout/matrix.h"
#include "mutlass/mutlass.h"
#include "mutlass/pipeline/pipeline.hpp"

namespace mutlass_v4 {

using namespace mute;

MUTLASS_DEVICE uint16_t f32_to_bf16_bits(float x) {
  __mt_bfloat16 b = __float2bfloat16(x);
  uint16_t      u;
  memcpy(&u, &b, sizeof(u));
  return u;
}

MUTLASS_DEVICE void stcs_u16(void* dst, uint16_t val) {
  __musa_stcs_i16(val, reinterpret_cast<unsigned short*>(dst));
}

static constexpr int kEpiStride     = 72;               // 72 bf16 = 144 B (16B aligned for uint4, bank-conflict free)
static constexpr int kEpiSliceElems = 16 * kEpiStride;  // 1152 bf16 = 2304 B per WS (256B aligned)

template <int InstM, int InstN, bool TransposeOut, class TileShape, class TiledMma, class FrgTensorC>
MUTLASS_DEVICE void smem_v4_epilogue_bf16(FrgTensorC const& accum,
                                          TiledMma const&   tiled_mma,
                                          int               mma_tid,
                                          int               cta_m0,
                                          int               cta_n0,
                                          int               M,
                                          int               N,
                                          uint16_t* __restrict__ gD_base,
                                          uint16_t* __restrict__ smem_ws,
                                          uint32_t  epi_bar_id,
                                          uint32_t& epi_phase) {
  using EpiBar           = mutlass::arch::AsyncBarrier;
  constexpr int BLK_M    = size<0>(TileShape{});
  constexpr int BLK_N    = size<1>(TileShape{});
  constexpr int N_GROUPS = InstN / 16;
  constexpr int M_GROUPS = InstM / 16;
  constexpr int MMA_M    = decltype(size<1>(accum))::value;
  constexpr int MMA_N    = decltype(size<2>(accum))::value;

  int local_tid = mma_tid & 127;
  int t_n8      = local_tid & 7;
  int t_m4      = (local_tid >> 3) & 3;
  int t_w4      = local_tid >> 5;
  int r_in_16   = t_m4 + 4 * t_w4;  // 0..15

  int rr  = local_tid >> 3;  // 0..15
  int cc8 = local_tid & 7;   // 0..7

  auto thr_mma = tiled_mma.get_thread_slice(mma_tid);
  auto cD      = make_identity_tensor(make_shape(Int<BLK_M>{}, Int<BLK_N>{}));
  auto tCcD    = thr_mma.partition_C(cD);

  MUTLASS_PRAGMA_UNROLL
  for (int mm = 0; mm < MMA_M; ++mm) {
    MUTLASS_PRAGMA_UNROLL
    for (int nn = 0; nn < MMA_N; ++nn) {
      auto coord0  = tCcD(0, mm, nn);
      int  atom_m0 = cta_m0 + int(get<0>(coord0)) - r_in_16;
      int  atom_n0 = cta_n0 + int(get<1>(coord0)) - t_n8;

      if constexpr (TransposeOut) {
        // TransposeOut: D(m_sw, n_sw) -> C_orig(row=n_sw, col=m_sw), C_orig has shape (N, M) RowMajor
        static_assert(InstM == 64, "TransposeOut SMEM epilogue expects InstM==64");
        MUTLASS_PRAGMA_UNROLL
        for (int in = 0; in < N_GROUPS; ++in) {
          MUTLASS_PRAGMA_UNROLL
          for (int im = 0; im < M_GROUPS; ++im) {
            int idx0                               = 0 + 2 * in + 2 * N_GROUPS * im;
            int idx1                               = 1 + 2 * in + 2 * N_GROUPS * im;
            int col                                = im * 16 + r_in_16;
            smem_ws[(t_n8 + 0) * kEpiStride + col] = f32_to_bf16_bits(accum(idx0, mm, nn));
            smem_ws[(t_n8 + 8) * kEpiStride + col] = f32_to_bf16_bits(accum(idx1, mm, nn));
          }
          EpiBar::arrive(epi_bar_id);
          EpiBar::wait(epi_bar_id, epi_phase);
          epi_phase ^= 1u;

          int g_row = atom_n0 + in * 16 + rr;
          int g_col = atom_m0 + cc8 * 8;
          if (g_row < N) {
            uint4 v = *reinterpret_cast<const uint4*>(&smem_ws[rr * kEpiStride + cc8 * 8]);
            if (g_col + 8 <= M) {
              __stcs(reinterpret_cast<uint4*>(gD_base + int64_t(g_row) * int64_t(M) + g_col), v);
            } else if (g_col < M) {
              uint16_t tmp[8];
              memcpy(tmp, &v, 16);
              MUTLASS_PRAGMA_UNROLL
              for (int i = 0; i < 8; ++i) {
                if (g_col + i < M) stcs_u16(gD_base + int64_t(g_row) * int64_t(M) + g_col + i, tmp[i]);
              }
            }
          }
          EpiBar::arrive(epi_bar_id);
          EpiBar::wait(epi_bar_id, epi_phase);
          epi_phase ^= 1u;
        }
      } else {
        // Non-swapped: process 16 rows (im) x 64 cols (half of InstN=128) at a time -> coalesced 128-bit uint4 __stcs
        constexpr int HALF_NG    = 4;
        constexpr int NUM_HALVES = N_GROUPS / HALF_NG;
        MUTLASS_PRAGMA_UNROLL
        for (int im = 0; im < M_GROUPS; ++im) {
          MUTLASS_PRAGMA_UNROLL
          for (int h = 0; h < NUM_HALVES; ++h) {
            MUTLASS_PRAGMA_UNROLL
            for (int in_l = 0; in_l < HALF_NG; ++in_l) {
              int in                                               = h * HALF_NG + in_l;
              int idx0                                             = 0 + 2 * in + 2 * N_GROUPS * im;
              int idx1                                             = 1 + 2 * in + 2 * N_GROUPS * im;
              smem_ws[r_in_16 * kEpiStride + in_l * 16 + t_n8 + 0] = f32_to_bf16_bits(accum(idx0, mm, nn));
              smem_ws[r_in_16 * kEpiStride + in_l * 16 + t_n8 + 8] = f32_to_bf16_bits(accum(idx1, mm, nn));
            }
            EpiBar::arrive(epi_bar_id);
            EpiBar::wait(epi_bar_id, epi_phase);
            epi_phase ^= 1u;

            int g_row = atom_m0 + im * 16 + rr;
            int g_col = atom_n0 + h * 64 + cc8 * 8;
            if (g_row < M) {
              uint4 v = *reinterpret_cast<const uint4*>(&smem_ws[rr * kEpiStride + cc8 * 8]);
              if (g_col + 8 <= N) {
                __stcs(reinterpret_cast<uint4*>(gD_base + int64_t(g_row) * int64_t(N) + g_col), v);
              } else if (g_col < N) {
                uint16_t tmp[8];
                memcpy(tmp, &v, 16);
                MUTLASS_PRAGMA_UNROLL
                for (int i = 0; i < 8; ++i) {
                  if (g_col + i < N) stcs_u16(gD_base + int64_t(g_row) * int64_t(N) + g_col + i, tmp[i]);
                }
              }
            }
            EpiBar::arrive(epi_bar_id);
            EpiBar::wait(epi_bar_id, epi_phase);
            epi_phase ^= 1u;
          }
        }
      }
    }
  }
}

template <mute::TCE::Major major, class ElementType, int TileMN, int InstMN, int TileK>
MUTE_HOST_DEVICE constexpr auto make_fast_smem_atom() {
  if constexpr (major == mute::TCE::Major::MN) {
    return mute::MP31::SQMMA::make_canonical_gemm_smem_atom_layout<ElementType, major, Int<InstMN>, Int<TileK>>();
  } else {
    constexpr int SafeMN   = (TileMN <= 320) ? TileMN : InstMN;
    constexpr int MaxAtomK = 256 / mutlass::bits_to_bytes(sizeof_bits_v<ElementType>);
    using SmemAtomK        = mute::conditional_t<mutlass::bits_to_bytes(TileK * sizeof_bits_v<ElementType>) % 256 == 0,
                                                 Int<mute::min(MaxAtomK, TileK)>,
                                                 Int<TileK>>;
    return mute::MP31::SQMMA::make_canonical_gemm_smem_atom_layout<ElementType, major, Int<SafeMN>, SmemAtomK>();
  }
}

// Direct hoisted __stcs BF16 epilogue (0 SMEM, 0 extra barriers)
template <int InstM, int InstN, bool TransposeOut, class TileShape, class TiledMma, class FrgTensorC>
MUTLASS_DEVICE void direct_stcs_epilogue_bf16(FrgTensorC const& accum,
                                              TiledMma const&   tiled_mma,
                                              int               mma_tid,
                                              int               cta_m0,
                                              int               cta_n0,
                                              int               M,
                                              int               N,
                                              uint16_t* __restrict__ gD_base) {
  constexpr int BLK_M    = size<0>(TileShape{});
  constexpr int BLK_N    = size<1>(TileShape{});
  constexpr int N_GROUPS = InstN / 16;
  constexpr int M_GROUPS = InstM / 16;
  constexpr int MMA_M    = decltype(size<1>(accum))::value;
  constexpr int MMA_N    = decltype(size<2>(accum))::value;

  int local_tid = mma_tid & 127;
  int t_n8      = local_tid & 7;
  int t_m4      = (local_tid >> 3) & 3;
  int t_w4      = local_tid >> 5;
  int r_in_16   = t_m4 + 4 * t_w4;

  auto thr_mma = tiled_mma.get_thread_slice(mma_tid);
  auto cD      = make_identity_tensor(make_shape(Int<BLK_M>{}, Int<BLK_N>{}));
  auto tCcD    = thr_mma.partition_C(cD);

  MUTLASS_PRAGMA_UNROLL
  for (int mm = 0; mm < MMA_M; ++mm) {
    MUTLASS_PRAGMA_UNROLL
    for (int nn = 0; nn < MMA_N; ++nn) {
      auto coord0     = tCcD(0, mm, nn);
      int  atom_m0    = cta_m0 + int(get<0>(coord0)) - r_in_16;
      int  atom_n0    = cta_n0 + int(get<1>(coord0)) - t_n8;
      bool n_interior = (atom_n0 + InstN <= N);

      MUTLASS_PRAGMA_UNROLL
      for (int im = 0; im < M_GROUPS; ++im) {
        int gm = atom_m0 + im * 16 + r_in_16;
        if (gm >= M) continue;
        if constexpr (!TransposeOut) {
          uint16_t* row_ptr = gD_base + int64_t(gm) * N + atom_n0 + t_n8;
          if (n_interior) {
            MUTLASS_PRAGMA_UNROLL
            for (int in = 0; in < N_GROUPS; ++in) {
              int idx0 = 0 + 2 * in + 2 * N_GROUPS * im;
              int idx1 = 1 + 2 * in + 2 * N_GROUPS * im;
              stcs_u16(row_ptr + in * 16 + 0, f32_to_bf16_bits(accum(idx0, mm, nn)));
              stcs_u16(row_ptr + in * 16 + 8, f32_to_bf16_bits(accum(idx1, mm, nn)));
            }
          } else {
            MUTLASS_PRAGMA_UNROLL
            for (int in = 0; in < N_GROUPS; ++in) {
              int idx0 = 0 + 2 * in + 2 * N_GROUPS * im;
              int idx1 = 1 + 2 * in + 2 * N_GROUPS * im;
              int gn0  = atom_n0 + t_n8 + in * 16;
              if (gn0 < N) stcs_u16(row_ptr + in * 16 + 0, f32_to_bf16_bits(accum(idx0, mm, nn)));
              if (gn0 + 8 < N) stcs_u16(row_ptr + in * 16 + 8, f32_to_bf16_bits(accum(idx1, mm, nn)));
            }
          }
        } else {
          // TransposeOut: D(gm, gn) writes to C_orig[gn * M + gm] (since C_orig is N x M!)
          uint16_t* col_base = gD_base + int64_t(atom_n0 + t_n8) * M + gm;
          if (n_interior) {
            MUTLASS_PRAGMA_UNROLL
            for (int in = 0; in < N_GROUPS; ++in) {
              int idx0 = 0 + 2 * in + 2 * N_GROUPS * im;
              int idx1 = 1 + 2 * in + 2 * N_GROUPS * im;
              stcs_u16(col_base + int64_t(in * 16 + 0) * M, f32_to_bf16_bits(accum(idx0, mm, nn)));
              stcs_u16(col_base + int64_t(in * 16 + 8) * M, f32_to_bf16_bits(accum(idx1, mm, nn)));
            }
          } else {
            MUTLASS_PRAGMA_UNROLL
            for (int in = 0; in < N_GROUPS; ++in) {
              int idx0 = 0 + 2 * in + 2 * N_GROUPS * im;
              int idx1 = 1 + 2 * in + 2 * N_GROUPS * im;
              int gn0  = atom_n0 + t_n8 + in * 16;
              if (gn0 < N) stcs_u16(col_base + int64_t(in * 16 + 0) * M, f32_to_bf16_bits(accum(idx0, mm, nn)));
              if (gn0 + 8 < N) stcs_u16(col_base + int64_t(in * 16 + 8) * M, f32_to_bf16_bits(accum(idx1, mm, nn)));
            }
          }
        }
      }
    }
  }
}

// =========================================================================
// V4 Static-Stage-Unrolled Warp-Specialized Persistent MUTLASS/MuTe GEMM
// Eliminates ALL runtime stage multiplies (mul 49152/40960/32768),
// modulo wrap branches, and dynamic barrier ID calculations inside K-loop!
// =========================================================================
template <class LayoutATag,
          class LayoutBTag,
          int            TileM,
          int            TileN,
          int            TileK,
          int            InstM,
          int            InstN,
          int            AtomM,
          int            AtomN,
          int            Stages,
          TME::CacheHint HintA        = TME::CacheHint::CACHE_ONCE,
          TME::CacheHint HintB        = TME::CacheHint::CACHE_ONCE,
          int            MinBlocks    = 1,
          bool           TransposeOut = false,
          TME::CacheHint HintAOuter   = HintA,
          TME::CacheHint HintBOuter   = HintB>
struct Mp31V4GemmWS {
  using ElementA  = mutlass::bfloat16_t;
  using ElementB  = mutlass::bfloat16_t;
  using TileShape = Shape<Int<TileM>, Int<TileN>, Int<TileK>>;
  using StrideA   = mutlass::gemm::TagToStrideA_t<LayoutATag>;
  using StrideB   = mutlass::gemm::TagToStrideB_t<LayoutBTag>;

  static constexpr mute::TCE::Major MajorA = mutlass::gemm::collective::detail::sqmma_ss_tag_to_major_A<LayoutATag>();
  static constexpr mute::TCE::Major MajorB = mutlass::gemm::collective::detail::sqmma_ss_tag_to_major_B<LayoutBTag>();

  using SqmmaOp = mute::conditional_t<InstM == 128 && InstN == 128,
                                      MP31_128x128x64_F32BF16BF16_SS<MajorA, MajorB>,
                                      mute::conditional_t<InstM == 128 && InstN == 64,
                                                          MP31_128x64x64_F32BF16BF16_SS<MajorA, MajorB>,
                                                          MP31_64x128x64_F32BF16BF16_SS<MajorA, MajorB>>>;

  using AtomLayout = decltype(make_layout(Shape<Int<AtomM>, Int<AtomN>, _1>{}, LayoutRight{}));
  using TiledMma   = decltype(mute::make_tiled_mma(SqmmaOp{}, AtomLayout{}));

  using SmemLayoutAtomA = decltype(make_fast_smem_atom<MajorA, ElementA, TileM, InstM, TileK>());
  using SmemLayoutAtomB = decltype(make_fast_smem_atom<MajorB, ElementB, TileN, InstN, TileK>());
  using SmemLayoutA = decltype(tile_to_shape(SmemLayoutAtomA{}, make_shape(Int<TileM>{}, Int<TileK>{}, Int<Stages>{})));
  using SmemLayoutB = decltype(tile_to_shape(SmemLayoutAtomB{}, make_shape(Int<TileN>{}, Int<TileK>{}, Int<Stages>{})));

  static constexpr int      NumComputeWS               = AtomM * AtomN;
  static constexpr int      NumTCEWarps                = NumComputeWS * 4;
  static constexpr uint32_t MaxThreadsPerBlock         = (NumComputeWS + 1) * 128;
  static constexpr uint32_t MinBlocksPerMultiprocessor = MinBlocks;

  struct SharedStorage {
    mute::array_aligned<ElementA, mute::cosize_v<SmemLayoutA>, 256>   smem_A;
    mute::array_aligned<ElementB, mute::cosize_v<SmemLayoutB>, 256>   smem_B;
    mute::array_aligned<uint16_t, NumComputeWS * kEpiSliceElems, 256> smem_epi;
  };

  static constexpr int      SharedStorageSize = static_cast<int>(sizeof(SharedStorage));
  static constexpr uint32_t TmeTransactionBytes =
      static_cast<uint32_t>(TileM * TileK * sizeof(ElementA) + TileN * TileK * sizeof(ElementB));

  using MainloopPipeline                 = mutlass::Mp31PipelineTmeAsync<Stages>;
  static constexpr int SeqGroups         = (NumComputeWS <= 5) ? NumComputeWS : 2;
  using SequenceBarrier                  = mutlass::OrderedSequenceBarrier<1, SeqGroups>;
  static constexpr int      EpiBarOffset = MainloopPipeline::NumBarriers + SequenceBarrier::NumBarriers;
  static constexpr int      NumBarriers  = EpiBarOffset + NumComputeWS;
  static constexpr uint32_t BarBase      = mutlass::arch::AsyncTransactionBarrier::ReservedAsyncBarrierCount;  // = 1

  using TileScheduler       = mutlass::gemm::kernel::detail::PersistentTileScheduler;
  using TileSchedulerParams = typename TileScheduler::Params;

  using TME_A = decltype(make_tme_copy<HintA, HintAOuter>(
      MP31_TME_LOAD{},
      make_tensor(static_cast<ElementA const*>(nullptr), repeat_like(StrideA{}, int32_t(0)), StrideA{}),
      take<0, 2>(SmemLayoutA{}),
      make_shape(Int<TileM>{}, Int<TileK>{})));
  using TME_B = decltype(make_tme_copy<HintB, HintBOuter>(
      MP31_TME_LOAD{},
      make_tensor(static_cast<ElementB const*>(nullptr), repeat_like(StrideB{}, int32_t(0)), StrideB{}),
      take<0, 2>(SmemLayoutB{}),
      make_shape(Int<TileN>{}, Int<TileK>{})));

  struct Params {
    int                 M, N, K;
    TME_A               tme_load_a;
    TME_B               tme_load_b;
    uint16_t*           ptr_D;
    TileSchedulerParams scheduler;
  };

  static Params make_params(
      const void* A, const void* B, void* D, int M, int N, int K, int swizzle_size, int raster_opt, int sm_count = 60) {
    StrideA dA;
    if constexpr (std::is_same_v<LayoutATag, mutlass::layout::RowMajor>)
      dA = make_stride(int64_t(K), Int<1>{}, int64_t(0));
    else
      dA = make_stride(Int<1>{}, int64_t(M), int64_t(0));
    StrideB dB;
    if constexpr (std::is_same_v<LayoutBTag, mutlass::layout::ColumnMajor>)
      dB = make_stride(int64_t(K), Int<1>{}, int64_t(0));
    else
      dB = make_stride(Int<1>{}, int64_t(N), int64_t(0));

    Tensor tensor_a = make_tensor(reinterpret_cast<ElementA const*>(A), make_layout(make_shape(M, K, 1), dA));
    Tensor tensor_b = make_tensor(reinterpret_cast<ElementB const*>(B), make_layout(make_shape(N, K, 1), dB));
    TME_A  tme_a    = make_tme_copy<HintA, HintAOuter>(
        MP31_TME_LOAD{}, tensor_a, take<0, 2>(SmemLayoutA{}), make_shape(Int<TileM>{}, Int<TileK>{}));
    TME_B tme_b = make_tme_copy<HintB, HintBOuter>(
        MP31_TME_LOAD{}, tensor_b, take<0, 2>(SmemLayoutB{}), make_shape(Int<TileN>{}, Int<TileK>{}));

    mutlass::KernelHardwareInfo       hw_info{0, sm_count};
    typename TileScheduler::Arguments sched_args;
    sched_args.swizzle_size = swizzle_size;
    if (raster_opt == 1)
      sched_args.raster_order = TileScheduler::RasterOrderOptions::AlongM;
    else if (raster_opt == 2)
      sched_args.raster_order = TileScheduler::RasterOrderOptions::AlongN;
    else
      sched_args.raster_order = TileScheduler::RasterOrderOptions::Heuristic;

    auto sched_params =
        TileScheduler::to_underlying_arguments(make_shape(M, N, K, 1), TileShape{}, hw_info, sched_args);
    return {M, N, K, tme_a, tme_b, reinterpret_cast<uint16_t*>(D), sched_params};
  }

  // Helper: execute one compile-time constant stage S for consumer
  template <int S, class TiledMmaT, class CrAT, class CrBT, class AccumT>
  MUTLASS_DEVICE static void consumer_step(TiledMmaT&       tiled_mma,
                                           CrAT const&      tCrA,
                                           CrBT const&      tCrB,
                                           AccumT&          accum,
                                           SequenceBarrier& pipeline_sequence,
                                           uint32_t         phase) {
    using FullBar               = mutlass::arch::AsyncTransactionBarrier;
    using EmptyBar              = mutlass::arch::AsyncBarrier;
    constexpr uint32_t full_id  = BarBase + S;
    constexpr uint32_t empty_id = BarBase + Stages + S;

    FullBar::wait(full_id, phase);
    pipeline_sequence.wait();
    MUTLASS_PRAGMA_UNROLL
    for (int k_block = 0; k_block < size<2>(tCrA); ++k_block) {
      mute::gemm(tiled_mma, tCrA(_, _, k_block, Int<S>{}), tCrB(_, _, k_block, Int<S>{}), accum);
    }
    pipeline_sequence.arrive();
    warpsquad_wait();
    EmptyBar::arrive(empty_id);
  }

  // Helper: execute one compile-time constant stage S for producer
  template <int S, class TmeAT, class TmeBT, class AgAT, class AsAT, class BgBT, class BsBT>
  MUTLASS_DEVICE static void producer_step(TmeAT const& tme_a,
                                           TmeBT const& tme_b,
                                           AgAT const&  tAgA,
                                           AsAT&        tAsA,
                                           BgBT const&  tBgB,
                                           BsBT&        tBsB,
                                           int          k_idx,
                                           uint32_t     phase) {
    using FullBar               = mutlass::arch::AsyncTransactionBarrier;
    using EmptyBar              = mutlass::arch::AsyncBarrier;
    constexpr uint32_t full_id  = BarBase + S;
    constexpr uint32_t empty_id = BarBase + Stages + S;

    EmptyBar::wait(empty_id, phase);
    FullBar::arrive_and_expect_tx(full_id, TmeTransactionBytes);
    copy(tme_a.with(full_id), tAgA(_, _, _, k_idx), tAsA(_, _, _, Int<S>{}));
    copy(tme_b.with(full_id), tBgB(_, _, _, k_idx), tBsB(_, _, _, Int<S>{}));
  }

  MUTLASS_DEVICE void operator()(Params const& params, char* smem_buf) {
    using X        = Underscore;
    int thread_idx = int(threadIdx.x);
    int warp_idx   = mutlass::canonical_warp_idx();
    int ws_idx     = mutlass::canonical_warp_squad_idx();

    mutlass::arch::allocate_async_barriers(NumBarriers);

    SharedStorage& storage      = *reinterpret_cast<SharedStorage*>(smem_buf);
    Tensor         sA           = make_tensor(make_smem_ptr(storage.smem_A.data()), SmemLayoutA{});
    Tensor         sB           = make_tensor(make_smem_ptr(storage.smem_B.data()), SmemLayoutB{});
    Tensor         mA           = params.tme_load_a.get_tme_tensor(make_shape(params.M, params.K, Int<1>{}));
    Tensor         mB           = params.tme_load_b.get_tme_tensor(make_shape(params.N, params.K, Int<1>{}));
    Tensor         gA_mkl       = local_tile(mA, TileShape{}, make_coord(_, _, _), Step<_1, X, _1>{});
    Tensor         gB_nkl       = local_tile(mB, TileShape{}, make_coord(_, _, _), Step<X, _1, _1>{});
    int            k_tile_count = size<3>(gA_mkl);

    typename MainloopPipeline::Params pipe_params;
    pipe_params.transaction_bytes = TmeTransactionBytes;
    pipe_params.num_consumers     = NumTCEWarps;
    pipe_params.num_producers     = 1;
    MainloopPipeline pipeline_data(pipe_params, 0);

    typename SequenceBarrier::Params seq_params;
    seq_params.group_size = (SeqGroups == NumComputeWS) ? mutlass::NumWarpsPerWarpSquad
                                                        : (mutlass::NumWarpsPerWarpSquad * (NumComputeWS / SeqGroups));
    seq_params.group_id   = (ws_idx > 0) ? ((SeqGroups == NumComputeWS) ? (ws_idx - 1) : ((ws_idx - 1) & 1)) : 0;
    SequenceBarrier pipeline_sequence(seq_params, MainloopPipeline::NumBarriers);
    if (warp_idx == 0) {
      MUTLASS_PRAGMA_UNROLL
      for (int i = 0; i < NumComputeWS; ++i) {
        mutlass::arch::AsyncBarrier::init(BarBase + EpiBarOffset + i, mutlass::NumWarpsPerWarpSquad, 0u);
      }
    }

    __syncthreads();

    TileScheduler scheduler{params.scheduler};
    auto          work_tile_info = scheduler.initial_work_tile_info();

    if (ws_idx == 0) {
      auto   cta_tme_a = params.tme_load_a.get_slice(0);
      auto   cta_tme_b = params.tme_load_b.get_slice(0);
      Tensor tAsA      = cta_tme_a.partition_D(sA);
      Tensor tBsB      = cta_tme_b.partition_D(sB);

      if (warp_idx == 0) {
        // Producer tracks persistent circular stage index & phase across work tiles
        uint32_t prod_phase = 1u;
        int      prod_stage = 0;

        MUTLASS_PRAGMA_NO_UNROLL
        for (; work_tile_info.is_valid(); work_tile_info = scheduler.get_work_tile_info()) {
#if defined(__MUSA_ARCH__) && (__MUSA_ARCH__ >= 310)
          __musa_loop_transparent_outermost();
#endif
          Tensor gA   = gA_mkl(_, _, int(work_tile_info.M_idx), _, Int<0>{});
          Tensor gB   = gB_nkl(_, _, int(work_tile_info.N_idx), _, Int<0>{});
          Tensor tAgA = cta_tme_a.partition_S(gA);
          Tensor tBgB = cta_tme_b.partition_S(gB);

          int k = 0;
          // Align prod_stage to 0 so main loop runs compile-time static stages 0..Stages-1!
          while (prod_stage != 0 && k < k_tile_count) {
            if constexpr (Stages == 2) {
              producer_step<1>(params.tme_load_a, params.tme_load_b, tAgA, tAsA, tBgB, tBsB, k, prod_phase);
              prod_stage = 0;
              prod_phase ^= 1u;
            } else {  // Stages == 3
              if (prod_stage == 1) {
                producer_step<1>(params.tme_load_a, params.tme_load_b, tAgA, tAsA, tBgB, tBsB, k, prod_phase);
                prod_stage = 2;
              } else {
                producer_step<2>(params.tme_load_a, params.tme_load_b, tAgA, tAsA, tBgB, tBsB, k, prod_phase);
                prod_stage = 0;
                prod_phase ^= 1u;
              }
            }
            ++k;
          }

          // Hot static-stage-unrolled Producer loop (0 multiplies, 0 modulo!)
          MUTLASS_PRAGMA_NO_UNROLL
          for (; k + Stages <= k_tile_count; k += Stages) {
            if constexpr (Stages == 2) {
              producer_step<0>(params.tme_load_a, params.tme_load_b, tAgA, tAsA, tBgB, tBsB, k + 0, prod_phase);
              producer_step<1>(params.tme_load_a, params.tme_load_b, tAgA, tAsA, tBgB, tBsB, k + 1, prod_phase);
            } else {  // Stages == 3
              producer_step<0>(params.tme_load_a, params.tme_load_b, tAgA, tAsA, tBgB, tBsB, k + 0, prod_phase);
              producer_step<1>(params.tme_load_a, params.tme_load_b, tAgA, tAsA, tBgB, tBsB, k + 1, prod_phase);
              producer_step<2>(params.tme_load_a, params.tme_load_b, tAgA, tAsA, tBgB, tBsB, k + 2, prod_phase);
            }
            prod_phase ^= 1u;
          }

          // Tail K-tiles (< Stages)
          while (k < k_tile_count) {
            if constexpr (Stages == 2) {
              producer_step<0>(params.tme_load_a, params.tme_load_b, tAgA, tAsA, tBgB, tBsB, k, prod_phase);
              prod_stage = 1;
            } else {
              if (prod_stage == 0) {
                producer_step<0>(params.tme_load_a, params.tme_load_b, tAgA, tAsA, tBgB, tBsB, k, prod_phase);
                prod_stage = 1;
              } else {
                producer_step<1>(params.tme_load_a, params.tme_load_b, tAgA, tAsA, tBgB, tBsB, k, prod_phase);
                prod_stage = 2;
              }
            }
            ++k;
          }
          scheduler.advance_to_next_work();
        }
      }
    } else {
      int      mma_tid = thread_idx - 128;
      TiledMma tiled_mma;
      auto     thread_mma = tiled_mma.get_thread_slice(mma_tid);
      Tensor   tCsA       = thread_mma.partition_A(sA);
      Tensor   tCsB       = thread_mma.partition_B(sB);
      Tensor   tCrA       = thread_mma.make_fragment_A(tCsA);
      Tensor   tCrB       = thread_mma.make_fragment_B(tCsB);

      uint32_t  cons_phase = 0u;
      int       cons_stage = 0;
      uint32_t  epi_phase  = 0u;
      uint32_t  epi_bar_id = BarBase + EpiBarOffset + (ws_idx - 1);
      uint16_t* smem_ws    = storage.smem_epi.data() + (ws_idx - 1) * kEpiSliceElems;

      MUTLASS_PRAGMA_NO_UNROLL
      for (; work_tile_info.is_valid(); work_tile_info = scheduler.get_work_tile_info()) {
#if defined(__MUSA_ARCH__) && (__MUSA_ARCH__ >= 310)
        __musa_loop_transparent_outermost();
#endif
        Tensor accum = partition_fragment_C(tiled_mma, take<0, 2>(TileShape{}));

        int k = 0;
        // K = 0 prologue with ScaleOut::Zero (ZERO clear(accum)!)
        tiled_mma.accumulate_ = mute::MP31::SQMMA::ScaleOut::Zero;
        if constexpr (Stages == 2) {
          if (cons_stage == 0) {
            consumer_step<0>(tiled_mma, tCrA, tCrB, accum, pipeline_sequence, cons_phase);
            cons_stage = 1;
          } else {
            consumer_step<1>(tiled_mma, tCrA, tCrB, accum, pipeline_sequence, cons_phase);
            cons_stage = 0;
            cons_phase ^= 1u;
          }
        } else {
          if (cons_stage == 0) {
            consumer_step<0>(tiled_mma, tCrA, tCrB, accum, pipeline_sequence, cons_phase);
            cons_stage = 1;
          } else if (cons_stage == 1) {
            consumer_step<1>(tiled_mma, tCrA, tCrB, accum, pipeline_sequence, cons_phase);
            cons_stage = 2;
          } else {
            consumer_step<2>(tiled_mma, tCrA, tCrB, accum, pipeline_sequence, cons_phase);
            cons_stage = 0;
            cons_phase ^= 1u;
          }
        }
        ++k;
        tiled_mma.accumulate_ = mute::MP31::SQMMA::ScaleOut::One;

        // Align cons_stage to 0 before hot static-unrolled main loop
        while (cons_stage != 0 && k < k_tile_count) {
          if constexpr (Stages == 2) {
            consumer_step<1>(tiled_mma, tCrA, tCrB, accum, pipeline_sequence, cons_phase);
            cons_stage = 0;
            cons_phase ^= 1u;
          } else {
            if (cons_stage == 1) {
              consumer_step<1>(tiled_mma, tCrA, tCrB, accum, pipeline_sequence, cons_phase);
              cons_stage = 2;
            } else {
              consumer_step<2>(tiled_mma, tCrA, tCrB, accum, pipeline_sequence, cons_phase);
              cons_stage = 0;
              cons_phase ^= 1u;
            }
          }
          ++k;
        }

        // HOT STATIC-STAGE-UNROLLED CONSUMER LOOP (ZERO mul, ZERO % wrap, compile-time descriptors!)
        MUTLASS_PRAGMA_NO_UNROLL
        for (; k + Stages <= k_tile_count; k += Stages) {
          if constexpr (Stages == 2) {
            consumer_step<0>(tiled_mma, tCrA, tCrB, accum, pipeline_sequence, cons_phase);
            consumer_step<1>(tiled_mma, tCrA, tCrB, accum, pipeline_sequence, cons_phase);
          } else {
            consumer_step<0>(tiled_mma, tCrA, tCrB, accum, pipeline_sequence, cons_phase);
            consumer_step<1>(tiled_mma, tCrA, tCrB, accum, pipeline_sequence, cons_phase);
            consumer_step<2>(tiled_mma, tCrA, tCrB, accum, pipeline_sequence, cons_phase);
          }
          cons_phase ^= 1u;
        }

        // Tail K-tiles (< Stages)
        while (k < k_tile_count) {
          if constexpr (Stages == 2) {
            consumer_step<0>(tiled_mma, tCrA, tCrB, accum, pipeline_sequence, cons_phase);
            cons_stage = 1;
          } else {
            if (cons_stage == 0) {
              consumer_step<0>(tiled_mma, tCrA, tCrB, accum, pipeline_sequence, cons_phase);
              cons_stage = 1;
            } else {
              consumer_step<1>(tiled_mma, tCrA, tCrB, accum, pipeline_sequence, cons_phase);
              cons_stage = 2;
            }
          }
          ++k;
        }

        int cta_m0 = int(work_tile_info.M_idx) * TileM;
        int cta_n0 = int(work_tile_info.N_idx) * TileN;
        smem_v4_epilogue_bf16<InstM, InstN, TransposeOut, TileShape>(accum,
                                                                     tiled_mma,
                                                                     mma_tid,
                                                                     cta_m0,
                                                                     cta_n0,
                                                                     params.M,
                                                                     params.N,
                                                                     params.ptr_D,
                                                                     smem_ws,
                                                                     epi_bar_id,
                                                                     epi_phase);

        scheduler.advance_to_next_work();
      }
    }
  }
};

template <class Kernel>
__global__ __launch_bounds__(Kernel::MaxThreadsPerBlock, Kernel::MinBlocksPerMultiprocessor) void v4_gemm_kernel(
    __grid_constant__ typename Kernel::Params const params) {
  extern __shared__ __align__(256) char smem_buf[];
  Kernel                                op;
  op(params, smem_buf);
}

template <class Kernel>
int launch_v4_kernel(
    const void* A, const void* B, void* C, int M, int N, int K, int swizzle_size, int raster_opt, musaStream_t stream) {
  constexpr int smem_size = Kernel::SharedStorageSize;
  static bool   init_done = false;
  if (!init_done) {
    musaFuncSetAttribute(v4_gemm_kernel<Kernel>, musaFuncAttributePreferredSharedMemoryCarveout, 100);
    musaGetLastError();
    if constexpr (smem_size >= (48 << 10)) {
      musaFuncSetAttribute(v4_gemm_kernel<Kernel>, musaFuncAttributeMaxDynamicSharedMemorySize, smem_size);
      musaGetLastError();
    }
    init_done = true;
  }

  constexpr int TileM       = size<0>(typename Kernel::TileShape{});
  constexpr int TileN       = size<1>(typename Kernel::TileShape{});
  constexpr int MaxGrid     = 60 * int(Kernel::MinBlocksPerMultiprocessor);
  int           tiles_m     = (M + TileM - 1) / TileM;
  int           tiles_n     = (N + TileN - 1) / TileN;
  int           total_tiles = tiles_m * tiles_n;
  int           grid_x      = (total_tiles < MaxGrid) ? total_tiles : MaxGrid;

  struct CacheEntry {
    const void*             A = nullptr;
    const void*             B = nullptr;
    int                     M = 0, N = 0, K = 0, sw = 0, ras = 0;
    bool                    valid = false;
    typename Kernel::Params params{};
  };
  static constexpr int    kCacheSize = 16;
  thread_local CacheEntry cache[kCacheSize];
  thread_local int        next_slot = 0;

  int hit = -1;
  for (int i = 0; i < kCacheSize; ++i) {
    if (cache[i].valid && cache[i].A == A && cache[i].B == B && cache[i].M == M && cache[i].N == N && cache[i].K == K &&
        cache[i].sw == swizzle_size && cache[i].ras == raster_opt) {
      hit = i;
      break;
    }
  }
  if (hit < 0) {
    hit               = next_slot;
    next_slot         = (next_slot + 1) & (kCacheSize - 1);
    cache[hit].A      = A;
    cache[hit].B      = B;
    cache[hit].M      = M;
    cache[hit].N      = N;
    cache[hit].K      = K;
    cache[hit].sw     = swizzle_size;
    cache[hit].ras    = raster_opt;
    cache[hit].params = Kernel::make_params(A, B, C, M, N, K, swizzle_size, raster_opt, MaxGrid);
    cache[hit].valid  = true;
  } else {
    cache[hit].params.ptr_D = reinterpret_cast<uint16_t*>(C);
  }

  dim3 grid(grid_x, 1, 1);
  dim3 block(Kernel::MaxThreadsPerBlock, 1, 1);
  v4_gemm_kernel<Kernel><<<grid, block, smem_size, stream>>>(cache[hit].params);
  musaError_t err = musaGetLastError();
  return (err == musaSuccess) ? 0 : int(err);
}

}  // namespace mutlass_v4
