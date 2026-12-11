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

namespace mutlass_v2 {

using namespace mute;

MUTLASS_DEVICE uint16_t f32_to_bf16_bits(float x) {
  __mt_bfloat16 b = __float2bfloat16(x);
  uint16_t      u;
  memcpy(&u, &b, sizeof(u));
  return u;
}

MUTLASS_DEVICE void stcs_u128(void* dst, uint4 val) {
  typedef int v4i32 __attribute__((ext_vector_type(4)));
  v4i32       v;
  v[0] = static_cast<int>(val.x);
  v[1] = static_cast<int>(val.y);
  v[2] = static_cast<int>(val.z);
  v[3] = static_cast<int>(val.w);
  __musa_stcs_v4i32(v, reinterpret_cast<v4i32*>(dst));
}

MUTLASS_DEVICE void stcs_u16(void* dst, uint16_t val) {
  __musa_stcs_i16(val, reinterpret_cast<unsigned short*>(dst));
}

MUTLASS_DEVICE void stcs_f32(void* dst, float val) {
  __musa_stcs_float(val, reinterpret_cast<float*>(dst));
}

// Consolidated SMEM atom: Major::K uses TileMN when TileMN <= 320 (1 TME 2D load),
// and InstMN for 384 (where 384x64 exceeds single-atom box limit). Major::MN uses InstMN.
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
template <int InstM, int InstN, class TileShape, class TiledMma, class FrgTensorC>
MUTLASS_DEVICE void direct_stcs_epilogue_bf16(FrgTensorC const& accum,
                                              TiledMma const&   tiled_mma,
                                              int               mma_tid,
                                              int               cta_m0,
                                              int               cta_n0,
                                              int               M,
                                              int               N,
                                              uint16_t*         gD_base) {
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
      }
    }
  }
}

// Direct hoisted __stcs FP32 epilogue for Split-K scratch buffer
template <int InstM, int InstN, class TileShape, class TiledMma, class FrgTensorC>
MUTLASS_DEVICE void direct_stcs_epilogue_f32(FrgTensorC const& accum,
                                             TiledMma const&   tiled_mma,
                                             int               mma_tid,
                                             int               cta_m0,
                                             int               cta_n0,
                                             int               M,
                                             int               N,
                                             float*            gD_base) {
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
        float* row_ptr = gD_base + int64_t(gm) * N + atom_n0 + t_n8;
        if (n_interior) {
          MUTLASS_PRAGMA_UNROLL
          for (int in = 0; in < N_GROUPS; ++in) {
            int idx0 = 0 + 2 * in + 2 * N_GROUPS * im;
            int idx1 = 1 + 2 * in + 2 * N_GROUPS * im;
            stcs_f32(row_ptr + in * 16 + 0, accum(idx0, mm, nn));
            stcs_f32(row_ptr + in * 16 + 8, accum(idx1, mm, nn));
          }
        } else {
          MUTLASS_PRAGMA_UNROLL
          for (int in = 0; in < N_GROUPS; ++in) {
            int idx0 = 0 + 2 * in + 2 * N_GROUPS * im;
            int idx1 = 1 + 2 * in + 2 * N_GROUPS * im;
            int gn0  = atom_n0 + t_n8 + in * 16;
            if (gn0 < N) stcs_f32(row_ptr + in * 16 + 0, accum(idx0, mm, nn));
            if (gn0 + 8 < N) stcs_f32(row_ptr + in * 16 + 8, accum(idx1, mm, nn));
          }
        }
      }
    }
  }
}

// Fast vectorized Split-K reduction: FP32 [split_k, M*N] -> BF16 [M*N]
template <int SplitK>
__global__ void splitk_reduce_f32_to_bf16_kernel(const float* __restrict__ scratch,
                                                 uint16_t* __restrict__ out,
                                                 int64_t total_elems) {
  int64_t idx4 = (int64_t(blockIdx.x) * blockDim.x + threadIdx.x) * 4;
  if (idx4 + 3 < total_elems) {
    float4 acc = *reinterpret_cast<const float4*>(scratch + idx4);
    MUTLASS_PRAGMA_UNROLL
    for (int s = 1; s < SplitK; ++s) {
      float4 v = *reinterpret_cast<const float4*>(scratch + s * total_elems + idx4);
      acc.x += v.x;
      acc.y += v.y;
      acc.z += v.z;
      acc.w += v.w;
    }
    uint64_t packed = uint64_t(f32_to_bf16_bits(acc.x)) | (uint64_t(f32_to_bf16_bits(acc.y)) << 16) |
                      (uint64_t(f32_to_bf16_bits(acc.z)) << 32) | (uint64_t(f32_to_bf16_bits(acc.w)) << 48);
    __musa_stcs_i64(packed, reinterpret_cast<unsigned long long*>(out + idx4));
  } else {
    for (int64_t i = idx4; i < total_elems; ++i) {
      float acc = scratch[i];
      for (int s = 1; s < SplitK; ++s) acc += scratch[s * total_elems + i];
      stcs_u16(out + i, f32_to_bf16_bits(acc));
    }
  }
}

// =========================================================================
// V2 High-Throughput Warp-Specialized Persistent MUTLASS/MuTe BF16 GEMM
// Features:
//  - Consolidated 1-TME-load Major::K atoms
//  - ScaleOut::Zero prologue peeling (zero clear(accum))
//  - Optional 2-stage unrolled back-to-back SQMMA (Unroll2 = true for Stages >= 3)
//  - Configurable TME CacheHint (Inner/Outer)
//  - Optional Split-K (IsSplitK = true writes FP32 slices for wave-starved shapes)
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
          bool           Unroll2   = false,
          bool           IsSplitK  = false,
          TME::CacheHint HintA     = TME::CacheHint::CACHE_NORMAL,
          TME::CacheHint HintB     = TME::CacheHint::CACHE_NORMAL,
          int            MinBlocks = 1>
struct Mp31V2GemmWS {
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
    mute::array_aligned<ElementA, mute::cosize_v<SmemLayoutA>, 256> smem_A;
    mute::array_aligned<ElementB, mute::cosize_v<SmemLayoutB>, 256> smem_B;
  };

  static constexpr int      SharedStorageSize = static_cast<int>(sizeof(SharedStorage));
  static constexpr uint32_t TmeTransactionBytes =
      static_cast<uint32_t>(TileM * TileK * sizeof(ElementA) + TileN * TileK * sizeof(ElementB));

  using MainloopPipeline           = mutlass::Mp31PipelineTmeAsync<Stages>;
  using PipelineState              = mutlass::PipelineState<Stages>;
  using SequenceBarrier            = mutlass::OrderedSequenceBarrier<1, NumComputeWS>;
  static constexpr int NumBarriers = MainloopPipeline::NumBarriers + SequenceBarrier::NumBarriers;

  using TileScheduler       = mutlass::gemm::kernel::detail::PersistentTileScheduler;
  using TileSchedulerParams = typename TileScheduler::Params;

  using TME_A = decltype(make_tme_copy<HintA, HintA>(
      MP31_TME_LOAD{},
      make_tensor(static_cast<ElementA const*>(nullptr), repeat_like(StrideA{}, int32_t(0)), StrideA{}),
      take<0, 2>(SmemLayoutA{}),
      make_shape(Int<TileM>{}, Int<TileK>{})));
  using TME_B = decltype(make_tme_copy<HintB, HintB>(
      MP31_TME_LOAD{},
      make_tensor(static_cast<ElementB const*>(nullptr), repeat_like(StrideB{}, int32_t(0)), StrideB{}),
      take<0, 2>(SmemLayoutB{}),
      make_shape(Int<TileN>{}, Int<TileK>{})));

  struct Params {
    int                 M, N, K;
    int                 split_k;
    TME_A               tme_load_a;
    TME_B               tme_load_b;
    void*               ptr_D;  // uint16_t* if !IsSplitK, float* if IsSplitK
    TileSchedulerParams scheduler;
  };

  static Params make_params(const void* A,
                            const void* B,
                            void*       D,
                            int         M,
                            int         N,
                            int         K,
                            int         swizzle_size,
                            int         raster_opt,
                            int         split_k  = 1,
                            int         sm_count = 60) {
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
    TME_A  tme_a    = make_tme_copy<HintA, HintA>(
        MP31_TME_LOAD{}, tensor_a, take<0, 2>(SmemLayoutA{}), make_shape(Int<TileM>{}, Int<TileK>{}));
    TME_B tme_b = make_tme_copy<HintB, HintB>(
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
    return {M, N, K, split_k, tme_a, tme_b, D, sched_params};
  }

  MUTLASS_DEVICE void operator()(Params const& params, char* smem_buf) {
    using X        = Underscore;
    int thread_idx = int(threadIdx.x);
    int warp_idx   = mutlass::canonical_warp_idx();
    int ws_idx     = mutlass::canonical_warp_squad_idx();

    mutlass::arch::allocate_async_barriers(NumBarriers);

    SharedStorage& storage = *reinterpret_cast<SharedStorage*>(smem_buf);
    Tensor         sA      = make_tensor(make_smem_ptr(storage.smem_A.data()), SmemLayoutA{});
    Tensor         sB      = make_tensor(make_smem_ptr(storage.smem_B.data()), SmemLayoutB{});
    Tensor         mA      = params.tme_load_a.get_tme_tensor(make_shape(params.M, params.K, Int<1>{}));
    Tensor         mB      = params.tme_load_b.get_tme_tensor(make_shape(params.N, params.K, Int<1>{}));
    Tensor         gA_mkl  = local_tile(mA, TileShape{}, make_coord(_, _, _), Step<_1, X, _1>{});
    Tensor         gB_nkl  = local_tile(mB, TileShape{}, make_coord(_, _, _), Step<X, _1, _1>{});

    int total_k_tiles = size<3>(gA_mkl);
    int k_start       = 0;
    int k_end         = total_k_tiles;
    int split_id      = 0;
    if constexpr (IsSplitK) {
      split_id = int(blockIdx.z);
      k_start  = (total_k_tiles * split_id) / params.split_k;
      k_end    = (total_k_tiles * (split_id + 1)) / params.split_k;
      if (k_start >= k_end) return;
    }
    int k_tile_count = k_end - k_start;

    typename MainloopPipeline::Params pipe_params;
    pipe_params.transaction_bytes = TmeTransactionBytes;
    pipe_params.num_consumers     = NumTCEWarps;
    pipe_params.num_producers     = 1;
    MainloopPipeline pipeline_data(pipe_params, 0);

    typename SequenceBarrier::Params seq_params;
    seq_params.group_size = mutlass::NumWarpsPerWarpSquad;
    seq_params.group_id   = (ws_idx > 0) ? (ws_idx - 1) : 0;
    SequenceBarrier pipeline_sequence(seq_params, MainloopPipeline::NumBarriers);

    PipelineState smem_pipe_read;
    PipelineState smem_pipe_write = mutlass::make_producer_start_state<MainloopPipeline>();
    __syncthreads();

    TileScheduler scheduler{params.scheduler};
    auto          work_tile_info = scheduler.initial_work_tile_info();

    if (ws_idx == 0) {
      auto   cta_tme_a = params.tme_load_a.get_slice(0);
      auto   cta_tme_b = params.tme_load_b.get_slice(0);
      Tensor tAsA      = cta_tme_a.partition_D(sA);
      Tensor tBsB      = cta_tme_b.partition_D(sB);
      if (warp_idx == 0) {
        MUTLASS_PRAGMA_NO_UNROLL
        for (; work_tile_info.is_valid(); work_tile_info = scheduler.get_work_tile_info()) {
#if defined(__MUSA_ARCH__) && (__MUSA_ARCH__ >= 310)
          __musa_loop_transparent_outermost();
#endif
          Tensor gA      = gA_mkl(_, _, int(work_tile_info.M_idx), _, Int<0>{});
          Tensor gB      = gB_nkl(_, _, int(work_tile_info.N_idx), _, Int<0>{});
          Tensor tAgA    = cta_tme_a.partition_S(gA);
          Tensor tBgB    = cta_tme_b.partition_S(gB);
          int    k_off_t = 0;
          if constexpr (!IsSplitK) {
            k_off_t = (int(blockIdx.x) * 7) % k_tile_count;
          }
          MUTLASS_PRAGMA_NO_UNROLL
          for (int k = k_start; k < k_end; ++k) {
            int kr = k + k_off_t;
            if (kr >= k_end) kr -= k_tile_count;
            pipeline_data.producer_acquire(smem_pipe_write);
            uint32_t bar_id = pipeline_data.producer_get_barrier_id(smem_pipe_write);
            int      stage  = smem_pipe_write.index();
            copy(params.tme_load_a.with(bar_id), tAgA(_, _, _, kr), tAsA(_, _, _, stage));
            copy(params.tme_load_b.with(bar_id), tBgB(_, _, _, kr), tBsB(_, _, _, stage));
            ++smem_pipe_write;
          }
          if constexpr (IsSplitK) {
            // In Split-K mode, gridDim.x covers persistent tiles per split_id
            scheduler.advance_to_next_work();
          } else {
            scheduler.advance_to_next_work();
          }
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

      MUTLASS_PRAGMA_NO_UNROLL
      for (; work_tile_info.is_valid(); work_tile_info = scheduler.get_work_tile_info()) {
#if defined(__MUSA_ARCH__) && (__MUSA_ARCH__ >= 310)
        __musa_loop_transparent_outermost();
#endif
        Tensor accum = partition_fragment_C(tiled_mma, take<0, 2>(TileShape{}));

        // Prologue K=0 with ScaleOut::Zero (ZERO clear(accum) overhead!)
        int rem = k_tile_count;
        {
          pipeline_data.consumer_wait(smem_pipe_read);
          pipeline_sequence.wait();
          int st0               = smem_pipe_read.index();
          tiled_mma.accumulate_ = mute::MP31::SQMMA::ScaleOut::Zero;
          MUTLASS_PRAGMA_UNROLL
          for (int k_block = 0; k_block < size<2>(tCrA); ++k_block) {
            mute::gemm(tiled_mma, tCrA(_, _, k_block, st0), tCrB(_, _, k_block, st0), accum);
            tiled_mma.accumulate_ = mute::MP31::SQMMA::ScaleOut::One;
          }
          pipeline_sequence.arrive();
          warpsquad_wait();
          pipeline_data.consumer_release(smem_pipe_read);
          ++smem_pipe_read;
          --rem;
        }
        tiled_mma.accumulate_ = mute::MP31::SQMMA::ScaleOut::One;

        if constexpr (Unroll2 && Stages >= 3) {
          // 2-stage unrolled back-to-back SQMMA (halves warpsquad_wait bubbles!)
          MUTLASS_PRAGMA_NO_UNROLL
          for (; rem >= 2; rem -= 2) {
            PipelineState s0 = smem_pipe_read;
            pipeline_data.consumer_wait(s0);
            pipeline_sequence.wait();
            MUTLASS_PRAGMA_UNROLL
            for (int k_block = 0; k_block < size<2>(tCrA); ++k_block) {
              mute::gemm(tiled_mma, tCrA(_, _, k_block, s0.index()), tCrB(_, _, k_block, s0.index()), accum);
            }
            pipeline_sequence.arrive();

            ++smem_pipe_read;
            PipelineState s1 = smem_pipe_read;
            pipeline_data.consumer_wait(s1);
            pipeline_sequence.wait();
            MUTLASS_PRAGMA_UNROLL
            for (int k_block = 0; k_block < size<2>(tCrA); ++k_block) {
              mute::gemm(tiled_mma, tCrA(_, _, k_block, s1.index()), tCrB(_, _, k_block, s1.index()), accum);
            }
            pipeline_sequence.arrive();

            warpsquad_wait();
            pipeline_data.consumer_release(s0);
            pipeline_data.consumer_release(s1);
            ++smem_pipe_read;
          }
        }

        MUTLASS_PRAGMA_NO_UNROLL
        for (; rem > 0; --rem) {
          pipeline_data.consumer_wait(smem_pipe_read);
          pipeline_sequence.wait();
          int st = smem_pipe_read.index();
          MUTLASS_PRAGMA_UNROLL
          for (int k_block = 0; k_block < size<2>(tCrA); ++k_block) {
            mute::gemm(tiled_mma, tCrA(_, _, k_block, st), tCrB(_, _, k_block, st), accum);
          }
          pipeline_sequence.arrive();
          warpsquad_wait();
          pipeline_data.consumer_release(smem_pipe_read);
          ++smem_pipe_read;
        }

        int cta_m0 = int(work_tile_info.M_idx) * TileM;
        int cta_n0 = int(work_tile_info.N_idx) * TileN;

        if constexpr (IsSplitK) {
          float* dst_slice = reinterpret_cast<float*>(params.ptr_D) + int64_t(split_id) * int64_t(params.M) * params.N;
          direct_stcs_epilogue_f32<InstM, InstN, TileShape>(
              accum, tiled_mma, mma_tid, cta_m0, cta_n0, params.M, params.N, dst_slice);
        } else {
          direct_stcs_epilogue_bf16<InstM, InstN, TileShape>(
              accum, tiled_mma, mma_tid, cta_m0, cta_n0, params.M, params.N, reinterpret_cast<uint16_t*>(params.ptr_D));
        }

        scheduler.advance_to_next_work();
      }
    }
  }
};

template <class Kernel>
__global__ __launch_bounds__(Kernel::MaxThreadsPerBlock, Kernel::MinBlocksPerMultiprocessor) void v2_gemm_kernel(
    __grid_constant__ typename Kernel::Params const params) {
  extern __shared__ __align__(256) char smem_buf[];
  Kernel                                op;
  op(params, smem_buf);
}

inline float* get_splitk_scratch(size_t bytes) {
  static float* buf = nullptr;
  static size_t cap = 0;
  if (bytes > cap) {
    if (buf) musaFree(buf);
    if (musaMalloc(&buf, bytes) != musaSuccess) {
      buf = nullptr;
      cap = 0;
      return nullptr;
    }
    cap = bytes;
  }
  return buf;
}

template <class Kernel>
int launch_v2_kernel(
    const void* A, const void* B, void* C, int M, int N, int K, int swizzle_size, int raster_opt, musaStream_t stream) {
  constexpr int smem_size = Kernel::SharedStorageSize;
  static bool   init_done = false;
  if (!init_done) {
    musaFuncSetAttribute(v2_gemm_kernel<Kernel>, musaFuncAttributePreferredSharedMemoryCarveout, 100);
    musaGetLastError();
    if constexpr (smem_size >= (48 << 10)) {
      musaFuncSetAttribute(v2_gemm_kernel<Kernel>, musaFuncAttributeMaxDynamicSharedMemorySize, smem_size);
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
    cache[hit].params = Kernel::make_params(A, B, C, M, N, K, swizzle_size, raster_opt, 1, MaxGrid);
    cache[hit].valid  = true;
  } else {
    cache[hit].params.ptr_D = reinterpret_cast<uint16_t*>(C);
  }

  dim3 grid(grid_x, 1, 1);
  dim3 block(Kernel::MaxThreadsPerBlock, 1, 1);
  v2_gemm_kernel<Kernel><<<grid, block, smem_size, stream>>>(cache[hit].params);
  musaError_t err = musaGetLastError();
  return (err == musaSuccess) ? 0 : int(err);
}

template <class Kernel, int SplitK>
int launch_v2_splitk(
    const void* A, const void* B, void* C, int M, int N, int K, int swizzle_size, int raster_opt, musaStream_t stream) {
  constexpr int smem_size = Kernel::SharedStorageSize;
  static bool   init_done = false;
  if (!init_done) {
    musaFuncSetAttribute(v2_gemm_kernel<Kernel>, musaFuncAttributePreferredSharedMemoryCarveout, 100);
    musaGetLastError();
    if constexpr (smem_size >= (48 << 10)) {
      musaFuncSetAttribute(v2_gemm_kernel<Kernel>, musaFuncAttributeMaxDynamicSharedMemorySize, smem_size);
      musaGetLastError();
    }
    init_done = true;
  }

  int64_t mn      = int64_t(M) * N;
  float*  scratch = get_splitk_scratch(size_t(SplitK) * size_t(mn) * sizeof(float));
  if (!scratch) return -3;

  constexpr int TileM       = size<0>(typename Kernel::TileShape{});
  constexpr int TileN       = size<1>(typename Kernel::TileShape{});
  int           tiles_m     = (M + TileM - 1) / TileM;
  int           tiles_n     = (N + TileN - 1) / TileN;
  int           total_tiles = tiles_m * tiles_n;
  int           max_gx      = (60 + SplitK - 1) / SplitK;
  int           grid_x      = (total_tiles <= 60) ? total_tiles : max_gx;

  auto params = Kernel::make_params(A, B, scratch, M, N, K, swizzle_size, raster_opt, SplitK, grid_x);
  dim3 grid(grid_x, 1, SplitK);
  dim3 block(Kernel::MaxThreadsPerBlock, 1, 1);
  v2_gemm_kernel<Kernel><<<grid, block, smem_size, stream>>>(params);

  int red_threads = 256;
  int red_blocks  = int((mn / 4 + red_threads - 1) / red_threads);
  if (red_blocks < 1) red_blocks = 1;
  splitk_reduce_f32_to_bf16_kernel<SplitK>
      <<<red_blocks, red_threads, 0, stream>>>(scratch, reinterpret_cast<uint16_t*>(C), mn);

  musaError_t err = musaGetLastError();
  return (err == musaSuccess) ? 0 : int(err);
}

}  // namespace mutlass_v2
