#pragma once

#include <musa_burst.h>
#include <musa_fp8.h>
#include <musa_runtime.h>
#include <mutlass/mutlass.h>
#include <mutlass/numeric_types.h>

#include <cstdint>
#include <mute/arch/copy_mp31_tme.hpp>
#include <mute/tensor.hpp>
#include <mutlass/arch/barrier.hpp>
#include <mutlass/gemm/collective/collective_builder.hpp>
#include <type_traits>

#include "mate/attention/fmha/pipeline_ws.hpp"
#include "mate/common/mma_mp31_sqmma.hpp"
#include "mate/gemm/deep_gemm/scaling_accumulation.hpp"
#include "mate/mega_moe/mp31_activation.hpp"
#include "mate/mega_moe/utils.hpp"

namespace mate::deep_gemm {

template <uint32_t kHidden_,
          uint32_t kIntermediateHidden_,
          bool     kHasClamp_,
          uint32_t kMaxExperts_ = 1024,
          uint32_t kStages_     = 2,
          uint32_t kGroupM_     = 4>
struct Mp31RaggedMoeW13SwigluFp8Traits {
  static constexpr uint32_t kHidden             = kHidden_;
  static constexpr uint32_t kIntermediateHidden = kIntermediateHidden_;
  static constexpr bool     kHasClamp           = kHasClamp_;
  static constexpr uint32_t kMaxExperts         = kMaxExperts_;
  static constexpr uint32_t kStages             = kStages_;
  static constexpr uint32_t kGroupM             = kGroupM_;

  static constexpr uint32_t kBlockM       = 128;
  static constexpr uint32_t kBlockN       = 256;
  static constexpr uint32_t kBlockK       = 128;
  static constexpr uint32_t kHalfM        = kBlockM / 2;
  static constexpr uint32_t kScanWarps    = 16;
  static constexpr uint32_t kFp8RowStride = 80;   // 64B payload + 16B bank-conflict-free padding
  static constexpr uint32_t kNumThreads   = 640;  // 1 TME producer squad + 4 SQMMA consumer squads

  static_assert(kHidden >= kBlockK && kHidden % kBlockK == 0, "kHidden must be a positive multiple of 128");
  static_assert(kIntermediateHidden >= 128 && kIntermediateHidden % 128 == 0,
                "kIntermediateHidden must be a positive multiple of 128");
  static_assert(kMaxExperts >= kScanWarps * 32 && kMaxExperts % (kScanWarps * 32) == 0,
                "kMaxExperts must be a positive multiple of 512");
  static_assert(kStages >= 2, "kStages must be at least 2");
  static_assert(kGroupM >= 1, "kGroupM must be positive");

  static constexpr uint32_t kNumKBlocks     = kHidden / kBlockK;
  static constexpr uint32_t kNumNBlocks     = kIntermediateHidden / 128;
  static constexpr uint32_t kFullNTiles     = (2 * kIntermediateHidden) / 128;
  static constexpr uint32_t kTilesPerMGroup = kGroupM * kNumNBlocks;

  using ElementA   = mutlass::float_e4m3_t;
  using ElementB   = mutlass::float_e4m3_t;
  using ElementAcc = float;
  using TileShape  = mute::Shape<mute::Int<kBlockM>, mute::Int<kBlockN>, mute::Int<kBlockK>>;

  using SqmmaOp = decltype(mute::MP31::SQMMA::ss_op_selector<ElementA,
                                                             ElementB,
                                                             ElementAcc,
                                                             TileShape,
                                                             mute::TCE::Major::K,
                                                             mute::TCE::Major::K,
                                                             mute::Int<64>,
                                                             mute::Int<128>>());
  using AtomLayout =
      mute::Layout<mute::Shape<mute::_2, mute::_2, mute::_1>, mute::Stride<mute::_2, mute::_1, mute::_0>>;
  using TiledMma = decltype(mute::make_tiled_mma(SqmmaOp{}, AtomLayout{}));

  using SmemLayoutAtomA = decltype(mutlass::gemm::collective::detail::
                                       ss_smem_selector_A<mute::TCE::Major::K, ElementA, SqmmaOp, TileShape>());
  using SmemLayoutAtomB = decltype(mutlass::gemm::collective::detail::
                                       ss_smem_selector_B<mute::TCE::Major::K, ElementB, SqmmaOp, TileShape>());
  using SmemLayoutA     = decltype(mute::tile_to_shape(
      SmemLayoutAtomA{}, mute::make_shape(mute::Int<kBlockM>{}, mute::Int<kBlockK>{}, mute::Int<kStages>{})));
  using SmemLayoutB     = decltype(mute::tile_to_shape(
      SmemLayoutAtomB{}, mute::make_shape(mute::Int<kBlockN>{}, mute::Int<kBlockK>{}, mute::Int<kStages>{})));

  struct SharedStorage {
    mute::array_aligned<ElementA, mute::cosize_v<SmemLayoutA>, 256> smem_a;
    mute::array_aligned<ElementB, mute::cosize_v<SmemLayoutB>, 256> smem_b;
    alignas(16) uint8_t smem_fp8[4][kHalfM][kFp8RowStride];
    float    smem_amax[2][2][kBlockM];
    float    smem_scale_inv[2][kBlockM];
    uint32_t expert_row_cum[kMaxExperts + 1];
    uint32_t expert_tile_cum[kMaxExperts + 1];
    uint32_t warp_row_sum[kScanWarps];
    uint32_t warp_tile_sum[kScanWarps];
  };

  static constexpr int kSharedStorageBytes = static_cast<int>((sizeof(SharedStorage) + 255u) & ~size_t(255u));
  static_assert(kSharedStorageBytes <= 196608, "SharedStorage exceeds 192 KB MP31 dynamic shared memory limit");
};

template <typename Traits>
__global__ __launch_bounds__(Traits::kNumThreads,
                             1) void mp31_ragged_moe_w13_swiglu_fp8_kernel(const MUtensorDescriptor desc_a,
                                                                           const MUtensorDescriptor desc_b,
                                                                           const float* __restrict__ ptr_sfa,
                                                                           const float* __restrict__ ptr_sfb,
                                                                           const int32_t* __restrict__ ptr_counts,
                                                                           uint8_t* __restrict__ ptr_out_fp8,
                                                                           float* __restrict__ ptr_out_scale,
                                                                           uint32_t total_m,
                                                                           uint32_t num_experts,
                                                                           float    swiglu_alpha,
                                                                           float    swiglu_beta,
                                                                           float    swiglu_limit) {
  using namespace mute;

  constexpr uint32_t kIntermediateHidden = Traits::kIntermediateHidden;
  constexpr bool     kHasClamp           = Traits::kHasClamp;
  constexpr uint32_t kMaxExperts         = Traits::kMaxExperts;
  constexpr uint32_t kStages             = Traits::kStages;
  constexpr uint32_t kGroupM             = Traits::kGroupM;

  constexpr uint32_t kBlockM             = Traits::kBlockM;
  constexpr uint32_t kBlockN             = Traits::kBlockN;
  constexpr uint32_t kBlockK             = Traits::kBlockK;
  constexpr uint32_t kHalfM              = Traits::kHalfM;
  constexpr uint32_t kScanWarps          = Traits::kScanWarps;
  constexpr uint32_t kExpertsPerScanWarp = kMaxExperts / kScanWarps;
  constexpr uint32_t kNumKBlocks         = Traits::kNumKBlocks;
  constexpr uint32_t kNumNBlocks         = Traits::kNumNBlocks;
  constexpr uint32_t kFullNTiles         = Traits::kFullNTiles;
  constexpr uint32_t kTilesPerMGroup     = Traits::kTilesPerMGroup;
  constexpr int      kRowGroups          = 4;

  using ElementAcc    = typename Traits::ElementAcc;
  using TileShape     = typename Traits::TileShape;
  using TiledMma      = typename Traits::TiledMma;
  using SmemLayoutA   = typename Traits::SmemLayoutA;
  using SmemLayoutB   = typename Traits::SmemLayoutB;
  using SharedStorage = typename Traits::SharedStorage;

  using PipelineAB      = mutlass::Mp31PipelineTmeAsyncWarpSpecialized<kStages, 2>;
  using PipelineABState = typename PipelineAB::PipelineState;
  using PipelineSeq     = mutlass::OrderedSequenceBarrier<1, 4>;
  using AsyncBar        = mutlass::arch::AsyncBarrier;

  struct MUTE_ALIGNAS(1) BarrierStorage {
    uint8_t PipelineAB[PipelineAB::NumBarriers];
    uint8_t PipelineSeq[PipelineSeq::NumBarriers];
    uint8_t EpiTop[2];
    uint8_t EpiBot[2];
  };

  extern __shared__ __align__(256) uint8_t smem_raw[];
  SharedStorage&                           shared = *reinterpret_cast<SharedStorage*>(smem_raw);
  mutlass::arch::allocate_async_barriers(sizeof(BarrierStorage) + AsyncBar::ReservedAsyncBarrierCount);
  auto* bar_storage = reinterpret_cast<BarrierStorage*>(0);

  typename PipelineAB::Params pipe_params;
  pipe_params.transaction_bytes = kBlockM * kBlockK + kBlockN * kBlockK;
  pipe_params.num_consumers     = 16;
  pipe_params.num_producers     = 1;
  PipelineAB pipeline(pipe_params, reinterpret_cast<uint64_t>(&bar_storage->PipelineAB));

  const uint32_t tid               = threadIdx.x;
  const uint32_t warp_idx          = tid / 32;
  const uint32_t lane_idx          = tid % 32;
  const uint32_t squad             = tid / 128;
  const bool     is_producer_squad = (squad == 0);
  const bool     is_consumer_squad = (squad >= 1 && squad <= 4);

  typename PipelineSeq::Params seq_params{};
  seq_params.group_size = 4;
  seq_params.group_id   = is_consumer_squad ? (squad - 1) : 0;
  PipelineSeq pipeline_seq(seq_params, static_cast<uint32_t>(reinterpret_cast<uint64_t>(&bar_storage->PipelineSeq)));

  const uint32_t epi_top_base =
      static_cast<uint32_t>(reinterpret_cast<uint64_t>(&bar_storage->EpiTop)) + AsyncBar::ReservedAsyncBarrierCount;
  const uint32_t epi_bot_base =
      static_cast<uint32_t>(reinterpret_cast<uint64_t>(&bar_storage->EpiBot)) + AsyncBar::ReservedAsyncBarrierCount;

  if (tid == 0) {
    AsyncBar::init(epi_top_base + 0, 8, 0);
    AsyncBar::init(epi_top_base + 1, 8, 0);
    AsyncBar::init(epi_bot_base + 0, 8, 0);
    AsyncBar::init(epi_bot_base + 1, 8, 0);
    shared.expert_row_cum[0]  = 0;
    shared.expert_tile_cum[0] = 0;
  }

  // Parallel prefix scan of per-expert token counts and 128-row M-tile counts.
  if (warp_idx < kScanWarps) {
    const uint32_t base_e    = warp_idx * kExpertsPerScanWarp;
    uint32_t       running_r = 0;
    uint32_t       running_t = 0;
#pragma unroll
    for (uint32_t chunk = 0; chunk < kExpertsPerScanWarp; chunk += 32) {
      const uint32_t e      = base_e + chunk + lane_idx;
      const uint32_t c      = (e < num_experts) ? static_cast<uint32_t>(max(0, __ldg(ptr_counts + e))) : 0u;
      const uint32_t t      = (c + kBlockM - 1) / kBlockM;
      uint32_t       r_scan = c;
      uint32_t       t_scan = t;
#pragma unroll
      for (int offset = 1; offset < 32; offset <<= 1) {
        const uint32_t nr = __shfl_up_sync(0xffffffffu, r_scan, offset);
        const uint32_t nt = __shfl_up_sync(0xffffffffu, t_scan, offset);
        if (lane_idx >= static_cast<uint32_t>(offset)) {
          r_scan += nr;
          t_scan += nt;
        }
      }
      r_scan += running_r;
      t_scan += running_t;
      shared.expert_row_cum[e + 1]  = r_scan;
      shared.expert_tile_cum[e + 1] = t_scan;
      running_r                     = __shfl_sync(0xffffffffu, r_scan, 31);
      running_t                     = __shfl_sync(0xffffffffu, t_scan, 31);
    }
    if (lane_idx == 31) {
      shared.warp_row_sum[warp_idx]  = running_r;
      shared.warp_tile_sum[warp_idx] = running_t;
    }
  }
  __syncthreads();
  if (warp_idx == 0) {
    uint32_t       wr      = (lane_idx < kScanWarps) ? shared.warp_row_sum[lane_idx] : 0u;
    uint32_t       wt      = (lane_idx < kScanWarps) ? shared.warp_tile_sum[lane_idx] : 0u;
    const uint32_t orig_wr = wr;
    const uint32_t orig_wt = wt;
#pragma unroll
    for (int offset = 1; offset < static_cast<int>(kScanWarps); offset <<= 1) {
      const uint32_t nr = __shfl_up_sync(0xffffffffu, wr, offset);
      const uint32_t nt = __shfl_up_sync(0xffffffffu, wt, offset);
      if (lane_idx >= static_cast<uint32_t>(offset)) {
        wr += nr;
        wt += nt;
      }
    }
    if (lane_idx < kScanWarps) {
      shared.warp_row_sum[lane_idx]  = wr - orig_wr;
      shared.warp_tile_sum[lane_idx] = wt - orig_wt;
    }
  }
  __syncthreads();
  if (warp_idx < kScanWarps) {
    const uint32_t base_e = warp_idx * kExpertsPerScanWarp;
    const uint32_t add_r  = shared.warp_row_sum[warp_idx];
    const uint32_t add_t  = shared.warp_tile_sum[warp_idx];
#pragma unroll
    for (uint32_t chunk = 0; chunk < kExpertsPerScanWarp; chunk += 32) {
      shared.expert_row_cum[base_e + chunk + lane_idx + 1] += add_r;
      shared.expert_tile_cum[base_e + chunk + lane_idx + 1] += add_t;
    }
  }
  __syncthreads();

  const uint32_t total_m_tiles = shared.expert_tile_cum[num_experts];
  if (total_m_tiles == 0) {
    return;
  }
  const uint32_t total_tiles = total_m_tiles * kNumNBlocks;

  auto decode_tile_warp = [&](uint32_t  tile_id,
                              uint32_t& base_expert,
                              uint32_t& expert_idx,
                              uint32_t& row_start,
                              uint32_t& valid_m,
                              uint32_t& n_block) {
    uint32_t e_idx   = 0;
    uint32_t r_start = 0;
    uint32_t v_m     = 0;
    uint32_t nb      = 0;
    if (lane_idx == 0) {
      const uint32_t mgroup  = tile_id / kTilesPerMGroup;
      const uint32_t rem     = tile_id - mgroup * kTilesPerMGroup;
      const uint32_t first_m = mgroup * kGroupM;
      const uint32_t avail_m = total_m_tiles - first_m;
      uint32_t       m_tile_global;
      if (avail_m >= kGroupM) {
        m_tile_global = first_m + (rem % kGroupM);
        nb            = rem / kGroupM;
      } else {
        m_tile_global = first_m + (rem % avail_m);
        nb            = rem / avail_m;
      }
      while (base_expert + 1 < num_experts && shared.expert_tile_cum[base_expert + 1] <= first_m) {
        ++base_expert;
      }
      uint32_t e = base_expert;
      while (e + 1 < num_experts && shared.expert_tile_cum[e + 1] <= m_tile_global) {
        ++e;
      }
      e_idx                       = e;
      const uint32_t local_m_tile = m_tile_global - shared.expert_tile_cum[e];
      const uint32_t e_off        = shared.expert_row_cum[e];
      const uint32_t e_cnt        = shared.expert_row_cum[e + 1] - e_off;
      const uint32_t consumed     = local_m_tile * kBlockM;
      r_start                     = e_off + consumed;
      const uint32_t rem_expert   = e_cnt - consumed;
      const uint32_t rem_total    = (r_start < total_m) ? (total_m - r_start) : 0u;
      v_m                         = min(kBlockM, min(rem_expert, rem_total));
    }
    expert_idx = __shfl_sync(0xffffffffu, e_idx, 0);
    row_start  = __shfl_sync(0xffffffffu, r_start, 0);
    valid_m    = __shfl_sync(0xffffffffu, v_m, 0);
    n_block    = __shfl_sync(0xffffffffu, nb, 0);
  };

  auto            sA         = make_tensor(make_smem_ptr(shared.smem_a.data()), SmemLayoutA{});
  auto            sB         = make_tensor(make_smem_ptr(shared.smem_b.data()), SmemLayoutB{});
  PipelineABState pipe_write = mutlass::make_producer_start_state_warpspecialized<PipelineAB>();
  PipelineABState pipe_read;

  using TmeLoadA = mute::MP31_TME_LOAD_3D<mute::TME::SmemSwizzleGranularity::B16,
                                          mute::TME::SmemSwizzleStride::B256,
                                          mute::TME::SmemSwizzleLine::B256,
                                          mute::TME::CacheHint::CACHE_NORMAL,
                                          mute::TME::CacheHint::CACHE_NORMAL,
                                          mute::PrefetchSize::B128>;
  using TmeLoadB = mute::MP31_TME_LOAD_3D<mute::TME::SmemSwizzleGranularity::B16,
                                          mute::TME::SmemSwizzleStride::B256,
                                          mute::TME::SmemSwizzleLine::B256,
                                          mute::TME::CacheHint::CACHE_NORMAL,
                                          mute::TME::CacheHint::CACHE_NORMAL,
                                          mute::PrefetchSize::B128>;

  if (is_producer_squad) {
    if (warp_idx == 0) {
      uint32_t base_expert = 0;
      for (uint32_t tile_id = blockIdx.x; tile_id < total_tiles; tile_id += gridDim.x) {
#if defined(__MUSA_ARCH__) && (__MUSA_ARCH__ >= 310)
        __musa_loop_transparent_outermost();
#endif
        uint32_t expert_idx, row_start, valid_m, n_block;
        decode_tile_warp(tile_id, base_expert, expert_idx, row_start, valid_m, n_block);
        // Pair [gate_0..63, up_0..63, gate_64..127, up_64..127] directly from
        // [E, 2 * I, K] weights so each consumer thread holds its own (gate, up) columns.
        const int32_t gate_n0 = static_cast<int32_t>(n_block * 128);
        const int32_t up_n0   = static_cast<int32_t>(kIntermediateHidden + n_block * 128);
        MUTLASS_PRAGMA_NO_UNROLL
        for (uint32_t kb = 0; kb < kNumKBlocks; ++kb) {
          const int stage = static_cast<int>(pipe_write.index());
          pipeline.producer_acquire(pipe_write);
          const uint32_t bar_id = pipeline.producer_get_barrier_id(pipe_write);
          uint8_t*       sA_ptr = reinterpret_cast<uint8_t*>(raw_pointer_cast(sA(_, _, stage).data()));
          uint8_t*       sB_ptr = reinterpret_cast<uint8_t*>(raw_pointer_cast(sB(_, _, stage).data()));
          TmeLoadA::copy(&desc_a,
                         bar_id,
                         sA_ptr,
                         static_cast<int32_t>(kb * kBlockK),
                         static_cast<int32_t>(row_start),
                         0,
                         static_cast<int32_t>(kBlockK),
                         static_cast<int32_t>(kBlockM),
                         1);
          TmeLoadB::copy(&desc_b,
                         bar_id,
                         sB_ptr + 0 * 64 * kBlockK,
                         static_cast<int32_t>(kb * kBlockK),
                         gate_n0,
                         static_cast<int32_t>(expert_idx),
                         static_cast<int32_t>(kBlockK),
                         64,
                         1);
          TmeLoadB::copy(&desc_b,
                         bar_id,
                         sB_ptr + 1 * 64 * kBlockK,
                         static_cast<int32_t>(kb * kBlockK),
                         up_n0,
                         static_cast<int32_t>(expert_idx),
                         static_cast<int32_t>(kBlockK),
                         64,
                         1);
          TmeLoadB::copy(&desc_b,
                         bar_id,
                         sB_ptr + 2 * 64 * kBlockK,
                         static_cast<int32_t>(kb * kBlockK),
                         gate_n0 + 64,
                         static_cast<int32_t>(expert_idx),
                         static_cast<int32_t>(kBlockK),
                         64,
                         1);
          TmeLoadB::copy(&desc_b,
                         bar_id,
                         sB_ptr + 3 * 64 * kBlockK,
                         static_cast<int32_t>(kb * kBlockK),
                         up_n0 + 64,
                         static_cast<int32_t>(expert_idx),
                         static_cast<int32_t>(kBlockK),
                         64,
                         1);
          ++pipe_write;
        }
      }
    }
  } else if (is_consumer_squad) {
    const uint32_t consumer_tid  = tid - 128;
    const uint32_t mma_squad     = squad - 1;
    const uint32_t squad_tid     = consumer_tid & 127u;
    const uint32_t pair_base     = mma_squad & 2u;
    const uint32_t col_half      = mma_squad & 1u;
    const uint32_t row_quad_base = (pair_base != 0u) ? kHalfM : 0u;
    const uint32_t t_row         = squad_tid >> 3;
    const uint32_t t_col         = squad_tid & 7u;
    const uint32_t epi_bar_base  = (pair_base != 0u) ? epi_bot_base : epi_top_base;
    uint32_t       epi_bar_call  = 0;
    auto           epi_sync      = [&]() {
      const uint32_t b  = epi_bar_base + (epi_bar_call & 1u);
      const unsigned ph = AsyncBar::arrive<true>(b);
      AsyncBar::wait(b, ph);
      ++epi_bar_call;
    };

    const auto desc_sfa = make_robust_desc(ptr_sfa, static_cast<size_t>(total_m) * kNumKBlocks);
    const auto desc_sfb = make_robust_desc(ptr_sfb, static_cast<size_t>(num_experts) * kFullNTiles * kNumKBlocks);
    using ScaleCopyAtom = Copy_Atom<MP31_ROBUST_LOAD<float>, float>;
    auto scale_copy_a   = ScaleCopyAtom{}.with(desc_sfa);
    auto scale_copy_b   = ScaleCopyAtom{}.with(desc_sfb);

    using ScaleAViewAsCLayout = Layout<Shape<Shape<_1, Int<kBlockM>>, Int<kBlockN>>, Stride<Stride<_0, _1>, _0>>;
    using ScaleBViewAsCLayout =
        Layout<Shape<Int<kBlockM>, Shape<Int<64>, Int<2>, Int<2>>>, Stride<_0, Stride<_0, _1, _0>>>;

    uint32_t base_expert = 0;
    uint32_t tile_step   = 0;
    for (uint32_t tile_id = blockIdx.x; tile_id < total_tiles; tile_id += gridDim.x, ++tile_step) {
#if defined(__MUSA_ARCH__) && (__MUSA_ARCH__ >= 310)
      __musa_loop_transparent_outermost();
#endif
      uint32_t expert_idx, row_start, valid_m, n_block;
      decode_tile_warp(tile_id, base_expert, expert_idx, row_start, valid_m, n_block);

      TiledMma tiled_mma;
      auto     rAcc = partition_fragment_C(tiled_mma, take<0, 2>(TileShape{}));
      fill(rAcc, ElementAcc(0));

      // Keep mainloop fragments in an inner block scope so their registers are
      // dead before the SFU SwiGLU and FP8 quantization epilogue.
      {
        auto thr_mma = tiled_mma.get_thread_slice(static_cast<int>(consumer_tid));
        auto tCsA    = thr_mma.partition_A(sA);
        auto tCsB    = thr_mma.partition_B(sB);
        auto tCrA    = thr_mma.make_fragment_A(tCsA);
        auto tCrB    = thr_mma.make_fragment_B(tCsB);
        auto gScaleA = make_tensor(make_gmem_ptr(ptr_sfa + static_cast<size_t>(row_start) * kNumKBlocks),
                                   make_shape(Int<kBlockM>{}, Int<kNumKBlocks>{}),
                                   make_stride(Int<kNumKBlocks>{}, _1{}));
        auto gScaleB = make_tensor(
            make_gmem_ptr(ptr_sfb + (static_cast<size_t>(expert_idx) * kFullNTiles + n_block) * kNumKBlocks),
            make_shape(Int<2>{}, Int<kNumKBlocks>{}),
            make_stride(Int<kNumNBlocks * kNumKBlocks>{}, _1{}));
        auto tCgScaleA0 = thr_mma.partition_C(gScaleA(_, 0).compose(ScaleAViewAsCLayout{}));
        auto tCgScaleB0 = thr_mma.partition_C(gScaleB(_, 0).compose(ScaleBViewAsCLayout{}));
        auto tCrScaleA  = make_tensor_like<float>(tCgScaleA0);
        auto tCrScaleB  = make_tensor_like<float>(tCgScaleB0);

        using DualAccum             = ::mate::deep_gemm::ScalingAccumulation<typename decltype(rAcc)::engine_type,
                                                                             typename decltype(rAcc)::layout_type>;
        const uint32_t mma_per_iter = static_cast<uint32_t>(size<2>(tCrA));
        DualAccum      accumulation(rAcc, mma_per_iter, mma_per_iter);
        tiled_mma.accumulate_ = MP31::SQMMA::ScaleOut::Zero;
        MUTLASS_PRAGMA_NO_UNROLL
        for (uint32_t kb = 0; kb < kNumKBlocks; ++kb) {
          if (accumulation.prepare_if_needed()) {
            tiled_mma.accumulate_ = MP31::SQMMA::ScaleOut::Zero;
          }
          auto tCgScaleA = thr_mma.partition_C(gScaleA(_, kb).compose(ScaleAViewAsCLayout{}));
          auto tCgScaleB = thr_mma.partition_C(gScaleB(_, kb).compose(ScaleBViewAsCLayout{}));
          copy(scale_copy_a, mute::filter_zeros(tCgScaleA), mute::filter_zeros(tCrScaleA));
          copy(scale_copy_b, mute::filter_zeros(tCgScaleB), mute::filter_zeros(tCrScaleB));
          pipeline.consumer_wait(pipe_read);
          pipeline_seq.wait();
          const int stage = static_cast<int>(pipe_read.index());
          MUTE_UNROLL
          for (int mma_k = 0; mma_k < size<2>(tCrA); ++mma_k) {
            gemm(tiled_mma, tCrA(_, _, mma_k, stage), tCrB(_, _, mma_k, stage), accumulation());
            tiled_mma.accumulate_ = MP31::SQMMA::ScaleOut::One;
          }
          ::mate::warpsquad_commit_batch();
          pipeline_seq.arrive();
          ::mate::warpsquad_wait();
          pipeline.consumer_release(pipe_read);
          ++pipe_read;
          accumulation.scale_if_needed(tCrScaleA, tCrScaleB);
        }
        accumulation.scale_residue_if_needed(tCrScaleA, tCrScaleB);
      }

      const uint32_t ping = tile_step & 1u;

      MUTE_UNROLL
      for (int rg = 0; rg < kRowGroups; ++rg) {
        const int      first_gate = rg * 16;
        const uint32_t row        = row_quad_base + static_cast<uint32_t>(rg * 16) + t_row;
        const bool     row_valid  = (row < valid_m);
        float          local_amax = 0.0f;
        if (row_valid) {
          MUTE_UNROLL
          for (int cg = 0; cg < 8; cg += 4) {
            const int gi  = first_gate + cg;
            float4    gf4 = make_float4(rAcc(gi + 0), rAcc(gi + 1), rAcc(gi + 2), rAcc(gi + 3));
            float4    uf4 = make_float4(rAcc(gi + 8), rAcc(gi + 9), rAcc(gi + 10), rAcc(gi + 11));
            if constexpr (kHasClamp) {
              gf4.x = fminf(gf4.x, swiglu_limit);
              gf4.y = fminf(gf4.y, swiglu_limit);
              gf4.z = fminf(gf4.z, swiglu_limit);
              gf4.w = fminf(gf4.w, swiglu_limit);
              uf4.x = fminf(fmaxf(uf4.x, -swiglu_limit), swiglu_limit);
              uf4.y = fminf(fmaxf(uf4.y, -swiglu_limit), swiglu_limit);
              uf4.z = fminf(fmaxf(uf4.z, -swiglu_limit), swiglu_limit);
              uf4.w = fminf(fmaxf(uf4.w, -swiglu_limit), swiglu_limit);
            }
            uf4               = add(swiglu_beta, uf4);
            const float4 out4 = mul(uf4, mul(gf4, ::mega_moe::mp31::activation_sigmoid_bst4(mul(swiglu_alpha, gf4))));
            rAcc(gi + 0)      = out4.x;
            rAcc(gi + 1)      = out4.y;
            rAcc(gi + 2)      = out4.z;
            rAcc(gi + 3)      = out4.w;
            const float4 abs4 = abs(out4);
            local_amax        = fmaxf(local_amax, fmaxf(fmaxf(abs4.x, abs4.y), fmaxf(abs4.z, abs4.w)));
          }
        }
        const float half_amax = ::mega_moe::octet_reduce_max(local_amax, lane_idx);
        if (row_valid && t_col == 0) {
          shared.smem_amax[ping][col_half][row] = half_amax;
        }
      }

      epi_sync();

      if (col_half == 0 && squad_tid < kHalfM) {
        const uint32_t r = row_quad_base + squad_tid;
        if (r < valid_m) {
          const float amax  = fmaxf(fmaxf(shared.smem_amax[ping][0][r], shared.smem_amax[ping][1][r]),
                                   ::mega_moe::kSGLangSwiGLUFP8AmaxFloor);
          const float scale = amax * (1.0f / ::mega_moe::kFinfoAmaxE4M3);
          ptr_out_scale[static_cast<uint64_t>(row_start + r) * kNumNBlocks + n_block] = scale;
          shared.smem_scale_inv[ping][r]                                              = __frcp_rn(scale);
        }
      }

      epi_sync();

      // MUSA: mutlass::float_e4m3_t defaults to software bit-manipulation unless
      // MUSA_FP8_CVT_ENABLED is set; emit native 4-wide burst saturation instead.
      uint8_t (*my_fp8)[Traits::kFp8RowStride] = shared.smem_fp8[mma_squad];
      MUTE_UNROLL
      for (int rg = 0; rg < kRowGroups; ++rg) {
        const int      first_gate = rg * 16;
        const uint32_t local_row  = static_cast<uint32_t>(rg * 16) + t_row;
        const uint32_t row        = row_quad_base + local_row;
        if (row < valid_m) {
          const float  scale_inv = shared.smem_scale_inv[ping][row];
          const float4 v_lo =
              mul(scale_inv,
                  make_float4(rAcc(first_gate + 0), rAcc(first_gate + 1), rAcc(first_gate + 2), rAcc(first_gate + 3)));
          const float4 v_hi =
              mul(scale_inv,
                  make_float4(rAcc(first_gate + 4), rAcc(first_gate + 5), rAcc(first_gate + 6), rAcc(first_gate + 7)));
          const uint32_t q4_lo   = __musa_cvt_float4_to_fp8x4(v_lo, __MT_SATFINITE, __MT_E4M3);
          const uint32_t q4_hi   = __musa_cvt_float4_to_fp8x4(v_hi, __MT_SATFINITE, __MT_E4M3);
          uint8_t*       row_ptr = my_fp8[local_row] + t_col;
          row_ptr[0 * 8]         = static_cast<uint8_t>(q4_lo);
          row_ptr[1 * 8]         = static_cast<uint8_t>(q4_lo >> 8);
          row_ptr[2 * 8]         = static_cast<uint8_t>(q4_lo >> 16);
          row_ptr[3 * 8]         = static_cast<uint8_t>(q4_lo >> 24);
          row_ptr[4 * 8]         = static_cast<uint8_t>(q4_hi);
          row_ptr[5 * 8]         = static_cast<uint8_t>(q4_hi >> 8);
          row_ptr[6 * 8]         = static_cast<uint8_t>(q4_hi >> 16);
          row_ptr[7 * 8]         = static_cast<uint8_t>(q4_hi >> 24);
        }
      }
      __syncwarp();
      MUTE_UNROLL
      for (int rg = 0; rg < kRowGroups; ++rg) {
        const uint32_t local_row = static_cast<uint32_t>(rg * 16) + t_row;
        const uint32_t row       = row_quad_base + local_row;
        if (row < valid_m) {
          const uint64_t packed8 = reinterpret_cast<const uint64_t*>(my_fp8[local_row])[t_col];
          const uint64_t dst_off =
              static_cast<uint64_t>(row_start + row) * kIntermediateHidden + n_block * 128 + col_half * 64;
          reinterpret_cast<uint64_t*>(ptr_out_fp8 + dst_off)[t_col] = packed8;
        }
      }
    }
  }
}

}  // namespace mate::deep_gemm
