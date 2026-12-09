#pragma once

#include <musa_runtime.h>
#include <mutlass/mutlass.h>
#include <mutlass/numeric_conversion.h>

#include <cstddef>
#include <cstdint>
#include <limits>
#include <mute/arch/copy_mp31.hpp>
#include <mute/swizzle_layout.hpp>
#include <mute/tensor.hpp>
#include <mutlass/arch/barrier.hpp>
#include <type_traits>
#include <utility>

#include "mate/attention/fmha/pipeline_ws.hpp"
#include "mate/common/layout.hpp"
#include "mate/common/mma_mp31_sqmma.hpp"
#include "mate/flat/collective/flat_collective_load_tme.hpp"
#include "mate/flat/collective/flat_collective_mma_tme_sqmma.hpp"
#include "mate/flat/kda/chunk_kda_components.hpp"
#include "mate/flat/kda/collective/chunk_kda_mma_policy.hpp"
#include "mate/flat/kda/kda_permutes.hpp"
#include "mate/flat/kda/named_barrier.hpp"
#include "mate/flat/simd_helper.hpp"

namespace mate::flat::kda {

namespace recurrence {

using namespace mute;
using mate::flat::simd::pack_from;
using mate::flat::simd::unpack_to;

template <bool UsePermute, class TiledMma, class PermuteTile>
struct MaybePermutedSqmma {
  using Type = TiledMma;
};

template <class TiledMma, class PermuteTile>
struct MaybePermutedSqmma<true, TiledMma, PermuteTile> {
  using Type = decltype(mate::convert_to_permuted_sqmma(TiledMma{}, PermuteTile{}));
};

template <class Components_, class TileShape_, class StateElement_, class StrideV_, class StrideO_>
struct Mp31ChunkKdaRecurrenceCollectiveTmeWarpSpecialized {
  using ArchTag                     = mutlass::arch::Mp31;
  using Components                  = Components_;
  using Element                     = typename Components::Element;
  using StateElement                = StateElement_;
  using TileShape                   = TileShape_;
  using StrideQK                    = ChunkKdaQkStride;
  using StrideV                     = StrideV_;
  using StrideO                     = StrideO_;
  static constexpr bool HasStateIn  = Components::HasStateIn;
  static constexpr bool HasStateOut = Components::HasStateOut;
  // Per-chunk boundary snapshots.  Off by default: the whole publish path is
  // `if constexpr`-gated so the default (feature-off) build stays byte-for-byte
  // unchanged.
  static constexpr bool HasChunkStatesOut = Components::HasChunkStatesOut;
  static constexpr bool IsVarlen          = Components::IsVarlen;

  static constexpr int kChunk    = Components::kChunk;
  static constexpr int kHeadDim  = Components::kHeadDim;
  static constexpr int kValueDim = Components::kValueDim;
  // A CTA owns `kCtaValueTile` value columns of one head and splits them into
  // `kValueSlices` 64-column slices, each run by its own output + state squad
  // pair.  The decayed, k_restored and inverse/P/total tiles depend only on the
  // head, so the pairs of a CTA share one copy of them.
  static constexpr int kCtaValueTile = Components::kRecurrenceValueTile;
  static constexpr int kValueTile    = 64;
  static_assert(kCtaValueTile % kValueTile == 0);
  static constexpr int kValueSlices = kCtaValueTile / kValueTile;
  // Dispatch BF16 consumers before decoding work so sibling-role varlen
  // metadata does not cross the 64-register state loop. FP32 state export
  // retains additional addresses and keeps the grouped scale implementation.
  static constexpr bool kDirectConsumerRoles = IsVarlen && !HasChunkStatesOut && !Components::CompensatedStateScale &&
                                               kValueSlices == 2 && std::is_same_v<StateElement, Element> &&
                                               std::is_same_v<Element, mutlass::bfloat16_t>;
  // AlignmentA/AlignmentB for every CollectiveBuilder below: the operands
  // are 16-byte aligned.
  static constexpr int kOperandAlignment = 8;
  using Workspace                        = typename Components::Workspace;
  // The inbound tile shape is a contract only -- nothing below builds from it.
  static constexpr int TileM = get<0>(TileShape{});
  static constexpr int TileN = get<1>(TileShape{});
  static constexpr int TileK = get<2>(TileShape{});
  static_assert(TileM == kChunk && TileN == kChunk && TileK == kHeadDim);
  static_assert(kChunk % 2 == 0);
  static_assert(TileM == TileN);
  static_assert(kHeadDim == 128);

  // Keep operand storage single-buffered; MP31 pipeline barriers rotate
  // independently so successive chunks do not reuse the same hardware barrier.
  static constexpr int TmeStages = 1;
  // The warp-specialized MP31 mainloop the collectives are built from asserts
  // `Stages >= 2`, so the collectives keep a two-stage policy they never run: the
  // recurrence re-stages every operand with its own depth (TmeStages) below and
  // only takes the instruction, the atom and the operand tile off them.
  using DummyStageCount                  = mutlass::gemm::collective::StageCount<2>;
  static constexpr int NumProducerSquads = 1;
  // One state and one output squad per value slice.  With a single (M=64,
  // N=128) atom a slice's whole headDim fits one 4-warp state squad.
  static constexpr int NumStateSquads     = kValueSlices;
  static constexpr int NumOutputSquads    = kValueSlices;
  static constexpr int NumProducerThreads = NumProducerSquads * mutlass::NumThreadsPerWarpSquad;
  static constexpr int NumStateThreads    = NumStateSquads * mutlass::NumThreadsPerWarpSquad;
  static constexpr int NumOutputThreads   = NumOutputSquads * mutlass::NumThreadsPerWarpSquad;
  static constexpr int NumProducerWarps   = NumProducerSquads * mutlass::NumWarpsPerWarpSquad;
  static constexpr int NumStateWarps      = NumStateSquads * mutlass::NumWarpsPerWarpSquad;
  // The value axis is covered by the grid (kValueDim / kCtaValueTile
  // tiles), not by a CTA cluster, so only divisibility is required here.
  static_assert(kValueDim % kCtaValueTile == 0);
  static constexpr int NumOutputWarps = NumOutputSquads * mutlass::NumWarpsPerWarpSquad;
  // MP31 allocates registers per 128-thread warp squad, so the occupancy of a
  // CTA is set by its squad count: three squads for one slice (384 threads),
  // five for a whole head's two (640 threads).  See chunk_kda_mp31_policy.hpp.
  static_assert(mutlass::NumThreadsPerWarpSquad == 128);

  // The kernel's fixed slots name one output and one state squad, so this
  // collective owns its role dispatch: every squad below ServiceSquad runs
  // ConsumerSquad, which picks the slice and role from its squad index, and
  // the service (producer) squad's warps keep the per-warp slots.
  static constexpr bool kOwnsRoleDispatch = true;
  struct WarpSpecRole {
    // Consumer squad 2 * slice is the slice's output squad, 2 * slice + 1 its
    // state squad.
    static constexpr int ServiceSquad = NumStateSquads + NumOutputSquads;
    static constexpr int DecayedWarp  = ServiceSquad * mutlass::NumWarpsPerWarpSquad + 0;
    static constexpr int RestoredWarp = DecayedWarp + 1;
    static constexpr int InverseWarp  = DecayedWarp + 2;
    static constexpr int ScaleWarp    = DecayedWarp + 3;
  };
  // The concatenated decayed tile is laid out as
  //   K[0:k/2], Q[0:k/2], K[k/2:k], Q[k/2:k].
  static_assert(mutlass::NumWarpsPerWarpSquad % 2 == 0);
  static constexpr int BarriersPerStage = 2;
  using PipelineTme                     = mutlass::Mp31PipelineTmeAsyncWarpSpecialized<TmeStages, BarriersPerStage>;
  using PipelineAsync                   = mutlass::Mp31PipelineAsyncWarpSpecialized<TmeStages, BarriersPerStage>;
  using PipelineState                   = typename PipelineAsync::PipelineState;

  // These two handshakes execute only once per CTA. All per-chunk handoffs
  // below use MUTLASS's independent barrier ring.
  static constexpr int SeededBarrier  = 0;
  static constexpr int DrainedBarrier = 1;
  struct SliceBarrierStorage {
    uint8_t u[PipelineAsync::NumBarriers];
    uint8_t state[PipelineAsync::NumBarriers];
    uint8_t snapshot[PipelineAsync::NumBarriers];
  };
  struct BarrierStorage {
    uint8_t             seeded;
    uint8_t             drained;
    uint8_t             decayed[PipelineTme::NumBarriers];
    uint8_t             restored[PipelineTme::NumBarriers];
    uint8_t             v[PipelineTme::NumBarriers];
    uint8_t             invp[PipelineAsync::NumBarriers];
    SliceBarrierStorage slices[kValueSlices];
  };
  static constexpr int NumBarriers = sizeof(BarrierStorage);
  static_assert(NumBarriers + mutlass::arch::AsyncBarrier::ReservedAsyncBarrierCount <=
                mutlass::arch::AsyncBarrier::HardwareMaxNumAsyncTransactionBarriers);
  static constexpr int SmemAlignmentBytes = 256;

  using TileShapeDS = Shape<Int<2 * kChunk>, Int<kValueTile>, Int<kHeadDim>>;
  // K1 permutes the k_restored workspace's headDim axis, which lets a state
  // squad lane hold 16 *consecutive* logical k when headDim is the UK
  // accumulator's N axis.  Hence the swap: A = U^T (M = value), B = kr
  // (N = headDim).  The atom stays 128 threads wide (64x64) and two of them
  // tile N, so both state squads stay busy and the accumulator stays 32/lane.
  using TileShapeKU = Shape<Int<kValueTile>, Int<kHeadDim>, Int<kChunk>>;
  using TileShapeQS = Shape<Int<kChunk>, Int<kValueTile>, Int<kHeadDim>>;
  using TileShapePU = Shape<Int<kChunk>, Int<kValueTile>, Int<kChunk>>;
  using TileShapeV  = Shape<Int<kChunk>, Int<kChunk>, Int<kValueTile>>;

  // Built the way MP32 builds its collectives: the builder derives the SQMMA
  // instruction and the smem layouts from the tile shape, and the cluster is
  // trivial (one CTA owns one kValueTile-wide value tile).
  using MmaPolicy = ChunkKdaMmaPolicy<mutlass::arch::Mp31,
                                      Element,
                                      kOperandAlignment,
                                      DummyStageCount,
                                      mutlass::gemm::KernelTmeWarpSpecialized>;

  using CollectiveMmaDS = typename MmaPolicy::template Collective<TileShapeDS, StrideQK, StrideQK>;

  using CollectiveMmaKU = typename MmaPolicy::template Collective<TileShapeKU, StrideV, StrideV>;
  using CollectiveMmaQS = typename MmaPolicy::template Collective<TileShapeQS, StrideQK, StrideV>;
  using CollectiveMmaPU = typename MmaPolicy::template Collective<TileShapePU, StrideQK, StrideV>;

  using TiledMmaDS = typename CollectiveMmaDS::TiledMma;
  using TiledMmaKU = typename CollectiveMmaKU::TiledMma;
  using TiledMmaQS = typename CollectiveMmaQS::TiledMma;
  using TiledMmaPU = typename CollectiveMmaPU::TiledMma;
  static_assert(DummyStageCount::value == CollectiveMmaDS::DispatchPolicy::Stages);
  static_assert(decltype(size(TiledMmaDS{}))::value == mutlass::NumThreadsPerWarpSquad);
  static_assert(decltype(size(TiledMmaKU{}))::value == mutlass::NumThreadsPerWarpSquad);
  static_assert(decltype(size(TiledMmaQS{}))::value == mutlass::NumThreadsPerWarpSquad);
  static_assert(decltype(size(TiledMmaPU{}))::value == mutlass::NumThreadsPerWarpSquad);

  using SmemLayoutDecayed =
      decltype(mate::unstage_smem_layout(typename CollectiveMmaDS::SmemLayoutA{}, Int<TmeStages>{}));
  using SmemLayoutDecayedTile = decltype(take<0, 2>(SmemLayoutDecayed{}));
  // V is only a TME destination and a residual source, so its operand layout
  // must NOT follow the UK swap.  Pin it to the pre-swap UK collective's B
  // layout (probe-verified byte-identical to the old SmemLayoutV).
  using CollectiveMmaUK =
      typename MmaPolicy::template Collective<Shape<Int<kHeadDim>, Int<kValueTile>, Int<kChunk>>, StrideV, StrideV>;
  using SmemLayoutKRestored =
      decltype(mate::unstage_smem_layout(typename CollectiveMmaKU::SmemLayoutB{}, Int<TmeStages>{}));
  using SmemLayoutKRestoredTile = decltype(take<0, 2>(SmemLayoutKRestored{}));
  // The collectives are built with a two-stage policy (DummyStageCount); U,
  // inverse and P are single tiles here, so each is re-staged with the
  // recurrence's own depth -- the tile is take<0,2>, and one stage is all the
  // single-buffered handshakes need.
  using SmemLayoutU = decltype(mate::unstage_smem_layout(typename CollectiveMmaPU::SmemLayoutB{}, Int<TmeStages>{}));
  using SmemLayoutV = decltype(mate::unstage_smem_layout(typename CollectiveMmaUK::SmemLayoutB{}, Int<TmeStages>{}));
  // The recurrent state is one live snapshot, not a double-buffered TME
  // operand. Its pipeline protects each publication through the output
  // squad's DS read; the U pipeline separately protects both SQMMA readers.
  using SmemLayoutState = decltype(take<0, 2>(typename CollectiveMmaDS::SmemLayoutB{}));
  using SmemLayoutInverseA =
      decltype(mate::unstage_smem_layout(typename CollectiveMmaPU::SmemLayoutA{}, Int<TmeStages>{}));
  using SmemLayoutP = SmemLayoutInverseA;

  // ---- chunk_states: pool rows written by a single TME store ---------------
  // `SmemLayoutState` is the canonical row-major (64,128):(128,1) frame carrying
  // Sw<4,4,4>; the v-axis permute lives in the *writers*, not in the layout.
  // Re-expose the permuted v axis as two 8-row sub-modes so the 8x8 block
  // transpose becomes a pure stride exchange inside one TME descriptor (the
  // mapping is unchanged: 8*r_hi + r_lo == r, so 1024*r_hi + 128*r_lo == 128*r).
  using SmemLayoutStateBlocked = decltype(composition(
      SmemLayoutState{}.layout_a(),
      SmemLayoutState{}.offset(),
      make_layout(make_shape(make_shape(_8{}, _8{}), _128{}), make_stride(make_stride(_1024{}, _128{}), _1{}))));
  // smem coord ((r_hi,r_lo),k) -> flat coord of the *natural* pool row, i.e.
  // b*128 + a*1024 + k with the pool row viewed as (b:8, a:16, k:128):(128,1024,1).
  using TilerStateChunkStates =
      decltype(make_layout(make_shape(make_shape(_8{}, _8{}), _128{}), make_stride(make_stride(_1{}, _8{}), _128{})));
  // One rank-4 descriptor covers the whole pool: dim3 is the pool row and `a`
  // selects the 64-row half (value_start / 8), so a per-chunk store only changes
  // coordinates.  The inner 128 elements are the contiguous k axis, which is what
  // makes dim0 = 128 legal (TME wants dim0 to be a multiple of 8 elements).
  //
  // The pool is `Element`-typed (the activation), not `StateElement`: the source
  // tile is the activation-typed snapshot, and the checkpoint cadence allows an
  // fp32 recurrent state whose pool stays io-dtype (cudnn's `state_checkpoints`).
  using TMEChunkStates = decltype(make_tme_copy(MP31_TME_STORE{},
                                                make_tensor(make_gmem_ptr(static_cast<Element*>(nullptr)),
                                                            make_layout(make_shape(_8{}, _16{}, _128{}, int32_t{}),
                                                                        make_stride(_128{}, _1024{}, _1{}, _16384{}))),
                                                SmemLayoutStateBlocked{},
                                                TilerStateChunkStates{}));

  static constexpr int R2SVectorBits    = kValueTile == 32 ? 16 : 128;
  static constexpr int R2SMmaAtomN      = 8;
  static constexpr int R2SFragmentSize  = R2SVectorBits / sizeof_bits_v<Element>;
  static constexpr int R2SGranularity   = R2SMmaAtomN * R2SFragmentSize;
  static constexpr int SmemTileNForR2S  = decltype(size<0>(SmemLayoutU{}))::value;
  static constexpr int R2SPermuteRepeat = kValueTile == 32 ? 1 : SmemTileNForR2S / R2SGranularity;
  static_assert(kValueTile == 32 || SmemTileNForR2S % R2SGranularity == 0);

  using R2SFragmentType   = mute::uint_bit_t<R2SVectorBits>;
  using UMmaPermuteTile   = decltype(filter(
      make_ordered_layout(Shape<Int<R2SMmaAtomN>, Int<R2SFragmentSize>, Int<R2SPermuteRepeat>>{}, Step<_2, _1, _3>{})));
  using PermuteTileForU   = Tile<Underscore, UMmaPermuteTile, Underscore>;
  using PermuteTiledMmaPU = typename MaybePermutedSqmma<kValueTile != 32, TiledMmaPU, PermuteTileForU>::Type;
  // The SQMMA enumerates V in 8x8-transposed blocks and this tile stores the
  // logical order, so an atom coordinate reaches the tile row through MP31's
  // PermuteV; see kda_permutes.hpp.
  using ValuePermute        = PermuteV<mutlass::arch::Mp31, kValueTile>;
  using TileRowFromInternal = typename ValuePermute::TileRowFromInternal;
  using R2SCopyAtom         = Copy_Atom<UniversalCopy<R2SFragmentType>, Element>;
  using R2STiledCopy        = decltype(make_tiled_copy_C(R2SCopyAtom{}, PermuteTiledMmaPU{}));

  // Q@State is produced and consumed entirely by the output squad before it
  // advances to the next chunk.  It therefore needs one bridge tile, not a
  // TME-staged allocation.
  static_assert(cosize_v<SmemLayoutDecayed> == 2 * kChunk * kHeadDim * TmeStages);
  static_assert(cosize_v<SmemLayoutP> == kChunk * kChunk * TmeStages);
  static_assert(cosize_v<SmemLayoutState> >= kHeadDim * kValueTile);
  // V is pinned to the pre-swap collective's B layout, so its TME type comes
  // from that collective too (the swapped UK's B operand is kr).
  using TME_V = typename CollectiveMmaUK::Params::TME_B;

  using TMEWorkspaceDecayed   = decltype(make_tme_copy(
      MP31_TME_LOAD{},
      make_tensor(make_gmem_ptr(static_cast<Element const*>(nullptr)), typename Workspace::DecayedLayout{}),
      SmemLayoutDecayedTile{}));
  using TMEWorkspaceKRestored = decltype(make_tme_copy(
      MP31_TME_LOAD{},
      make_tensor(make_gmem_ptr(static_cast<Element const*>(nullptr)), typename Workspace::KRestoredLayout{}),
      SmemLayoutKRestoredTile{}));
  // inverse / P / total are brought in by the inverse+P producer warp rather
  // than TME: the tiles are tiny, and staging the total in smem removes the
  // per-chunk strided gmem reads in scale_state.  inverse/P land in the SQMMA
  // operand layout with plain cooperative loads (a swizzled tile is not a
  // row-major copy target); only the flat total row is a robust LDGSTS copy.
  // The total row is kHeadDim FP32 values and the producer warp is 32 lanes, so
  // a 128-bit atom (4 floats) covers it in exactly one pass: 32 * 4 * 4 B = 512 B.
  static constexpr int kTotalVectorBits = 128;
  static constexpr int kTotalFragment   = kTotalVectorBits / sizeof_bits_v<float>;
  static_assert(kHeadDim % kTotalFragment == 0);
  // See mate/attention/fmha/load_primitive_builder.hpp
  // (Mp31FmhaLsuLoadKeyBuilder): the atom width follows from the element width
  // and the per-lane vector width, and the tiled copy's alignment argument is
  // that same per-lane element count.
  using GmemCopyAtomTotal = mute::MP31_ROBUST_LDGSTS<mute::uint_bit_t<sizeof_bits_v<float> * kTotalFragment>>;
  using StrideTotalTile   = Stride<Int<kHeadDim>, _1>;
  using GmemTiledCopyTotal =
      decltype(mutlass::gemm::collective::detail::make_simt_tiled_copy<mutlass::NumThreadsPerWarp,
                                                                       float,
                                                                       kTotalFragment,
                                                                       StrideTotalTile,
                                                                       1,
                                                                       kHeadDim,
                                                                       GmemCopyAtomTotal>());
  using SmemLayoutTotal =
      decltype(make_layout(make_shape(Int<kHeadDim>{}, Int<TmeStages>{}), make_stride(_1{}, Int<kHeadDim>{})));
  // inverse/P staging: one 16 B vector per lane (eight contiguous bf16), the
  // same (16,16) row-major shape the prepare kernel writes, so the gmem side of
  // the copy is coalesced.
  static constexpr int kInvPVectorBits = 128;
  static constexpr int kInvPFragment   = kInvPVectorBits / sizeof_bits_v<Element>;
  static_assert(kChunk % kInvPFragment == 0);
  using GmemCopyAtomInvP  = mute::MP31_ROBUST_LDGSTS<mute::uint_bit_t<kInvPVectorBits>>;
  using StrideInvPTile    = Stride<Int<kChunk>, _1>;
  using GmemTiledCopyInvP = decltype(mutlass::gemm::collective::detail::make_simt_tiled_copy<mutlass::NumThreadsPerWarp,
                                                                                             Element,
                                                                                             kInvPFragment,
                                                                                             StrideInvPTile,
                                                                                             kChunk,
                                                                                             kChunk,
                                                                                             GmemCopyAtomInvP>());

  using LoadV = collective::
      CollectiveLoadTme<collective::LoadKind::kV, PipelineTme, Element, SmemLayoutV, TME_V, SmemAlignmentBytes>;

  template <class StorageElement, class SmemLayout>
  using SmemArray = array_aligned<StorageElement, cosize_v<SmemLayout>, SmemAlignmentBytes>;

  struct SharedStorage {
    SmemArray<Element, SmemLayoutDecayed> smem_decayed;
    // One V, U and state tile per value slice.
    typename LoadV::SharedStorage           smem_v_raw[kValueSlices];
    SmemArray<Element, SmemLayoutKRestored> smem_k_restored;
    // U is already a builder-staged GEMM operand (the stage is part of
    // CollectiveMmaKU::SmemLayoutB); keep one allocation and select the live
    // stage in the tensor view.
    SmemArray<Element, SmemLayoutU>     smem_u[kValueSlices];
    SmemArray<Element, SmemLayoutP>     smem_p;
    SmemArray<Element, SmemLayoutState> smem_state[kValueSlices];
    SmemArray<float, SmemLayoutTotal>   smem_total;
  };

  static constexpr int     SharedStorageSize  = sizeof(SharedStorage);
  static constexpr int64_t KTileBytes         = int64_t(kChunk) * kHeadDim * sizeof(Element);
  static constexpr int64_t VTileBytes         = int64_t(kChunk) * kValueTile * sizeof(Element);
  static constexpr int64_t KRestoredTileBytes = KTileBytes;

  // `ptr_chunk_states` only exists when the feature is on.  Putting it (and the
  // pool's TME descriptor) in a base class keeps the feature-off Params
  // byte-identical to the pre-chunk_states layout: an unconditional member
  // shifts the kernel parameter block and perturbs the feature-off register
  // allocation (Shared 204 -> 205).
  //
  // `checkpoint_pool_rows` mirrors the contract field of the same name: unlike
  // MP32, this Params does not inherit the collective's `Arguments`, so the
  // resolved descriptor extent has to be copied in here.  The row *mapping* is
  // not here: the checkpoint cadence is a compile-time specialization axis
  // (`Components::CheckpointEveryNTokens`), so this payload carries only the
  // runtime extent.
  //
  // The int32 leads the payload on purpose: trailing it after the TME descriptor
  // could give the struct tail padding, and a derived `Params` is then allowed
  // to place its first member inside that padding, which the
  // `offsetof(Params, ptr_v)` guard below rejects.
  struct ChunkStatesPtrStorage {
    int32_t        checkpoint_pool_rows;
    void*          ptr_chunk_states;
    TMEChunkStates tme_chunk_states;
  };
  using ChunkStatesPtrBase = FeatureGatedParams<HasChunkStatesOut, ChunkStatesPtrStorage>;

  using Arguments = ChunkKdaRecurrenceArguments<Element, StrideV, StrideO, Workspace>;

  struct Params : ChunkStatesPtrBase {
    Element const*         ptr_v;
    void const*            ptr_initial_state;
    Element*               ptr_out;
    void*                  ptr_final_state;
    int32_t const*         ptr_state_indices;
    StrideV                stride_v;
    StrideO                stride_out;
    TMEWorkspaceDecayed    tme_workspace_decayed;
    TMEWorkspaceKRestored  tme_workspace_k_restored;
    Element const*         ptr_workspace_p;
    float const*           ptr_workspace_total;
    mute::RobustDescriptor desc_p;
    mute::RobustDescriptor desc_total;
    TME_V                  tme_v;
  };

  static_assert(sizeof(FeatureGatedParams<false, ChunkStatesPtrStorage>) == 1);
  static_assert(alignof(FeatureGatedParams<false, ChunkStatesPtrStorage>) == 1);
  static_assert(offsetof(Params, ptr_v) == (HasChunkStatesOut ? sizeof(ChunkStatesPtrStorage) : 0),
                "feature-gated MP31 Params prefix moved");

  struct SlicePipeline {
    static constexpr int SquadWarps = mutlass::NumWarpsPerWarpSquad;
    // U is read by both squads. State is also read by its owning squad only
    // when publishing checkpoints. Snapshot synchronization stays state-local.
    PipelineAsync u;
    PipelineAsync state;
    PipelineAsync snapshot;

    MUTLASS_DEVICE explicit SlicePipeline(int slice)
        : u({SquadWarps, 2 * SquadWarps},
            offsetof(BarrierStorage, slices) + slice * sizeof(SliceBarrierStorage) + offsetof(SliceBarrierStorage, u)),
          state({SquadWarps, (HasChunkStatesOut ? 2 : 1) * SquadWarps},
                offsetof(BarrierStorage, slices) + slice * sizeof(SliceBarrierStorage) +
                    offsetof(SliceBarrierStorage, state)),
          snapshot({SquadWarps, SquadWarps},
                   offsetof(BarrierStorage, slices) + slice * sizeof(SliceBarrierStorage) +
                       offsetof(SliceBarrierStorage, snapshot)) {
    }
  };

  struct Pipeline {
    PipelineTme   decayed, restored, v;
    PipelineAsync invp;
    SlicePipeline slices[kValueSlices];

    template <size_t... Slice>
    MUTLASS_DEVICE explicit Pipeline(std::index_sequence<Slice...>)
        : decayed({uint32_t(2 * KTileBytes), NumOutputWarps, 1}, offsetof(BarrierStorage, decayed)),
          restored({uint32_t(KRestoredTileBytes), NumStateWarps, 1}, offsetof(BarrierStorage, restored)),
          v({uint32_t(kValueSlices * VTileBytes), NumOutputWarps, 1}, offsetof(BarrierStorage, v)),
          invp({1, NumOutputWarps + NumStateWarps}, offsetof(BarrierStorage, invp)),
          slices{SlicePipeline(int(Slice))...} {
    }

    MUTLASS_DEVICE Pipeline() : Pipeline(std::make_index_sequence<kValueSlices>{}) {
    }
  };

  static MUTLASS_DEVICE void commit_warp(PipelineAsync& pipeline, PipelineState state) {
    __syncwarp();
    if (mutlass::canonical_lane_idx() == 0) {
      pipeline.producer_commit(state);
    }
  }

  template <class Pipe>
  static MUTLASS_DEVICE void release_warp(Pipe& pipeline, typename Pipe::PipelineState state) {
    __syncwarp();
    if (mutlass::canonical_lane_idx() == 0) {
      pipeline.consumer_release(state);
    }
  }

  static MUTLASS_DEVICE constexpr int k_state_row(int physical_row) {
    return (physical_row / kChunk) * (kChunk / 2) + (physical_row % kChunk);
  }

  static MUTLASS_DEVICE void init_barriers(int tid) {
    mutlass::arch::allocate_async_barriers(NumBarriers);
    if (tid == 0) {
      named_barrier_init(SeededBarrier, NumProducerWarps);
      named_barrier_init(DrainedBarrier, NumStateWarps);
    }
    // Pipeline construction initializes every per-chunk barrier before the
    // kernel's CTA-wide initialization rendezvous.
  }

  static MUTLASS_DEVICE void init_shared_storage(SharedStorage&, int) {
    // MP31's ring producers fully initialize their tiles before publication.
  }

  template <class ProblemSize>
  static Params to_underlying_arguments(ProblemSize const& problem_size, Arguments const& args) {
    // V's tile is pinned to the PRE-swap collective's B layout (SmemLayoutV), so
    // its TME descriptor must be built from that same collective: the swapped
    // UK's B operand is kr and would describe a (128, 16) box instead of V's.
    auto params_v = CollectiveMmaUK::to_underlying_arguments(
        make_shape(Int<kHeadDim>{}, Int<kHeadDim>{}, problem_size.T, make_shape(problem_size.H, problem_size.B)),
        typename CollectiveMmaUK::Arguments{
            args.ptr_v,
            args.stride_v,
            args.ptr_v,
            args.stride_v,
        },
        nullptr);
    int32_t records = Components::workspace_records(problem_size);
    int32_t outer   = records * problem_size.H;

    auto workspace_decayed = Workspace::make_decayed_tensor(args.workspace.decayed, outer);
    auto workspace_kr      = Workspace::make_k_restored_tensor(args.workspace.k_restored, outer);
    auto workspace_p       = Workspace::make_matrix_tensor(args.workspace.p, outer);
    auto workspace_total   = Workspace::make_total_tensor(args.workspace.total, outer);
    // The chunk-state pool is [outer, kHeadDim, kHeadDim] with the k axis
    // contiguous, i.e. one row per (checkpoint entry, head).  The descriptor is
    // built host-side once; the device side only changes its coordinates.  The
    // extent is the caller's pool row count, which for the checkpoint cadence is
    // the compact bound (smaller than the packed chunk-slot space).
    //
    // The pool is `Element`-typed (the activation), not `StateElement`: the
    // source tile is the activation-typed snapshot, and the checkpoint cadence
    // deliberately allows an fp32 recurrent state (its pool stays io-dtype,
    // matching cudnn's `state_checkpoints`).  The legacy `chunk_states` pool
    // cannot reach this with an fp32 state -- the host gate refuses it.
    ChunkStatesPtrBase chunk_states_base{};
    if constexpr (HasChunkStatesOut) {
      int32_t const pool_rows                = args.checkpoint_pool_rows > 0 ? args.checkpoint_pool_rows : records;
      auto          pool                     = make_tensor(make_gmem_ptr(static_cast<Element*>(args.ptr_chunk_states)),
                              make_layout(make_shape(_8{}, _16{}, _128{}, pool_rows * problem_size.H),
                                          make_stride(_128{}, _1024{}, _1{}, _16384{})));
      chunk_states_base.ptr_chunk_states     = args.ptr_chunk_states;
      chunk_states_base.checkpoint_pool_rows = pool_rows;
      chunk_states_base.tme_chunk_states =
          make_tme_copy(MP31_TME_STORE{}, pool, SmemLayoutStateBlocked{}, TilerStateChunkStates{});
    }
    return Params{
        chunk_states_base,
        args.ptr_v,
        args.ptr_initial_state,
        args.ptr_out,
        args.ptr_final_state,
        args.ptr_state_indices,
        args.stride_v,
        args.stride_out,
        make_tme_copy(MP31_TME_LOAD{}, workspace_decayed, SmemLayoutDecayedTile{}),
        make_tme_copy(MP31_TME_LOAD{}, workspace_kr, SmemLayoutKRestoredTile{}),
        static_cast<Element const*>(args.workspace.p),
        args.workspace.total,
        // The robust-copy descriptors bound-check every access; span the whole
        // chunk-major field with the header layout rather than a field-major
        // `outer * field_size` count.
        mute::make_robust_desc(args.workspace.p, static_cast<size_t>(mute::cosize(workspace_p.layout()))),
        mute::make_robust_desc(args.workspace.total, static_cast<size_t>(mute::cosize(workspace_total.layout()))),
        params_v.tme_load_b,
    };
  }

  // Publish S_{i+1} to the state tile.  With the single (M=64, N=128) atom each
  // lane owns four rows and, per row, exactly the 16 *consecutive* logical columns
  // 16 * (lane % 8) .. + 15 -- positions the K1 permute was designed to line up --
  // so this is one 32 B store per row, no shuffles and no scalar stores.
  template <class TensorStateSmem, class TensorState>
  static MUTLASS_DEVICE void commit_state(TensorStateSmem& sState, TensorState const& tCrState, int local_tid) {
    static_assert(kValueTile == 64 && kHeadDim == 128);
    static_assert(decltype(size(tCrState))::value == 64);

    TiledMmaKU tiled_mma_ku;
    auto       thr_mma_ku = tiled_mma_ku.get_thread_slice(local_tid);
    auto       cState     = make_identity_tensor(make_shape(Int<kValueTile>{}, Int<kHeadDim>{}));
    auto       tCcState   = thr_mma_ku.partition_C(cState);

    using FloatVec8   = mutlass::Array<float, 8>;
    using ElementVec8 = mutlass::Array<Element, 8>;
    auto tCrStateVec  = recast<FloatVec8 const>(tCrState);

    int const lane = local_tid % mutlass::NumThreadsPerWarp;
    int const k0   = 16 * (lane % 8);

    MUTLASS_PRAGMA_UNROLL
    for (int j = 0; j < 8; ++j) {
      int const row = int(get<0>(tCcState(8 * j)));
      // The address must come from the layout accessor: the 32-column groups are
      // reordered for some rows, so raw pointer arithmetic is wrong.
      *reinterpret_cast<ElementVec8*>(&sState(make_coord(row, k0 + 8 * (j % 2)))) =
          pack_from<Element, 8>(tCrStateVec(j));
    }
  }

  // Snapshot the state ENTERING chunk `chunk_idx` (S_i, not yet decayed by this
  // chunk) into the caller's chunk-state pool.
  //
  // The pool row is the exact gmem layout `initial_state` / `final_state` use:
  // [chunk_row, Hv, kHeadDim, kHeadDim] with the k axis contiguous, so a row is
  // by construction usable as an `initial_state`.  The row index is the same
  // packed chunk slot the prepare workspace uses (`Workspace::record`):
  // workspace_base + chunk_idx, i.e. seq_idx*chunks + i dense and
  // ceil(bos/kChunk) + seq_idx + i varlen.  Sequences we do not own are never
  // touched, so packed-slot holes keep the caller's initial values.
  //
  // Source of truth is the smem state tile, which holds S_i at the top of the
  // chunk loop (state_seed wrote S_0, commit_state wrote S_i at the end of the
  // previous iteration).  The tile is 16 KB of bf16, so the whole row goes out as
  // **one TME store issued by a single lane**: the swizzled tile is described by
  // `SmemLayoutStateBlocked`, the descriptor's `a` coordinate picks the
  // value_start half and its `dim3` the pool row.
  //
  // The store must have *read* the tile before any lane overwrites it, but only
  // the issuing lane can wait on it, so both call sites pair the wait with the
  // state-squad snapshot pipeline (see kda_recurrence_state).
  template <class ProblemSize, class WorkDesc>
  static MUTLASS_DEVICE void store_chunk_states_for_chunk(Params const&      params,
                                                          ProblemSize const& problem_size,
                                                          WorkDesc const&    work_desc,
                                                          SharedStorage&     shared_storage,
                                                          int                chunk_idx,
                                                          int                slice,
                                                          int                local_tid) {
    if constexpr (HasChunkStatesOut) {
      // One lane, one store: four warps would write the same 16 KB four times.
      if (local_tid != 0) {
        return;
      }

      // The host selects the row mapping; the kernel only picks between the two
      // compile-time layouts.  `kStride` is a constant, so the cadence modulus
      // below folds away when the cadence equals the chunk (every chunk stores).
      constexpr int kStride = Components::kCheckpointStride;
      int64_t       chunk_row;
      if constexpr (Components::HasCheckpointCadence) {
        // Checkpoint cadence: only the chunk whose state enters token
        // `j * every_n_tokens`, packed per sequence.  Skipping the store here
        // is safe because the caller's post-store rendezvous is unconditional;
        // only the TME issue is conditional.
        if ((chunk_idx % kStride) != 0) {
          return;
        }
        // The work descriptor already holds this sequence's checkpoint row base
        // (see `make_recurrence_work`), so nothing is scanned here.
        chunk_row = int64_t(work_desc.checkpoint_base) + chunk_idx / kStride;
      } else {
        chunk_row = int64_t(work_desc.workspace_base) + chunk_idx;
      }
      int64_t const pool_row = chunk_row * problem_size.H + work_desc.head_idx;
      // Same extent the host built the descriptor with (== Params' pool rows).
      int32_t const pool_rows = params.checkpoint_pool_rows * problem_size.H;

      auto sState = make_tensor(make_smem_ptr(shared_storage.smem_state[slice].data()), SmemLayoutStateBlocked{});
      auto gcoord = params.tme_chunk_states.get_tme_tensor(make_shape(Int<8>{}, Int<16>{}, Int<128>{}, pool_rows));
      // The half index must ride the *coordinate tensor*: slicing it out of the
      // partitioned destination does not reach the instruction (device-verified
      // on S5000: value_start = 64 then silently writes the a = 0 half).
      int const value_start = work_desc.value_start + slice * kValueTile;
      auto      gc         = domain_offset(make_coord(_0{}, int32_t(value_start / 8), _0{}, int32_t(pool_row)), gcoord);
      auto      cta_tme    = params.tme_chunk_states.get_slice(_0{});
      auto      bSG_sState = group_modes<0, 3>(cta_tme.partition_S(sState));
      auto      bSG_gState = group_modes<0, 3>(cta_tme.partition_D(gc));
      copy(params.tme_chunk_states, bSG_sState, bSG_gState(_, _0{}, _0{}));
      tme_store_arrive();
    }
  }

  // Scale one four-column group across all four rows before loading another
  // group. The state stays in its canonical 64-register SQMMA fragment.
  template <int ColumnGroup, class TensorState>
  static MUTLASS_DEVICE void scale_state_columns(TensorState& tCrState, float const* total_smem, int local_tid) {
    using FloatVec4       = mutlass::Array<float, 4>;
    auto      tCrStateVec = recast<FloatVec4>(tCrState);
    int const r           = local_tid % mutlass::NumThreadsPerWarp % 8;
    float4    total       = *reinterpret_cast<float4 const*>(total_smem + 16 * r + 4 * ColumnGroup);
    MUTLASS_PRAGMA_UNROLL
    for (int row = 0; row < 4; ++row) {
      auto& values = reinterpret_cast<float4&>(tCrStateVec(4 * row + ColumnGroup));
      values.x     = Components::apply_total(total.x, values.x);
      values.y     = Components::apply_total(total.y, values.y);
      values.z     = Components::apply_total(total.z, values.z);
      values.w     = Components::apply_total(total.w, values.w);
    }
  }

  template <class TensorState>
  static MUTLASS_DEVICE void scale_state(TensorState& tCrState, float const* total_smem, int local_tid) {
    // Direct consumer dispatch and ordinary one-slice checkpoints with
    // activation-typed state fit the fully unrolled vector scale. Other entries
    // bound total/compensation live ranges with two or four column groups.
    if constexpr (kDirectConsumerRoles || (!Components::CompensatedStateScale && HasChunkStatesOut &&
                                           kValueSlices == 1 && std::is_same_v<StateElement, Element>)) {
      using FloatVec4       = mutlass::Array<float, 4>;
      using FloatVec16      = mutlass::Array<float, 16>;
      auto      tCrStateVec = recast<FloatVec4>(tCrState);
      int const r           = local_tid % mutlass::NumThreadsPerWarp % 8;
      // This lane's sixteen consecutive headDim columns are already FP32 and are
      // reused by the four rows it holds.
      auto        total_f32 = *reinterpret_cast<FloatVec16 const*>(total_smem + 16 * r);
      auto const* total_v4  = reinterpret_cast<float4 const*>(&total_f32);

      // The lane's sixteen registers are row-major: group 4 * row + c is row
      // `row` and headDim columns 16 * (lane % 8) + 4 * c .. + 3, and the four rows
      // share the same four column groups.
      MUTLASS_PRAGMA_UNROLL
      for (int row = 0; row < 4; ++row) {
        MUTLASS_PRAGMA_UNROLL
        for (int c = 0; c < 4; ++c) {
          auto& values = reinterpret_cast<float4&>(tCrStateVec(4 * row + c));
          values.x     = Components::apply_total(total_v4[c].x, values.x);
          values.y     = Components::apply_total(total_v4[c].y, values.y);
          values.z     = Components::apply_total(total_v4[c].z, values.z);
          values.w     = Components::apply_total(total_v4[c].w, values.w);
        }
      }
    } else if constexpr ((Components::CompensatedStateScale && kValueSlices == 1) ||
                         (!Components::CompensatedStateScale && !HasChunkStatesOut &&
                          (!IsVarlen || kValueSlices == 1))) {
      MUTLASS_PRAGMA_NO_UNROLL
      for (int pair = 0; pair < 2; ++pair) {
        switch (pair) {
          case 0:
            scale_state_columns<0>(tCrState, total_smem, local_tid);
            scale_state_columns<1>(tCrState, total_smem, local_tid);
            break;
          case 1:
            scale_state_columns<2>(tCrState, total_smem, local_tid);
            scale_state_columns<3>(tCrState, total_smem, local_tid);
            break;
        }
      }
    } else {
      // Keep the groups in separate control-flow blocks. Fully unrolling this
      // loop lets the compiler retain all 16 totals and their 16 compensation
      // predicates beside the 64 state registers, spilling addresses and cursors.
      // Static group calls keep fragment indexing constant without a local array.
      MUTLASS_PRAGMA_NO_UNROLL
      for (int group = 0; group < 4; ++group) {
        switch (group) {
          case 0:
            scale_state_columns<0>(tCrState, total_smem, local_tid);
            break;
          case 1:
            scale_state_columns<1>(tCrState, total_smem, local_tid);
            break;
          case 2:
            scale_state_columns<2>(tCrState, total_smem, local_tid);
            break;
          case 3:
            scale_state_columns<3>(tCrState, total_smem, local_tid);
            break;
        }
      }
    }
  }

  // The state tile's home is smem and the producer squad owns its gmem traffic.
  // Measured on the known-good kernel: the state gmem's k axis is the k_restored
  // *workspace index* space (not the logical headDim), and its value axis is
  // indexed by INL.  The shared tile, however, is consumed by the DS against the
  // decayed tile, so it carries the LOGICAL headDim in its columns.
  // One state-copy vector: eight natural headDim values (16 B at bf16), which
  // the swizzled state tile keeps contiguous within each 8-column group.
  static constexpr int kStateVec           = 8;
  static constexpr int kStateVecsPerRow    = kHeadDim / kStateVec;
  static constexpr int kStateVecsPerThread = kValueTile * kStateVecsPerRow / NumProducerThreads;
  static_assert(kHeadDim % kStateVec == 0);
  static_assert(kValueTile * kStateVecsPerRow % NumProducerThreads == 0);

  template <class ProblemSize, class WorkDesc>
  MUTLASS_DEVICE static void state_seed(SharedStorage&     shared_storage,
                                        Params const&      params,
                                        ProblemSize const& problem_size,
                                        WorkDesc const&    work_desc,
                                        int                local_tid) {
    MUTLASS_PRAGMA_NO_UNROLL
    for (int slice = 0; slice < kValueSlices; ++slice) {
      auto sState           = make_tensor(make_smem_ptr(shared_storage.smem_state[slice].data()), SmemLayoutState{});
      StateElement const* g = nullptr;
      if constexpr (HasStateIn) {
        int32_t state_idx    = params.ptr_state_indices[work_desc.seq_idx];
        int64_t state_offset = (int64_t(state_idx) * problem_size.H + work_desc.head_idx) * kHeadDim * kHeadDim +
                               int64_t(work_desc.value_start + slice * kValueTile) * kHeadDim;
        g = static_cast<StateElement const*>(params.ptr_initial_state) + state_offset;
      }
      // The permute is already baked into the operand layout, so the seed is a
      // plain copy in natural headDim order, eight values (16 B) at a time; only
      // the smem swizzle is left to the tile's layout accessor.
      using StateVec   = mutlass::Array<StateElement, kStateVec>;
      using ElementVec = mutlass::Array<Element, kStateVec>;
      for (int i = 0; i < kStateVecsPerThread; ++i) {
        int const vec_idx = local_tid + i * NumProducerThreads;
        int const v       = vec_idx / (kHeadDim / kStateVec);
        int const h0      = (vec_idx % (kHeadDim / kStateVec)) * kStateVec;
        StateVec  packed  = HasStateIn ? *reinterpret_cast<StateVec const*>(g + v * kHeadDim + h0) : StateVec{};
        *reinterpret_cast<ElementVec*>(&sState(make_coord(int(TileRowFromInternal{}(v)), h0))) =
            pack_from<Element, kStateVec>(packed);
      }
    }
  }

  template <class ProblemSize, class WorkDesc>
  MUTLASS_DEVICE static void state_drain(SharedStorage&     shared_storage,
                                         Params const&      params,
                                         ProblemSize const& problem_size,
                                         WorkDesc const&    work_desc,
                                         int                local_tid) {
    if constexpr (HasStateOut) {
      int32_t state_idx = params.ptr_state_indices[work_desc.seq_idx];
      MUTLASS_PRAGMA_NO_UNROLL
      for (int slice = 0; slice < kValueSlices; ++slice) {
        auto    sState       = make_tensor(make_smem_ptr(shared_storage.smem_state[slice].data()), SmemLayoutState{});
        int64_t state_offset = (int64_t(state_idx) * problem_size.H + work_desc.head_idx) * kHeadDim * kHeadDim +
                               int64_t(work_desc.value_start + slice * kValueTile) * kHeadDim;
        auto g           = static_cast<StateElement*>(params.ptr_final_state) + state_offset;
        using StateVec   = mutlass::Array<StateElement, kStateVec>;
        using ElementVec = mutlass::Array<Element, kStateVec>;
        for (int i = 0; i < kStateVecsPerThread; ++i) {
          int const  vec_idx = local_tid + i * NumProducerThreads;
          int const  v       = vec_idx / (kHeadDim / kStateVec);
          int const  h0      = (vec_idx % (kHeadDim / kStateVec)) * kStateVec;
          ElementVec packed =
              *reinterpret_cast<ElementVec const*>(&sState(make_coord(int(TileRowFromInternal{}(v)), h0)));
          *reinterpret_cast<StateVec*>(g + v * kHeadDim + h0) = unpack_to<StateElement, kStateVec>(packed);
        }
      }
    }
  }

  // K1 publishes k_restored with the headDim axis in the order MP31's
  // PermuteN states (see kda_permutes.hpp),
  // so B's N coordinate s carries logical headDim k = 16 * (s % 8) + s / 8.

  template <class TensorState>
  static MUTLASS_DEVICE void issue_state_update(TensorState&   tCrState,
                                                SharedStorage& shared_storage,
                                                int            stage,
                                                int            k_stage,
                                                int            slice,
                                                int            local_tid,
                                                Pipeline&      pipeline,
                                                PipelineState  read) {
    auto sKRestored =
        make_tensor(make_smem_ptr(shared_storage.smem_k_restored.data()), SmemLayoutKRestored{})(_, _, k_stage);
    auto sU = make_tensor(make_smem_ptr(shared_storage.smem_u[slice].data()), SmemLayoutU{})(_, _, stage);

    TiledMmaKU tiled_mma_ku;
    auto       thr_mma_ku = tiled_mma_ku.get_thread_slice(local_tid);

    auto tCsU         = thr_mma_ku.partition_A(sU);          // A = U^T (M = value)
    auto tCsKRestored = thr_mma_ku.partition_B(sKRestored);  // B = kr  (N = headDim)
    auto tCrU         = thr_mma_ku.make_fragment_A(tCsU);
    auto tCrKRestored = thr_mma_ku.make_fragment_B(tCsKRestored);

    auto& slice_pipeline = pipeline.slices[slice];
    slice_pipeline.u.consumer_wait(read);
    gemm(tiled_mma_ku, tCrState, tCrU, tCrKRestored, tCrState);
    mate::warpsquad_commit_batch();
  }

  // The four producer warps, one ring each.  A ring is published by its own
  // producer warp and retired by the consumer squad(s) that read it, so the
  // producer's `empty` wait is the fence that stops it overwriting a tile while a
  // squad still reads it. Pipeline cursors advance once per chunk.
  template <class ProblemSize, class WorkDesc>
  MUTLASS_DEVICE static void load(SharedStorage&     shared_storage,
                                  Params const&      params,
                                  ProblemSize const& problem_size,
                                  WorkDesc const&    work_desc,
                                  Pipeline&          pipeline,
                                  int                local_tid) {
    int const lane          = mutlass::canonical_lane_idx();
    int const producer_warp = local_tid / mutlass::NumThreadsPerWarp;
    if (producer_warp == 0) {
      // decayed (Q): one 2*kChunk x kHeadDim TME tile per chunk, issued by lane 0.
      int32_t records = Components::workspace_records(problem_size);
      int32_t outer   = records * problem_size.H;
      MUTLASS_PRAGMA_NO_UNROLL
      for (int chunk_idx = 0; chunk_idx < work_desc.n_chunks; ++chunk_idx) {
        auto    write  = mutlass::make_producer_start_state_warpspecialized<PipelineAsync>().advance(chunk_idx);
        int64_t record = Workspace::record(problem_size, work_desc, chunk_idx);
        // Take the stage back from the output squads: each arrives on empty once
        // it has retired the tile.
        auto g_decayed =
            params.tme_workspace_decayed.get_tme_tensor(make_shape(Int<2 * kChunk>{}, Int<kHeadDim>{}, outer));
        auto s_decayed = make_tensor(make_smem_ptr(shared_storage.smem_decayed.data()), SmemLayoutDecayed{});
        auto cta_tme   = params.tme_workspace_decayed.get_slice(_0{});
        auto tDgD      = group_modes<0, 3>(cta_tme.partition_S(g_decayed));
        auto tDsD      = group_modes<0, 3>(cta_tme.partition_D(s_decayed));
        if (lane == 0) {
          // Announce the TME transaction -- it has to be on the barrier BEFORE the
          // copy is issued -- then issue it.
          pipeline.decayed.producer_acquire(write);
          copy(params.tme_workspace_decayed.with(pipeline.decayed.producer_get_barrier_id(write)),
               tDgD(_, int32_t(record)),
               tDsD(_, write.index()));
        }
      }
    } else if (producer_warp == 1) {
      // k_restored: one kHeadDim x kChunk TME tile per chunk, issued by lane 0.
      int32_t records = Components::workspace_records(problem_size);
      int32_t outer   = records * problem_size.H;
      MUTLASS_PRAGMA_NO_UNROLL
      for (int chunk_idx = 0; chunk_idx < work_desc.n_chunks; ++chunk_idx) {
        auto    write  = mutlass::make_producer_start_state_warpspecialized<PipelineAsync>().advance(chunk_idx);
        int64_t record = Workspace::record(problem_size, work_desc, chunk_idx);
        auto g_kr = params.tme_workspace_k_restored.get_tme_tensor(make_shape(Int<kHeadDim>{}, Int<kChunk>{}, outer));
        auto s_kr = make_tensor(make_smem_ptr(shared_storage.smem_k_restored.data()), SmemLayoutKRestored{});
        auto cta_tme_kr = params.tme_workspace_k_restored.get_slice(_0{});
        auto tKRgKR     = group_modes<0, 3>(cta_tme_kr.partition_S(g_kr));
        auto tKRsKR     = group_modes<0, 3>(cta_tme_kr.partition_D(s_kr));
        if (lane == 0) {
          pipeline.restored.producer_acquire(write);
          copy(params.tme_workspace_k_restored.with(pipeline.restored.producer_get_barrier_id(write)),
               tKRgKR(_, int32_t(record)),
               tKRsKR(_, write.index()));
        }
      }
    } else if (producer_warp == 2) {
      // All value slices share one transaction barrier for this chunk.
      MUTLASS_PRAGMA_NO_UNROLL
      for (int chunk_idx = 0; chunk_idx < work_desc.n_chunks; ++chunk_idx) {
        auto write = mutlass::make_producer_start_state_warpspecialized<PipelineAsync>().advance(chunk_idx);
        if (lane == 0) {
          pipeline.v.producer_acquire(write);
        }
        MUTLASS_PRAGMA_UNROLL
        for (int slice = 0; slice < kValueSlices; ++slice) {
          WorkDesc slice_desc = work_desc;
          slice_desc.value_start += slice * kValueTile;
          LoadV load_v(params.tme_v, pipeline.v, shared_storage.smem_v_raw[slice]);
          auto  v_src_dst = load_v.partition_SD(problem_size, TileShapeV{}, slice_desc);
          // step increments its state in lane zero. Give every slice a copy
          // so all slices of this chunk complete the same barrier.
          auto v_state = write;
          load_v.template step<false>(v_src_dst, chunk_idx, v_state);
        }
      }
    } else {
      // inverse, P and the chunk total: all three are tiny, so they ride async
      // LDGSTS and one ldgsts_wait retires the copies.  The whole warp takes part;
      // the arrive publishes them to every consumer squad.
      MUTLASS_PRAGMA_NO_UNROLL
      for (int chunk_idx = 0; chunk_idx < work_desc.n_chunks; ++chunk_idx) {
        auto    write  = mutlass::make_producer_start_state_warpspecialized<PipelineAsync>().advance(chunk_idx);
        int64_t record = Workspace::record(problem_size, work_desc, chunk_idx);
        pipeline.invp.producer_acquire(write);
        int const     g_stage = write.index();
        int64_t const rec     = int64_t(record);
        // Chunk-major: inverse and P live at the same in-record offset, but the
        // records are strided by Workspace::RecordStride, not by the 16x16 field.
        int64_t const  base = rec * Workspace::RecordStride;
        auto           s_p  = make_tensor(make_smem_ptr(shared_storage.smem_p.data()), SmemLayoutP{});
        Element const* g_p  = params.ptr_workspace_p + base;
        // The staging tile is a swizzled SQMMA operand, so it is filled at
        // layout coordinates; inverse and P share one pass.  Each lane owns
        // eight contiguous elements (half a row), so one in-flight 16 B LDGSTS
        // per tensor replaces eight dependent 2 B load/store pairs.
        {
          GmemTiledCopyInvP tiled_invp;
          auto              thr_invp = tiled_invp.get_thread_slice(lane);
          auto              g_pt =
              make_tensor(make_gmem_ptr(g_p), make_layout(make_shape(Int<kChunk>{}, Int<kChunk>{}), StrideInvPTile{}));
          copy(tiled_invp.with(params.desc_p), thr_invp.partition_S(g_pt), thr_invp.partition_D(s_p(_, _, g_stage)));
        }
        // The total is one flat 128-wide row per chunk: a plain robust LDGSTS.
        {
          GmemTiledCopyTotal tiled_total;
          auto               thr_total = tiled_total.get_thread_slice(lane);
          auto g_total = make_tensor(make_gmem_ptr(params.ptr_workspace_total + rec * Workspace::RecordStrideFloat),
                                     make_layout(make_shape(_1{}, Int<kHeadDim>{}), StrideTotalTile{}));
          auto s_total = make_tensor(make_smem_ptr(shared_storage.smem_total.data() + g_stage * kHeadDim),
                                     make_layout(make_shape(_1{}, Int<kHeadDim>{}), StrideTotalTile{}));
          copy(tiled_total.with(params.desc_total), thr_total.partition_S(g_total), thr_total.partition_D(s_total));
        }
        // The LDGSTS copies are fire-and-forget: wait them out, then hand the
        // stage to the consumers.
        mute::ldgsts_wait();
        __syncwarp();
        commit_warp(pipeline.invp, write);
      }
    }
  }

  template <class ProblemSize, class WorkDesc>
  MUTLASS_DEVICE static void kda_recurrence_producer(SharedStorage&     shared_storage,
                                                     Params const&      params,
                                                     ProblemSize const& problem_size,
                                                     WorkDesc const&    work_desc,
                                                     Pipeline&          pipeline,
                                                     int                local_tid,
                                                     uint32_t           item_idx) {
    // Keep the ring phase across chunks of this work item.
    // Once-per-item handshakes: the work-item parity is the phase (the state tile
    // is single-stage, so these two barriers are not stage-slotted).
    uint32_t const sd_phase = item_idx & 1u;
    if (work_desc.n_chunks > 0) {
      state_seed(shared_storage, params, problem_size, work_desc, local_tid);
      // state_seed is written by all NumProducerWarps warps, but the first
      // consumer of the state tile (the output squad's chunk-0 DS) is released by
      // the decayed ring alone, so nothing on the consumer side waits here.  The
      // producers therefore have to hold each other: the warp that finishes its
      // slice must not arm the decayed ring before the other three wrote theirs.
      //
      // The arrival has to be gated.  `..._arrive_and_wait` counts per thread, so
      // an unguarded call has all 128 producer threads arrive on a barrier whose
      // count is NumProducerWarps (4): it completes 32 times per work item, and
      // 32 is even, so the net phase looks right while the rendezvous does
      // nothing.  `sync_warp_squad` arrives once per warp and waits every lane.
      sync_warp_squad(SeededBarrier);
      load(shared_storage, params, problem_size, work_desc, pipeline, local_tid);
      // The state squad owns the state export; wait for its drain before writing
      // this item's final rows back to gmem.
      wait_warp(DrainedBarrier, int(sd_phase));
      if constexpr (!std::is_same_v<StateElement, float>) {
        state_drain(shared_storage, params, problem_size, work_desc, local_tid);
      }
    }
  }

  template <class ProblemSize, class WorkDesc>
  MUTLASS_DEVICE static void kda_recurrence_state(SharedStorage&     shared_storage,
                                                  Params const&      params,
                                                  ProblemSize const& problem_size,
                                                  WorkDesc const&    work_desc,
                                                  Pipeline&          pipeline,
                                                  int                slice,
                                                  int                local_tid,
                                                  uint32_t           item_idx) {
    auto&      slice_pipeline = pipeline.slices[slice];
    auto       sState         = make_tensor(make_smem_ptr(shared_storage.smem_state[slice].data()), SmemLayoutState{});
    TiledMmaKU tiled_mma_ku;
    auto       tCrState = partition_fragment_C(tiled_mma_ku, take<0, 2>(TileShapeKU{}));

    uint32_t const sd_phase = item_idx & 1u;

    // FP32 S_0 bypasses the activation-typed tile. The producer still seeds
    // that tile for DS and snapshots, preserving its publication protocol.
    wait_warp(SeededBarrier, int(sd_phase));
    {
      auto thr_mma_ku       = tiled_mma_ku.get_thread_slice(local_tid);
      auto cState           = make_identity_tensor(make_shape(Int<kValueTile>{}, Int<kHeadDim>{}));
      auto tCcState         = thr_mma_ku.partition_C(cState);
      using ElementVec8     = mutlass::Array<Element, 8>;
      using FloatVec8       = mutlass::Array<float, 8>;
      auto      tCrStateVec = recast<FloatVec8>(tCrState);
      int const k0          = 16 * (local_tid % mutlass::NumThreadsPerWarp % 8);
      MUTLASS_PRAGMA_UNROLL
      for (int j = 0; j < 8; ++j) {
        int const row = int(get<0>(tCcState(8 * j)));
        int const key = k0 + 8 * (j % 2);
        if constexpr (std::is_same_v<StateElement, float>) {
          FloatVec8 value{};
          if constexpr (HasStateIn) {
            using StateRowFromTileRow = decltype(mute::right_inverse(TileRowFromInternal{}));
            int32_t const state_idx   = params.ptr_state_indices[work_desc.seq_idx];
            int64_t const offset =
                (int64_t(state_idx) * problem_size.H + work_desc.head_idx) * kHeadDim * kHeadDim +
                int64_t(work_desc.value_start + slice * kValueTile + int(StateRowFromTileRow{}(row))) * kHeadDim + key;
            value = *reinterpret_cast<FloatVec8 const*>(static_cast<float const*>(params.ptr_initial_state) + offset);
          }
          tCrStateVec(j) = value;
        } else {
          ElementVec8 const packed = *reinterpret_cast<ElementVec8 const*>(&sState(make_coord(row, key)));
          tCrStateVec(j)           = unpack_to<float, 8>(packed);
        }
      }
    }

    MUTLASS_PRAGMA_NO_UNROLL
    for (int chunk_idx = 0; chunk_idx < work_desc.n_chunks; ++chunk_idx) {
      // The trip count is uniform within each role. Let the compiler retire
      // sibling-role varlen metadata before allocating the state accumulator.
      if constexpr (IsVarlen && HasChunkStatesOut && kValueSlices > 1) {
        __musa_loop_transparent_outermost();
      }
      // One CTA owns one chain; derive both cursors from its chunk ordinal.
      auto read  = PipelineState{}.advance(chunk_idx);
      auto write = mutlass::make_producer_start_state_warpspecialized<PipelineAsync>().advance(chunk_idx);
      // The smem tile holds exactly S_i (the state entering this chunk) here:
      // state_seed wrote S_0, the previous iteration's commit_state wrote S_i.
      // Snapshot it before this iteration's overwrite.  Compile-time gated, so
      // the default (feature-off) instantiation has no trace of it.
      if constexpr (HasChunkStatesOut) {
        store_chunk_states_for_chunk(params, problem_size, work_desc, shared_storage, chunk_idx, slice, local_tid);
      }

      // The chunk's decay total arrives on the inverse/P ring (LDGSTS).
      pipeline.invp.consumer_wait(read);
      scale_state(tCrState, shared_storage.smem_total.data() + read.index() * kHeadDim, local_tid);
      // The total is this squad's share of the ring; the output squads retire
      // inverse and P, so `empty` only flips once every squad has arrived.
      release_warp(pipeline.invp, read);
      pipeline.restored.consumer_wait(read);
      int const k_stage = read.index();

      issue_state_update(tCrState, shared_storage, k_stage, k_stage, slice, local_tid, pipeline, read);
      mate::warpsquad_wait<0>();

      release_warp(pipeline.restored, read);
      release_warp(slice_pipeline.u, read);
      // This overwrites the tile the snapshot TME store is still reading, so the
      // store has to be retired first.  Only its issuing lane can wait on it;
      // the rendezvous is what tells the other three warps the tile is free.
      // The store was issued before a full SQMMA, so its read is normally already
      // done by now and the wait is nearly free.
      if constexpr (HasChunkStatesOut) {
        if (local_tid == 0) {
          tme_store_wait();
        }
        __syncwarp();
        slice_pipeline.snapshot.producer_acquire(write);
        commit_warp(slice_pipeline.snapshot, write);
        slice_pipeline.snapshot.consumer_wait(read);
        release_warp(slice_pipeline.snapshot, read);
      }
      slice_pipeline.state.producer_acquire(write);
      commit_state(sState, tCrState, local_tid);
      // Publish S_{i+1} to the next chunk's DS. The full barrier completes
      // only after all four state warps have written their rows.
      commit_warp(slice_pipeline.state, write);
      // A checkpoint reads the entire tile, including other warps' rows.
      // Without checkpoints this squad only reads its register state next.
      if constexpr (HasChunkStatesOut) {
        slice_pipeline.state.consumer_wait(read);
        release_warp(slice_pipeline.state, read);
      }
    }

    if constexpr (HasStateOut && std::is_same_v<StateElement, float>) {
      auto thr_mma_ku           = tiled_mma_ku.get_thread_slice(local_tid);
      auto cState               = make_identity_tensor(make_shape(Int<kValueTile>{}, Int<kHeadDim>{}));
      auto tCcState             = thr_mma_ku.partition_C(cState);
      using FloatVec8           = mutlass::Array<float, 8>;
      using StateRowFromTileRow = decltype(mute::right_inverse(TileRowFromInternal{}));
      auto          tCrStateVec = recast<FloatVec8 const>(tCrState);
      int const     k0          = 16 * (local_tid % mutlass::NumThreadsPerWarp % 8);
      int32_t const state_idx   = params.ptr_state_indices[work_desc.seq_idx];
      MUTLASS_PRAGMA_UNROLL
      for (int j = 0; j < 8; ++j) {
        int const     row = int(get<0>(tCcState(8 * j)));
        int64_t const offset =
            (int64_t(state_idx) * problem_size.H + work_desc.head_idx) * kHeadDim * kHeadDim +
            int64_t(work_desc.value_start + slice * kValueTile + int(StateRowFromTileRow{}(row))) * kHeadDim + k0 +
            8 * (j % 2);
        *reinterpret_cast<FloatVec8*>(static_cast<float*>(params.ptr_final_state) + offset) = tCrStateVec(j);
      }
    }

    if constexpr (HasChunkStatesOut) {
      // The producer drains the tile as soon as StateDrained arrives and the
      // caller may reuse the pool right after the kernel, so the last snapshot
      // must be retired before we hand the tile over.
      if (local_tid == 0) {
        tme_store_wait();
      }
      __syncwarp();
    }
    arrive_warp(DrainedBarrier);
  }

  template <class ProblemSize, class WorkDesc>
  MUTLASS_DEVICE static void kda_recurrence_output(SharedStorage&     shared_storage,
                                                   Params const&      params,
                                                   ProblemSize const& problem_size,
                                                   WorkDesc const&    work_desc,
                                                   Pipeline&          pipeline,
                                                   int                slice,
                                                   int                local_tid) {
    auto& slice_pipeline = pipeline.slices[slice];
    MUTLASS_PRAGMA_NO_UNROLL
    for (int chunk_idx = 0; chunk_idx < work_desc.n_chunks; ++chunk_idx) {
      // The trip count is uniform within each role. Let the compiler retire
      // sibling-role varlen metadata before allocating the state accumulator.
      if constexpr (IsVarlen && HasChunkStatesOut && kValueSlices > 1) {
        __musa_loop_transparent_outermost();
      }
      // One CTA owns one chain; derive both cursors from its chunk ordinal.
      auto read  = PipelineState{}.advance(chunk_idx);
      auto write = mutlass::make_producer_start_state_warpspecialized<PipelineAsync>().advance(chunk_idx);
      // The decayed tile for this chunk, published by producer warp 0.
      pipeline.decayed.consumer_wait(read);
      int const stage = read.index();

      // The DS accumulator is [K rows | Q rows] per lane.  The Q half is
      // q_decayed @ S, which is exactly this chunk's output accumulator: both
      // MMAs give a lane the same row and the same value columns, so P@U
      // accumulates straight into those registers later on.
      TiledMmaDS tiled_mma_ds;
      auto       tCrDS = partition_fragment_C(tiled_mma_ds, take<0, 2>(TileShapeDS{}));

      {
        // Chunk zero reads the seed. Later chunks consume the preceding
        // state publication, releasing it after DS completes its shared read.
        if (chunk_idx > 0) {
          slice_pipeline.state.consumer_wait(PipelineState{}.advance(chunk_idx - 1));
        }

        auto sDecayed =
            make_tensor(make_smem_ptr(shared_storage.smem_decayed.data()), SmemLayoutDecayed{})(_, _, stage);
        auto sState = make_tensor(make_smem_ptr(shared_storage.smem_state[slice].data()), SmemLayoutState{});

        // DS is an output-squad MMA.  Its K rows are consumed immediately for
        // the residual; its Q rows are scattered into the small QS-layout bridge
        // because DS and QS intentionally have different warp ownership.
        // For the singleton DS atom, physical_row = 4*warp + (lane>>3) +
        // 16*(slot>>3); hence the first two warps are K and the last two Q.
        auto thr_mma_ds    = tiled_mma_ds.get_thread_slice(local_tid);
        auto tCsDecayed    = thr_mma_ds.partition_A(sDecayed);
        auto tCsState      = thr_mma_ds.partition_B(sState);
        auto tCrDecayed    = thr_mma_ds.make_fragment_A(tCsDecayed);
        auto tCrStateInput = thr_mma_ds.make_fragment_B(tCsState);
        clear(tCrDS);
        gemm(tiled_mma_ds, tCrDS, tCrDecayed, tCrStateInput, tCrDS);
        mate::warpsquad_commit_batch();
        mate::warpsquad_wait<0>();

        // Decayed is dead as soon as the DS SQMMA completes.  Hand its ring back
        // before the residual/QState scatter so producer warp 0 can prefetch the
        // next chunk while output still consumes V and the register fragment.
        release_warp(pipeline.decayed, read);
        if (chunk_idx > 0) {
          release_warp(slice_pipeline.state, PipelineState{}.advance(chunk_idx - 1));
        }
        // U is shared by the output and state SQMMAs; both release it only
        // after their last read, before this chunk's residual overwrites it.
        slice_pipeline.u.producer_acquire(write);

        // V is not consumed by Decayed@State.  Defer its wait until the DS
        // fragment is ready so producer warp 2 can overlap the V TME load with
        // both DS SQMMA instructions.
        pipeline.v.consumer_wait(read);
        auto sU      = make_tensor(make_smem_ptr(shared_storage.smem_u[slice].data()), SmemLayoutU{})(_, _, stage);
        int  v_stage = read.index();
        auto sV = make_tensor(make_smem_ptr(shared_storage.smem_v_raw[slice].data()), SmemLayoutV{})(_, _, v_stage);

        auto cDS  = make_identity_tensor(take<0, 2>(TileShapeDS{}));
        auto tDcD = thr_mma_ds.partition_C(cDS);
        // DS C-fragment ownership, measured on MP31: every lane holds eight K
        // rows (elements 0..7, physical row lane / 8) followed by eight Q rows
        // (elements 8..15, physical row 16 + lane / 8).  The split is inside the
        // lane, not between warps, so vector 0 is the residual and vector 1 the
        // Q@State bridge for every lane.
        using AccumResidualVec = mutlass::Array<float, R2SFragmentSize>;
        using ElementVec       = mutlass::Array<Element, R2SFragmentSize>;
        using QStateVec        = mutlass::Array<float, R2SFragmentSize>;
        auto tCrDSVec          = recast<AccumResidualVec const>(tCrDS);
        static_assert(decltype(size(tCrDSVec))::value == 2);
        {
          // residual = V - K_decayed @ S, straight into U
          constexpr int    base            = 0;
          int              physical_row    = int(get<0>(tDcD(base)));
          int              col             = int(get<1>(tDcD(base)));
          int              state_row       = k_state_row(physical_row);
          int              tile_row        = int(TileRowFromInternal{}(col));
          ElementVec       v               = *reinterpret_cast<ElementVec const*>(&sV(tile_row, state_row));
          AccumResidualVec residual        = unpack_to<float, R2SFragmentSize>(v);
          auto*            residual_float4 = reinterpret_cast<float4*>(&residual);
          auto*            acc_ds_float4   = reinterpret_cast<float4 const*>(&tCrDSVec(0));
          MUTLASS_PRAGMA_UNROLL
          for (int i = 0; i < R2SFragmentSize / 4; ++i) {
            residual_float4[i] = simd::vsub(residual_float4[i], acc_ds_float4[i]);
          }
          MUTLASS_PRAGMA_UNROLL
          for (int j = 0; j < R2SFragmentSize; ++j) {
            int const n = int(get<1>(tDcD(base + j)));
            int const m = k_state_row(int(get<0>(tDcD(base + j))));
            sU(n, m)    = Element(residual[j]);
          }
        }
        // (the Q half stays in tCrDS and becomes the P@U accumulator below)
        release_warp(pipeline.v, read);
      }

      {
        pipeline.invp.consumer_wait(read);
        int const g_stage = read.index();
        auto      sP      = make_tensor(make_smem_ptr(shared_storage.smem_p.data()), SmemLayoutP{})(_, _, g_stage);
        auto      sU      = make_tensor(make_smem_ptr(shared_storage.smem_u[slice].data()), SmemLayoutU{})(_, _, stage);
        // Both the state and output squads consume the complete residual.
        commit_warp(slice_pipeline.u, write);
        slice_pipeline.u.consumer_wait(read);

        TiledMmaPU tiled_mma_pu;
        TiledMmaQS tiled_mma_qs;
        auto       thr_mma_pu = tiled_mma_pu.get_thread_slice(local_tid);
        auto       thr_mma_qs = tiled_mma_qs.get_thread_slice(local_tid);
        auto       tCsP       = thr_mma_pu.partition_A(sP);
        auto       tCsU       = thr_mma_pu.partition_B(sU);
        auto       tCrP       = thr_mma_pu.make_fragment_A(tCsP);
        auto       tCrU       = thr_mma_pu.make_fragment_B(tCsU);
        // No clear and no copy: the DS Q half already holds q_decayed @ S, and
        // P@U accumulates on top of it (q@S first, as the reference does).
        // Handing the DS Q half to the P@U gemm as its accumulator is only valid
        // while both per-thread layouts are contiguous flat register runs of the
        // same shape -- checked here so a layout change is caught by the compiler
        // instead of by a wrong result.
        using DsCFrag = decltype(partition_fragment_C(TiledMmaDS{}, take<0, 2>(TileShapeDS{})));
        using QsCFrag = decltype(partition_fragment_C(TiledMmaQS{}, take<0, 2>(TileShapeQS{})));
        static_assert(decltype(size(DsCFrag{}))::value == 2 * R2SFragmentSize, "DS C fragment size");
        static_assert(decltype(size(QsCFrag{}))::value == R2SFragmentSize, "QS C fragment size");
        // Both layouts use the same (2,4) inner register pattern with strides
        // (1,2); the DS accumulator adds the third mode = the K/Q half with
        // stride 8, so DS registers 8..15 are exactly a QS accumulator and the
        // P@U gemm can accumulate into them verbatim.
        static_assert(
            std::is_same_v<
                decltype(DsCFrag{}.layout()),
                Layout<mute::tuple<mute::tuple<_2, _4, _2>, _1, _1>, mute::tuple<mute::tuple<_1, _2, _8>, _0, _0>>>,
            "DS C fragment layout changed: its Q half no longer matches the QS accumulator");
        static_assert(
            std::is_same_v<
                decltype(QsCFrag{}.layout()),
                Layout<mute::tuple<mute::tuple<_2, _4, _1>, _1, _1>, mute::tuple<mute::tuple<_1, _2, _0>, _0, _0>>>,
            "QS/P@U C fragment layout changed: the DS Q half no longer matches it");
        auto tCrDSVec = recast<mutlass::Array<float, R2SFragmentSize>>(tCrDS);
        auto tCrO     = make_tensor(reinterpret_cast<float*>(tCrDSVec.data() + 1),
                                partition_fragment_C(tiled_mma_qs, take<0, 2>(TileShapeQS{})).layout());
        gemm(tiled_mma_pu, tCrO, tCrP, tCrU, tCrO);
        mate::warpsquad_commit_batch();
        mate::warpsquad_wait<0>();
        release_warp(slice_pipeline.u, read);
        // This squad's half of the inverse/P/total ring: P (and inverse) is dead
        // once P@U has been issued; the state squad separately retires the total.
        release_warp(pipeline.invp, read);
        auto cO   = make_identity_tensor(take<0, 2>(TileShapeQS{}));
        auto tOcO = thr_mma_qs.partition_C(cO);
        static_assert(decltype(size(tCrO))::value == R2SFragmentSize);

        int     actual_len = work_desc.actual_len(chunk_idx);
        int64_t token_base = work_desc.tme_token(chunk_idx);
        auto    out_outer  = get<2>(params.stride_out);
        int     row        = int(get<0>(tOcO(0)));
        if (row < actual_len) {
          using AccumOutputVec       = mutlass::Array<float, R2SFragmentSize>;
          using ElementOutVec        = mutlass::Array<Element, R2SFragmentSize>;
          auto          tCrOVec      = recast<AccumOutputVec const>(tCrO);
          ElementOutVec packed       = pack_from<Element, R2SFragmentSize>(tCrOVec(0));
          int           internal_col = int(get<1>(tOcO(0)));
          int     natural_col = int(TileRowFromInternal{}(internal_col)) + work_desc.value_start + slice * kValueTile;
          int64_t offset      = int64_t(natural_col) + (token_base + row) * int64_t(get<1>(params.stride_out)) +
                           int64_t(work_desc.head_idx) * int64_t(get<0>(out_outer)) +
                           int64_t(work_desc.tme_batch()) * int64_t(get<1>(out_outer));
          *reinterpret_cast<ElementOutVec*>(params.ptr_out + offset) = packed;
        }
      }
    }
  }

  struct ProducerRole {
    template <class Problem, class WorkDesc>
    MUTLASS_DEVICE void operator()(SharedStorage&  shared,
                                   Params const&   params,
                                   Problem const&  problem,
                                   WorkDesc const& work,
                                   Pipeline&       pipeline) const {
      kda_recurrence_producer(shared,
                              params,
                              problem,
                              work,
                              pipeline,
                              int(threadIdx.x) - WarpSpecRole::ServiceSquad * mutlass::NumThreadsPerWarpSquad,
                              0);
    }
  };
  // Kernel-dispatched consumers keep slice and barrier IDs constant.
  template <int Slice, bool State>
  struct ConsumerSlice {
    template <class Problem, class WorkDesc>
    MUTLASS_DEVICE void operator()(SharedStorage&  shared,
                                   Params const&   params,
                                   Problem const&  problem,
                                   WorkDesc const& work,
                                   Pipeline&       pipeline) const {
      int const local_tid = int(threadIdx.x) % mutlass::NumThreadsPerWarpSquad;
      if constexpr (State) {
        kda_recurrence_state(shared, params, problem, work, pipeline, Slice, local_tid, 0);
      } else {
        kda_recurrence_output(shared, params, problem, work, pipeline, Slice, local_tid);
      }
    }
  };
  // Every consumer squad runs this role; its squad index names the slice and
  // whether it is the slice's output or state squad.  The slice is dispatched
  // as a constant so its barrier ids and shared-memory offsets stay immediates
  // (a runtime slice measured 3-6% slower on the one-slice layout).
  struct ConsumerRole {
    template <int Slice, class Problem, class WorkDesc>
    MUTLASS_DEVICE static void run_slice(SharedStorage&  shared,
                                         Params const&   params,
                                         Problem const&  problem,
                                         WorkDesc const& work,
                                         Pipeline&       pipeline,
                                         int             squad) {
      if constexpr (Slice + 1 < kValueSlices) {
        if (squad / 2 != Slice) {
          run_slice<Slice + 1>(shared, params, problem, work, pipeline, squad);
          return;
        }
      }
      int const local_tid = int(threadIdx.x) % mutlass::NumThreadsPerWarpSquad;
      if (squad % 2 == 0) {
        kda_recurrence_output(shared, params, problem, work, pipeline, Slice, local_tid);
      } else {
        kda_recurrence_state(shared, params, problem, work, pipeline, Slice, local_tid, 0);
      }
    }

    template <class Problem, class WorkDesc>
    MUTLASS_DEVICE void operator()(SharedStorage&  shared,
                                   Params const&   params,
                                   Problem const&  problem,
                                   WorkDesc const& work,
                                   Pipeline&       pipeline) const {
      run_slice<0>(shared, params, problem, work, pipeline, mutlass::canonical_warp_squad_idx());
    }
  };
  using ConsumerSquad = ConsumerRole;
  using ProducerWarp0 = ProducerRole;
  using ProducerWarp1 = ProducerRole;
  using ProducerWarp2 = ProducerRole;
  using ProducerWarp3 = ProducerRole;
};

}  // namespace recurrence

}  // namespace mate::flat::kda
