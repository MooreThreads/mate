#pragma once

#include <musa_runtime.h>
#include <mutlass/mutlass.h>

#include <cstdint>
#include <mutlass/arch/barrier.hpp>
#include <mutlass/pipeline/pipeline.hpp>
#include <type_traits>

#include "mate/flat/flat_options.hpp"
#include "mate/flat/kda/kernel/chunk_kda_recurrence_work.hpp"
#include "mate/flat/simd_helper.hpp"

namespace mate::flat::kda {

// Collectives whose role layout does not fit the three dispatch slots of the kernel
// below (an output squad, a state squad, and a per-warp producer squad) declare
// `kOwnsRoleDispatch` and expose a shared consumer role or individual slice roles.
template <class Collective, class = void>
struct HasOwnRoleDispatch : std::false_type {};

template <class Collective>
struct HasOwnRoleDispatch<Collective, std::void_t<decltype(Collective::kOwnsRoleDispatch)>> : std::true_type {};

// Whether a role exports the work item's empty state (a sequence with no chunk at
// all) into the final state. The producer aliases define this ownership for
// collectives with their own role layout, including individual consumer slices.
// The two-squad layouts name a state and an output consumer between them.
template <class Collective, class Work, bool OwnsDispatch = HasOwnRoleDispatch<Collective>::value>
struct RoleExportsEmptyState : std::true_type {};

template <class Collective, class Work>
struct RoleExportsEmptyState<Collective, Work, false>
    : std::bool_constant<!std::is_same_v<Work, typename Collective::OutputConsumer> &&
                         !std::is_same_v<Work, typename Collective::StateConsumer>> {};

template <class Collective, class Work>
struct RoleExportsEmptyState<Collective, Work, true>
    : std::bool_constant<std::is_same_v<Work, typename Collective::ProducerWarp0> ||
                         std::is_same_v<Work, typename Collective::ProducerWarp1> ||
                         std::is_same_v<Work, typename Collective::ProducerWarp2> ||
                         std::is_same_v<Work, typename Collective::ProducerWarp3>> {};

// MP31 carries MUTLASS pipeline cursors; legacy collectives retain their
// integer chunk sequence without changing their role interface.
template <class Collective, class = void>
struct RecurrenceRoleState {
  using Type = int;
};

template <class Collective>
struct RecurrenceRoleState<Collective, std::void_t<typename Collective::Pipeline>> {
  using Type = typename Collective::Pipeline;
};

// Some MP31 entries dispatch individual consumers before work decoding to
// avoid retaining sibling-role metadata across the state accumulator loop.
template <class C, class = void>
struct HasDirectConsumerRoles : std::false_type {};
template <class C>
struct HasDirectConsumerRoles<C, std::void_t<decltype(C::kDirectConsumerRoles)>>
    : std::bool_constant<C::kDirectConsumerRoles> {};

template <class CollectiveRecurrence_, class TileScheduler_>
struct ChunkKdaRecurrenceKernel {
  using CollectiveRecurrence = CollectiveRecurrence_;
  using TileScheduler        = TileScheduler_;
  using Components           = typename CollectiveRecurrence::Components;
  using ArchTag              = typename CollectiveRecurrence::ArchTag;
  using CuSeqlensElement     = typename TileScheduler::CuSeqlensElement;
  using ProblemSize          = typename Components::ProblemShape;
  using SharedStorage        = typename CollectiveRecurrence::SharedStorage;
  using RoleState            = typename RecurrenceRoleState<CollectiveRecurrence>::Type;

  static_assert(std::is_same_v<ProblemSize, typename TileScheduler::ProblemShape>);

  static constexpr int SharedStorageSize  = CollectiveRecurrence::SharedStorageSize;
  static constexpr int SmemAlignmentBytes = CollectiveRecurrence::SmemAlignmentBytes;
  // Occupancy comes from the schedule policy (RecurrenceCtasPerMp) so the kernel
  // header does not keep its own copy of the number.
  static constexpr uint32_t MinBlocksPerMultiprocessor =
      CollectiveRecurrence::Components::SchedulePolicy::RecurrenceCtasPerMp;
  static constexpr int MaxThreadsPerBlock = CollectiveRecurrence::NumProducerThreads +
                                            CollectiveRecurrence::NumStateThreads +
                                            CollectiveRecurrence::NumOutputThreads;

  struct Arguments {
    ProblemSize                              problem_size;
    typename CollectiveRecurrence::Arguments recurrence;
  };

  struct Params {
    ProblemSize                           problem_size;
    typename CollectiveRecurrence::Params recurrence;
  };

  template <class Problem, class WorkDesc>
  MUTLASS_DEVICE static void copy_empty_state(typename CollectiveRecurrence::Params const& params,
                                              Problem const&                               problem,
                                              WorkDesc const&                              work,
                                              int                                          local_tid) {
    if constexpr (Components::HasStateOut) {
      if constexpr (Components::HasStateIn) {
        if (params.ptr_initial_state == params.ptr_final_state) {
          return;
        }
      }
      int state_idx = params.ptr_state_indices[work.seq_idx];
      if (state_idx < 0) {
        return;
      }
      using StateElement          = typename CollectiveRecurrence::StateElement;
      constexpr int VecSize       = 8;
      using StateVec              = mutlass::Array<StateElement, VecSize>;
      constexpr int StateElements = Components::kRecurrenceValueTile * Components::kHeadDim;
      static_assert(StateElements % VecSize == 0);
      int64_t offset = (int64_t(state_idx) * problem.H + work.head_idx) * Components::kValueDim * Components::kHeadDim +
                       int64_t(work.value_start) * Components::kHeadDim;
      auto dst = reinterpret_cast<StateVec*>(static_cast<StateElement*>(params.ptr_final_state) + offset);
      // S_final = S_initial for an empty sequence. Keep the original state dtype
      // instead of rounding FP32 through the activation-typed shared tile.
      for (int i = local_tid; i < StateElements / VecSize; i += CollectiveRecurrence::NumProducerThreads) {
        StateVec value{};
        if constexpr (Components::HasStateIn) {
          auto src =
              reinterpret_cast<StateVec const*>(static_cast<StateElement const*>(params.ptr_initial_state) + offset);
          value = src[i];
        }
        dst[i] = value;
      }
    }
  }

  template <class Work, class Problem>
  MUTLASS_DEVICE static void run_role(SharedStorage&                               shared,
                                      typename CollectiveRecurrence::Params const& params,
                                      Problem const&                               problem,
                                      RoleState&                                   role_state) {
    auto work = make_recurrence_work<Components>(problem, uint32_t(blockIdx.x));
    // Every role skips the empty work's Seeded/Drained handshake together.
    if (work.n_chunks == 0) {
      // Only producer roles export empty states. Resolve ownership here so the
      // consumers need no thread-index branch around their accumulator loops.
      if constexpr (RoleExportsEmptyState<CollectiveRecurrence, Work>::value) {
        // The role's own thread index inside the squads that export an empty
        // state: the low bits of the block index, because those squads are
        // whichever ones the collective's dispatch gives the producer slots to --
        // the block's first squad for the 384-thread layout, the block's last one
        // (offset by 512) for the 640-thread layout.
        copy_empty_state(params, problem, work, int(threadIdx.x) % CollectiveRecurrence::NumProducerThreads);
      }
      return;
    }
    Work{}(shared, params, problem, work, role_state);
  }

  static Params to_underlying_arguments(Arguments const& args) {
    return Params{
        args.problem_size,
        CollectiveRecurrence::to_underlying_arguments(args.problem_size, args.recurrence),
    };
  }

  static dim3 get_grid_shape(Params const& params) {
    return TileScheduler::get_grid_shape(params.problem_size);
  }

  MUTLASS_DEVICE void operator()(Params const& params, char* smem) {
    SharedStorage& shared_storage = *reinterpret_cast<SharedStorage*>(smem);

    CollectiveRecurrence::init_barriers(int(threadIdx.x));
    RoleState role_state{};
    CollectiveRecurrence::init_shared_storage(shared_storage, int(threadIdx.x));
    __syncthreads();

    using WarpSpecRole  = typename CollectiveRecurrence::WarpSpecRole;
    using ProducerWarp0 = typename CollectiveRecurrence::ProducerWarp0;
    using ProducerWarp1 = typename CollectiveRecurrence::ProducerWarp1;
    using ProducerWarp2 = typename CollectiveRecurrence::ProducerWarp2;
    using ProducerWarp3 = typename CollectiveRecurrence::ProducerWarp3;

    int warp_squad_idx = mutlass::canonical_warp_squad_idx();
    int warp_idx       = mutlass::canonical_warp_idx();
    if constexpr (HasOwnRoleDispatch<CollectiveRecurrence>::value) {
      // Dispatch individual consumers before work decoding when requested;
      // otherwise the collective selects its consumers. Service warps retain
      // their producer slots in either layout.
      if (warp_squad_idx != WarpSpecRole::ServiceSquad) {
        if constexpr (HasDirectConsumerRoles<CollectiveRecurrence>::value) {
          if (warp_squad_idx == 0) {
            run_role<typename CollectiveRecurrence::template ConsumerSlice<0, false>>(
                shared_storage, params.recurrence, params.problem_size, role_state);
          } else if (warp_squad_idx == 2) {
            run_role<typename CollectiveRecurrence::template ConsumerSlice<1, false>>(
                shared_storage, params.recurrence, params.problem_size, role_state);
          } else if (warp_squad_idx == 1) {
            run_role<typename CollectiveRecurrence::template ConsumerSlice<0, true>>(
                shared_storage, params.recurrence, params.problem_size, role_state);
          } else {
            run_role<typename CollectiveRecurrence::template ConsumerSlice<1, true>>(
                shared_storage, params.recurrence, params.problem_size, role_state);
          }
        } else {
          run_role<typename CollectiveRecurrence::ConsumerSquad>(
              shared_storage, params.recurrence, params.problem_size, role_state);
        }
        return;
      }
    } else {
      using OutputConsumer = typename CollectiveRecurrence::OutputConsumer;
      using StateConsumer  = typename CollectiveRecurrence::StateConsumer;
      if (warp_squad_idx == WarpSpecRole::OutputSquad) {
        run_role<OutputConsumer>(shared_storage, params.recurrence, params.problem_size, role_state);
        return;
      }
      if (warp_squad_idx == WarpSpecRole::StateSquad) {
        run_role<StateConsumer>(shared_storage, params.recurrence, params.problem_size, role_state);
        return;
      }
    }
    if (warp_idx == WarpSpecRole::DecayedWarp) {
      run_role<ProducerWarp0>(shared_storage, params.recurrence, params.problem_size, role_state);
    } else if (warp_idx == WarpSpecRole::RestoredWarp) {
      run_role<ProducerWarp1>(shared_storage, params.recurrence, params.problem_size, role_state);
    } else if (warp_idx == WarpSpecRole::InverseWarp) {
      run_role<ProducerWarp2>(shared_storage, params.recurrence, params.problem_size, role_state);
    } else {
      run_role<ProducerWarp3>(shared_storage, params.recurrence, params.problem_size, role_state);
    }
  }
};

}  // namespace mate::flat::kda
