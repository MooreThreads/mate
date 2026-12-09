#pragma once

#include <mute/tensor.hpp>
#include <mutlass/gemm/collective/collective_builder.hpp>

namespace mate::flat::kda {

template <class ArchTag, class Element, int Alignment, class BuilderStages, class KernelSchedule>
struct ChunkKdaMmaPolicy {
  static_assert(Alignment > 0);
  static_assert(BuilderStages::value >= 2, "the MUTLASS SQMMA layout builder needs at least two stages");

  template <class TileShape, class LayoutA, class LayoutB>
  using Collective = typename mutlass::gemm::collective::CollectiveBuilder<ArchTag,
                                                                           mutlass::arch::OpClassTensorOp,
                                                                           Element,
                                                                           LayoutA,
                                                                           Alignment,
                                                                           Element,
                                                                           LayoutB,
                                                                           Alignment,
                                                                           float,
                                                                           TileShape,
                                                                           mute::Shape<mute::_1, mute::_1, mute::_1>,
                                                                           BuilderStages,
                                                                           KernelSchedule>::CollectiveOp;
};

}  // namespace mate::flat::kda
