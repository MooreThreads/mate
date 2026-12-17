#pragma once

#include <mutlass/arch/barrier.hpp>

namespace mate {

// Alternate physical IDs so waiters from consecutive rounds use different barriers.
// Keep one instance per participating thread across calls. The same warps must
// finish each arrive()/wait() pair or sync() before arriving in the next round.
// The intervening round ensures all previous waits on a slot finish before reuse.
class Mp31AsyncBarrier {
  using AsyncBarrier = mutlass::arch::AsyncBarrier;

 public:
  static constexpr uint32_t NumBarriers = 2;

  MUTLASS_DEVICE
  explicit Mp31AsyncBarrier(uint32_t barrier_base = 0) : first_(barrier_base) {
  }

  // Initialize from one warp before releasing the participating warps.
  MUTLASS_DEVICE
  void init(uint32_t arrive_count) const {
    uint32_t const first_id = first_.get_barrier_id();
    AsyncBarrier::init(first_id, arrive_count, 0);
    AsyncBarrier::init(first_id + 1, arrive_count, 0);
  }

  // Use arrive<false>() with wait(phase) when the caller tracks the phase.
  template <bool record_phase = true>
  MUTLASS_DEVICE void arrive() {
    uint32_t const id = first_.get_barrier_id() + slot_;
    if constexpr (record_phase) {
      phase_ = AsyncBarrier::arrive<true>(id);
    } else {
      AsyncBarrier::arrive(id);
    }
  }

  // With both slots initialized to phase 0, the phases for successive rounds
  // are 0, 0, 1, 1, repeating. Only wait() advances the internal slot.
  MUTLASS_DEVICE
  void wait(uint32_t phase) {
    AsyncBarrier::wait(first_.get_barrier_id() + slot_, phase);
    slot_ ^= 1;
  }

  MUTLASS_DEVICE
  void wait() {
    wait(phase_);
  }

  MUTLASS_DEVICE
  void sync() {
    arrive();
    wait();
  }

 private:
  AsyncBarrier first_;
  uint32_t     slot_  = 0;
  uint32_t     phase_ = 0;
};

}  // namespace mate
