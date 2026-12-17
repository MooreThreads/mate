#pragma once

#include <cstdint>

namespace mate::attention::fmha {

struct TileSchedulerArguments {
  int32_t const         num_blocks;
  int32_t const         num_head;
  int32_t const         num_batch;
  int32_t const         num_splits;
  int32_t const         qhead_per_khead;
  int32_t const         seqlen_q;
  int32_t const         seqlen_k;
  int32_t const         headdim;
  int32_t const         headdim_v;
  int32_t const         element_size;
  uint32_t const* const cu_seqlens = nullptr;
  uint32_t const* const seqused    = nullptr;

  // For Split-KV
  int32_t const* const num_splits_dynamic_ptr = nullptr;
  int32_t const* const batch_table_ptr        = nullptr;
  int32_t const* const num_m_blocks_ptr       = nullptr;
  // `prefix[b]` = valid m-blocks of batches `[0, b)`; the compacted slot space is
  // packed along it, so a slot's batch is one binary search away.
  int32_t const* const valid_m_blocks_prefix_ptr = nullptr;
};

template <bool HasCuseqlensQ, bool HasSequsedQ, bool PackGQA, int TileM, bool IsSplit>
struct SingleTileScheduler {
  using Arguments                   = TileSchedulerArguments;
  static constexpr bool HasMetadata = false;

  struct Params {
    int32_t const         num_blocks;
    int32_t const         num_head;
    int32_t const         num_batch;
    int32_t const         num_splits;
    int32_t const         qhead_per_khead;
    mutlass::FastDivmod   nsplits_divmod;
    int32_t               seqlen_q;
    uint32_t const* const cu_seqlens;
    uint32_t const* const seqused;
  };

  static Params to_underlying_arguments(TileSchedulerArguments const& args) {
    return Params{.num_blocks      = args.num_blocks,
                  .num_head        = args.num_head,
                  .num_batch       = args.num_batch,
                  .num_splits      = args.num_splits,
                  .qhead_per_khead = args.qhead_per_khead,
                  .nsplits_divmod  = mutlass::FastDivmod(!IsSplit ? 1 : args.num_splits),
                  .seqlen_q        = args.seqlen_q,
                  .cu_seqlens      = args.cu_seqlens,
                  .seqused         = args.seqused};
  }

  static dim3 get_grid_shape(Params const& params, int num_mp) {
    return {static_cast<uint32_t>(params.num_blocks),
            static_cast<uint32_t>((IsSplit ? 1 : params.num_splits) * params.num_head),
            static_cast<uint32_t>(params.num_batch)};
  }

  struct WorkTileInfo {
    int32_t block_idx = 0;
    int32_t head_idx  = 0;
    int32_t batch_idx = 0;
    int32_t split_idx = 0;

    MUTLASS_DEVICE
    bool is_valid(Params const& params) const {
      return batch_idx >= 0;
    }

    MUTLASS_DEVICE
    mute::tuple<int32_t, int32_t, int32_t, int32_t> get_block_coord(Params const& params) const {
      return {block_idx, head_idx, batch_idx, !IsSplit ? 0 : split_idx};
    }
  };

  MUTLASS_DEVICE
  WorkTileInfo get_initial_work(Params const& params) const {
    WorkTileInfo work_info{
        static_cast<int32_t>(blockIdx.x), static_cast<int32_t>(blockIdx.y), static_cast<int32_t>(blockIdx.z), 0};

    if constexpr (IsSplit) {
      int32_t split_idx;
      work_info.batch_idx = params.nsplits_divmod.divmod(split_idx, work_info.batch_idx);
      work_info.split_idx = split_idx;
    }
    bool is_valid_tile = true;
    if constexpr (HasCuseqlensQ || HasSequsedQ) {
      uint32_t seqlen = HasCuseqlensQ
                            ? (params.cu_seqlens[work_info.batch_idx + 1] - params.cu_seqlens[work_info.batch_idx])
                        : HasSequsedQ ? params.seqused[work_info.batch_idx]
                                      : params.seqlen_q;
      if constexpr (PackGQA) {
        seqlen *= params.qhead_per_khead;
      }
      // A tile is valid when its first row is still inside the sequence. Both operands are
      // cast so the product is unsigned and no sign extension can leak into the comparison
      // with seqlen.
      is_valid_tile = static_cast<uint32_t>(work_info.block_idx) * static_cast<uint32_t>(TileM) < seqlen;
    }
    work_info.batch_idx = is_valid_tile ? work_info.batch_idx : -1;
    return work_info;
  }

  MUTLASS_DEVICE
  WorkTileInfo get_next_work(Params const& params, WorkTileInfo const& current_work) const {
    return {0, 0, -1, 0};
  }
};

template <bool IsSplit = false>
struct StaticPersistentTileScheduler {
 protected:
  using SharedStorage = int;

 public:
  using Arguments                   = TileSchedulerArguments;
  static constexpr bool HasMetadata = true;

  struct Params {
    int32_t             total_blocks;    // Total number of tiles
    int32_t             num_batch;       // Batches in the (sorted) metadata order
    mutlass::FastDivmod m_block_divmod;  // num_blocks
    mutlass::FastDivmod head_divmod;     // num_head * num_splits
    mutlass::FastDivmod nsplits_divmod;  // num_splits
    int32_t const*      num_splits_dynamic_ptr;
    int32_t const*      batch_table_ptr;
    int32_t const*      num_m_blocks_ptr;
    int32_t const*      valid_m_blocks_prefix_ptr;
  };

  static Params to_underlying_arguments(TileSchedulerArguments const& args) {
    int total_blocks = args.num_blocks * args.num_head * args.num_batch * (!IsSplit ? 1 : args.num_splits);
    // std::cout << "total_blocks: " << total_blocks << ", num_blocks: " << args.num_blocks;
    // std::cout << ", num_head: " << args.num_head << ", num_batch: " << args.num_batch;
    // std::cout << ", num_splits: " << args.num_splits << std::endl;
    return Params{
        .total_blocks   = total_blocks,
        .num_batch      = args.num_batch,
        .m_block_divmod = mutlass::FastDivmod(args.num_blocks),
        .head_divmod    = mutlass::FastDivmod(args.num_head * (!IsSplit ? 1 : args.num_splits)),
        .nsplits_divmod = mutlass::FastDivmod(!IsSplit ? 1 : args.num_splits),

        .num_splits_dynamic_ptr    = args.num_splits_dynamic_ptr,
        .batch_table_ptr           = args.batch_table_ptr,
        .num_m_blocks_ptr          = args.num_m_blocks_ptr,
        .valid_m_blocks_prefix_ptr = args.valid_m_blocks_prefix_ptr,
    };
  }

  static dim3 get_grid_shape(Params const& params, int num_mp) {
    return {static_cast<uint32_t>(num_mp)};
  }

  struct WorkTileInfo {
    int32_t tile_idx;         // Slot in the compacted valid-tile space.
    int32_t tile_delta;       // Interleaved stride to this CTA's next slot.
    int32_t num_valid_tiles;  // Size of that space, fixed for the whole launch.

    // `num_head * num_splits`: the (head, split) columns of one batch.
    MUTLASS_DEVICE
    static int32_t num_head_splits(Params const& params) {
      return static_cast<int32_t>(params.head_divmod.divisor);
    }

    // Number of tiles that survive the metadata filter.
    //
    // A batch only owns `num_m_blocks[batch]` of the `num_blocks` m-blocks, and a
    // 1-token decode owns exactly one, so the uncompacted `num_blocks x num_head`
    // space of a decode-heavy batch is ~97% empty. The scheduler therefore walks
    // the valid tiles back to back instead: no iteration is spent on a tile that
    // the mainloop would immediately `continue` on.
    //
    // The compaction needs `valid_m_blocks_prefix_ptr`, i.e. the metadata kernel.
    // Without scheduler metadata the kernel instantiates SingleTileScheduler
    // instead (see the `std::conditional_t` in fwd_kern.j2) and filters with
    // `is_valid_tile` there, so both call styles stay statically dispatched.
    MUTLASS_DEVICE
    static int32_t count_valid_tiles(Params const& params) {
      return params.valid_m_blocks_prefix_ptr[params.num_batch] * num_head_splits(params);
    }

    MUTLASS_DEVICE
    bool is_valid(Params const&) const {
      // The bound is invariant for a launch and already lives in the work item, so
      // validating does not have to touch `params` again.
      return tile_idx < num_valid_tiles;
    }

    // Slot -> (m_block, head, batch, split).
    //
    // Slots are packed batch by batch and, inside one batch, head-major with the
    // m_block fastest. That keeps the visiting order of the uncompacted layout --
    // consecutive slots stay on the same sequence, so the KV of one sequence stays
    // resident while a CTA sweeps its m-blocks -- while dropping the empty tiles.
    MUTLASS_DEVICE
    mute::tuple<int32_t, int32_t, int32_t, int32_t> get_block_coord(Params const& params) const {
      // When no batch is filtered the compacted space equals the dense one, and the
      // plain divmods are the cheapest way to decode the slot.
      if (num_valid_tiles == params.total_blocks) {
        int32_t       block_idx = 0;
        int32_t       head_idx  = 0;
        int32_t       split_idx = 0;
        int32_t const batch_idx =
            params.head_divmod.divmod(head_idx, params.m_block_divmod.divmod(block_idx, tile_idx));
        if constexpr (IsSplit) {
          head_idx = params.nsplits_divmod.divmod(split_idx, head_idx);
        }
        return {block_idx, head_idx, batch_idx, split_idx};
      }

      int32_t const head_splits  = num_head_splits(params);
      int32_t const m_block_slot = tile_idx / head_splits;  // index among all valid m-blocks

      // Slots are packed batch by batch along `valid_m_blocks_prefix`, so the batch is
      // the last one whose prefix does not exceed this m-block index. Binary search
      // keeps the lookup O(log num_batch) instead of walking every batch's count.
      int32_t lo = 0;
      int32_t hi = params.num_batch - 1;
      while (lo < hi) {
        int32_t const mid = lo + (hi - lo + 1) / 2;
        if (params.valid_m_blocks_prefix_ptr[mid] <= m_block_slot) {
          lo = mid;
        } else {
          hi = mid - 1;
        }
      }
      // `batch_idx` is the position in the metadata's sorted batch order, not the
      // original batch id: the mainloop maps it through `batch_table_ptr` before it
      // touches cu_seqlens / seqused / page_table. The prefix array is monotone in
      // that same order.
      int32_t const batch_idx    = lo;
      int32_t const num_m_blocks = params.num_m_blocks_ptr[batch_idx];
      int32_t const within       = tile_idx - params.valid_m_blocks_prefix_ptr[batch_idx] * head_splits;

      // num_m_blocks differs per batch, so this stays a plain integer division instead
      // of a FastDivmod. It runs once per work tile, which is orders of magnitude
      // cheaper than the tile itself.
      int32_t block_idx = within % num_m_blocks;  // m_block fastest: keeps one sequence's KV hot
      int32_t head_idx  = within / num_m_blocks;
      int32_t split_idx = 0;
      if constexpr (IsSplit) {
        head_idx = params.nsplits_divmod.divmod(split_idx, head_idx);
      }
      return {block_idx, head_idx, batch_idx, split_idx};
    }
  };

  MUTLASS_DEVICE
  WorkTileInfo get_initial_work(Params const& params) const {
    int32_t const grid_size = static_cast<int32_t>(gridDim.x);
    int32_t const block_idx = static_cast<int32_t>(blockIdx.x);
    return {block_idx, 2 * grid_size - 1 - 2 * block_idx, WorkTileInfo::count_valid_tiles(params)};
  }

  MUTLASS_DEVICE
  void init_consumer() const {
  }

  MUTLASS_DEVICE
  void prefetch_next_work(Params const& params, WorkTileInfo& current_work) const {
  }

  MUTLASS_DEVICE
  WorkTileInfo get_next_work(Params const& params, WorkTileInfo const& current_work) const {
    int32_t const tile_delta = 2 * static_cast<int32_t>(gridDim.x) - current_work.tile_delta;
    return {current_work.tile_idx + current_work.tile_delta, tile_delta, current_work.num_valid_tiles};

    // int round_idx    = current_work.tile_idx / static_cast<int32_t>(gridDim.x) + 1;
    // int is_odd_round = round_idx & 1;

    // if (is_odd_round) {
    //   return {static_cast<int32_t>((round_idx + 1) * gridDim.x - blockIdx.x - 1)};
    // } else {
    //   return {current_work.tile_idx + static_cast<int32_t>(gridDim.x)};
    // }
  }
};

}  // namespace mate::attention::fmha
