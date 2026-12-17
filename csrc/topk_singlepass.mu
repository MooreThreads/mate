// Single-pass exact TopK for large-vocabulary fp32 rows.
//
// Device code is muDNN's src/internal/kernels/ops/topk/topk_singlepass.mu,
// copied verbatim apart from __SYNCTHREADS_LM -> __syncthreads(). Hand-written
// equivalents of these routines were repeatedly slower, and two of the upstream
// contracts are load-bearing:
//
//   * MAXK must be 2x the largest k served (k <= MAXK/2). The in-loop
//     approximate compaction keeps a superset of k that must still fit the
//     staging area; with MAXK == k the superset is truncated and true top-k
//     members are lost silently, because scount still equals k so no rescan is
//     triggered.
//   * The open-filter threshold must be WordOf(0), a NaN, never 0.0f: the scan
//     tests !(value < threshold), so a 0.0f threshold rejects every negative.
//
// Selection: two 8-bit radix digits over a 1/wdiv window produce a threshold,
// then a single threshold scan appends candidates, the surviving set is compacted
// exactly, and the winners are emitted. Short-batch long-row shapes cut each row
// into chunks scanned in parallel and merged afterwards; everything else runs one
// block per row.
#include <musa.h>
#include <musa_runtime.h>
#include <mutlass/numeric_types.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>

#include "op_utils.hpp"

namespace dsfp32fast {

// Raw word of -inf for fp32: the smallest key in the ordered-key space, used to
// pad slots that hold no candidate.
constexpr unsigned kNegInfWord = 0xFF800000u;

// Chunk-local index no real candidate can have; marks a packed slot that holds no
// candidate (a row shorter than k leaves trailing chunks empty).
constexpr unsigned kPackPadIndex = 0xFFFFFFFFu;

constexpr int kThreads = 256;
// The merge runs one block per row; a full block hides candidate-load latency
// without competing with the scan for occupancy.
// 512 measures ~7% faster than 1024 here: the reduction is tiny, so a narrower
// block ramps up faster and wastes fewer idle warps.
constexpr int kMergeThreads = 512;
constexpr int kWdiv         = 32;  // prepass window = column / kWdiv
// The 30 KiB shared tile already caps MP31 occupancy. Use a looser
// register target there to keep the FP32 path out of local memory.
#if defined(__MUSA_ARCH__) && __MUSA_ARCH__ == 310
constexpr int kMinBlocks = 4;
#else
constexpr int kMinBlocks = 8;
#endif
// Prepass window floor in vectors: 1024 for a whole row, 256 for a split chunk
// (column/splits is short enough that 1024 would scan an eighth of it).
constexpr int kWvecFloorRow   = 1024;
constexpr int kWvecFloorSplit = 256;

// Candidates asked for in the prepass window, as a multiple of k. 16-bit data
// ties far more often than fp32, so 2x often leaves fewer than k survivors and
// forces a full rescan; 4x removes that.
template <typename T>
constexpr int MarginOf() {
  return sizeof(T) == 4 ? 2 : 4;
}

// MAXK is the trim-scratch cap, i.e. the largest k this instance accepts
// (k <= MAXK / 2). The open-filter rescan appends one 2048-element half at a
// time, so kScratch must cover k + 2048.
template <int MAXK>
struct SharedT {
  static constexpr int kMaxK    = MAXK;
  static constexpr int kScratch = (MAXK <= 1024) ? 2560 : 3072;
  static constexpr int kCap     = MAXK + kScratch;
  // One 64-bit word per candidate: {raw dword:32, index:32}.
  unsigned long long pair[kCap];
  unsigned           hist[256];
  unsigned           scount;
  unsigned           sthresh_key;  // 0 == open filter
  unsigned           sdigit;
  unsigned           sabove;
  unsigned           swrite;
  unsigned           seq;
  unsigned           dropped;  // append hit the capacity guard; force a rescan
};

// ---------------------------------------------------------------------------
// dtype traits: raw word -> 32-bit monotone key -> raw word
// ---------------------------------------------------------------------------
template <typename T>
struct SpTraits;

template <>
struct SpTraits<float> {
  using Word                = unsigned;
  static constexpr int kVec = 4;
  // +0.0 and -0.0 compare equal, so they must share one key; the raw transform
  // below would otherwise place -0.0 one step below +0.0. This is the same
  // normalisation the indexer's ordered() applies, i.e. the API's total order.
  static __device__ __forceinline__ unsigned Key(unsigned w) {
    const bool     nan = ((w & 0x7f800000u) == 0x7f800000u) && ((w & 0x007fffffu) != 0u);
    const unsigned nz  = (w == 0x80000000u) ? 0u : w;
    const unsigned m   = (nz & 0x80000000u) ? 0xffffffffu : 0x80000000u;
    return nan ? 0xffffffffu : (nz ^ m);
  }
  static __device__ __forceinline__ Word WordOf(unsigned key) {
    const unsigned m = (key & 0x80000000u) ? 0x80000000u : 0xffffffffu;
    return key ^ m;
  }
  static __device__ __forceinline__ float ValueOfWord(Word w) {
    return __uint_as_float(w);
  }
  static __device__ __forceinline__ float ValueOfKey(unsigned key) {
    return __uint_as_float(WordOf(key));
  }
};

// Threshold in the form the hit test consumes: fp32 value for fp32/bf16, raw
// 16-bit word for the fp16 packed compare.
template <typename Tr>
__device__ __forceinline__ void SetThreshold(unsigned key, float& thr_val, unsigned& thr_word16) {
  if constexpr (sizeof(typename Tr::Word) == 4) {
    thr_val = SpTraits<float>::ValueOfKey(key);
  } else if constexpr (Tr::kPackedHit) {
    thr_word16 = (unsigned)Tr::WordOf(key);
  } else {
    thr_val = Tr::ToFloat(Tr::WordOf(key));
  }
}

// Bucket holding the `remaining`-th largest element of sh.hist. Warp 0 does
// the suffix scan in registers.
template <typename Sh>
__device__ __forceinline__ void PickDigitFromHist(Sh& sh, unsigned remaining, int tid) {
  if (tid == 0) {
    sh.sdigit = 256u;
    sh.sabove = 0u;
  }
  __syncthreads();
  if (tid < 32) {
    unsigned h[8];
    unsigned local = 0;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      h[j] = sh.hist[tid * 8 + j];
      local += h[j];
    }
    unsigned pre = local;
#pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
      const unsigned v = __shfl_up_sync(0xffffffffu, pre, off);
      if (tid >= off) {
        pre += v;
      }
    }
    const unsigned grand = __shfl_sync(0xffffffffu, pre, 31);
    unsigned       acc   = grand - pre;
#pragma unroll
    for (int j = 7; j >= 0; --j) {
      // A lower lane also satisfies acc + h[j] >= remaining (its acc is larger),
      // so the upper bound alone lets several lanes race on sdigit/sabove. Require
      // the k-th element to actually lie inside the bucket.
      if (acc < remaining && acc + h[j] >= remaining) {
        sh.sdigit = (unsigned)(tid * 8 + j);
        sh.sabove = acc;
        break;
      }
      acc += h[j];
    }
  }
  __syncthreads();
}

// Merge-only candidate buffer: one block per row, so it can hold more slots
// than SharedT and lets k = 1024 use four chunks instead of two.
struct MergeSharedT {
  static constexpr int kScratch = 4096;
  static constexpr int kMaxK    = 1024;
  unsigned long long   pair[kScratch + kMaxK];
  unsigned             hist[256];
  unsigned             scount;
  unsigned             sthresh_key;
  unsigned             sdigit;
  unsigned             sabove;
  unsigned             swrite;
  unsigned             seq;
  unsigned             dropped;
};

// Reduces pair[0..scount) to the top-k and raises the threshold.
//   exact=false: stop at the digit whose bucket holds the k-th element and
//                keep every key >= that bucket's floor (a superset). If that
//                superset does not fit the staging area the remaining digits are
//                run and the reduction is redone exactly.
//   exact=true : run all four digits and keep exactly k.
// Ties at the cutoff are ordered by the smaller index, as the API promises.
template <typename Tr, typename Sh, int THREADS = kThreads>
__device__ __forceinline__ void Compact(Sh& sh, int k, int tid, bool exact) {
  constexpr int kScratch = Sh::kScratch;
  constexpr int kMaxK    = Sh::kMaxK;
  // 16-bit keys live in the high half: two digits are already exact.
  constexpr int kDigits = sizeof(typename Tr::Word) == 4 ? 4 : 2;
  auto          kKeyOf  = [](unsigned raw) -> unsigned { return Tr::Key(static_cast<typename Tr::Word>(raw)); };
  auto          kWordOf = [](unsigned key) -> unsigned { return static_cast<unsigned>(Tr::WordOf(key)); };
  unsigned      n       = sh.scount;
  // The early-exit predicate must agree across the block: a partial return
  // deadlocks on the first barrier below.
  const int n_gt_k = (n > (unsigned)k) ? 1 : 0;
  if (__syncthreads_or(n_gt_k) == 0) {
    return;
  }
  if (n > (unsigned)kScratch) {
    n = (unsigned)kScratch;
  }

  // The buffer holds raw dwords; map into the key space once per compaction.
  for (unsigned i = (unsigned)tid; i < n; i += THREADS) {
    sh.pair[i] = ((unsigned long long)kKeyOf((unsigned)(sh.pair[i] >> 32)) << 32) | (unsigned)sh.pair[i];
  }
  __syncthreads();

  unsigned desired   = 0;
  unsigned prefix    = 0;
  unsigned remaining = (unsigned)k;
  int      shift     = 24;
  int      resume    = 0;
  bool     approx    = false;
  unsigned keep      = 0;
  unsigned total     = (unsigned)k;

  // Two attempts at most. The approximate pass keeps every key >= its cutoff --
  // a superset that must still fit the staging area. When it does not, the tail
  // of that superset was thrown away, so `keep` no longer bounds the real cutoff
  // and the survivors below are already wrong; finish the remaining digits
  // instead (making `keep` exact) and redo the compaction. Recursion is not an
  // option here: this routine is __forceinline__ on the hot path.
  for (int attempt = 0; attempt < 2; ++attempt) {
    for (int p = resume; p < kDigits; ++p) {
      for (unsigned i = (unsigned)tid; i < 256u; i += THREADS) {
        sh.hist[i] = 0;
      }
      __syncthreads();
      for (unsigned i = (unsigned)tid; i < n; i += THREADS) {
        const unsigned key = (unsigned)(sh.pair[i] >> 32);
        if ((key & prefix) == desired) {
          atomicAdd(&sh.hist[(key >> shift) & 255u], 1u);
        }
      }
      __syncthreads();

      PickDigitFromHist(sh, remaining, tid);

      const unsigned digit = sh.sdigit;
      desired |= digit << shift;
      remaining -= sh.sabove;
      prefix |= 0xFFu << shift;
      shift -= 8;

      if (p == 1 && !exact) {
        approx = true;
        resume = 2;
        break;
      }
    }

    keep                   = desired;
    const unsigned want_eq = approx ? 0u : remaining;
    const unsigned gt      = (unsigned)k - want_eq;

    if (tid == 0) {
      sh.swrite = 0;
      sh.seq    = 0;
    }
    __syncthreads();

    for (unsigned i = (unsigned)tid; i < n; i += THREADS) {
      const unsigned long long pi   = sh.pair[i];
      const unsigned           key  = (unsigned)(pi >> 32);
      const bool               take = approx ? (key >= keep) : (key > keep);
      if (take) {
        const unsigned slot = atomicAdd(&sh.swrite, 1u);
        if (slot < (unsigned)kMaxK) {
          sh.pair[kScratch + slot] = pi;
        }
      }
    }
    __syncthreads();

    if (!approx) {
      for (unsigned i = (unsigned)tid; i < n; i += THREADS) {
        const unsigned long long pi = sh.pair[i];
        if ((unsigned)(pi >> 32) == keep) {
          const unsigned slot = atomicAdd(&sh.seq, 1u);
          if (slot < want_eq && gt + slot < (unsigned)kMaxK) {
            // keep the original index of this equal element
            sh.pair[kScratch + gt + slot] = ((unsigned long long)keep << 32) | (unsigned)pi;
          }
        }
      }
      __syncthreads();

      // The API breaks equal scores by the smaller index, but the fill above
      // hands out slots in whatever order the atomicAdd runs. Only a contested
      // cutoff -- more ties than slots -- has to be decided: locate the
      // want_eq-th smallest tie index with four 8-bit index digits, then keep
      // the ties at or below it. Without this an all-equal row returns an
      // arbitrary k of them. The gate keeps the normal path at one comparison.
      if (sh.seq > want_eq) {
        unsigned iprefix  = 0;
        unsigned idesired = 0;
        unsigned ir       = want_eq;
        for (int p = 0; p < 4; ++p) {
          const int ishift = 24 - 8 * p;
          for (unsigned i = (unsigned)tid; i < 256u; i += THREADS) {
            sh.hist[i] = 0;
          }
          __syncthreads();
          for (unsigned i = (unsigned)tid; i < n; i += THREADS) {
            const unsigned long long pi  = sh.pair[i];
            const unsigned           idx = (unsigned)pi;
            if ((unsigned)(pi >> 32) == keep && (idx & iprefix) == idesired) {
              atomicAdd(&sh.hist[(idx >> ishift) & 255u], 1u);
            }
          }
          __syncthreads();
          if (tid == 0) {
            // Buckets ascend, so the first bucket whose running count reaches
            // `ir` holds the ir-th smallest index of this tie set.
            unsigned acc = 0;
            sh.sdigit    = 255u;
            sh.sabove    = 0;
            for (unsigned b = 0; b < 256u; ++b) {
              const unsigned c = sh.hist[b];
              if (acc + c >= ir) {
                sh.sdigit = b;
                sh.sabove = acc;
                break;
              }
              acc += c;
            }
          }
          __syncthreads();
          idesired |= sh.sdigit << ishift;
          ir -= sh.sabove;
          iprefix |= 0xFFu << ishift;
        }
        if (tid == 0) {
          sh.seq = 0;
        }
        __syncthreads();
        for (unsigned i = (unsigned)tid; i < n; i += THREADS) {
          const unsigned long long pi = sh.pair[i];
          if ((unsigned)(pi >> 32) == keep && (unsigned)pi <= idesired) {
            const unsigned slot = atomicAdd(&sh.seq, 1u);
            if (gt + slot < (unsigned)kMaxK) {
              sh.pair[kScratch + gt + slot] = ((unsigned long long)keep << 32) | (unsigned)pi;
            }
          }
        }
        __syncthreads();
      }
    }

    if (approx && sh.swrite > (unsigned)kMaxK) {
      if (attempt == 0) {
        approx = false;
        __syncthreads();
        continue;
      }
    }
    total = approx ? sh.swrite : (unsigned)k;
    break;
  }

  if (total > (unsigned)kMaxK) {
    total = (unsigned)kMaxK;
  }
  for (unsigned i = (unsigned)tid; i < total; i += THREADS) {
    const unsigned long long p = sh.pair[kScratch + i];
    sh.pair[i]                 = ((unsigned long long)kWordOf((unsigned)(p >> 32)) << 32) | (unsigned)p;
  }
  __syncthreads();

  if (tid == 0) {
    sh.scount      = total;
    sh.sthresh_key = keep;
  }
  __syncthreads();
}

template <typename Tr, int Threads>
__device__ __forceinline__ void SortSelected(unsigned long long* pair, unsigned nsurv, int k, int tid) {
  using Word = typename Tr::Word;
  // Order survivors descending in shared memory (bitonic over k slots).
  unsigned m = 1u;
  while (m < (unsigned)k) {
    m <<= 1;
  }
  // Initialize every slot past the actual survivors, including short
  // prefixes. The invalid index sorts after real candidates with -inf.
  for (unsigned i = nsurv + (unsigned)tid; i < m; i += Threads) {
    pair[i] = ((unsigned long long)kNegInfWord << 32) | kPackPadIndex;
  }
  __syncthreads();
  const auto rank = [](unsigned long long entry) {
    return (static_cast<unsigned long long>(Tr::Key(static_cast<Word>(entry >> 32))) << 32) |
           ~static_cast<unsigned>(entry);
  };
  for (unsigned size = 2; size <= m; size <<= 1) {
    unsigned stride = size >> 1;
    for (; stride >= 32; stride >>= 1) {
      for (unsigned i = tid; i < m; i += Threads) {
        const unsigned partner = i ^ stride;
        if (partner > i) {
          const auto left = pair[i], right = pair[partner];
          const bool descending = (i & size) == 0;
          if (descending ? rank(left) < rank(right) : rank(left) > rank(right)) {
            pair[i]       = right;
            pair[partner] = left;
          }
        }
      }
      __syncthreads();
    }
    // Sorting widths below a warp use a mask with only live lanes.
    const unsigned mask = m < 32 ? (1u << m) - 1 : 0xffffffffu;
    for (unsigned i = tid; i < m; i += Threads) {
      auto current      = pair[i];
      auto current_rank = rank(current);
      for (unsigned local_stride = stride; local_stride; local_stride >>= 1) {
        const auto other      = __shfl_xor_sync(mask, current, local_stride);
        const auto other_rank = rank(other);
        const bool higher     = ((i & size) == 0) == ((i & local_stride) == 0);
        if (higher ? current_rank < other_rank : current_rank > other_rank) {
          current      = other;
          current_rank = other_rank;
        }
      }
      pair[i] = current;
    }
    __syncthreads();
  }
}

template <typename T, typename Idx, int MAXK, bool PACKED = false, bool WANT_VALUE = false, bool SORTED = false>
__global__ void __launch_bounds__(kThreads, kMinBlocks) TopKSinglePassKernel(T* __restrict__ out,
                                                                             Idx* __restrict__ indices,
                                                                             const T* __restrict__ in,
                                                                             const int* __restrict__ row_end,
                                                                             int   rows,
                                                                             int   column,
                                                                             int   k,
                                                                             int   wvec_floor,
                                                                             int   sentinel,
                                                                             float vfill,
                                                                             int   split_count) {
  using Tr                  = SpTraits<T>;
  using Word                = typename Tr::Word;
  constexpr int kVec        = Tr::kVec;                  // elements per 16 B
  constexpr int kBatch      = 4096 / (kThreads * kVec);  // fp32 4, 16-bit 2
  constexpr int kHalf       = kBatch / 2;
  constexpr int kCheckSlack = 2048;  // hits assumed by the capacity check
  constexpr int kStride     = kThreads * kBatch;
  constexpr int kCheckEvery = 16;
  static_assert(kBatch % 2 == 0, "tile must split into two halves");

  __shared__ SharedT<MAXK> sh;

  const int tid = threadIdx.x;
  // Row stride in 16-byte vectors is fixed; the *length* can vary per row.
  const int   stride_vec = column / kVec;
  const int4* rp         = reinterpret_cast<const int4*>(in);

  for (int row = blockIdx.x; row < rows; row += gridDim.x) {
    if (tid == 0) {
      sh.scount      = 0;
      sh.dropped     = 0;
      sh.sthresh_key = 0u;  // open filter
    }
    __syncthreads();

    float    thr_val    = 0.0f;
    unsigned thr_word16 = 0u;
    // `row` is a chunk index when split_count > 1. Derive this chunk's valid
    // length from the owning row's end, clamped to the chunk size.
    const int split_of   = (split_count > 0) ? split_count : 1;
    const int owner      = row / split_of;
    const int within     = row % split_of;
    const int total      = column * split_of;
    const int end_of_row = (row_end == nullptr) ? total : (row_end[owner] < total ? row_end[owner] : total);
    int       len        = end_of_row - within * column;
    if (len < 0) {
      len = 0;
    } else if (len > column) {
      len = column;
    }
    const int       nvec    = len / kVec;  // whole vectors; the tail is handled separately
    const long long row_off = (long long)row * stride_vec;

    // Window prepass: two 8-bit radix digits over the first 1/wdiv of the row
    // estimate its k-th key, which keeps the append rate low for the scan.
    auto prepass = [&](int wdiv) -> unsigned {
      int wvec = nvec / wdiv;
      if (wvec < wvec_floor) {
        wvec = (nvec < wvec_floor) ? nvec : wvec_floor;
      }
      unsigned desired     = 0;
      unsigned prefix_mask = 0;
      // The window floor can make it wider than column / wdiv. In that case
      // the fixed target underestimates the survivors and short rows rescan,
      // so follow the window when it is clearly wider (>= 1.5x). 32-bit math
      // on purpose: 64-bit intermediates cost registers in the hot kernel.
      unsigned       remaining = (k * MarginOf<T>() + wdiv - 1) / wdiv;
      const unsigned rem_win   = (2u * (unsigned)k * (unsigned)wvec + (unsigned)nvec - 1) / (unsigned)nvec;
      if (rem_win > remaining + remaining / 2) {
        remaining = rem_win;
      }
      if (remaining < 1u) {
        remaining = 1u;
      }
      for (int p = 0; p < 2; ++p) {
        const int shift = 24 - 8 * p;
        for (int i = tid; i < 256; i += kThreads) {
          sh.hist[i] = 0;
        }
        __syncthreads();
        for (int v = tid; v < wvec; v += kThreads) {
          const int4 r = rp[row_off + v];
          Word       w[kVec];
          *reinterpret_cast<int4*>(w) = r;
#pragma unroll
          for (int j = 0; j < kVec; ++j) {
            const unsigned key = Tr::Key(w[j]);
            if ((key & prefix_mask) == desired) {
              atomicAdd(&sh.hist[(key >> shift) & 255u], 1u);
            }
          }
        }
        __syncthreads();
        PickDigitFromHist(sh, remaining, tid);
        desired |= sh.sdigit << shift;
        remaining -= sh.sabove;
        prefix_mask |= 0xFFu << shift;
      }
      return desired;
    };

    // A valid prefix shorter than one 16-byte vector has no window to pre-scan
    // (the window arithmetic would also divide by zero). Fall back to the open
    // filter, which keeps the whole prefix -- at most three elements.
    unsigned thr = (nvec > 0) ? prepass(kWdiv) : 0u;
    SetThreshold<Tr>(thr, thr_val, thr_word16);

    // Scan. Pass 1 retries with a 4x wider prepass window when the first
    // threshold lost candidates or the buffer overflowed; that keeps the
    // rescan filtered instead of appending every element. Pass 2 is the
    // open-filter fallback and always has enough survivors.
    for (int pass = 0; pass < 3; ++pass) {
      if (pass > 0) {
        if (tid == 0) {
          sh.scount  = 0;
          sh.dropped = 0;
        }
        __syncthreads();
        thr = (pass == 1 && nvec > 0) ? prepass(kWdiv / 4) : 0u;
        SetThreshold<Tr>(thr, thr_val, thr_word16);
        __syncthreads();
      }
      for (int v0 = 0; v0 < nvec; v0 += kStride) {
        const bool full_tile = (v0 + kStride <= nvec);
        int4       raw[kBatch];
        if (full_tile) {
#pragma unroll
          for (int b = 0; b < kBatch; ++b) {
            raw[b] = rp[row_off + v0 + tid + b * kThreads];
          }
        } else {
#pragma unroll
          for (int b = 0; b < kBatch; ++b) {
            const int v = v0 + tid + b * kThreads;
            raw[b]      = (v < nvec) ? rp[row_off + v] : make_int4(0, 0, 0, 0);
          }
        }

        alignas(16) Word words[kBatch * kVec];
#pragma unroll
        for (int b = 0; b < kBatch; ++b) {
          *reinterpret_cast<int4*>(words + b * kVec) = raw[b];
        }

        // One bit per element. Every dtype is an unordered `>=`, so NaN and
        // ties at the threshold both hit; the tail lane's invalid elements
        // stay 0.
        unsigned hms[kBatch];
#pragma unroll
        for (int b = 0; b < kBatch; ++b) {
          const int v  = v0 + tid + b * kThreads;
          unsigned  hm = 0;
          if (full_tile || (v < nvec)) {
#pragma unroll
            for (int j = 0; j < kVec; ++j) {
              if constexpr (sizeof(T) == 4) {
                const float fv = __uint_as_float((unsigned)words[b * kVec + j]);
                hm |= (!(fv < thr_val)) ? (1u << j) : 0u;
              } else if constexpr (Tr::kPackedHit) {
                const unsigned w2 = reinterpret_cast<const unsigned*>(words + b * kVec)[j >> 1];
                const unsigned m  = Tr::Mask(w2, thr_word16 | (thr_word16 << 16));
                hm |= ((m >> (16 * (j & 1))) & 0xFFFFu) ? (1u << j) : 0u;
              } else {
                const unsigned w2 = reinterpret_cast<const unsigned*>(words + b * kVec)[j >> 1];
                const float    fv = Tr::ToFloat((unsigned short)(w2 >> (16 * (j & 1))));
                hm |= (!(fv < thr_val)) ? (1u << j) : 0u;
              }
            }
          }
          hms[b] = hm;
        }

        // The open-filter rescan (pass 1) hits every element, so one tile
        // would exceed kScratch. There the append is split in two halves and
        // an exact compaction between them leaves k, keeping k + half <=
        // kScratch. Pass 0 appends the whole tile at once.
        if (pass == 0) {
          unsigned anyhm = 0;
#pragma unroll
          for (int b = 0; b < kBatch; ++b) {
            anyhm |= hms[b];
          }
          // One slot claim per thread per tile, then the 64-bit pair writes.
          if (anyhm) {
            unsigned total = 0;
#pragma unroll
            for (int b = 0; b < kBatch; ++b) {
              total += __popc(hms[b]);
            }
            unsigned slot = atomicAdd(&sh.scount, total);
            if (slot + total > (unsigned)SharedT<MAXK>::kScratch) {
              sh.dropped = 1u;
            } else {
#pragma unroll
              for (int b = 0; b < kBatch; ++b) {
                const unsigned hm = hms[b];
                if (hm == 0) {
                  continue;
                }
                const int base = (v0 + tid + b * kThreads) * kVec;
#pragma unroll
                for (int j = 0; j < kVec; ++j) {
                  if (hm & (1u << j)) {
                    sh.pair[slot] = ((unsigned long long)(unsigned)words[b * kVec + j] << 32) | (unsigned)(base + j);
                    ++slot;
                  }
                }
              }
            }
          }
        } else {
#pragma unroll
          for (int h = 0; h < 2; ++h) {
            const int b0    = h * kHalf;
            unsigned  anyhm = 0;
#pragma unroll
            for (int b = 0; b < kHalf; ++b) {
              anyhm |= hms[b0 + b];
            }
            if (anyhm) {
              unsigned total = 0;
#pragma unroll
              for (int b = 0; b < kHalf; ++b) {
                total += __popc(hms[b0 + b]);
              }
              unsigned slot = atomicAdd(&sh.scount, total);
              if (slot + total > (unsigned)SharedT<MAXK>::kScratch) {
                sh.dropped = 1u;
              } else {
#pragma unroll
                for (int b = 0; b < kHalf; ++b) {
                  const unsigned hm = hms[b0 + b];
                  if (hm == 0) {
                    continue;
                  }
                  const int base = (v0 + tid + (b0 + b) * kThreads) * kVec;
#pragma unroll
                  for (int j = 0; j < kVec; ++j) {
                    if (hm & (1u << j)) {
                      sh.pair[slot] =
                          ((unsigned long long)(unsigned)words[(b0 + b) * kVec + j] << 32) | (unsigned)(base + j);
                      ++slot;
                    }
                  }
                }
              }
            }
            if (h == 0) {
              __syncthreads();
              // k > 512 instance must stay inside kScratch (k itself is 2x).
              constexpr unsigned kMidCap = (MAXK > 1024) ? SharedT<MAXK>::kScratch : SharedT<MAXK>::kCap;
              if (sh.scount + (unsigned)(kHalf * kThreads * kVec) > kMidCap) {
                Compact<Tr>(sh, k, tid, true);
                thr = sh.sthresh_key;
                SetThreshold<Tr>(thr, thr_val, thr_word16);
              }
            }
          }
        }

        // Capacity check every kCheckEvery tiles (always at the row end): the
        // barrier cuts the cross-tile load overlap and the hit rate is only
        // ~k/B. Overshooting kScratch in between trips the append guard above
        // and forces a rescan, which is still correct. Pass 1 is the open
        // filter rescan and fills every tile, so it checks every tile.
        const int  check_every = (pass == 0) ? kCheckEvery : 1;
        const bool check_now   = (((v0 / kStride) & (check_every - 1)) == (check_every - 1)) || (v0 + kStride >= nvec);
        if (!check_now) {
          continue;
        }
        __syncthreads();
        // The k > 512 instance has only kScratch of headroom, so it compacts
        // exactly and more often.
        constexpr bool kBig      = (MAXK > 1024);
        const unsigned check_cap = (pass == 0 || !kBig) ? SharedT<MAXK>::kCap : SharedT<MAXK>::kScratch;
        if (sh.scount + kCheckSlack > check_cap) {
          Compact<Tr>(sh, k, tid, kBig && pass == 1);
          thr = sh.sthresh_key;
          SetThreshold<Tr>(thr, thr_val, thr_word16);
        }
      }

      // DeepSelect rows can be shorter than `column` (the `end` bound) and the
      // length need not be a multiple of kVec; fold the leftover elements in
      // before the trim. The predicate is block-uniform.
      const int tail0 = nvec * kVec;
      if (tail0 != len) {
        for (int j = tid; j < len - tail0; j += kThreads) {
          const float fv = in[(long long)row * column + tail0 + j];
          if (!(fv < thr_val)) {
            const unsigned slot = atomicAdd(&sh.scount, 1u);
            if (slot < (unsigned)SharedT<MAXK>::kScratch) {
              sh.pair[slot] = ((unsigned long long)__float_as_uint(fv) << 32) | (unsigned)(tail0 + j);
            } else {
              sh.dropped = 1u;
            }
          }
        }
        __syncthreads();
      }

      Compact<Tr>(sh, k, tid, true);
      if (sh.scount >= (unsigned)k && sh.dropped == 0u) {
        break;
      }
      // No reset here: it would race with the exit test above (a thread still
      // reading sh.dropped after thread 0 cleared it would diverge into a
      // __syncthreads()). The loop head already resets it.
    }

    const unsigned nsurv = sh.scount;
    if (SORTED && !PACKED) {
      SortSelected<Tr, kThreads>(sh.pair, nsurv, k, tid);
    }
    if constexpr (PACKED) {
      // Split path: packed {raw word, chunk-local index}, so the merge
      // bulk-copies instead of repacking.
      unsigned long long* pk = reinterpret_cast<unsigned long long*>(out);
      // Pad the slots past the survivors with the -inf word. Word 0 is +0.0,
      // which outranks every negative value, so a padded slot could win the merge.
      for (int i = tid; i < k; i += kThreads) {
        // kPackPadIndex cannot collide with a chunk-local index (those are
        // smaller than a chunk), so the merge can drop these unambiguously.
        pk[(long long)row * k + i] =
            (i < (int)nsurv) ? sh.pair[i] : (((unsigned long long)kNegInfWord << 32) | kPackPadIndex);
      }
    } else {
      for (int i = tid; i < k; i += kThreads) {
        // A row whose valid prefix is shorter than k keeps only nsurv winners;
        // the rest are fill entries, whether or not the output was sorted.
        const bool               valid = (unsigned)i < nsurv;
        const unsigned long long p     = valid ? sh.pair[i] : 0ull;
        if (WANT_VALUE) {
          const auto word = static_cast<Word>(p >> 32);
          const auto id   = static_cast<unsigned>(p);
          // Radix treats signed zeros as equal. Restore the original zero
          // when writing a returned value.
          out[(long long)row * k + i] =
              valid ? (word == 0 ? in[(long long)row * column + id] : Tr::ValueOfWord(word)) : vfill;
        }
        indices[(long long)row * k + i] = valid ? static_cast<Idx>((unsigned)p) : static_cast<Idx>(sentinel);
      }
    }
    __syncthreads();
  }
}

// Merges the per-chunk top-k of one row into its final top-k. Entry j belongs
// to chunk j / k with a chunk-local index, so the column index is
// (j / k) * chunk + cidx[j].
template <typename T, typename Idx, bool WANT_VALUE = false, bool SORTED = false>
__global__ void __launch_bounds__(kMergeThreads, 1) TopKMergeKernel(T* __restrict__ out,
                                                                    Idx* __restrict__ indices,
                                                                    const T* __restrict__ input,
                                                                    const unsigned long long* __restrict__ cand,
                                                                    int   rows,
                                                                    int   chunk,
                                                                    int   splits,
                                                                    int   k,
                                                                    int   sentinel,
                                                                    float vfill) {
  using Tr   = SpTraits<T>;
  using Word = typename Tr::Word;
  __shared__ MergeSharedT sh;

  const int tid = threadIdx.x;
  const int n   = splits * k;
  if (n > MergeSharedT::kScratch) {
    return;  // the host picks splits so that splits * k fits the trim scratch
  }

  for (int row = blockIdx.x; row < rows; row += gridDim.x) {
    const unsigned long long* rp = cand + (long long)row * n;

    // Packed candidates: one contiguous read, only the index field is rebased.
    // Slots a chunk left empty are marked with kPackPadIndex and dropped here, so
    // a row shorter than k keeps its real winners and fills the rest afterwards.
    if (tid == 0) {
      sh.scount  = 0u;
      sh.dropped = 0u;
    }
    __syncthreads();
    for (int i = tid; i < n; i += kMergeThreads) {
      const unsigned long long p = rp[i];
      if ((unsigned)p == kPackPadIndex) {
        continue;
      }
      const unsigned slot = atomicAdd(&sh.scount, 1u);
      if (slot < (unsigned)MergeSharedT::kScratch) {
        const unsigned gidx = (unsigned)((i / k) * chunk + (int)(unsigned)p);
        sh.pair[slot]       = (p & 0xFFFFFFFF00000000ull) | gidx;
      }
    }
    __syncthreads();
    if (tid == 0 && sh.scount > (unsigned)MergeSharedT::kScratch) {
      sh.scount = (unsigned)MergeSharedT::kScratch;
    }
    __syncthreads();
    Compact<Tr, MergeSharedT, kMergeThreads>(sh, k, tid, true);
    const unsigned nsurv = sh.scount;
    if constexpr (SORTED) SortSelected<Tr, kMergeThreads>(sh.pair, nsurv, k, tid);
    for (int i = tid; i < k; i += kMergeThreads) {
      const bool               valid = (unsigned)i < nsurv;
      const unsigned long long p     = sh.pair[i];
      if (WANT_VALUE) {
        const auto word = static_cast<Word>(p >> 32);
        const auto id   = static_cast<unsigned>(p);
        out[(long long)row * k + i] =
            valid ? (word == 0 ? input[(long long)row * chunk * splits + id] : Tr::ValueOfWord(word)) : vfill;
      }
      indices[(long long)row * k + i] = valid ? static_cast<Idx>((unsigned)p) : static_cast<Idx>(sentinel);
    }
    __syncthreads();
  }
}

constexpr int kSampleSplits = 16;
constexpr int kPartCapacity = 256;

struct SampleHistogram {
  unsigned hist[256];
  unsigned sdigit, sabove;
};

// Every partition derives the same cutoff from the row prefix. Its partition
// contributes all values at or above that cutoff, including NaNs.
__global__ void __launch_bounds__(256, 4) GatherSampledFp32(const float* __restrict__ input,
                                                            int width,
                                                            int k,
                                                            int* __restrict__ part_count,
                                                            unsigned long long* __restrict__ candidates) {
  constexpr int              Threads = 256, Samples = 2048;
  __shared__ SampleHistogram sh;
  __shared__ int             count;
  using Tr          = SpTraits<float>;
  const int    tid  = threadIdx.x;
  const int    part = blockIdx.x, row = blockIdx.y;
  const float* source = input + static_cast<long long>(row) * width;
  const int    group  = row * kSampleSplits + part;
  sh.hist[tid]        = 0;
  if (tid == 0) count = 0;
  unsigned keys[Samples / Threads];
#pragma unroll
  for (int j = 0; j < Samples / Threads; ++j) keys[j] = Tr::Key(__float_as_uint(source[tid + j * Threads]));
  __syncthreads();
#pragma unroll
  for (int j = 0; j < Samples / Threads; ++j) atomicAdd(sh.hist + (keys[j] >> 24), 1u);
  __syncthreads();
  const unsigned rank = (3 * k * Samples + width - 1) / width;
  PickDigitFromHist(sh, rank, tid);
  const unsigned high = sh.sdigit, above = sh.sabove;
  sh.hist[tid] = 0;
  __syncthreads();
#pragma unroll
  for (int j = 0; j < Samples / Threads; ++j) {
    if ((keys[j] >> 24) == high) atomicAdd(sh.hist + ((keys[j] >> 16) & 255u), 1u);
  }
  __syncthreads();
  PickDigitFromHist(sh, rank - above, tid);
  const float   cutoff  = Tr::ValueOfKey((high << 24) | (sh.sdigit << 16));
  const int     vectors = width / 4;
  const int     span    = (vectors + kSampleSplits - 1) / kSampleSplits;
  const int     end     = min((part + 1) * span, vectors);
  const float4* vector  = reinterpret_cast<const float4*>(source);
  auto*         dst     = candidates + group * kPartCapacity;
  for (int vec = part * span + tid; vec < end; vec += Threads) {
    const float4 load     = vector[vec];
    const float  values[] = {load.x, load.y, load.z, load.w};
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      if (!(values[j] < cutoff)) {
        const int slot = atomicAdd(&count, 1);
        if (slot < kPartCapacity)
          dst[slot] =
              (static_cast<unsigned long long>(__float_as_uint(values[j])) << 32) | static_cast<unsigned>(vec * 4 + j);
      }
    }
  }
  __syncthreads();
  if (tid == 0) part_count[group] = count;
}

__device__ __forceinline__ void SelectSampleFallback(const float* source, int width, int k, MergeSharedT& sh) {
  using Tr         = SpTraits<float>;
  const int tid    = threadIdx.x;
  unsigned  prefix = 0, mask = 0, needed = k;
  for (int shift = 24; shift >= 0; shift -= 8) {
    if (tid < 256) sh.hist[tid] = 0;
    __syncthreads();
    for (int i = tid; i < width; i += kMergeThreads) {
      const unsigned key = Tr::Key(__float_as_uint(source[i]));
      if ((key & mask) == prefix) atomicAdd(sh.hist + ((key >> shift) & 255u), 1u);
    }
    __syncthreads();
    PickDigitFromHist(sh, needed, tid);
    prefix |= sh.sdigit << shift;
    needed -= sh.sabove;
    mask |= 255u << shift;
  }
  if (tid == 0) sh.swrite = 0;
  __syncthreads();
  for (int i = tid; i < width; i += kMergeThreads) {
    const unsigned raw = __float_as_uint(source[i]);
    if (Tr::Key(raw) > prefix) {
      const unsigned slot = atomicAdd(&sh.swrite, 1u);
      sh.pair[slot]       = (static_cast<unsigned long long>(raw) << 32) | static_cast<unsigned>(i);
    }
  }
  __syncthreads();
  // Visit tiles in column order. A warp ballot gives every tie its stable local
  // rank, and the first warp supplies exclusive offsets for successive warps.
  const unsigned above = k - needed;
  const int      lane = tid & 31, warp = tid / 32;
  const unsigned below = (1u << lane) - 1;
  unsigned       ties  = 0;
  for (int tile = 0; tile < width && ties < needed; tile += kMergeThreads) {
    const unsigned i     = tile + tid;
    const unsigned raw   = i < static_cast<unsigned>(width) ? __float_as_uint(source[i]) : 0u;
    const bool     equal = i < static_cast<unsigned>(width) && Tr::Key(raw) == prefix;
    const unsigned hits  = __ballot_sync(0xffffffffu, equal);
    if (lane == 0) sh.hist[warp] = __popc(hits);
    __syncthreads();
    if (warp == 0) {
      unsigned scan = lane < kMergeThreads / 32 ? sh.hist[lane] : 0u;
#pragma unroll
      for (int offset = 1; offset < 32; offset <<= 1) {
        const unsigned other = __shfl_up_sync(0xffffffffu, scan, offset);
        if (lane >= offset) scan += other;
      }
      sh.hist[lane] = scan;
    }
    __syncthreads();
    const unsigned rank = ties + (warp == 0 ? 0u : sh.hist[warp - 1]) + __popc(hits & below);
    if (equal && rank < needed) sh.pair[above + rank] = (static_cast<unsigned long long>(raw) << 32) | i;
    ties += sh.hist[kMergeThreads / 32 - 1];
    __syncthreads();
  }
}

// Keep each rank in registers and exchange it via shuffles or shared memory.
__device__ __forceinline__ unsigned SortSampledFp32(unsigned long long* pairs, int tid) {
  using Tr                       = SpTraits<float>;
  const unsigned long long pair  = pairs[tid];
  unsigned                 key   = Tr::Key(static_cast<unsigned>(pair >> 32));
  unsigned                 index = ~static_cast<unsigned>(pair);
  __syncthreads();
  for (int size = 2; size <= kMergeThreads; size <<= 1) {
    for (int stride = size >> 1; stride; stride >>= 1) {
      unsigned other_key, other_index;
      if (stride >= 32) {
        pairs[tid] = (static_cast<unsigned long long>(key) << 32) | index;
        __syncthreads();
        const unsigned long long other = pairs[tid ^ stride];
        other_key                      = other >> 32;
        other_index                    = other;
        __syncthreads();
      } else {
        other_key   = __shfl_xor_sync(0xffffffffu, key, stride);
        other_index = __shfl_xor_sync(0xffffffffu, index, stride);
      }
      const bool higher       = ((tid & size) == 0) == ((tid & stride) == 0);
      const bool other_higher = other_key > key || (other_key == key && other_index > index);
      if (higher == other_higher) {
        key   = other_key;
        index = other_index;
      }
    }
  }
  return ~index;
}

__global__ void __launch_bounds__(kMergeThreads, 1) FinishSampledFp32(const float* __restrict__ input,
                                                                      int width,
                                                                      int k,
                                                                      const int* __restrict__ part_count,
                                                                      const unsigned long long* __restrict__ candidates,
                                                                      float* __restrict__ values,
                                                                      int* __restrict__ indices) {
  using Tr = SpTraits<float>;
  __shared__ MergeSharedT sh;
  const int               tid = threadIdx.x, row = blockIdx.x;
  const float*            source = input + static_cast<long long>(row) * width;
  const int               group  = row * kSampleSplits;
  if (tid < 32) {
    const int count = tid < kSampleSplits ? part_count[group + tid] : 0;
    int       scan  = count;
#pragma unroll
    for (int offset = 1; offset < 32; offset <<= 1) {
      const int other = __shfl_up_sync(0xffffffffu, scan, offset);
      if (tid >= offset) scan += other;
    }
    const bool overflow = __any_sync(0xffffffffu, count > kPartCapacity);
    if (tid < kSampleSplits) sh.hist[tid] = scan - count;
    if (tid == 31) sh.scount = overflow ? 0 : scan;
  }
  __syncthreads();
  if (sh.scount < static_cast<unsigned>(k)) {
    SelectSampleFallback(source, width, k, sh);
  } else {
    for (int i = tid; i < kSampleSplits * kPartCapacity; i += kMergeThreads) {
      const int part = i / kPartCapacity, entry = i % kPartCapacity;
      if (entry < part_count[group + part]) sh.pair[sh.hist[part] + entry] = candidates[group * kPartCapacity + i];
    }
    __syncthreads();
    Compact<Tr, MergeSharedT, kMergeThreads>(sh, k, tid, true);
  }
  const unsigned idx     = SortSampledFp32(sh.pair, tid);
  values[row * k + tid]  = source[idx];
  indices[row * k + tid] = idx;
}

}  // namespace dsfp32fast

namespace {

// Split factor for one row per block: same conditions as muDNN's TopKSplitCount.
// A per-row end is fine because each chunk derives its own valid length.
int SplitCount(int64_t rows, int64_t column, int64_t k, int64_t num_sm) {
  if (rows * 2 > num_sm) {
    return 0;
  }
  if (column < 65536) {
    return 0;
  }
  for (int splits = 4; splits > 1; splits >>= 1) {
    if (static_cast<int64_t>(splits) * k <= dsfp32fast::MergeSharedT::kScratch && rows * splits <= num_sm * 2 &&
        column % splits == 0 && (column / splits) % 4 == 0 && column / splits >= 16384) {
      return splits;
    }
  }
  return 0;
}

int64_t SmCount(const DLDevice& device) {
  musaDeviceProp props{};
  MATE_MUSA_RUNTIME_CHECK(musaGetDeviceProperties(&props, device.device_id));
  return props.multiProcessorCount > 0 ? props.multiProcessorCount : 1;
}

}  // namespace

void topk_singlepass(ffi::TensorView                input,
                     ffi::Optional<ffi::TensorView> lengths,
                     ffi::Optional<ffi::TensorView> values,
                     ffi::Optional<ffi::TensorView> indices,
                     int64_t                        k,
                     bool                           sorted) {
  CHECK_MUSA(input);
  CHECK_DIM(2, input);
  TVM_FFI_ICHECK(encode_dlpack_dtype(input.dtype()) == float32_code) << "musa TopK backend supports float32 input only";
  const int64_t rows = input.size(0), column = input.size(1);
  TVM_FFI_ICHECK_EQ(input.stride(1), 1);
  TVM_FFI_ICHECK_EQ(input.stride(0), column);
  // Row addressing uses a stride rounded down to whole 16-byte vectors, so a row
  // whose length is not a multiple of four would mix two different bases.
  TVM_FFI_ICHECK_EQ(column % dsfp32fast::SpTraits<float>::kVec, 0) << "musa TopK backend needs (columns % 4) == 0";
  TVM_FFI_ICHECK(k > 0 && k <= 1024 && k <= column) << "musa TopK backend needs 0 < k <= min(1024, columns)";
  TVM_FFI_ICHECK(values.has_value() || indices.has_value()) << "musa TopK backend needs at least one output";
  if (values.has_value()) {
    const ffi::TensorView v = values.value();
    CHECK_INPUT(v);
    CHECK_DIM(2, v);
    CHECK_INPUT_TYPE(v, dl_float32);
    CHECK_DEVICE(v, input);
    TVM_FFI_ICHECK(v.size(0) == rows && v.size(1) == k);
    TVM_FFI_ICHECK_EQ(v.stride(1), 1);
    TVM_FFI_ICHECK_EQ(v.stride(0), k);
  }
  if (indices.has_value()) {
    const ffi::TensorView i = indices.value();
    CHECK_INPUT(i);
    CHECK_DIM(2, i);
    CHECK_INPUT_TYPE(i, dl_int32);
    CHECK_DEVICE(i, input);
    TVM_FFI_ICHECK(i.size(0) == rows && i.size(1) == k);
    TVM_FFI_ICHECK_EQ(i.stride(1), 1);
    TVM_FFI_ICHECK_EQ(i.stride(0), k);
  }
  if (lengths.has_value()) {
    const ffi::TensorView e = lengths.value();
    CHECK_INPUT(e);
    CHECK_DIM(1, e);
    CHECK_INPUT_TYPE(e, dl_int32);
    CHECK_DEVICE(e, input);
    TVM_FFI_ICHECK(e.size(0) == rows);
    TVM_FFI_ICHECK_EQ(e.stride(0), 1);
  }
  if (!rows) {
    return;
  }

  ffi::MUSADeviceGuard guard(input.device().device_id);
  const musaStream_t   stream = get_current_stream();

  const float*   in_ptr  = static_cast<const float*>(input.data_ptr());
  const int32_t* end_ptr = lengths.has_value() ? static_cast<const int32_t*>(lengths.value().data_ptr()) : nullptr;
  int32_t*       out_idx = indices.has_value() ? static_cast<int32_t*>(indices.value().data_ptr()) : nullptr;

  // `sorted` only orders the values, so a values-only-sorted request needs a
  // scratch buffer for the ids and an index-sorted request needs scratch values.
  ffi::Optional<ffi::Tensor> scratch_val;
  ffi::Optional<ffi::Tensor> scratch_idx;
  float*                     out_val = values.has_value() ? static_cast<float*>(values.value().data_ptr()) : nullptr;
  if (out_val == nullptr && sorted) {
    scratch_val = alloc_tensor(ffi::Shape{rows, k}, dl_float32, input.device());
    out_val     = static_cast<float*>(scratch_val.value().data_ptr());
  }
  if (out_idx == nullptr) {
    scratch_idx = alloc_tensor(ffi::Shape{rows, k}, dl_int32, input.device());
    out_idx     = static_cast<int32_t*>(scratch_idx.value().data_ptr());
  }

  const bool want_value = out_val != nullptr;
  const int  r          = static_cast<int>(rows);
  const int  c          = static_cast<int>(column);
  const int  kk         = static_cast<int>(k);
  if (sorted && end_ptr == nullptr && kk == dsfp32fast::kMergeThreads && rows <= 12 && column >= 65536 &&
      column <= 262144 && (reinterpret_cast<uintptr_t>(in_ptr) & 15u) == 0) {
    using namespace dsfp32fast;
    const int   parts      = r * kSampleSplits;
    ffi::Tensor counts     = alloc_tensor(ffi::Shape{parts}, dl_int32, input.device());
    ffi::Tensor workspace  = alloc_tensor(ffi::Shape{parts * kPartCapacity}, dl_int64, input.device());
    auto*       part_count = static_cast<int*>(ffi::TensorView(counts).data_ptr());
    auto*       candidates = static_cast<unsigned long long*>(ffi::TensorView(workspace).data_ptr());
    GatherSampledFp32<<<dim3(kSampleSplits, r), 256, 0, stream>>>(in_ptr, c, kk, part_count, candidates);
    MATE_CHECK_MUSA_KERNEL_LAUNCH();
    FinishSampledFp32<<<r, kMergeThreads, 0, stream>>>(in_ptr, c, kk, part_count, candidates, out_val, out_idx);
    MATE_CHECK_MUSA_KERNEL_LAUNCH();
    return;
  }
  const int splits = SplitCount(rows, column, k, SmCount(input.device()));

  if (splits <= 1) {
    if (kk <= 512) {
      if (want_value) {
        if (sorted) {
          dsfp32fast::TopKSinglePassKernel<float, int, 1024, false, true, true>
              <<<rows, dsfp32fast::kThreads, 0, stream>>>(
                  out_val, out_idx, in_ptr, end_ptr, r, c, kk, dsfp32fast::kWvecFloorRow, -1, -INFINITY, 1);
        } else {
          dsfp32fast::TopKSinglePassKernel<float, int, 1024, false, true, false>
              <<<rows, dsfp32fast::kThreads, 0, stream>>>(
                  out_val, out_idx, in_ptr, end_ptr, r, c, kk, dsfp32fast::kWvecFloorRow, -1, -INFINITY, 1);
        }
      } else {
        dsfp32fast::TopKSinglePassKernel<float, int, 1024, false, false, false>
            <<<rows, dsfp32fast::kThreads, 0, stream>>>(
                out_val, out_idx, in_ptr, end_ptr, r, c, kk, dsfp32fast::kWvecFloorRow, -1, -INFINITY, 1);
      }
    } else {
      if (want_value) {
        if (sorted) {
          dsfp32fast::TopKSinglePassKernel<float, int, 2048, false, true, true>
              <<<rows, dsfp32fast::kThreads, 0, stream>>>(
                  out_val, out_idx, in_ptr, end_ptr, r, c, kk, dsfp32fast::kWvecFloorRow, -1, -INFINITY, 1);
        } else {
          dsfp32fast::TopKSinglePassKernel<float, int, 2048, false, true, false>
              <<<rows, dsfp32fast::kThreads, 0, stream>>>(
                  out_val, out_idx, in_ptr, end_ptr, r, c, kk, dsfp32fast::kWvecFloorRow, -1, -INFINITY, 1);
        }
      } else {
        dsfp32fast::TopKSinglePassKernel<float, int, 2048, false, false, false>
            <<<rows, dsfp32fast::kThreads, 0, stream>>>(
                out_val, out_idx, in_ptr, end_ptr, r, c, kk, dsfp32fast::kWvecFloorRow, -1, -INFINITY, 1);
      }
    }
    MATE_CHECK_MUSA_KERNEL_LAUNCH();
    return;
  }

  const int   chunk     = c / splits;
  const int   chunks    = r * splits;
  ffi::Tensor ws_tensor = alloc_tensor(ffi::Shape{static_cast<int64_t>(chunks) * kk}, dl_int64, input.device());
  auto*       ws        = static_cast<unsigned long long*>(ffi::TensorView(ws_tensor).data_ptr());

  if (kk <= 512) {
    dsfp32fast::TopKSinglePassKernel<float, int, 1024, true, false, false>
        <<<chunks, dsfp32fast::kThreads, 0, stream>>>(reinterpret_cast<float*>(ws),
                                                      reinterpret_cast<int*>(ws),
                                                      in_ptr,
                                                      end_ptr,
                                                      chunks,
                                                      chunk,
                                                      kk,
                                                      dsfp32fast::kWvecFloorSplit,
                                                      -1,
                                                      -INFINITY,
                                                      splits);
  } else {
    dsfp32fast::TopKSinglePassKernel<float, int, 2048, true, false, false>
        <<<chunks, dsfp32fast::kThreads, 0, stream>>>(reinterpret_cast<float*>(ws),
                                                      reinterpret_cast<int*>(ws),
                                                      in_ptr,
                                                      end_ptr,
                                                      chunks,
                                                      chunk,
                                                      kk,
                                                      dsfp32fast::kWvecFloorSplit,
                                                      -1,
                                                      -INFINITY,
                                                      splits);
  }
  MATE_CHECK_MUSA_KERNEL_LAUNCH();

  if (sorted) {
    dsfp32fast::TopKMergeKernel<float, int, true, true><<<rows, dsfp32fast::kMergeThreads, 0, stream>>>(
        out_val, out_idx, in_ptr, ws, r, chunk, splits, kk, -1, -INFINITY);
  } else if (want_value) {
    dsfp32fast::TopKMergeKernel<float, int, true><<<rows, dsfp32fast::kMergeThreads, 0, stream>>>(
        out_val, out_idx, in_ptr, ws, r, chunk, splits, kk, -1, -INFINITY);
  } else {
    dsfp32fast::TopKMergeKernel<float, int, false><<<rows, dsfp32fast::kMergeThreads, 0, stream>>>(
        out_val, out_idx, in_ptr, ws, r, chunk, splits, kk, -1, -INFINITY);
  }
  MATE_CHECK_MUSA_KERNEL_LAUNCH();
}

namespace {

__global__ void postprocess_sorted_fp32(
    const float* values, int64_t rows, int64_t k, const int32_t* indices, int64_t* indices64) {
  if (blockIdx.x == 0) {
    bool found_nan = false;
    for (int64_t row = threadIdx.x; row < rows; row += blockDim.x) {
      const unsigned bits = __float_as_uint(values[row * k]);
      found_nan |= (bits & 0x7fffffffu) > 0x7f800000u;
    }
    if (found_nan) __assert_fail("DeepSelect input contains NaN", __FILE__, __LINE__, __func__);
    return;
  }
  for (int64_t i = (static_cast<int64_t>(blockIdx.x) - 1) * blockDim.x + threadIdx.x; i < rows * k;
       i += (static_cast<int64_t>(gridDim.x) - 1) * blockDim.x) {
    indices64[i] = indices[i];
  }
}

}  // namespace

void postprocess_topk_sorted_fp32(ffi::TensorView                values,
                                  ffi::TensorView                indices,
                                  ffi::Optional<ffi::TensorView> indices64) {
  CHECK_MUSA(values);
  CHECK_INPUT(values);
  CHECK_DIM(2, values);
  CHECK_INPUT_TYPE(values, dl_float32);
  CHECK_INPUT(indices);
  CHECK_DIM(2, indices);
  CHECK_INPUT_TYPE(indices, dl_int32);
  CHECK_DEVICE(indices, values);
  const int64_t rows = values.size(0), k = values.size(1);
  TVM_FFI_ICHECK(k > 0 && indices.size(0) == rows && indices.size(1) == k);
  int64_t* converted = nullptr;
  if (indices64.has_value()) {
    auto out = indices64.value();
    CHECK_INPUT(out);
    CHECK_DIM(2, out);
    CHECK_INPUT_TYPE(out, dl_int64);
    CHECK_DEVICE(out, values);
    TVM_FFI_ICHECK(out.size(0) == rows && out.size(1) == k);
    converted = static_cast<int64_t*>(out.data_ptr());
  }
  ffi::MUSADeviceGuard guard(values.device().device_id);
  const int            blocks = converted ? 1 + std::min<int64_t>((rows * k + 255) / 256, 224) : 1;
  postprocess_sorted_fp32<<<blocks, 256, 0, get_current_stream()>>>(static_cast<const float*>(values.data_ptr()),
                                                                    rows,
                                                                    k,
                                                                    static_cast<const int32_t*>(indices.data_ptr()),
                                                                    converted);
  MATE_CHECK_MUSA_KERNEL_LAUNCH();
}

TVM_FFI_DLL_EXPORT_TYPED_FUNC(postprocess_sorted_fp32, postprocess_topk_sorted_fp32);

TVM_FFI_DLL_EXPORT_TYPED_FUNC(run, topk_singlepass);
