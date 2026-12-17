#include "mutlass_mp31_v2.hpp"

#ifndef HINT_A
#define HINT_A mute::TME::CacheHint::CACHE_NORMAL
#endif
#ifndef HINT_B
#define HINT_B mute::TME::CacheHint::CACHE_NORMAL
#endif
#ifndef MIN_BLK
#define MIN_BLK 1
#endif

int CFG_FN(const void*  A,
           const void*  B,
           void*        C,
           int          M,
           int          N,
           int          K,
           int          layout,
           int          swizzle,
           int          raster,
           musaStream_t stream) {
  using K_TN = mutlass_v2::Mp31V2GemmWS<mutlass::layout::RowMajor,
                                        mutlass::layout::ColumnMajor,
                                        TM,
                                        TN,
                                        TK,
                                        IM,
                                        IN,
                                        AM,
                                        AN,
                                        ST,
                                        false,
                                        false,
                                        HINT_A,
                                        HINT_B,
                                        MIN_BLK>;
  using K_NN = mutlass_v2::Mp31V2GemmWS<mutlass::layout::RowMajor,
                                        mutlass::layout::RowMajor,
                                        TM,
                                        TN,
                                        TK,
                                        IM,
                                        IN,
                                        AM,
                                        AN,
                                        ST,
                                        false,
                                        false,
                                        HINT_A,
                                        HINT_B,
                                        MIN_BLK>;
  using K_NT = mutlass_v2::Mp31V2GemmWS<mutlass::layout::ColumnMajor,
                                        mutlass::layout::RowMajor,
                                        TM,
                                        TN,
                                        TK,
                                        IM,
                                        IN,
                                        AM,
                                        AN,
                                        ST,
                                        false,
                                        false,
                                        HINT_A,
                                        HINT_B,
                                        MIN_BLK>;

  if (layout == 0) return mutlass_v2::launch_v2_kernel<K_TN>(A, B, C, M, N, K, swizzle, raster, stream);
  if (layout == 1) return mutlass_v2::launch_v2_kernel<K_NN>(A, B, C, M, N, K, swizzle, raster, stream);
  if (layout == 2) return mutlass_v2::launch_v2_kernel<K_NT>(A, B, C, M, N, K, swizzle, raster, stream);
  return -2;
}
