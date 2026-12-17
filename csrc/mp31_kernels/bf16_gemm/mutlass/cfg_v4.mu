#include "mutlass_mp31_v4.hpp"

#ifndef HINT_A
#define HINT_A mute::TME::CacheHint::CACHE_ONCE
#endif
#ifndef HINT_B
#define HINT_B mute::TME::CacheHint::CACHE_ONCE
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
  using K_TN = mutlass_v4::Mp31V4GemmWS<mutlass::layout::RowMajor,
                                        mutlass::layout::ColumnMajor,
                                        TM,
                                        TN,
                                        TK,
                                        IM,
                                        IN,
                                        AM,
                                        AN,
                                        ST,
                                        HINT_A,
                                        HINT_B,
                                        1>;
  using K_NN = mutlass_v4::Mp31V4GemmWS<mutlass::layout::RowMajor,
                                        mutlass::layout::RowMajor,
                                        TM,
                                        TN,
                                        TK,
                                        IM,
                                        IN,
                                        AM,
                                        AN,
                                        ST,
                                        HINT_A,
                                        HINT_B,
                                        1>;
  using K_NT = mutlass_v4::Mp31V4GemmWS<mutlass::layout::ColumnMajor,
                                        mutlass::layout::RowMajor,
                                        TM,
                                        TN,
                                        TK,
                                        IM,
                                        IN,
                                        AM,
                                        AN,
                                        ST,
                                        HINT_A,
                                        HINT_B,
                                        1>;

  if (layout == 0) return mutlass_v4::launch_v4_kernel<K_TN>(A, B, C, M, N, K, swizzle, raster, stream);
  if (layout == 1) return mutlass_v4::launch_v4_kernel<K_NN>(A, B, C, M, N, K, swizzle, raster, stream);
  if (layout == 2) return mutlass_v4::launch_v4_kernel<K_NT>(A, B, C, M, N, K, swizzle, raster, stream);
  return -2;
}
