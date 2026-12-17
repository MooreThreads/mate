#include "mutlass_mp31_v4_swap.hpp"

using namespace mutlass_v4;

extern "C" int streamk_192x256_s3_op(
    const void* A, const void* B, void* C, int M, int N, int K, int layout, int swizzle, int raster, void* stream) {
  musaStream_t   st   = reinterpret_cast<musaStream_t>(stream);
  constexpr auto ONCE = mute::TME::CacheHint::CACHE_ONCE;
  constexpr auto NORM = mute::TME::CacheHint::CACHE_NORMAL;
  constexpr auto PERS = mute::TME::CacheHint::CACHE_PERSIST;
  if (layout == 0) {
    using K_t = Mp31V4GemmWS<mutlass::layout::RowMajor,
                             mutlass::layout::ColumnMajor,
                             192,
                             256,
                             64,
                             64,
                             128,
                             3,
                             2,
                             3,
                             ONCE,
                             NORM,
                             1,
                             false,
                             ONCE,
                             PERS>;
    return launch_v4_kernel<K_t>(A, B, C, M, N, K, swizzle, raster, st);
  } else if (layout == 1) {
    using K_t = Mp31V4GemmWS<mutlass::layout::RowMajor,
                             mutlass::layout::RowMajor,
                             192,
                             256,
                             64,
                             64,
                             128,
                             3,
                             2,
                             3,
                             ONCE,
                             NORM,
                             1,
                             false,
                             ONCE,
                             PERS>;
    return launch_v4_kernel<K_t>(A, B, C, M, N, K, swizzle, raster, st);
  } else {
    using K_t = Mp31V4GemmWS<mutlass::layout::ColumnMajor,
                             mutlass::layout::RowMajor,
                             192,
                             256,
                             64,
                             64,
                             128,
                             3,
                             2,
                             3,
                             ONCE,
                             NORM,
                             1,
                             false,
                             ONCE,
                             PERS>;
    return launch_v4_kernel<K_t>(A, B, C, M, N, K, swizzle, raster, st);
  }
}
