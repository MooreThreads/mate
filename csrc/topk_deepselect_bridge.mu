// DeepSelect ABI adapter: parameter/output compatibility and legacy scratch.
// Selection algorithms and launch policy belong to the common indexer module.
#include <musa.h>
#include <musa_runtime.h>
#include <mutlass/numeric_types.h>

#include <cassert>
#include <cstdint>
#include <limits>

#include "mate/topk/topk_indexer.hpp"

namespace deepselect_bridge {

__global__ void normalize(const mutlass::bfloat16_t* input,
                          int64_t                    in_stride,
                          mutlass::bfloat16_t*       clean,
                          int64_t                    clean_stride,
                          const int32_t*             end,
                          int32_t*                   nanflags,
                          int64_t                    rows,
                          int64_t                    cols,
                          int32_t                    k) {
  const int64_t row = blockIdx.x;
  if (row >= rows) return;
  const int64_t n         = end ? end[row] : cols;
  const bool    check_nan = n > k;
  bool          row_nan   = false;
  for (int64_t col = threadIdx.x; col < cols; col += blockDim.x) {
    const bool  valid               = col < n;
    const float value               = valid ? static_cast<float>(input[row * in_stride + col]) : -INFINITY;
    const bool  isnan_value         = valid && isnan(value);
    row_nan                         = row_nan || (check_nan && isnan_value);
    clean[row * clean_stride + col] = isnan_value ? mutlass::bfloat16_t(-INFINITY) : mutlass::bfloat16_t(value);
  }
  __shared__ int any_nan;
  if (threadIdx.x == 0) any_nan = 0;
  __syncthreads();
  if (row_nan) atomicExch(&any_nan, 1);
  __syncthreads();
  if (threadIdx.x == 0) nanflags[row] = any_nan;
}

__global__ void epilogue(int32_t*       output,
                         int64_t        out_stride,
                         const int32_t* offset,
                         const int32_t* nanflags,
                         int64_t        rows,
                         int32_t        k,
                         int32_t        fill,
                         int32_t        abort_flag) {
  const int64_t row = blockIdx.x;
  if (row >= rows) return;
  for (int32_t slot = threadIdx.x; slot < k; slot += blockDim.x) {
    int32_t id = output[row * out_stride + slot];
    if (nanflags[row] && slot == 0 && !abort_flag) {
      output[row * out_stride + slot] = 0x3F3F3F3F;
    } else if (id < 0) {
      output[row * out_stride + slot] = fill;
    } else if (offset) {
      const int64_t shifted           = static_cast<int64_t>(id) + static_cast<int64_t>(offset[row]);
      output[row * out_stride + slot] = static_cast<int32_t>(shifted);
    }
  }
}

}  // namespace deepselect_bridge

void run_deepselect(ffi::TensorView                input,
                    ffi::Optional<ffi::TensorView> end,
                    ffi::TensorView                output,
                    ffi::Optional<ffi::TensorView> offset,
                    int64_t                        k,
                    int64_t                        fill,
                    int64_t                        abort_mode,
                    ffi::TensorView                clean,
                    ffi::TensorView                nanflags) {
  TVM_FFI_ICHECK_EQ(abort_mode, 0)
      << "Native DeepSelect bridge supports abort=False only; use the public wrapper for async abort";
  CHECK_MUSA(input);
  CHECK_INPUT(output);
  CHECK_INPUT(clean);
  CHECK_INPUT(nanflags);
  CHECK_DIM(2, input);
  CHECK_DIM(2, output);
  CHECK_DIM(2, clean);
  CHECK_DIM(1, nanflags);
  TVM_FFI_ICHECK(encode_dlpack_dtype(input.dtype()) == bfloat16_code);
  CHECK_INPUT_TYPE(output, dl_int32);
  CHECK_INPUT_TYPE(nanflags, dl_int32);
  TVM_FFI_ICHECK(encode_dlpack_dtype(clean.dtype()) == bfloat16_code);
  CHECK_DEVICE(output, input);
  CHECK_DEVICE(clean, input);
  CHECK_DEVICE(nanflags, input);
  if (end.has_value()) {
    CHECK_INPUT(end.value());
    CHECK_DIM(1, end.value());
    CHECK_INPUT_TYPE(end.value(), dl_int32);
    CHECK_DEVICE(end.value(), input);
  }
  if (offset.has_value()) {
    CHECK_INPUT(offset.value());
    CHECK_DIM(1, offset.value());
    CHECK_INPUT_TYPE(offset.value(), dl_int32);
    CHECK_DEVICE(offset.value(), input);
  }
  const int64_t rows = input.size(0), cols = input.size(1);
  TVM_FFI_ICHECK(!end.has_value() || end.value().size(0) == rows);
  TVM_FFI_ICHECK(!offset.has_value() || offset.value().size(0) == rows);
  TVM_FFI_ICHECK(nanflags.size(0) == rows);
  TVM_FFI_ICHECK(clean.size(0) == rows && clean.size(1) == cols);
  TVM_FFI_ICHECK(output.size(0) == rows && output.size(1) == k);
  TVM_FFI_ICHECK(k > 0 && k <= 2048 && k <= cols);
  TVM_FFI_ICHECK(fill >= std::numeric_limits<int32_t>::min() && fill <= std::numeric_limits<int32_t>::max());
  TVM_FFI_ICHECK_EQ(input.stride(1), 1);
  TVM_FFI_ICHECK(input.stride(0) >= cols);
  TVM_FFI_ICHECK_EQ(clean.stride(1), 1);
  TVM_FFI_ICHECK_EQ(clean.stride(0), cols);
  TVM_FFI_ICHECK_EQ(output.stride(1), 1);
  TVM_FFI_ICHECK_EQ(output.stride(0), k);
  if (!rows) return;
  ffi::MUSADeviceGuard guard(input.device().device_id);
  const musaStream_t   stream  = get_current_stream();
  const int32_t*       end_ptr = end.has_value() ? static_cast<const int32_t*>(end.value().data_ptr()) : nullptr;
  const int32_t* offset_ptr    = offset.has_value() ? static_cast<const int32_t*>(offset.value().data_ptr()) : nullptr;
#if defined(MATE_INDEXER_TME_MP31)
  if (cols <= 16384 && k <= 1024) {
    topk_indexer_bf16_fast(input, end, output, offset, k, fill, {}, {}, true, nanflags);
    return;
  }
#endif
  deepselect_bridge::normalize<<<rows, 256, 0, stream>>>(static_cast<const mutlass::bfloat16_t*>(input.data_ptr()),
                                                         input.stride(0),
                                                         static_cast<mutlass::bfloat16_t*>(clean.data_ptr()),
                                                         clean.stride(0),
                                                         end_ptr,
                                                         static_cast<int32_t*>(nanflags.data_ptr()),
                                                         rows,
                                                         cols,
                                                         static_cast<int32_t>(k));
  MATE_CHECK_MUSA_KERNEL_LAUNCH();
  ffi::Optional<ffi::TensorView> end_opt = end;
  topk_indexer_dispatch(clean, end_opt, ffi::Optional<ffi::TensorView>(), output, k, false);
  deepselect_bridge::epilogue<<<rows, 256, 0, stream>>>(static_cast<int32_t*>(output.data_ptr()),
                                                        output.stride(0),
                                                        offset_ptr,
                                                        static_cast<const int32_t*>(nanflags.data_ptr()),
                                                        rows,
                                                        static_cast<int32_t>(k),
                                                        static_cast<int32_t>(fill),
                                                        0);
  MATE_CHECK_MUSA_KERNEL_LAUNCH();
}

TVM_FFI_DLL_EXPORT_TYPED_FUNC(run_deepselect, run_deepselect);

void run_deepselect_fast(ffi::TensorView                input,
                         ffi::Optional<ffi::TensorView> end,
                         ffi::TensorView                output,
                         ffi::Optional<ffi::TensorView> offset,
                         int64_t                        k,
                         int64_t                        fill,
                         ffi::Optional<ffi::TensorView> workspace) {
  topk_indexer_bf16_fast(input, end, output, offset, k, fill, workspace, {}, true);
}
TVM_FFI_DLL_EXPORT_TYPED_FUNC(run_deepselect_fast, run_deepselect_fast);

bool run_deepselect_persist(
    ffi::TensorView input, ffi::TensorView output, int64_t k, int64_t parts, int64_t threads, ffi::TensorView scratch) {
  return topk_indexer_bf16_persist(input, output, k, parts, threads, scratch, {});
}
TVM_FFI_DLL_EXPORT_TYPED_FUNC(run_deepselect_persist, run_deepselect_persist);
