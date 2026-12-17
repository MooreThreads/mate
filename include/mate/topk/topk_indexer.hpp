// Shared host entrypoints for exact indexer selection.
#pragma once

#include "op_utils.hpp"

void topk_indexer_dispatch(ffi::TensorView                input,
                           ffi::Optional<ffi::TensorView> lengths,
                           ffi::Optional<ffi::TensorView> values,
                           ffi::Optional<ffi::TensorView> indices,
                           int64_t                        k,
                           bool                           sorted);

// Caller owns all outputs/workspace. Compatibility mode enables fused prefix
// NaN detection, index offsets and fill; optional row flags are short-path only.
void topk_indexer_bf16_fast(ffi::TensorView                input,
                            ffi::Optional<ffi::TensorView> lengths,
                            ffi::TensorView                indices,
                            ffi::Optional<ffi::TensorView> offsets,
                            int64_t                        k,
                            int64_t                        fill,
                            ffi::Optional<ffi::TensorView> workspace,
                            ffi::Optional<ffi::TensorView> values,
                            bool                           compat,
                            ffi::Optional<ffi::TensorView> nanflags = {});

// Returns false before launching any work when cooperative residency is absent.
bool topk_indexer_bf16_persist(ffi::TensorView                input,
                               ffi::TensorView                indices,
                               int64_t                        k,
                               int64_t                        parts,
                               int64_t                        threads,
                               ffi::TensorView                workspace,
                               ffi::Optional<ffi::TensorView> values);
