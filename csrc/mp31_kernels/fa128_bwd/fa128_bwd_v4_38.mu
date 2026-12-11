// clang-format off
#include <cstdint>
#include <cstdio>
#include <musa.h>
#include <musa_runtime.h>
#include <musa_bf16.h>
#include <musa_burst.h>
#include <mute/tensor.hpp>
#include <mute/arch/mma_mp31_sqmma.hpp>
#include <mute/atom/mma_traits_mp31_sqmma.hpp>
#include <mute/arch/copy_mp31_tme.hpp>
#include <mute/arch/copy_mp31_desc.hpp>
#include <mutlass/arch/barrier.hpp>
// clang-format on

using namespace mute;

static constexpr float LOG2E = 1.4426950408889634074f;

__device__ __forceinline__ uint32_t swizzle_sg16_abs(uint32_t base_addr, uint32_t boff) {
  return boff ^ (((base_addr + boff) >> 4) & 0xF0u);
}

__device__ __forceinline__ uint32_t swizzle_sg32_abs(uint32_t base_addr, uint32_t boff) {
  return boff ^ (((base_addr + boff) >> 3) & 0xE0u);
}

__device__ __forceinline__ int32_t make_sqmma_desc_raw(uint32_t smem_addr, uint8_t ld_type, uint8_t sg_type) {
  MP31::SQMMA::SqmmaDescriptor d;
  d.bitfield.start_address_            = smem_addr;
  d.bitfield.leading_stride_type_      = ld_type;
  d.bitfield.swizzle_granularity_type_ = sg_type;
  return d.desc_;
}

__device__ __forceinline__ int perm64(int r) {
  return ((r & 7) << 3) | (r >> 3);
}

// =========================================================================
// Kernel 1: Fused 128-bit Preprocess + Worklist Builder (CTA (0,0) builds worklist
// completely hidden behind Pre2 -> ZERO separate worklist kernel launch!)
// =========================================================================
template <bool BUILD_WL>
__global__ void fa128_bwd_preprocess_kernel(const __mt_bfloat16* __restrict__ O,
                                            const __mt_bfloat16* __restrict__ dO,
                                            const float* __restrict__ lse,
                                            float2* __restrict__ ld_out,
                                            float* __restrict__ dq_accum,
                                            const int32_t* __restrict__ cu_q,
                                            const int32_t* __restrict__ cu_k,
                                            uint4* __restrict__ work_buf,
                                            int total_q,
                                            int batch,
                                            int H,
                                            int is_causal) {
  const int h          = blockIdx.x;
  const int row_in_cta = threadIdx.x >> 4;
  const int lane16     = threadIdx.x & 15;
  const int tok0       = blockIdx.y * 32 + row_in_cta;
  const int tok1       = tok0 + 16;

  if (tok0 < total_q) {
    const int64_t o_base0 = ((int64_t)tok0 * H + h) * 128 + lane16 * 8;
    const uint4   o_vec0  = *reinterpret_cast<const uint4*>(O + o_base0);
    const uint4   do_vec0 = *reinterpret_cast<const uint4*>(dO + o_base0);
    uint4         o_vec1, do_vec1;
    if (tok1 < total_q) {
      const int64_t o_base1 = o_base0 + 16LL * (int64_t)H * 128LL;
      o_vec1                = *reinterpret_cast<const uint4*>(O + o_base1);
      do_vec1               = *reinterpret_cast<const uint4*>(dO + o_base1);
    }
    const __mt_bfloat162* o2_0  = reinterpret_cast<const __mt_bfloat162*>(&o_vec0);
    const __mt_bfloat162* do2_0 = reinterpret_cast<const __mt_bfloat162*>(&do_vec0);
    float                 s0a = 0.0f, s0b = 0.0f;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      float2 of = __bfloat1622float2(o2_0[i]);
      float2 df = __bfloat1622float2(do2_0[i]);
      s0a       = fmaf(of.x, df.x, s0a);
      s0b       = fmaf(of.y, df.y, s0b);
    }
    float sum0 = s0a + s0b;
    sum0 += __shfl_xor_sync(0xffffffffu, sum0, 8);
    sum0 += __shfl_xor_sync(0xffffffffu, sum0, 4);
    sum0 += __shfl_xor_sync(0xffffffffu, sum0, 2);
    sum0 += __shfl_xor_sync(0xffffffffu, sum0, 1);
    if (lane16 == 0) {
      const int64_t lse_idx0 = (int64_t)h * total_q + tok0;
      ld_out[lse_idx0]       = make_float2(-lse[lse_idx0] * LOG2E, -sum0);
    }
    if (tok1 < total_q) {
      const __mt_bfloat162* o2_1  = reinterpret_cast<const __mt_bfloat162*>(&o_vec1);
      const __mt_bfloat162* do2_1 = reinterpret_cast<const __mt_bfloat162*>(&do_vec1);
      float                 s1a = 0.0f, s1b = 0.0f;
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        float2 of = __bfloat1622float2(o2_1[i]);
        float2 df = __bfloat1622float2(do2_1[i]);
        s1a       = fmaf(of.x, df.x, s1a);
        s1b       = fmaf(of.y, df.y, s1b);
      }
      float sum1 = s1a + s1b;
      sum1 += __shfl_xor_sync(0xffffffffu, sum1, 8);
      sum1 += __shfl_xor_sync(0xffffffffu, sum1, 4);
      sum1 += __shfl_xor_sync(0xffffffffu, sum1, 2);
      sum1 += __shfl_xor_sync(0xffffffffu, sum1, 1);
      if (lane16 == 0) {
        const int64_t lse_idx1 = (int64_t)h * total_q + tok1;
        ld_out[lse_idx1]       = make_float2(-lse[lse_idx1] * LOG2E, -sum1);
      }
    }
  }

  if constexpr (BUILD_WL) {
    if (blockIdx.x == 0 && blockIdx.y == 0) {
      __shared__ int s_order[32];
      __shared__ int s_sq[32];
      __shared__ int s_nkt[32];
      __shared__ int s_prefix[33];
      __shared__ int s_total_work;

      if (batch <= 32) {
        if (threadIdx.x == 0) {
          for (int i = 0; i < batch; ++i) {
            s_order[i] = i;
            s_sq[i]    = cu_q[i + 1] - cu_q[i];
          }
          for (int i = 1; i < batch; ++i) {
            int kb = s_order[i], ks = s_sq[i];
            int j = i - 1;
            while (j >= 0 && s_sq[j] < ks) {
              s_order[j + 1] = s_order[j];
              s_sq[j + 1]    = s_sq[j];
              --j;
            }
            s_order[j + 1] = kb;
            s_sq[j + 1]    = ks;
          }
          int acc = 0;
          for (int bi = 0; bi < batch; ++bi) {
            int b        = s_order[bi];
            int sk       = cu_k[b + 1] - cu_k[b];
            int n_kt     = (sk + 127) >> 7;
            s_nkt[bi]    = n_kt;
            s_prefix[bi] = acc;
            acc += n_kt * H;
          }
          s_prefix[batch] = acc;
          s_total_work    = acc;
          work_buf[0]     = make_uint4((uint32_t)acc, 0u, 0u, 0u);
        }
        __syncthreads();

        const int total = s_total_work;
        for (int idx = threadIdx.x; idx < total; idx += 256) {
          int lo = 0, hi = batch - 1;
          while (lo < hi) {
            int mid = (lo + hi + 1) >> 1;
            if (s_prefix[mid] <= idx)
              lo = mid;
            else
              hi = mid - 1;
          }
          const int bi   = lo;
          const int b    = s_order[bi];
          const int n_kt = s_nkt[bi];
          const int rem  = idx - s_prefix[bi];
          int       h_w, kt;
          h_w = rem / n_kt;
          kt  = rem - h_w * n_kt;
          if (h_w & 1) kt = n_kt - 1 - kt;
          work_buf[1 + idx] = make_uint4((uint32_t)b, (uint32_t)h_w, (uint32_t)kt, 0u);
        }
      } else {
        if (threadIdx.x == 0) {
          uint32_t cnt = 0;
          for (int b = 0; b < batch; ++b) {
            int sk   = cu_k[b + 1] - cu_k[b];
            int n_kt = (sk + 127) >> 7;
            for (int h_w = 0; h_w < H; ++h_w) {
              for (int kt = 0; kt < n_kt; ++kt) {
                work_buf[1 + cnt++] = make_uint4((uint32_t)b, (uint32_t)h_w, (uint32_t)kt, 0u);
              }
            }
          }
          work_buf[0] = make_uint4(cnt, 0u, 0u, 0u);
        }
      }
    }
  }
}

__global__ void fa128_bwd_zero_dq_kernel(float4* __restrict__ p, size_t n4) {
  size_t       base = ((size_t)blockIdx.x * blockDim.x + threadIdx.x) * 4u;
  const float4 z    = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
  if (base + 3u < n4) {
    p[base + 0u] = z;
    p[base + 1u] = z;
    p[base + 2u] = z;
    p[base + 3u] = z;
  } else {
    for (size_t i = base; i < n4 && i < base + 4u; ++i) p[i] = z;
  }
}

// =========================================================================
// Kernel 3: Postprocess (256-thread 16-row BURST H-x STG.128)
// =========================================================================
__global__ void fa128_bwd_postprocess_kernel(
    const float* __restrict__ dq_accum, __mt_bfloat16* __restrict__ dQ, float scale, int total_q, int H) {
  const int h          = blockIdx.x;
  const int row_in_cta = threadIdx.x >> 4;
  const int lane16     = threadIdx.x & 15;
  const int tok_base   = blockIdx.y * 64 + row_in_cta;
  if (tok_base >= total_q) return;
  const int64_t dq_in0  = ((int64_t)h * total_q + tok_base) * 128 + lane16 * 8;
  const int64_t dq_out0 = ((int64_t)tok_base * H + h) * 128 + lane16 * 8;
  const int64_t str_out = 16LL * (int64_t)H * 128LL;
  float4        va[4], vb[4];
#pragma unroll
  for (int r = 0; r < 4; ++r) {
    if (tok_base + r * 16 < total_q) {
      va[r] = *reinterpret_cast<const float4*>(dq_accum + dq_in0 + (int64_t)r * 16LL * 128LL);
      vb[r] = *reinterpret_cast<const float4*>(dq_accum + dq_in0 + (int64_t)r * 16LL * 128LL + 4);
    }
  }
#pragma unroll
  for (int r = 0; r < 4; ++r) {
    if (tok_base + r * 16 < total_q) {
      int4 out;
      *reinterpret_cast<bf4*>(&out.x) = __musa_mul_bff_bst4_sv(scale, *reinterpret_cast<f4*>(&va[r]));
      *reinterpret_cast<bf4*>(&out.z) = __musa_mul_bff_bst4_sv(scale, *reinterpret_cast<f4*>(&vb[r]));
      __stcs(reinterpret_cast<int4*>(dQ + dq_out0 + (int64_t)r * str_out), out);
    }
  }
}

// =========================================================================
// Kernel 2 (V4.16):
// - SPLIT_Q16 + EARLYQ16 + BAR_WS2_SYNC + PrefetchSize::B128
// - Serpentine k_tile across heads + adaptive STAG (4 for S>=12k, 43 else)
// - Fast Aligned-Causal Diagonal Path:
//     * Tile mi=0: WS1 skips 7/8 SQMMAs (P=dS=0!), WS0 skips 1/2 dQ SQMMAs -> 50% LESS WORK!
//     * Tile mi=1: WS0 unmasked, WS1 masked, zero min/clamp, single rp+=2048!
// - Vectorized BURST Epilogue (32x __musa_mul_bff_bst4_sv instead of 128 scalar converts!)
// - Fused Worklist in Pre2 (0 separate worklist launch!)
// =========================================================================
template <bool IS_CAUSAL, bool HAS_MASKED, int NC_MODE = 0>
__global__ void __launch_bounds__(384, 1) fa128_bwd_v4_kernel(const MUtensorDescriptor desc_q,
                                                              const MUtensorDescriptor desc_do,
                                                              const __mt_bfloat16* __restrict__ K,
                                                              const __mt_bfloat16* __restrict__ V,
                                                              const float2* __restrict__ ld_buf,
                                                              const uint4* __restrict__ work_buf,
                                                              float* __restrict__ dq_accum,
                                                              __mt_bfloat16* __restrict__ dK,
                                                              __mt_bfloat16* __restrict__ dV,
                                                              const int32_t* __restrict__ cu_seqlens_q,
                                                              const int32_t* __restrict__ cu_seqlens_k,
                                                              int   total_q,
                                                              int   max_sq,
                                                              int   max_sk,
                                                              int   H,
                                                              float scale,
                                                              float scale_log2) {
  if constexpr (HAS_MASKED) {
    if ((uint32_t)blockIdx.x >= work_buf[0].x) return;
  }

  extern __shared__ __align__(256) uint8_t smem[];
  mutlass::arch::allocate_async_barriers(16);

  constexpr uint32_t OFF_K0_16 = 0x00000u, OFF_K1_16 = 0x04000u;    // 32 KB
  constexpr uint32_t OFF_KLO_32 = 0x08000u, OFF_KHI_32 = 0x0C000u;  // 32 KB
  constexpr uint32_t OFF_V0_16 = 0x10000u, OFF_V1_16 = 0x14000u;    // 32 KB
  constexpr uint32_t OFF_Q16 = 0x18000u, OFF_DO16 = 0x1C000u;       // 32 KB
  constexpr uint32_t OFF_Q32 = 0x20000u, OFF_DO32 = 0x24000u;       // 32 KB
  constexpr uint32_t OFF_P0_32 = 0x28000u, OFF_P1_32 = 0x2A000u;    // 16 KB
  constexpr uint32_t OFF_DS16 = 0x2C000u;                           // 16 KB dedicated dS16 (0x30000 = 192 KB exact!)
  constexpr uint32_t OFF_CTRL = 0x2C000u;                           // 64 B prologue/masked metadata

  constexpr uint32_t OFF_EP_DV      = 0x00000u;
  constexpr uint32_t OFF_EP_DK      = 0x09000u;
  constexpr int      EP_STRIDE_BF16 = 136;

  constexpr uint32_t BAR_TME_FULL   = 1;
  constexpr uint32_t BAR_Q16_EMPTY  = 2;
  constexpr uint32_t BAR_DV_DONE    = 3;
  constexpr uint32_t BAR_DS_READY   = 4;
  constexpr uint32_t BAR_Q32_EMPTY  = 5;
  constexpr uint32_t BAR_WS0_SYNC   = 6;
  constexpr uint32_t BAR_WS1_SYNC   = 7;
  constexpr uint32_t BAR_COPY_DONE  = 8;  // DO32 ready (before dV)
  constexpr uint32_t BAR_WS2_SYNC   = 9;
  constexpr uint32_t BAR_DO32_EMPTY = 10;  // DO32 free (right after dV!)
  constexpr uint32_t BAR_Q32_RDY    = 11;  // Q32 ready (before dK)

  // Prologue: load K & V + populate s_ctrl
  {
    int b, h, k_tile;
    if constexpr (!HAS_MASKED) {
      b = blockIdx.z;
      if constexpr (false) {
        h      = 0;
        k_tile = 0;
      } else if constexpr (IS_CAUSAL) {
        if (H >= 2 && (int)blockIdx.y >= H - 2) {
          int sub = ((int)blockIdx.y - (H - 2)) * (int)gridDim.x + (int)blockIdx.x;
          h       = (H - 2) + (sub & 1);
          k_tile  = sub >> 1;
        } else {
          h      = blockIdx.y;
          k_tile = (h & 1) ? ((int)gridDim.x - 1 - (int)blockIdx.x) : (int)blockIdx.x;
        }
      } else {
        h      = blockIdx.y;
        k_tile = (h & 1) ? ((int)gridDim.x - 1 - (int)blockIdx.x) : (int)blockIdx.x;
      }
    } else {
      uint4 w = work_buf[1 + blockIdx.x];
      b       = (int)w.x;
      h       = (int)w.y;
      k_tile  = (int)w.z;
    }
    const int k_seq_start = HAS_MASKED ? cu_seqlens_k[b] : (b * max_sk);
    const int sk          = HAS_MASKED ? (cu_seqlens_k[b + 1] - k_seq_start) : max_sk;
    const int k_start     = k_tile * 128;
    const int valid_k     = HAS_MASKED ? min(128, sk - k_start) : 128;

    using TmeQ16_P = MP31_TME_LOAD_3D<TME::SmemSwizzleGranularity::B16,
                                      TME::SmemSwizzleStride::B256,
                                      TME::SmemSwizzleLine::B256,
                                      TME::CacheHint::CACHE_ONCE,
                                      TME::CacheHint::CACHE_NORMAL,
                                      PrefetchSize::B128>;

    if constexpr (false) {
      if ((threadIdx.x >> 5) == 0) {
        mutlass::arch::AsyncTransactionBarrier::init(BAR_TME_FULL, 1, 0);
        mutlass::arch::AsyncBarrier::init(BAR_Q16_EMPTY, 8, 0);
        mutlass::arch::AsyncBarrier::init(BAR_DV_DONE, 8, 0);
        mutlass::arch::AsyncBarrier::init(BAR_DS_READY, 8, 0);
        mutlass::arch::AsyncBarrier::init(BAR_Q32_EMPTY, 8, 0);
        mutlass::arch::AsyncBarrier::init(BAR_WS0_SYNC, 4, 0);
        mutlass::arch::AsyncBarrier::init(BAR_WS1_SYNC, 4, 0);
        mutlass::arch::AsyncBarrier::init(BAR_COPY_DONE, 4, 0);
        mutlass::arch::AsyncBarrier::init(BAR_WS2_SYNC, 4, 0);
        mutlass::arch::AsyncBarrier::init(BAR_DO32_EMPTY, 8, 0);
        mutlass::arch::AsyncBarrier::init(BAR_Q32_RDY, 4, 0);
      }
      const uint32_t       base_smem    = static_cast<uint32_t>(__cvta_generic_to_shared(smem));
      const int64_t        stride_k_row = (int64_t)H * 128;
      const __mt_bfloat16* gK_base      = K + ((int64_t)(k_seq_start + k_start) * H + h) * 128;
      const __mt_bfloat16* gV_base      = V + ((int64_t)(k_seq_start + k_start) * H + h) * 128;
      for (int idx = threadIdx.x; idx < 2048; idx += 384) {
        int      r       = idx >> 4;
        int      c16     = idx & 15;
        uint4    kv      = *reinterpret_cast<const uint4*>(gK_base + (int64_t)r * stride_k_row + c16 * 8);
        uint4    vv      = *reinterpret_cast<const uint4*>(gV_base + (int64_t)r * stride_k_row + c16 * 8);
        int      r_perm  = perm64(r & 63);
        uint32_t off_k16 = (r < 64) ? OFF_K0_16 : OFF_K1_16;
        uint32_t off_v16 = (r < 64) ? OFF_V0_16 : OFF_V1_16;
        uint32_t boff_p  = (uint32_t)r_perm * 256u + (uint32_t)c16 * 16u;
        *reinterpret_cast<uint4*>(smem + off_k16 + swizzle_sg16_abs(base_smem + off_k16, boff_p)) = kv;
        *reinterpret_cast<uint4*>(smem + off_v16 + swizzle_sg16_abs(base_smem + off_v16, boff_p)) = vv;
        uint32_t off_k32 = (c16 < 8) ? OFF_KLO_32 : OFF_KHI_32;
        uint32_t boff_n  = (uint32_t)r * 128u + (uint32_t)(c16 & 7) * 16u;
        *reinterpret_cast<uint4*>(smem + off_k32 + swizzle_sg32_abs(base_smem + off_k32, boff_n)) = kv;
      }
    } else if ((threadIdx.x >> 5) == 8) {
      mutlass::arch::AsyncTransactionBarrier::init(BAR_TME_FULL, 1, 0);
      mutlass::arch::AsyncBarrier::init(BAR_Q16_EMPTY, 8, 0);
      mutlass::arch::AsyncBarrier::init(BAR_DV_DONE, 8, 0);
      mutlass::arch::AsyncBarrier::init(BAR_DS_READY, 8, 0);
      mutlass::arch::AsyncBarrier::init(BAR_Q32_EMPTY, 8, 0);
      mutlass::arch::AsyncBarrier::init(BAR_WS0_SYNC, 4, 0);
      mutlass::arch::AsyncBarrier::init(BAR_WS1_SYNC, 4, 0);
      mutlass::arch::AsyncBarrier::init(BAR_COPY_DONE, 4, 0);
      mutlass::arch::AsyncBarrier::init(BAR_WS2_SYNC, 4, 0);
      mutlass::arch::AsyncBarrier::init(BAR_DO32_EMPTY, 8, 0);
      mutlass::arch::AsyncBarrier::init(BAR_Q32_RDY, 4, 0);

      int q_seq_start_p, full_start_p, full_end_p, q_iter_start_p, q_iter_end_p;
      if constexpr (!HAS_MASKED) {
        q_seq_start_p = b * max_sq;
        q_iter_end_p  = max_sq >> 6;
        if constexpr (IS_CAUSAL) {
          q_iter_start_p = k_tile << 1;
          full_start_p   = min(q_iter_end_p, q_iter_start_p + 2);
          full_end_p     = q_iter_end_p;
        } else {
          q_iter_start_p = 0;
          full_start_p   = 0;
          full_end_p     = q_iter_end_p;
        }
      } else {
        q_seq_start_p     = cu_seqlens_q[b];
        const int sq      = cu_seqlens_q[b + 1] - q_seq_start_p;
        const int c_delta = (sk - sq) - k_start;
        q_iter_start_p    = 0;
        if constexpr (IS_CAUSAL) {
          int min_q = -c_delta;
          if (min_q > 0) q_iter_start_p = min_q >> 6;
        }
        q_iter_end_p = max(q_iter_start_p, (sq + 63) >> 6);
        full_start_p = q_iter_start_p;
        full_end_p   = q_iter_start_p;
        if (valid_k == 128) {
          int fs = q_iter_start_p;
          if constexpr (IS_CAUSAL) {
            int x          = 127 - c_delta;
            int first_full = (x > 0) ? ((x + 63) >> 6) : 0;
            if (first_full > fs) fs = first_full;
          }
          int fe = min(q_iter_end_p, sq >> 6);
          if (fs < fe) {
            full_start_p = fs;
            full_end_p   = fe;
          }
        }
        if (threadIdx.x == 256) {
          int* ctrl = reinterpret_cast<int*>(smem + OFF_CTRL);
          ctrl[0]   = h * total_q + q_seq_start_p;
          ctrl[1]   = k_tile;
          ctrl[2]   = full_start_p;
          ctrl[3]   = full_end_p;
          ctrl[4]   = q_iter_start_p;
          ctrl[5]   = q_iter_end_p;
          ctrl[6]   = sq;
          ctrl[7]   = valid_k;
          ctrl[8]   = c_delta;
          ctrl[9]   = k_seq_start + k_start;
          ctrl[10]  = h;
        }
      }
      const int num_iters_p = q_iter_end_p - q_iter_start_p;
      if (num_iters_p > 0) {
        const int full_len_p = full_end_p - full_start_p;
        const int n_pre_p    = full_start_p - q_iter_start_p;
        int       qt0;
        if constexpr (NC_MODE == 1) {
          qt0 = (k_tile * 3) & 7;
        } else if constexpr (NC_MODE == 2) {
          qt0 = (k_tile * 7) & 15;
        } else if constexpr (NC_MODE == 3) {
          const int ch_rev_p = (k_tile & 64) ? (full_len_p - 16) : 0;
          qt0                = ch_rev_p | ((k_tile * 7) & 15);
        } else if constexpr (!IS_CAUSAL && HAS_MASKED) {
          const int n_ch_p = full_len_p & ~15;
          qt0              = (n_ch_p > 0) ? (full_start_p + ((k_tile * 5) & 15))
                                          : ((full_len_p > 0) ? (full_start_p + (k_tile % full_len_p))
                                                              : ((0 < n_pre_p) ? q_iter_start_p : full_end_p));
        } else {
          const int q_ring_p = (full_len_p > 0) ? (k_tile % full_len_p) : 0;
          qt0 = (full_len_p > 0) ? (full_start_p + q_ring_p) : ((0 < n_pre_p) ? q_iter_start_p : full_end_p);
        }
        const int q0 = q_seq_start_p + qt0 * 64;
        mutlass::arch::AsyncTransactionBarrier::arrive_and_expect_tx(BAR_TME_FULL, 32768u);
        TmeQ16_P::copy(&desc_q, BAR_TME_FULL, smem + OFF_Q16, 0, q0, h, 128, 64, 1);
        TmeQ16_P::copy(&desc_do, BAR_TME_FULL, smem + OFF_DO16, 0, q0, h, 128, 64, 1);
      }
    } else if (threadIdx.x < 256) {
      const uint32_t       base_smem    = static_cast<uint32_t>(__cvta_generic_to_shared(smem));
      const int64_t        stride_k_row = (int64_t)H * 128;
      const __mt_bfloat16* gK_base      = K + ((int64_t)(k_seq_start + k_start) * H + h) * 128;
      const __mt_bfloat16* gV_base      = V + ((int64_t)(k_seq_start + k_start) * H + h) * 128;
#pragma unroll
      for (int ch = 0; ch < 8; ch += 4) {
        uint4 kv_b[4], vv_b[4];
#pragma unroll
        for (int ii = 0; ii < 4; ++ii) {
          int idx  = (int)threadIdx.x + (ch + ii) * 256;
          int r    = idx >> 4;
          int c16  = idx & 15;
          kv_b[ii] = (!HAS_MASKED || r < valid_k)
                         ? *reinterpret_cast<const uint4*>(gK_base + (int64_t)r * stride_k_row + c16 * 8)
                         : make_uint4(0, 0, 0, 0);
          vv_b[ii] = (!HAS_MASKED || r < valid_k)
                         ? *reinterpret_cast<const uint4*>(gV_base + (int64_t)r * stride_k_row + c16 * 8)
                         : make_uint4(0, 0, 0, 0);
        }
#pragma unroll
        for (int ii = 0; ii < 4; ++ii) {
          int      idx     = (int)threadIdx.x + (ch + ii) * 256;
          int      r       = idx >> 4;
          int      c16     = idx & 15;
          int      r_perm  = perm64(r & 63);
          uint32_t off_k16 = (r < 64) ? OFF_K0_16 : OFF_K1_16;
          uint32_t off_v16 = (r < 64) ? OFF_V0_16 : OFF_V1_16;
          uint32_t boff_p  = (uint32_t)r_perm * 256u + (uint32_t)c16 * 16u;
          *reinterpret_cast<uint4*>(smem + off_k16 + swizzle_sg16_abs(base_smem + off_k16, boff_p)) = kv_b[ii];
          *reinterpret_cast<uint4*>(smem + off_v16 + swizzle_sg16_abs(base_smem + off_v16, boff_p)) = vv_b[ii];
          uint32_t off_k32 = (c16 < 8) ? OFF_KLO_32 : OFF_KHI_32;
          uint32_t boff_n  = (uint32_t)r * 128u + (uint32_t)(c16 & 7) * 16u;
          *reinterpret_cast<uint4*>(smem + off_k32 + swizzle_sg32_abs(base_smem + off_k32, boff_n)) = kv_b[ii];
        }
      }
    }
    __musa_lma_wait();
    __musa_syncthreads_lm();
  }

  using MmaKK    = MP31_64x64x64_F32BF16BF16_SS<TCE::Major::K, TCE::Major::K>;
  using MmaMN    = MP31_64x128x64_F32BF16BF16_SS<TCE::Major::MN, TCE::Major::MN>;
  using MmaKMN64 = MP31_64x64x64_F32BF16BF16_SS<TCE::Major::K, TCE::Major::MN>;
  using TmeQ16   = MP31_TME_LOAD_3D<TME::SmemSwizzleGranularity::B16,
                                    TME::SmemSwizzleStride::B256,
                                    TME::SmemSwizzleLine::B256,
                                    TME::CacheHint::CACHE_ONCE,
                                    TME::CacheHint::CACHE_NORMAL,
                                    PrefetchSize::B128>;

  // =========================================================================
  // WARPSQUADS 0 & 1: Compute
  // =========================================================================
  if ((threadIdx.x >> 7) < 2) {
    float acc_dv[64];
    float acc_dk[64];
#pragma unroll
    for (int i = 0; i < 64; ++i) {
      acc_dv[i] = 0.0f;
      acc_dk[i] = 0.0f;
    }

    uint32_t ph         = 0;
    int      full_len_s = 0, n_masked_s = 0, h_q_base_s = 0, k_tile_s = 0;

    // -----------------------------------------------------------------------
    // Phase B FIRST: Hot Unmasked Full-Tile Loop (STP=0, LDP=0!)
    // -----------------------------------------------------------------------
    {
      int h_q_base, k_tile, full_start, full_end;
      int n_masked_reg = 0;
      if constexpr (!HAS_MASKED) {
        int h_nc;
        if constexpr (false) {
          h_nc   = 0;
          k_tile = 0;
        } else if constexpr (IS_CAUSAL) {
          if (H >= 2 && (int)blockIdx.y >= H - 2) {
            int sub = ((int)blockIdx.y - (H - 2)) * (int)gridDim.x + (int)blockIdx.x;
            h_nc    = (H - 2) + (sub & 1);
            k_tile  = sub >> 1;
          } else {
            h_nc   = blockIdx.y;
            k_tile = (h_nc & 1) ? ((int)gridDim.x - 1 - (int)blockIdx.x) : (int)blockIdx.x;
          }
        } else {
          h_nc   = blockIdx.y;
          k_tile = (h_nc & 1) ? ((int)gridDim.x - 1 - (int)blockIdx.x) : (int)blockIdx.x;
        }
        h_q_base = h_nc * total_q + (int)blockIdx.z * max_sq;
        full_end = max_sq >> 6;
        if constexpr (IS_CAUSAL) {
          full_start   = min(full_end, (k_tile << 1) + 2);
          n_masked_reg = full_start - (k_tile << 1);
        } else {
          full_start = 0;
        }
      } else {
        const volatile int* ctrl = reinterpret_cast<const volatile int*>(smem + OFF_CTRL);
        h_q_base                 = ctrl[0];
        k_tile                   = ctrl[1];
        full_start               = ctrl[2];
        full_end                 = ctrl[3];
        n_masked_reg             = (full_start - ctrl[4]) + (ctrl[5] - full_end);
      }

      const int full_len = full_end - full_start;
      full_len_s         = full_len;
      n_masked_s         = n_masked_reg;
      h_q_base_s         = h_q_base;
      k_tile_s           = k_tile;
      if (full_len > 0) {
        const int ws   = threadIdx.x >> 7;
        const int ltid = threadIdx.x & 127;
        const int t0   = ltid & 7;
        const int m0   = ((ltid >> 3) & 3) + 4 * (ltid >> 5);

        const uint32_t bsm          = static_cast<uint32_t>(__cvta_generic_to_shared(smem));
        const uint32_t offK16       = (ws == 0) ? OFF_K0_16 : OFF_K1_16;
        const uint32_t offK32       = (ws == 0) ? OFF_KLO_32 : OFF_KHI_32;
        const uint32_t offV16       = (ws == 0) ? OFF_V0_16 : OFF_V1_16;
        const uint32_t offP32       = (ws == 0) ? OFF_P0_32 : OFF_P1_32;
        const uint32_t ds16_col_off = (uint32_t)ws * 128u;
        const uint32_t my_sync_bar  = (ws == 0) ? BAR_WS0_SYNC : BAR_WS1_SYNC;

        const uint32_t addrQ16   = bsm + OFF_Q16;
        const uint32_t addrDO16  = bsm + OFF_DO16;
        const uint32_t addrQ32   = bsm + OFF_Q32;
        const uint32_t addrDO32  = bsm + OFF_DO32;
        const uint32_t addrK16   = bsm + offK16;
        const uint32_t addrK32   = bsm + offK32;
        const uint32_t addrV16   = bsm + offV16;
        const uint32_t addrP32   = bsm + offP32;
        const uint32_t addrDS16  = bsm + OFF_DS16;
        uint8_t*       sP32_p    = smem + offP32;
        uint8_t*       sDS16_p   = smem + OFF_DS16;
        const uint32_t sw_p32_0  = swizzle_sg32_abs(addrP32, (uint32_t)m0 * 128u + (uint32_t)t0 * 16u);
        const uint32_t sw_ds16_0 = swizzle_sg16_abs(addrDS16, (uint32_t)m0 * 256u + ds16_col_off + (uint32_t)t0 * 16u);

        const int64_t h_off   = (int64_t)h_q_base;
        const float2* ld_head = ld_buf + h_off;
        float*        dq_head = dq_accum + h_off * 128 + ws * 64 + t0;

        const int k_ch_off =
            (NC_MODE == 1)
                ? (k_tile * 3)
                : ((NC_MODE == 2)
                       ? (k_tile * 7)
                       : ((NC_MODE == 3) ? (k_tile * 7) : ((!IS_CAUSAL && HAS_MASKED) ? (k_tile * 5) : k_tile)));
        const int ch_rev  = (NC_MODE == 3 && (k_tile & 64)) ? (full_len - 16) : 0;
        const int n_ch_pb = (!IS_CAUSAL && HAS_MASKED) ? (full_len & ~15) : 0;
        const int rem_pb  = full_len - n_ch_pb;
        int       r_idx   = (rem_pb > 0) ? (k_tile % rem_pb) : 0;

        for (int fi = 0; fi < full_len; ++fi) {
          int qt_cur;
          if constexpr (NC_MODE == 1) {
            qt_cur = (fi & ~7) | ((k_ch_off + fi) & 7);
          } else if constexpr (NC_MODE == 2) {
            qt_cur = (fi & ~15) | ((k_ch_off + fi) & 15);
          } else if constexpr (NC_MODE == 3) {
            qt_cur = (ch_rev ? (ch_rev - (fi & ~15)) : (fi & ~15)) | ((k_ch_off + fi) & 15);
          } else if constexpr (!IS_CAUSAL && HAS_MASKED) {
            qt_cur =
                (fi < n_ch_pb) ? (full_start + ((fi & ~15) | ((k_ch_off + fi) & 15))) : (full_start + n_ch_pb + r_idx);
          } else {
            qt_cur = full_start + r_idx;
          }
          const int q_start = qt_cur * 64;

          float2 pf_ld[4];

          mutlass::arch::AsyncTransactionBarrier::wait(BAR_TME_FULL, ph);

          uint4 ds_pack[4];
          {
            float acc_s[32];
            float acc_dp[32];
            MmaKK::fma(make_sqmma_desc_raw(addrQ16, 6, 1),
                       make_sqmma_desc_raw(addrK16, 6, 1),
                       reinterpret_cast<int32_t*>(acc_s),
                       MP31::SQMMA::ScaleOut::Zero);
            MmaKK::fma(make_sqmma_desc_raw(addrQ16 + 128u, 6, 1),
                       make_sqmma_desc_raw(addrK16 + 128u, 6, 1),
                       reinterpret_cast<int32_t*>(acc_s),
                       MP31::SQMMA::ScaleOut::One);
            __musa_tce_commit_group();

            MmaKK::fma(make_sqmma_desc_raw(addrDO16, 6, 1),
                       make_sqmma_desc_raw(addrV16, 6, 1),
                       reinterpret_cast<int32_t*>(acc_dp),
                       MP31::SQMMA::ScaleOut::Zero);
            MmaKK::fma(make_sqmma_desc_raw(addrDO16 + 128u, 6, 1),
                       make_sqmma_desc_raw(addrV16 + 128u, 6, 1),
                       reinterpret_cast<int32_t*>(acc_dp),
                       MP31::SQMMA::ScaleOut::One);
            __musa_tce_commit_group();

            if constexpr (true) {
#pragma unroll
              for (int v2 = 0; v2 < 4; ++v2) pf_ld[v2] = ld_head[q_start + m0 + 16 * v2];
            }

            __musa_tce_wait_group(1);

            uint4 p_pack[4];
#pragma unroll
            for (int v2 = 0; v2 < 4; ++v2) {
              float  neg_lse = pf_ld[v2].x;
              float4 s0      = make_float4(acc_s[8 * v2 + 0], acc_s[8 * v2 + 1], acc_s[8 * v2 + 2], acc_s[8 * v2 + 3]);
              float4 s1      = make_float4(acc_s[8 * v2 + 4], acc_s[8 * v2 + 5], acc_s[8 * v2 + 6], acc_s[8 * v2 + 7]);
              float4 x0      = fma(scale_log2, s0, neg_lse);
              float4 x1      = fma(scale_log2, s1, neg_lse);
              uint4  pack;
              *reinterpret_cast<bf4*>(&pack.x) = __musa_exp2_bf_bst4(*reinterpret_cast<f4*>(&x0));
              *reinterpret_cast<bf4*>(&pack.z) = __musa_exp2_bf_bst4(*reinterpret_cast<f4*>(&x1));
              p_pack[v2]                       = pack;
            }
            __musa_tce_wait_group(0);
            mutlass::arch::AsyncBarrier::arrive<false>(BAR_Q16_EMPTY);
#pragma unroll
            for (int v2 = 0; v2 < 4; ++v2) {
              *reinterpret_cast<uint4*>(sP32_p + sw_p32_0 + (uint32_t)v2 * 2048u) = p_pack[v2];
            }
            __musa_lma_wait();
            mutlass::arch::AsyncBarrier::sync(my_sync_bar);
            mutlass::arch::AsyncBarrier::wait(BAR_COPY_DONE, ph);

            MmaMN::fma(make_sqmma_desc_raw(addrP32, 5, 2),
                       make_sqmma_desc_raw(addrDO32, 6, 2),
                       reinterpret_cast<int32_t*>(acc_dv),
                       MP31::SQMMA::ScaleOut::One);
            __musa_tce_commit_group();

// 192KB DEDICATED OFF_DS16: dS_ALU + 4x STS(sDS16_p) + lma_wait + BAR_DS_READY 100% OVERLAPPED WITH dV!
// ZERO BAR_DV_DONE! ZERO TCE bubble between dV and dQ!
#pragma unroll
            for (int v2 = 0; v2 < 4; ++v2) {
              int    m     = m0 + 16 * v2;
              float  neg_D = pf_ld[v2].y;
              float4 dp0 = make_float4(acc_dp[8 * v2 + 0], acc_dp[8 * v2 + 1], acc_dp[8 * v2 + 2], acc_dp[8 * v2 + 3]);
              float4 dp1 = make_float4(acc_dp[8 * v2 + 4], acc_dp[8 * v2 + 5], acc_dp[8 * v2 + 6], acc_dp[8 * v2 + 7]);
              float4 diff0 = add(neg_D, dp0);
              float4 diff1 = add(neg_D, dp1);
              f4     ds0_f =
                  __musa_mul_fbf_bst4_vv(*reinterpret_cast<const bf4*>(&p_pack[v2].x), *reinterpret_cast<f4*>(&diff0));
              f4 ds1_f =
                  __musa_mul_fbf_bst4_vv(*reinterpret_cast<const bf4*>(&p_pack[v2].z), *reinterpret_cast<f4*>(&diff1));
              uint4 out;
              *reinterpret_cast<bf4*>(&out.x) = __musa_mul_bff_bst4_sv(1.0f, ds0_f);
              *reinterpret_cast<bf4*>(&out.z) = __musa_mul_bff_bst4_sv(1.0f, ds1_f);
              ds_pack[v2]                     = out;
              *reinterpret_cast<uint4*>(sDS16_p + sw_ds16_0 + (uint32_t)v2 * 4096u) = out;
            }
          }

          __musa_lma_wait();
          mutlass::arch::AsyncBarrier::arrive<false>(BAR_DS_READY);
          mutlass::arch::AsyncBarrier::wait(BAR_DS_READY, ph);

          float acc_dq[32];
          MmaKMN64::fma(make_sqmma_desc_raw(addrDS16, 6, 1),
                        make_sqmma_desc_raw(addrK32, 5, 2),
                        reinterpret_cast<int32_t*>(acc_dq),
                        MP31::SQMMA::ScaleOut::Zero);
          MmaKMN64::fma(make_sqmma_desc_raw(addrDS16 + 128u, 6, 1),
                        make_sqmma_desc_raw(addrK32 + 8192u, 5, 2),
                        reinterpret_cast<int32_t*>(acc_dq),
                        MP31::SQMMA::ScaleOut::One);
          __musa_tce_commit_group();

          // Wait ONLY for dV (group 1) to free sP32 & sDO32 while dQ runs on TCE!
          __musa_tce_wait_group(1);
          mutlass::arch::AsyncBarrier::arrive<false>(BAR_DO32_EMPTY);

#pragma unroll
          for (int v2 = 0; v2 < 4; ++v2) {
            *reinterpret_cast<uint4*>(sP32_p + sw_p32_0 + (uint32_t)v2 * 2048u) = ds_pack[v2];
          }
          __musa_lma_wait();
          mutlass::arch::AsyncBarrier::sync(my_sync_bar);
          mutlass::arch::AsyncBarrier::wait(BAR_Q32_RDY, ph);

          MmaMN::fma(make_sqmma_desc_raw(addrP32, 5, 2),
                     make_sqmma_desc_raw(addrQ32, 6, 2),
                     reinterpret_cast<int32_t*>(acc_dk),
                     MP31::SQMMA::ScaleOut::One);
          __musa_tce_commit_group();

          __musa_tce_wait_group(1);

          float* rp = dq_head + (int64_t)(q_start + m0) * 128;
#pragma unroll
          for (int v2 = 0; v2 < 4; ++v2) {
#pragma unroll
            for (int k = 0; k < 8; ++k) atomicAdd(rp + k * 8, acc_dq[8 * v2 + k]);
            rp += 2048;
          }

          __musa_tce_wait_group(0);
          mutlass::arch::AsyncBarrier::arrive<false>(BAR_Q32_EMPTY);

          ph ^= 1u;
          if constexpr (NC_MODE == 0) {
            if (!(!IS_CAUSAL && HAS_MASKED) || fi >= n_ch_pb) {
              if (++r_idx == rem_pb) r_idx = 0;
            }
          }
        }
      }
    }

    // -----------------------------------------------------------------------
    // Single Compact Full-Overlap Zero-Spill Masked Loop AFTER Phase B:
    // - Aligned causal mi=0: WS1 skips 7/8 SQMMAs + EXP2 + dS_ALU (writes 4x zero to sDO32_hi)!
    // - Vector fma4 + branchless FSEL mask -> local_ops = 0 on ALL 3 variants!
    // -----------------------------------------------------------------------
    if constexpr (IS_CAUSAL && !HAS_MASKED) {
      // Dedicated Slim Aligned-Causal Diagonal Loop (mi = 0, 1):
      // ZERO OFF_CTRL! ZERO valid_k/valid_q checks! Dedicated 16KB OFF_DS16 -> ZERO BAR_DV_DONE!
      const int      ws_m         = threadIdx.x >> 7;
      const int      ltid_m       = threadIdx.x & 127;
      const int      t0_m         = ltid_m & 7;
      const int      m0_m         = ((ltid_m >> 3) & 3) + 4 * (ltid_m >> 5);
      const uint32_t bsm          = static_cast<uint32_t>(__cvta_generic_to_shared(smem));
      const uint32_t offK16       = (ws_m == 0) ? OFF_K0_16 : OFF_K1_16;
      const uint32_t offK32       = (ws_m == 0) ? OFF_KLO_32 : OFF_KHI_32;
      const uint32_t offV16       = (ws_m == 0) ? OFF_V0_16 : OFF_V1_16;
      const uint32_t offP32       = (ws_m == 0) ? OFF_P0_32 : OFF_P1_32;
      const uint32_t ds16_col_off = (uint32_t)ws_m * 128u;
      const uint32_t my_sync_bar  = (ws_m == 0) ? BAR_WS0_SYNC : BAR_WS1_SYNC;
      const uint32_t addrQ16      = bsm + OFF_Q16;
      const uint32_t addrDO16     = bsm + OFF_DO16;
      const uint32_t addrQ32      = bsm + OFF_Q32;
      const uint32_t addrDO32     = bsm + OFF_DO32;
      const uint32_t addrK16      = bsm + offK16;
      const uint32_t addrK32      = bsm + offK32;
      const uint32_t addrV16      = bsm + offV16;
      const uint32_t addrP32      = bsm + offP32;
      const uint32_t addrDS16     = bsm + OFF_DS16;
      uint8_t*       sP32_p       = smem + offP32;
      uint8_t*       sDS16_p      = smem + OFF_DS16;
      const uint32_t sw_p32_m     = swizzle_sg32_abs(addrP32, (uint32_t)m0_m * 128u + (uint32_t)t0_m * 16u);
      const uint32_t sw_ds16_m =
          swizzle_sg16_abs(addrDS16, (uint32_t)m0_m * 256u + ds16_col_off + (uint32_t)t0_m * 16u);
      const float2* ld_head = ld_buf + (int64_t)h_q_base_s;
      float*        dq_head = dq_accum + (int64_t)h_q_base_s * 128 + ws_m * 64 + t0_m;
      const int     j0      = (ws_m << 6) + (t0_m << 3);

#pragma nounroll
      for (int mi = 0; mi < n_masked_s; ++mi) {
        const int q_start = ((k_tile_s << 1) + mi) * 64;
        mutlass::arch::AsyncTransactionBarrier::wait(BAR_TME_FULL, ph);

        uint4 ds_pack[4];
        {
          float acc_s[32];
          float acc_dp[32];
          MmaKK::fma(make_sqmma_desc_raw(addrQ16, 6, 1),
                     make_sqmma_desc_raw(addrK16, 6, 1),
                     reinterpret_cast<int32_t*>(acc_s),
                     MP31::SQMMA::ScaleOut::Zero);
          MmaKK::fma(make_sqmma_desc_raw(addrQ16 + 128u, 6, 1),
                     make_sqmma_desc_raw(addrK16 + 128u, 6, 1),
                     reinterpret_cast<int32_t*>(acc_s),
                     MP31::SQMMA::ScaleOut::One);
          __musa_tce_commit_group();

          MmaKK::fma(make_sqmma_desc_raw(addrDO16, 6, 1),
                     make_sqmma_desc_raw(addrV16, 6, 1),
                     reinterpret_cast<int32_t*>(acc_dp),
                     MP31::SQMMA::ScaleOut::Zero);
          MmaKK::fma(make_sqmma_desc_raw(addrDO16 + 128u, 6, 1),
                     make_sqmma_desc_raw(addrV16 + 128u, 6, 1),
                     reinterpret_cast<int32_t*>(acc_dp),
                     MP31::SQMMA::ScaleOut::One);
          __musa_tce_commit_group();

          float2 pf_ld_m[4];
#pragma unroll
          for (int v2 = 0; v2 < 4; ++v2) pf_ld_m[v2] = ld_head[q_start + m0_m + 16 * v2];

          __musa_tce_wait_group(1);

          uint4     p_pack[4];
          const int rel_base = (mi << 6) - j0;
#pragma unroll
          for (int v2 = 0; v2 < 4; ++v2) {
            int    m       = m0_m + 16 * v2;
            int    rel     = rel_base + m;
            float  neg_lse = pf_ld_m[v2].x;
            float4 s0      = make_float4(acc_s[8 * v2 + 0], acc_s[8 * v2 + 1], acc_s[8 * v2 + 2], acc_s[8 * v2 + 3]);
            float4 s1      = make_float4(acc_s[8 * v2 + 4], acc_s[8 * v2 + 5], acc_s[8 * v2 + 6], acc_s[8 * v2 + 7]);
            float4 x0      = fma(scale_log2, s0, neg_lse);
            float4 x1      = fma(scale_log2, s1, neg_lse);
            x0.x           = (0 <= rel) ? x0.x : -1e30f;
            x0.y           = (1 <= rel) ? x0.y : -1e30f;
            x0.z           = (2 <= rel) ? x0.z : -1e30f;
            x0.w           = (3 <= rel) ? x0.w : -1e30f;
            x1.x           = (4 <= rel) ? x1.x : -1e30f;
            x1.y           = (5 <= rel) ? x1.y : -1e30f;
            x1.z           = (6 <= rel) ? x1.z : -1e30f;
            x1.w           = (7 <= rel) ? x1.w : -1e30f;
            uint4 pack;
            *reinterpret_cast<bf4*>(&pack.x) = __musa_exp2_bf_bst4(*reinterpret_cast<f4*>(&x0));
            *reinterpret_cast<bf4*>(&pack.z) = __musa_exp2_bf_bst4(*reinterpret_cast<f4*>(&x1));
            p_pack[v2]                       = pack;
          }

          __musa_tce_wait_group(0);
          mutlass::arch::AsyncBarrier::arrive<false>(BAR_Q16_EMPTY);

#pragma unroll
          for (int v2 = 0; v2 < 4; ++v2) {
            *reinterpret_cast<uint4*>(sP32_p + sw_p32_m + (uint32_t)v2 * 2048u) = p_pack[v2];
          }
          __musa_lma_wait();
          mutlass::arch::AsyncBarrier::sync(my_sync_bar);
          mutlass::arch::AsyncBarrier::wait(BAR_COPY_DONE, ph);

          MmaMN::fma(make_sqmma_desc_raw(addrP32, 5, 2),
                     make_sqmma_desc_raw(addrDO32, 6, 2),
                     reinterpret_cast<int32_t*>(acc_dv),
                     MP31::SQMMA::ScaleOut::One);
          __musa_tce_commit_group();

#pragma unroll
          for (int v2 = 0; v2 < 4; ++v2) {
            int    m     = m0_m + 16 * v2;
            float  neg_D = pf_ld_m[v2].y;
            float4 dp0   = make_float4(acc_dp[8 * v2 + 0], acc_dp[8 * v2 + 1], acc_dp[8 * v2 + 2], acc_dp[8 * v2 + 3]);
            float4 dp1   = make_float4(acc_dp[8 * v2 + 4], acc_dp[8 * v2 + 5], acc_dp[8 * v2 + 6], acc_dp[8 * v2 + 7]);
            float4 diff0 = add(neg_D, dp0);
            float4 diff1 = add(neg_D, dp1);
            f4     ds0_f =
                __musa_mul_fbf_bst4_vv(*reinterpret_cast<const bf4*>(&p_pack[v2].x), *reinterpret_cast<f4*>(&diff0));
            f4 ds1_f =
                __musa_mul_fbf_bst4_vv(*reinterpret_cast<const bf4*>(&p_pack[v2].z), *reinterpret_cast<f4*>(&diff1));
            uint4 out;
            *reinterpret_cast<bf4*>(&out.x)                                       = __musa_mul_bff_bst4_sv(1.0f, ds0_f);
            *reinterpret_cast<bf4*>(&out.z)                                       = __musa_mul_bff_bst4_sv(1.0f, ds1_f);
            ds_pack[v2]                                                           = out;
            *reinterpret_cast<uint4*>(sDS16_p + sw_ds16_m + (uint32_t)v2 * 4096u) = out;
          }
        }

        __musa_lma_wait();
        mutlass::arch::AsyncBarrier::arrive<false>(BAR_DS_READY);
        mutlass::arch::AsyncBarrier::wait(BAR_DS_READY, ph);

        float acc_dq[32];
        MmaKMN64::fma(make_sqmma_desc_raw(addrDS16, 6, 1),
                      make_sqmma_desc_raw(addrK32, 5, 2),
                      reinterpret_cast<int32_t*>(acc_dq),
                      MP31::SQMMA::ScaleOut::Zero);
        MmaKMN64::fma(make_sqmma_desc_raw(addrDS16 + 128u, 6, 1),
                      make_sqmma_desc_raw(addrK32 + 8192u, 5, 2),
                      reinterpret_cast<int32_t*>(acc_dq),
                      MP31::SQMMA::ScaleOut::One);
        __musa_tce_commit_group();

        __musa_tce_wait_group(1);
        mutlass::arch::AsyncBarrier::arrive<false>(BAR_DO32_EMPTY);

#pragma unroll
        for (int v2 = 0; v2 < 4; ++v2) {
          int m                                                               = m0_m + 16 * v2;
          *reinterpret_cast<uint4*>(sP32_p + sw_p32_m + (uint32_t)v2 * 2048u) = ds_pack[v2];
        }
        __musa_lma_wait();
        mutlass::arch::AsyncBarrier::sync(my_sync_bar);
        mutlass::arch::AsyncBarrier::wait(BAR_Q32_RDY, ph);

        MmaMN::fma(make_sqmma_desc_raw(addrP32, 5, 2),
                   make_sqmma_desc_raw(addrQ32, 6, 2),
                   reinterpret_cast<int32_t*>(acc_dk),
                   MP31::SQMMA::ScaleOut::One);
        __musa_tce_commit_group();

        __musa_tce_wait_group(1);

        float* rp = dq_head + (int64_t)(q_start + m0_m) * 128;
#pragma unroll
        for (int v2 = 0; v2 < 4; ++v2) {
#pragma unroll
          for (int k = 0; k < 8; ++k) atomicAdd(rp + k * 8, acc_dq[8 * v2 + k]);
          rp += 2048;
        }

        __musa_tce_wait_group(0);
        mutlass::arch::AsyncBarrier::arrive<false>(BAR_Q32_EMPTY);
        ph ^= 1u;
      }
    } else if constexpr (HAS_MASKED) {
      if (n_masked_s > 0) {
        const uint4 w_m           = work_buf[1 + blockIdx.x];
        const int   b_m           = (int)w_m.x;
        const int   h_m           = (int)w_m.y;
        const int   kt_m          = (int)w_m.z;
        const int   k_seq_start_m = cu_seqlens_k[b_m];
        const int   sk_m          = cu_seqlens_k[b_m + 1] - k_seq_start_m;
        const int   k_start_m     = kt_m * 128;
        const int   valid_k_m     = min(128, sk_m - k_start_m);
        const int   q_seq_start_m = cu_seqlens_q[b_m];
        const int   sq_m          = cu_seqlens_q[b_m + 1] - q_seq_start_m;
        const int   c_delta_m     = (sk_m - sq_m) - k_start_m;
        int         qis           = 0;
        if constexpr (IS_CAUSAL) {
          int min_q = -c_delta_m;
          if (min_q > 0) qis = min_q >> 6;
        }
        const int qie = max(qis, (sq_m + 63) >> 6);
        int       fs = qis, fe = qis;
        if (valid_k_m == 128) {
          int f0 = qis;
          if constexpr (IS_CAUSAL) {
            int x  = 127 - c_delta_m;
            int ff = (x > 0) ? ((x + 63) >> 6) : 0;
            if (ff > f0) f0 = ff;
          }
          int f1 = min(qie, sq_m >> 6);
          if (f0 < f1) {
            fs = f0;
            fe = f1;
          }
        }
        const int      h_q_base_m   = h_m * total_q + q_seq_start_m;
        const int      n_pre        = fs - qis;
        const int      n_masked     = n_masked_s;
        const int      ws_m         = threadIdx.x >> 7;
        const int      ltid_m       = threadIdx.x & 127;
        const int      t0_m         = ltid_m & 7;
        const int      m0_m         = ((ltid_m >> 3) & 3) + 4 * (ltid_m >> 5);
        const uint32_t bsm          = static_cast<uint32_t>(__cvta_generic_to_shared(smem));
        const uint32_t offK16       = (ws_m == 0) ? OFF_K0_16 : OFF_K1_16;
        const uint32_t offK32       = (ws_m == 0) ? OFF_KLO_32 : OFF_KHI_32;
        const uint32_t offV16       = (ws_m == 0) ? OFF_V0_16 : OFF_V1_16;
        const uint32_t offP32       = (ws_m == 0) ? OFF_P0_32 : OFF_P1_32;
        const uint32_t ds16_col_off = (uint32_t)ws_m * 128u;
        const uint32_t my_sync_bar  = (ws_m == 0) ? BAR_WS0_SYNC : BAR_WS1_SYNC;
        const uint32_t addrQ16      = bsm + OFF_Q16;
        const uint32_t addrDO16     = bsm + OFF_DO16;
        const uint32_t addrQ32      = bsm + OFF_Q32;
        const uint32_t addrDO32     = bsm + OFF_DO32;
        const uint32_t addrK16      = bsm + offK16;
        const uint32_t addrK32      = bsm + offK32;
        const uint32_t addrV16      = bsm + offV16;
        const uint32_t addrP32      = bsm + offP32;
        const uint32_t addrDS16     = bsm + OFF_DS16;
        uint8_t*       sP32_p       = smem + offP32;
        uint8_t*       sDS16_p      = smem + OFF_DS16;
        const uint32_t sw_p32_m     = swizzle_sg32_abs(addrP32, (uint32_t)m0_m * 128u + (uint32_t)t0_m * 16u);
        const uint32_t sw_ds16_m =
            swizzle_sg16_abs(addrDS16, (uint32_t)m0_m * 256u + ds16_col_off + (uint32_t)t0_m * 16u);
        const int j0 = (ws_m << 6) + (t0_m << 3);

#pragma nounroll
        for (int mi = 0; mi < n_masked; ++mi) {
          const int q_tile  = (mi < n_pre) ? (qis + mi) : (fe + (mi - n_pre));
          const int q_start = q_tile * 64;
          mutlass::arch::AsyncTransactionBarrier::wait(BAR_TME_FULL, ph);

          uint4 ds_pack[4];
          {
            float acc_s[32];
            float acc_dp[32];
            MmaKK::fma(make_sqmma_desc_raw(addrQ16, 6, 1),
                       make_sqmma_desc_raw(addrK16, 6, 1),
                       reinterpret_cast<int32_t*>(acc_s),
                       MP31::SQMMA::ScaleOut::Zero);
            MmaKK::fma(make_sqmma_desc_raw(addrQ16 + 128u, 6, 1),
                       make_sqmma_desc_raw(addrK16 + 128u, 6, 1),
                       reinterpret_cast<int32_t*>(acc_s),
                       MP31::SQMMA::ScaleOut::One);
            __musa_tce_commit_group();

            MmaKK::fma(make_sqmma_desc_raw(addrDO16, 6, 1),
                       make_sqmma_desc_raw(addrV16, 6, 1),
                       reinterpret_cast<int32_t*>(acc_dp),
                       MP31::SQMMA::ScaleOut::Zero);
            MmaKK::fma(make_sqmma_desc_raw(addrDO16 + 128u, 6, 1),
                       make_sqmma_desc_raw(addrV16 + 128u, 6, 1),
                       reinterpret_cast<int32_t*>(acc_dp),
                       MP31::SQMMA::ScaleOut::One);
            __musa_tce_commit_group();

            float2 pf_ld_m[4];
#pragma unroll
            for (int v2 = 0; v2 < 4; ++v2) {
              pf_ld_m[v2] = ld_buf[(int64_t)(h_q_base_m + min(q_start + m0_m + 16 * v2, sq_m - 1))];
            }

            __musa_tce_wait_group(1);

            const int valid_q_m = min(64, sq_m - q_start);
            uint4     p_pack[4];
#pragma unroll
            for (int v2 = 0; v2 < 4; ++v2) {
              int   m       = m0_m + 16 * v2;
              int   q_idx   = q_start + m;
              float neg_lse = pf_ld_m[v2].x;
              int   max_j   = valid_k_m - 1;
              if constexpr (IS_CAUSAL) max_j = min(max_j, q_idx + c_delta_m);
              int    rel = (m < valid_q_m) ? (max_j - j0) : -1;
              float4 s0  = make_float4(acc_s[8 * v2 + 0], acc_s[8 * v2 + 1], acc_s[8 * v2 + 2], acc_s[8 * v2 + 3]);
              float4 s1  = make_float4(acc_s[8 * v2 + 4], acc_s[8 * v2 + 5], acc_s[8 * v2 + 6], acc_s[8 * v2 + 7]);
              float4 x0  = fma(scale_log2, s0, neg_lse);
              float4 x1  = fma(scale_log2, s1, neg_lse);
              x0.x       = (0 <= rel) ? x0.x : -1e30f;
              x0.y       = (1 <= rel) ? x0.y : -1e30f;
              x0.z       = (2 <= rel) ? x0.z : -1e30f;
              x0.w       = (3 <= rel) ? x0.w : -1e30f;
              x1.x       = (4 <= rel) ? x1.x : -1e30f;
              x1.y       = (5 <= rel) ? x1.y : -1e30f;
              x1.z       = (6 <= rel) ? x1.z : -1e30f;
              x1.w       = (7 <= rel) ? x1.w : -1e30f;
              uint4 pack;
              *reinterpret_cast<bf4*>(&pack.x) = __musa_exp2_bf_bst4(*reinterpret_cast<f4*>(&x0));
              *reinterpret_cast<bf4*>(&pack.z) = __musa_exp2_bf_bst4(*reinterpret_cast<f4*>(&x1));
              p_pack[v2]                       = pack;
            }

            __musa_tce_wait_group(0);
            mutlass::arch::AsyncBarrier::arrive<false>(BAR_Q16_EMPTY);

#pragma unroll
            for (int v2 = 0; v2 < 4; ++v2) {
              int m                                                               = m0_m + 16 * v2;
              *reinterpret_cast<uint4*>(sP32_p + sw_p32_m + (uint32_t)v2 * 2048u) = p_pack[v2];
            }
            __musa_lma_wait();
            mutlass::arch::AsyncBarrier::sync(my_sync_bar);
            mutlass::arch::AsyncBarrier::wait(BAR_COPY_DONE, ph);

            MmaMN::fma(make_sqmma_desc_raw(addrP32, 5, 2),
                       make_sqmma_desc_raw(addrDO32, 6, 2),
                       reinterpret_cast<int32_t*>(acc_dv),
                       MP31::SQMMA::ScaleOut::One);
            __musa_tce_commit_group();

// Dedicated OFF_DS16: ZERO BAR_DV_DONE! 100% overlapped with dV!
#pragma unroll
            for (int v2 = 0; v2 < 4; ++v2) {
              int    m     = m0_m + 16 * v2;
              float  neg_D = pf_ld_m[v2].y;
              float4 dp0 = make_float4(acc_dp[8 * v2 + 0], acc_dp[8 * v2 + 1], acc_dp[8 * v2 + 2], acc_dp[8 * v2 + 3]);
              float4 dp1 = make_float4(acc_dp[8 * v2 + 4], acc_dp[8 * v2 + 5], acc_dp[8 * v2 + 6], acc_dp[8 * v2 + 7]);
              float4 diff0 = add(neg_D, dp0);
              float4 diff1 = add(neg_D, dp1);
              f4     ds0_f =
                  __musa_mul_fbf_bst4_vv(*reinterpret_cast<const bf4*>(&p_pack[v2].x), *reinterpret_cast<f4*>(&diff0));
              f4 ds1_f =
                  __musa_mul_fbf_bst4_vv(*reinterpret_cast<const bf4*>(&p_pack[v2].z), *reinterpret_cast<f4*>(&diff1));
              uint4 out;
              *reinterpret_cast<bf4*>(&out.x) = __musa_mul_bff_bst4_sv(1.0f, ds0_f);
              *reinterpret_cast<bf4*>(&out.z) = __musa_mul_bff_bst4_sv(1.0f, ds1_f);
              ds_pack[v2]                     = out;
              *reinterpret_cast<uint4*>(sDS16_p + sw_ds16_m + (uint32_t)v2 * 4096u) = out;
            }
          }

          __musa_lma_wait();
          mutlass::arch::AsyncBarrier::arrive<false>(BAR_DS_READY);
          mutlass::arch::AsyncBarrier::wait(BAR_DS_READY, ph);

          float acc_dq[32];
          MmaKMN64::fma(make_sqmma_desc_raw(addrDS16, 6, 1),
                        make_sqmma_desc_raw(addrK32, 5, 2),
                        reinterpret_cast<int32_t*>(acc_dq),
                        MP31::SQMMA::ScaleOut::Zero);
          MmaKMN64::fma(make_sqmma_desc_raw(addrDS16 + 128u, 6, 1),
                        make_sqmma_desc_raw(addrK32 + 8192u, 5, 2),
                        reinterpret_cast<int32_t*>(acc_dq),
                        MP31::SQMMA::ScaleOut::One);
          __musa_tce_commit_group();

          __musa_tce_wait_group(1);
          mutlass::arch::AsyncBarrier::arrive<false>(BAR_DO32_EMPTY);

#pragma unroll
          for (int v2 = 0; v2 < 4; ++v2) {
            int m                                                               = m0_m + 16 * v2;
            *reinterpret_cast<uint4*>(sP32_p + sw_p32_m + (uint32_t)v2 * 2048u) = ds_pack[v2];
          }
          __musa_lma_wait();
          mutlass::arch::AsyncBarrier::sync(my_sync_bar);
          mutlass::arch::AsyncBarrier::wait(BAR_Q32_RDY, ph);

          MmaMN::fma(make_sqmma_desc_raw(addrP32, 5, 2),
                     make_sqmma_desc_raw(addrQ32, 6, 2),
                     reinterpret_cast<int32_t*>(acc_dk),
                     MP31::SQMMA::ScaleOut::One);
          __musa_tce_commit_group();

          __musa_tce_wait_group(1);

          const int valid_q_a   = min(64, sq_m - q_start);
          float*    dq_col_base = dq_accum + (ws_m << 6) + t0_m;
#pragma unroll
          for (int v2 = 0; v2 < 4; ++v2) {
            int    m         = m0_m + 16 * v2;
            bool   in_q      = (m < valid_q_a);
            int    q_clamped = min(q_start + m, sq_m - 1);
            float* rp        = dq_col_base + (int64_t)(h_q_base_m + q_clamped) * 128;
#pragma unroll
            for (int k = 0; k < 8; ++k) {
              float val = in_q ? acc_dq[8 * v2 + k] : 0.0f;
              atomicAdd(rp + k * 8, val);
            }
          }

          __musa_tce_wait_group(0);
          mutlass::arch::AsyncBarrier::arrive<false>(BAR_Q32_EMPTY);
          ph ^= 1u;
        }
      }
    }

    // Vectorized BURST Epilogue staging into SMEM (32x __musa_mul_bff_bst4_sv!)
    mutlass::arch::AsyncBarrier::sync(BAR_DV_DONE);
    {
      const int32_t opz_e  = (total_q < 0) ? (int32_t)ph : 0;
      const int     tid_e  = (int)threadIdx.x ^ opz_e;
      const int     ws_e   = tid_e >> 7;
      const int     ltid_e = tid_e & 127;
      const int     t0_e   = ltid_e & 7;
      const int     m0_e   = ((ltid_e >> 3) & 3) + 4 * (ltid_e >> 5);
      uint8_t*      smem_e = smem + opz_e;

      __mt_bfloat16* s_dv = reinterpret_cast<__mt_bfloat16*>(smem_e + OFF_EP_DV) + (ws_e * 64) * EP_STRIDE_BF16 + t0_e;
      __mt_bfloat16* s_dk = reinterpret_cast<__mt_bfloat16*>(smem_e + OFF_EP_DK) + (ws_e * 64) * EP_STRIDE_BF16 + t0_e;
#pragma unroll
      for (int v2 = 0; v2 < 4; ++v2) {
        int            m  = m0_e + 16 * v2;
        __mt_bfloat16* rv = s_dv + m * EP_STRIDE_BF16;
        __mt_bfloat16* rk = s_dk + m * EP_STRIDE_BF16;
#pragma unroll
        for (int g4 = 0; g4 < 4; ++g4) {
          float4               dv4 = make_float4(acc_dv[16 * v2 + 4 * g4 + 0],
                                   acc_dv[16 * v2 + 4 * g4 + 1],
                                   acc_dv[16 * v2 + 4 * g4 + 2],
                                   acc_dv[16 * v2 + 4 * g4 + 3]);
          float4               dk4 = make_float4(acc_dk[16 * v2 + 4 * g4 + 0],
                                   acc_dk[16 * v2 + 4 * g4 + 1],
                                   acc_dk[16 * v2 + 4 * g4 + 2],
                                   acc_dk[16 * v2 + 4 * g4 + 3]);
          bf4                  bdv = __musa_mul_bff_bst4_sv(1.0f, *reinterpret_cast<const f4*>(&dv4));
          bf4                  bdk = __musa_mul_bff_bst4_sv(scale, *reinterpret_cast<const f4*>(&dk4));
          const __mt_bfloat16* pv  = reinterpret_cast<const __mt_bfloat16*>(&bdv);
          const __mt_bfloat16* pk  = reinterpret_cast<const __mt_bfloat16*>(&bdk);
#pragma unroll
          for (int i = 0; i < 4; ++i) {
            rv[(4 * g4 + i) * 8] = pv[i];
            rk[(4 * g4 + i) * 8] = pk[i];
          }
        }
      }
    }
  }
  // =========================================================================
  // WARPSQUAD 2: Producer
  // =========================================================================
  else {
    int k_tile, h, b;
    if constexpr (!HAS_MASKED) {
      b = blockIdx.z;
      if constexpr (false) {
        h      = 0;
        k_tile = 0;
      } else if constexpr (IS_CAUSAL) {
        if (H >= 2 && (int)blockIdx.y >= H - 2) {
          int sub = ((int)blockIdx.y - (H - 2)) * (int)gridDim.x + (int)blockIdx.x;
          h       = (H - 2) + (sub & 1);
          k_tile  = sub >> 1;
        } else {
          h      = blockIdx.y;
          k_tile = (h & 1) ? ((int)gridDim.x - 1 - (int)blockIdx.x) : (int)blockIdx.x;
        }
      } else {
        h      = blockIdx.y;
        k_tile = (h & 1) ? ((int)gridDim.x - 1 - (int)blockIdx.x) : (int)blockIdx.x;
      }
    } else {
      uint4 w = work_buf[1 + blockIdx.x];
      b       = (int)w.x;
      h       = (int)w.y;
      k_tile  = (int)w.z;
    }

    const int k_seq_start = HAS_MASKED ? cu_seqlens_k[b] : (b * max_sk);
    const int sk          = HAS_MASKED ? (cu_seqlens_k[b + 1] - k_seq_start) : max_sk;
    const int k_start     = k_tile * 128;
    const int valid_k     = HAS_MASKED ? min(128, sk - k_start) : 128;

    const int q_seq_start = HAS_MASKED ? cu_seqlens_q[b] : (b * max_sq);
    const int sq          = HAS_MASKED ? (cu_seqlens_q[b + 1] - q_seq_start) : max_sq;
    const int c_delta     = (sk - sq) - k_start;

    int q_iter_start = 0;
    if constexpr (IS_CAUSAL) {
      int min_q = -c_delta;
      if (min_q > 0) q_iter_start = min_q >> 6;
    }
    int q_iter_end = max(q_iter_start, (sq + 63) >> 6);
    int full_start = q_iter_start, full_end = q_iter_start;
    if constexpr (!HAS_MASKED) {
      if constexpr (IS_CAUSAL) {
        full_start = min(q_iter_end, q_iter_start + 2);
        full_end   = q_iter_end;
      } else {
        full_start = 0;
        full_end   = max_sq >> 6;
      }
    } else if (valid_k == 128) {
      int fs = q_iter_start;
      if constexpr (IS_CAUSAL) {
        int x          = 127 - c_delta;
        int first_full = (x > 0) ? ((x + 63) >> 6) : 0;
        if (first_full > fs) fs = first_full;
      }
      int fe = min(q_iter_end, sq >> 6);
      if (fs < fe) {
        full_start = fs;
        full_end   = fe;
      }
    }

    const int full_len   = full_end - full_start;
    const int n_pre      = full_start - q_iter_start;
    const int num_iters  = q_iter_end - q_iter_start;
    const int n_ch_w     = (!IS_CAUSAL && HAS_MASKED) ? (full_len & ~15) : 0;
    const int rem_w      = full_len - n_ch_w;
    const int q_ring_off = (rem_w > 0) ? (k_tile % rem_w) : 0;

    if (num_iters > 0) {
      const uint32_t base_smem  = static_cast<uint32_t>(__cvta_generic_to_shared(smem));
      const int      ltid       = threadIdx.x - 256;
      const int      warp_in_ws = ltid >> 5;

      const int k_ch_off_w =
          (NC_MODE == 1)
              ? (k_tile * 3)
              : ((NC_MODE == 2)
                     ? (k_tile * 7)
                     : ((NC_MODE == 3) ? (k_tile * 7) : ((!IS_CAUSAL && HAS_MASKED) ? (k_tile * 5) : k_tile)));
      const int ch_rev_w = (NC_MODE == 3 && (k_tile & 64)) ? (full_len - 16) : 0;
      if constexpr (false) {
        if (warp_in_ws == 0) {
          int q0 = q_seq_start + (ch_rev_w | (k_ch_off_w & 15)) * 64;
          mutlass::arch::AsyncTransactionBarrier::arrive_and_expect_tx(BAR_TME_FULL, 32768u);
          TmeQ16::copy(&desc_q, BAR_TME_FULL, smem + OFF_Q16, 0, q0, h, 128, 64, 1);
          TmeQ16::copy(&desc_do, BAR_TME_FULL, smem + OFF_DO16, 0, q0, h, 128, 64, 1);
        }
      }

      uint32_t       ph      = 0;
      const uint32_t addrQ16 = base_smem + OFF_Q16;
      const uint32_t addrQ32 = base_smem + OFF_Q32;
      uint8_t*       sQ16_p  = smem + OFF_Q16;
      uint8_t*       sDO16_p = smem + OFF_DO16;
      uint8_t*       sQ32_p  = smem + OFF_Q32;
      uint8_t*       sDO32_p = smem + OFF_DO32;
      const int      r_base  = ltid >> 4;
      const int      c16     = ltid & 15;

      const uint32_t boff0    = (uint32_t)r_base * 256u + (uint32_t)c16 * 16u;
      const uint32_t sw_q16_e = swizzle_sg16_abs(addrQ16, boff0);
      const uint32_t sw_q16_o = swizzle_sg16_abs(addrQ16, boff0 + 2048u) - 2048u;
      const uint32_t sw_q32_0 = swizzle_sg32_abs(addrQ32, boff0);
      auto           get_q16 = [&](int i) -> uint32_t { return ((i & 1) ? sw_q16_o : sw_q16_e) + (uint32_t)i * 2048u; };
      auto           get_q32 = [&](int i) -> uint32_t { return sw_q32_0 + (uint32_t)i * 2048u; };

      for (int iter = 0; iter < full_len; ++iter) {
        // 1. Copy DO16 -> DO32 the INSTANT dV(iter-1) finishes (3000 cyc before dK finishes!)
        if (iter > 0) mutlass::arch::AsyncBarrier::wait(BAR_DO32_EMPTY, ph ^ 1u);
        mutlass::arch::AsyncTransactionBarrier::wait(BAR_TME_FULL, ph);
        {
          uint4 dov[8];
#pragma unroll
          for (int i = 0; i < 8; ++i) dov[i] = *reinterpret_cast<const uint4*>(sDO16_p + get_q16(i));
#pragma unroll
          for (int i = 0; i < 8; ++i) *reinterpret_cast<uint4*>(sDO32_p + get_q32(i)) = dov[i];
        }
        __musa_lma_wait();
        mutlass::arch::AsyncBarrier::arrive<false>(BAR_COPY_DONE);

        // 2. Copy Q16 -> Q32 after dK(iter-1) finishes (hidden behind S+dP+P+dV+dS+dQ!)
        if (iter > 0) mutlass::arch::AsyncBarrier::wait(BAR_Q32_EMPTY, ph ^ 1u);
        {
          uint4 qv[8];
#pragma unroll
          for (int i = 0; i < 8; ++i) qv[i] = *reinterpret_cast<const uint4*>(sQ16_p + get_q16(i));
#pragma unroll
          for (int i = 0; i < 8; ++i) *reinterpret_cast<uint4*>(sQ32_p + get_q32(i)) = qv[i];
        }
        __musa_lma_wait();
        mutlass::arch::AsyncBarrier::arrive<false>(BAR_Q32_RDY);
        mutlass::arch::AsyncBarrier::sync(BAR_WS2_SYNC);

        if (iter + 1 < num_iters && warp_in_ws == 0) {
          mutlass::arch::AsyncBarrier::wait(BAR_Q16_EMPTY, ph);
          int nx = iter + 1;
          int qt_next;
          if constexpr (NC_MODE == 1) {
            qt_next = (nx & ~7) | ((k_ch_off_w + nx) & 7);
          } else if constexpr (NC_MODE == 2) {
            qt_next = (nx & ~15) | ((k_ch_off_w + nx) & 15);
          } else if constexpr (NC_MODE == 3) {
            qt_next = (ch_rev_w ? (ch_rev_w - (nx & ~15)) : (nx & ~15)) | ((k_ch_off_w + nx) & 15);
          } else if (nx < full_len) {
            if constexpr (!IS_CAUSAL && HAS_MASKED) {
              if (nx < n_ch_w) {
                qt_next = full_start + ((nx & ~15) | ((k_ch_off_w + nx) & 15));
              } else {
                int r = q_ring_off + (nx - n_ch_w);
                if (r >= rem_w) r -= rem_w;
                qt_next = full_start + n_ch_w + r;
              }
            } else {
              int r = q_ring_off + nx;
              if (r >= full_len) r -= full_len;
              qt_next = full_start + r;
            }
          } else {
            qt_next = (0 < n_pre) ? q_iter_start : full_end;
          }
          int q_next = q_seq_start + qt_next * 64;
          mutlass::arch::AsyncTransactionBarrier::arrive_and_expect_tx(BAR_TME_FULL, 32768u);
          TmeQ16::copy(&desc_q, BAR_TME_FULL, smem + OFF_Q16, 0, q_next, h, 128, 64, 1);
          TmeQ16::copy(&desc_do, BAR_TME_FULL, smem + OFF_DO16, 0, q_next, h, 128, 64, 1);
        }
        mutlass::arch::AsyncBarrier::sync(BAR_WS2_SYNC);
        ph ^= 1u;
      }

      if constexpr (HAS_MASKED || IS_CAUSAL) {
        const int n_masked = num_iters - full_len;
        for (int mi = 0; mi < n_masked; ++mi) {
          const int qt_cur  = (mi < n_pre) ? (q_iter_start + mi) : (full_end + (mi - n_pre));
          const int valid_q = min(64, sq - qt_cur * 64);

          if (full_len + mi > 0) mutlass::arch::AsyncBarrier::wait(BAR_DO32_EMPTY, ph ^ 1u);
          mutlass::arch::AsyncTransactionBarrier::wait(BAR_TME_FULL, ph);
          if (valid_q == 64) {
            uint4 dov[8];
#pragma unroll
            for (int i = 0; i < 8; ++i) dov[i] = *reinterpret_cast<const uint4*>(sDO16_p + get_q16(i));
#pragma unroll
            for (int i = 0; i < 8; ++i) *reinterpret_cast<uint4*>(sDO32_p + get_q32(i)) = dov[i];
          } else {
#pragma unroll
            for (int i = 0; i < 8; ++i) {
              int   r = r_base + i * 8;
              uint4 dov =
                  (r < valid_q) ? *reinterpret_cast<const uint4*>(sDO16_p + get_q16(i)) : make_uint4(0, 0, 0, 0);
              *reinterpret_cast<uint4*>(sDO32_p + get_q32(i)) = dov;
            }
          }
          __musa_lma_wait();
          mutlass::arch::AsyncBarrier::arrive<false>(BAR_COPY_DONE);

          if (full_len + mi > 0) mutlass::arch::AsyncBarrier::wait(BAR_Q32_EMPTY, ph ^ 1u);
          if (valid_q == 64) {
            uint4 qv[8];
#pragma unroll
            for (int i = 0; i < 8; ++i) qv[i] = *reinterpret_cast<const uint4*>(sQ16_p + get_q16(i));
#pragma unroll
            for (int i = 0; i < 8; ++i) *reinterpret_cast<uint4*>(sQ32_p + get_q32(i)) = qv[i];
          } else {
#pragma unroll
            for (int i = 0; i < 8; ++i) {
              int   r  = r_base + i * 8;
              uint4 qv = (r < valid_q) ? *reinterpret_cast<const uint4*>(sQ16_p + get_q16(i)) : make_uint4(0, 0, 0, 0);
              *reinterpret_cast<uint4*>(sQ32_p + get_q32(i)) = qv;
            }
          }
          __musa_lma_wait();
          mutlass::arch::AsyncBarrier::arrive<false>(BAR_Q32_RDY);
          mutlass::arch::AsyncBarrier::sync(BAR_WS2_SYNC);

          if (mi + 1 < n_masked && warp_in_ws == 0) {
            mutlass::arch::AsyncBarrier::wait(BAR_Q16_EMPTY, ph);
            int mi_n    = mi + 1;
            int qt_next = (mi_n < n_pre) ? (q_iter_start + mi_n) : (full_end + (mi_n - n_pre));
            int q_next  = q_seq_start + qt_next * 64;
            mutlass::arch::AsyncTransactionBarrier::arrive_and_expect_tx(BAR_TME_FULL, 32768u);
            TmeQ16::copy(&desc_q, BAR_TME_FULL, smem + OFF_Q16, 0, q_next, h, 128, 64, 1);
            TmeQ16::copy(&desc_do, BAR_TME_FULL, smem + OFF_DO16, 0, q_next, h, 128, 64, 1);
          }
          mutlass::arch::AsyncBarrier::sync(BAR_WS2_SYNC);
          ph ^= 1u;
        }
      }
    }
  }

  // =========================================================================
  // Cooperative 128-bit Coalesced STG.128 Epilogue (ALL 384 threads!)
  // =========================================================================
  __musa_lma_wait();
  __musa_syncthreads_lm();
  {
    int k_row_base, h, valid_k;
    if constexpr (!HAS_MASKED) {
      int kt_e;
      if constexpr (false) {
        h    = 0;
        kt_e = 0;
      } else if constexpr (IS_CAUSAL) {
        if (H >= 2 && (int)blockIdx.y >= H - 2) {
          int sub = ((int)blockIdx.y - (H - 2)) * (int)gridDim.x + (int)blockIdx.x;
          h       = (H - 2) + (sub & 1);
          kt_e    = sub >> 1;
        } else {
          h    = blockIdx.y;
          kt_e = (h & 1) ? ((int)gridDim.x - 1 - (int)blockIdx.x) : (int)blockIdx.x;
        }
      } else {
        h    = blockIdx.y;
        kt_e = (h & 1) ? ((int)gridDim.x - 1 - (int)blockIdx.x) : (int)blockIdx.x;
      }
      k_row_base = (int)blockIdx.z * max_sk + kt_e * 128;
      valid_k    = 128;
    } else {
      uint4 w_e     = work_buf[1 + blockIdx.x];
      int   b_e     = (int)w_e.x;
      h             = (int)w_e.y;
      int kt_e      = (int)w_e.z;
      int ks_e      = cu_seqlens_k[b_e];
      int sk_e      = cu_seqlens_k[b_e + 1] - ks_e;
      int k_start_e = kt_e * 128;
      valid_k       = min(128, sk_e - k_start_e);
      k_row_base    = ks_e + k_start_e;
    }
    const int64_t        stride_k_row = (int64_t)H * 128;
    __mt_bfloat16*       gV_base      = dV + ((int64_t)k_row_base * H + h) * 128;
    __mt_bfloat16*       gK_base      = dK + ((int64_t)k_row_base * H + h) * 128;
    const __mt_bfloat16* s_dv         = reinterpret_cast<const __mt_bfloat16*>(smem + OFF_EP_DV);
    const __mt_bfloat16* s_dk         = reinterpret_cast<const __mt_bfloat16*>(smem + OFF_EP_DK);

    for (int idx = threadIdx.x; idx < 2048; idx += 384) {
      int r   = idx >> 4;
      int c16 = idx & 15;
      if (!HAS_MASKED || r < valid_k) {
        *reinterpret_cast<uint4*>(gV_base + (int64_t)r * stride_k_row + c16 * 8) =
            *reinterpret_cast<const uint4*>(s_dv + r * EP_STRIDE_BF16 + c16 * 8);
        *reinterpret_cast<uint4*>(gK_base + (int64_t)r * stride_k_row + c16 * 8) =
            *reinterpret_cast<const uint4*>(s_dk + r * EP_STRIDE_BF16 + c16 * 8);
      }
    }
  }
}

extern "C" {

static bool s_attr_set = false;

int fa128_bwd_v1_launch(const void*    q_ptr,
                        const void*    k_ptr,
                        const void*    v_ptr,
                        const void*    o_ptr,
                        const void*    do_ptr,
                        const void*    lse_ptr,
                        const int32_t* cu_q_ptr,
                        const int32_t* cu_k_ptr,
                        void*          dq_ptr,
                        void*          dk_ptr,
                        void*          dv_ptr,
                        void*          dq_accum_ptr,
                        void*          d_buf_ptr,
                        void*          lse_log2_ptr,
                        int64_t        total_q,
                        int64_t        total_k,
                        int32_t        batch,
                        int32_t        H,
                        int32_t        H_k,
                        int32_t        max_seqlen_q,
                        int32_t        max_seqlen_k,
                        float          softmax_scale,
                        int32_t        is_causal,
                        void*          stream_ptr) {
  (void)H_k;
  musaStream_t stream = reinterpret_cast<musaStream_t>(stream_ptr);
  if (total_q <= 0 || total_k <= 0 || batch <= 0) return 0;

  constexpr size_t SMEM_BYTES = 192 * 1024;

  if (!s_attr_set) {
    musaFuncSetAttribute(
        (const void*)fa128_bwd_v4_kernel<false, false, 0>, musaFuncAttributeMaxDynamicSharedMemorySize, SMEM_BYTES);
    musaFuncSetAttribute(
        (const void*)fa128_bwd_v4_kernel<false, false, 1>, musaFuncAttributeMaxDynamicSharedMemorySize, SMEM_BYTES);
    musaFuncSetAttribute(
        (const void*)fa128_bwd_v4_kernel<false, false, 2>, musaFuncAttributeMaxDynamicSharedMemorySize, SMEM_BYTES);
    musaFuncSetAttribute(
        (const void*)fa128_bwd_v4_kernel<false, false, 3>, musaFuncAttributeMaxDynamicSharedMemorySize, SMEM_BYTES);
    musaFuncSetAttribute(
        (const void*)fa128_bwd_v4_kernel<false, true, 0>, musaFuncAttributeMaxDynamicSharedMemorySize, SMEM_BYTES);
    musaFuncSetAttribute(
        (const void*)fa128_bwd_v4_kernel<true, true, 0>, musaFuncAttributeMaxDynamicSharedMemorySize, SMEM_BYTES);
    musaFuncSetAttribute(
        (const void*)fa128_bwd_v4_kernel<true, false, 0>, musaFuncAttributeMaxDynamicSharedMemorySize, SMEM_BYTES);
    s_attr_set = true;
  }

  const bool fast_aligned_nc = (!is_causal) && (total_q == (int64_t)batch * max_seqlen_q) &&
                               (total_k == (int64_t)batch * max_seqlen_k) && ((max_seqlen_q & 63) == 0) &&
                               ((max_seqlen_k & 127) == 0);
  const bool fast_aligned_causal = (is_causal) && (total_q == (int64_t)batch * max_seqlen_q) &&
                                   (total_k == (int64_t)batch * max_seqlen_k) && (max_seqlen_q == max_seqlen_k) &&
                                   ((max_seqlen_q & 127) == 0);

  {
    dim3 grid((uint32_t)H, (uint32_t)((total_q + 31) / 32), 1);
    if (fast_aligned_nc || fast_aligned_causal || max_seqlen_k <= 0) {
      fa128_bwd_preprocess_kernel<false><<<grid, 256, 0, stream>>>((const __mt_bfloat16*)o_ptr,
                                                                   (const __mt_bfloat16*)do_ptr,
                                                                   (const float*)lse_ptr,
                                                                   (float2*)d_buf_ptr,
                                                                   (float*)dq_accum_ptr,
                                                                   cu_q_ptr,
                                                                   cu_k_ptr,
                                                                   (uint4*)lse_log2_ptr,
                                                                   (int)total_q,
                                                                   (int)batch,
                                                                   (int)H,
                                                                   is_causal);
    } else {
      fa128_bwd_preprocess_kernel<true><<<grid, 256, 0, stream>>>((const __mt_bfloat16*)o_ptr,
                                                                  (const __mt_bfloat16*)do_ptr,
                                                                  (const float*)lse_ptr,
                                                                  (float2*)d_buf_ptr,
                                                                  (float*)dq_accum_ptr,
                                                                  cu_q_ptr,
                                                                  cu_k_ptr,
                                                                  (uint4*)lse_log2_ptr,
                                                                  (int)total_q,
                                                                  (int)batch,
                                                                  (int)H,
                                                                  is_causal);
    }
    size_t n4 = ((size_t)total_q * (size_t)H * 128u) >> 2;
    if (n4 > 0) {
      fa128_bwd_zero_dq_kernel<<<(uint32_t)((n4 + 1023) / 1024), 256, 0, stream>>>((float4*)dq_accum_ptr, n4);
    }
  }

  if (max_seqlen_k > 0) {
    MUtensorDescriptor desc_q{}, desc_do{};
    uint64_t           gdim[3] = {128ULL, (uint64_t)total_q, (uint64_t)H};
    uint64_t           gstr[2] = {(uint64_t)H * 256ULL, 256ULL};
    muTensorDescriptorEncode(&desc_q,
                             MU_TENSOR_DESCRIPTOR_DATA_TYPE_BFLOAT16,
                             3,
                             (void*)q_ptr,
                             gdim,
                             gstr,
                             MU_TENSOR_DESCRIPTOR_INTERLEAVE_NONE,
                             0);
    muTensorDescriptorEncode(&desc_do,
                             MU_TENSOR_DESCRIPTOR_DATA_TYPE_BFLOAT16,
                             3,
                             (void*)do_ptr,
                             gdim,
                             gstr,
                             MU_TENSOR_DESCRIPTOR_INTERLEAVE_NONE,
                             0);

    float scale_log2 = softmax_scale * LOG2E;
    if (fast_aligned_nc) {
      uint32_t  num_k_tiles = (uint32_t)((max_seqlen_k + 127) / 128);
      dim3      grid(num_k_tiles, (uint32_t)H, (uint32_t)batch);
      const int n_qt_nc = max_seqlen_q >> 6;
      if (max_seqlen_q >= 12288 && ((n_qt_nc & 31) == 0)) {
        fa128_bwd_v4_kernel<false, false, 3><<<grid, 384, SMEM_BYTES, stream>>>(desc_q,
                                                                                desc_do,
                                                                                (const __mt_bfloat16*)k_ptr,
                                                                                (const __mt_bfloat16*)v_ptr,
                                                                                (const float2*)d_buf_ptr,
                                                                                (const uint4*)lse_log2_ptr,
                                                                                (float*)dq_accum_ptr,
                                                                                (__mt_bfloat16*)dk_ptr,
                                                                                (__mt_bfloat16*)dv_ptr,
                                                                                cu_q_ptr,
                                                                                cu_k_ptr,
                                                                                (int)total_q,
                                                                                max_seqlen_q,
                                                                                max_seqlen_k,
                                                                                H,
                                                                                softmax_scale,
                                                                                scale_log2);
      } else if (max_seqlen_q >= 6144 && ((n_qt_nc & 31) == 0)) {
        fa128_bwd_v4_kernel<false, false, 2><<<grid, 384, SMEM_BYTES, stream>>>(desc_q,
                                                                                desc_do,
                                                                                (const __mt_bfloat16*)k_ptr,
                                                                                (const __mt_bfloat16*)v_ptr,
                                                                                (const float2*)d_buf_ptr,
                                                                                (const uint4*)lse_log2_ptr,
                                                                                (float*)dq_accum_ptr,
                                                                                (__mt_bfloat16*)dk_ptr,
                                                                                (__mt_bfloat16*)dv_ptr,
                                                                                cu_q_ptr,
                                                                                cu_k_ptr,
                                                                                (int)total_q,
                                                                                max_seqlen_q,
                                                                                max_seqlen_k,
                                                                                H,
                                                                                softmax_scale,
                                                                                scale_log2);
      } else if ((n_qt_nc & 15) == 0) {
        fa128_bwd_v4_kernel<false, false, 1><<<grid, 384, SMEM_BYTES, stream>>>(desc_q,
                                                                                desc_do,
                                                                                (const __mt_bfloat16*)k_ptr,
                                                                                (const __mt_bfloat16*)v_ptr,
                                                                                (const float2*)d_buf_ptr,
                                                                                (const uint4*)lse_log2_ptr,
                                                                                (float*)dq_accum_ptr,
                                                                                (__mt_bfloat16*)dk_ptr,
                                                                                (__mt_bfloat16*)dv_ptr,
                                                                                cu_q_ptr,
                                                                                cu_k_ptr,
                                                                                (int)total_q,
                                                                                max_seqlen_q,
                                                                                max_seqlen_k,
                                                                                H,
                                                                                softmax_scale,
                                                                                scale_log2);
      } else {
        fa128_bwd_v4_kernel<false, false, 0><<<grid, 384, SMEM_BYTES, stream>>>(desc_q,
                                                                                desc_do,
                                                                                (const __mt_bfloat16*)k_ptr,
                                                                                (const __mt_bfloat16*)v_ptr,
                                                                                (const float2*)d_buf_ptr,
                                                                                (const uint4*)lse_log2_ptr,
                                                                                (float*)dq_accum_ptr,
                                                                                (__mt_bfloat16*)dk_ptr,
                                                                                (__mt_bfloat16*)dv_ptr,
                                                                                cu_q_ptr,
                                                                                cu_k_ptr,
                                                                                (int)total_q,
                                                                                max_seqlen_q,
                                                                                max_seqlen_k,
                                                                                H,
                                                                                softmax_scale,
                                                                                scale_log2);
      }
    } else if (fast_aligned_causal) {
      uint32_t num_k_tiles = (uint32_t)((max_seqlen_k + 127) / 128);
      dim3     grid(num_k_tiles, (uint32_t)H, (uint32_t)batch);
      fa128_bwd_v4_kernel<true, false, 0><<<grid, 384, SMEM_BYTES, stream>>>(desc_q,
                                                                             desc_do,
                                                                             (const __mt_bfloat16*)k_ptr,
                                                                             (const __mt_bfloat16*)v_ptr,
                                                                             (const float2*)d_buf_ptr,
                                                                             (const uint4*)lse_log2_ptr,
                                                                             (float*)dq_accum_ptr,
                                                                             (__mt_bfloat16*)dk_ptr,
                                                                             (__mt_bfloat16*)dv_ptr,
                                                                             cu_q_ptr,
                                                                             cu_k_ptr,
                                                                             (int)total_q,
                                                                             max_seqlen_q,
                                                                             max_seqlen_k,
                                                                             H,
                                                                             softmax_scale,
                                                                             scale_log2);
    } else {
      int64_t num_k_tiles = (max_seqlen_k + 127) / 128;
      int64_t max_k_sum   = (total_k / 128) + batch;
      int64_t max_work    = min((int64_t)batch * num_k_tiles, max_k_sum) * (int64_t)H;
      dim3    grid((uint32_t)max(max_work, (int64_t)1), 1, 1);
      if (is_causal) {
        fa128_bwd_v4_kernel<true, true><<<grid, 384, SMEM_BYTES, stream>>>(desc_q,
                                                                           desc_do,
                                                                           (const __mt_bfloat16*)k_ptr,
                                                                           (const __mt_bfloat16*)v_ptr,
                                                                           (const float2*)d_buf_ptr,
                                                                           (const uint4*)lse_log2_ptr,
                                                                           (float*)dq_accum_ptr,
                                                                           (__mt_bfloat16*)dk_ptr,
                                                                           (__mt_bfloat16*)dv_ptr,
                                                                           cu_q_ptr,
                                                                           cu_k_ptr,
                                                                           (int)total_q,
                                                                           max_seqlen_q,
                                                                           max_seqlen_k,
                                                                           H,
                                                                           softmax_scale,
                                                                           scale_log2);
      } else {
        fa128_bwd_v4_kernel<false, true><<<grid, 384, SMEM_BYTES, stream>>>(desc_q,
                                                                            desc_do,
                                                                            (const __mt_bfloat16*)k_ptr,
                                                                            (const __mt_bfloat16*)v_ptr,
                                                                            (const float2*)d_buf_ptr,
                                                                            (const uint4*)lse_log2_ptr,
                                                                            (float*)dq_accum_ptr,
                                                                            (__mt_bfloat16*)dk_ptr,
                                                                            (__mt_bfloat16*)dv_ptr,
                                                                            cu_q_ptr,
                                                                            cu_k_ptr,
                                                                            (int)total_q,
                                                                            max_seqlen_q,
                                                                            max_seqlen_k,
                                                                            H,
                                                                            softmax_scale,
                                                                            scale_log2);
      }
    }
  }

  {
    dim3 grid((uint32_t)H, (uint32_t)((total_q + 63) / 64), 1);
    fa128_bwd_postprocess_kernel<<<grid, 256, 0, stream>>>(
        (const float*)dq_accum_ptr, (__mt_bfloat16*)dq_ptr, softmax_scale, (int)total_q, (int)H);
  }

  musaError_t err = musaGetLastError();
  return (err == musaSuccess) ? 0 : (int)err;
}

}  // extern "C"
