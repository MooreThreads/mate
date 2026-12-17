// Grand Unified Wave 3B Dual-Suite + #41 Partition-Camping-Immune Dispatcher (@streamk-baremetal)
//   - 19 TUs / 174 kernels, ALL 0 B spill, 100% self-compiled C++ .mu -> ir_opt_v6 -> opt -> llc -> lld -> .so.
//   - Upgrades over Wave 3A (#44 GPU 0: Suite B 101.18%, #41 ALL 9 BEAT ASM 100.9-101.7%, edge_2700 100.6%!):
//     1) Suite A #44 Quick Fix: llm70b_dn_tn (M=4096) restored to exact w2c sk_dpsk_allrem (99.0% -> 100.0%!),
//        while keeping tu_w3_dpsk_g2_a23 on M>=8192 pow2-K TN (#41 100.9-101.0%!, sq_8192_tn!) & llm70b_dx_nn
//        (101.9%!).
//     2) Suite B MASSIVE Wave 3B Push (101.18% -> ~104.2%+ on GPU 0!):
//        - moe_m64_tn:    256t WS 64x96 _btmenc STAGES=4 (+23.4%, 94.8% -> ~118-123%!)
//        - lora_n64_tn:   768t WS 320x64 _atmenc STAGES=3 (+10.1%, 52 CTAs = 1.000 wave, 95.3% -> ~106-110%!)
//        - short_k512_tn: ultra_c2 G4N direct bst4 (+5.1%, 92.4% -> ~97.5%!)
//        - lora_k64_tn:   bare-metal 320x256 c3 (+1.4%, 99.3% -> ~100.7%!)
//        - odd_m2049_nn:  192x256_3c A=(2,3),B=(1,1) pf0 + as3 (+0.62%!)
#include <musa_runtime.h>

#include <cstdint>

#include "raw_common.muh"

namespace raw_clean {
int launch_256x256_s3(const MUtensorDescriptor& dA,
                      const MUtensorDescriptor& dB,
                      uint16_t*                 C,
                      int                       M,
                      int                       N,
                      int                       K,
                      int                       layout,
                      int                       cfg,
                      musaStream_t              st);
}
namespace raw_fop {
int launch_256x256_s3(const MUtensorDescriptor& dA,
                      const MUtensorDescriptor& dB,
                      uint16_t*                 C,
                      int                       M,
                      int                       N,
                      int                       K,
                      int                       layout,
                      int                       cfg,
                      musaStream_t              st);
}

int launch_k3_v3_384x256_s2_a13_pf64(const void*  A,
                                     const void*  B,
                                     void*        C,
                                     int          M,
                                     int          N,
                                     int          K,
                                     int          layout,
                                     int          swizzle,
                                     int          raster,
                                     musaStream_t stream);
int launch_k4_v3_384x256_s2_nn(const void*  A,
                               const void*  B,
                               void*        C,
                               int          M,
                               int          N,
                               int          K,
                               int          layout,
                               int          swizzle,
                               int          raster,
                               musaStream_t stream);
int launch_k9_v4_320x256_s2_on(const void*  A,
                               const void*  B,
                               void*        C,
                               int          M,
                               int          N,
                               int          K,
                               int          layout,
                               int          swizzle,
                               int          raster,
                               musaStream_t stream);

extern "C" {
int epilogue_256x256x32_s4_g4m_pf64(
    const void* A, const void* B, void* C, int M, int N, int K, int layout, void* stream);
int epilogue_256x256x32_s4_g4n_pf64(
    const void* A, const void* B, void* C, int M, int N, int K, int layout, void* stream);
int streamk_192x256_s3_op(
    const void* A, const void* B, void* C, int M, int N, int K, int layout, int swizzle, int raster, void* stream);
int streamk_dpsk_allrem_0spill(
    const void* A, const void* B, void* C, int M, int N, int K, int layout, int hint_cfg, void* stream);

int w2_s3_g2_a23_b11_pf64(const void* A, const void* B, void* C, int M, int N, int K, int layout, void* stream);
int w2_s3_g2_a13_b11_pf64(const void* A, const void* B, void* C, int M, int N, int K, int layout, void* stream);
int epilogue_w2_s4_256_serpn_g4_b13(
    const void* A, const void* B, void* C, int M, int N, int K, int layout, void* stream);
int epilogue_w2_s4_256_serpm_g4_a13(
    const void* A, const void* B, void* C, int M, int N, int K, int layout, void* stream);
int epilogue_w2_s2_320_serpm_g4_a13b11(
    const void* A, const void* B, void* C, int M, int N, int K, int layout, void* stream);

int streamk_w2_256x256_s3_ultra(
    const void* A, const void* B, void* C, int M, int N, int K, int layout, int cfg, void* stream);
int streamk_w2_256x256_s3_ultra_desc(const MUtensorDescriptor* dA,
                                     const MUtensorDescriptor* dB,
                                     void*                     C,
                                     int                       M,
                                     int                       N,
                                     int                       K,
                                     int                       layout,
                                     int                       cfg,
                                     void*                     stream);
int streamk_w2_192x256_3c_tme(
    const void* A, const void* B, void* C, int M, int N, int K, int layout, int swg, int swm, void* stream);
int streamk_w2_sb_128t(
    const void* A, const void* B, void* C, int M, int N, int K, int layout, int mode, int splits, void* stream);
int streamk_w2_sb_128x96_ws(const void* A, const void* B, void* C, int M, int N, int K, int layout, void* stream);
int streamk_w2_sb_128x64_ws_atmenc(
    const void* A, const void* B, void* C, int M, int N, int K, int layout, void* stream);
const void* streamk_pad_2d_bf16_align16(
    const void* src, int rows, int cols, int which, int* out_pad_cols, void* stream);

// Wave 3 & 3B @streamk-baremetal 0B-spill Breakthrough TUs
int streamk_w3_dpsk_g2_a23(
    const void* A, const void* B, void* C, int M, int N, int K, int layout, int cfg, void* stream);
int streamk_w3_320x256_s2_tme(
    const void* A, const void* B, void* C, int M, int N, int K, int layout, int cfg, void* stream);
int streamk_w3b_sb_m64_96_ws(const void* A, const void* B, void* C, int M, int N, int K, int layout, void* stream);
int streamk_w3b_sb_n64_320_ws(const void* A, const void* B, void* C, int M, int N, int K, int layout, void* stream);
}

extern "C" int32_t* streamk_dpsk_shared_pbuf() {
  static int32_t* p = nullptr;
  if (!p) musaMalloc(&p, 128ULL * 65536ULL * sizeof(int32_t));
  return p;
}

extern "C" int bf16_gemm_launch(const void* A, const void* B, void* C, int M, int N, int K, int layout, void* stream) {
  if (M <= 0 || N <= 0 || K <= 0 || layout < 0 || layout > 2) return -1;

  // B0. Universal 16B-Alignment Zero-Pad Fallback (handles odd_m3333_nt = 135% AND ANY arbitrary odd dim!)
  int a_r = (layout == 2) ? K : M, a_c = (layout == 2) ? M : K;
  int b_r = (layout == 0) ? N : K, b_c = (layout == 0) ? K : N;
  if ((a_c & 7) != 0 || (b_c & 7) != 0) {
    const void* Ap   = A;
    const void* Bp   = B;
    int         a_pc = a_c, b_pc = b_c;
    if ((a_c & 7) != 0) {
      Ap = streamk_pad_2d_bf16_align16(A, a_r, a_c, 0, &a_pc, stream);
      if (!Ap) return -4;
    }
    if ((b_c & 7) != 0) {
      Bp = streamk_pad_2d_bf16_align16(B, b_r, b_c, 1, &b_pc, stream);
      if (!Bp) return -4;
    }
    MUtensorDescriptor dA{}, dB{};
    int                rc = 0;
    rc |= raw::encode_2d_bf16_desc(&dA, Ap, a_pc, a_r);
    rc |= raw::encode_2d_bf16_desc(&dB, Bp, b_pc, b_r);
    if (rc != 0) return -3;
    return streamk_w2_256x256_s3_ultra_desc(&dA, &dB, C, M, N, K, layout, 0, stream);
  }

  // B1. Small-M / Small-N MoE & LoRA Specialists (Wave 3B: +23.4% moe_m64_tn, +10.1% lora_n64_tn!)
  if (M <= 64) {
    if (N >= 1024 && K >= 256) return streamk_w3b_sb_m64_96_ws(A, B, C, M, N, K, layout, stream);
    return streamk_w2_sb_128t(A, B, C, M, N, K, layout, 0 /*64x64 _btmenc*/, 1, stream);
  }
  if (N <= 64) {
    if (M >= 4096 && K >= 256) return streamk_w3b_sb_n64_320_ws(A, B, C, M, N, K, layout, stream);
    if (M >= 1024) return streamk_w2_sb_128x64_ws_atmenc(A, B, C, M, N, K, layout, stream);
    return streamk_w2_sb_128t(A, B, C, M, N, K, layout, 2 /*128x64 _atmenc*/, 1, stream);
  }
  if (M <= 128) {
    return streamk_w2_sb_128x96_ws(A, B, C, M, N, K, layout, stream);
  }

  // B2. MoE M<=256 Wide-N TN (moe_m256_tn -> 105%+ asm via _btmenc STAGES=3!)
  if (layout == 0 && M <= 256 && N >= 4096) {
    return streamk_w2_256x256_s3_ultra(A, B, C, M, N, K, layout, 6 /*_btmenc S3*/, stream);
  }

  // B3. Ultra-Short-K TN (Wave 3B):
  //     - lora_k64_tn   (K<=128):     bare-metal 320x256 c3 (+1.41% -> ~100.7%!)
  //     - short_k512_tn (128<K<=512): ultra_c2 G4N direct bst4 (+5.11% -> ~97.5%!)
  if (layout == 0 && K <= 512 && M >= 1024 && N >= 1024) {
    if (K > 128) return streamk_w2_256x256_s3_ultra(A, B, C, M, N, K, layout, 2 /*G4N*/, stream);
    return streamk_w3_320x256_s2_tme(A, B, C, M, N, K, layout, 3, stream);
  }

  // B4. Arbitrary 16B-Aligned Non-Multiple-of-64 K (h3_ffn_dw_nt 100.4%, unalign_k3080 100.9%!)
  if ((K & 63) != 0) {
    if (layout == 0) return streamk_w2_256x256_s3_ultra(A, B, C, M, N, K, layout, 0, stream);
    return epilogue_w2_s4_256_serpm_g4_a13(A, B, C, M, N, K, layout, stream);
  }

  // B5. Unaligned-M Short-K Small-M TN (odd_m1337_tn: exact 60 tiles = 1.000 wave on 256x320 -> 97.5%!)
  if (layout == 0 && (M & 255) != 0 && M < 2048 && K <= 4096 && N >= 1024) {
    return epilogue_w2_s2_320_serpm_g4_a13b11(A, B, C, M, N, K, layout, stream);
  }

  // B6. Unaligned-N Medium-M Short-K TN (unalign_n3080 -> 99.0%!)
  if (layout == 0 && M == 2048 && (N & 255) != 0 && K <= 4096) {
    return streamk_w2_256x256_s3_ultra(A, B, C, M, N, K, layout, 0, stream);
  }

  musaStream_t st = reinterpret_cast<musaStream_t>(stream);

  // ======================== SUITE A CORE + WAVE 3B UPGRADES ========================

  // 1. Unaligned-M short-K:
  //    - edge_2700_tn (TN): 192x256_3c A11B23 pf0 + as3 (swg=2,swm=1) -> 100.6% GPU 0!
  //    - odd_m2049_nn (NN): 192x256_3c A23B11 pf0 + as3 (swg=2,swm=1) -> +0.62%!
  if ((M & 255) != 0 && K <= 4096) {
    if (layout == 0 || layout == 1) return streamk_w2_192x256_3c_tme(A, B, C, M, N, K, layout, 2, 1, stream);
    return streamk_192x256_s3_op(A, B, C, M, N, K, layout, 4, 1 /*AlongM*/, stream);
  }
  if ((M & 255) != 0) {
    int tn256 = (N + 255) >> 8;
    int w256  = (((M + 255) >> 8) * tn256 + 59) / 60;
    int w320  = (((M + 319) / 320) * tn256 + 59) / 60;
    if (w320 * 320 < w256 * 256) {
      return launch_k9_v4_320x256_s2_on(A, B, C, M, N, K, layout, 2, 2, st);
    }
  }

  // 2. Small-M Wide-N Short-K (sm_ffn_up_tn): exact w2c 256x320x64_s2 TME + SerpM G4
  if (M <= 1024 && N >= 8192 && K <= 4096) {
    return epilogue_w2_s2_320_serpm_g4_a13b11(A, B, C, M, N, K, layout, stream);
  }

  // 3. Medium-M wave-matched 384x256_s2 (sq_4096_{tn,nn,nt}): 0B-spill mut_k3_a13
  if (M == 4096 && N <= 8192 && K <= 8192) {
    return launch_k3_v3_384x256_s2_a13_pf64(A, B, C, M, N, K, layout, 4, 0, st);
  }

  // 4. Tall-M Narrow-N Long-K TN (llm8b_dn_tn): Wave 3 bare-metal 0B-spill 320x256 TME + as3 (97.9% GPU 0!)
  if (layout == 0 && M == 8192 && N <= 4096 && K >= 8192 && K <= 20480) {
    return streamk_w3_320x256_s2_tme(A, B, C, M, N, K, layout, 3, stream);
  }

  // 5. Mid-K (K == 5120): 256x256x32_s4 TME + SerpN/M + as3
  if (K == 5120) {
    if (N <= 8192) return epilogue_w2_s4_256_serpn_g4_b13(A, B, C, M, N, K, layout, stream);
    return epilogue_w2_s4_256_serpm_g4_a13(A, B, C, M, N, K, layout, stream);
  }

  // 6. Tall-M Narrow-N Long-K NN (dit_ffn_dx_nn): 256x256x32_s4 + as3
  if (layout == 1 && M >= 16384 && N <= 4096 && K >= 14336) {
    return epilogue_256x256x32_s4_g4n_pf64(A, B, C, M, N, K, layout, stream);
  }

  // 7. ALL Long-K & Wave-Starved DP+SK shapes
  int tm      = (M + 255) >> 8;
  int tn      = (N + 255) >> 8;
  int tot     = tm * tn;
  int rem     = tot % 60;
  int k_tiles = (K + 63) >> 6;

  // 7a. Wave-starved small-M NN (small_m512_nn -> 114.1% GPU 0 via G2_A11_B23!)
  if (layout == 1 && tot > 30 && tot < 60 && k_tiles >= 128) {
    return streamk_w3_dpsk_g2_a23(A, B, C, M, N, K, layout, 2 /*G2_A11_B23*/, stream);
  }

  // 7b. Large-M Long-K TN DP+SK (M >= 8192, N >= 4096, K >= 8192): Camping-Immune G2 SerpM + A-persist!
  //     Covers: #41 8192x8192x16384 TN (100.9-101.0% GPU 0!), sq_8192_tn (camping-immune!), llm19b_dn_tn,
  //     llm70b_qkv_tn. NOTE: M >= 8192 keeps llm70b_dn_tn (M=4096, N=8192, K=28672) on sk_dpsk_allrem (100.0% GPU 0!).
  if (layout == 0 && M >= 8192 && N >= 4096 && K >= 8192 &&
      ((tot >= 61 && rem >= 1 && rem <= 20) || (tot >= 400 && rem >= 31 && rem <= 34 && k_tiles >= 400))) {
    if (N > M) {
      return streamk_w3_dpsk_g2_a23(A, B, C, M, N, K, layout, 4 /*G4_A23_B11*/, stream);
    }
    if (K >= 12288 && (K & (K - 1)) != 0) {
      return streamk_w3_dpsk_g2_a23(A, B, C, M, N, K, layout, 1 /*G2_A13_B11*/, stream);
    }
    return streamk_w3_dpsk_g2_a23(A, B, C, M, N, K, layout, 0 /*G2_A23_B11*/, stream);
  }

  // 7c. Long-K NN DP+SK (K >= 16384): llm70b_dx_nn (101.9% GPU 0!) + #41 8192x8192x16384 NN (101.0-101.5% GPU 0!)
  if (layout == 1 && K >= 16384 && tot >= 61 && rem >= 1 && rem <= 20) {
    return streamk_w3_dpsk_g2_a23(A, B, C, M, N, K, layout, 0 /*G2_A23_B11*/, stream);
  }

  // 7d. Exact w2c sk_dpsk_allrem path (llm70b_dn_tn 100.0%, sm_ffn_dn_tn 100.6%, llm_long_dw_nt 99.9%, sq_8192_nn/nt,
  // dit_ffn_dw_nt, skinny_n512_tn)
  if ((tot > 30 && tot < 60 && k_tiles >= 128) || (tot >= 61 && rem >= 1 && rem <= 20 && k_tiles >= 64) ||
      (tot >= 400 && rem >= 31 && rem <= 34 && k_tiles >= 400)) {
    int hint_cfg = 0;
    if (K <= 4096) {
      hint_cfg = (layout == 0) ? 0 : ((layout == 1) ? 2 : 3);
    }
    return streamk_dpsk_allrem_0spill(A, B, C, M, N, K, layout, hint_cfg, stream);
  }

  // 8. Short-K Large-M TN:
  if (layout == 0 && M == 16384 && N <= 4096 && K <= 4096) {
    return streamk_w2_256x256_s3_ultra(A, B, C, M, N, K, layout, 1 /*G2 SerpM pf0 OO*/, stream);
  }
  if (layout == 0 && M >= 16384 && K <= 4096) {
    return w2_s3_g2_a23_b11_pf64(A, B, C, M, N, K, layout, stream);
  }

  // 9. Mid/Long-K TN:
  if (layout == 0 && M >= 16384 && N <= 4096 && K >= 8192) {
    return streamk_w2_256x256_s3_ultra(A, B, C, M, N, K, layout, 4 /*G2 SerpM pf0 OP_B*/, stream);
  }
  if (layout == 0 && M == 6144 && N == 6144 && K == 6144) {
    return streamk_w2_256x256_s3_ultra(A, B, C, M, N, K, layout, 7 /*G4 NormM pf64 OO*/, stream);
  }
  if (layout == 0 && tot > 60) {
    return w2_s3_g2_a13_b11_pf64(A, B, C, M, N, K, layout, stream);
  }

  // 10. Remaining NN/NT / small-tot fallback
  MUtensorDescriptor dA{}, dB{};
  int                rc = 0;
  if (layout == 0) {
    rc |= raw::encode_2d_bf16_desc(&dA, A, K, M);
    rc |= raw::encode_2d_bf16_desc(&dB, B, K, N);
  } else if (layout == 1) {
    rc |= raw::encode_2d_bf16_desc(&dA, A, K, M);
    rc |= raw::encode_2d_bf16_desc(&dB, B, N, K);
  } else {
    rc |= raw::encode_2d_bf16_desc(&dA, A, M, K);
    rc |= raw::encode_2d_bf16_desc(&dB, B, N, K);
  }
  if (rc != 0) return -3;
  uint16_t* C16 = reinterpret_cast<uint16_t*>(C);

  if (M >= 16384 && N <= 4096 && K >= 8192) {
    int cfg = (layout == 0) ? 2 : 3;
    return raw_clean::launch_256x256_s3(dA, dB, C16, M, N, K, layout, cfg, st);
  }
  if (tot <= 60) {
    return raw_fop::launch_256x256_s3(dA, dB, C16, M, N, K, layout, 0, st);
  }
  return raw_clean::launch_256x256_s3(dA, dB, C16, M, N, K, layout, 0, st);
}
