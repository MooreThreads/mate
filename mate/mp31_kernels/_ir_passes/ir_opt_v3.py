#!/usr/bin/env python3
"""
ir_opt_v3.py — Standalone superset of ir_opt_v2.py adding `remat_mutlass_384`
(cuts 896t 384x256_s2 mut_k3/k4 spills from 40B -> 12B across all 3 layouts TN/NN/NT!).
"""

import argparse
import re
import sys
from pathlib import Path

WS = Path(__file__).resolve().parent
sys.path.insert(0, str(WS))
from ir_opt_v2 import (  # noqa: E402
    _split_functions,
    pass_fix_smem_cast,
    pass_simplify_stage2_wrap,
    pass_scale_d_undef,
    pass_ptr_attrs,
    pass_arrive_none_phaseid,
    pass_pack_bf16_bst4,
    pass_hoist_epilogue_as1,
    pass_tce_pipeline_s3,
)


def pass_remat_mutlass_384(text: str):
    """
    Rematerialize thread-divergent tid_in_squad, ws_m, ws_n after the K-loop in 896t 384x256
    MUTLASS kernels (mut_k3/mut_k4) so they are NOT held live across all 128 accumulator regs.
    Cuts local spill from 40B -> 24B (with llc flags) -> 12B (with this IR pass)!
    """
    cnt = 0
    out = []
    for is_fn, chunk in _split_functions(text):
        if not is_fn or "Mp31V2GemmWS" not in chunk:
            out.append(chunk)
            continue
        mtid = re.search(
            r"^\s*(%\d+) = tail call i32 @llvm\.musa\.read\.ptx\.sreg\.tid\.x\(\)([^\n]*)$",
            chunk,
            re.M,
        )
        mws = (
            re.search(
                r"^\s*(%\d+) = add nsw i32 " + re.escape(mtid.group(1)) + r", -128\n"
                r"\s*(%\d+) = freeze i32 \1\n"
                r"\s*(%\d+) = sdiv i32 \2, 128\n"
                r"\s*(%\d+) = mul i32 \3, 128\n"
                r"\s*(%\d+) = sub i32 \2, \4\n"
                r"\s*(%\d+) = sdiv i32 \1, 256\n"
                r"\s*(%\d+) = srem i32 \6, 3\n"
                r"\s*(%\d+) = srem i32 \3, 2\n",
                chunk,
                re.M,
            )
            if mtid
            else None
        )
        mep = re.search(
            r"(^[A-Za-z0-9_.$]+:\s+; preds = [^\n]+\n  %\d+ = phi <128 x i32> [^\n]+\n(?:  %\d+ = phi [^\n]+\n)*)",
            chunk,
            re.M,
        )
        if not (mtid and mws and mep):
            out.append(chunk)
            continue
        cnt += 1
        tid_v, tid_attrs = mtid.group(1), mtid.group(2)
        tids_v, wsm_v, wsn_v = mws.group(5), mws.group(7), mws.group(8)
        before = chunk[: mep.end()]
        after = chunk[mep.end() :]
        remat = (
            f"  %rm_tid_{cnt} = tail call i32 @llvm.musa.read.ptx.sreg.tid.x(){tid_attrs}\n"
            f"  %rm_t0_{cnt} = add nsw i32 %rm_tid_{cnt}, -128\n"
            f"  %rm_ws_{cnt} = lshr i32 %rm_t0_{cnt}, 7\n"
            f"  %rm_tids_{cnt} = and i32 %rm_t0_{cnt}, 127\n"
            f"  %rm_ws2_{cnt} = lshr i32 %rm_t0_{cnt}, 8\n"
            f"  %rm_wsm_{cnt} = urem i32 %rm_ws2_{cnt}, 3\n"
            f"  %rm_wsn_{cnt} = and i32 %rm_ws_{cnt}, 1\n"
        )

        def rtok(s, old, new):
            return re.sub(
                r"(?<![A-Za-z0-9_.$%])" + re.escape(old) + r"(?![A-Za-z0-9_.$])", new, s
            )

        after = rtok(after, tid_v, f"%rm_tid_{cnt}")
        after = rtok(after, tids_v, f"%rm_tids_{cnt}")
        after = rtok(after, wsm_v, f"%rm_wsm_{cnt}")
        after = rtok(after, wsn_v, f"%rm_wsn_{cnt}")
        out.append(before + remat + after)
    return "".join(out), cnt


def pass_tme_prefetch_zero(text: str):
    """
    Rewrite TME hardware prefetch size from 128 -> 0 (PrefetchSize::NONE) on both
    @llvm.musa.tme.ld.tile.2d and @llvm.musa.tme.ld.tile.3d calls in LLVM IR!
    Eliminates speculative 128B L2 over-prefetch thrashing on short-K/wide-N shapes.
    """
    pat = re.compile(
        r"(call void @llvm\.musa\.tme\.ld\.tile\.[23]d\([^\n]*?,\s*i32\s+\d+,\s*i32\s+\d+,\s*i32\s+\d+,\s*i32\s+)128(\s*,\s*i32\s+\d+,\s*i32\s+\d+,\s*i32\s+\d+\))"
    )
    new_text, cnt = pat.subn(r"\g<1>0\2", text)
    return new_text, cnt


def pass_setipfmode_2(text: str):
    """Insert `tail call void @llvm.musa.setipfmode(i32 2)` at entry of GEMM kernels."""
    cnt = 0
    out = []
    for is_fn, ch in _split_functions(text):
        if (
            is_fn
            and "mtgpu_kernel" in ch
            and ("gemm_dp_ws_" in ch or "k_fused_dpsk" in ch or "Mp31V2GemmWS" in ch)
        ):
            ch, n = re.subn(
                r"(\{\n)",
                r"\1  tail call void @llvm.musa.setipfmode(i32 2)\n",
                ch,
                count=1,
            )
            cnt += n
        out.append(ch)
    res = "".join(out)
    if cnt > 0 and not re.search(r"^declare\s+.*@llvm\.musa\.setipfmode\(", res, re.M):
        res += "\ndeclare void @llvm.musa.setipfmode(i32 immarg)\n"
    return res, cnt


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("in_ll", type=Path)
    ap.add_argument("out_ll", type=Path)
    ap.add_argument("--passes", required=True)
    args = ap.parse_args()

    text = args.in_ll.read_text()
    passes = [p.strip() for p in args.passes.split(",") if p.strip()]
    stats = {}
    if "remat_mutlass_384" in passes:
        text, stats["remat_mutlass_384"] = pass_remat_mutlass_384(text)
    if "fix_smem_cast" in passes:
        text, stats["fix_smem_cast"] = pass_fix_smem_cast(text)
    if "simplify_stage2_wrap" in passes:
        text, stats["simplify_stage2_wrap"] = pass_simplify_stage2_wrap(text)
    if "scale_d_undef" in passes:
        text, stats["scale_d_undef"] = pass_scale_d_undef(text)
    if "ptr_attrs" in passes:
        text, stats["ptr_attrs"] = pass_ptr_attrs(text)
    if "arrive_none_phaseid" in passes:
        text, stats["arrive_none_phaseid"] = pass_arrive_none_phaseid(text)
    if "pack_bf16_bst4" in passes:
        text, stats["pack_bf16_bst4"] = pass_pack_bf16_bst4(text)
    if "hoist_epilogue_as1" in passes:
        text, stats["hoist_epilogue_as1"] = pass_hoist_epilogue_as1(text)
    if "tce_pipeline_s3" in passes:
        text, stats["tce_pipeline_s3"] = pass_tce_pipeline_s3(text)
    if "tme_prefetch_zero" in passes:
        text, stats["tme_prefetch_zero"] = pass_tme_prefetch_zero(text)
    if "setipfmode_2" in passes:
        text, stats["setipfmode_2"] = pass_setipfmode_2(text)

    args.out_ll.parent.mkdir(parents=True, exist_ok=True)
    args.out_ll.write_text(text)
    print(f"[ir_opt_v3] {args.in_ll} -> {args.out_ll} | stats={stats}", flush=True)


if __name__ == "__main__":
    main()
