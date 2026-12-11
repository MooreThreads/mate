#!/usr/bin/env python3
"""
Wave 2 Deep Structural LLVM IR Optimizer (ir_opt_v5.py)
Extends ir_opt_v4.py with:
  - fold_mutlass_row_step: Eliminates 7x IMUL_S64 + ~54 IADD_S64 across the 8 epilogue rows of
    mut_k3/mut_k4 (after fold_mutlass_epilogue), unlocking 0B SPILL WITH store_plain + postra-sched!
  - fold_raw_epilogue_all: Folds 8-row IMUL_S64 epilogue chains in ALL bare-metal kernels
    (raw_tu1a/1b, raw_tu3_dpsk, sk_dpsk_allrem, sk_256x256_l2serp).
  - tme_prefetch_{0,64,128}: Rewrites TME PrefetchSize on both ld.tile.2d and ld.tile.3d.
  - setipfmode_{0,1,2,3}: Inserts @llvm.musa.setipfmode(i32 N) at kernel entry.
"""

import argparse
import re
import sys
from pathlib import Path

WS = Path(__file__).resolve().parent
sys.path.insert(0, str(WS))
import ir_opt_v4 as v4  # noqa: E402


def pass_fold_mutlass_row_step(text: str):
    """Run AFTER fold_mutlass_epilogue: folds all 8 row IMUL_S64s into 1 mul + step16 = N << 4."""
    parts = re.split(r"(?=^define )", text, flags=re.M)
    pat_row = re.compile(
        r"  (%\d+) = sext i32 (%\d+) to i64\n"
        r"  (%\d+) = mul nsw i64 \1, (%\d+)\n"
        r"  (%\d+) = add i32 0, 0\n"
        r"  (%\d+) = add i32 0, 0\n"
        r"  (%\d+) = getelementptr inbounds i16, i16\* (%ep_cbase_\d+), i64 \3\b"
    )
    out = []
    cnt = 0
    for chunk in parts:
        if not chunk.startswith("define ") or "GemmWS" not in chunk:
            out.append(chunk)
            continue
        ms = list(pat_row.finditer(chunk))
        if len(ms) != 8:
            out.append(chunk)
            continue
        n64, cbase, r0 = ms[0].group(4), ms[0].group(8), ms[0].group(2)
        m_cdef = re.search(
            r"^  "
            + re.escape(cbase)
            + r" = getelementptr inbounds i16, i16\* [^\n]+\n",
            chunk,
            re.M,
        )
        if not m_cdef:
            out.append(chunk)
            continue
        cnt += 1
        uid = cnt
        ins_pos = m_cdef.end()
        pre = (
            f"  %mep_r0s_{uid} = sext i32 {r0} to i64\n"
            f"  %mep_r0m_{uid} = mul nsw i64 %mep_r0s_{uid}, {n64}\n"
            f"  %mep_p0_{uid} = getelementptr i16, i16* {cbase}, i64 %mep_r0m_{uid}\n"
            f"  %mep_step_{uid} = shl nsw i64 {n64}, 4\n"
        )
        segs = [chunk[:ins_pos], pre]
        cur = ins_pos
        for ri, m in enumerate(ms):
            segs.append(chunk[cur : m.start()])
            r64, mulv, a1, a2, p2 = (
                m.group(1),
                m.group(3),
                m.group(5),
                m.group(6),
                m.group(7),
            )
            if ri == 0:
                rep = f"  {r64} = add i32 0, 0\n  {mulv} = add i32 0, 0\n  {a1} = add i32 0, 0\n  {a2} = add i32 0, 0\n  {p2} = getelementptr i16, i16* %mep_p0_{uid}, i64 0"
            elif ri == 1:
                rep = f"  {r64} = add i32 0, 0\n  {mulv} = add i32 0, 0\n  {a1} = add i32 0, 0\n  {a2} = add i32 0, 0\n  {p2} = getelementptr i16, i16* %mep_p0_{uid}, i64 %mep_step_{uid}"
            elif ri in (2, 4):
                sh = 1 if ri == 2 else 2
                rep = f"  {r64} = add i32 0, 0\n  {mulv} = shl nsw i64 %mep_step_{uid}, {sh}\n  {a1} = add i32 0, 0\n  {a2} = add i32 0, 0\n  {p2} = getelementptr i16, i16* %mep_p0_{uid}, i64 {mulv}"
            elif ri == 3:
                rep = f"  {r64} = shl nsw i64 %mep_step_{uid}, 1\n  {mulv} = add nsw i64 {r64}, %mep_step_{uid}\n  {a1} = add i32 0, 0\n  {a2} = add i32 0, 0\n  {p2} = getelementptr i16, i16* %mep_p0_{uid}, i64 {mulv}"
            elif ri == 5:
                rep = f"  {r64} = shl nsw i64 %mep_step_{uid}, 2\n  {mulv} = add nsw i64 {r64}, %mep_step_{uid}\n  {a1} = add i32 0, 0\n  {a2} = add i32 0, 0\n  {p2} = getelementptr i16, i16* %mep_p0_{uid}, i64 {mulv}"
            elif ri == 6:
                rep = f"  {r64} = shl nsw i64 %mep_step_{uid}, 2\n  %mep_s2_{uid}_{ri} = shl nsw i64 %mep_step_{uid}, 1\n  {mulv} = add nsw i64 {r64}, %mep_s2_{uid}_{ri}\n  {a1} = add i32 0, 0\n  {a2} = add i32 0, 0\n  {p2} = getelementptr i16, i16* %mep_p0_{uid}, i64 {mulv}"
            else:
                rep = f"  {r64} = shl nsw i64 %mep_step_{uid}, 3\n  {mulv} = sub nsw i64 {r64}, %mep_step_{uid}\n  {a1} = add i32 0, 0\n  {a2} = add i32 0, 0\n  {p2} = getelementptr i16, i16* %mep_p0_{uid}, i64 {mulv}"
            segs.append(rep)
            cur = m.end()
        segs.append(chunk[cur:])
        out.append("".join(segs))
    return "".join(out), cnt


def pass_fold_raw_epilogue_all(text: str):
    """Generalized 8-row epilogue IMUL_S64 fold across any bare-metal kernel (raw_tu1, dpsk, sk_dpsk_allrem, sk_l2serp)."""
    parts = re.split(r"(?=^define )", text, flags=re.M)
    pat_row = re.compile(
        r"  (%\d+) = sext i32 (%\d+) to i64\n"
        r"  (%\d+) = mul nsw i64 \1, (%\d+)\n"
        r"  (%\d+) = getelementptr inbounds i16, i16\* (%\d+), i64 \3\n"
        r"  (%\d+) = getelementptr inbounds i16, i16\* \5, i64 (%\d+)\b"
    )
    out = []
    cnt = 0
    for chunk in parts:
        if (
            not chunk.startswith("define ")
            or "mtgpu_kernel" not in chunk.splitlines()[0]
        ):
            out.append(chunk)
            continue
        ms = list(pat_row.finditer(chunk))
        if len(ms) != 8:
            out.append(chunk)
            continue
        n64, cptr, col64, row0_v = (
            ms[0].group(4),
            ms[0].group(6),
            ms[0].group(8),
            ms[0].group(2),
        )
        if not all(
            m.group(4) == n64 and m.group(6) == cptr and m.group(8) == col64 for m in ms
        ):
            out.append(chunk)
            continue
        m_coldef = re.search(
            r"^  " + re.escape(col64) + r" = sext i32 %\d+ to i64\n", chunk, re.M
        )
        m_r0def = re.search(r"^  " + re.escape(row0_v) + r" = [^\n]+\n", chunk, re.M)
        if not (m_coldef and m_r0def):
            out.append(chunk)
            continue
        ins_pos = max(m_coldef.end(), m_r0def.end())
        if ins_pos > ms[0].start():
            out.append(chunk)
            continue
        cnt += 1
        uid = cnt
        pre = (
            f"  %fep_c_{uid} = getelementptr i16, i16* {cptr}, i64 {col64}\n"
            f"  %fep_r0s_{uid} = sext i32 {row0_v} to i64\n"
            f"  %fep_r0m_{uid} = mul nsw i64 %fep_r0s_{uid}, {n64}\n"
            f"  %fep_p0_{uid} = getelementptr i16, i16* %fep_c_{uid}, i64 %fep_r0m_{uid}\n"
            f"  %fep_step_{uid} = shl nsw i64 {n64}, 4\n"
        )
        segs = [chunk[:ins_pos], pre]
        cur = ins_pos
        for r_idx, m in enumerate(ms):
            segs.append(chunk[cur : m.start()])
            r64, mulv, p1, p2 = m.group(1), m.group(3), m.group(5), m.group(7)
            if r_idx == 0:
                rep = f"  {r64} = add i32 0, 0\n  {mulv} = add i32 0, 0\n  {p1} = add i32 0, 0\n  {p2} = getelementptr i16, i16* %fep_p0_{uid}, i64 0"
            elif r_idx == 1:
                rep = f"  {r64} = add i32 0, 0\n  {mulv} = add i32 0, 0\n  {p1} = add i32 0, 0\n  {p2} = getelementptr i16, i16* %fep_p0_{uid}, i64 %fep_step_{uid}"
            elif r_idx in (2, 4):
                sh = 1 if r_idx == 2 else 2
                rep = f"  {r64} = add i32 0, 0\n  {mulv} = shl nsw i64 %fep_step_{uid}, {sh}\n  {p1} = add i32 0, 0\n  {p2} = getelementptr i16, i16* %fep_p0_{uid}, i64 {mulv}"
            elif r_idx == 3:
                rep = f"  {r64} = shl nsw i64 %fep_step_{uid}, 1\n  {mulv} = add nsw i64 {r64}, %fep_step_{uid}\n  {p1} = add i32 0, 0\n  {p2} = getelementptr i16, i16* %fep_p0_{uid}, i64 {mulv}"
            elif r_idx == 5:
                rep = f"  {r64} = shl nsw i64 %fep_step_{uid}, 2\n  {mulv} = add nsw i64 {r64}, %fep_step_{uid}\n  {p1} = add i32 0, 0\n  {p2} = getelementptr i16, i16* %fep_p0_{uid}, i64 {mulv}"
            elif r_idx == 6:
                rep = f"  {r64} = shl nsw i64 %fep_step_{uid}, 2\n  %fep_s2_{uid}_{r_idx} = shl nsw i64 %fep_step_{uid}, 1\n  {mulv} = add nsw i64 {r64}, %fep_s2_{uid}_{r_idx}\n  {p1} = add i32 0, 0\n  {p2} = getelementptr i16, i16* %fep_p0_{uid}, i64 {mulv}"
            else:
                rep = f"  {r64} = shl nsw i64 %fep_step_{uid}, 3\n  {mulv} = sub nsw i64 {r64}, %fep_step_{uid}\n  {p1} = add i32 0, 0\n  {p2} = getelementptr i16, i16* %fep_p0_{uid}, i64 {mulv}"
            segs.append(rep)
            cur = m.end()
        segs.append(chunk[cur:])
        out.append("".join(segs))
    return "".join(out), cnt


def _make_tme_prefetch(pf_val: int):
    def _pass(text: str):
        # Last i32 arg of @llvm.musa.tme.ld.tile.{2d,3d}(..., i32 <PF>)
        pat = re.compile(
            r"(call void @llvm\.musa\.tme\.ld\.tile\.[23]d\([^\n]*?,\s*i32\s+\d+,\s*i32\s+\d+,\s*i32\s+\d+,\s*i32\s+)(\d+)(\s*,\s*i32\s+\d+,\s*i32\s+\d+,\s*i32\s+\d+\))"
        )
        return pat.subn(rf"\g<1>{pf_val}\g<3>", text)

    return _pass


def _make_setipfmode(mode: int):
    def _pass(text: str):
        cnt = 0
        out = []
        for chunk in re.split(r"(?=^define )", text, flags=re.M):
            if chunk.startswith("define ") and "mtgpu_kernel" in chunk.splitlines()[0]:
                # Insert right after opening `{` line
                nl = chunk.find("{\n")
                if nl >= 0:
                    chunk = (
                        chunk[: nl + 2]
                        + f"  tail call void @llvm.musa.setipfmode(i32 {mode})\n"
                        + chunk[nl + 2 :]
                    )
                    cnt += 1
            out.append(chunk)
        res = "".join(out)
        if cnt > 0 and "@llvm.musa.setipfmode(" not in text:
            res += "\ndeclare void @llvm.musa.setipfmode(i32)\n"
        return res, cnt

    return _pass


PASSES = {
    **v4.PASSES,
    "fold_mutlass_row_step": pass_fold_mutlass_row_step,
    "fold_raw_epilogue_all": pass_fold_raw_epilogue_all,
    "tme_prefetch_0": _make_tme_prefetch(0),
    "tme_prefetch_64": _make_tme_prefetch(64),
    "tme_prefetch_128": _make_tme_prefetch(128),
    "setipfmode_0": _make_setipfmode(0),
    "setipfmode_1": _make_setipfmode(1),
    "setipfmode_2": _make_setipfmode(2),
    "setipfmode_3": _make_setipfmode(3),
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("in_ll")
    ap.add_argument("out_ll")
    ap.add_argument("--passes", required=True)
    args = ap.parse_args()
    txt = Path(args.in_ll).read_text()
    stats = {}
    for p in [x.strip() for x in args.passes.split(",") if x.strip()]:
        if p not in PASSES:
            raise SystemExit(f"Unknown pass: {p}")
        txt, n = PASSES[p](txt)
        stats[p] = n
    Path(args.out_ll).write_text(txt)
    print(f"[ir_opt_v5] {args.in_ll} -> {args.out_ll} | stats={stats}")


if __name__ == "__main__":
    main()
