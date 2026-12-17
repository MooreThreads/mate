#!/usr/bin/env python3
# mypy: ignore-errors
"""Wave 2C LLVM IR optimizer v6: extends ir_opt_v5 with fix_epi_smem_as3 (generic addrspace(0) -> direct 32-bit addrspace(3) SMEM epilogue stores!)."""

import argparse
import re
import sys
from pathlib import Path

WS = Path(__file__).resolve().parent
sys.path.insert(0, str(WS))
import ir_opt_v5 as v5  # noqa: E402


def pass_fix_epi_smem_as3(text: str):
    """Promote generic-pointer GEP/bitcast/load/store chains rooted at addrspacecast(smem_ab) to direct 32-bit addrspace(3)!"""
    lines = text.splitlines(keepends=True)
    out, as3_vars, n = [], set(), 0
    root_re = re.compile(
        r"^(\s*)(%[\w.]+)\s*=\s*getelementptr inbounds i8, i8\* getelementptr inbounds "
        r"\(\[0 x i8\], \[0 x i8\]\* addrspacecast \(\[0 x i8\] addrspace\(3\)\* (@[^\s,]+) to \[0 x i8\]\*\), i64 0, i64 (\d+)\), i64 (%[\w.]+|\d+)"
    )
    bc_re = re.compile(r"^(\s*)(%[\w.]+)\s*=\s*bitcast i8\* (%[\w.]+) to (i16|i32)\*")
    gep_re = re.compile(
        r"^(\s*)(%[\w.]+)\s*=\s*getelementptr inbounds (i8|i16|i32), (i8|i16|i32)\* (%[\w.]+), i64 (%[\w.]+|\d+)"
    )
    st_re = re.compile(
        r"^(\s*)store (volatile )?(i16|i32) ([^,]+), (i16|i32)\* (%[\w.]+)(.*)"
    )
    ld_re = re.compile(
        r"^(\s*)(%[\w.]+)\s*=\s*load (volatile )?(i8|i16|i32), (i8|i16|i32)\* (%[\w.]+)(.*)"
    )

    seq = 0
    for ln in lines:
        if ln.startswith("define "):
            as3_vars.clear()
        m = root_re.match(ln)
        if m:
            ind, dst, sym, off, idx = m.groups()
            as3_vars.add(dst)
            n += 1
            seq += 1
            if idx.startswith("%"):
                tvar = f"%as3i_{seq}"
                out.append(f"{ind}{tvar} = trunc i64 {idx} to i32\n")
                out.append(
                    f"{ind}{dst} = getelementptr inbounds i8, i8 addrspace(3)* getelementptr inbounds ([0 x i8], [0 x i8] addrspace(3)* {sym}, i32 0, i32 {off}), i32 {tvar}\n"
                )
            else:
                out.append(
                    f"{ind}{dst} = getelementptr inbounds i8, i8 addrspace(3)* getelementptr inbounds ([0 x i8], [0 x i8] addrspace(3)* {sym}, i32 0, i32 {off}), i32 {idx}\n"
                )
            continue
        m = bc_re.match(ln)
        if m and m.group(3) in as3_vars:
            ind, dst, src, ty = m.groups()
            as3_vars.add(dst)
            n += 1
            out.append(
                f"{ind}{dst} = bitcast i8 addrspace(3)* {src} to {ty} addrspace(3)*\n"
            )
            continue
        m = gep_re.match(ln)
        if m and m.group(5) in as3_vars:
            ind, dst, ty, _, src, idx = m.groups()
            as3_vars.add(dst)
            n += 1
            seq += 1
            if idx.startswith("%"):
                tvar = f"%as3i_{seq}"
                out.append(f"{ind}{tvar} = trunc i64 {idx} to i32\n")
                out.append(
                    f"{ind}{dst} = getelementptr inbounds {ty}, {ty} addrspace(3)* {src}, i32 {tvar}\n"
                )
            else:
                out.append(
                    f"{ind}{dst} = getelementptr inbounds {ty}, {ty} addrspace(3)* {src}, i32 {idx}\n"
                )
            continue
        m = st_re.match(ln)
        if m and m.group(6) in as3_vars:
            ind, vol, ty, val, _, ptr, rest = m.groups()
            vol = vol or ""
            n += 1
            out.append(f"{ind}store {vol}{ty} {val}, {ty} addrspace(3)* {ptr}{rest}\n")
            continue
        m = ld_re.match(ln)
        if m and m.group(6) in as3_vars:
            ind, dst, vol, ty, _, ptr, rest = m.groups()
            vol = vol or ""
            n += 1
            out.append(f"{ind}{dst} = load {vol}{ty}, {ty} addrspace(3)* {ptr}{rest}\n")
            continue
        out.append(ln)
    return "".join(out), n


PASSES = {
    **v5.PASSES,
    "fix_epi_smem_as3": pass_fix_epi_smem_as3,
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
    print(f"[ir_opt_v6] {args.in_ll} -> {args.out_ll} | stats={stats}")


if __name__ == "__main__":
    main()
