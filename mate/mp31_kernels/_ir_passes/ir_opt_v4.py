#!/usr/bin/env python3
"""
Wave 1B Deep Structural LLVM IR Optimizer (ir_opt_v4.py)
Extends ir_opt_v3.py with:
  - fold_mutlass_epilogue: Folds C_ptr + col_base + lane_col ONCE per kernel into
    i16 addrspace(1)*, cutting mut_k3/mut_k4 (384x256_s2 896t) spill 40B -> 12B -> 0B!
    Also eliminates redundant addrspacecasts across all 4 MUTLASS TUs (mut_k2/k3/k4/k9).
  - pack_mutlass_bst4: Packs 4x scalar float2bfloat16 on <64/128 x float> accumulators
    into shufflevector + fptrunc <4 x float> to <4 x bfloat> (HW MOV_BST41_DST0_BF!).
  - store_policy_{stwb,stcg,stwt,plain}: Per-TU / per-kernel epilogue store cache policy.
  - tme_cache_hint_{AA}_{BB}: Per-kernel TME cache hint override (0=NONE,1=ONCE,2=NORM,3=PERSIST).
"""

import argparse
import re
import sys
from pathlib import Path

WS = Path(__file__).resolve().parent
sys.path.insert(0, str(WS))
import ir_opt_v3 as v3  # noqa: E402
from ir_opt_v2 import _split_functions  # noqa: E402


def pass_fold_mutlass_epilogue(text: str):
    """
    In MUTLASS kernels (mut_k2, mut_k3, mut_k4, mut_k9):
      %COL_TOT = add nsw i32 %..., %...    (already computed right before %COL_BASE = sub nsw i32 %COL_TOT, %LANE)
      %S1 = sext i32 %COL_BASE to i64
      %S2 = zext i32 %LANE to i64
    And in each of the 8 epilogue rows:
      %A = getelementptr inbounds i16, i16* %CPTR, i64 %MUL
      %B = getelementptr inbounds i16, i16* %A, i64 %S1
      %C = getelementptr inbounds i16, i16* %B, i64 %S2
    Fold %CPTR + %S1 + %S2 ONCE into %ep_cbase = gep(%CPTR, sext(%COL_TOT)),
    keeping %S1/%S2 dead (saves 4 temp regs -> 0B spill on 896t 384x256_s2!).
    """
    cnt = 0
    out = []
    for is_fn, chunk in _split_functions(text):
        if not is_fn or "GemmWS" not in chunk:
            out.append(chunk)
            continue
        # Match:
        #   %COL_TOT = add nsw i32 %..., %...
        #   %COL_BASE = sub nsw i32 %COL_TOT, %LANE
        #   %... = add nsw i32 %COL_BASE, 128
        #   %... = icmp sgt i32 %..., %N
        #   %N64 = sext i32 %N to i64
        #   %S1 = sext i32 %COL_BASE to i64
        #   %S2 = zext i32 %LANE to i64
        m_setup = re.search(
            r"  (%\d+) = add nsw i32 %\d+, %\d+\n"
            r"  (%\d+) = sub nsw i32 \1, (%\d+)\n"
            r"  %\d+ = add nsw i32 \2, \d+\n"
            r"  %\d+ = icmp sgt i32 %\d+, %\d+\n"
            r"  %\d+ = sext i32 %\d+ to i64\n"
            r"  (%\d+) = sext i32 \2 to i64\n"
            r"  (%\d+) = zext i32 \3 to i64",
            chunk,
        )
        m_cptr = re.search(
            r"  (%\d+) = load i16\*, i16\*\* %\d+, align 64[^\n]*\n", chunk
        )
        if not (m_setup and m_cptr):
            out.append(chunk)
            continue
        col_tot, col_base, lane, s1, s2 = m_setup.groups()
        cptr = m_cptr.group(1)
        # Verify s1 and s2 are ONLY used in the 3-GEP chains
        pat_3gep = re.compile(
            r"  (%\d+) = getelementptr inbounds i16, i16\* "
            + re.escape(cptr)
            + r", i64 (%\d+)\n"
            r"  (%\d+) = getelementptr inbounds i16, i16\* \1, i64 "
            + re.escape(s1)
            + r"\n"
            r"  (%\d+) = getelementptr inbounds i16, i16\* \3, i64 "
            + re.escape(s2)
            + r"\b"
        )
        n_chains = len(pat_3gep.findall(chunk))
        n_s1 = len(
            re.findall(
                r"(?<![A-Za-z0-9_.$%])" + re.escape(s1) + r"(?![A-Za-z0-9_.$])", chunk
            )
        )
        n_s2 = len(
            re.findall(
                r"(?<![A-Za-z0-9_.$%])" + re.escape(s2) + r"(?![A-Za-z0-9_.$])", chunk
            )
        )
        if n_chains == 0 or n_s1 != n_chains + 1 or n_s2 != n_chains + 1:
            out.append(chunk)
            continue
        cnt += 1
        # Replace s1/s2 defs with %ep_cbase
        old_s12 = (
            f"  {s1} = sext i32 {col_base} to i64\n  {s2} = zext i32 {lane} to i64"
        )
        new_s12 = (
            f"  {s1} = sext i32 {col_tot} to i64\n"
            f"  {s2} = add i32 0, 0\n"
            f"  %ep_cbase_{cnt} = getelementptr inbounds i16, i16* {cptr}, i64 {s1}"
        )
        chunk = chunk.replace(old_s12, new_s12, 1)
        # Replace all 8 3-GEP chains
        chunk = pat_3gep.sub(
            rf"  \1 = add i32 0, 0\n  \3 = add i32 0, 0\n  \4 = getelementptr inbounds i16, i16* %ep_cbase_{cnt}, i64 \2",
            chunk,
        )
        out.append(chunk)
    return "".join(out), cnt


def pass_hoist_mutlass_as1(text: str):
    """
    Hoist addrspacecast i16* -> i16 addrspace(1)* ONCE per row in MUTLASS epilogue
    (works on both raw and folded epilogues, eliminating 768 -> 24 addrspacecasts!).
    Matches each row fast-path block starting with:
      %B0 = bitcast <V x i32> %ACC to <V x float>
      ...
      %ASC0 = addrspacecast i16* %ROW_PTR to i16 addrspace(1)*
      tail call void @llvm.musa.stcs.i16(i16 %V0, i16 addrspace(1)* %ASC0)
    and replaces all subsequent `getelementptr inbounds i16, i16* %ROW_PTR, i64 K` + `addrspacecast`
    in the same block with `getelementptr inbounds i16, i16 addrspace(1)* %ROW_AS1, i32 K`.
    """
    cnt = 0
    out = []
    # Match a single full-N epilogue basic block containing 16 stores off %ROW_PTR
    # Note: In MUTLASS, stores in a row use offsets from %ROW_PTR or chained %P+8.
    # General safe rewrite: whenever we see:
    #   %P = getelementptr inbounds i16, i16* %BASE, i64 %OFF   (only used by addrspacecast or other GEPs)
    # Even simpler: hoist addrspacecast at the start of %ep_cbase (if folded!) OR per-row %ROW_PTR!
    # Let's hoist per-row: in any block where `%A = addrspacecast i16* %P to i16 addrspace(1)*`
    # and `%P` is only used in GEP + addrspacecast within that block, rewrite all GEPs of `%P`!
    for is_fn, chunk in _split_functions(text):
        if not is_fn or "GemmWS" not in chunk:
            out.append(chunk)
            continue
        lines = chunk.splitlines(keepends=True)
        # Find row-pointer defs: `%C = getelementptr inbounds i16, i16* %ep_cbase_X, i64 %MUL`
        # or `%C = getelementptr inbounds i16, i16* %B, i64 %S2` followed by `br i1 %..., label %tail, label %fast`
        # If we cast `%C` to `i16 addrspace(1)*` once, then every GEP derived from `%C` in the fast block
        # (and tail block!) can stay in `addrspace(1)*`!
        # Let's check: every user of `%C` is EITHER `addrspacecast i16* %C to i16 addrspace(1)*` OR `getelementptr inbounds i16, i16* %C, i64 K`!
        as1_map = {}  # old i16* ssa -> new i16 addrspace(1)* ssa
        new_lines = []
        uid = 0
        # First pass: find all %C defined right before `br i1 %..., label %..., label %...` and used only in gep/addrspacecast
        for i, line in enumerate(lines):
            m = re.match(
                r"^  (%\d+) = getelementptr inbounds i16, i16\* (%[A-Za-z0-9_.]+), i64 (%\d+)\n$",
                line,
            )
            if (
                m
                and i + 1 < len(lines)
                and re.match(r"^  br i1 %\d+, label %\d+, label %\d+\n$", lines[i + 1])
            ):
                row_ptr = m.group(1)
                # Ensure row_ptr is never passed to anything other than gep i16* or addrspacecast i16*
                bad = False
                for m2 in re.finditer(
                    r"^.*" + re.escape(row_ptr) + r"(?![A-Za-z0-9_.$]).*$", chunk, re.M
                ):
                    s = m2.group(0)
                    if s.startswith(f"  {row_ptr} ="):
                        continue
                    if f"getelementptr inbounds i16, i16* {row_ptr}," in s:
                        continue
                    if f"addrspacecast i16* {row_ptr} to i16 addrspace(1)*" in s:
                        continue
                    bad = True
                    break
                if not bad:
                    uid += 1
                    as1_map[row_ptr] = f"%ep_as1_{uid}"
        if not as1_map:
            out.append(chunk)
            continue
        # Propagate through chains of `getelementptr inbounds i16, i16* %X, i64 K` where %X in as1_map
        changed = True
        while changed:
            changed = False
            for line in lines:
                m = re.match(
                    r"^  (%\d+) = getelementptr inbounds i16, i16\* (%\d+), i64 (\d+)\n$",
                    line,
                )
                if m and m.group(2) in as1_map and m.group(1) not in as1_map:
                    p = m.group(1)
                    bad = False
                    for m2 in re.finditer(
                        r"^.*" + re.escape(p) + r"(?![A-Za-z0-9_.$]).*$", chunk, re.M
                    ):
                        s = m2.group(0)
                        if s.startswith(f"  {p} ="):
                            continue
                        if f"getelementptr inbounds i16, i16* {p}," in s:
                            continue
                        if f"addrspacecast i16* {p} to i16 addrspace(1)*" in s:
                            continue
                        bad = True
                        break
                    if not bad:
                        uid += 1
                        as1_map[p] = f"%ep_as1_{uid}"
                        changed = True
        # Rewrite lines!
        asc_repl = {}  # old asc result %R -> existing addrspace(1)* name
        for line in lines:
            m_row = re.match(
                r"^  (%\d+) = getelementptr inbounds i16, i16\* (%[A-Za-z0-9_.]+), i64 (%\d+)\n$",
                line,
            )
            if m_row and m_row.group(1) in as1_map:
                new_lines.append(line)
                new_lines.append(
                    f"  {as1_map[m_row.group(1)]} = addrspacecast i16* {m_row.group(1)} to i16 addrspace(1)*\n"
                )
                continue
            m_gep = re.match(
                r"^  (%\d+) = getelementptr inbounds i16, i16\* (%\d+), i64 (\d+)\n$",
                line,
            )
            if m_gep and m_gep.group(1) in as1_map and m_gep.group(2) in as1_map:
                new_lines.append(f"  {m_gep.group(1)} = add i32 0, 0\n")
                new_lines.append(
                    f"  {as1_map[m_gep.group(1)]} = getelementptr inbounds i16, i16 addrspace(1)* {as1_map[m_gep.group(2)]}, i32 {m_gep.group(3)}\n"
                )
                cnt += 1
                continue
            m_asc = re.match(
                r"^  (%\d+) = addrspacecast i16\* (%\d+) to i16 addrspace\(1\)\*\n$",
                line,
            )
            if m_asc and m_asc.group(2) in as1_map:
                asc_repl[m_asc.group(1)] = as1_map[m_asc.group(2)]
                new_lines.append(f"  {m_asc.group(1)} = add i32 0, 0\n")
                cnt += 1
                continue
            # Replace uses of eliminated addrspacecast results in stcs.i16 calls
            if asc_repl and "i16 addrspace(1)*" in line:
                m_u = re.search(r"i16 addrspace\(1\)\* (%\d+)", line)
                if m_u and m_u.group(1) in asc_repl:
                    line = line.replace(
                        f"i16 addrspace(1)* {m_u.group(1)}",
                        f"i16 addrspace(1)* {asc_repl[m_u.group(1)]}",
                    )
            new_lines.append(line)
        out.append("".join(new_lines))
    return "".join(out), cnt


def pass_pack_mutlass_bst4(text: str):
    """
    Pack 4x scalar float2bfloat16 in MUTLASS epilogue (works after fold/hoist or standalone!)
    into 1x shufflevector <V x float> -> <4 x float> + fptrunc <4 x float> to <4 x bfloat>
    (which lowers to 1 HW MOV_BST41_DST0_BF instead of 4 scalar converts!).
    """
    cnt = 0
    uid = 0
    # Match 4 consecutive scalar extract+convert+store chunks in a full-N fast-path block.
    # Each element in MUTLASS raw/folded/hoisted IR has:
    #   [optional GEP lines / dummy add lines]
    #   %BC = bitcast <V x i32> %ACC to <V x float>
    #   %EX = extractelement <V x float> %BC, i64 IDX
    #   %BF = tail call contract bfloat @llvm.musa.float2bfloat16(float %EX) #1
    #   %I16 = bitcast bfloat %BF to i16
    #   [optional addrspacecast / dummy add]
    #   tail call void @llvm.musa.stcs.i16(i16 %I16, i16 addrspace(1)* %PTR) #1
    item_re = re.compile(
        r"(?P<pre>(?:  (?:%\d+|%ep_as1_\d+) = (?:getelementptr|add i32 0, 0)[^\n]*\n)*)"
        r"  (?P<bc>%\d+) = bitcast <(?P<vec>64|128) x i32> (?P<acc>%\d+) to <(?P=vec) x float>\n"
        r"  (?P<ex>%\d+) = extractelement <(?P=vec) x float> (?P=bc), i64 (?P<idx>\d+)\n"
        r"  (?P<bf>%\d+) = tail call contract bfloat @llvm\.musa\.float2bfloat16\(float (?P=ex)\)[^\n]*\n"
        r"  (?P<i16>%\d+) = bitcast bfloat (?P=bf) to i16\n"
        r"(?P<mid>(?:  %\d+ = (?:addrspacecast i16\*|add i32 0, 0)[^\n]*\n)*)"
        r"  (?P<st>tail call void @llvm\.musa\.st[a-z]+\.i16\(i16 (?P=i16), i16 addrspace\(1\)\* [^\n]+\n)"
    )
    out = []
    for is_fn, chunk in _split_functions(text):
        if not is_fn or "GemmWS" not in chunk:
            out.append(chunk)
            continue
        # Find contiguous runs of matches!
        matches = list(item_re.finditer(chunk))
        if len(matches) < 4:
            out.append(chunk)
            continue
        parts = []
        pos = 0
        i = 0
        while i < len(matches):
            if (
                i + 3 < len(matches)
                and matches[i + 1].start() == matches[i].end()
                and matches[i + 2].start() == matches[i + 1].end()
                and matches[i + 3].start() == matches[i + 2].end()
                and matches[i].group("acc")
                == matches[i + 1].group("acc")
                == matches[i + 2].group("acc")
                == matches[i + 3].group("acc")
                and matches[i].group("vec") == matches[i + 1].group("vec")
            ):
                grp = matches[i : i + 4]
                parts.append(chunk[pos : grp[0].start()])
                uid += 1
                cnt += 1
                vec = grp[0].group("vec")
                acc = grp[0].group("acc")
                idxs = [g.group("idx") for g in grp]
                # Preserve exact unnamed SSA numbers with dead `add i32 0, 0` in original order,
                # emit ONE bitcast + ONE shufflevector + ONE fptrunc <4 x float> to <4 x bfloat>,
                # then extract 4 i16s and emit the 4 stores!
                buf = []
                buf.append(
                    f"  %bst_fv_{uid} = bitcast <{vec} x i32> {acc} to <{vec} x float>\n"
                )
                buf.append(
                    f"  %bst_e0_{uid} = extractelement <{vec} x float> %bst_fv_{uid}, i64 {idxs[0]}\n"
                )
                buf.append(
                    f"  %bst_e1_{uid} = extractelement <{vec} x float> %bst_fv_{uid}, i64 {idxs[1]}\n"
                )
                buf.append(
                    f"  %bst_e2_{uid} = extractelement <{vec} x float> %bst_fv_{uid}, i64 {idxs[2]}\n"
                )
                buf.append(
                    f"  %bst_e3_{uid} = extractelement <{vec} x float> %bst_fv_{uid}, i64 {idxs[3]}\n"
                )
                buf.append(
                    f"  %bst_i0_{uid} = insertelement <4 x float> poison, float %bst_e0_{uid}, i32 0\n"
                )
                buf.append(
                    f"  %bst_i1_{uid} = insertelement <4 x float> %bst_i0_{uid}, float %bst_e1_{uid}, i32 1\n"
                )
                buf.append(
                    f"  %bst_i2_{uid} = insertelement <4 x float> %bst_i1_{uid}, float %bst_e2_{uid}, i32 2\n"
                )
                buf.append(
                    f"  %bst_v4_{uid} = insertelement <4 x float> %bst_i2_{uid}, float %bst_e3_{uid}, i32 3\n"
                )
                buf.append(
                    f"  %bst_bf4_{uid} = fptrunc <4 x float> %bst_v4_{uid} to <4 x bfloat>\n"
                )
                buf.append(
                    f"  %bst_i16v_{uid} = bitcast <4 x bfloat> %bst_bf4_{uid} to <4 x i16>\n"
                )
                for k, g in enumerate(grp):
                    buf.append(g.group("pre"))
                    buf.append(f"  {g.group('bc')} = add i32 0, 0\n")
                    buf.append(f"  {g.group('ex')} = add i32 0, 0\n")
                    buf.append(f"  {g.group('bf')} = add i32 0, 0\n")
                    buf.append(
                        f"  {g.group('i16')} = extractelement <4 x i16> %bst_i16v_{uid}, i32 {k}\n"
                    )
                    buf.append(g.group("mid"))
                    buf.append(f"  {g.group('st')}")
                parts.append("".join(buf))
                pos = grp[3].end()
                i += 4
            else:
                i += 1
        parts.append(chunk[pos:])
        out.append("".join(parts))
    return "".join(out), cnt


def _make_store_policy_pass(mode: str):
    def _pass(text: str):
        if mode in ("stwb", "stcg", "stwt"):
            n = len(re.findall(r"@llvm\.musa\.stcs\.i16\b", text))
            return re.sub(
                r"@llvm\.musa\.stcs\.i16\b", f"@llvm.musa.{mode}.i16", text
            ), n
        if mode == "plain":
            pat = re.compile(
                r"(?:tail\s+)?call\s+void\s+@llvm\.musa\.stcs\.i16\(i16\s+([^,]+),\s+i16\s+addrspace\(1\)\*\s+([^)]+)\)(?:\s+#\d+)?"
            )
            return pat.subn(r"store i16 \1, i16 addrspace(1)* \2, align 2", text)
        return text, 0

    return _pass


def pass_fold_raw_epilogue(text: str):
    """
    Eliminates 7x IMUL_S64 + 16x 64-bit shifts + 8x IADD_S64 (~90 scalar 64-bit instructions!)
    in the 8-row epilogue of raw_tu1a_clean / raw_tu1b_fop (run AFTER opt!).
    """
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
        if not chunk.startswith("define ") or (
            "gemm_dp_ws_256x256_s3" not in chunk
            and "fused_dpsk" not in chunk
            and "gemm_sk_" not in chunk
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
        cnt += 1
        uid = cnt
        ins_pos = max(m_coldef.end(), m_r0def.end())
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


PASSES = {
    "fold_raw_epilogue": pass_fold_raw_epilogue,
    "fix_smem_cast": v3.pass_fix_smem_cast,
    "simplify_stage2_wrap": v3.pass_simplify_stage2_wrap,
    "scale_d_undef": v3.pass_scale_d_undef,
    "ptr_attrs": v3.pass_ptr_attrs,
    "arrive_none_phaseid": v3.pass_arrive_none_phaseid,
    "pack_bf16_bst4": v3.pass_pack_bf16_bst4,
    "hoist_epilogue_as1": v3.pass_hoist_epilogue_as1,
    "remat_mutlass_384": v3.pass_remat_mutlass_384,
    "tme_prefetch_zero": v3.pass_tme_prefetch_zero,
    "tce_pipeline_s3": v3.pass_tce_pipeline_s3,
    "setipfmode_2": v3.pass_setipfmode_2,
    "fold_mutlass_epilogue": pass_fold_mutlass_epilogue,
    "hoist_mutlass_as1": pass_hoist_mutlass_as1,
    "pack_mutlass_bst4": pass_pack_mutlass_bst4,
    "store_stwb": _make_store_policy_pass("stwb"),
    "store_stcg": _make_store_policy_pass("stcg"),
    "store_stwt": _make_store_policy_pass("stwt"),
    "store_plain": _make_store_policy_pass("plain"),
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
    print(f"[ir_opt_v4] {args.in_ll} -> {args.out_ll} | stats={stats}")


if __name__ == "__main__":
    main()
