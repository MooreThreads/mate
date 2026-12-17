#!/usr/bin/env python3
# mypy: ignore-errors
"""
Deep Structural MP31 LLVM IR Optimization Suite (v2) — purely .ll -> .ll, ZERO C++ source edits.

Includes Wave 0 proven passes + Wave 1 deep structural passes:
  [Wave 0]
  1. fix_smem_cast        : Eliminate redundant addrspace(3)->generic->addrspace(3) roundtrips
  2. simplify_stage2_wrap : Algebraic stage/phase wrap for 2-stage ring buffers
  3. scale_d_undef        : Replace live <N x i32> operand with undef on scaleD==0 SQMMA peels
  4. ptr_attrs            : Add align 16 to global pointer kernel args

  [Wave 1 NEW]
  5. arrive_none_phaseid  : Rewrite unused-result @llvm.musa.async.arrive(bar) ->
                            @llvm.musa.async.arrive.none.phaseid(bar) (saves live reg def per arrive!)
  6. pack_bf16_bst4       : Pack 4 consecutive scalar @llvm.musa.float2bfloat16 from <N x float>
                            into 1x `fptrunc <4 x float> to <4 x bfloat>` -> HW `MOV_BST41_DST0_BF`!
                            (4x fewer F32->BF16 conversion instructions in epilogue!)
  7. hoist_epilogue_as1   : Hoist generic `i16* -> i16 addrspace(1)*` cast once per base pointer
                            and rewrite per-store `getelementptr i16*, i64 OFF + addrspacecast`
                            into direct `getelementptr inbounds i16, i16 addrspace(1)*, i32 OFF`!
"""

import argparse
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ir_opt_pass import (  # noqa: E402
    pass_fix_smem_cast,
    pass_simplify_stage2_wrap,
    pass_scale_d_undef,
    pass_ptr_attrs,
    pass_unroll_sqmma_kloop,
    pass_tme_cache_hint,
)


def _split_functions(text: str):
    """Yield (is_func, chunk) preserving exact text when joined."""
    pat = re.compile(r"(^define\b.*?\n\}\n)", re.M | re.S)
    pos = 0
    for m in pat.finditer(text):
        if m.start() > pos:
            yield False, text[pos : m.start()]
        yield True, m.group(1)
        pos = m.end()
    if pos < len(text):
        yield False, text[pos:]


def pass_arrive_none_phaseid(text: str):
    """Rewrite unused-result `@llvm.musa.async.arrive(i32 X)` to `arrive.none.phaseid(i32 X)`."""
    count = 0
    call_pat = re.compile(
        r"^(\s*)(?P<res>%[A-Za-z0-9_.$]+)\s*=\s*(?P<tail>(?:tail\s+)?)call\s+i32\s+@llvm\.musa\.async\.arrive\(i32\s+(?P<arg>[^)]+)\)(?P<attrs>[^\n]*)$",
        re.M,
    )
    out_chunks = []
    for is_fn, chunk in _split_functions(text):
        if not is_fn or "@llvm.musa.async.arrive(" not in chunk:
            out_chunks.append(chunk)
            continue
        # Find all arrive calls and check if their result is used anywhere else in the function
        matches = list(call_pat.finditer(chunk))
        if not matches:
            out_chunks.append(chunk)
            continue
        # Replace from end to start so indices stay valid
        new_chunk = chunk
        for m in reversed(matches):
            res = m.group("res")
            # Count occurrences of res as a whole token in new_chunk
            tok_pat = re.compile(
                r"(?<![A-Za-z0-9_.$%])" + re.escape(res) + r"(?![A-Za-z0-9_.$])"
            )
            uses = len(tok_pat.findall(new_chunk))
            if uses == 1:
                # Safe! Only defined here, never read!
                # Preserve exact unnamed SSA numbering via a dead `add i32 0, 0` (DCE'd by opt/llc)
                indent = m.group(1)
                tail = m.group("tail")
                arg = m.group("arg")
                attrs = m.group("attrs")
                repl = (
                    f"{indent}{tail}call void @llvm.musa.async.arrive.none.phaseid(i32 {arg}){attrs}\n"
                    f"{indent}{res} = add i32 0, 0"
                )
                new_chunk = new_chunk[: m.start()] + repl + new_chunk[m.end() :]
                count += 1
        out_chunks.append(new_chunk)

    text = "".join(out_chunks)
    if count > 0 and not re.search(
        r"^declare\s+.*@llvm\.musa\.async\.arrive\.none\.phaseid\(", text, re.M
    ):
        # Insert declaration right next to @llvm.musa.async.arrive declaration
        decl_pat = re.compile(
            r"^(declare\s+i32\s+@llvm\.musa\.async\.arrive\(i32\)[^\n]*\n)", re.M
        )
        if decl_pat.search(text):
            text = decl_pat.sub(
                r"\1declare void @llvm.musa.async.arrive.none.phaseid(i32)\n",
                text,
                count=1,
            )
        else:
            text += "\ndeclare void @llvm.musa.async.arrive.none.phaseid(i32)\n"
    return text, count


def pass_pack_bf16_bst4(text: str):
    """
    Pack groups of 4 consecutive scalar `@llvm.musa.float2bfloat16` calls from the same
    `<N x i32>` (or `<N x float>`) accumulator vector within a single basic block into ONE
    `shufflevector <N x float> -> <4 x float>` + `fptrunc <4 x float> to <4 x bfloat>`,
    which `llc -mcpu=mp_31` lowers to a SINGLE hardware `MOV_BST41_DST0_BF` instruction!
    """
    count = 0
    gid = 0

    bc_pat = re.compile(
        r"^\s*(?P<dst>%[A-Za-z0-9_.$]+)\s*=\s*bitcast\s+<(?P<n>\d+)\s+x\s+i32>\s+(?P<src>%[A-Za-z0-9_.$]+)\s+to\s+<\d+\s+x\s+float>\s*$"
    )
    ext_pat = re.compile(
        r"^\s*(?P<dst>%[A-Za-z0-9_.$]+)\s*=\s*extractelement\s+<(?P<n>\d+)\s+x\s+float>\s+(?P<vec>%[A-Za-z0-9_.$]+),\s*i(?:32|64)\s+(?P<idx>\d+)\s*$"
    )
    cvt_pat = re.compile(
        r"^(?P<indent>\s*)(?P<dst>%[A-Za-z0-9_.$]+)\s*=\s*(?:tail\s+)?call\s+(?:[a-z]+\s+)*bfloat\s+@llvm\.musa\.float2bfloat16\(float\s+(?P<src>%[A-Za-z0-9_.$]+)\)(?P<attrs>[^\n]*)$"
    )
    label_pat = re.compile(r"^[A-Za-z0-9_.$]+:|^\s*\}|\bbr\b|\bswitch\b|\bret\b")

    out_chunks = []
    for is_fn, chunk in _split_functions(text):
        if not is_fn or "@llvm.musa.float2bfloat16(" not in chunk:
            out_chunks.append(chunk)
            continue

        lines = chunk.splitlines()
        # Track bitcast maps: float_vec -> (src_i32_vec, N)
        bc_map = {}
        # Track extractelement maps: f_val -> (root_vec, root_is_i32, N, idx)
        ext_map = {}
        # Scan basic blocks: collect cvt items per BB
        bb_cvts = []  # list of (line_idx, dst, root_vec, root_is_i32, N, idx, indent, bb_id)
        bb_id = 0
        for i, l in enumerate(lines):
            if label_pat.search(l):
                bb_id += 1
            mb = bc_pat.match(l)
            if mb:
                bc_map[mb.group("dst")] = (mb.group("src"), int(mb.group("n")))
                continue
            me = ext_pat.match(l)
            if me:
                vec = me.group("vec")
                n = int(me.group("n"))
                idx = int(me.group("idx"))
                if vec in bc_map:
                    root, rn = bc_map[vec]
                    ext_map[me.group("dst")] = (root, True, rn, idx)
                else:
                    ext_map[me.group("dst")] = (vec, False, n, idx)
                continue
            mc = cvt_pat.match(l)
            if mc:
                src = mc.group("src")
                if src in ext_map:
                    root, is_i32, n, idx = ext_map[src]
                    bb_cvts.append(
                        (
                            i,
                            mc.group("dst"),
                            root,
                            is_i32,
                            n,
                            idx,
                            mc.group("indent"),
                            bb_id,
                        )
                    )

        # Group by (bb_id, root_vec, N) preserving order, pack contiguous quads (k, k+1, k+2, k+3)
        insert_before = {}  # line_idx -> list of lines to insert before
        replace_line = {}  # line_idx -> new line

        j = 0
        while j + 3 < len(bb_cvts):
            q = bb_cvts[j : j + 4]
            # Check same BB, same root vec, same N, and 4 contiguous indices (k, k+1, k+2, k+3)
            if (
                len({x[7] for x in q}) == 1
                and len({x[2] for x in q}) == 1
                and len({x[4] for x in q}) == 1
                and q[1][5] == q[0][5] + 1
                and q[2][5] == q[0][5] + 2
                and q[3][5] == q[0][5] + 3
            ):
                gid += 1
                count += 1
                first_li = q[0][0]
                root, is_i32, n, k0, indent = (
                    q[0][2],
                    q[0][3],
                    q[0][4],
                    q[0][5],
                    q[0][6],
                )
                v4bf = f"%bst4_bf_{gid}"
                prep = []
                if is_i32:
                    bc_v = f"%bst4_bc_{gid}"
                    prep.append(
                        f"{indent}{bc_v} = bitcast <{n} x i32> {root} to <{n} x float>"
                    )
                    fvec = bc_v
                else:
                    fvec = root
                v4f = f"%bst4_v4f_{gid}"
                prep.append(
                    f"{indent}{v4f} = shufflevector <{n} x float> {fvec}, <{n} x float> poison, "
                    f"<4 x i32> <i32 {k0}, i32 {k0 + 1}, i32 {k0 + 2}, i32 {k0 + 3}>"
                )
                prep.append(
                    f"{indent}{v4bf} = fptrunc <4 x float> {v4f} to <4 x bfloat>"
                )
                insert_before.setdefault(first_li, []).extend(prep)
                for lane, item in enumerate(q):
                    li, dst, _, _, _, _, ind, _ = item
                    replace_line[li] = (
                        f"{ind}{dst} = extractelement <4 x bfloat> {v4bf}, i32 {lane}"
                    )
                j += 4
            else:
                j += 1

        if replace_line:
            new_lines = []
            for i, l in enumerate(lines):
                if i in insert_before:
                    new_lines.extend(insert_before[i])
                new_lines.append(replace_line.get(i, l))
            out_chunks.append("\n".join(new_lines) + "\n")
        else:
            out_chunks.append(chunk)

    return "".join(out_chunks), count


def pass_hoist_epilogue_as1(text: str):
    """
    In epilogue basic blocks where many `stcs.i16` stores do:
      %p = getelementptr inbounds i16, i16* %base, i64 OFF
      %g = addrspacecast i16* %p to i16 addrspace(1)*
    hoist `%base_as1 = addrspacecast i16* %base to i16 addrspace(1)*` ONCE per BB
    and replace `%g` with `getelementptr inbounds i16, i16 addrspace(1)* %base_as1, i32 OFF`!
    """
    count = 0
    gid = 0
    gep_pat = re.compile(
        r"^(?P<indent>\s*)(?P<dst>%[A-Za-z0-9_.$]+)\s*=\s*getelementptr inbounds i16, i16\* (?P<base>%[A-Za-z0-9_.$]+), i64 (?P<off>-?\d+)\s*$"
    )
    asc_pat = re.compile(
        r"^(?P<indent>\s*)(?P<dst>%[A-Za-z0-9_.$]+)\s*=\s*addrspacecast i16\* (?P<src>%[A-Za-z0-9_.$]+) to i16 addrspace\(1\)\*\s*$"
    )
    label_pat = re.compile(r"^[A-Za-z0-9_.$]+:|^\s*\}|\bbr\b|\bswitch\b|\bret\b")

    out_chunks = []
    for is_fn, chunk in _split_functions(text):
        if not is_fn or "addrspacecast i16*" not in chunk:
            out_chunks.append(chunk)
            continue
        lines = chunk.splitlines()
        # Split into BB line ranges
        bb_starts = [0]
        for i, l in enumerate(lines):
            if i > 0 and re.match(r"^[A-Za-z0-9_.$]+:", l):
                bb_starts.append(i)
        bb_starts.append(len(lines))

        changed = False
        new_lines = []
        for bi in range(len(bb_starts) - 1):
            b_lines = lines[bb_starts[bi] : bb_starts[bi + 1]]
            # Map local GEPs: dst -> (base, off)
            geps = {}
            base_uses = {}  # base -> list of (local_idx, asc_dst, off, indent)
            for li, l in enumerate(b_lines):
                mg = gep_pat.match(l)
                if mg:
                    geps[mg.group("dst")] = (mg.group("base"), int(mg.group("off")))
                    continue
                ma = asc_pat.match(l)
                if ma:
                    src = ma.group("src")
                    if src in geps:
                        base, off = geps[src]
                        base_uses.setdefault(base, []).append(
                            (li, ma.group("dst"), off, ma.group("indent"))
                        )
                    else:
                        base_uses.setdefault(src, []).append(
                            (li, ma.group("dst"), 0, ma.group("indent"))
                        )

            # Only hoist for bases with >= 3 addrspacecast uses in this BB
            insert_at = {}
            repl_at = {}
            for base, uses in base_uses.items():
                if len(uses) < 3:
                    continue
                # Check if base is defined inside this BB; insert right after base def or at first use
                first_li = uses[0][0]
                gid += 1
                as1_name = f"%ep_as1_{gid}"
                ind = uses[0][3]
                insert_at.setdefault(first_li, []).append(
                    f"{ind}{as1_name} = addrspacecast i16* {base} to i16 addrspace(1)*"
                )
                for li, asc_dst, off, uind in uses:
                    if off == 0:
                        repl_at[li] = (
                            f"{uind}{asc_dst} = getelementptr inbounds i16, i16 addrspace(1)* {as1_name}, i32 0"
                        )
                    else:
                        repl_at[li] = (
                            f"{uind}{asc_dst} = getelementptr inbounds i16, i16 addrspace(1)* {as1_name}, i32 {off}"
                        )
                    count += 1
                    changed = True

            if repl_at:
                for li, l in enumerate(b_lines):
                    if li in insert_at:
                        new_lines.extend(insert_at[li])
                    new_lines.append(repl_at.get(li, l))
            else:
                new_lines.extend(b_lines)

        if changed:
            out_chunks.append("\n".join(new_lines) + "\n")
        else:
            out_chunks.append(chunk)

    return "".join(out_chunks), count


def pass_tce_pipeline_s3(text: str):
    """
    Replace full-drain `@llvm.musa.sqmma.wait()` in 3-stage unrolled SQMMA K-loops
    with pipelined `@llvm.musa.tce.commit.group()` + `@llvm.musa.tce.wait.group(i32 1)`.
    Preserves exact unnamed SSA numbering by leaving any dead `%N = add i32 0, 0` in place!
    """
    count = 0
    arr_any = (
        r"(?:  (?:%[A-Za-z0-9_.$]+ = )?(?:tail )?call "
        r"(?:i32 @llvm\.musa\.async\.arrive|void @llvm\.musa\.async\.arrive\.none\.phaseid)\([^\n]+\n"
        r"(?:  %[A-Za-z0-9_.$]+ = add i32 0, 0\n)?)"
    )

    def arr_bar_call(b, grp):
        return (
            r"(?P<"
            + grp
            + r"_call>  (?:tail )?call void @llvm\.musa\.async\.arrive\.none\.phaseid\(i32 "
            + str(b)
            + r"\)[^\n]*\n)"
            r"(?P<" + grp + r"_dum>(?:  %[A-Za-z0-9_.$]+ = add i32 0, 0\n)?)"
        )

    pat = re.compile(
        r"(?P<s0_mma>  %[A-Za-z0-9_.$]+ = (?:tail )?call <128 x i32> @llvm\.musa\.sqmma\.bfmma\.m128n128k64\.mma\([^\n]+\n)"
        r"(?P<s0_nsb>" + arr_any + r")"
        r"  (?:tail )?call void @llvm\.musa\.sqmma\.wait\(\)[^\n]*\n"
        + arr_bar_call(4, "s0_emp")
        + r"(?P<s1_pre>(?:  [^\n]+\n){1,6}?)"
        r"(?P<s1_mma>  %[A-Za-z0-9_.$]+ = (?:tail )?call <128 x i32> @llvm\.musa\.sqmma\.bfmma\.m128n128k64\.mma\([^\n]+\n)"
        r"(?P<s1_nsb>" + arr_any + r")"
        r"  (?:tail )?call void @llvm\.musa\.sqmma\.wait\(\)[^\n]*\n"
        + arr_bar_call(5, "s1_emp")
        + r"(?P<s2_pre>(?:  [^\n]+\n){1,6}?)"
        r"(?P<s2_mma>  %[A-Za-z0-9_.$]+ = (?:tail )?call <128 x i32> @llvm\.musa\.sqmma\.bfmma\.m128n128k64\.mma\([^\n]+\n)"
        r"(?P<s2_nsb>" + arr_any + r")"
        r"  (?:tail )?call void @llvm\.musa\.sqmma\.wait\(\)[^\n]*\n"
        + arr_bar_call(6, "s2_emp")
    )

    def repl(m):
        nonlocal count
        count += 1
        return (
            m.group("s0_mma")
            + "  tail call void @llvm.musa.tce.commit.group()\n"
            + m.group("s0_nsb")
            + m.group("s0_emp_dum")
            + m.group("s1_pre")
            + m.group("s1_mma")
            + "  tail call void @llvm.musa.tce.commit.group()\n"
            + m.group("s1_nsb")
            + "  tail call void @llvm.musa.tce.wait.group(i32 1)\n"
            + m.group("s0_emp_call")
            + m.group("s1_emp_dum")
            + m.group("s2_pre")
            + m.group("s2_mma")
            + "  tail call void @llvm.musa.tce.commit.group()\n"
            + m.group("s2_nsb")
            + "  tail call void @llvm.musa.tce.wait.group(i32 1)\n"
            + m.group("s1_emp_call")
            + "  tail call void @llvm.musa.tce.wait.group(i32 0)\n"
            + m.group("s2_emp_call")
            + m.group("s2_emp_dum")
        )

    text = pat.sub(repl, text)
    if count > 0:
        if not re.search(r"^declare\s+.*@llvm\.musa\.tce\.commit\.group\(", text, re.M):
            text += "\ndeclare void @llvm.musa.tce.commit.group()\n"
        if not re.search(r"^declare\s+.*@llvm\.musa\.tce\.wait\.group\(", text, re.M):
            text += "declare void @llvm.musa.tce.wait.group(i32 immarg)\n"
    return text, count


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("in_ll", type=Path)
    ap.add_argument("out_ll", type=Path)
    ap.add_argument(
        "--passes",
        default="fix_smem_cast,scale_d_undef,ptr_attrs,arrive_none_phaseid,pack_bf16_bst4,hoist_epilogue_as1",
    )
    ap.add_argument("--coalesce-wait", action="store_true")
    ap.add_argument("--tme-hint", default="")
    args = ap.parse_args()

    text = args.in_ll.read_text()
    passes = [p.strip() for p in args.passes.split(",") if p.strip()]
    stats = {}

    if "fix_smem_cast" in passes:
        text, stats["fix_smem_cast"] = pass_fix_smem_cast(text)
    if "simplify_stage2_wrap" in passes:
        text, stats["simplify_stage2_wrap"] = pass_simplify_stage2_wrap(text)
    if "unroll_sqmma_kloop" in passes:
        text, stats["unroll_sqmma_kloop"] = pass_unroll_sqmma_kloop(
            text, coalesce_wait=args.coalesce_wait
        )
    if "scale_d_undef" in passes:
        text, stats["scale_d_undef"] = pass_scale_d_undef(text)
    if "ptr_attrs" in passes:
        text, stats["ptr_attrs"] = pass_ptr_attrs(text)
    if "tme_cache_hint" in passes and args.tme_hint:
        ih, oh = [int(x) for x in args.tme_hint.split(",")]
        text, stats["tme_cache_hint"] = pass_tme_cache_hint(text, ih, oh)
    if "arrive_none_phaseid" in passes:
        text, stats["arrive_none_phaseid"] = pass_arrive_none_phaseid(text)
    if "pack_bf16_bst4" in passes:
        text, stats["pack_bf16_bst4"] = pass_pack_bf16_bst4(text)
    if "hoist_epilogue_as1" in passes:
        text, stats["hoist_epilogue_as1"] = pass_hoist_epilogue_as1(text)
    if "tce_pipeline_s3" in passes:
        text, stats["tce_pipeline_s3"] = pass_tce_pipeline_s3(text)

    args.out_ll.parent.mkdir(parents=True, exist_ok=True)
    args.out_ll.write_text(text)
    print(f"[ir_opt_v2] {args.in_ll} -> {args.out_ll} | stats={stats}", flush=True)


if __name__ == "__main__":
    main()
