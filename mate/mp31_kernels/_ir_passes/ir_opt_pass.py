#!/usr/bin/env python3
# mypy: ignore-errors
"""
MTGPU (mp_31) LLVM IR (.ll) Optimization Pass Suite for TME + SQMMA BF16 GEMM kernels.

Implemented LLVM IR transforms (pure .ll -> .ll, reproducible, zero source edits):
  1. fix_smem_cast:
     Rewrites Clang's redundant `addrspace(3) -> generic 64-bit ptr -> GEP i64 -> addrspace(3)`
     roundtrips before `llvm.musa.tme.ld.tile.*` into direct 32-bit `addrspace(3)` GEPs.
  2. simplify_stage2_wrap:
     Rewrites 4-instruction 2-stage ring-buffer wrap (`icmp eq %bar, 2; zext; xor; select`)
     into algebraic `xor i32 %stage, 1` + `xor i32 %phase, %stage` so LLVM `opt` proves
     `stage_after_2 == stage_before` under 2x unrolling and LICM hoists `mul 49152`/`mul 40960`
     and all SMEM descriptor arithmetic completely out of the inner K-loop!
  3. unroll_sqmma_kloop:
     Finds every single-basic-block SQMMA K-loop (`L: ; preds = %PRE, %L`) using
     `@llvm.musa.sqmma.wait()` with countdown (`add -1`, `icmp sgt %rem, 2`) and performs
     explicit 2x LLVM IR unrolling into `guard -> fast_unrolled -> post -> tail(L)`,
     preserving all unnamed SSA register numbering.
     With `--coalesce-wait` (for Stages >= 3), also coalesces the 2 `sqmma.wait()` barriers
     into 1 barrier per 2 K-tiles (halving SQMMA drain stalls directly in `.ll`!).
  4. scale_d_undef:
     Rewrites `sqmma.*(..., <N x i32> zeroinitializer, ..., scaleD=0)` to `<N x i32> undef`.
  5. ptr_attrs:
     Adds `align 16` to non-byval global pointer args of `mtgpu_kernel` functions.
  6. tme_cache_hint:
     Rewrites `(inner, outer)` cache-hint immediates on `@llvm.musa.tme.ld.tile.3d` directly in IR.
"""

import argparse
import re
from pathlib import Path


def pass_fix_smem_cast(text: str):
    count = 0
    pat1 = re.compile(
        r"  (?P<v1>%\d+) = getelementptr inbounds %\"struct\.mutlass::bfloat16_t\", "
        r"%\"struct\.mutlass::bfloat16_t\"\* addrspacecast \(%\"struct\.mutlass::bfloat16_t\" addrspace\(3\)\* "
        r"bitcast \(\[0 x i8\] addrspace\(3\)\* (?P<sym>@[\w$.]+) to %\"struct\.mutlass::bfloat16_t\" addrspace\(3\)\*\) "
        r"to %\"struct\.mutlass::bfloat16_t\"\*\), i64 (?P<idx>%\d+)\n"
        r"  (?P<v2>%\d+) = bitcast %\"struct\.mutlass::bfloat16_t\"\* (?P=v1) to i8\*\n"
        r"  (?P<v3>%\d+) = addrspacecast i8\* (?P=v2) to i8 addrspace\(3\)\*"
    )

    def repl1(m):
        nonlocal count
        count += 1
        sym, idx, v3 = m.group("sym"), m.group("idx"), m.group("v3")
        orig = m.group(0).splitlines()
        t1, t2 = f"%smem_t1_{count}", f"%smem_t2_{count}"
        return (
            f"{orig[0]}\n{orig[1]}\n"
            f"  {t1} = trunc i64 {idx} to i32\n"
            f"  {t2} = shl nuw nsw i32 {t1}, 1\n"
            f"  {v3} = getelementptr inbounds [0 x i8], [0 x i8] addrspace(3)* {sym}, i32 0, i32 {t2}"
        )

    text = pat1.sub(repl1, text)

    pat2 = re.compile(
        r"  (?P<v1>%\d+) = getelementptr inbounds %\"struct\.mutlass::bfloat16_t\", "
        r"%\"struct\.mutlass::bfloat16_t\"\* bitcast \(i8\* getelementptr \(\[0 x i8\], \[0 x i8\]\* "
        r"addrspacecast \(\[0 x i8\] addrspace\(3\)\* (?P<sym>@[\w$.]+) to \[0 x i8\]\*\), i64 0, i64 (?P<off>\d+)\) "
        r"to %\"struct\.mutlass::bfloat16_t\"\*\), i64 (?P<idx>%\d+)\n"
        r"  (?P<v2>%\d+) = bitcast %\"struct\.mutlass::bfloat16_t\"\* (?P=v1) to i8\*\n"
        r"  (?P<v3>%\d+) = addrspacecast i8\* (?P=v2) to i8 addrspace\(3\)\*"
    )

    def repl2(m):
        nonlocal count
        count += 1
        sym, off, idx, v3 = (
            m.group("sym"),
            m.group("off"),
            m.group("idx"),
            m.group("v3"),
        )
        orig = m.group(0).splitlines()
        t1, t2, t3 = f"%smem_t1_{count}", f"%smem_t2_{count}", f"%smem_off_{count}"
        return (
            f"{orig[0]}\n{orig[1]}\n"
            f"  {t1} = trunc i64 {idx} to i32\n"
            f"  {t2} = shl nuw nsw i32 {t1}, 1\n"
            f"  {t3} = add nuw nsw i32 {t2}, {off}\n"
            f"  {v3} = getelementptr inbounds [0 x i8], [0 x i8] addrspace(3)* {sym}, i32 0, i32 {t3}"
        )

    text = pat2.sub(repl2, text)

    # Pattern 3: Inline ConstantExpr addrspacecast(getelementptr [inbounds] ([0 x i8], [0 x i8]* addrspacecast ([0 x i8] addrspace(3)* @sym to [0 x i8]*), i64 0, i64 OFF) to i8 addrspace(3)*)
    # Emitted by Clang on ALL compile-time-constant TME loads in static-stage-unrolled kernels (mutlass v4)!
    pat3 = re.compile(
        r"i8 addrspace\(3\)\* addrspacecast \(i8\* getelementptr(?: inbounds)? \(\[0 x i8\], \[0 x i8\]\* "
        r"addrspacecast \(\[0 x i8\] addrspace\(3\)\* (?P<sym>@[\w$.]+) to \[0 x i8\]\*\), i64 0, i64 (?P<off>\d+)\) "
        r"to i8 addrspace\(3\)\*\)"
    )

    def repl3(m):
        nonlocal count
        count += 1
        sym, off = m.group("sym"), m.group("off")
        return f"i8 addrspace(3)* getelementptr inbounds ([0 x i8], [0 x i8] addrspace(3)* {sym}, i32 0, i32 {off})"

    text = pat3.sub(repl3, text)
    return text, count


def pass_scale_d_undef(text: str):
    """
    When SQMMA has scale_d == 0 (ScaleOut::Zero), the input accumulator C operand is ignored by hardware.
    Rewriting `zeroinitializer` OR any live SSA vector `%v` (e.g., cross-tile persistent-loop PHI) to `undef`
    lets LLVM opt DCE dead 128-reg PHIs and break false register live ranges across epilogue/scheduler!
    """
    count = 0
    pat = re.compile(
        r"(@llvm\.musa\.sqmma\.[\w.]+\(.+?, <(\d+) x i32> )(?:zeroinitializer|%[A-Za-z0-9_.$]+)"
        r"(, i32 \d+, i32 \d+, i32 \d+, i32 \d+, i32 )0(, i32 \d+, i32 \d+, i32 \d+, i32 \d+\))"
    )

    def repl(m):
        nonlocal count
        count += 1
        return f"{m.group(1)}undef{m.group(3)}0{m.group(4)}"

    text = pat.sub(repl, text)
    return text, count


def pass_ptr_attrs(text: str):
    count = 0
    out_lines = []
    for line in text.splitlines():
        if line.startswith("define ") and "mtgpu_kernel" in line:
            new_line, n = re.subn(
                r'((?:%"struct\.mutlass::bfloat16_t"|bfloat|i16|i8)\* noalias (?:nocapture )?noundef)(?! align)',
                r"\1 align 16",
                line,
            )
            count += n
            line = new_line
        out_lines.append(line)
    return "\n".join(out_lines) + "\n", count


def pass_tme_cache_hint(text: str, inner_hint: int, outer_hint: int):
    """Rewrite (inner, outer) CacheHint immediates on @llvm.musa.tme.ld.tile.3d."""
    count = 0
    pat = re.compile(
        r"(@llvm\.musa\.tme\.ld\.tile\.3d\(.*, i32 128, i32 )\d+(, i32 )\d+(, i32 \d+\))"
    )

    def repl(m):
        nonlocal count
        count += 1
        return f"{m.group(1)}{inner_hint}{m.group(2)}{outer_hint}{m.group(3)}"

    text = pat.sub(repl, text)
    return text, count


def pass_simplify_stage2_wrap(text: str):
    """
    Replace 2-stage ring-buffer wrap:
      %C = icmp eq i32 %BAR, 2     (where %BAR = add i32 %ST, 1 and %ST in {0,1})
      %Z = zext i1 %C to i32
      %P2 = xor i32 %P, %Z
      %S2 = select i1 %C, i32 0, i32 %BAR
    with algebraic XOR (keeps %C/%Z numbering intact as dead code for opt DCE, rewrites %P2/%S2!):
      %P2 = xor i32 %P, %ST
      %S2 = xor i32 %ST, 1
    This allows LLVM opt to prove `stage_after_2 == stage_before` under 2x unrolling and LICM-hoist
    all `mul 49152`/`mul 40960` and SMEM descriptors completely out of the inner K-loop!
    """
    # Track `%BAR = add i32 %ST, 1` per function
    count = 0
    lines = text.splitlines()
    bar_to_st = {}
    out = []
    i = 0
    n = len(lines)
    while i < n:
        l = lines[i]
        if l.startswith("define "):
            bar_to_st = {}
        m_add = re.match(
            r"^\s+(%[A-Za-z0-9_.$]+)\s*=\s*add(?:\s+nuw|\s+nsw)*\s+i32\s+(%[A-Za-z0-9_.$]+),\s*1\s*$",
            l,
        )
        if m_add:
            bar_to_st[m_add.group(1)] = m_add.group(2)

        if i + 3 < n:
            m_cmp = re.match(
                r"^\s+(%[A-Za-z0-9_.$]+)\s*=\s*icmp eq i32 (%[A-Za-z0-9_.$]+),\s*2\s*$",
                lines[i],
            )
            if m_cmp and m_cmp.group(2) in bar_to_st:
                cvar, bar = m_cmp.group(1), m_cmp.group(2)
                st = bar_to_st[bar]
                m_z = re.match(
                    rf"^\s+(%[A-Za-z0-9_.$]+)\s*=\s*zext i1 {re.escape(cvar)} to i32\s*$",
                    lines[i + 1],
                )
                if m_z:
                    zvar = m_z.group(1)
                    m_x = re.match(
                        rf"^\s+(%[A-Za-z0-9_.$]+)\s*=\s*xor i32 (%[A-Za-z0-9_.$]+),\s*{re.escape(zvar)}\s*$",
                        lines[i + 2],
                    )
                    m_s = re.match(
                        rf"^\s+(%[A-Za-z0-9_.$]+)\s*=\s*select i1 {re.escape(cvar)}, i32 0, i32 {re.escape(bar)}\s*$",
                        lines[i + 3],
                    )
                    if m_x and m_s:
                        p2, p1 = m_x.group(1), m_x.group(2)
                        s2 = m_s.group(1)
                        # Preserve cvar/zvar definitions for SSA numbering (dead -> opt removes), rewrite p2 & s2!
                        out.append(lines[i])
                        out.append(lines[i + 1])
                        out.append(f"  {p2} = xor i32 {p1}, {st}")
                        out.append(f"  {s2} = xor i32 {st}, 1")
                        count += 1
                        i += 4
                        continue
        out.append(l)
        i += 1
    return "\n".join(out) + "\n", count


def _replace_ssa_tokens(line: str, mapping: dict[str, str]) -> str:
    if not mapping:
        return line
    return re.sub(
        r"%[A-Za-z0-9_.$]+", lambda m: mapping.get(m.group(0), m.group(0)), line
    )


def _unroll_sqmma_wait_in_fn(
    fn_text: str, unroll_k: int, coalesce_wait: bool, split_bb: bool, uid_start: int
):
    """
    Unroll single-BB countdown SQMMA K-loops (`@llvm.musa.sqmma.wait()`, `add nsw %rem, -1`, `icmp sgt %rem, 2`)
    by `unroll_k` (typically 2).
    """
    if unroll_k < 2:
        return fn_text, 0, uid_start

    lines = fn_text.splitlines()
    if not lines or "mtgpu_kernel" not in lines[0]:
        return fn_text, 0, uid_start

    bb_pat = re.compile(r"^([A-Za-z0-9_.$]+):\s*;\s*preds\s*=\s*(.+)$")
    blocks = []
    cur_label, cur_hdr, cur_body = None, None, []
    fn_prefix = [lines[0]]
    fn_suffix = lines[-1]
    for line in lines[1:-1]:
        m = bb_pat.match(line)
        if m:
            blocks.append([cur_label, cur_hdr, cur_body])
            cur_label, cur_hdr, cur_body = m.group(1), line, []
        else:
            cur_body.append(line)
    blocks.append([cur_label, cur_hdr, cur_body])

    uid = uid_start
    transformed = 0
    new_blocks = []
    pre_patches = {}
    exit_patches = {}

    phi_re = re.compile(
        r"^\s+(%[A-Za-z0-9_.$]+)\s*=\s*phi\s+(.+?)\s+\[\s*([^,\]]+),\s*%([A-Za-z0-9_.$]+)\s*\],\s*\[\s*([^,\]]+),\s*%([A-Za-z0-9_.$]+)\s*\]\s*$"
    )
    def_pat = re.compile(r"^\s+(%[A-Za-z0-9_.$]+)\s*=")

    for lbl, hdr, body in blocks:
        if lbl is None or hdr is None:
            new_blocks.append([lbl, hdr, body])
            continue
        m_hdr = bb_pat.match(hdr)
        preds = [p.strip().lstrip("%") for p in m_hdr.group(2).split(",")]
        if len(preds) != 2 or lbl not in preds:
            new_blocks.append([lbl, hdr, body])
            continue
        pre_lbl = preds[0] if preds[1] == lbl else preds[1]

        body_str = "\n".join(body)
        if (
            "@llvm.musa.sqmma." not in body_str
            or "@llvm.musa.sqmma.wait()" not in body_str
        ):
            new_blocks.append([lbl, hdr, body])
            continue

        non_empty = [l for l in body if l.strip()]
        term = non_empty[-1]
        m_br = re.match(
            rf"^\s+br i1 (%[A-Za-z0-9_.$]+), label %{re.escape(lbl)}, label %([A-Za-z0-9_.$]+)(?:, !llvm\.loop !\d+)?\s*$",
            term,
        )
        if not m_br:
            new_blocks.append([lbl, hdr, body])
            continue
        br_cond_var, exit_lbl = m_br.group(1), m_br.group(2)

        phis = []
        insts = []
        ok_phis = True
        for l in non_empty[:-1]:
            if " = phi " in l:
                mp = phi_re.match(l)
                if not mp:
                    ok_phis = False
                    break
                pvar, pty, v1, b1, v2, b2 = mp.groups()
                if b1 == lbl and b2 == pre_lbl:
                    phis.append((pvar, pty.strip(), v1.strip(), v2.strip()))
                elif b2 == lbl and b1 == pre_lbl:
                    phis.append((pvar, pty.strip(), v2.strip(), v1.strip()))
                else:
                    ok_phis = False
                    break
            else:
                insts.append(l)

        if not ok_phis or not phis:
            new_blocks.append([lbl, hdr, body])
            continue

        # Match countdown: `%br_cond = icmp sgt i32 %rem_phi, 2` where `%rem_next = add nsw i32 %rem_phi, -1`
        icmp_line = None
        for l in reversed(insts):
            if l.lstrip().startswith(f"{br_cond_var} = icmp sgt i32 "):
                icmp_line = l
                break
        if not icmp_line:
            new_blocks.append([lbl, hdr, body])
            continue
        m_cmp = re.match(
            r"^\s+%[A-Za-z0-9_.$]+\s*=\s*icmp sgt i32 (%[A-Za-z0-9_.$]+),\s*2\s*$",
            icmp_line,
        )
        if not m_cmp:
            new_blocks.append([lbl, hdr, body])
            continue
        rem_phi_var = m_cmp.group(1)
        rem_phi_entries = [p for p in phis if p[0] == rem_phi_var]
        if len(rem_phi_entries) != 1:
            new_blocks.append([lbl, hdr, body])
            continue
        _, _, rem_back_var, rem_init_val = rem_phi_entries[0]

        body_defs = [def_pat.match(l).group(1) for l in insts if def_pat.match(l)]

        # Optional coalesce_wait (only safe when Stages >= 3: detected by `add i32 %st, 4` for release barrier!)
        wait_idx = None
        rel_bar_idx = None
        rel_arr_idx = None
        if coalesce_wait:
            for idx_i, l in enumerate(insts):
                if "@llvm.musa.sqmma.wait()" in l:
                    wait_idx = idx_i
                    break
            if wait_idx is not None and wait_idx + 2 < len(insts):
                if (
                    re.search(
                        r"add\s+i32\s+%[A-Za-z0-9_.$]+,\s*4\s*$", insts[wait_idx + 1]
                    )
                    and "@llvm.musa.async.arrive(" in insts[wait_idx + 2]
                ):
                    rel_bar_idx = wait_idx + 1
                    rel_arr_idx = wait_idx + 2
        do_coal = (
            coalesce_wait
            and (wait_idx is not None)
            and (rel_bar_idx is not None)
            and (rel_arr_idx is not None)
        )

        uid += 1
        tag = f"squ{uid}"
        guard_lbl = f"{tag}_guard"
        fast_lbl = f"{tag}_fast"
        post_lbl = f"{tag}_post"
        use_split = split_bb and (not do_coal) and (unroll_k >= 2)
        first_fast_lbl = f"{tag}_s0" if use_split else fast_lbl
        last_fast_lbl = f"{tag}_s{unroll_k - 1}" if use_split else fast_lbl

        # Original loop runs `rem_init - 1` iterations (rem = rem_init, ..., 2; exits after rem == 2 -> rem_next == 1).
        # So `unroll_k` iterations can execute iff `rem > unroll_k` (i.e., `rem >= unroll_k + 1`).
        guard_body = [
            f"  %{tag}_g_ok = icmp sgt i32 {rem_init_val}, {unroll_k}",
            f"  br i1 %{tag}_g_ok, label %{first_fast_lbl}, label %{lbl}",
            "",
        ]

        fast_phi_names = {
            pvar: f"%{tag}_phi_{pi}" for pi, (pvar, _, _, _) in enumerate(phis)
        }
        cur_vals = {pvar: fast_phi_names[pvar] for (pvar, _, _, _) in phis}
        step_chunks = []
        deferred_rels = []
        last_step_map = None

        for u in range(unroll_k):
            step_map = dict(cur_vals)
            for dv in body_defs:
                step_map[dv] = f"%{tag}_s{u}_{dv.lstrip('%')}"

            chunk = []
            for idx_i, raw_l in enumerate(insts):
                if raw_l is icmp_line:
                    continue
                cloned = _replace_ssa_tokens(raw_l, step_map)
                if (
                    do_coal
                    and u < unroll_k - 1
                    and idx_i in (wait_idx, rel_bar_idx, rel_arr_idx)
                ):
                    if idx_i in (rel_bar_idx, rel_arr_idx):
                        deferred_rels.append(cloned)
                    continue
                if do_coal and u == unroll_k - 1 and idx_i == wait_idx:
                    chunk.append(cloned)  # single sqmma.wait() for all U steps
                    chunk.extend(deferred_rels)
                    continue
                chunk.append(cloned)

            step_chunks.append(chunk)
            cur_vals = {pvar: step_map.get(bval, bval) for (pvar, _, bval, _) in phis}
            last_step_map = step_map

        rem_after_u = cur_vals[rem_phi_var]
        phi_lines = [
            f"  {fast_phi_names[pvar]} = phi {pty} [ {cur_vals[pvar]}, %{last_fast_lbl} ], [ {ival}, %{guard_lbl} ]"
            for pi, (pvar, pty, bval, ival) in enumerate(phis)
        ]

        post_body = [
            f"  %{tag}_p_rem = icmp sgt i32 {rem_after_u}, 1",
            f"  br i1 %{tag}_p_rem, label %{lbl}, label %{exit_lbl}",
            "",
        ]

        updated_tail_body = []
        for l in body:
            if " = phi " in l:
                mp = phi_re.match(l)
                pvar, pty, v1, b1, v2, b2 = mp.groups()
                bval, ival = (
                    (v1.strip(), v2.strip()) if b1 == lbl else (v2.strip(), v1.strip())
                )
                updated_tail_body.append(
                    f"  {pvar} = phi {pty.strip()} [ {bval}, %{lbl} ], [ {ival}, %{guard_lbl} ], [ {cur_vals[pvar]}, %{post_lbl} ]"
                )
            else:
                updated_tail_body.append(l)

        new_tail_hdr = f"{lbl}:                                              ; preds = %{guard_lbl}, %{post_lbl}, %{lbl}"

        new_blocks.append(
            [
                guard_lbl,
                f"{guard_lbl}:                                    ; preds = %{pre_lbl}",
                guard_body,
            ]
        )
        if use_split:
            for u in range(unroll_k):
                slbl = f"{tag}_s{u}"
                sbody = []
                if u == 0:
                    sbody.extend(phi_lines)
                    shdr = f"{slbl}:                                     ; preds = %{guard_lbl}, %{last_fast_lbl}"
                else:
                    shdr = f"{slbl}:                                     ; preds = %{tag}_s{u - 1}"
                sbody.extend(step_chunks[u])
                if u < unroll_k - 1:
                    sbody.append(f"  br label %{tag}_s{u + 1}")
                else:
                    sbody.append(
                        f"  %{tag}_f_ok = icmp sgt i32 {rem_after_u}, {unroll_k}"
                    )
                    sbody.append(
                        f"  br i1 %{tag}_f_ok, label %{first_fast_lbl}, label %{post_lbl}"
                    )
                sbody.append("")
                new_blocks.append([slbl, shdr, sbody])
        else:
            fast_body = list(phi_lines)
            for chunk in step_chunks:
                fast_body.extend(chunk)
            fast_body.append(f"  %{tag}_f_ok = icmp sgt i32 {rem_after_u}, {unroll_k}")
            fast_body.append(
                f"  br i1 %{tag}_f_ok, label %{fast_lbl}, label %{post_lbl}"
            )
            fast_body.append("")
            new_blocks.append(
                [
                    fast_lbl,
                    f"{fast_lbl}:                                     ; preds = %{guard_lbl}, %{fast_lbl}",
                    fast_body,
                ]
            )

        new_blocks.append(
            [
                post_lbl,
                f"{post_lbl}:                                     ; preds = %{last_fast_lbl}",
                post_body,
            ]
        )
        new_blocks.append([lbl, new_tail_hdr, updated_tail_body])

        pre_patches.setdefault(pre_lbl, []).append((lbl, guard_lbl))
        exit_patches.setdefault(exit_lbl, []).append((lbl, post_lbl, last_step_map))
        transformed += 1

    for blk in new_blocks:
        lbl, hdr, body = blk
        if lbl in pre_patches:
            for old_l, g_lbl in pre_patches[lbl]:
                for i in range(len(body)):
                    if f"label %{old_l}" in body[i]:
                        body[i] = re.sub(
                            rf"label %{re.escape(old_l)}\b", f"label %{g_lbl}", body[i]
                        )

    for blk in new_blocks:
        lbl, hdr, body = blk
        if lbl in exit_patches:
            for old_l, p_lbl, lmap in exit_patches[lbl]:
                if hdr:
                    blk[1] = f"{hdr}, %{p_lbl}"
                for i in range(len(body)):
                    if " = phi " in body[i] and f", %{old_l} ]" in body[i]:
                        m_in = re.search(
                            rf"\[\s*([^,\]]+),\s*%{re.escape(old_l)}\s*\]", body[i]
                        )
                        if m_in:
                            orig_v = m_in.group(1).strip()
                            mapped_v = lmap.get(orig_v, orig_v)
                            body[i] = body[i].rstrip() + f", [ {mapped_v}, %{p_lbl} ]"

    out = list(fn_prefix)
    for lbl, hdr, body in new_blocks:
        if hdr is not None:
            out.append(hdr)
        out.extend(body)
    out.append(fn_suffix)
    return "\n".join(out), transformed, uid


def pass_unroll_sqmma_kloop(
    text: str, unroll_k: int, coalesce_wait: bool, split_bb: bool = False
):
    out_parts = []
    pos = 0
    total_loops = 0
    uid = 0
    while True:
        idx = text.find("\ndefine ", pos)
        if idx == -1:
            if pos == 0 and text.startswith("define "):
                idx = 0
            else:
                out_parts.append(text[pos:])
                break
        else:
            out_parts.append(text[pos : idx + 1])
            idx += 1
        end = text.find("\n}\n", idx)
        if end == -1:
            out_parts.append(text[idx:])
            break
        fn_text = text[idx : end + 2]
        new_fn, n_tr, uid = _unroll_sqmma_wait_in_fn(
            fn_text, unroll_k, coalesce_wait, split_bb, uid
        )
        total_loops += n_tr
        out_parts.append(new_fn + "\n")
        pos = end + 3
    return "".join(out_parts), total_loops


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("in_ll")
    ap.add_argument("out_ll")
    ap.add_argument(
        "--passes",
        default="fix_smem_cast,scale_d_undef,ptr_attrs",
        help="Comma-separated: fix_smem_cast,simplify_stage2_wrap,unroll_sqmma_kloop,scale_d_undef,ptr_attrs,tme_cache_hint",
    )
    ap.add_argument("--unroll-k", type=int, default=2)
    ap.add_argument(
        "--coalesce-wait",
        action="store_true",
        help="With unroll_sqmma_kloop (Stages>=3): coalesce 2 sqmma.wait() into 1 per 2 K-tiles",
    )
    ap.add_argument(
        "--split-bb",
        action="store_true",
        help="With unroll_sqmma_kloop: keep 1 sqmma.wait() per basic block (s0 -> br s1 -> br s0) to avoid MTGPU llc multi-wait bug",
    )
    ap.add_argument(
        "--tme-hints",
        default="1,1",
        help="inner,outer CacheHint ints (0=NONE,1=ONCE,2=NORMAL,3=PERSIST)",
    )
    args = ap.parse_args()

    text = Path(args.in_ll).read_text()
    stats = {}
    for p in [x.strip() for x in args.passes.split(",") if x.strip()]:
        if p == "fix_smem_cast":
            text, stats[p] = pass_fix_smem_cast(text)
        elif p == "simplify_stage2_wrap":
            text, stats[p] = pass_simplify_stage2_wrap(text)
        elif p == "unroll_sqmma_kloop":
            text, stats[p] = pass_unroll_sqmma_kloop(
                text, args.unroll_k, args.coalesce_wait, args.split_bb
            )
        elif p == "scale_d_undef":
            text, stats[p] = pass_scale_d_undef(text)
        elif p == "ptr_attrs":
            text, stats[p] = pass_ptr_attrs(text)
        elif p == "tme_cache_hint":
            ih, oh = [int(x) for x in args.tme_hints.split(",")]
            text, stats[p] = pass_tme_cache_hint(text, ih, oh)
        else:
            raise ValueError(f"Unknown pass: {p}")

    Path(args.out_ll).write_text(text)
    print(f"[ir_opt_pass] {args.in_ll} -> {args.out_ll} | stats={stats}", flush=True)


if __name__ == "__main__":
    main()
