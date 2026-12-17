"""Pure MUSA C++ & LLVM IR BF16 GEMM library for MTT S5000 (MP31).

Provides two zero-spill (`0 B` local spill) pure-source BF16 GEMM engines:
  - :func:`bf16_gemm_mp31`: Grand-unified 19-TU / 174-kernel general BF16 GEMM
    covering TN, NN, and NT layouts, standard & non-aligned/MoE/LoRA shapes, and
    arbitrary odd dimensions via automatic 16B zero-pad fallback.
  - :func:`bf16_dense_gemm_v2_mp31`: Single-TU constant-barrier S3 u6 dense &
    LM-head BF16 GEMM specialist supporting ``beta = 0`` and ``beta = 1``
    deterministic 128-bit reduction.
"""

from __future__ import annotations

import concurrent.futures
import ctypes
import fcntl
import functools
import os
import re
import shlex
import shutil
import sys
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch

from mate.api_logging import mate_api

from ._toolchain import (
    discover_musa_toolchain,
    find_csrc_root,
    find_mutlass_include,
    get_cache_dir,
    hash_files_and_flags,
    link_dev_and_host_objects,
    parse_mtgpu_metadata,
    run_checked,
)

_BASE_LLC = "--mtgpu-alloc-shared-memory-from-zero"
_OPT_FULL = "-passes=function(sccp,gvn,instcombine,loop-mssa(licm),simplifycfg,adce)"
_OPT_LITE = "-passes=function(sccp,instcombine,adce)"
_OPT_COMB = "-passes=function(instcombine,early-cse,gvn,dce)"
_ONCE = "mute::TME::CacheHint::CACHE_ONCE"
_NORM = "mute::TME::CacheHint::CACHE_NORMAL"

_IR_RAW_V2 = (
    "fix_smem_cast,scale_d_undef,ptr_attrs,arrive_none_phaseid,"
    "pack_bf16_bst4,hoist_epilogue_as1,tme_prefetch_zero"
)
_IR_RAW_S3_PF64 = (
    "fix_smem_cast,scale_d_undef,ptr_attrs,arrive_none_phaseid,"
    "pack_bf16_bst4,hoist_epilogue_as1"
)
_IR_MUT_384_V2_NN = (
    "remat_mutlass_384,fold_mutlass_epilogue,hoist_mutlass_as1,"
    "tme_prefetch_64,fold_mutlass_row_step,store_plain"
)
_IR_MUT_K9 = (
    "fix_smem_cast,simplify_stage2_wrap,scale_d_undef,ptr_attrs,"
    "hoist_mutlass_as1,tme_prefetch_zero,store_stwt"
)
_IR_EPI_CLEAN = "fix_smem_cast,scale_d_undef,ptr_attrs"
_IR_SK_192 = (
    "fix_smem_cast,scale_d_undef,ptr_attrs,pack_bf16_bst4,"
    "arrive_none_phaseid,hoist_epilogue_as1,tme_prefetch_zero"
)

_HF = " --mtgpu-enable-hg-fence-opt=true"
_LH = " --mtgpu-enable-load-hidden=true"
_TO = " --mtgpu-tiny-offset-hint=true --mtgpu-enable-lsu-imm-offset=true"
_FULL = _HF + _LH + _TO

_K34_BASE = (
    "--mtgpu-use-sl=true --mtgpu-combine-fop-instr=true "
    "--mtgpu-enable-machine-sink=true --mtgpu-disable-coalesce-to-wide-rc=true "
    "--mtgpu-enable-slsr=false --enable-deferred-spilling=true --mtgpu-reserve-sl01=false "
    "--mtgpu-group-dim=true --mtgpu-if-convert=true"
)
_K34_TN = (
    _K34_BASE
    + " --mtgpu-early-alloc-shared-for-imm=true --mtgpu-load-cluster-mutation=false"
    " --mtgpu-enable-postra-sched=true"
)
_EPI_S4_BASE = (
    "--mtgpu-sqmma-sl-opt=false --mtgpu-enable-postra-sched=true "
    "--mtgpu-combine-fop-instr=true --mtgpu-early-alloc-shared-for-imm=true "
    "--mtgpu-store-cluster-mutation=false --mtgpu-memory-sched-mutation=false"
)
_S3_BASE = (
    "--mtgpu-sqmma-sl-opt=false --mtgpu-combine-fop-instr=true "
    "--mtgpu-enable-postra-sched=true --mtgpu-if-convert=true "
    "--mtgpu-disable-coalesce-to-wide-rc=true --mtgpu-early-alloc-shared-for-imm=true "
    "--mtgpu-enable-max-ilp-scheduling-strategy=true --mtgpu-memory-sched-mutation=false"
)
_S2_BASE = (
    "--mtgpu-sqmma-sl-opt=false --mtgpu-enable-postra-sched=true "
    "--mtgpu-if-convert=true --mtgpu-disable-coalesce-to-wide-rc=true "
    "--mtgpu-combine-fop-instr=true --mtgpu-early-alloc-shared-for-imm=true "
    "--mtgpu-schedule-metric-bias=100 --mtgpu-memory-sched-mutation=false"
)
_SK_ULTRA_LLC = (
    "--mtgpu-combine-fop-instr=true --mtgpu-enable-postra-sched=true "
    "--mtgpu-if-convert=true --mtgpu-disable-coalesce-to-wide-rc=true "
    "--mtgpu-early-alloc-shared-for-imm=true"
)
_SK_ULTRA_ILP = (
    _SK_ULTRA_LLC
    + " --mtgpu-sqmma-sl-opt=false --mtgpu-enable-max-ilp-scheduling-strategy=true"
    " --mtgpu-memory-sched-mutation=false" + _FULL
)
_SK_SMALL_LLC = (
    "--mtgpu-combine-fop-instr=true --mtgpu-enable-postra-sched=true "
    "--mtgpu-early-alloc-shared-for-imm=true"
)
_SK_SMALL_ILP = (
    _SK_SMALL_LLC
    + " --mtgpu-sqmma-sl-opt=false --mtgpu-enable-max-ilp-scheduling-strategy=true"
    " --mtgpu-memory-sched-mutation=false" + _FULL
)
_DPSK_BASE_LLC = (
    "--mtgpu-licm=false --mtgpu-use-sl=true --mtgpu-combine-fop-instr=true "
    "--mtgpu-enable-postra-sched=true --mtgpu-early-alloc-shared-for-imm=true "
    "--mtgpu-control-flow-mode=0 --mtgpu-enable-const-calc=true"
)
_DPSK_G2_LLC = _DPSK_BASE_LLC + _LH + _HF + _TO
_DENSE_V2_LLC_DPSK = _BASE_LLC + " " + _DPSK_BASE_LLC + _FULL
_DENSE_V2_LLC_RED = (
    f"{_BASE_LLC} --mtgpu-enable-postra-sched=true --mtgpu-combine-fop-instr=true "
    f"--mtgpu-combine-fadd-with-burst=true{_FULL}"
)


def _grand_tu_specs(src_root: Path) -> List[Tuple[Any, ...]]:
    raw_dir = src_root / "baremetal"
    epi_dir = src_root / "epilogue"
    mut_dir = src_root / "mutlass"
    return [
        (
            "raw_tu1a_clean",
            "raw",
            raw_dir / "tu_256x256_s3.mu",
            ["-DRAW_DP_NS=raw_clean"],
            _IR_RAW_V2,
            _OPT_FULL,
            "fold_raw_epilogue,store_plain",
            "--mtgpu-enable-postra-sched=true --mtgpu-if-convert=true "
            "--mtgpu-disable-coalesce-to-wide-rc=true --mtgpu-early-alloc-shared-for-imm=true "
            "--mtgpu-skip-minreg-sched-when-rp-inc=true --mtgpu-dce-in-ra=true "
            "--mtgpu-enable-const-calc=true",
            None,
            False,
        ),
        (
            "raw_tu1b_fop",
            "raw",
            raw_dir / "tu_256x256_s3.mu",
            ["-DRAW_DP_NS=raw_fop"],
            _IR_RAW_V2,
            _OPT_FULL,
            "fold_raw_epilogue,store_plain,tme_prefetch_64",
            "--mtgpu-combine-fop-instr=true --mtgpu-enable-postra-sched=true "
            "--mtgpu-if-convert=true --mtgpu-disable-coalesce-to-wide-rc=true "
            "--mtgpu-early-alloc-shared-for-imm=true "
            "--mtgpu-enable-max-ilp-scheduling-strategy=true",
            None,
            False,
        ),
        (
            "mut_k3_a13",
            "mut_a13",
            mut_dir / "cfg_v3.mu",
            shlex.split(
                f"-DCFG_FN=launch_k3_v3_384x256_s2_a13_pf64 -DTM=384 -DTN=256 -DTK=64 "
                f"-DIM=128 -DIN=128 -DAM=3 -DAN=2 -DST=2 -DHINT_A={_ONCE} -DHINT_B={_NORM}"
            ),
            _IR_MUT_384_V2_NN,
            None,
            "",
            _K34_TN,
            None,
            False,
        ),
        (
            "mut_k4",
            "mut",
            mut_dir / "cfg_v3.mu",
            shlex.split(
                f"-DCFG_FN=launch_k4_v3_384x256_s2_nn -DTM=384 -DTN=256 -DTK=64 "
                f"-DIM=128 -DIN=128 -DAM=3 -DAN=2 -DST=2 -DHINT_A={_NORM} -DHINT_B={_NORM}"
            ),
            _IR_MUT_384_V2_NN,
            None,
            "",
            _K34_BASE,
            None,
            False,
        ),
        (
            "mut_k9",
            "mut",
            mut_dir / "cfg_v4.mu",
            shlex.split(
                f"-DCFG_FN=launch_k9_v4_320x256_s2_on -DTM=320 -DTN=256 -DTK=64 "
                f"-DIM=64 -DIN=128 -DAM=5 -DAN=1 -DST=2 -DHINT_A={_ONCE} -DHINT_B={_NORM}"
            ),
            _IR_MUT_K9,
            _OPT_FULL,
            "",
            "--mtgpu-combine-fop-instr=true --mtgpu-enable-postra-sched=true "
            "--mtgpu-group-dim=true --mtgpu-early-alloc-shared-for-imm=true",
            None,
            False,
        ),
        (
            "epi_256x256x32_s4",
            "raw",
            epi_dir / "tu_ws_256x256x32_s4_tme.mu",
            [],
            _IR_EPI_CLEAN,
            _OPT_FULL,
            "",
            _EPI_S4_BASE + _FULL,
            None,
            True,
        ),
        (
            "sk_192x256_s3",
            "sk_mut",
            raw_dir / "tu_w1_192x256_s3_6c.mu",
            [],
            _IR_SK_192,
            _OPT_FULL,
            "",
            "--mtgpu-combine-fop-instr=true --mtgpu-enable-postra-sched=true "
            "--mtgpu-group-dim=true --mtgpu-early-alloc-shared-for-imm=true "
            "--mtgpu-memory-sched-mutation=false --mtgpu-enable-const-calc=true",
            None,
            False,
        ),
        (
            "sk_dpsk_allrem",
            "sk_raw",
            raw_dir / "tu_w3d_dpsk_allrem_shared.mu",
            [],
            _IR_RAW_V2 + ",store_plain,tme_prefetch_64",
            _OPT_LITE,
            "",
            _DPSK_BASE_LLC,
            None,
            False,
        ),
        (
            "epi_w2_s3_serp",
            "raw",
            epi_dir / "tu_w2_s3_256_refine.mu",
            [],
            _IR_RAW_S3_PF64,
            _OPT_FULL,
            "fold_raw_epilogue,store_plain",
            _S3_BASE + _FULL + " --mtgpu-exper-high-latency-sched=true",
            [
                (
                    r"ELi2ELb0ELb1ELi2ELi3ELi1ELi1ELi64E",
                    _S3_BASE + _FULL + " --mtgpu-exper-high-latency-sched=true",
                ),
                (r"ELi2ELb0ELb1ELi1ELi3ELi1ELi1ELi64E", _S3_BASE),
            ],
            False,
        ),
        (
            "epi_w2_s4_serp",
            "raw",
            epi_dir / "tu_w2_s4_256x256x32_tme_serp.mu",
            [],
            _IR_EPI_CLEAN,
            _OPT_FULL,
            "",
            _EPI_S4_BASE + " --mtgpu-enable-max-ilp-scheduling-strategy=true",
            [
                (
                    r"ELi4ELb1ELb1ELi1ELi1ELi1ELi3ELi64E",
                    _EPI_S4_BASE + " --mtgpu-enable-max-ilp-scheduling-strategy=true",
                ),
                (
                    r"ELi4ELb0ELb1ELi1ELi3ELi1ELi1ELi64E",
                    _EPI_S4_BASE
                    + " --mtgpu-enable-max-ilp-scheduling-strategy=true"
                    + _FULL
                    + " --mtgpu-schedule-metric-bias=50",
                ),
            ],
            True,
        ),
        (
            "epi_w2_s2_320_serp",
            "raw",
            epi_dir / "tu_w2_s2_256x320x64_tme_serp.mu",
            [],
            _IR_EPI_CLEAN,
            _OPT_FULL,
            "",
            _S2_BASE,
            None,
            False,
        ),
        (
            "sk_w2_256_ultra",
            "sk_raw",
            raw_dir / "tu_w2_256x256_s3_ultra.mu",
            [],
            _IR_EPI_CLEAN,
            _OPT_FULL,
            "",
            _SK_ULTRA_LLC,
            [
                (r"ELi2ELb0ELb1ELi1ELi1ELi1ELi1ELi0E", _SK_ULTRA_LLC),
                (r"ELi2ELb0ELb1ELi1ELi1ELi2ELi3ELi0E", _SK_ULTRA_LLC),
                (
                    r"ELi2ELi3ELi0ELi0ELi128E",
                    _SK_ULTRA_ILP + " --mtgpu-postra-sched-max-look-ahead=64",
                ),
                (
                    r"ELi4ELb0ELb0ELi1ELi1ELi1ELi1ELi64E",
                    _SK_ULTRA_ILP + " --mtgpu-fop-reorder-scheduling=true",
                ),
            ],
            False,
        ),
        (
            "sk_w2_192_3c",
            "sk_raw",
            raw_dir / "tu_w3b_192x256_3c.mu",
            [],
            _IR_EPI_CLEAN,
            _OPT_FULL,
            "",
            _SK_ULTRA_ILP + " --mtgpu-postra-sched-max-look-ahead=64",
            None,
            True,
        ),
        (
            "sk_w2_sb_128t",
            "sk_raw",
            raw_dir / "tu_w2_sb_128t_dpsk.mu",
            [],
            _IR_EPI_CLEAN,
            _OPT_FULL,
            "",
            _SK_SMALL_LLC + _FULL,
            None,
            False,
        ),
        (
            "sk_w2_sb_128x96",
            "sk_raw",
            raw_dir / "tu_w2_sb_128x96_ws.mu",
            [],
            _IR_EPI_CLEAN,
            _OPT_FULL,
            "",
            _SK_SMALL_LLC + _HF,
            [
                (r"ILi96ELi1E", _SK_SMALL_LLC + _HF),
                (
                    r"ILi64ELi2E",
                    _SK_SMALL_ILP + " --mtgpu-postra-sched-max-look-ahead=64",
                ),
            ],
            False,
        ),
        (
            "sk_w2_pad_align",
            "sk_raw",
            raw_dir / "tu_w2_pad_align.mu",
            [],
            _IR_EPI_CLEAN,
            _OPT_FULL,
            "",
            "",
            None,
            False,
        ),
        (
            "sk_w3_dpsk_g2_a23",
            "sk_raw",
            raw_dir / "tu_w3_dpsk_g2_a23.mu",
            [],
            _IR_RAW_V2 + ",store_plain,tme_prefetch_64",
            _OPT_LITE,
            "",
            _DPSK_G2_LLC,
            None,
            False,
        ),
        (
            "sk_w3_320x256_tme",
            "sk_raw",
            raw_dir / "tu_w3_320x256_s2_tme.mu",
            [],
            _IR_EPI_CLEAN,
            _OPT_FULL,
            "",
            _S2_BASE + _FULL + " --mtgpu-tme-load-opt=true",
            None,
            True,
        ),
        (
            "sk_w3b_m64_n64",
            "sk_raw",
            raw_dir / "tu_w3b_sb_m64_n64_ws.mu",
            [],
            _IR_EPI_CLEAN,
            _OPT_FULL,
            "",
            _SK_SMALL_LLC + _FULL,
            None,
            False,
        ),
    ]


def _build_grand_bf16_so() -> Path:
    tc = discover_musa_toolchain()
    sdk = tc["musa_sdk"]
    mbin = tc["musa_bin"]
    gold = tc["llvm_gold"]
    trap = tc["trap_handler"]
    minc = str(find_mutlass_include())

    src_root = find_csrc_root() / "bf16_gemm"
    raw_dir = src_root / "baremetal"
    mut_dir = src_root / "mutlass"
    ir_opt = Path(__file__).resolve().parent / "_ir_passes" / "ir_opt_v6.py"
    tus = _grand_tu_specs(src_root)

    all_files = sorted(
        [
            p
            for p in src_root.rglob("*")
            if p.is_file() and p.suffix in (".mu", ".muh", ".hpp")
        ]
        + list((Path(__file__).resolve().parent / "_ir_passes").glob("*.py"))
    )
    digest = hash_files_and_flags(all_files, [tc["mcc"], minc, _DPSK_G2_LLC, _S3_BASE])
    cache_dir = get_cache_dir("bf16_gemm")
    so_path = cache_dir / f"mp31_bf16_gemm_grand_{digest}.so"
    if so_path.exists():
        return so_path

    lock_path = cache_dir / f"mp31_bf16_gemm_grand_{digest}.lock"
    with open(lock_path, "w") as lf:
        fcntl.flock(lf.fileno(), fcntl.LOCK_EX)
        if so_path.exists():
            return so_path
        work = Path(tempfile.mkdtemp(prefix="mate_mp31_bf16_grand_"))
        try:

            def _build_tu(entry: Tuple[Any, ...]) -> Path:
                (
                    name,
                    kind,
                    src,
                    defs,
                    pre_p,
                    opt_p,
                    post_p,
                    llc_extra,
                    per_k,
                    use_as3,
                ) = entry
                if kind == "raw":
                    inc = [f"-I{sdk}/include", f"-I{raw_dir}"]
                elif kind == "sk_raw":
                    inc = [f"-I{sdk}/include", f"-I{raw_dir}"]
                elif kind == "sk_mut":
                    inc = [
                        f"-I{minc}",
                        f"-I{sdk}/include",
                        f"-I{raw_dir}",
                        f"-I{mut_dir}",
                    ]
                else:
                    inc = [f"-I{minc}", f"-I{sdk}/include", f"-I{mut_dir}"]

                tdir = work / name
                tdir.mkdir(parents=True, exist_ok=True)
                raw_ll = tdir / f"{name}.raw.ll"
                pass_ll = tdir / f"{name}.pass.ll"
                run_checked(
                    [
                        tc["mcc"],
                        f"--musa-path={sdk}",
                        "-x",
                        "musa",
                        "--offload-arch=mp_31",
                        "--cuda-device-only",
                        "-S",
                        "-emit-llvm",
                        "-O3",
                        "-std=c++17",
                        "-fmusa-flush-denormals-to-zero",
                        *inc,
                        *defs,
                        str(src),
                        "-o",
                        str(raw_ll),
                    ]
                )
                run_checked(
                    [
                        sys.executable,
                        str(ir_opt),
                        str(raw_ll),
                        str(pass_ll),
                        "--passes",
                        pre_p,
                    ]
                )
                cur_ll = pass_ll
                if opt_p:
                    oll = tdir / f"{name}.opt.ll"
                    run_checked(
                        [f"{mbin}/opt", "-S", opt_p, str(cur_ll), "-o", str(oll)]
                    )
                    cur_ll = oll
                if post_p:
                    pll = tdir / f"{name}.post.ll"
                    run_checked(
                        [
                            sys.executable,
                            str(ir_opt),
                            str(cur_ll),
                            str(pll),
                            "--passes",
                            post_p,
                        ]
                    )
                    cur_ll = pll
                if use_as3:
                    all_ll = tdir / f"{name}.as3.ll"
                    aopt = tdir / f"{name}.as3.opt.ll"
                    run_checked(
                        [
                            sys.executable,
                            str(ir_opt),
                            str(cur_ll),
                            str(all_ll),
                            "--passes",
                            "fix_epi_smem_as3",
                        ]
                    )
                    run_checked(
                        [f"{mbin}/opt", "-S", _OPT_COMB, str(all_ll), "-o", str(aopt)]
                    )
                    cur_ll = aopt
                if kind == "mut_a13":
                    hll = tdir / f"{name}.a13.ll"
                    pat = re.compile(
                        r"(call void @llvm\.musa\.tme\.ld\.tile\.[23]d[^\n]*?,\s*)"
                        r"i32 ([12]),\s*i32 ([12]),\s*(i32 0\))"
                    )

                    def _repl(m: re.Match[str]) -> str:
                        if m.group(2) == "1" and m.group(3) == "1":
                            return f"{m.group(1)}i32 1, i32 3, {m.group(4)}"
                        if m.group(2) == "2" and m.group(3) == "2":
                            return f"{m.group(1)}i32 1, i32 1, {m.group(4)}"
                        return m.group(0)

                    hll.write_text(pat.sub(_repl, cur_ll.read_text()))
                    cur_ll = hll

                objs: List[str] = []
                metas: List[Dict[str, Any]] = []
                if per_k:
                    kernels = re.findall(
                        r"define .*? mtgpu_kernel void @([^\s(]+)", cur_ll.read_text()
                    )
                    for ki, kname in enumerate(kernels):
                        kll = tdir / f"{name}.k{ki}.ll"
                        ko = tdir / f"{name}.k{ki}.o"
                        run_checked(
                            [
                                f"{mbin}/llvm-extract",
                                f"--func={kname}",
                                "-S",
                                str(cur_ll),
                                "-o",
                                str(kll),
                            ]
                        )
                        kfl = llc_extra
                        for pat_k, fl_k in per_k:
                            if re.search(pat_k, kname):
                                kfl = fl_k
                                break
                        mtxt = run_checked(
                            [
                                f"{mbin}/llc",
                                "-march=mtgpu",
                                "-mcpu=mp_31",
                                "-O3",
                                "--mtgpu-dump-metadata",
                                "-filetype=obj",
                                *shlex.split(f"{_BASE_LLC} {kfl}".strip()),
                                str(kll),
                                "-o",
                                str(ko),
                            ],
                            timeout=90,
                        )
                        metas.extend(parse_mtgpu_metadata(mtxt))
                        objs.append(str(ko))
                else:
                    dev_o = tdir / f"{name}.o"
                    mtxt = run_checked(
                        [
                            f"{mbin}/llc",
                            "-march=mtgpu",
                            "-mcpu=mp_31",
                            "-O3",
                            "--mtgpu-dump-metadata",
                            "-filetype=obj",
                            *shlex.split(f"{_BASE_LLC} {llc_extra}".strip()),
                            str(cur_ll),
                            "-o",
                            str(dev_o),
                        ],
                        timeout=90,
                    )
                    metas = parse_mtgpu_metadata(mtxt)
                    objs = [str(dev_o)]

                for m in metas:
                    sp = int(m.get("private_memory_size", 0))
                    if sp != 0:
                        raise RuntimeError(
                            f"Register spill detected in bf16_gemm/{name}/{m.get('name')}: {sp} B"
                        )

                dev_out = tdir / f"{name}.dev.out"
                musafb = tdir / f"{name}.musafb"
                host_o = tdir / f"{name}.host.o"
                lld_cmd: List[str] = [
                    f"{mbin}/lld",
                    "-flavor",
                    "gnu",
                    "--no-undefined",
                    "-shared",
                    "--as-needed",
                ]
                if gold:
                    lld_cmd.extend(
                        ["-plugin", gold, "-plugin-opt=mcpu=mp_31", "-plugin-opt=O3"]
                    )
                lld_cmd.extend([*objs, "--whole-archive", "--no-whole-archive"])
                if trap:
                    lld_cmd.append(trap)
                lld_cmd.extend(["-o", str(dev_out)])
                run_checked(lld_cmd)
                run_checked(
                    [
                        f"{mbin}/clang-offload-bundler",
                        "-type=o",
                        "-bundle-align=4096",
                        "-targets=host-x86_64-unknown-linux,musa-mtgpu-mt-musa--mp_31",
                        f"-inputs=/dev/null,{dev_out}",
                        f"-outputs={musafb}",
                    ]
                )
                run_checked(
                    [
                        tc["mcc"],
                        f"--musa-path={sdk}",
                        "-x",
                        "musa",
                        "--offload-arch=mp_31",
                        "--cuda-host-only",
                        "-O3",
                        "-std=c++17",
                        "-fPIC",
                        "-c",
                        *inc,
                        *defs,
                        "-Xclang",
                        "-fcuda-include-gpubinary",
                        "-Xclang",
                        str(musafb),
                        str(src),
                        "-o",
                        str(host_o),
                    ]
                )
                return host_o

            host_objs: List[Path] = []
            max_workers = min(12, os.cpu_count() or 4)
            with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as ex:
                for ho in ex.map(_build_tu, tus):
                    host_objs.append(ho)

            disp_o = work / "dispatch.host.o"
            run_checked(
                [
                    tc["mcc"],
                    f"--musa-path={sdk}",
                    "-x",
                    "musa",
                    "--offload-arch=mp_31",
                    "--cuda-host-only",
                    "-O3",
                    "-std=c++17",
                    "-fPIC",
                    "-c",
                    f"-I{sdk}/include",
                    f"-I{raw_dir}",
                    f"-I{mut_dir}",
                    str(src_root / "dispatch.mu"),
                    "-o",
                    str(disp_o),
                ]
            )
            lib_flags = [f"-L{d}" for d in tc["lib_dirs"]]
            rpath_flags = (
                [f"-Wl,-rpath,{':'.join(tc['lib_dirs'])}"] if tc["lib_dirs"] else []
            )
            fd, tmp_name = tempfile.mkstemp(
                prefix=f".{so_path.stem}_", suffix=".so", dir=str(cache_dir)
            )
            os.close(fd)
            tmp_so = Path(tmp_name)
            try:
                run_checked(
                    [
                        "g++",
                        "-shared",
                        "-fPIC",
                        *[str(h) for h in host_objs],
                        str(disp_o),
                        *lib_flags,
                        *rpath_flags,
                        "-lmusart",
                        "-lmusa",
                        "-o",
                        str(tmp_so),
                    ]
                )
                os.replace(tmp_so, so_path)
            except Exception:
                tmp_so.unlink(missing_ok=True)
                raise
        finally:
            shutil.rmtree(work, ignore_errors=True)
    return so_path


def _build_dense_v2_so() -> Path:
    tc = discover_musa_toolchain()
    sdk = tc["musa_sdk"]
    mbin = tc["musa_bin"]
    src = find_csrc_root() / "bf16_gemm" / "musa_dense_gemm_v2.mu"
    ir_opt = Path(__file__).resolve().parent / "_ir_passes" / "ir_opt_v6.py"

    digest = hash_files_and_flags(
        [src, ir_opt], [tc["mcc"], _DENSE_V2_LLC_DPSK, _DENSE_V2_LLC_RED]
    )
    cache_dir = get_cache_dir("bf16_gemm")
    so_path = cache_dir / f"mp31_bf16_dense_v2_{digest}.so"
    if so_path.exists():
        return so_path

    lock_path = cache_dir / f"mp31_bf16_dense_v2_{digest}.lock"
    with open(lock_path, "w") as lf:
        fcntl.flock(lf.fileno(), fcntl.LOCK_EX)
        if so_path.exists():
            return so_path
        work = Path(tempfile.mkdtemp(prefix="mate_mp31_bf16_v2_"))
        try:
            raw_ll = work / "raw.ll"
            ir_ll = work / "ir.ll"
            opt_ll = work / "opt.ll"
            post_ll = work / "post.ll"
            run_checked(
                [
                    tc["mcc"],
                    f"--musa-path={sdk}",
                    "-x",
                    "musa",
                    "--offload-arch=mp_31",
                    "--cuda-device-only",
                    "-S",
                    "-emit-llvm",
                    "-O3",
                    "-std=c++17",
                    "-fmusa-flush-denormals-to-zero",
                    f"-I{sdk}/include",
                    str(src),
                    "-o",
                    str(raw_ll),
                ]
            )
            run_checked(
                [
                    sys.executable,
                    str(ir_opt),
                    str(raw_ll),
                    str(ir_ll),
                    "--passes=fix_smem_cast,scale_d_undef,ptr_attrs,"
                    "arrive_none_phaseid,pack_bf16_bst4,hoist_epilogue_as1",
                ]
            )
            run_checked([f"{mbin}/opt", "-S", _OPT_FULL, str(ir_ll), "-o", str(opt_ll)])
            run_checked(
                [
                    sys.executable,
                    str(ir_opt),
                    str(opt_ll),
                    str(post_ll),
                    "--passes=fold_raw_epilogue,store_plain",
                ]
            )
            kernels = re.findall(
                r"define .*? mtgpu_kernel void @([^\s(]+)", post_ll.read_text()
            )

            def _comp(idx_k: Tuple[int, str]) -> Path:
                ki, kn = idx_k
                kll = work / f"k{ki}.ll"
                ko = work / f"k{ki}.o"
                run_checked(
                    [
                        f"{mbin}/llvm-extract",
                        f"--func={kn}",
                        "-S",
                        str(post_ll),
                        "-o",
                        str(kll),
                    ]
                )
                fl = _DENSE_V2_LLC_RED if "k_red_det" in kn else _DENSE_V2_LLC_DPSK
                mtxt = run_checked(
                    [
                        f"{mbin}/llc",
                        "-march=mtgpu",
                        "-mcpu=mp_31",
                        "-O3",
                        "--mtgpu-dump-metadata",
                        "-filetype=obj",
                        *shlex.split(fl),
                        str(kll),
                        "-o",
                        str(ko),
                    ],
                    timeout=90,
                )
                for m in parse_mtgpu_metadata(mtxt):
                    sp = int(m.get("private_memory_size", 0))
                    if sp != 0:
                        raise RuntimeError(
                            f"Register spill detected in dense_gemm_v2/{kn}: {sp} B"
                        )
                return ko

            objs: List[Path] = []
            with concurrent.futures.ThreadPoolExecutor(max_workers=8) as ex:
                for ko in ex.map(_comp, enumerate(kernels)):
                    objs.append(ko)
            link_dev_and_host_objects(tc, src, objs, so_path, work)
        finally:
            shutil.rmtree(work, ignore_errors=True)
    return so_path


@functools.lru_cache(maxsize=1)
def _get_grand_lib() -> ctypes.CDLL:
    lib = ctypes.CDLL(str(_build_grand_bf16_so()))
    vp, i32 = ctypes.c_void_p, ctypes.c_int
    lib.bf16_gemm_launch.argtypes = [vp, vp, vp, i32, i32, i32, i32, vp]
    lib.bf16_gemm_launch.restype = i32
    return lib


@functools.lru_cache(maxsize=1)
def _get_dense_v2_lib() -> ctypes.CDLL:
    lib = ctypes.CDLL(str(_build_dense_v2_so()))
    vp, i32 = ctypes.c_void_p, ctypes.c_int
    lib.dense_gemm_v2_is_fast.argtypes = [i32, i32, i32, i32, i32]
    lib.dense_gemm_v2_is_fast.restype = i32
    lib.dense_gemm_v2_launch.argtypes = [vp, vp, vp, i32, i32, i32, i32, i32, vp]
    lib.dense_gemm_v2_launch.restype = i32
    return lib


def _layout_to_id(layout: str) -> int:
    lut = {"tn": 0, "nt": 0, "nn": 1}
    low = layout.lower()
    if low == "tn":
        return 0
    if low == "nn":
        return 1
    if low == "nt":
        return 2
    raise ValueError(f"Unsupported layout {layout!r}; expected 'tn', 'nn', or 'nt'")


def _infer_mnk(a: torch.Tensor, b: torch.Tensor, layout: str) -> Tuple[int, int, int]:
    low = layout.lower()
    if low == "tn":
        # A [M, K], B [N, K] -> C [M, N] = A @ B.T (cuBLAS TN / PyTorch F.linear)
        M, K = int(a.shape[0]), int(a.shape[1])
        N, Kb = int(b.shape[0]), int(b.shape[1])
    elif low == "nn":
        # A [M, K], B [K, N] -> C [M, N] = A @ B
        M, K = int(a.shape[0]), int(a.shape[1])
        Kb, N = int(b.shape[0]), int(b.shape[1])
    elif low == "nt":
        # A [K, M], B [K, N] -> C [M, N] = A.T @ B (Wgrad)
        K, M = int(a.shape[0]), int(a.shape[1])
        Kb, N = int(b.shape[0]), int(b.shape[1])
    else:
        raise ValueError(f"Unsupported layout {layout!r}; expected 'tn', 'nn', or 'nt'")
    if Kb != K:
        raise ValueError(
            f"Incompatible shapes for layout={layout!r}: a={tuple(a.shape)}, b={tuple(b.shape)}"
        )
    return M, N, K


def warmup_bf16_gemm(include_dense_v2: bool = True) -> None:
    """Pre-compile and cache the MP31 BF16 GEMM shared libraries."""
    _get_grand_lib()
    if include_dense_v2:
        _get_dense_v2_lib()


@mate_api
def bf16_gemm_mp31(
    a: torch.Tensor,
    b: torch.Tensor,
    *,
    layout: str = "tn",
    out: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Grand-unified 19-TU MP31 BF16 GEMM (supports arbitrary shapes and TN/NN/NT).

    Layout conventions (row-major inputs):
      - ``layout="tn"``: ``a [M, K]``, ``b [N, K]`` -> ``out = a @ b.T``
      - ``layout="nn"``: ``a [M, K]``, ``b [K, N]`` -> ``out = a @ b``
      - ``layout="nt"``: ``a [K, M]``, ``b [K, N]`` -> ``out = a.T @ b``
    """
    if not (a.is_contiguous() and b.is_contiguous()):
        raise ValueError("a and b must be contiguous BF16 tensors")
    if a.dtype != torch.bfloat16 or b.dtype != torch.bfloat16:
        raise TypeError("a and b must have dtype torch.bfloat16")
    M, N, K = _infer_mnk(a, b, layout)
    lid = _layout_to_id(layout)
    if out is None:
        out = torch.empty((M, N), dtype=torch.bfloat16, device=a.device)
    stream = torch.musa.current_stream(a.device).musa_stream
    rc = _get_grand_lib().bf16_gemm_launch(
        a.data_ptr(),
        b.data_ptr(),
        out.data_ptr(),
        M,
        N,
        K,
        lid,
        ctypes.c_void_p(stream),
    )
    if rc != 0:
        raise RuntimeError(f"bf16_gemm_launch failed with rc={rc}")
    return out


@mate_api
def bf16_dense_gemm_v2_mp31(
    a: torch.Tensor,
    b: torch.Tensor,
    *,
    layout: str = "tn",
    beta: float = 0.0,
    out: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Single-TU MP31 dense/LM-head BF16 GEMM V2 with ``beta=0`` or ``beta=1``."""
    if not (a.is_contiguous() and b.is_contiguous()):
        raise ValueError("a and b must be contiguous BF16 tensors")
    if a.dtype != torch.bfloat16 or b.dtype != torch.bfloat16:
        raise TypeError("a and b must have dtype torch.bfloat16")
    if beta not in (0.0, 1.0):
        raise ValueError(f"beta must be 0.0 or 1.0, got {beta}")
    M, N, K = _infer_mnk(a, b, layout)
    lid = _layout_to_id(layout)
    beta_mode = 1 if beta == 1.0 else 0
    if out is None:
        if beta_mode == 1:
            raise ValueError("out must be provided when beta=1.0")
        out = torch.empty((M, N), dtype=torch.bfloat16, device=a.device)
    stream = torch.musa.current_stream(a.device).musa_stream
    rc = _get_dense_v2_lib().dense_gemm_v2_launch(
        a.data_ptr(),
        b.data_ptr(),
        out.data_ptr(),
        M,
        N,
        K,
        lid,
        beta_mode,
        ctypes.c_void_p(stream),
    )
    if rc != 0:
        raise RuntimeError(f"dense_gemm_v2_launch failed with rc={rc}")
    return out


__all__ = [
    "bf16_dense_gemm_v2_mp31",
    "bf16_gemm_mp31",
    "warmup_bf16_gemm",
]
