"""Shared MUSA 5.2.0 / MP31 toolchain discovery, LLVM IR builder, and JIT cache."""

from __future__ import annotations

import fcntl
import hashlib
import importlib.util
import os
import re
import shlex
import shutil
import site
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence


def find_csrc_root() -> Path:
    """Locate `csrc/mp31_kernels` in editable checkouts or installed wheels."""
    here = Path(__file__).resolve()
    candidates = [
        here.parents[2] / "csrc" / "mp31_kernels",
        here.parents[1] / "data" / "csrc" / "mp31_kernels",
    ]
    for path in candidates:
        if path.is_dir():
            return path
    raise FileNotFoundError(
        "Could not locate MP31 kernel sources (csrc/mp31_kernels). "
        f"Checked: {[str(p) for p in candidates]}"
    )


def find_mutlass_include() -> Path:
    """Locate MUTLASS/MuTe headers containing `mute/arch/mma_mp31_sqmma.hpp`."""
    for env_key in ("MUTLASS_INCLUDE_DIR", "MUTLASS_INC", "FA256_MUTLASS_INCLUDE"):
        val = os.environ.get(env_key)
        if val and (Path(val) / "mute" / "arch" / "mma_mp31_sqmma.hpp").exists():
            return Path(val)

    here = Path(__file__).resolve()
    candidates: List[Path] = [
        here.parents[2] / "3rdparty" / "mutlass" / "include",
        here.parents[1] / "data" / "mutlass" / "include",
        Path("/usr/local/musa/include"),
        Path("/opt/mutlass/include"),
        Path("/usr/local/include/mutlass"),
    ]
    musa_native = os.environ.get("MUSA_NATIVE_ROOT")
    if musa_native:
        candidates.append(
            Path(musa_native) / "packages" / "mate" / "data" / "mutlass" / "include"
        )
    for sp in list(sys.path) + (
        site.getsitepackages() if hasattr(site, "getsitepackages") else []
    ):
        if sp:
            base = Path(sp)
            candidates.append(base / "mate" / "data" / "mutlass" / "include")
            candidates.append(base / "tilelang" / "3rdparty" / "mutlass" / "include")
    for pkg_name, rel in (
        ("mate", Path("data/mutlass/include")),
        ("tilelang", Path("3rdparty/mutlass/include")),
    ):
        try:
            spec = importlib.util.find_spec(pkg_name)
            if spec and spec.origin:
                candidates.append(Path(spec.origin).resolve().parent / rel)
        except Exception:
            pass
    for path in candidates:
        if (path / "mute" / "arch" / "mma_mp31_sqmma.hpp").exists():
            return path
    raise FileNotFoundError(
        "Could not locate MUTLASS/MuTe headers (mute/arch/mma_mp31_sqmma.hpp). "
        "Initialize submodules (`git submodule update --init --recursive`) or set "
        "MUTLASS_INCLUDE_DIR=/path/to/mutlass/include."
    )


def discover_musa_toolchain() -> Dict[str, Any]:
    """Auto-discover MUSA SDK (`mcc`) and LLVM/MTGPU backend tools (`opt`/`llc`/`lld`)."""
    mcc_env = os.environ.get("MCC") or os.environ.get("MATE_MCC_BIN")
    sdk_candidates: List[Path] = []
    for key in ("MUSA_SDK", "MUSA_HOME"):
        val = os.environ.get(key)
        if val:
            sdk_candidates.append(Path(val))
    if mcc_env and Path(mcc_env).exists():
        sdk_candidates.append(Path(mcc_env).resolve().parents[1])
    which_mcc = shutil.which("mcc")
    if which_mcc:
        sdk_candidates.append(Path(which_mcc).resolve().parents[1])
    musa_native = os.environ.get("MUSA_NATIVE_ROOT")
    if musa_native:
        sdk_candidates.append(Path(musa_native) / "musa")
    sdk_candidates.append(Path("/usr/local/musa"))

    musa_sdk: Optional[Path] = None
    for cand in sdk_candidates:
        if (cand / "bin" / "mcc").exists():
            musa_sdk = cand
            break
    if musa_sdk is None:
        raise FileNotFoundError(
            "Could not locate MUSA `mcc` compiler. Set MUSA_HOME or MUSA_SDK."
        )

    bin_candidates: List[Path] = []
    if musa_native:
        bin_candidates.append(Path(musa_native) / "musa" / "bin")
    bin_candidates.append(musa_sdk / "bin")
    for tool_name in ("llc", "lld"):
        found = shutil.which(tool_name)
        if found:
            bin_candidates.append(Path(found).resolve().parent)
    bin_candidates.append(Path("/usr/local/musa/bin"))

    musa_bin = musa_sdk / "bin"
    for cand in bin_candidates:
        if (cand / "llc").exists() and (cand / "lld").exists():
            musa_bin = cand
            break

    lib_roots: List[Path] = [musa_sdk / "lib", musa_bin.parent / "lib"]
    if musa_native:
        lib_roots.extend(
            [Path(musa_native) / "system", Path(musa_native) / "musa" / "lib"]
        )
    lib_roots.append(Path("/usr/local/musa/lib"))

    lib_dirs: List[str] = []
    for d in lib_roots:
        ds = str(d)
        if d.is_dir() and ds not in lib_dirs:
            lib_dirs.append(ds)

    llvm_gold: Optional[str] = None
    trap_handler: Optional[str] = None
    for d in lib_roots:
        if llvm_gold is None and (d / "LLVMgold.so").exists():
            llvm_gold = str(d / "LLVMgold.so")
        if trap_handler is None:
            for th in d.glob("clang/*/lib/linux/trap_handler.o"):
                trap_handler = str(th)
                break

    return {
        "musa_sdk": str(musa_sdk),
        "musa_bin": str(musa_bin),
        "mcc": str(musa_sdk / "bin" / "mcc"),
        "lib_dirs": lib_dirs,
        "llvm_gold": llvm_gold,
        "trap_handler": trap_handler,
    }


def get_cache_dir(subdir: str) -> Path:
    """Return a node-local writable JIT cache directory."""
    env_dir = os.environ.get("MATE_MP31_CACHE_DIR")
    if env_dir:
        base = Path(env_dir) / subdir
    else:
        base = (
            Path(os.path.expanduser("~")) / ".cache" / "mate" / "mp31_kernels" / subdir
        )
    base.mkdir(parents=True, exist_ok=True)
    return base


def hash_files_and_flags(
    files: Sequence[Path],
    flags: Sequence[str],
    extra_salt: str = "",
) -> str:
    """Compute a stable 16-hex-character SHA-256 cache key."""
    h = hashlib.sha256()
    if extra_salt:
        h.update(extra_salt.encode("utf-8"))
        h.update(b"\0")
    for fl in flags:
        h.update(fl.encode("utf-8"))
        h.update(b"\0")
    for p in files:
        h.update(p.name.encode("utf-8"))
        h.update(b"\0")
        h.update(p.read_bytes())
        h.update(b"\0")
    return h.hexdigest()[:16]


def parse_mtgpu_metadata(yaml_text: str) -> List[Dict[str, Any]]:
    """Extract per-kernel register, spill, and SMEM metrics from `llc --mtgpu-dump-metadata`."""
    kernels: List[Dict[str, Any]] = []
    blocks = re.split(r"(?=^\s*-\s*\.arch_id:)", yaml_text, flags=re.MULTILINE)
    fields = (
        "name",
        "temp_reg_count",
        "private_memory_size",
        "shared_memory_size",
        "shared_reg_count",
        "slot_reg_count",
        "internal_reg_count",
        "coef_reg_count",
        "temp_reg_max_num",
        "max_block_size",
        "wave_mode",
        "has_barrier",
    )
    for blk in blocks:
        if ".arch_id:" not in blk:
            continue
        info: Dict[str, Any] = {}
        for field in fields:
            m = re.search(rf"^\s{{4}}\.{field}:\s*(.+?)\s*$", blk, flags=re.MULTILINE)
            if m:
                val = m.group(1).strip().strip("\"'")
                if val.isdigit():
                    info[field] = int(val)
                elif val in ("true", "false"):
                    info[field] = val == "true"
                else:
                    info[field] = val
        if "name" in info:
            kernels.append(info)
    return kernels


def run_checked(cmd: Sequence[str], timeout: Optional[int] = None) -> str:
    """Run a build command and raise a clear RuntimeError with captured output on failure."""
    res = subprocess.run(
        list(cmd),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        timeout=timeout,
    )
    combined = (res.stdout or "") + (res.stderr or "")
    if res.returncode != 0:
        raise RuntimeError(
            f"Build command failed (rc={res.returncode}):\n"
            f"  {' '.join(shlex.quote(str(c)) for c in cmd)}\n"
            f"{combined[-4000:]}"
        )
    return combined


def compile_mcc_shared(
    name: str,
    sources: Sequence[Path],
    *,
    headers: Sequence[Path] = (),
    include_dirs: Sequence[Path] = (),
    extra_flags: Sequence[str] = (),
    cache_subdir: str = "mcc",
    use_mutlass: bool = True,
) -> Path:
    """Compile MUSA `.mu` sources directly with `mcc` into an atomic cached `.so`."""
    tc = discover_musa_toolchain()
    mcc = tc["mcc"]
    sdk = tc["musa_sdk"]

    flags: List[str] = [
        "-std=c++17",
        "-fPIC",
        "-shared",
        "--offload-arch=mp_31",
        f"--musa-path={sdk}",
        "-DNDEBUG",
        "-fmusa-flush-denormals-to-zero",
        "-fno-strict-aliasing",
        "-fno-signed-zeros",
        f"-I{sdk}/include",
    ]
    for inc in include_dirs:
        flags.append(f"-I{inc}")
    if use_mutlass:
        flags.append(f"-I{find_mutlass_include()}")
    for d in tc["lib_dirs"]:
        flags.append(f"-L{d}")
    if tc["lib_dirs"]:
        flags.append(f"-Wl,-rpath,{':'.join(tc['lib_dirs'])}")
    flags.extend(["-lmusa", "-lmusart"])
    flags.extend(extra_flags)

    all_files = [p for p in list(sources) + list(headers) if p.exists()]
    digest = hash_files_and_flags(all_files, flags, extra_salt=mcc)
    cache_dir = get_cache_dir(cache_subdir)
    so_path = cache_dir / f"{name}_{digest}.so"
    if so_path.exists():
        return so_path

    lock_path = cache_dir / f"{name}_{digest}.lock"
    with open(lock_path, "w") as lf:
        fcntl.flock(lf.fileno(), fcntl.LOCK_EX)
        if so_path.exists():
            return so_path
        fd, tmp_name = tempfile.mkstemp(
            prefix=f".{name}_{digest}_", suffix=".so", dir=str(cache_dir)
        )
        os.close(fd)
        tmp_path = Path(tmp_name)
        try:
            cmd = [mcc, *[str(p) for p in sources], *flags, "-o", str(tmp_path)]
            run_checked(cmd)
            os.replace(tmp_path, so_path)
        except Exception:
            tmp_path.unlink(missing_ok=True)
            raise
    return so_path


def link_dev_and_host_objects(
    tc: Dict[str, Any],
    src: Path,
    dev_objs: Sequence[Path],
    out_so: Path,
    work_dir: Path,
    *,
    include_dirs: Sequence[Path] = (),
    defines: Sequence[str] = (),
) -> None:
    """Link MTGPU device objects with host stub into a single `.so`."""
    sdk = tc["musa_sdk"]
    mbin = tc["musa_bin"]
    gold = tc["llvm_gold"]
    trap = tc["trap_handler"]

    dev_out = work_dir / "dev.out"
    musafb = work_dir / "dev.musafb"
    host_o = work_dir / "host.o"

    lld_cmd: List[str] = [
        f"{mbin}/lld",
        "-flavor",
        "gnu",
        "--no-undefined",
        "-shared",
        "--as-needed",
    ]
    if gold:
        lld_cmd.extend(["-plugin", gold, "-plugin-opt=mcpu=mp_31", "-plugin-opt=O3"])
    lld_cmd.extend([str(o) for o in dev_objs])
    lld_cmd.extend(["--whole-archive", "--no-whole-archive"])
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

    inc_flags = [f"-I{sdk}/include", *[f"-I{d}" for d in include_dirs]]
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
            *inc_flags,
            *defines,
            "-Xclang",
            "-fcuda-include-gpubinary",
            "-Xclang",
            str(musafb),
            str(src),
            "-o",
            str(host_o),
        ]
    )

    lib_flags = [f"-L{d}" for d in tc["lib_dirs"]]
    rpath_flags = [f"-Wl,-rpath,{':'.join(tc['lib_dirs'])}"] if tc["lib_dirs"] else []
    out_so.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(
        prefix=f".{out_so.stem}_", suffix=".so", dir=str(out_so.parent)
    )
    os.close(fd)
    tmp_so = Path(tmp_name)
    try:
        run_checked(
            [
                "g++",
                "-shared",
                "-fPIC",
                str(host_o),
                *lib_flags,
                *rpath_flags,
                "-lmusart",
                "-lmusa",
                "-o",
                str(tmp_so),
            ]
        )
        os.replace(tmp_so, out_so)
    except Exception:
        tmp_so.unlink(missing_ok=True)
        raise


def build_llvm_single_tu(
    name: str,
    src: Path,
    *,
    headers: Sequence[Path] = (),
    include_dirs: Sequence[Path] = (),
    defines: Sequence[str] = (),
    opt_flags: str = "",
    llc_flags: str = "",
    ir_pass_script: Optional[Path] = None,
    ir_pass_args: str = "",
    require_zero_spill: bool = True,
    require_zero_smem: bool = False,
    cache_subdir: str = "llvm",
) -> Path:
    """Compile a single `.mu` TU through `mcc -> opt -> llc -> lld -> .so` with spill gates."""
    tc = discover_musa_toolchain()
    sdk = tc["musa_sdk"]
    mbin = tc["musa_bin"]

    all_files = [p for p in [src, *headers] if p.exists()]
    if ir_pass_script is not None and ir_pass_script.exists():
        all_files.append(ir_pass_script)
    sig_flags = [
        tc["mcc"],
        opt_flags,
        llc_flags,
        ir_pass_args,
        *defines,
        f"zero_spill={require_zero_spill}",
        f"zero_smem={require_zero_smem}",
    ]
    digest = hash_files_and_flags(all_files, sig_flags)
    cache_dir = get_cache_dir(cache_subdir)
    so_path = cache_dir / f"{name}_{digest}.so"
    if so_path.exists():
        return so_path

    lock_path = cache_dir / f"{name}_{digest}.lock"
    with open(lock_path, "w") as lf:
        fcntl.flock(lf.fileno(), fcntl.LOCK_EX)
        if so_path.exists():
            return so_path
        work_dir = Path(tempfile.mkdtemp(prefix=f"mate_mp31_{name}_"))
        try:
            raw_ll = work_dir / "raw.ll"
            cur_ll = raw_ll
            inc_flags = [f"-I{sdk}/include", *[f"-I{d}" for d in include_dirs]]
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
                    *inc_flags,
                    *defines,
                    str(src),
                    "-o",
                    str(raw_ll),
                ]
            )
            if ir_pass_script is not None:
                pass_ll = work_dir / "pass.ll"
                run_checked(
                    [
                        sys.executable,
                        str(ir_pass_script),
                        str(cur_ll),
                        str(pass_ll),
                        *shlex.split(ir_pass_args),
                    ]
                )
                cur_ll = pass_ll
            if opt_flags:
                opt_ll = work_dir / "opt.ll"
                run_checked(
                    [
                        f"{mbin}/opt",
                        "-S",
                        *shlex.split(opt_flags),
                        str(cur_ll),
                        "-o",
                        str(opt_ll),
                    ]
                )
                cur_ll = opt_ll
            dev_o = work_dir / "dev.o"
            meta_txt = run_checked(
                [
                    f"{mbin}/llc",
                    "-march=mtgpu",
                    "-mcpu=mp_31",
                    "-O3",
                    "--mtgpu-dump-metadata",
                    "-filetype=obj",
                    *shlex.split(llc_flags),
                    str(cur_ll),
                    "-o",
                    str(dev_o),
                ],
                timeout=120,
            )
            metas = parse_mtgpu_metadata(meta_txt)
            for m in metas:
                sp = int(m.get("private_memory_size", 0))
                sm = int(m.get("shared_memory_size", 0))
                if require_zero_spill and sp != 0:
                    raise RuntimeError(
                        f"Register spill detected in {name}/{m.get('name')}: {sp} B"
                    )
                if require_zero_smem and sm != 0:
                    raise RuntimeError(
                        f"Static SMEM detected in {name}/{m.get('name')}: {sm} B"
                    )
            link_dev_and_host_objects(
                tc,
                src,
                [dev_o],
                so_path,
                work_dir,
                include_dirs=include_dirs,
                defines=defines,
            )
        finally:
            shutil.rmtree(work_dir, ignore_errors=True)
    return so_path
