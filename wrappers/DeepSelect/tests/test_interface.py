"""Mock contract and packaging tests; GPU numerical tests require MUSA."""

import os
import shutil
import subprocess
import sys
import tarfile
import zipfile
from pathlib import Path

import pytest
import torch

import deep_select
from deep_select import get_stride_requirement, topk
from deep_select._build import gen_topk_deepselect_bridge_spec
from mate.execution_context import is_dry_run_enabled

ROOT = Path(__file__).parents[3]
WRAPPER_SOURCE = Path(__file__).parents[1]


def _copy_wrapper_tree(tmp_path: Path, version_text: str) -> Path:
    repo = tmp_path / "repo"
    copy = repo / "wrappers" / "DeepSelect"
    copy.mkdir(parents=True)
    (repo / "version.txt").write_text(version_text, encoding="utf-8")
    for name in (
        "pyproject.toml",
        "MANIFEST.in",
        "README.md",
        "_mate_wrapper_build_backend.py",
    ):
        shutil.copy2(WRAPPER_SOURCE / name, copy / name)
    shutil.copytree(
        WRAPPER_SOURCE / "deep_select",
        copy / "deep_select",
        ignore=shutil.ignore_patterns("__pycache__"),
    )
    return copy


def _run_build_hook(
    directory: Path,
    dist: Path,
    hook: str,
    *,
    dev_suffix: str | None = None,
) -> None:
    env = {**os.environ, "PYTHONPATH": str(directory), "PYTHONNOUSERSITE": "1"}
    if dev_suffix is None:
        env.pop("MATE_DEV_RELEASE_SUFFIX", None)
    else:
        env["MATE_DEV_RELEASE_SUFFIX"] = dev_suffix
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            f"import _mate_wrapper_build_backend as b; b.{hook}({str(dist)!r})",
        ],
        cwd=directory,
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert result.returncode == 0, result.stdout + result.stderr


def test_rejects_begin_hint_and_bad_nan_contract(monkeypatch):
    x = torch.ones((2, 8), dtype=torch.float32)
    with pytest.raises(NotImplementedError):
        topk(x, 2, begin=torch.zeros(2, dtype=torch.int32), abort_when_nan_found=False)
    with pytest.raises(NotImplementedError):
        topk(x, 2, hint=torch.zeros(2, dtype=torch.int32), abort_when_nan_found=False)
    # A CPU torch build may expose _assert_async but route it through a device
    # assertion unavailable to this test. Verify the documented missing-core
    # contract explicitly rather than accidentally invoking that path.
    monkeypatch.delattr(torch, "_assert_async", raising=False)
    with pytest.raises(NotImplementedError, match="_assert_async"):
        topk(x, 2)
    monkeypatch.setattr(
        torch, "_assert_async", lambda condition, message: None, raising=False
    )


def test_full_signature_can_be_mocked(monkeypatch):
    x = torch.arange(12, dtype=torch.bfloat16).reshape(2, 6)
    end = torch.tensor([2, 6], dtype=torch.int32)
    captured = {}

    class FakeOps:
        @staticmethod
        def Topk(inp, k, **kwargs):
            captured.update(kwargs)
            values = torch.tensor([[2.0, 1.0, -float("inf")], [5.0, 4.0, 3.0]])
            ids = torch.tensor([[2, 1, -1], [5, 4, 3]], dtype=torch.int32)
            return values, ids

    import mate

    monkeypatch.setattr(mate, "topk", FakeOps.Topk)
    values_out = torch.empty((2, 3), dtype=torch.bfloat16)
    ids_out = torch.empty((2, 3), dtype=torch.int64)
    got_values, got_ids = topk(
        x,
        3,
        sorted=True,
        end=end,
        indices_type=torch.int64,
        sorted_index=True,
        output_idx=ids_out,
        output_value=values_out,
        output_idx_offset=torch.tensor([10, 20], dtype=torch.int32),
        idx_oob_fill_value=99,
        value_oob_fill_value=-7.0,
        abort_when_nan_found=False,
    )
    assert captured["override_backend"] == "musa"
    assert captured["lengths"] is end
    assert got_values is values_out and got_ids is ids_out
    assert got_ids[0].tolist() == [10, 11, 99]
    assert got_values[0].tolist() == [0, 1, -7]


def test_supports_k_larger_than_input_width(monkeypatch):
    x = torch.ones((1, 2), dtype=torch.float32)
    observed = {}

    def fake(inp, k, **kwargs):
        observed["shape"] = inp.shape
        return torch.ones((1, k)), torch.arange(k, dtype=torch.int32).reshape(1, -1)

    import mate

    monkeypatch.setattr(mate, "topk", fake)
    values, ids = topk(x, 4, abort_when_nan_found=False)
    assert observed["shape"] == (1, 4)
    assert ids.shape == values.shape == (1, 4)


def test_stride_requirement_and_padded_outputs(monkeypatch):
    import mate

    assert deep_select.topk is topk
    assert get_stride_requirement() == (1, 32)
    x = torch.ones((2, 4), dtype=torch.float32)
    values_storage = torch.empty((2, 8), dtype=torch.float32)
    ids_storage = torch.empty((2, 8), dtype=torch.int32)
    monkeypatch.setattr(
        mate,
        "topk",
        lambda inp, k, **kw: (
            torch.ones((2, 4)),
            torch.tensor([[3, 2, 1, 0], [3, 2, 1, 0]], dtype=torch.int32),
        ),
    )
    values, ids = topk(
        x,
        4,
        output_value=values_storage[:, :4],
        output_idx=ids_storage[:, :4],
        indices_type=torch.int32,
        abort_when_nan_found=False,
    )
    assert values.data_ptr() == values_storage.data_ptr()
    assert ids.data_ptr() == ids_storage.data_ptr()


def test_sorted_index_keeps_values_associated(monkeypatch):
    import mate

    monkeypatch.setattr(
        mate,
        "topk",
        lambda inp, k, **kw: (
            torch.tensor([[30.0, 10.0, 20.0]]),
            torch.tensor([[2, 0, 1]], dtype=torch.int32),
        ),
    )
    values, ids = topk(
        torch.tensor([[10.0, 20.0, 30.0, 0.0]]),
        3,
        sorted_index=True,
        abort_when_nan_found=False,
    )
    assert ids.tolist() == [[0, 1, 2]]
    assert values[0].tolist() == [10.0, 20.0, 30.0]


def test_short_row_nan_direct_copy(monkeypatch):
    import mate

    seen = {}

    def fake(inp, k, **kw):
        seen["input"] = inp
        return torch.tensor([[2.0, 1.0, -float("inf")]]), torch.tensor(
            [[1, 0, -1]], dtype=torch.int32
        )

    monkeypatch.setattr(mate, "topk", fake)
    x = torch.tensor([[float("nan"), 2.0, 1.0, 0.0]])
    end = torch.tensor([2], dtype=torch.int32)
    values, ids = topk(x, 3, end=end, abort_when_nan_found=True)
    assert torch.isneginf(seen["input"][0, 0])
    assert ids[0, :2].tolist() == [0, 1]
    assert torch.isnan(values[0, 0]) and values[0, 1].item() == 2.0


def test_dry_run_skips_generic_prep_and_postprocess(monkeypatch):
    import mate

    calls = []

    def fake_topk(inp, k, **kwargs):
        calls.append((tuple(inp.shape), k, kwargs["override_backend"]))
        return (
            torch.empty((inp.shape[0], k), dtype=torch.float32, device=inp.device),
            torch.empty((inp.shape[0], k), dtype=torch.int32, device=inp.device),
        )

    monkeypatch.setattr(mate, "topk", fake_topk)
    x = torch.randn(2, 6, dtype=torch.float32)
    values_out = torch.full((2, 3), -12345.0, dtype=torch.float32)
    ids_out = torch.full((2, 3), -12345, dtype=torch.int64)
    with monkeypatch.context() as context:
        context.setenv("MATE_DRY_RUN", "1")
        is_dry_run_enabled.cache_clear()
        try:
            got_values, got_ids = topk(
                x,
                3,
                sorted=True,
                output_value=values_out,
                output_idx=ids_out,
                indices_type=torch.int64,
                abort_when_nan_found=False,
            )
        finally:
            is_dry_run_enabled.cache_clear()
    assert calls == [((2, 6), 3, "musa")]
    assert got_values is values_out and got_ids is ids_out
    assert torch.all(values_out == -12345.0)
    assert torch.all(ids_out == -12345)


def test_rejects_mate_unsupported_topk():
    with pytest.raises(ValueError, match="2048"):
        topk(torch.ones((1, 4096)), 2049, abort_when_nan_found=False)


def test_bridge_uses_distinct_jit_name_and_mp31_flag(monkeypatch):
    captured = {}
    monkeypatch.setattr(
        "deep_select._build.gen_jit_spec",
        lambda name, sources, **kwargs: captured.update(
            name=name, sources=sources, kwargs=kwargs
        )
        or captured,
    )
    monkeypatch.setattr("deep_select._build.jit_env.MATE_MUSA_ARCH_LIST", ["mp31"])
    spec = gen_topk_deepselect_bridge_spec()
    assert spec["name"] == "topk_deepselect_bridge"
    assert spec["sources"] == [
        ROOT / "csrc" / "topk_indexer.mu",
        ROOT / "csrc" / "topk_deepselect_bridge.mu",
    ]
    assert "-DMATE_INDEXER_TME_MP31=1" in spec["kwargs"]["extra_cuda_cflags"]


@pytest.mark.parametrize(
    "raw_version,dev_suffix,expected_version,expected_dep",
    [
        ("1.2.3+daily\n", "7", "1.2.3.dev7+daily.musa", "mate==1.2.3.dev7+daily"),
        ("1.0+musa\n", None, "1.0+musa", "mate==1.0"),
        ("1.0+daily\n", None, "1.0+daily.musa", "mate==1.0+daily"),
    ],
)
def test_wheel_build_resolves_version_and_musa_suffix(
    tmp_path, raw_version, dev_suffix, expected_version, expected_dep
):
    copy = _copy_wrapper_tree(tmp_path, raw_version)
    dist = tmp_path / "dist"
    _run_build_hook(copy, dist, "build_wheel", dev_suffix=dev_suffix)
    with zipfile.ZipFile(next(dist.glob("*.whl"))) as archive:
        metadata = next(
            name for name in archive.namelist() if name.endswith(".dist-info/METADATA")
        )
        text = archive.read(metadata).decode()
        assert f"Version: {expected_version}" in text
        assert f"Requires-Dist: {expected_dep}" in text
        build_meta = archive.read("deep_select/_build_meta.py").decode()
        assert f'__version__ = "{expected_version}"' in build_meta


def test_packaging_files_are_dynamic():
    pyproject = (WRAPPER_SOURCE / "pyproject.toml").read_text(encoding="utf-8")
    assert 'dynamic = ["version", "dependencies"]' in pyproject
    assert "_mate_wrapper_requirements.txt" in pyproject
    assert (ROOT / "version.txt").read_text(encoding="utf-8").strip()


def test_sdist_builds_wheel_outside_checkout(tmp_path):
    copy = _copy_wrapper_tree(tmp_path, "1.2.3\n")
    dist = tmp_path / "dist"
    _run_build_hook(copy, dist, "build_sdist")
    unpacked = tmp_path / "unpacked"
    with tarfile.open(next(dist.glob("*.tar.gz"))) as archive:
        archive.extractall(unpacked, filter="data")
    # Remove the source tree: all metadata and the build backend must come
    # from the archive, with no version.txt or module import from the checkout.
    shutil.rmtree(tmp_path / "repo")
    _run_build_hook(next(unpacked.iterdir()), dist, "build_wheel")
    with zipfile.ZipFile(next(dist.glob("*.whl"))) as archive:
        metadata = next(
            name for name in archive.namelist() if name.endswith(".dist-info/METADATA")
        )
        text = archive.read(metadata).decode()
        assert "Version: 1.2.3+musa" in text
        assert "Requires-Dist: mate==1.2.3" in text
        assert "deep_select/interface.py" in archive.namelist()


def test_installed_wheel_can_load_beside_upstream(tmp_path):
    """Verify an installed wrapper wheel coexists with an upstream deep_select."""
    copy = _copy_wrapper_tree(tmp_path, "1.2.3\n")
    dist = tmp_path / "dist"
    _run_build_hook(copy, dist, "build_wheel")
    wheel = next(dist.glob("*.whl"))

    mate_site = tmp_path / "mate_site"
    with zipfile.ZipFile(wheel) as archive:
        archive.extractall(mate_site)

    upstream_site = tmp_path / "upstream_site"
    upstream_pkg = upstream_site / "deep_select"
    upstream_pkg.mkdir(parents=True)
    (upstream_pkg / "__init__.py").write_text(
        'PROVIDER = "upstream"\n', encoding="utf-8"
    )

    script = f"""
import importlib.util
import sys
from pathlib import Path

import deep_select as upstream

assert upstream.PROVIDER == "upstream"
installed_init = Path({str(mate_site / "deep_select" / "__init__.py")!r})
alias_name = "mate_deep_select_installed"
spec = importlib.util.spec_from_file_location(
    alias_name,
    installed_init,
    submodule_search_locations=[str(installed_init.parent)],
)
module = importlib.util.module_from_spec(spec)
sys.modules[alias_name] = module
spec.loader.exec_module(module)
assert module.topk.__module__ == alias_name + ".interface"
assert (
    sys.modules[alias_name + ".interface"].get_topk_deepselect_bridge_module.__module__
    == alias_name + "._build"
)
assert sys.modules["deep_select"] is upstream
"""
    env = {
        **os.environ,
        "PYTHONPATH": os.pathsep.join(
            path for path in (str(upstream_site), os.environ.get("PYTHONPATH")) if path
        ),
    }
    result = subprocess.run(
        [sys.executable, "-c", script],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert result.returncode == 0, result.stdout + result.stderr
