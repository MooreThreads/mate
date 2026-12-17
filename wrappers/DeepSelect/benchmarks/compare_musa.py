"""Compare providers using the unmodified upstream musa_bench.run_case."""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import statistics
import subprocess
import sys
import time

import torch
import torch_musa

MATE = Path(__file__).resolve().parents[3]


def load_module(name: str, path: Path, *, package: bool = False):
    spec = importlib.util.spec_from_file_location(
        name,
        path,
        submodule_search_locations=[str(path.parent)] if package else None,
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def git_head(path: Path) -> str:
    return subprocess.check_output(
        ["git", "-C", str(path), "rev-parse", "HEAD"], text=True
    ).strip()


def invoke(provider, tensor, k):
    return provider.topk(
        tensor,
        k,
        indices_type=torch.int32,
        return_value=False,
        abort_when_nan_found=False,
    )


def verify(provider, case):
    rows, width, k = case
    torch.manual_seed(9000 + rows + width + k)
    cpu_input = torch.randn((rows, width), dtype=torch.bfloat16)
    device_input = cpu_input.to("musa")
    values, indices = invoke(provider, device_input, k)
    torch.musa.synchronize()
    indices = indices.cpu().long()
    assert values is None
    assert tuple(indices.shape) == (rows, k)
    assert bool(((indices >= 0) & (indices < width)).all())
    sorted_indices = indices.sort(dim=1).values
    assert bool((sorted_indices[:, 1:] != sorted_indices[:, :-1]).all())
    selected = cpu_input.gather(1, indices).sort(dim=1).values
    reference = torch.topk(cpu_input, k, dim=1).values.sort(dim=1).values
    assert torch.equal(selected, reference), (
        case,
        (selected - reference).abs().max().item(),
    )
    return {
        "case": list(case),
        "per_row_values_exact": True,
        "unique_in_range_indices": True,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--rounds", type=int, default=4)
    parser.add_argument("--warmup", type=int, default=50)
    parser.add_argument("--iters", type=int, default=300)
    parser.add_argument("--output", type=Path, default=Path("comparison.json"))
    parser.add_argument(
        "--upstream",
        type=Path,
        required=True,
        help="MooreThreads/DeepSelect checkout with its MUSA extension built",
    )
    args = parser.parse_args()
    upstream_root = args.upstream.resolve()
    if not (upstream_root / "benchmarks/musa_bench.py").is_file():
        parser.error("--upstream must contain benchmarks/musa_bench.py")
    if min(args.rounds, args.warmup, args.iters) <= 0:
        parser.error("rounds, warmup and iters must be positive")
    sys.path[:0] = [str(upstream_root), str(MATE)]
    import deep_select as upstream

    mate_wrapper = load_module(
        "mate_deep_select_comparison",
        MATE / "wrappers/DeepSelect/deep_select/__init__.py",
        package=True,
    )
    bench = load_module(
        "upstream_musa_bench", upstream_root / "benchmarks/musa_bench.py"
    )
    providers = {"upstream": upstream, "mate": mate_wrapper}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    source_files = [
        "csrc/topk_indexer.mu",
        "include/mate/topk/topk_indexer.hpp",
        "include/mate/topk/topk_indexer_short.muh",
        "csrc/topk_deepselect_bridge.mu",
        "include/mate/topk/topk_indexer_bf16_parallel.muh",
        "include/mate/topk/topk_indexer_bf16_persist.muh",
        "wrappers/DeepSelect/deep_select/interface.py",
    ]
    report = {
        "upstream_commit": git_head(upstream_root),
        "mate_commit": git_head(MATE),
        "mate_source_sha256": {
            name: hashlib.sha256((MATE / name).read_bytes()).hexdigest()
            for name in source_files
        },
        "benchmark_sha256": hashlib.sha256(
            (upstream_root / "benchmarks/musa_bench.py").read_bytes()
        ).hexdigest(),
        "python": sys.executable,
        "cpu_affinity": sorted(os.sched_getaffinity(0))
        if hasattr(os, "sched_getaffinity")
        else None,
        "torch_num_threads": torch.get_num_threads(),
        "torch": torch.__version__,
        "torch_musa": torch_musa.__version__,
        "device": torch.musa.get_device_name(0),
        "capability": list(torch.musa.get_device_capability(0)),
        "environment": {
            key: os.environ.get(key)
            for key in (
                "MUSA_VISIBLE_DEVICES",
                "MUSA_HOME",
                "MUSA_PATH",
                "MATE_MCC",
                "MATE_MUSA_ARCH_LIST",
                "TORCH_MUSA_ARCH_LIST",
                "MATE_WORKSPACE_BASE",
                "TORCH_EXTENSIONS_DIR",
                "PYTHONNOUSERSITE",
                "CPATH",
            )
        },
        "provider_paths": {
            name: provider.__file__ for name, provider in providers.items()
        },
        "mcc_version": subprocess.check_output(
            [os.environ.get("MATE_MCC", "/usr/local/musa/bin/mcc"), "--version"],
            text=True,
        ),
        "warmup": args.warmup,
        "iters": args.iters,
        "rounds": args.rounds,
        "timing": "Unmodified upstream run_case; MUSA events around public API; synchronize each iteration; no cache flush; no graph; profiler disabled.",
        "initial_call_seconds": {},
        "correctness": [],
        "results": [],
        "summary": [],
    }
    print(
        json.dumps(
            {
                key: value
                for key, value in report.items()
                if key not in ("results", "summary")
            }
        ),
        flush=True,
    )
    for name, provider in providers.items():
        start = time.perf_counter()
        result = verify(provider, bench.CASES["short"][0])
        report["initial_call_seconds"][name] = time.perf_counter() - start
        print(
            f"FIRST_CALL {name}: {report['initial_call_seconds'][name]:.3f} s",
            flush=True,
        )
    for suite, cases in bench.CASES.items():
        for case in cases:
            for name, provider in providers.items():
                result = verify(provider, case)
                result.update(provider=name, suite=suite)
                report["correctness"].append(result)
                print(f"VERIFY {name} {case}: passed", flush=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    for round_id in range(args.rounds):
        order = ("upstream", "mate") if round_id % 2 == 0 else ("mate", "upstream")
        for suite, cases in bench.CASES.items():
            for case in cases:
                for name in order:
                    bench.deep_select = providers[name]
                    result = bench.run_case(
                        *case, args.warmup, args.iters, profile=False
                    )
                    assert result["max_sorted_value_diff"] == 0, result
                    result.update(provider=name, suite=suite, round=round_id + 1)
                    report["results"].append(result)
                    print(
                        f"ROUND {round_id + 1} {name} {case}: {1000 * result['event_median_ms']:.3f} us",
                        flush=True,
                    )
                    args.output.write_text(json.dumps(report, indent=2) + "\n")
    for suite, cases in bench.CASES.items():
        for case in cases:
            row = {"suite": suite, "case": list(case)}
            for name in providers:
                records = [
                    r
                    for r in report["results"]
                    if r["provider"] == name and r["case"] == list(case)
                ]
                medians = [r["event_median_ms"] for r in records]
                row[name] = {
                    "median_us": 1000 * statistics.median(medians),
                    "round_median_range_us": [1000 * min(medians), 1000 * max(medians)],
                    "p10_us": 1000
                    * statistics.median(r["event_p10_ms"] for r in records),
                    "p90_us": 1000
                    * statistics.median(r["event_p90_ms"] for r in records),
                    "wall_avg_us": 1000
                    * statistics.median(r["wall_avg_ms"] for r in records),
                }
            row["upstream_over_mate"] = (
                row["upstream"]["median_us"] / row["mate"]["median_us"]
            )
            report["summary"].append(row)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print("SUMMARY " + json.dumps(report["summary"]), flush=True)


if __name__ == "__main__":
    main()
