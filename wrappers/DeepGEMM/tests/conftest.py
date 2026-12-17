"""Pytest hooks for standalone DeepGEMM wrapper test runs."""

from __future__ import annotations

import pytest
import torch

from mate.testing.arch import MUSA_ARCH_CHECKER_ATTR, MUSA_ARCH_REQUIREMENT_ATTR


def _current_musa_cc() -> tuple[int | None, str]:
    if not hasattr(torch, "musa") or not torch.musa.is_available():
        return None, "MUSA device is unavailable"
    major, minor = torch.musa.get_device_capability()
    return int(major) * 10 + int(minor), ""


def pytest_collection_modifyitems(items: list[pytest.Item]) -> None:
    current_cc, detail = _current_musa_cc()
    for item in items:
        obj = getattr(item, "obj", None)
        checker = getattr(obj, MUSA_ARCH_CHECKER_ATTR, None)
        if checker is None:
            continue
        req = getattr(obj, MUSA_ARCH_REQUIREMENT_ATTR, None)
        if current_cc is None:
            item.add_marker(pytest.mark.skip(reason=detail))
        elif not checker(current_cc):
            item.add_marker(
                pytest.mark.skip(
                    reason=(
                        f"requires MUSA compute capability {req}, "
                        f"but current device is {current_cc}"
                    )
                )
            )
