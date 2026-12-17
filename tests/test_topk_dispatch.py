"""Public mate.topk architecture dispatch and option validation tests (no GPU required)."""

import inspect

import pytest
import torch

import mate
from mate.topk_interface import MP31_ARCH, SUPPORTED_ARCHS


def test_topk_supports_mp31():
    assert MP31_ARCH in SUPPORTED_ARCHS


@pytest.mark.parametrize("target", SUPPORTED_ARCHS)
@pytest.mark.parametrize("backend", ["unknown", "moe", "router", "indexer"])
def test_topk_rejects_unknown_backend(monkeypatch, target, backend):
    monkeypatch.setattr("mate.topk_interface.resolve_target", lambda device: target)
    with pytest.raises(ValueError, match="Unsupported Topk backend"):
        mate.topk(torch.empty(2, 40), 4, override_backend=backend)


def test_topk_rejects_unsupported_architecture(monkeypatch):
    monkeypatch.setattr("mate.topk_interface.resolve_target", lambda device: (9, 9))
    with pytest.raises(NotImplementedError, match="does not support target mp99"):
        mate.topk(torch.empty(2, 40), 4)


@pytest.mark.parametrize("target", SUPPORTED_ARCHS)
@pytest.mark.parametrize(
    "changes,error,match",
    [
        ({"k": 0}, ValueError, "k must"),
        ({"k": 2049}, ValueError, "k must"),
        ({"k": True}, TypeError, "k must"),
        ({"dim": 0}, ValueError, "last dimension"),
        ({"output": "bad"}, ValueError, "output must"),
        ({"input": torch.ones(2, 4096, dtype=torch.int32)}, TypeError, "dtype"),
        ({"correction_bias": torch.zeros(4096)}, ValueError, "correction_bias"),
        ({"renormalize": True}, ValueError, "renormalize"),
        ({"renormalize": 1}, TypeError, "renormalize"),
        (
            {
                "input": torch.empty(2, 32),
                "k": 4,
                "lengths": torch.ones(2, dtype=torch.int32),
                "correction_bias": torch.zeros(32),
            },
            ValueError,
            "correction_bias",
        ),
        (
            {
                "input": torch.empty(2, 32),
                "k": 4,
                "lengths": torch.ones(2, dtype=torch.int32),
                "renormalize": True,
            },
            ValueError,
            "renormalize",
        ),
        ({"lengths": [3, 4]}, TypeError, "lengths"),
        ({"lengths": torch.ones(2, dtype=torch.int64)}, TypeError, "int32"),
        ({"lengths": torch.ones(2, 1, dtype=torch.int32)}, ValueError, "1-D"),
        ({"lengths": torch.ones(3, dtype=torch.int32)}, ValueError, "length"),
        (
            {"lengths": torch.ones(2, dtype=torch.int32, device="meta")},
            ValueError,
            "same device",
        ),
        ({"values": torch.empty(2, 8, dtype=torch.float16)}, TypeError, "values must"),
        ({"indices": torch.empty(2, 8, dtype=torch.int64)}, TypeError, "indices must"),
        ({"values": torch.empty(2, 9)}, ValueError, "shape"),
        (
            {"indices": torch.empty(8, 2, dtype=torch.int32).t()},
            ValueError,
            "contiguous",
        ),
        (
            {"input": torch.empty(1, 2**31, device="meta"), "k": 1},
            ValueError,
            "at most",
        ),
        ({"input": torch.empty(2, 3), "k": 4}, ValueError, "k must"),
    ],
)
def test_topk_rejects_invalid_options(monkeypatch, target, changes, error, match):
    monkeypatch.setattr("mate.topk_interface.resolve_target", lambda device: target)
    options = {"input": torch.empty(2, 4096), "k": 8}
    options.update(changes)
    with pytest.raises(error, match=match):
        mate.topk(**options, override_backend="musa")


def test_topk_signature_has_no_compute_capability_override():
    assert "override_cc" not in inspect.signature(mate.topk).parameters


def test_topk_rejects_compute_capability_override():
    with pytest.raises(TypeError, match="override_cc"):
        mate.topk(torch.empty(2, 40), 4, override_cc=31)


@pytest.mark.parametrize("backend", [None, "auto", "musa"])
def test_topk_infers_architecture_from_input_device(monkeypatch, backend):
    scores = torch.empty(2, 40)
    queried_devices = []

    def resolve(device):
        queried_devices.append(device)
        return (9, 9)

    monkeypatch.setattr("mate.topk_interface.resolve_target", resolve)
    with pytest.raises(NotImplementedError, match="does not support target mp99"):
        mate.topk(scores, 4, override_backend=backend)
    assert queried_devices == [scores.device]
