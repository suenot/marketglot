import pytest

from common.device import pick_device


@pytest.mark.parametrize("mps,cuda,expected", [
    (True, True, "mps"), (False, True, "cuda"), (False, False, "cpu"),
])
def test_auto_prefers_mps_then_cuda(monkeypatch, mps, cuda, expected):
    monkeypatch.setattr("torch.backends.mps.is_available", lambda: mps)
    monkeypatch.setattr("torch.cuda.is_available", lambda: cuda)
    assert pick_device("auto") == expected


def test_explicit_device_is_returned_unchanged():
    assert pick_device("cuda:1") == "cuda:1"
