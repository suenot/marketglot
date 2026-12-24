import numpy as np
import pytest
import yaml

from orderbook_encoder.dataset.orderbook_dataset import OrderbookDataset
from orderbook_encoder.scripts import build_samples
from orderbook_encoder.tests.test_sampler import SIDES, _write_delta, _write_snapshot

DAY = "2026-06-01"


@pytest.fixture
def day(tmp_path):
    folder = tmp_path / "raw" / "XRPUSDT" / "bybit" / DAY
    folder.mkdir(parents=True)
    return folder


@pytest.fixture
def built(tmp_path):
    path = tmp_path / "samples" / "XRPUSDT" / "bybit" / f"{DAY}.npz"
    path.parent.mkdir(parents=True)
    return path


def _build(tmp_path, *args):
    config = tmp_path / "config.yaml"
    config.write_text(yaml.safe_dump({
        "data": {"symbol": "XRPUSDT", "exchange": "bybit",
                 "raw_dir": str(tmp_path / "raw"), "samples_dir": str(tmp_path / "samples")},
        "sampling": {"depth": 2, "interval_sec": 1.0},
    }))
    build_samples.main(["--config", str(config), "--dates", DAY, *args])


def _write_old_samples(path):
    """The format before 0.5.0: ``ts`` in milliseconds."""
    np.savez_compressed(path, ts=np.arange(3) * 1000, features=np.zeros((3, 8), np.float32), mid=np.ones(3))


def _dataset(path):
    return OrderbookDataset([path], horizon_sec=3, threshold_pct=0.05, interval_sec=1.0)


def test_built_samples_can_be_trained_on(tmp_path, day, built):
    _write_snapshot(day, "00", [100.0, 101.0], [1.0, 1.0], SIDES)
    _write_delta(day, "00", [(s * 1000, "bid", 100.0, 2.0 + s) for s in range(10)])
    _build(tmp_path)
    assert len(_dataset(built)) == 7


def test_a_forced_rebuild_without_samples_removes_the_old_file(tmp_path, day, built):
    """Updates without a snapshot give no book, so the old samples of that day were wrong."""
    _write_old_samples(built)
    _write_delta(day, "00", [(s * 1000, "bid", 100.0, 2.0 + s) for s in range(10)])
    _build(tmp_path, "--force")
    assert not built.exists()


@pytest.mark.parametrize("folder_is_left", [False, True])
def test_a_forced_rebuild_without_raw_data_keeps_the_old_file(tmp_path, built, capsys, folder_is_left):
    """Without raw data the file cannot be made again, so it is not deleted."""
    if folder_is_left:
        (tmp_path / "raw" / "XRPUSDT" / "bybit" / DAY).mkdir(parents=True)
    _write_old_samples(built)
    _build(tmp_path, "--force")
    assert built.exists()
    assert "no raw data" in capsys.readouterr().out


def test_samples_built_before_0_5_0_say_how_to_rebuild_them(built):
    _write_old_samples(built)
    with pytest.raises(ValueError, match="build_samples.py --force"):
        _dataset(built)
