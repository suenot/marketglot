import yaml

from orderbook_encoder.dataset.orderbook_dataset import OrderbookDataset
from orderbook_encoder.scripts import build_samples
from orderbook_encoder.tests.test_sampler import SIDES, _write_delta, _write_snapshot


def test_built_samples_can_be_trained_on(tmp_path):
    day = tmp_path / "raw" / "XRPUSDT" / "bybit" / "2026-06-01"
    day.mkdir(parents=True)
    _write_snapshot(day, "00", [100.0, 101.0], [1.0, 1.0], SIDES)
    _write_delta(day, "00", [(s * 1000, "bid", 100.0, 2.0 + s) for s in range(10)])
    config = tmp_path / "config.yaml"
    config.write_text(yaml.safe_dump({
        "data": {"symbol": "XRPUSDT", "exchange": "bybit",
                 "raw_dir": str(tmp_path / "raw"), "samples_dir": str(tmp_path / "samples")},
        "sampling": {"depth": 2, "interval_sec": 1.0},
    }))
    build_samples.main(["--config", str(config), "--dates", "2026-06-01"])
    dataset = OrderbookDataset([tmp_path / "samples" / "XRPUSDT" / "bybit" / "2026-06-01.npz"],
                               horizon_sec=3, threshold_pct=0.05, interval_sec=1.0)
    assert len(dataset) == 7
