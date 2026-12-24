import pandas as pd
import pytest

from common.tests.candles import write_months
from kronos_baseline.finetune import prepare_csv
from kronos_baseline.scripts import evaluate

DAY = 1440  # one-minute candles


def _export(tmp_path, *args):
    out = tmp_path / "out" / "klines.csv"
    prepare_csv.main(["--data-root", str(tmp_path / "data"), "--out", str(out), *args])
    return pd.read_csv(out, parse_dates=["timestamps"])


def test_the_default_export_is_the_training_split(tmp_path):
    """Validation, test and later months must not leak into finetuning."""
    write_months(tmp_path / "data", ["2025-05", "2025-06", "2025-07", "2026-03"], n=100)
    csv = _export(tmp_path)
    assert list(csv.columns) == ["timestamps", "open", "high", "low", "close", "volume", "amount"]
    assert len(csv) == 200
    assert csv["timestamps"].iloc[-1] == pd.Timestamp(60 * 199, unit="s")


def test_days_are_counted_back_from_the_end_of_the_range(tmp_path):
    write_months(tmp_path / "data", ["2025-05", "2025-06", "2025-07"], n=2 * DAY)
    csv = _export(tmp_path, "--days", "1")
    assert len(csv) == DAY
    assert csv["timestamps"].iloc[-1] == pd.Timestamp(60 * (4 * DAY - 1), unit="s")


def test_another_range_has_to_be_asked_for(tmp_path):
    write_months(tmp_path / "data", ["2025-06", "2025-07", "2025-08"], n=100)
    assert len(_export(tmp_path, "--start", "2025-07", "--end", "2025-08")) == 200


def test_an_empty_range_is_an_error(tmp_path):
    write_months(tmp_path / "data", ["2025-07"], n=100)
    with pytest.raises(FileNotFoundError, match="2023-02..2025-06"):
        _export(tmp_path)


def test_the_evaluation_reads_the_test_split_only(tmp_path):
    """The months before it are validation, the months after it are the holdout."""
    write_months(tmp_path / "data", ["2025-10", "2025-11", "2026-02", "2026-03"], n=100)
    args = evaluate.parse_args(["--data-root", str(tmp_path / "data")])
    candles = evaluate.load_symbol(args, "BTCUSDT")
    assert candles["timestamp"].tolist() == [60 * i for i in range(100, 300)]


def test_the_evaluation_can_read_fewer_months(tmp_path):
    write_months(tmp_path / "data", ["2025-11", "2026-02"], n=100)
    args = evaluate.parse_args(["--data-root", str(tmp_path / "data"), "--max-files", "1"])
    assert evaluate.load_symbol(args, "BTCUSDT")["timestamp"].tolist() == [60 * i for i in range(100, 200)]
