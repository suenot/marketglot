from pathlib import Path

import pytest
import yaml

from common.tests.candles import write_months
from indicator_tokenizer.dataset import CandleIndicatorDataset
from indicator_tokenizer.indicators.tokenizer import IndicatorTokenizer
from indicator_tokenizer.scripts import fit, inspect_indicators

DEFAULT = Path(__file__).resolve().parents[1] / "configs" / "default.yaml"


@pytest.fixture
def small(tmp_path):
    cfg = yaml.safe_load(DEFAULT.read_text())
    files = write_months(tmp_path / "data", ["2025-01", "2025-02", "2025-03"])
    cfg["data"].update(data_dir=str(tmp_path / "data"), train_months=["2025-01", "2025-02"])
    cfg["boundaries_dir"] = str(tmp_path / "boundaries")
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(cfg))
    return str(path), files, tmp_path / "boundaries"


def test_fit_saves_the_boundaries_a_model_would_train_on(small):
    config, files, directory = small
    fit.main(["--config", config])
    saved = IndicatorTokenizer()
    saved.load(directory)

    dataset = CandleIndicatorDataset(files[:2])
    raw = dataset.indicators()
    for name, ids in saved.encode(raw).items():
        assert (ids == dataset.indicator_ids[name]).all(), name


def test_inspect_prints_every_indicator(small, capsys):
    config, _, _ = small
    inspect_indicators.main(["--config", config, "--months", "2"])
    out = capsys.readouterr().out
    assert "2 month(s), 600 candles" in out
    for name in ("rsi", "macd_hist", "bollinger_pctb", "atr", "volume_ratio", "price_vs_sma"):
        assert name in out
