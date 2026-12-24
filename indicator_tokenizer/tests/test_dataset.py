"""Every window must carry the indicator values of the continuous series."""
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from torch.utils.data import DataLoader

from common.tests.candles import make_candles, write_months
from indicator_tokenizer.dataset import (INDICATORS, CandleIndicatorDataset, collate,
                                         load_tokenizers, save_tokenizers)
from indicator_tokenizer.indicators.computer import IndicatorComputer

SEQ_LEN, HORIZON = 64, 10
WINDOW = SEQ_LEN + HORIZON


def make_dataset(table: pa.Table, path, **kwargs) -> CandleIndicatorDataset:
    pq.write_table(table, path)
    return CandleIndicatorDataset([path], seq_len=SEQ_LEN, target_horizon=HORIZON, **kwargs)


def encode_series(ds: CandleIndicatorDataset, table: pa.Table) -> dict[str, np.ndarray]:
    ohlcv = {name: table[name].to_numpy() for name in ("open", "high", "low", "close", "volume")}
    return ds.ind_tok.encode(IndicatorComputer().compute_all(ohlcv))


def test_item_shapes_and_vocabularies(tmp_path):
    ds = make_dataset(make_candles(), tmp_path / "2025-01.parquet")
    delta, vol, vb, indicators, label = ds[0]
    assert delta.shape == vol.shape == vb.shape == (SEQ_LEN,)
    assert tuple(indicators) == INDICATORS
    sizes = ds.ind_tok.vocab_sizes()
    for name, ids in indicators.items():
        assert ids.shape == (SEQ_LEN,)
        assert 0 <= ids.min() and ids.max() < sizes[name]
    assert label in (0, 1, 2)


def test_window_tokens_match_the_continuous_series(tmp_path):
    table = make_candles()
    ds = make_dataset(table, tmp_path / "2025-01.parquet")
    expected = encode_series(ds, table)
    for start in (0, 100, len(ds) - 1):
        for name, ids in ds[start][3].items():
            np.testing.assert_array_equal(ids, expected[name][start:start + SEQ_LEN], err_msg=name)


def test_windows_do_not_cross_a_gap(tmp_path):
    ds = make_dataset(make_candles(500, gap_after=250), tmp_path / "2025-01.parquet")
    assert len(ds) == 2 * (250 - WINDOW + 1)


def test_indicators_restart_after_a_gap(tmp_path):
    table = make_candles(500, gap_after=250)
    ds = make_dataset(table, tmp_path / "2025-01.parquet")
    expected = encode_series(ds, table.slice(250))
    first_after_gap = int(np.searchsorted(ds.sample_starts, 250))
    for name, ids in ds[first_after_gap][3].items():
        np.testing.assert_array_equal(ids, expected[name][:SEQ_LEN], err_msg=name)


def test_indicator_tokens_do_not_depend_on_the_price_level(tmp_path):
    # Boundaries are fitted once and used for years: the same relative move
    # must give the same token at 30,000 and at 240,000. Powers of two keep
    # the float arithmetic exact.
    ds = make_dataset(make_candles(), tmp_path / "2025-01.parquet")
    scaled = make_dataset(make_candles(price_scale=8), tmp_path / "2025-02.parquet", tokenizers=ds.tokenizers)
    for name, ids in scaled[100][3].items():
        np.testing.assert_array_equal(ids, ds[100][3][name], err_msg=name)


def test_given_tokenizers_are_not_refitted(tmp_path):
    train = make_dataset(make_candles(seed=1), tmp_path / "2025-01.parquet")
    boundaries = train.ind_tok.atr.boundaries.copy()
    val = make_dataset(make_candles(seed=2), tmp_path / "2025-02.parquet", tokenizers=train.tokenizers)
    assert val.tokenizers == train.tokenizers
    np.testing.assert_array_equal(val.ind_tok.atr.boundaries, boundaries)


def test_tokenizers_survive_a_checkpoint(tmp_path):
    path = tmp_path / "2025-01.parquet"
    ds = make_dataset(make_candles(), path)
    save_tokenizers(ds.tokenizers, tmp_path / "checkpoint")
    restored = make_dataset(make_candles(), path, tokenizers=load_tokenizers(tmp_path / "checkpoint"))
    for actual, expected in zip(restored[50][:3], ds[50][:3]):
        np.testing.assert_array_equal(actual, expected)
    for name, ids in restored[50][3].items():
        np.testing.assert_array_equal(ids, ds[50][3][name], err_msg=name)


def test_collate_lists_indicators_in_model_order(tmp_path):
    ds = make_dataset(make_candles(), tmp_path / "2025-01.parquet")
    delta, _, _, indicators, labels = next(iter(DataLoader(ds, batch_size=4, collate_fn=collate)))
    assert delta.shape == (4, SEQ_LEN)
    assert labels.shape == (4,)
    for name, ids in zip(INDICATORS, indicators, strict=True):
        np.testing.assert_array_equal(ids[2].numpy(), ds[2][3][name])


def make_config(data_dir) -> dict:
    return {
        "data": {"data_dir": str(data_dir), "symbol": "BTCUSDT",
                 "train_months": ["2025-01", "2025-02"], "test_months": ["2025-03", "2025-03"]},
        "sequence": {"length": SEQ_LEN, "target_horizon": HORIZON, "target_threshold": 0.0015},
        "tokenizer": {"delta": {"range_pct": 3.0, "step_pct": 0.05}, "bucket": {"n_bins": 8}},
    }


def test_from_config_reads_the_months_of_the_split(tmp_path):
    write_months(tmp_path, ["2025-01", "2025-02", "2025-03"], n=300)
    train = CandleIndicatorDataset.from_config(make_config(tmp_path), "train")
    test = CandleIndicatorDataset.from_config(make_config(tmp_path), "test", train.tokenizers)
    assert len(train) == 600 - WINDOW + 1
    assert len(test) == 300 - WINDOW + 1
    assert test.tokenizers == train.tokenizers


def test_from_config_rejects_a_split_without_files(tmp_path):
    write_months(tmp_path, ["2025-01"])
    with pytest.raises(ValueError, match="2025-03"):
        CandleIndicatorDataset.from_config(make_config(tmp_path), "test")
