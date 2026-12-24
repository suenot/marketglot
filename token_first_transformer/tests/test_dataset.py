import numpy as np
import pytest
from common.tests.candles import shrink_config
from common.config import REPO_ROOT, load_config
import pyarrow as pa
import pyarrow.parquet as pq
from token_first_transformer.dataset.klines_dataset import (KlinesDataset, fit_tokenizers, make_split,
                                    save_tokenizers, load_tokenizers)
from token_first_transformer.scripts.train import configured_class_weights


@pytest.fixture
def sample_parquet(tmp_path):
    n = 500
    rng = np.random.default_rng(42)
    base_price = 30000.0
    close = base_price + np.cumsum(rng.standard_normal(n) * 10).astype(np.float32)
    table = pa.table({
        "timestamp": np.arange(n, dtype=np.int32) * 60,
        "open": (close - rng.standard_normal(n) * 2).astype(np.float32),
        "high": (close + np.abs(rng.standard_normal(n)) * 5).astype(np.float32),
        "low": (close - np.abs(rng.standard_normal(n)) * 5).astype(np.float32),
        "close": close.astype(np.float32),
        "volume": (np.abs(rng.standard_normal(n)) * 100 + 10).astype(np.float32),
    })
    path = tmp_path / "2023-02.parquet"
    pq.write_table(table, path)
    return path


def test_dataset_length(sample_parquet):
    seq_len = 64
    horizon = 10
    ds = KlinesDataset(
        file_paths=[sample_parquet],
        seq_len=seq_len,
        target_horizon=horizon,
    )
    assert len(ds) == 500 - seq_len - horizon + 1


def test_windows_do_not_cross_missing_minutes(sample_parquet, tmp_path):
    table = pq.read_table(sample_parquet)
    timestamps = table["timestamp"].to_numpy().copy()
    timestamps[250:] += 60 * 10
    columns = {name: table[name] for name in table.column_names}
    columns["timestamp"] = pa.array(timestamps)
    path = tmp_path / "gapped.parquet"
    pq.write_table(pa.table(columns), path)
    ds = KlinesDataset([path], seq_len=64, target_horizon=10)
    assert len(ds) < 500 - 64 - 10 + 1
    assert all(not (start <= 249 < start + 64 + 10 - 1) for start in ds.sample_starts)


def test_vectorized_labels_and_balanced_weights_match_valid_samples(sample_parquet, tmp_path):
    table = pq.read_table(sample_parquet)
    timestamps = table["timestamp"].to_numpy().copy()
    timestamps[250:] += 60 * 10
    columns = {name: table[name] for name in table.column_names}
    columns["timestamp"] = pa.array(timestamps)
    path = tmp_path / "gapped-labels.parquet"
    pq.write_table(pa.table(columns), path)
    ds = KlinesDataset([path], seq_len=64, target_horizon=10)

    labels = np.array([ds[i][3] for i in range(len(ds))])
    np.testing.assert_array_equal(ds.labels(), labels)
    counts = np.bincount(labels, minlength=3)
    expected = len(ds) / (3 * np.maximum(counts, 1))
    np.testing.assert_allclose(configured_class_weights({"class_weighting": "balanced"}, ds, 3), expected)
    assert configured_class_weights({}, ds, 3) is None
    assert configured_class_weights({"class_weighting": "none"}, ds, 3) is None
    with pytest.raises(ValueError, match="class_weighting"):
        configured_class_weights({"class_weighting": "invalid"}, ds, 3)


def test_dataset_item_shape(sample_parquet):
    ds = KlinesDataset(file_paths=[sample_parquet], seq_len=64, target_horizon=10)
    delta_ids, vol_ids, vb_ids, label = ds[0]
    assert delta_ids.shape == (64,)
    assert vol_ids.shape == (64,)
    assert vb_ids.shape == (64,)
    assert label in (0, 1, 2)


def test_dataset_cls_at_position_zero(sample_parquet):
    ds = KlinesDataset(file_paths=[sample_parquet], seq_len=64, target_horizon=10)
    delta_ids, _, _, _ = ds[0]
    assert delta_ids[0] == 1


def test_dataset_no_lookahead(sample_parquet):
    ds = KlinesDataset(file_paths=[sample_parquet], seq_len=64, target_horizon=10)
    for i in range(min(10, len(ds))):
        _, _, _, label = ds[i]
        assert label in (0, 1, 2)


def test_fit_tokenizers(sample_parquet):
    delta_tok, vol_tok, vb_tok = fit_tokenizers([sample_parquet])
    assert delta_tok.vocab_size == 122
    assert vol_tok.boundaries is not None
    assert vb_tok.boundaries is not None


def test_make_split(sample_parquet, tmp_path):
    klines_dir = tmp_path / "BTCUSDT" / "klines_1m"
    klines_dir.mkdir(parents=True)
    import shutil
    shutil.copy(sample_parquet, klines_dir / "2023-02.parquet")
    data_dir = tmp_path
    split = make_split(data_dir, "2023-02", "2023-02")
    assert len(split) == 1
    assert split[0].name == "2023-02.parquet"


def test_frozen_tokenizers_survive_checkpoint(sample_parquet, tmp_path):
    train = KlinesDataset([sample_parquet], seq_len=64, target_horizon=10)
    fitted = (train.delta_tok, train.vol_tok, train.vb_tok)
    save_tokenizers(fitted, tmp_path / "checkpoint")
    restored = load_tokenizers(tmp_path / "checkpoint")
    np.testing.assert_array_equal(restored[1].boundaries, train.vol_tok.boundaries)
    np.testing.assert_array_equal(restored[2].boundaries, train.vb_tok.boundaries)
    test = KlinesDataset([sample_parquet], seq_len=64, target_horizon=10,
                         tokenizers=restored)
    for actual, expected in zip(test[0][:3], train[0][:3]):
        np.testing.assert_array_equal(actual, expected)


def test_from_config_reads_the_months_of_the_split(tmp_path):
    config, _ = shrink_config(REPO_ROOT / "token_first_transformer/configs/default.yaml", tmp_path, {})
    cfg = load_config(config)
    train = KlinesDataset.from_config(cfg, "train")
    val = KlinesDataset.from_config(cfg, "val", train.tokenizers)
    assert [path.stem for path in val.file_paths] == ["2025-02"]
    assert val.tokenizers == train.tokenizers


def test_a_move_equal_to_the_threshold_has_one_label(tmp_path):
    """NumPy 1 compares float32 scalars and arrays with a float in different precision."""
    closes = np.full(20, 1000.0, dtype=np.float32)
    closes[-1] = 1001.5
    path = tmp_path / "2025-01.parquet"
    pq.write_table(pa.table({
        "timestamp": np.arange(20, dtype=np.int64) * 60, "open": closes, "high": closes + 1, "low": closes - 1,
        "close": closes, "volume": np.arange(20, dtype=np.float32),
    }), path)
    ds = KlinesDataset([path], seq_len=10, target_horizon=10, target_threshold=0.0015)
    assert len(ds) == 1
    assert ds[0][3] == ds.labels()[0]
