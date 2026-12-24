"""Candle and indicator tokens for the models that read both streams."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from torch.utils.data import default_collate

from indicator_tokenizer.indicators.computer import INDICATORS, IndicatorComputer
from indicator_tokenizer.indicators.tokenizer import IndicatorTokenizer
from token_first_transformer.dataset import klines_dataset
from token_first_transformer.dataset.klines_dataset import KlinesDataset, make_split
from token_first_transformer.tokenizer.bucket_tokenizer import BucketTokenizer
from token_first_transformer.tokenizer.delta_tokenizer import DeltaTokenizer

Tokenizers = tuple[DeltaTokenizer, BucketTokenizer, BucketTokenizer, IndicatorTokenizer]


def save_tokenizers(tokenizers: Tokenizers, directory: Path) -> None:
    directory = Path(directory)
    klines_dataset.save_tokenizers(tokenizers[:3], directory)
    tokenizers[3].save(directory / "indicators")


def load_tokenizers(directory: Path, range_pct: float = 3.0, step_pct: float = 0.05,
                    n_bins: int = 8) -> Tokenizers:
    directory = Path(directory)
    indicators = IndicatorTokenizer()
    indicators.load(directory / "indicators")
    return (*klines_dataset.load_tokenizers(directory, range_pct, step_pct, n_bins), indicators)


class CandleIndicatorDataset(KlinesDataset):
    """``KlinesDataset`` windows plus the indicator tokens of the same bars.

    Indicators are computed once on the continuous series and then cut into
    windows, so a bar has the same tokens in every window and the tokens match
    the boundaries, which are fitted on that series too.
    """

    def __init__(self, file_paths: list[Path], *args, tokenizers: Tokenizers | None = None, **kwargs) -> None:
        super().__init__(file_paths, *args, tokenizers=tokenizers[:3] if tokenizers else None, **kwargs)
        indicators = IndicatorComputer().compute_series(self.timestamps, {
            "high": self.highs, "low": self.lows, "close": self.closes, "volume": self.volumes,
        })
        if tokenizers:
            self.ind_tok = tokenizers[3]
        else:
            self.ind_tok = IndicatorTokenizer()
            self.ind_tok.fit(indicators)
        self.indicator_ids = self.ind_tok.encode(indicators)

    @classmethod
    def from_config(cls, cfg: dict, split: str, tokenizers: Tokenizers | None = None) -> CandleIndicatorDataset:
        """Build the ``train``, ``val`` or ``test`` split of a project config."""
        data, sequence, tokenizer = cfg["data"], cfg["sequence"], cfg["tokenizer"]
        start, end = data[f"{split}_months"]
        files = make_split(Path(data["data_dir"]), start, end, symbol=data["symbol"])
        if not files:
            raise ValueError(f"No {data['symbol']} candles for the {split} split ({start}..{end}) "
                             f"in {data['data_dir']}")
        return cls(files, seq_len=sequence["length"], target_horizon=sequence["target_horizon"],
                   target_threshold=sequence["target_threshold"], range_pct=tokenizer["delta"]["range_pct"],
                   step_pct=tokenizer["delta"]["step_pct"], n_bins=tokenizer["bucket"]["n_bins"],
                   tokenizers=tokenizers)

    @property
    def tokenizers(self) -> Tokenizers:
        return self.delta_tok, self.vol_tok, self.vb_tok, self.ind_tok

    def __getitem__(self, idx: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, np.ndarray], int]:
        delta_ids, vol_ids, vb_ids, label = super().__getitem__(idx)
        start = int(self.sample_starts[idx])
        indicators = {name: ids[start:start + self.seq_len] for name, ids in self.indicator_ids.items()}
        return delta_ids, vol_ids, vb_ids, indicators, label


def collate(batch: list) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, list[torch.Tensor], torch.Tensor]:
    """Batch samples, with the indicators as a list in the order the models expect."""
    delta_ids, vol_ids, vb_ids, indicators, labels = default_collate(batch)
    return delta_ids, vol_ids, vb_ids, [indicators[name] for name in INDICATORS], labels
