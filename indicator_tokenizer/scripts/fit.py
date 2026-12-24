"""Fit the indicator tokenizers on the training months and save the boundaries."""
from __future__ import annotations

import argparse
from pathlib import Path

from common.config import load_config
from indicator_tokenizer.dataset import CandleIndicatorDataset
from token_first_transformer.dataset.klines_dataset import make_split


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/default.yaml")
    args = parser.parse_args(argv)

    cfg = load_config(args.config)
    data = cfg["data"]
    files = make_split(Path(data["data_dir"]), *data["train_months"], symbol=data["symbol"])
    if not files:
        raise SystemExit(f"No {data['symbol']} candles for {data['train_months']} in {data['data_dir']}")
    dataset = CandleIndicatorDataset(files)
    dataset.ind_tok.save(Path(cfg["boundaries_dir"]))

    print(f"Fitted on {len(files)} month(s), {len(dataset.closes):,} candles")
    print(f"Boundaries saved to {cfg['boundaries_dir']}/")
    for name, size in dataset.ind_tok.vocab_sizes().items():
        print(f"  {name}: vocab_size={size}")


if __name__ == "__main__":
    main()
