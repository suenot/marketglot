"""Print statistics of the indicator values, as the tokenizers see them."""
from __future__ import annotations

import argparse
from pathlib import Path

from common.config import load_config
from indicator_tokenizer.dataset import CandleIndicatorDataset
from token_first_transformer.dataset.klines_dataset import make_split


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--months", default=1, type=int, help="how many training months to read")
    args = parser.parse_args(argv)

    data = load_config(args.config)["data"]
    files = make_split(Path(data["data_dir"]), *data["train_months"], symbol=data["symbol"])[:args.months]
    if not files:
        raise SystemExit(f"No {data['symbol']} candles for {data['train_months']} in {data['data_dir']}")
    dataset = CandleIndicatorDataset(files)
    print(f"{len(files)} month(s), {len(dataset.closes)} candles")
    for name, values in dataset.indicators().items():
        print(f"  {name:15s}  min={values.min():12.6f}  max={values.max():12.6f}  "
              f"mean={values.mean():12.6f}  std={values.std():12.6f}")


if __name__ == "__main__":
    main()
