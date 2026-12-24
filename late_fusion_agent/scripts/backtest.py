"""Backtest the model on the test months.

Usage: python scripts/backtest.py [--checkpoint-dir checkpoints] [--config configs/default.yaml]
"""
from __future__ import annotations

from common.backtest import backtest_dataset, print_result
from common.config import load_config
from late_fusion_agent.scripts.evaluate import parse_args, predict


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    cfg = load_config(args.config)
    test_ds, predictions = predict(cfg, args.checkpoint_dir)
    print_result(backtest_dataset(test_ds, predictions, cfg["backtest"]))


if __name__ == "__main__":
    main()
