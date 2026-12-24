"""Evaluate the MoE trading model on the test months.

Usage: python scripts/evaluate.py [--checkpoint checkpoints/best_model.pt] [--config configs/default.yaml]
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from common.config import load_config
from common.device import pick_device
from common.evaluation import predict_classes, print_report
from indicator_tokenizer.dataset import CandleIndicatorDataset, load_tokenizers
from moe_trading_agent.scripts.train import build_model


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--checkpoint", default="checkpoints/best_model.pt")
    return parser.parse_args(argv)


def predict(cfg: dict, checkpoint: str | Path) -> tuple[CandleIndicatorDataset, np.ndarray]:
    """Return the test windows and the class the checkpoint predicts for each."""
    tokenizer = cfg["tokenizer"]
    tokenizers = load_tokenizers(Path(checkpoint).parent, tokenizer["delta"]["range_pct"],
                                 tokenizer["delta"]["step_pct"], tokenizer["bucket"]["n_bins"])
    test_ds = CandleIndicatorDataset.from_config(cfg, "test", tokenizers)

    device = pick_device(cfg["training"]["device"])
    model = build_model(cfg, tokenizers)
    model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True)["model_state_dict"])
    model.to(device).eval()

    def logits_of(batch: tuple) -> torch.Tensor:
        delta_ids, vol_ids, vb_ids, indicators, _ = batch
        logits, _aux_loss = model(delta_ids.to(device), vol_ids.to(device), vb_ids.to(device),
                                  {name: ids.to(device) for name, ids in indicators.items()})
        return logits

    loader = DataLoader(test_ds, batch_size=cfg["training"]["batch_size"])
    return test_ds, predict_classes(logits_of, loader)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    test_ds, predictions = predict(load_config(args.config), args.checkpoint)
    print_report(test_ds.labels(), predictions)


if __name__ == "__main__":
    main()
