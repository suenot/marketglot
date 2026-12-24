"""Evaluate the price transformer on the test months.

Usage: python scripts/evaluate.py --checkpoint checkpoints/best.pt [--config configs/default.yaml]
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
from token_first_transformer.dataset.klines_dataset import KlinesDataset, load_tokenizers
from token_first_transformer.scripts.train import build_model


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--checkpoint", required=True)
    return parser.parse_args(argv)


def predict(cfg: dict, checkpoint: str | Path) -> tuple[KlinesDataset, np.ndarray]:
    """Return the test windows and the class the checkpoint predicts for each."""
    tokenizer = cfg["tokenizer"]
    tokenizers = load_tokenizers(Path(checkpoint).parent, tokenizer["delta"]["range_pct"],
                                 tokenizer["delta"]["step_pct"], tokenizer["bucket"]["n_bins"])
    test_ds = KlinesDataset.from_config(cfg, "test", tokenizers)

    device = pick_device(cfg["training"]["device"])
    model = build_model(cfg)
    model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True)["model_state_dict"])
    model.to(device).eval()

    loader = DataLoader(test_ds, batch_size=cfg["training"]["batch_size"])
    return test_ds, predict_classes(lambda batch: model(*(ids.to(device) for ids in batch[:3])), loader)



def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    test_ds, predictions = predict(load_config(args.config), args.checkpoint)
    print_report(test_ds.labels(), predictions)


if __name__ == "__main__":
    main()
