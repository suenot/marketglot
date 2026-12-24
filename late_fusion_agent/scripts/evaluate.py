"""Evaluate the late-fusion pipeline on the test months.

Usage: python scripts/evaluate.py [--checkpoint-dir checkpoints] [--config configs/default.yaml]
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
from indicator_tokenizer.dataset import CandleIndicatorDataset, collate, load_tokenizers
from late_fusion_agent.scripts.train import build_models


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--checkpoint-dir", default="checkpoints")
    return parser.parse_args(argv)


def predict(cfg: dict, checkpoint_dir: str | Path) -> tuple[CandleIndicatorDataset, np.ndarray]:
    """Return the test windows and the class the fused models predict for each."""
    checkpoint_dir = Path(checkpoint_dir)
    tokenizer = cfg["tokenizer"]
    tokenizers = load_tokenizers(checkpoint_dir, tokenizer["delta"]["range_pct"],
                                 tokenizer["delta"]["step_pct"], tokenizer["bucket"]["n_bins"])
    test_ds = CandleIndicatorDataset.from_config(cfg, "test", tokenizers)

    device = pick_device(cfg["training"]["device"])
    models = build_models(cfg)
    for model, name in zip(models, ("model_a_best.pt", "model_b_best.pt", "meta_model.pt")):
        model.load_state_dict(torch.load(checkpoint_dir / name, map_location="cpu", weights_only=True))
        model.to(device).eval()
    candle_model, indicator_model, meta_model = models

    def logits_of(batch: tuple) -> torch.Tensor:
        delta_ids, vol_ids, vb_ids, indicators, _ = batch
        return meta_model(candle_model(delta_ids.to(device), vol_ids.to(device), vb_ids.to(device)),
                          indicator_model([ids.to(device) for ids in indicators]))

    loader = DataLoader(test_ds, batch_size=cfg["training"]["batch_size"], collate_fn=collate)
    return test_ds, predict_classes(logits_of, loader)



def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    test_ds, predictions = predict(load_config(args.config), args.checkpoint_dir)
    print_report(test_ds.labels(), predictions)


if __name__ == "__main__":
    main()
