"""Train the two base models and the meta-model.

Usage: python scripts/train.py [--config configs/default.yaml]
"""
from __future__ import annotations

import argparse
from pathlib import Path

from torch.utils.data import DataLoader

from common.config import load_config
from indicator_tokenizer.dataset import CandleIndicatorDataset, collate, save_tokenizers
from late_fusion_agent.models.indicator_model import IndicatorModel
from late_fusion_agent.models.meta_model import MetaModel
from late_fusion_agent.training.fusion_trainer import FusionTrainer
from token_first_transformer.models.price_transformer import PriceTransformer


def build_models(cfg: dict) -> tuple[PriceTransformer, IndicatorModel, MetaModel]:
    seq_len = cfg["sequence"]["length"]
    return (PriceTransformer(**cfg["model_a"], seq_len=seq_len),
            IndicatorModel(**cfg["model_b"], seq_len=seq_len),
            MetaModel(**cfg["meta_model"]))



def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/default.yaml")
    args = parser.parse_args(argv)
    cfg = load_config(args.config)
    training = cfg["training"]
    checkpoint_dir = Path(training["checkpoint_dir"])

    train_ds = CandleIndicatorDataset.from_config(cfg, "train")
    val_ds = CandleIndicatorDataset.from_config(cfg, "val", train_ds.tokenizers)
    save_tokenizers(train_ds.tokenizers, checkpoint_dir)
    print(f"Train windows: {len(train_ds):,}, val windows: {len(val_ds):,}")

    train_dl = DataLoader(train_ds, batch_size=training["batch_size"], shuffle=True, collate_fn=collate)
    val_dl = DataLoader(val_ds, batch_size=training["batch_size"], collate_fn=collate)
    FusionTrainer(
        *build_models(cfg), train_dl, val_dl,
        epochs_a=training["epochs_a"], epochs_b=training["epochs_b"], epochs_meta=training["epochs_meta"],
        lr=training["learning_rate"], weight_decay=training["weight_decay"],
        early_stop_patience=training["early_stop_patience"],
        device=training["device"], checkpoint_dir=checkpoint_dir,
    ).train_all()


if __name__ == "__main__":
    main()
