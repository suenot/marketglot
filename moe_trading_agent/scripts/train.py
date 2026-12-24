"""Train the MoE trading model.

Usage: python scripts/train.py [--config configs/default.yaml]
"""
from __future__ import annotations

import argparse
from pathlib import Path

from torch.utils.data import DataLoader

from common.config import load_config
from common.training import compute_class_weights
from indicator_tokenizer.dataset import CandleIndicatorDataset, Tokenizers, save_tokenizers
from moe_trading_agent.models.moe_model import MoETradingModel
from moe_trading_agent.training.trainer import Trainer


def build_model(cfg: dict, tokenizers: Tokenizers) -> MoETradingModel:
    delta, volatility, *_ = tokenizers
    return MoETradingModel(**cfg["model"], seq_len=cfg["sequence"]["length"],
                           delta_vocab_size=delta.vocab_size, bucket_vocab_size=volatility.vocab_size)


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

    model = build_model(cfg, train_ds.tokenizers)
    print(f"Model parameters: {sum(p.numel() for p in model.parameters()):,}")
    Trainer(
        model,
        DataLoader(train_ds, batch_size=training["batch_size"], shuffle=True),
        DataLoader(val_ds, batch_size=training["batch_size"]),
        class_weights=compute_class_weights(train_ds.labels(), cfg["model"]["num_classes"]),
        lr=training["lr"], weight_decay=training["weight_decay"],
        aux_loss_lambda=training["aux_loss_lambda"], patience=training["patience"],
        device=training["device"], checkpoint_dir=checkpoint_dir,
    ).train(epochs=training["epochs"])


if __name__ == "__main__":
    main()
