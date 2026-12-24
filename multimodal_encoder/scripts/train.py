"""Train the multimodal encoder.

Usage: python scripts/train.py [--config configs/default.yaml]
"""
from __future__ import annotations

import argparse
from pathlib import Path

from torch.utils.data import DataLoader

from common.config import load_config
from indicator_tokenizer.dataset import CandleIndicatorDataset, collate, save_tokenizers
from multimodal_encoder.models.multimodal_model import MultimodalEncoder
from multimodal_encoder.training.trainer import Trainer


def build_model(cfg: dict) -> MultimodalEncoder:
    candle, indicator, fusion = (cfg["model"][part] for part in ("candle", "indicator", "fusion"))
    return MultimodalEncoder(
        delta_vocab_size=candle["delta_vocab_size"], bucket_vocab_size=candle["bucket_vocab_size"],
        delta_emb_dim=candle["delta_emb_dim"], bucket_emb_dim=candle["bucket_emb_dim"],
        candle_proj_dim=candle["proj_dim"], ind_vocab_sizes=indicator["vocab_sizes"],
        ind_emb_dim=indicator["emb_dim"], ind_proj_dim=indicator["proj_dim"],
        **fusion, seq_len=cfg["sequence"]["length"],
    )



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

    model = build_model(cfg)
    print(f"Model parameters: {sum(p.numel() for p in model.parameters()):,}")
    Trainer(
        model,
        DataLoader(train_ds, batch_size=training["batch_size"], shuffle=True, collate_fn=collate),
        DataLoader(val_ds, batch_size=training["batch_size"], collate_fn=collate),
        epochs=training["epochs"], lr=training["learning_rate"], weight_decay=training["weight_decay"],
        early_stop_patience=training["early_stop_patience"],
        device=training["device"], checkpoint_dir=checkpoint_dir,
    ).train()


if __name__ == "__main__":
    main()
