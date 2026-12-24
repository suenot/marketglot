"""Train the token-first transformer model.

Usage: python scripts/train.py [--config configs/default.yaml]
"""
from __future__ import annotations

import argparse
import random
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from common.config import load_config
from common.training import compute_class_weights
from token_first_transformer.dataset.klines_dataset import KlinesDataset, load_tokenizers, save_tokenizers
from token_first_transformer.training.trainer import Trainer, ResumableRandomSampler
from token_first_transformer.models.price_transformer import PriceTransformer


def seed_all(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if hasattr(torch, "mps") and hasattr(torch.mps, "manual_seed") and torch.backends.mps.is_available():
        torch.mps.manual_seed(seed)


def configured_class_weights(training_cfg: dict, train_ds: KlinesDataset,
                             num_classes: int) -> list[float] | None:
    mode = training_cfg.get("class_weighting", "none")
    if mode is None or mode == "none":
        return None
    if mode != "balanced":
        raise ValueError(f"Unsupported training.class_weighting: {mode!r}")
    return compute_class_weights(train_ds.labels(), num_classes=num_classes)


def build_model(cfg: dict) -> PriceTransformer:
    return PriceTransformer(**cfg["model"], seq_len=cfg["sequence"]["length"])


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--resume", type=Path)
    args = parser.parse_args(argv)

    cfg = load_config(args.config)
    seed_all(int(cfg["training"]["seed"]))

    tok_cfg = cfg["tokenizer"]
    train_ds = KlinesDataset.from_config(cfg, "train", load_tokenizers(
        args.resume.parent, tok_cfg["delta"]["range_pct"], tok_cfg["delta"]["step_pct"], tok_cfg["bucket"]["n_bins"],
    ) if args.resume else None)
    val_ds = KlinesDataset.from_config(cfg, "val", train_ds.tokenizers)
    print(f"Train files: {len(train_ds.file_paths)}, Val files: {len(val_ds.file_paths)}")
    save_tokenizers(train_ds.tokenizers, Path(cfg["training"]["checkpoint_dir"]))

    train_dl = DataLoader(train_ds, batch_size=cfg["training"]["batch_size"],
                          sampler=ResumableRandomSampler(train_ds, seed=int(cfg["training"]["seed"])),
                          generator=torch.Generator(), num_workers=0)
    val_dl = DataLoader(val_ds, batch_size=cfg["training"]["batch_size"], shuffle=False, num_workers=0)

    class_weights = configured_class_weights(cfg["training"], train_ds, cfg["model"]["num_classes"])
    if class_weights is not None:
        print(f"Class weights: {class_weights}")
    model = build_model(cfg)
    total_params = sum(p.numel() for p in model.parameters())
    print(f"Model parameters: {total_params:,}")

    trainer = Trainer(
        model=model, train_loader=train_dl, val_loader=val_dl,
        class_weights=class_weights,
        epochs=cfg["training"]["epochs"],
        lr=cfg["training"]["learning_rate"],
        weight_decay=cfg["training"]["weight_decay"],
        grad_accum_steps=cfg["training"]["grad_accum_steps"],
        early_stop_patience=cfg["training"]["early_stop_patience"],
        device=cfg["training"]["device"],
        checkpoint_dir=Path(cfg["training"]["checkpoint_dir"]),
        resume_from=args.resume,
        seed=int(cfg["training"]["seed"]),
        checkpoint_every_steps=int(cfg["training"].get("checkpoint_every_steps", 100)),
    )
    trainer.train()


if __name__ == "__main__":
    main()
