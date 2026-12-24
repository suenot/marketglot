"""The default config must hold numbers the optimizer can use."""
from pathlib import Path

import torch

from common.config import load_config

CONFIG = Path(__file__).resolve().parents[1] / "configs" / "default.yaml"


def test_default_learning_rate_builds_an_optimizer():
    # PyYAML reads "3e-4" (no dot) as a string, and AdamW rejects it.
    cfg = load_config(CONFIG)["training"]
    weight = torch.nn.Parameter(torch.zeros(1))
    torch.optim.AdamW([weight], lr=cfg["lr"], weight_decay=cfg["weight_decay"])
