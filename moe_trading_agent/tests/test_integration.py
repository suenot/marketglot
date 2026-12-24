"""Integration test: mock parquet -> dataset -> model forward -> loss backward."""
import torch
from torch.utils.data import DataLoader

from common.tests.candles import write_months
from indicator_tokenizer.dataset import CandleIndicatorDataset
from moe_trading_agent.models.moe_model import MoETradingModel


def test_full_pipeline(tmp_path):
    """Mock parquet -> dataset -> model forward -> loss backward -> verify shapes."""
    dataset = CandleIndicatorDataset(write_months(tmp_path, ["2025-01"]))

    # Create dataloader
    loader = DataLoader(dataset, batch_size=4, shuffle=False)
    batch = next(iter(loader))
    delta_ids, vol_ids, vb_ids, ind_dict, labels = batch

    # Verify batch shapes
    assert delta_ids.shape == (4, 128)
    assert labels.shape == (4,)

    # Create model (smaller for test speed)
    model = MoETradingModel(
        seq_len=128, num_experts=4, top_k=2, num_layers=2,
        num_heads=4, dim=256, hidden_dim=512, dropout=0.1, num_classes=3,
    )

    # Forward pass
    logits, aux_loss = model(delta_ids, vol_ids, vb_ids, ind_dict)
    assert logits.shape == (4, 3), f"Expected logits (4, 3), got {logits.shape}"
    assert aux_loss.dim() == 0, f"aux_loss should be scalar"
    assert torch.isfinite(logits).all(), "Logits contain NaN/Inf"

    # Compute loss
    ce_loss = torch.nn.functional.cross_entropy(logits, labels)
    loss = ce_loss + 0.01 * aux_loss
    assert torch.isfinite(loss), f"Loss is not finite: {loss}"

    # Backward pass
    loss.backward()

    # Verify gradients exist
    grad_count = 0
    for name, param in model.named_parameters():
        if param.requires_grad and param.grad is not None:
            grad_count += 1
    assert grad_count > 0, "No gradients computed"
