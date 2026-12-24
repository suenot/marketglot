import torch
from torch.utils.data import DataLoader

from common.tests.candles import write_months
from indicator_tokenizer.dataset import CandleIndicatorDataset, collate
from multimodal_encoder.models.multimodal_model import MultimodalEncoder


def test_pipeline(tmp_path):
    ds = CandleIndicatorDataset(write_months(tmp_path, ["2025-01"]), seq_len=32, target_horizon=10, target_threshold=0.001)
    assert len(ds) > 0
    dl = DataLoader(ds, batch_size=8, shuffle=False, collate_fn=collate)
    delta, vol, vb, ind, y = next(iter(dl))

    model = MultimodalEncoder(delta_vocab_size=122, bucket_vocab_size=10, delta_emb_dim=16, bucket_emb_dim=8,
        candle_proj_dim=32, ind_emb_dim=8, ind_proj_dim=32, hidden_dim=64, num_layers=1, num_heads=2,
        ffn_dim=128, dropout=0.0, num_classes=3, seq_len=32)
    logits = model(delta, vol, vb, ind)
    assert logits.shape == (delta.shape[0], 3)

    # Quick train step
    loss = torch.nn.CrossEntropyLoss()(logits, y)
    loss.backward()
    assert loss.item() > 0
