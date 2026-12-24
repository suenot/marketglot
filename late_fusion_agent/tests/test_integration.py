from torch.utils.data import DataLoader

from common.tests.candles import write_months
from indicator_tokenizer.dataset import CandleIndicatorDataset, collate
from late_fusion_agent.models.indicator_model import IndicatorModel
from late_fusion_agent.models.meta_model import MetaModel
from token_first_transformer.models.price_transformer import PriceTransformer


def test_full_pipeline(tmp_path):
    seq_len = 32
    ds = CandleIndicatorDataset(write_months(tmp_path, ["2025-01"]), seq_len=seq_len, target_horizon=10, target_threshold=0.001)
    assert len(ds) > 0

    dl = DataLoader(ds, batch_size=8, shuffle=False, collate_fn=collate)
    batch = next(iter(dl))
    delta, vol, vb, ind, labels = batch

    # Model A: candle tokens
    model_a = PriceTransformer(delta_vocab_size=122, bucket_vocab_size=10,
        delta_emb_dim=16, bucket_emb_dim=8, hidden_dim=32, num_layers=1, num_heads=2,
        ffn_dim=64, dropout=0.0, num_classes=3, seq_len=seq_len)
    logits_a = model_a(delta, vol, vb)
    assert logits_a.shape == (delta.shape[0], 3)

    # Model B
    model_b = IndicatorModel(vocab_sizes=[7,9,7,8,7,7], emb_dim=8, hidden_dim=32,
        num_layers=1, num_heads=2, ffn_dim=64, dropout=0.0, num_classes=3, seq_len=seq_len)
    logits_b = model_b(ind)
    assert logits_b.shape == (delta.shape[0], 3)

    # Meta
    meta = MetaModel(input_dim=6, hidden_dim=16, num_classes=3)
    fused = meta(logits_a.detach(), logits_b.detach())
    assert fused.shape == (delta.shape[0], 3)
