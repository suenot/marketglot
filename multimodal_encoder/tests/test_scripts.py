"""The three scripts must work together on the default config, scaled down."""
from pathlib import Path

from common.tests.candles import shrink_config
from multimodal_encoder.scripts import backtest, evaluate, train

CONFIG = Path(__file__).resolve().parents[1] / "configs" / "default.yaml"
SMALL = {
    "model": {
        "candle": {"delta_emb_dim": 16, "bucket_emb_dim": 8, "proj_dim": 32},
        "indicator": {"emb_dim": 8, "proj_dim": 32},
        "fusion": {"hidden_dim": 32, "num_layers": 1, "num_heads": 2, "ffn_dim": 64},
    },
    "training": {"epochs": 1},
}


def test_train_evaluate_backtest(tmp_path, capsys):
    config, checkpoints = shrink_config(CONFIG, tmp_path, SMALL)
    train.main(["--config", config])
    capsys.readouterr()

    checkpoint = ["--checkpoint", str(checkpoints / "best.pt")]
    evaluate.main(["--config", config, *checkpoint])
    assert "always FLAT" in capsys.readouterr().out
    backtest.main(["--config", config, *checkpoint])
    assert "Trade Count" in capsys.readouterr().out
