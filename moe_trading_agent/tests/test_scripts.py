"""The three scripts must work together on the default config, scaled down."""
from pathlib import Path

from common.tests.candles import shrink_config
from moe_trading_agent.scripts import backtest, evaluate, train

CONFIG = Path(__file__).resolve().parents[1] / "configs" / "default.yaml"
SMALL = {
    "model": {"num_experts": 2, "top_k": 1, "num_layers": 1, "num_heads": 2, "hidden_dim": 32},
    "training": {"epochs": 1},
}


def test_train_evaluate_backtest(tmp_path, capsys):
    config, checkpoints = shrink_config(CONFIG, tmp_path, SMALL)
    train.main(["--config", config])
    capsys.readouterr()

    checkpoint = ["--checkpoint", str(checkpoints / "best_model.pt")]
    evaluate.main(["--config", config, *checkpoint])
    assert "always FLAT" in capsys.readouterr().out
    backtest.main(["--config", config, *checkpoint])
    assert "Trade Count" in capsys.readouterr().out
