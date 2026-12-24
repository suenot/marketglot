import torch

from moe_trading_agent.models.moe_model import MoETradingModel
from moe_trading_agent.training.trainer import Trainer


def test_class_weights_are_given_not_counted_from_the_loader(tmp_path):
    # Counting labels through the loader builds every training sample once more.
    class Untouchable:
        def __iter__(self):
            raise AssertionError("the loader must not be read before training")

    model = MoETradingModel(seq_len=16, num_experts=2, top_k=1, num_layers=1, num_heads=2, hidden_dim=16)
    trainer = Trainer(model, Untouchable(), Untouchable(), device="cpu", class_weights=[0.5, 1.0, 1.5],
                      checkpoint_dir=tmp_path)
    torch.testing.assert_close(trainer.criterion.weight, torch.tensor([0.5, 1.0, 1.5]))
