import numpy as np
import torch

from common.evaluation import predict_classes, print_report


def test_predictions_keep_the_loader_order():
    logits = torch.tensor([[3.0, 1.0, 0.0], [0.0, 2.0, 1.0], [0.0, 1.0, 5.0]])
    loader = [logits[:2], logits[2:]]
    np.testing.assert_array_equal(predict_classes(lambda batch: batch, loader), [0, 1, 2])


def test_report_compares_with_always_flat(capsys):
    print_report(labels=[1, 1, 1, 0], predictions=[1, 0, 1, 0])
    out = capsys.readouterr().out
    assert "Accuracy: 75.00%, always FLAT: 75.00%" in out


def test_report_works_when_a_class_never_appears(capsys):
    print_report(labels=[0, 1], predictions=[0, 1])
    assert "UP" in capsys.readouterr().out


def test_no_windows_give_no_predictions():
    """A file shorter than one window makes an empty loader, not an error."""
    predictions = predict_classes(lambda batch: batch, [])
    assert predictions.shape == (0,)
    assert np.issubdtype(predictions.dtype, np.integer)
