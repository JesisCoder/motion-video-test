"""Fast tests of the judge's loss, scores and data split."""
import numpy as np
import torch

from src.judge import correlations, recorded_error, smoothness_penalty, split_rows


def test_missing_responses_do_not_affect_training():
    predicted = torch.tensor([[1.0, 5.0]], requires_grad=True)
    loss = recorded_error(predicted, torch.tensor([[0.0, float("nan")]]))
    loss.backward()
    assert loss.item() == 0.5  # 1 squared, divided by 2 entries
    assert predicted.grad[0, 1] == 0


def test_correlation_ignores_missing_clips():
    actual = np.array([[1.0], [2.0], [np.nan], [3.0]])
    predicted = np.array([[2.0], [4.0], [-99.0], [6.0]])
    assert np.isclose(correlations(predicted, actual)[0], 1.0)


def test_rough_maps_cost_more_than_smooth_maps():
    smooth = torch.ones(1, 1, 64, 1)
    rough = smooth.clone()
    rough[0, 0, ::2] = -1
    assert smoothness_penalty(rough) > smoothness_penalty(smooth)


def test_split_has_no_overlap():
    train_rows, val_rows = split_rows(4493)
    assert len(val_rows) == 449
    assert len(set(train_rows) | set(val_rows)) == 4493
