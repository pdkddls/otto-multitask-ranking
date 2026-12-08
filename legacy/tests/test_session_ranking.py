import numpy as np
import pandas as pd
import pytest
import torch
from torch.utils.data import DataLoader

from src.evaluation.metrics import TASKS
from src.training.dataset import ItemVocab, SessionRankingDataset, session_ranking_collate
from src.training.train import _run_epoch, predict_model


def make_dataset():
    frame = pd.DataFrame(
        [(2, 21, 1.0, 1, 0, 0), (1, 11, -2.0, 0, 1, 0),
         (2, 22, 3.0, 0, 0, 1), (3, 31, 0.5, 0, 0, 0)],
        columns=["session", "aid", "feature", "y_clicks", "y_carts", "y_orders"],
    )
    history = pd.DataFrame(
        [(1, 10, 10, "clicks"), (2, 20, 20, "clicks"),
         (2, 21, 21, "carts"), (3, 30, 30, "clicks")],
        columns=["session", "aid", "ts", "type"],
    )
    vocab = ItemVocab.build(history, frame)
    return SessionRankingDataset(frame, history, ["feature"], vocab, 5)


class FeatureScore(torch.nn.Module):
    def forward(self, candidates, history_items, history_types, dense, candidate_mask=None,
                history_time_gaps=None):
        return {task: dense[:, :, 0] for task in TASKS}


def test_dataset_right_padding_and_candidate_mask():
    ds = make_dataset()
    row = ds[0]
    assert row["history_items"][:2].ne(0).all()
    assert row["history_items"][2:].eq(0).all()
    assert row["history_time_gaps"].tolist() == [0., 1., 0., 0., 0.]
    batch = session_ranking_collate([ds[0], ds[1]])
    assert batch["candidate_mask"].tolist() == [[True, True], [True, False]]
    assert batch["row_idx"].tolist() == [[0, 2], [1, -1]]
    assert batch["history_time_gaps"].shape == batch["history_items"].shape


def test_inter_event_gaps_use_sorted_observed_prefix_before_truncation():
    frame = pd.DataFrame([(1, 12, 0., 1, 0, 0)],
                         columns=["session", "aid", "feature", "y_clicks", "y_carts", "y_orders"])
    history = pd.DataFrame([(1, 10, 100, "clicks"), (1, 12, 130, "carts"),
                            (1, 11, 100, "clicks"), (1, 13, 137, "orders")],
                           columns=["session", "aid", "ts", "type"])
    vocab = ItemVocab.build(history, frame)
    prefix = SessionRankingDataset(frame, history[history["ts"] <= 130], ["feature"], vocab, 5)[0]
    full = SessionRankingDataset(frame, history, ["feature"], vocab, 5)[0]
    assert prefix["history_time_gaps"].tolist() == [0., 0., 30., 0., 0.]
    torch.testing.assert_close(prefix["history_time_gaps"][:3], full["history_time_gaps"][:3])
    truncated = SessionRankingDataset(frame, history, ["feature"], vocab, 2)[0]
    assert truncated["history_time_gaps"].tolist() == [30., 7.]


def test_grouped_predictions_labels_and_loss_match_original_candidate_order():
    ds = make_dataset()
    loader = DataLoader(ds, batch_size=2, shuffle=True,
                        generator=torch.Generator().manual_seed(7), collate_fn=session_ranking_collate)
    model = FeatureScore()
    loss, predictions, label_store = _run_epoch(model, loader, torch.device("cpu"), None, [1.0]*3, [1.0]*3)
    expected = torch.sigmoid(torch.from_numpy(ds.dense[:, 0])).numpy()
    for task in TASKS:
        np.testing.assert_allclose(predictions[task], expected)
    np.testing.assert_array_equal(label_store[0], ds.labels)
    flat_logits = torch.from_numpy(ds.dense[:, 0])
    expected_loss = sum(torch.nn.functional.binary_cross_entropy_with_logits(
        flat_logits, torch.from_numpy(ds.labels[:, i])) for i in range(3))
    assert loss == pytest.approx(expected_loss.item(), rel=1e-6)
    predicted = predict_model(model, loader, device="cpu")
    for task in TASKS:
        np.testing.assert_allclose(predicted[task], expected)


def test_nonfinite_grouped_loss_fails_instead_of_saving_invalid_run():
    ds = make_dataset()
    ds.dense[0, 0] = np.nan
    loader = DataLoader(ds, batch_size=3, collate_fn=session_ranking_collate)
    with pytest.raises(FloatingPointError, match="Non-finite"):
        _run_epoch(FeatureScore(), loader, torch.device("cpu"), None, [1.0]*3, [1.0]*3)
