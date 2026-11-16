import numpy as np
import pandas as pd
import pytest
import torch
from torch.utils.data import DataLoader

from src.evaluation.metrics import TASKS, binary_metrics, multi_objective_metrics
from src.pipeline import _prediction_frame, _score_and_select_rough
from src.training.dataset import ItemVocab, RankingDataset, SessionRankingDataset, session_ranking_collate
from src.training.train import _run_epoch, predict_model, train_model


def test_raw_logits_preserve_rank_when_sigmoid_saturates():
    logits = torch.tensor([18., 25., 20.])
    frame = pd.DataFrame({'session': [1] * 3, 'aid': [10, 11, 12]})
    for task in TASKS:
        frame[f'logit_{task}'] = logits.numpy()
        frame[f'p_{task}'] = torch.sigmoid(logits).numpy()
    assert frame['p_clicks'].tolist() == [1., 1., 1.]
    truth = {1: {task: {11} for task in TASKS}}
    assert multi_objective_metrics(frame, truth, k=1)['weighted_recall@1'] == 1.
    legacy = frame.drop(columns=[f'logit_{task}' for task in TASKS])
    # Probability-only historical tables remain readable, but lost order
    # cannot be recovered: their deterministic tie chooses aid=10.
    assert multi_objective_metrics(legacy, truth, k=1)['weighted_recall@1'] == 0.


def test_true_ties_use_item_id_independently_of_candidate_row_order():
    frame = pd.DataFrame({'session': [1] * 3, 'aid': [12, 10, 11],
                          **{f'logit_{task}': [0.] * 3 for task in TASKS}})
    truth = {1: {task: {10} for task in TASKS}}
    assert multi_objective_metrics(frame, truth, 1) == multi_objective_metrics(frame.iloc[::-1], truth, 1)
    assert multi_objective_metrics(frame, truth, 1)['weighted_recall@1'] == 1.

    class ConstantRanker:
        def predict(self, rows):
            return np.ones(len(rows))

    rankers = {task: ConstantRanker() for task in TASKS}
    selected, _, _ = _score_and_select_rough(frame, rankers, topk=1)
    reversed_selection, _, _ = _score_and_select_rough(frame.iloc[::-1], rankers, topk=1)
    assert selected['aid'].tolist() == reversed_selection['aid'].tolist() == [10]


def test_nonfinite_scores_and_invalid_k_fail_instead_of_producing_metrics():
    frame = pd.DataFrame({'session': [1], 'aid': [10],
                          **{f'logit_{task}': [float('nan')] for task in TASKS}})
    truth = {1: {task: {10} for task in TASKS}}
    with pytest.raises(FloatingPointError, match='Non-finite ranking scores'):
        multi_objective_metrics(frame, truth)
    with pytest.raises(ValueError, match='K must be >= 1'):
        multi_objective_metrics(frame.fillna(0.), truth, k=0)


def test_auc_uses_raw_order_without_probability_clipping_ties():
    labels = np.array([0, 1])
    metrics = binary_metrics(labels, np.ones(2), ranking_scores=np.array([18., 25.]))
    assert metrics['auc'] == metrics['pr_auc'] == 1.
    assert np.isfinite(metrics['logloss'])


def score_dataset(grouped):
    frame = pd.DataFrame([(2, 20, 18., 0, 0, 0), (1, 10, 25., 1, 1, 1),
                          (2, 21, -1000., 0, 0, 0), (1, 11, -900., 0, 0, 0)],
                         columns=['session', 'aid', 'feature', 'y_clicks', 'y_carts', 'y_orders'])
    history = pd.DataFrame([(1, 10, 100, 'clicks'), (2, 20, 200, 'clicks')],
                           columns=['session', 'aid', 'ts', 'type'])
    vocab = ItemVocab.build(history, frame)
    dataset_cls = SessionRankingDataset if grouped else RankingDataset
    return dataset_cls(frame, history, ['feature'], vocab, 3)


class FeatureScore(torch.nn.Module):
    def forward(self, candidates, history_items, history_types, dense, **kwargs):
        return {task: dense[..., 0] for task in TASKS}


@pytest.mark.parametrize('grouped', [False, True])
def test_shuffled_evaluation_and_inference_preserve_raw_scores_and_row_alignment(grouped):
    dataset = score_dataset(grouped)
    loader = DataLoader(dataset, batch_size=2, shuffle=True,
                        generator=torch.Generator().manual_seed(7),
                        collate_fn=session_ranking_collate if grouped else None)
    _, evaluated, labels = _run_epoch(FeatureScore(), loader, torch.device('cpu'), None,
                                     [1.] * 3, [1.] * 3, return_logits=True)
    predicted = predict_model(FeatureScore(), loader, device='cpu', return_logits=True)
    probabilities = predict_model(FeatureScore(), loader, device='cpu')
    for task in TASKS:
        np.testing.assert_array_equal(evaluated[task], dataset.dense[:, 0])
        np.testing.assert_array_equal(predicted[task], dataset.dense[:, 0])
        np.testing.assert_array_equal(probabilities[task], [1., 1., 0., 0.])
    np.testing.assert_array_equal(labels[0], dataset.labels)
    exported = _prediction_frame(dataset.frame, predicted)
    np.testing.assert_array_equal(exported['logit_clicks'], dataset.dense[:, 0])
    np.testing.assert_array_equal(exported['p_clicks'], probabilities['clicks'])
    dataset.dense[0, 0] = np.nan
    with pytest.raises(FloatingPointError, match='Non-finite inference logits'):
        predict_model(FeatureScore(), loader, device='cpu')


def test_early_stopping_selects_epoch_by_raw_logits_when_probabilities_are_tied():
    frame = pd.DataFrame([(1, 10, 0., 0, 0, 0), (1, 11, 0., 1, 1, 1)],
                         columns=['session', 'aid', 'feature', 'y_clicks', 'y_carts', 'y_orders'])
    history = pd.DataFrame([(1, 9, 100, 'clicks')], columns=['session', 'aid', 'ts', 'type'])
    vocab = ItemVocab.build(history, frame)
    dataset = RankingDataset(frame, history, ['feature'], vocab, 3)
    loader = DataLoader(dataset, batch_size=2)

    class EpochScores(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.dummy = torch.nn.Parameter(torch.tensor(0.))
            self.register_buffer('epochs_seen', torch.tensor(0))

        def forward(self, candidates, history_items, history_types, dense):
            if self.training:
                self.epochs_seen.add_(1)
            scores = torch.tensor([25., 18.] if self.epochs_seen == 1 else [18., 25.])
            return {task: scores + self.dummy * 0. for task in TASKS}

    truth = {1: {task: {11} for task in TASKS}}
    _, info = train_model(EpochScores(), loader, loader, epochs=2, learning_rate=0.,
                          weight_decay=0., task_weights=[1.] * 3, patience=2,
                          device='cpu', validation_truth=truth,
                          selection_metric='weighted_recall', selection_topk=1)
    assert [row['selection_value'] for row in info['history']] == [0., 1.]
    assert info['best_selection_value'] == 1.
