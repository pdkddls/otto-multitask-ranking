import pandas as pd

from src.data.otto import build_ground_truth, temporal_session_split
from src.data.synthetic import generate_synthetic_events
from src.evaluation.metrics import recall_at_k
from src.retrieval.covisitation import CovisitationRecall
from src.retrieval.history import history_recall
from src.retrieval.itemcf import ItemCFRecall
from src.retrieval.merge import merge_recall_frames
from src.retrieval.popularity import popularity_recall


def test_split_and_recall() -> None:
    events = generate_synthetic_events(40, 50, 5, 9, seed=7)
    history, future = temporal_session_split(events, 0.3)
    truth = build_ground_truth(future)
    assert len(history) > 0 and len(future) > 0 and truth
    frames = [
        history_recall(history, 10),
        CovisitationRecall(20).fit(history).recall(history, 15),
        ItemCFRecall(20).fit(history).recall(history, 15),
        popularity_recall(history, 10),
    ]
    merged = merge_recall_frames(frames, 30)
    assert {"session", "aid", "recall_score"}.issubset(merged.columns)
    assert merged.groupby("session").size().max() <= 30


def test_ground_truth_matches_otto_click_rule() -> None:
    future = pd.DataFrame(
        [
            (1, 11, 100, "carts"),
            (1, 12, 101, "clicks"),
            (1, 13, 102, "clicks"),
            (1, 14, 103, "orders"),
            (1, 11, 104, "carts"),
        ],
        columns=["session", "aid", "ts", "type"],
    )
    truth = build_ground_truth(future)
    assert truth[1]["clicks"] == {12}
    assert truth[1]["carts"] == {11}
    assert truth[1]["orders"] == {14}


def test_recall_denominator_is_capped_at_k() -> None:
    truth = {1: {"clicks": set(), "carts": set(range(30)), "orders": set()}}
    pred = pd.DataFrame(
        {
            "session": [1] * 20,
            "aid": list(range(20)),
            "score": list(reversed(range(20))),
        }
    )
    assert recall_at_k(pred, truth, "score", "carts", 20) == 1.0


def test_candidate_features_use_compact_dtypes_without_changing_labels() -> None:
    import numpy as np
    from src.features.build_features import build_candidate_features, dense_feature_columns

    history = pd.DataFrame(
        [(1, 10, 100, "clicks"), (1, 11, 110, "carts")],
        columns=["session", "aid", "ts", "type"],
    )
    candidates = pd.DataFrame(
        [(1, 12, 1.0), (1, 11, 0.5)],
        columns=["session", "aid", "score_history"],
    )
    truth = {1: {"clicks": {12}, "carts": {11}, "orders": set()}}
    out = build_candidate_features(candidates, history, truth, item_history=history)

    assert out["session"].dtype == np.dtype("int32")
    assert out["aid"].dtype == np.dtype("int32")
    assert out["y_clicks"].dtype == np.dtype("int8")
    assert out.loc[out["aid"] == 12, "y_clicks"].item() == 1
    assert all(out[c].dtype == np.dtype("float32") for c in dense_feature_columns(out))
