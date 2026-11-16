import json

import pandas as pd

from src.data.otto import filter_queries_after_cut, global_temporal_session_split, load_otto_events, temporal_session_split
from src.retrieval.covisitation import CovisitationRecall
from src.retrieval.merge import merge_recall_frames
from src.training.dataset import ItemVocab, downsample_negatives


def test_otto_millisecond_timestamp_is_normalized_to_seconds(tmp_path) -> None:
    path = tmp_path / "tiny.jsonl"
    row = {
        "session": 1,
        "events": [
            {"aid": 10, "ts": 1661200010000, "type": "clicks"},
            {"aid": 11, "ts": 1661200070000, "type": "clicks"},
        ],
    }
    path.write_text(json.dumps(row) + "\n", encoding="utf-8")
    events = load_otto_events(path)
    assert events["ts"].tolist() == [1661200010, 1661200070]
    covis = CovisitationRecall(max_neighbors=10).fit(events)
    # One minute apart with a one-hour decay constant should remain strong.
    assert covis.neighbors[10][11] > 0.98


def test_global_temporal_split_assigns_sessions_and_filters_query_time() -> None:
    rows = []
    for session in range(30):
        start = 1_000_000 + session * 100
        # A few sessions deliberately cross the cut in wall-clock time.
        duration = 160 if session in {8, 9, 20, 21} else 20
        rows.extend(
            [
                (session, session + 1, start, "clicks"),
                (session, session + 2, start + duration // 2, "clicks"),
                (session, session + 3, start + duration, "carts"),
            ]
        )
    events = pd.DataFrame(rows, columns=["session", "aid", "ts", "type"])
    train, val, test, stats = global_temporal_session_split(events, 0.2, 0.2)
    assert set(train["session"]).isdisjoint(set(val["session"]))
    assert set(train["session"]).isdisjoint(set(test["session"]))
    assert set(val["session"]).isdisjoint(set(test["session"]))
    assert len(train["session"].unique()) + len(val["session"].unique()) + len(test["session"].unique()) == 30
    assert train["ts"].max() < stats["validation_cut_ts"]
    val_h, val_f = temporal_session_split(val, 0.3)
    val_h, val_f, _ = filter_queries_after_cut(val_h, val_f, stats["validation_cut_ts"])
    if not val_h.empty:
        assert (val_h.groupby("session")["ts"].max() >= stats["validation_cut_ts"]).all()
        assert set(val_h["session"]) == set(val_f["session"])
        history_end = val_h.groupby("session")["ts"].max()
        future_start = val_f.groupby("session")["ts"].min()
        assert (future_start >= history_end).all()


def test_oov_is_not_padding() -> None:
    history = pd.DataFrame({"aid": [10, 11]})
    candidates = pd.DataFrame({"aid": [11, 12]})
    vocab = ItemVocab.build(history, candidates)
    assert vocab.encode(999999) == 1
    assert vocab.encode(10) >= 2
    assert vocab.encode(999999) != ItemVocab.PAD_IDX


def test_negative_sampling_is_session_aware() -> None:
    rows = []
    for session in [1, 2]:
        rows.append((session, 1, 1))
        for aid in range(2, 22):
            rows.append((session, aid, 0))
    frame = pd.DataFrame(rows, columns=["session", "aid", "y_any"])
    sampled = downsample_negatives(frame, ratio=3, seed=7, min_negatives_per_session=2)
    counts = sampled.groupby("session")["y_any"].agg(["sum", "count"])
    assert counts.loc[1, "sum"] == 1 and counts.loc[2, "sum"] == 1
    # 1 positive + 3 negatives per session.
    assert counts.loc[1, "count"] == 4 and counts.loc[2, "count"] == 4


def test_merge_keeps_empty_recall_channel_schema() -> None:
    history = pd.DataFrame({"session": [1], "aid": [10], "score_history": [1.0]})
    empty_w2v = pd.DataFrame(columns=["session", "aid", "score_w2v"])
    merged = merge_recall_frames([history, empty_w2v], topk=10)
    assert "score_w2v" in merged.columns
    assert "norm_score_w2v" in merged.columns
    assert float(merged.loc[0, "score_w2v"]) == 0.0


def test_same_timestamp_event_order_is_preserved_for_transition_recall(tmp_path) -> None:
    path = tmp_path / "same_second.jsonl"
    row = {
        "session": 7,
        "events": [
            {"aid": 30, "ts": 1661200010000, "type": "clicks"},
            {"aid": 10, "ts": 1661200010000, "type": "carts"},
        ],
    }
    path.write_text(json.dumps(row) + "\n", encoding="utf-8")
    events = load_otto_events(path)
    assert events["aid"].tolist() == [30, 10]
    from src.retrieval.transition import TransitionRecall
    model = TransitionRecall(max_neighbors=10).fit(events)
    assert 10 in model.neighbors[("clicks", "carts", 30)]


def test_rough_oof_excludes_prior_start_blocks_that_end_in_the_future(monkeypatch) -> None:
    """A session in an earlier start-time block is not trainable until it ends."""
    import src.pipeline as pipeline

    frame = pd.DataFrame(
        [
            # Fold 1 contains one short session and one long session. The long
            # session overlaps the start of fold 2 and must not train its ranker.
            (1, 101, 1, 100, 150, 1, 0, 0),
            (10, 110, 1, 100, 250, 1, 0, 0),
            (2, 102, 2, 200, 280, 0, 1, 0),
            (3, 103, 3, 300, 350, 0, 0, 1),
        ],
        columns=[
            "session", "aid", "_meta_oof_fold", "_meta_query_start_ts",
            "_meta_session_end_ts", "y_clicks", "y_carts", "y_orders",
        ],
    )
    fitted_session_sets = []

    def fake_make_rankers(prior, feature_cols, rough_cfg, seed):
        fitted_session_sets.append(set(prior["session"].astype(int).tolist()))
        return {"stub": object()}

    def fake_score_select(current, rankers, topk):
        out = current.copy()
        out["rough_score"] = 1.0
        return out, ["rough_score"], {"clicks": "rough_score", "carts": "rough_score", "orders": "rough_score"}

    monkeypatch.setattr(pipeline, "_make_rough_rankers", fake_make_rankers)
    monkeypatch.setattr(pipeline, "_score_and_select_rough", fake_score_select)
    selected, score_cols = pipeline._build_time_oof_rough_training_frame(
        frame,
        feature_cols=["some_feature"],
        rough_cfg={"topk": 5},
        seed=1,
    )

    assert fitted_session_sets[0] == {1}
    assert fitted_session_sets[1] == {1, 10, 2}
    assert "rough_score" in selected.columns
    assert score_cols == ["rough_score"]
