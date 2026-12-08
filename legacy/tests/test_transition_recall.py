import pandas as pd

from src.retrieval.transition import TransitionRecall


def test_transition_recall_keeps_source_and_target_types_separate() -> None:
    train = pd.DataFrame(
        [
            (1, 10, 100, "clicks"),
            (1, 20, 110, "carts"),
            (1, 30, 120, "orders"),
            (2, 10, 200, "clicks"),
            (2, 21, 210, "carts"),
            (2, 31, 220, "orders"),
            (3, 20, 300, "carts"),
            (3, 32, 310, "orders"),
        ],
        columns=["session", "aid", "ts", "type"],
    )
    model = TransitionRecall(max_neighbors=20, window=10).fit(train)
    assert 20 in model.neighbors[("clicks", "carts", 10)]
    assert 30 in model.neighbors[("clicks", "orders", 10)]
    assert 30 in model.neighbors[("carts", "orders", 20)]

    query = pd.DataFrame(
        [(99, 10, 1000, "clicks"), (99, 20, 1010, "carts")],
        columns=["session", "aid", "ts", "type"],
    )
    recalled = model.recall(query, topk=20)
    assert {"score_trans", "trans_score_carts", "trans_score_orders"}.issubset(recalled.columns)
    by_aid = recalled.set_index("aid")
    assert by_aid.loc[20, "trans_score_carts"] > 0
    assert by_aid.loc[30, "trans_score_orders"] > 0
    assert by_aid.loc[30, "trans_score_orders"] > by_aid.loc[30, "trans_score_carts"]


def test_transition_decay_uses_seconds_and_empty_schema_is_stable() -> None:
    train = pd.DataFrame(
        [(1, 1, 100, "clicks"), (1, 2, 160, "carts")],
        columns=["session", "aid", "ts", "type"],
    )
    model = TransitionRecall(max_neighbors=10).fit(train)
    score = model.neighbors[("clicks", "carts", 1)][2]
    assert score > 0.15
    empty = model.recall(pd.DataFrame(columns=["session", "aid", "ts", "type"]))
    assert list(empty.columns) == ["session", "aid", "score_trans", "trans_score_carts", "trans_score_orders"]


def test_recall_bundle_can_disable_transition_without_changing_schema() -> None:
    from src.config import load_config
    from src.data.synthetic import generate_synthetic_events
    from src.pipeline import RecallBundle

    events = generate_synthetic_events(35, 40, 5, 7, seed=31)
    cfg = load_config("configs/demo.yaml")
    cfg["retrieval"]["transition_enabled"] = False
    cfg["retrieval"]["merged_topk"] = 30
    bundle = RecallBundle(events, cfg, seed=31)
    query = events[events["session"].isin([30, 31, 32])].copy()
    result = bundle.recall(query)
    assert "score_trans" in result.columns
    assert "trans_score_carts" in result.columns
    assert "trans_score_orders" in result.columns
    assert (result["score_trans"] == 0).all()
