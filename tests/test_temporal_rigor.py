from __future__ import annotations

import polars as pl
import pytest

from src.data.otto import normalize_events
from src.data.split import build_labels, build_windows, truncate_sessions
from src.data.synthetic import T0, generate_synthetic_events
from src.evaluation.metrics import candidate_coverage, evaluate_ranking, recall_at_k
from src.features.build import ItemStats


def test_normalize_events_ms_to_seconds_and_stable_order() -> None:
    df = pl.DataFrame(
        {
            "session": [1, 1, 1],
            "aid": [10, 20, 30],
            "ts": [1_660_000_000_100, 1_660_000_000_900, 1_660_000_005_000],
            "type": ["clicks", "orders", "carts"],
        }
    )
    out = normalize_events(df)
    assert out["ts"].to_list() == [1_660_000_000, 1_660_000_000, 1_660_000_005]
    assert out["aid"].to_list() == [10, 20, 30]
    assert out["type"].to_list() == [0, 2, 1]


def test_build_windows_strict_temporal_isolation() -> None:
    events = generate_synthetic_events(n_sessions=600, n_items=150, n_clusters=8, days=28, seed=7)
    cfg = {
        "seed": 7,
        "split": {
            "day_seconds": 86400,
            "train_window": {"asset_end_day": 14, "query_start_day": 14, "query_end_day": 21},
            "eval_window": {"asset_end_day": 21, "query_start_day": 21, "query_end_day": 28},
            "train_query_fraction": 1.0,
            "eval_query_fraction": 1.0,
            "val_share": 0.5,
            "truncation": "random",
            "eval_protocols": ["random", "fraction"],
        },
    }
    windows = build_windows(events, cfg)
    tr, ev = windows["train"], windows["eval"]

    assert int(tr.assets["ts"].max()) < tr.asset_end_ts
    assert int(tr.query_sets["train"].history["ts"].min()) >= tr.asset_end_ts
    assert int(ev.assets["ts"].max()) < ev.asset_end_ts
    assert int(ev.query_sets["val"].history["ts"].min()) >= ev.asset_end_ts
    assert int(ev.query_sets["test"].history["ts"].min()) >= ev.asset_end_ts

    val_s = set(ev.query_sets["val"].history["session"].unique().to_list())
    test_s = set(ev.query_sets["test"].history["session"].unique().to_list())
    assert val_s and test_s and val_s.isdisjoint(test_s)
    assert "val_fraction" in ev.query_sets and "test_fraction" in ev.query_sets


def test_build_labels_kaggle_definition() -> None:
    future = pl.DataFrame(
        {
            "session": [1, 1, 1, 1, 1],
            "aid": [10, 20, 30, 30, 40],
            "ts": [100, 101, 102, 103, 104],
            "type": [0, 0, 1, 1, 2],
        },
        schema={"session": pl.Int32, "aid": pl.Int32, "ts": pl.Int32, "type": pl.Int8},
    )
    labels = build_labels(future)
    clicks = labels.filter(pl.col("y_clicks") == 1)["aid"].to_list()
    carts = labels.filter(pl.col("y_carts") == 1)["aid"].to_list()
    orders = labels.filter(pl.col("y_orders") == 1)["aid"].to_list()
    # Only the FIRST future click counts; all unique carts and orders count.
    assert clicks == [10]
    assert carts == [30]
    assert orders == [40]


def test_item_stats_fixed_window_scale_invariance() -> None:
    # Adding older events (>7 days before cut) must not change 7d / 1d stats.
    cut = T0 + 21 * 86400
    recent = pl.DataFrame(
        {"session": [1, 2], "aid": [5, 5], "ts": [cut - 3600, cut - 2 * 86400], "type": [0, 2]},
        schema={"session": pl.Int32, "aid": pl.Int32, "ts": pl.Int32, "type": pl.Int8},
    )
    older = pl.DataFrame(
        {"session": [99], "aid": [5], "ts": [cut - 10 * 86400], "type": [0]},
        schema={"session": pl.Int32, "aid": pl.Int32, "ts": pl.Int32, "type": pl.Int8},
    )
    s_short = ItemStats.fit(recent, cut).table.sort("aid")
    s_long = ItemStats.fit(pl.concat([older, recent]), cut).table.sort("aid")
    assert s_short.equals(s_long)


def test_metrics_tie_break_and_non_finite_guard() -> None:
    labels = pl.DataFrame(
        {"session": [1], "aid": [11], "y_clicks": [1], "y_carts": [0], "y_orders": [0]},
        schema={"session": pl.Int32, "aid": pl.Int32, "y_clicks": pl.Int8, "y_carts": pl.Int8, "y_orders": pl.Int8},
    )
    preds = pl.DataFrame(
        {"session": [1, 1, 1], "aid": [12, 11, 10], "s": [1.0, 1.0, 1.0]},
        schema={"session": pl.Int32, "aid": pl.Int32, "s": pl.Float32},
    )
    # Tie-break is aid ascending -> top-1 picks aid 10, top-2 picks [10, 11].
    assert recall_at_k(preds, labels, "s", "clicks", k=1) == 0.0
    assert recall_at_k(preds, labels, "s", "clicks", k=2) == 1.0

    bad = preds.with_columns(pl.lit(float("nan"), pl.Float32).alias("s"))
    with pytest.raises(FloatingPointError):
        evaluate_ranking(bad, labels, {"clicks": "s", "carts": "s", "orders": "s"}, k=2)
    cov = candidate_coverage(preds, labels, k=2)
    assert cov["coverage@2_clicks"] == 1.0
