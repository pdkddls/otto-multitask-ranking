from __future__ import annotations

from pathlib import Path

import numpy as np
import polars as pl
import pytest

from src.data.otto import load_events, normalize_events
from src.data.split import _query_sessions, build_labels, build_windows, truncate_sessions
from src.data.synthetic import T0, generate_synthetic_events
from src.evaluation.metrics import (
    candidate_coverage,
    evaluate_ranking,
    finalize_ranking_metrics,
    ranking_hits_per_task,
    recall_at_k,
)
from src.features.build import ItemStats
from src.retrieval.sasrec import ITEM_OFFSET, OOV_IDX, ItemIndex, _build_session_arrays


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


def test_same_second_interleaved_sessions_preserve_order_and_oov_spacing(tmp_path: Path) -> None:
    # Interleaved sessions with identical timestamps: order of aids within the same second must survive
    # parquet lazy load (max_sessions) -> _query_sessions -> truncate_sessions -> build_labels -> SASRec.
    rows = [
        (10, 100, 1_700_000_000, 0),
        (20, 200, 1_700_000_000, 0),
        (10, 101, 1_700_000_000, 0),
        (20, 201, 1_700_000_000, 0),
        (10, 999, 1_700_000_000, 0),  # rare OOV item in the middle
        (10, 102, 1_700_000_000, 0),
        (20, 202, 1_700_000_000, 1),
        (30, 300, 1_700_000_000, 0),
    ]
    raw = pl.DataFrame(
        rows,
        schema={"session": pl.Int32, "aid": pl.Int32, "ts": pl.Int32, "type": pl.Int8},
        orient="row",
    )
    pq = tmp_path / "interleaved.parquet"
    raw.write_parquet(pq)

    loaded = load_events(pq, max_sessions=2)
    assert loaded.filter(pl.col("session") == 10)["aid"].to_list() == [100, 101, 999, 102]
    assert loaded.filter(pl.col("session") == 20)["aid"].to_list() == [200, 201, 202]

    qs = _query_sessions(loaded, start_ts=1_700_000_000, end_ts=1_700_000_010)
    assert qs.filter(pl.col("session") == 10)["aid"].to_list() == [100, 101, 999, 102]

    hist, fut = truncate_sessions(qs, mode="fraction", holdout_fraction=0.5, min_history=2)
    assert hist.filter(pl.col("session") == 10)["aid"].to_list() == [100, 101]
    assert fut.filter(pl.col("session") == 10)["aid"].to_list() == [999, 102]
    lab = build_labels(fut)
    assert lab.filter((pl.col("session") == 10) & (pl.col("y_clicks") == 1))["aid"].to_list() == [999]

    # SASRec array builder must keep OOV item 999 as OOV_IDX instead of stitching 101 -> 102.
    idx = ItemIndex.fit(
        pl.DataFrame(
            {"session": [1, 1, 2, 2, 3, 3], "aid": [100, 100, 101, 101, 102, 102], "ts": [1] * 6, "type": [0] * 6},
            schema={"session": pl.Int32, "aid": pl.Int32, "ts": pl.Int32, "type": pl.Int8},
        ),
        min_count=2,
    )
    sids, items_arr, _ = _build_session_arrays(qs.filter(pl.col("session") == 10), idx, max_len=6, min_len=2)
    assert sids.tolist() == [10]
    seq = items_arr[0, :4].tolist()
    assert seq[2] == OOV_IDX
    assert all(tok >= ITEM_OFFSET for tok in (seq[0], seq[1], seq[3]))


def test_chunked_metric_accumulation_matches_full_eval() -> None:
    rng = np.random.default_rng(42)
    # Include session 99 with GT labels but zero recalled candidates to test denominator parity.
    cands = pl.DataFrame(
        {
            "session": np.repeat(np.arange(1, 11, dtype=np.int32), 6),
            "aid": np.tile(np.arange(1, 7, dtype=np.int32), 10),
            "s_clicks": rng.standard_normal(60).astype(np.float32),
            "s_carts": rng.standard_normal(60).astype(np.float32),
            "s_orders": rng.standard_normal(60).astype(np.float32),
        }
    )
    labels = pl.DataFrame(
        {
            "session": [1, 2, 3, 5, 7, 9, 99],
            "aid": [1, 2, 3, 4, 5, 6, 1],
            "y_clicks": [1, 1, 0, 1, 0, 1, 1],
            "y_carts": [0, 1, 1, 0, 1, 0, 1],
            "y_orders": [1, 0, 1, 1, 0, 1, 1],
        },
        schema={"session": pl.Int32, "aid": pl.Int32, "y_clicks": pl.Int8, "y_carts": pl.Int8, "y_orders": pl.Int8},
    )
    scols = {"clicks": "s_clicks", "carts": "s_carts", "orders": "s_orders"}
    full_m = evaluate_ranking(cands, labels, scols, k=3, prefix="p_")
    hits = {"clicks": 0, "carts": 0, "orders": 0}
    for s0 in range(1, 11, 3):
        s1 = s0 + 3
        sub = cands.filter((pl.col("session") >= s0) & (pl.col("session") < s1))
        lab = labels.filter((pl.col("session") >= s0) & (pl.col("session") < s1))
        h = ranking_hits_per_task(sub, lab, scols, k=3)
        for t in hits:
            hits[t] += h[t]
    chunk_m = finalize_ranking_metrics(hits, labels, k=3, prefix="p_")
    for k_name, v in full_m.items():
        assert abs(chunk_m[k_name] - v) < 1e-12
