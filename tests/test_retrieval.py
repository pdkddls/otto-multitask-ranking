from __future__ import annotations

import polars as pl

from src.data.synthetic import generate_synthetic_events
from src.retrieval.covisit import build_covisitation, build_transition, history_recall, popularity_table, transition_recall
from src.retrieval.merge import _apply_cold_start_fallback, merge_channels
from src.retrieval.sasrec import SASRecRetriever


def test_covis_and_transition_partition_equivalence() -> None:
    events = generate_synthetic_events(n_sessions=300, n_items=80, n_clusters=6, days=14, seed=11)
    for kind in ("clicks", "carts_orders", "buy2buy"):
        m1 = build_covisitation(events, kind, {"topk": 15, "n_parts": 1, "chunk_sessions": 500})
        m4 = build_covisitation(events, kind, {"topk": 15, "n_parts": 4, "chunk_sessions": 80})
        assert m1.sort(["aid_x", "aid_y"]).equals(m4.sort(["aid_x", "aid_y"]))

    t1 = build_transition(events, {"topk": 15, "n_parts": 1, "chunk_sessions": 500})
    t3 = build_transition(events, {"topk": 15, "n_parts": 3, "chunk_sessions": 80})
    assert t1.sort(["type_x", "type_y", "aid_x", "aid_y"]).equals(t3.sort(["type_x", "type_y", "aid_x", "aid_y"]))
    if t1.height:
        assert set(t1["type_y"].unique().to_list()).issubset({1, 2})


def test_sasrec_merge_and_cold_start_fallback() -> None:
    events = generate_synthetic_events(n_sessions=250, n_items=60, n_clusters=5, days=14, seed=13)
    sas = SASRecRetriever(
        {"dim": 16, "num_heads": 2, "num_layers": 1, "max_len": 20, "epochs": 2, "batch_size": 64, "num_negatives": 16},
        seed=13,
    ).fit(events)
    q = events.filter(pl.col("session") < 20)
    rec = sas.recall(q, topk=10)
    assert rec.height > 0
    assert rec.group_by("session").len()["len"].max() <= 10
    assert not rec.select(pl.col("score_sasrec").is_nan().any()).item()

    h = history_recall(q, topk=10)
    empty = pl.DataFrame(schema={"session": pl.Int32, "aid": pl.Int32, "score_covis_b2b": pl.Float32})
    merged = merge_channels({"hist": h, "sasrec": rec, "covis_b2b": empty}, max_candidates=15)
    assert {"score_hist", "score_sasrec", "score_covis_b2b", "rrank_hist", "hit_sasrec", "recall_rrf"}.issubset(
        set(merged.columns)
    )
    assert merged.group_by("session").len()["len"].max() <= 15

    # Cold-start session 99999 has 0 candidates -> popularity fallback must backfill it without polluting dense sessions.
    pop = popularity_table(events, days=14, topk=10)
    all_s = pl.concat([merged.select("session").unique(), pl.DataFrame({"session": pl.Series([99999], dtype=pl.Int32)})])
    filled = _apply_cold_start_fallback(merged, all_s, pop, min_candidates=5)
    assert filled.filter(pl.col("session") == 99999).height == 10


def test_transition_recall_preserves_support_shrinkage() -> None:
    rows = [(0, 1, 100, 0), (0, 10, 110, 1)]
    for sid in range(1, 11):
        rows.extend([(sid, 2, 100, 0), (sid, 20, 110, 1)])
    events = pl.DataFrame(
        rows,
        schema={"session": pl.Int32, "aid": pl.Int32, "ts": pl.Int32, "type": pl.Int8},
        orient="row",
    )
    mat = build_transition(events, {"topk": 10, "smoothing": 5.0})
    q = pl.DataFrame(
        [(99, 1, 200, 0), (99, 2, 200, 0)],
        schema={"session": pl.Int32, "aid": pl.Int32, "ts": pl.Int32, "type": pl.Int8},
        orient="row",
    )
    rec = transition_recall(q, mat, topk=10)["trans_cart"]
    scores = dict(zip(rec["aid"].to_list(), rec["score_trans_cart"].to_list()))
    assert scores[20] > scores[10] * 2.0
