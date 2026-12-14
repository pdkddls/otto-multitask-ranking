from __future__ import annotations

from pathlib import Path

import numpy as np
import polars as pl

from src.data.synthetic import generate_synthetic_events
from src.features.build import (
    ItemStats,
    _last_cart_anchor_features,
    _sasrec_candidate_cosine,
    build_prerank_features,
)
from src.retrieval.covisit import build_covisitation, build_transition, history_recall, popularity_table, transition_recall
from src.retrieval.merge import RetrievalAssets, _apply_cold_start_fallback, diagnose_recall_channels, merge_channels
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


def test_sasrec_small_item_chunk_and_asset_persistence(tmp_path: Path) -> None:
    events = generate_synthetic_events(n_sessions=180, n_items=25, n_clusters=4, days=14, seed=21)
    sas_exact = SASRecRetriever(
        {
            "dim": 16,
            "num_heads": 2,
            "num_layers": 1,
            "max_len": 20,
            "epochs": 2,
            "batch_size": 64,
            "num_negatives": 8,
            "item_chunk_size": 10_000,
        },
        seed=21,
    ).fit(events)
    q = events.filter(pl.col("session") < 12)
    ref = sas_exact.recall(q, topk=5).sort(["session", "aid"])

    # item_chunk_size=1 < topk=5 (would crash before P0-5 fix!) and topk > vocab_size.
    sas_exact.cfg["item_chunk_size"] = 1
    chunked = sas_exact.recall(q, topk=5).sort(["session", "aid"])
    assert chunked["aid"].to_list() == ref["aid"].to_list()
    assert np.allclose(chunked["score_sasrec"].to_numpy(), ref["score_sasrec"].to_numpy(), atol=1e-6)

    over_k = sas_exact.recall(q, topk=sas_exact.index.num_items + 10)
    assert over_k.group_by("session").len()["len"].min() == sas_exact.index.num_items

    # Verify RetrievalAssets save/load round-trip produces identical recall outputs.
    cfg = {
        "retrieval": {
            "max_query_history": 15,
            "max_candidates": 40,
            "pop_days": 7,
            "fallback_min_candidates": 5,
            "quotas": {"hist": 10, "covis_clicks": 10, "covis_co": 10, "covis_b2b": 10, "trans": 10, "sasrec": 10},
            "matrices": {"topk": 10, "n_parts": 1, "chunk_sessions": 500, "tail": 20},
            "sasrec": {"enabled": True, "dim": 16, "num_heads": 2, "num_layers": 1, "max_len": 20, "epochs": 1, "batch_size": 64, "num_negatives": 8},
        }
    }
    assets = RetrievalAssets.fit(events, cfg, seed=21)
    r1 = assets.recall(q, cfg)
    assets.save(tmp_path / "assets_dir")
    reloaded = RetrievalAssets.load(tmp_path / "assets_dir")
    r2 = reloaded.recall(q, cfg)
    assert r1["aid"].to_list() == r2["aid"].to_list()
    assert np.allclose(r1["recall_rrf"].to_numpy(), r2["recall_rrf"].to_numpy(), atol=1e-6)


def test_sasrec_cosine_permutation_and_cart_anchor_features() -> None:
    events = generate_synthetic_events(n_sessions=160, n_items=40, n_clusters=4, days=14, seed=29)
    cfg = {
        "retrieval": {
            "pop_days": 7,
            "fallback_min_candidates": 5,
            "matrices": {"topk": 10, "n_parts": 1, "chunk_sessions": 500, "tail": 20},
            "sasrec": {"enabled": True, "dim": 16, "num_heads": 2, "num_layers": 1, "max_len": 20, "epochs": 1, "batch_size": 64, "num_negatives": 8},
        }
    }
    assets = RetrievalAssets.fit(events, cfg, seed=29)
    q = events.filter(pl.col("session") < 15)
    cands = q.select("session", "aid").unique().sort(["session", "aid"])
    cos1 = _sasrec_candidate_cosine(cands, q, assets).sort(["session", "aid"])
    # Permute candidate rows completely; mapped cosine per (session, aid) must remain identical.
    cands_shuf = cands.sample(fraction=1.0, shuffle=True, seed=99)
    cos2 = _sasrec_candidate_cosine(cands_shuf, q, assets).sort(["session", "aid"])
    assert cos1["session"].to_list() == cos2["session"].to_list()
    assert cos1["aid"].to_list() == cos2["aid"].to_list()
    assert np.allclose(cos1["x_sasrec_cos"].to_numpy(), cos2["x_sasrec_cos"].to_numpy(), atol=1e-6)

    # Verify hist_cart_after_order, hist_log_recency_cart, and last-cart anchor co-visitation features.
    hist = pl.DataFrame(
        [
            (1, 10, 100, 1),  # carted at pos 0, ordered at pos 1 -> cart_after_order = 0
            (1, 10, 100, 2),
            (1, 20, 100, 2),  # ordered at pos 2, carted again at pos 3 (same second!) -> cart_after_order = 1
            (1, 20, 100, 1),
            (1, 30, 120, 0),  # click only -> cart_after_order = 0, recency_cart = 15.0
        ],
        schema={"session": pl.Int32, "aid": pl.Int32, "ts": pl.Int32, "type": pl.Int8},
        orient="row",
    )
    cand_df = pl.DataFrame(
        {"session": [1, 1, 1, 1], "aid": [10, 20, 30, 40], "recall_rrf": [1.0, 1.0, 1.0, 1.0]},
        schema={"session": pl.Int32, "aid": pl.Int32, "recall_rrf": pl.Float32},
    )
    stats = ItemStats.fit(hist, asset_end_ts=200)
    pre = build_prerank_features(cand_df, hist, stats).sort("aid")
    by_aid = {r["aid"]: r for r in pre.to_dicts()}
    assert by_aid[10]["hist_cart_after_order"] == 0.0
    assert by_aid[20]["hist_cart_after_order"] == 1.0
    assert by_aid[30]["hist_cart_after_order"] == 0.0
    assert abs(by_aid[20]["hist_log_recency_cart"] - float(np.log1p(20.0))) < 1e-4
    assert by_aid[30]["hist_log_recency_cart"] == 15.0

    fake_co = pl.DataFrame(
        {"aid_x": [20], "aid_y": [40], "w": [5.0], "w_norm": [0.75]},
        schema={"aid_x": pl.Int32, "aid_y": pl.Int32, "w": pl.Float32, "w_norm": pl.Float32},
    )
    fake_b2b = pl.DataFrame(
        {"aid_x": [20], "aid_y": [40], "w": [3.0], "w_norm": [0.5]},
        schema={"aid_x": pl.Int32, "aid_y": pl.Int32, "w": pl.Float32, "w_norm": pl.Float32},
    )
    anc = _last_cart_anchor_features(cand_df, hist, fake_co, fake_b2b).sort("aid")
    anc_map = {r["aid"]: r for r in anc.to_dicts()}
    assert abs(anc_map[40]["x_last_cart_co"] - 0.75) < 1e-6
    assert abs(anc_map[40]["x_last_cart_b2b"] - 0.5) < 1e-6

    # Recall channel diagnostics sanity.
    labels = pl.DataFrame(
        {"session": [1], "aid": [20], "y_clicks": [1], "y_carts": [1], "y_orders": [1]},
        schema={"session": pl.Int32, "aid": pl.Int32, "y_clicks": pl.Int8, "y_carts": pl.Int8, "y_orders": pl.Int8},
    )
    merged = pl.DataFrame(
        {
            "session": [1, 1],
            "aid": [20, 40],
            "hit_hist": [1.0, 0.0],
            "hit_sasrec": [0.0, 1.0],
            "recall_channel_hits": [1.0, 1.0],
        },
        schema={"session": pl.Int32, "aid": pl.Int32, "hit_hist": pl.Float32, "hit_sasrec": pl.Float32, "recall_channel_hits": pl.Float32},
    )
    diag = diagnose_recall_channels(merged, labels, k=20, max_candidates=2)
    assert diag["cap_hit_rate"] == 1.0
    assert diag["channels"]["hist"]["unique_pos_orders"] == 1.0
