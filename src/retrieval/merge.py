"""6-channel retrieval bundle and weighted-RRF union merge with cold-start fallback.

The 6 active channels are intentionally orthogonal:
1. ``hist``         : within-session type & recency weighted revisits.
2. ``covis_clicks`` : 24h time-weighted co-visitation.
3. ``covis_co``     : 24h target-type-weighted co-visitation.
4. ``covis_b2b``    : 14d buy-to-buy (cart/order) co-visitation.
5. ``transition``   : directed cross-behaviour transitions (``trans_cart``, ``trans_order``).
6. ``sasrec``       : causal two-tower sequential embedding retrieval with logQ correction.

Recent popularity is kept strictly as a cold-start fallback for sessions that receive
fewer than ``fallback_min_candidates`` items from the 6 personalised channels, avoiding
polluting normal sessions with generic popular negatives.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import polars as pl

from src.retrieval.covisit import (
    build_covisitation,
    build_transition,
    history_recall,
    matrix_recall,
    popularity_table,
    transition_recall,
)
from src.retrieval.sasrec import SASRecRetriever
from src.utils import LOGGER, timer

DEFAULT_CHANNEL_WEIGHTS = {
    "hist": 2.5,
    "covis_co": 1.8,
    "covis_clicks": 1.5,
    "covis_b2b": 1.6,
    "trans_cart": 1.5,
    "trans_order": 1.8,
    "sasrec": 1.2,
}


@dataclass
class RetrievalAssets:
    covis_clicks: pl.DataFrame
    covis_co: pl.DataFrame
    covis_b2b: pl.DataFrame
    transition: pl.DataFrame
    pop: pl.DataFrame
    sasrec: SASRecRetriever | None

    @classmethod
    def fit(cls, assets: pl.DataFrame, cfg: dict[str, Any], seed: int = 2026) -> "RetrievalAssets":
        rcfg = cfg["retrieval"]
        mcfg = rcfg.get("matrices", {})
        with timer("fit 3x covisitation + transition matrices"):
            covis_clicks = build_covisitation(assets, "clicks", mcfg.get("clicks", mcfg))
            covis_co = build_covisitation(assets, "carts_orders", mcfg.get("carts_orders", mcfg))
            covis_b2b = build_covisitation(assets, "buy2buy", mcfg.get("buy2buy", mcfg))
            transition = build_transition(assets, mcfg.get("transition", mcfg))
        fallback_k = max(int(rcfg.get("fallback_min_candidates", 20)), 20)
        pop = popularity_table(assets, days=float(rcfg.get("pop_days", 7.0)), topk=fallback_k)
        sasrec_cfg = rcfg.get("sasrec", {})
        sasrec = None
        if sasrec_cfg.get("enabled", True):
            with timer("fit SASRec two-tower retriever"):
                sasrec = SASRecRetriever(sasrec_cfg, seed=seed).fit(assets)
        return cls(
            covis_clicks=covis_clicks,
            covis_co=covis_co,
            covis_b2b=covis_b2b,
            transition=transition,
            pop=pop,
            sasrec=sasrec,
        )

    def recall(self, history: pl.DataFrame, cfg: dict[str, Any]) -> pl.DataFrame:
        rcfg = cfg["retrieval"]
        q = rcfg.get("quotas", {})
        max_hist = int(rcfg.get("max_query_history", 30))

        channels: dict[str, pl.DataFrame] = {
            "hist": history_recall(history, int(q.get("hist", 50))),
            "covis_clicks": matrix_recall(
                history, self.covis_clicks, "covis_clicks", int(q.get("covis_clicks", 50)), max_hist
            ),
            "covis_co": matrix_recall(
                history, self.covis_co, "covis_co", int(q.get("covis_co", 50)), max_hist
            ),
            "covis_b2b": matrix_recall(
                history, self.covis_b2b, "covis_b2b", int(q.get("covis_b2b", 40)), max_hist
            ),
        }
        trans = transition_recall(history, self.transition, int(q.get("trans", 40)), max_hist)
        channels["trans_cart"] = trans["trans_cart"]
        channels["trans_order"] = trans["trans_order"]
        if self.sasrec is not None:
            channels["sasrec"] = self.sasrec.recall(history, int(q.get("sasrec", 50)))
        else:
            channels["sasrec"] = pl.DataFrame(schema={"session": pl.Int32, "aid": pl.Int32, "score_sasrec": pl.Float32})

        merged = merge_channels(
            channels,
            max_candidates=int(rcfg.get("max_candidates", 300)),
            channel_weights=rcfg.get("channel_weights"),
        )
        return _apply_cold_start_fallback(
            merged,
            all_sessions=history.select("session").unique(),
            pop_table=self.pop,
            min_candidates=int(rcfg.get("fallback_min_candidates", 20)),
        )


def _apply_cold_start_fallback(
    merged: pl.DataFrame,
    all_sessions: pl.DataFrame,
    pop_table: pl.DataFrame,
    min_candidates: int = 20,
) -> pl.DataFrame:
    """Backfill only sparse/cold-start sessions with recent popular items."""
    if min_candidates <= 0 or pop_table.height == 0:
        return merged
    counts = merged.group_by("session").agg(pl.len().alias("_cnt"))
    sparse = (
        all_sessions.join(counts, on="session", how="left")
        .with_columns(pl.col("_cnt").fill_null(0))
        .filter(pl.col("_cnt") < min_candidates)
        .select("session")
    )
    if sparse.height == 0:
        return merged

    fill_pairs = sparse.join(pop_table.select(pl.col("aid").cast(pl.Int32)), how="cross")
    fill_pairs = fill_pairs.join(merged.select("session", "aid"), on=["session", "aid"], how="anti")
    if fill_pairs.height == 0:
        return merged

    extra_cols = [
        pl.lit(0.0, dtype=pl.Float32).alias(c)
        for c in merged.columns
        if c not in {"session", "aid"}
    ]
    fill_frame = fill_pairs.with_columns(extra_cols).select(merged.columns)
    out = pl.concat([merged, fill_frame]).sort(["session", "aid"])
    LOGGER.info("cold-start popularity fallback: backfilled %d sparse sessions (+%d rows)", sparse.height, fill_frame.height)
    return out


def merge_channels(
    channels: dict[str, pl.DataFrame],
    max_candidates: int = 300,
    channel_weights: dict[str, float] | None = None,
) -> pl.DataFrame:
    """Quota-preserving union across all channels; keeps score, reciprocal rank and hit flags."""
    weights = {**DEFAULT_CHANNEL_WEIGHTS, **(channel_weights or {})}
    enriched: list[pl.DataFrame] = []
    ordered_names = [name for name in DEFAULT_CHANNEL_WEIGHTS if name in channels] + [
        name for name in channels if name not in DEFAULT_CHANNEL_WEIGHTS
    ]
    for name in ordered_names:
        frame = channels[name]
        scol = f"score_{name}"
        rcol = f"rrank_{name}"
        if frame.height == 0:
            enriched.append(
                pl.DataFrame(schema={"session": pl.Int32, "aid": pl.Int32, scol: pl.Float32, rcol: pl.Float32})
            )
            continue
        f = (
            frame.select(pl.col("session").cast(pl.Int32), pl.col("aid").cast(pl.Int32), pl.col(scol).cast(pl.Float32))
            .unique(["session", "aid"], keep="first")
            .sort(["session", scol, "aid"], descending=[False, True, False])
            .with_columns(
                (1.0 / (pl.int_range(pl.len()).over("session").cast(pl.Float32) + 5.0)).alias(rcol)
            )
        )
        enriched.append(f)

    non_empty = [f.select("session", "aid") for f in enriched if f.height > 0]
    if not non_empty:
        raise ValueError("All recall channels returned zero candidates")
    merged = pl.concat(non_empty).unique()
    for f in enriched:
        merged = merged.join(f, on=["session", "aid"], how="left")

    fill_exprs: list[pl.Expr] = []
    hit_exprs: list[pl.Expr] = []
    rrank_cols: list[str] = []
    weighted_rrank_exprs: list[pl.Expr] = []
    for name in ordered_names:
        scol, rcol = f"score_{name}", f"rrank_{name}"
        fill_exprs.append(pl.col(scol).fill_null(0.0).cast(pl.Float32))
        fill_exprs.append(pl.col(rcol).fill_null(0.0).cast(pl.Float32))
        hit_exprs.append((pl.col(rcol).fill_null(0.0) > 0.0).cast(pl.Float32).alias(f"hit_{name}"))
        rrank_cols.append(rcol)
        w = float(weights.get(name, 1.0))
        weighted_rrank_exprs.append(pl.col(rcol) * w)

    merged = merged.with_columns(fill_exprs)
    merged = merged.with_columns(
        *hit_exprs,
        pl.sum_horizontal(weighted_rrank_exprs).cast(pl.Float32).alias("recall_rrf"),
        pl.sum_horizontal([(pl.col(c) > 0).cast(pl.Float32) for c in rrank_cols]).alias("recall_channel_hits"),
    )
    if max_candidates > 0:
        merged = (
            merged.sort(["session", "recall_rrf", "aid"], descending=[False, True, False])
            .group_by("session", maintain_order=True)
            .head(max_candidates)
        )
    merged = merged.sort(["session", "aid"])
    n_sess = merged["session"].n_unique()
    LOGGER.info(
        "merged candidates: %d rows across %d sessions (mean %.1f/session)",
        merged.height,
        n_sess,
        merged.height / max(n_sess, 1),
    )
    return merged
