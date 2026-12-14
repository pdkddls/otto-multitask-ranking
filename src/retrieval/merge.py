"""6-channel retrieval bundle, weighted-RRF union merge, diagnostics, and persistence.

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

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import polars as pl

from src.evaluation.metrics import candidate_coverage
from src.retrieval.covisit import (
    build_covisitation,
    build_transition,
    history_recall,
    matrix_recall,
    popularity_table,
    transition_recall,
)
from src.retrieval.sasrec import SASRecRetriever
from src.utils import LOGGER, TASKS, save_json, timer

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

    def save(self, directory: str | Path) -> Path:
        root = Path(directory)
        root.mkdir(parents=True, exist_ok=True)
        self.covis_clicks.write_parquet(root / "covis_clicks.parquet")
        self.covis_co.write_parquet(root / "covis_co.parquet")
        self.covis_b2b.write_parquet(root / "covis_b2b.parquet")
        self.transition.write_parquet(root / "transition.parquet")
        self.pop.write_parquet(root / "pop.parquet")
        has_sasrec = self.sasrec is not None
        if self.sasrec is not None:
            self.sasrec.save(root / "sasrec")
        save_json({"has_sasrec": has_sasrec}, root / "meta.json")
        return root

    @classmethod
    def load(cls, directory: str | Path) -> "RetrievalAssets":
        root = Path(directory)
        with (root / "meta.json").open("r", encoding="utf-8") as f:
            meta = json.load(f)
        sasrec = SASRecRetriever.load(root / "sasrec") if meta.get("has_sasrec", False) else None
        return cls(
            covis_clicks=pl.read_parquet(root / "covis_clicks.parquet"),
            covis_co=pl.read_parquet(root / "covis_co.parquet"),
            covis_b2b=pl.read_parquet(root / "covis_b2b.parquet"),
            transition=pl.read_parquet(root / "transition.parquet"),
            pop=pl.read_parquet(root / "pop.parquet"),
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


def diagnose_recall_channels(
    merged: pl.DataFrame,
    labels: pl.DataFrame,
    k: int = 20,
    max_candidates: int = 300,
) -> dict[str, Any]:
    """Compute per-channel coverage, unique positive contribution, overlap and cap-hit rate."""
    hit_cols = [c for c in merged.columns if c.startswith("hit_")]
    if merged.height == 0 or not hit_cols:
        return {}
    counts = merged.group_by("session").agg(pl.len().alias("n"))
    cap_hit_rate = float((counts["n"] >= max_candidates).mean()) if max_candidates > 0 and counts.height else 0.0
    mean_hits = float(merged["recall_channel_hits"].mean()) if "recall_channel_hits" in merged.columns else 0.0
    p50 = float(counts["n"].quantile(0.5)) if counts.height else 0.0
    p95 = float(counts["n"].quantile(0.95)) if counts.height else 0.0

    pos_union = labels.filter(
        (pl.col("y_clicks") == 1) | (pl.col("y_carts") == 1) | (pl.col("y_orders") == 1)
    ).select("session", "aid", *(f"y_{t}" for t in TASKS))
    pos_hits = merged.select("session", "aid", "recall_channel_hits", *hit_cols).join(
        pos_union, on=["session", "aid"], how="inner"
    )

    per_channel: dict[str, dict[str, float]] = {}
    summary_parts: list[str] = []
    for hcol in hit_cols:
        cname = hcol[len("hit_") :]
        ch_df = merged.filter(pl.col(hcol) > 0.0).select("session", "aid")
        cov = candidate_coverage(ch_df, labels, k=k)
        solo_df = pos_hits.filter((pl.col(hcol) > 0.0) & (pl.col("recall_channel_hits") == 1.0))
        entry = {
            "weighted_coverage": cov[f"weighted_coverage@{k}"],
            "unique_pos_pairs": float(solo_df.height),
            "unique_pos_orders": float(solo_df["y_orders"].sum()) if solo_df.height else 0.0,
            "mean_candidates": float(ch_df.height / max(counts.height, 1)),
        }
        per_channel[cname] = entry
        summary_parts.append(f"{cname}:cov={entry['weighted_coverage']:.4f}/uniq_ord={int(entry['unique_pos_orders'])}")

    LOGGER.info(
        "recall diag: cap_hit=%.1f%%, cands(p50=%.0f,p95=%.0f), mean_ch_overlap=%.2f | %s",
        100.0 * cap_hit_rate,
        p50,
        p95,
        mean_hits,
        " | ".join(summary_parts),
    )
    return {
        "cap_hit_rate": cap_hit_rate,
        "cands_p50": p50,
        "cands_p95": p95,
        "mean_channel_overlap": mean_hits,
        "channels": per_channel,
    }
