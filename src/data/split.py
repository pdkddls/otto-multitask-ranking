"""Kaggle-style temporal protocol.

Two symmetric windows replace the old two-level expanding OOF:

* ``train`` window: retrieval/feature assets fit on days [0, 14); queries are sessions
  starting in days [14, 21), randomly truncated; future events give labels.
* ``eval`` window:  assets fit on days [0, 21); queries start in days [21, 28) and are
  split by session hash into ``val`` (tuning / early stopping) and ``test`` (report once).

Because both windows are "assets from the past N days -> queries in the next week",
every feature has the same meaning and scale for training and evaluation.
Sessions that straddle the query start are excluded from queries (their prefix still
belongs to the assets), following the common OTTO local-CV recipe.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import polars as pl

from src.utils import LOGGER, TASKS, session_hash_fraction


@dataclass
class QuerySet:
    name: str
    history: pl.DataFrame  # observed prefix events (canonical schema)
    labels: pl.DataFrame  # positives: session, aid, y_clicks, y_carts, y_orders
    protocol: str = "random"

    @property
    def n_sessions(self) -> int:
        return int(self.history["session"].n_unique()) if self.history.height else 0


@dataclass
class Window:
    name: str
    assets: pl.DataFrame
    asset_end_ts: int
    query_sets: dict[str, QuerySet] = field(default_factory=dict)


def truncate_sessions(
    events: pl.DataFrame,
    mode: str = "random",
    seed: int = 0,
    holdout_fraction: float = 0.2,
    min_history: int = 2,
) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Split every session into an observed prefix and a future suffix.

    ``random``  : cut uniformly in [1, n-1] (how Kaggle built the OTTO test set).
    ``fraction``: legacy v1 protocol, prefix = round(n * (1 - holdout_fraction)).
    """
    ev = events.with_columns(
        pl.int_range(pl.len()).over("session").alias("_pos"),
        pl.len().over("session").alias("_n"),
    )
    if mode == "random":
        ev = ev.filter(pl.col("_n") >= 2)
        u = session_hash_fraction("session", seed)
        cut = (1 + (u * (pl.col("_n") - 1)).floor()).cast(pl.Int64)
    elif mode == "fraction":
        if not 0 < holdout_fraction < 1:
            raise ValueError("holdout_fraction must be in (0, 1)")
        ev = ev.filter(pl.col("_n") > min_history)
        cut = (
            (pl.col("_n") * (1.0 - holdout_fraction))
            .round()
            .cast(pl.Int64)
            .clip(lower_bound=min_history)
        )
        cut = pl.min_horizontal(cut, pl.col("_n") - 1)
    else:
        raise ValueError(f"Unknown truncation mode: {mode}")
    ev = ev.with_columns(cut.alias("_cut"))
    history = ev.filter(pl.col("_pos") < pl.col("_cut")).drop("_pos", "_n", "_cut")
    future = ev.filter(pl.col("_pos") >= pl.col("_cut")).drop("_pos", "_n", "_cut")
    return history, future


def build_labels(future: pl.DataFrame) -> pl.DataFrame:
    """Kaggle labels: first future click; all unique future carts / orders."""
    clicks = (
        future.filter(pl.col("type") == 0)
        .group_by("session", maintain_order=True)
        .agg(pl.col("aid").first())
        .with_columns(pl.lit(1, pl.Int8).alias("y_clicks"))
    )
    carts = (
        future.filter(pl.col("type") == 1)
        .select("session", "aid")
        .unique()
        .with_columns(pl.lit(1, pl.Int8).alias("y_carts"))
    )
    orders = (
        future.filter(pl.col("type") == 2)
        .select("session", "aid")
        .unique()
        .with_columns(pl.lit(1, pl.Int8).alias("y_orders"))
    )
    labels = clicks.join(carts, on=["session", "aid"], how="full", coalesce=True).join(
        orders, on=["session", "aid"], how="full", coalesce=True
    )
    return labels.with_columns(
        [pl.col(f"y_{t}").fill_null(0).cast(pl.Int8) for t in TASKS]
    ).sort(["session", "aid"])


def attach_labels(frame: pl.DataFrame, labels: pl.DataFrame) -> pl.DataFrame:
    """Left-join task labels onto a (session, aid) candidate frame."""
    out = frame.drop([c for c in (f"y_{t}" for t in TASKS) if c in frame.columns])
    out = out.join(labels, on=["session", "aid"], how="left")
    return out.with_columns([pl.col(f"y_{t}").fill_null(0).cast(pl.Int8) for t in TASKS])


def _query_sessions(events: pl.DataFrame, start_ts: int, end_ts: int) -> pl.DataFrame:
    """Sessions whose first event is in [start, end); events clipped to < end."""
    first = events.group_by("session").agg(pl.col("ts").min().alias("_first"))
    keep = first.filter((pl.col("_first") >= start_ts) & (pl.col("_first") < end_ts)).select("session")
    return events.join(keep, on="session", how="semi", maintain_order="left").filter(pl.col("ts") < end_ts)


def build_windows(events: pl.DataFrame, cfg: dict[str, Any]) -> dict[str, Window]:
    scfg = cfg["split"]
    seed = int(scfg.get("seed", cfg.get("seed", 2026)))
    day = int(scfg.get("day_seconds", 86400))
    t0 = int(events["ts"].min())
    lookback = scfg.get("asset_lookback_days")

    def ts_of(d: float) -> int:
        return t0 + int(round(float(d) * day))

    windows: dict[str, Window] = {}
    for name in ("train", "eval"):
        wcfg = scfg[f"{name}_window"]
        asset_end = ts_of(wcfg["asset_end_day"])
        q_start, q_end = ts_of(wcfg["query_start_day"]), ts_of(wcfg["query_end_day"])
        if q_start < asset_end:
            raise ValueError(f"{name}: queries must start at/after the asset cut")
        asset_filter = pl.col("ts") < asset_end
        if lookback:
            asset_filter &= pl.col("ts") >= asset_end - int(float(lookback) * day)
        assets = events.filter(asset_filter)
        queries = _query_sessions(events, q_start, q_end)
        window = Window(name=name, assets=assets, asset_end_ts=asset_end)

        if name == "train":
            frac = float(scfg.get("train_query_fraction", 1.0))
            if frac < 1.0:
                queries = queries.filter(session_hash_fraction("session", seed + 11) < frac)
            hist, fut = truncate_sessions(queries, scfg.get("truncation", "random"), seed + 1)
            window.query_sets["train"] = QuerySet("train", hist, build_labels(fut))
        else:
            frac = float(scfg.get("eval_query_fraction", 1.0))
            if frac < 1.0:
                queries = queries.filter(session_hash_fraction("session", seed + 13) < frac)
            is_val = session_hash_fraction("session", seed + 17) < float(scfg.get("val_share", 0.5))
            protocols = list(scfg.get("eval_protocols", ["random"]))
            if protocols[0] != "random":
                raise ValueError("The first eval protocol must be 'random' (used for tuning)")
            for protocol in protocols:
                hist, fut = truncate_sessions(
                    queries,
                    protocol,
                    seed + 2,
                    holdout_fraction=float(scfg.get("holdout_fraction", 0.2)),
                    min_history=int(scfg.get("min_history", 2)),
                )
                suffix = "" if protocol == "random" else f"_{protocol}"
                for part, mask in (("val", is_val), ("test", ~is_val)):
                    h = hist.filter(mask)
                    f = fut.filter(mask)
                    qname = f"{part}{suffix}"
                    window.query_sets[qname] = QuerySet(qname, h, build_labels(f), protocol)
        windows[name] = window
        LOGGER.info(
            "window %s: asset events=%d (%d sessions), query sets=%s",
            name,
            assets.height,
            assets["session"].n_unique(),
            {k: v.n_sessions for k, v in window.query_sets.items()},
        )
        if not all(q.n_sessions for q in window.query_sets.values()):
            raise ValueError(f"Window {name} produced an empty query set; check split days / data range")
    return windows
