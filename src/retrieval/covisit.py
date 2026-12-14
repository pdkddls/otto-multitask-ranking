"""Vectorised (Polars) item-to-item matrices and matrix-based recall.

Matrices (all keyed by ``aid_x`` -> top ``aid_y``):

* ``clicks``       : co-visits within 24h, time-weighted (later weeks weigh more).
* ``carts_orders`` : co-visits within 24h, weighted by the *target* event type.
* ``buy2buy``      : cart/order <-> cart/order within 14 days.
* ``transition``   : v1's directed click->cart / click->order / cart->order transitions,
                     kept as a project highlight but rewritten without Python loops.

Work is split into ``n_parts`` aid partitions x session chunks to bound memory on
the full 216M-event OTTO log.
"""
from __future__ import annotations

from typing import Any, Iterator

import numpy as np
import polars as pl

from src.utils import LOGGER

TYPE_WEIGHT = {0: 1.0, 1: 6.0, 2: 3.0}
TRANSITION_WEIGHT = {(0, 1): 3.0, (0, 2): 6.0, (1, 2): 4.0}


def _tail(events: pl.DataFrame, n: int) -> pl.DataFrame:
    return events.group_by("session", maintain_order=True).tail(n)


def _session_chunks(events: pl.DataFrame, chunk_sessions: int) -> Iterator[pl.DataFrame]:
    """Stream contiguous session slices without materialising all chunks in RAM."""
    if events.height == 0:
        return
    step = max(int(chunk_sessions), 1)
    sessions = events["session"].to_numpy()
    change = np.flatnonzero(np.concatenate([[True], sessions[1:] != sessions[:-1], [True]]))
    n_runs = len(change) - 1
    if n_runs != int(events["session"].n_unique()):
        events = events.sort("session", maintain_order=True)
        sessions = events["session"].to_numpy()
        change = np.flatnonzero(np.concatenate([[True], sessions[1:] != sessions[:-1], [True]]))
        n_runs = len(change) - 1
    for g0 in range(0, n_runs, step):
        g1 = min(g0 + step, n_runs)
        s0, s1 = int(change[g0]), int(change[g1])
        yield events.slice(s0, s1 - s0)


def _reduce(frames: list[pl.DataFrame], keys: list[str]) -> pl.DataFrame:
    return pl.concat(frames).group_by(keys).agg(pl.col("w").sum())


def _topk_per_key(frame: pl.DataFrame, key: list[str], topk: int) -> pl.DataFrame:
    return (
        frame.sort([*key, "w", "aid_y"], descending=[*([False] * len(key)), True, False])
        .group_by(key, maintain_order=True)
        .head(topk)
        .with_columns((pl.col("w") / pl.col("w").max().over(key)).cast(pl.Float32).alias("w_norm"))
        .with_columns(pl.col("w").cast(pl.Float32))
    )


def build_covisitation(events: pl.DataFrame, kind: str, cfg: dict[str, Any]) -> pl.DataFrame:
    """Return ``aid_x, aid_y, w, w_norm`` (top-k neighbours per aid_x)."""
    topk = int(cfg.get("topk", 40))
    n_parts = int(cfg.get("n_parts", 1))
    chunk_sessions = int(cfg.get("chunk_sessions", 300_000))
    tail = int(cfg.get("tail", 30))
    if kind == "buy2buy":
        ev = events.filter(pl.col("type") > 0)
        max_dt = 14 * 86400
        dedupe = ["session", "aid", "aid_y"]
        weight = pl.lit(1.0)
    elif kind == "clicks":
        ev = events
        max_dt = 24 * 3600
        dedupe = ["session", "aid", "aid_y"]
        tmin, tmax = int(events["ts"].min()), int(events["ts"].max())
        weight = 1.0 + 3.0 * (pl.col("ts") - tmin) / max(tmax - tmin, 1)
    elif kind == "carts_orders":
        ev = events
        max_dt = 24 * 3600
        dedupe = ["session", "aid", "aid_y", "type_y"]
        weight = pl.col("type_y").replace_strict(TYPE_WEIGHT, return_dtype=pl.Float64)
    else:
        raise ValueError(f"Unknown covisitation kind: {kind}")
    ev = _tail(ev.select("session", "aid", "ts", "type"), tail)
    outputs: list[pl.DataFrame] = []
    for part in range(n_parts):
        acc: list[pl.DataFrame] = []
        for chunk in _session_chunks(ev, chunk_sessions):
            left = chunk if n_parts == 1 else chunk.filter(pl.col("aid") % n_parts == part)
            pairs = (
                left.join(chunk, on="session", suffix="_y")
                .filter((pl.col("aid") != pl.col("aid_y")) & ((pl.col("ts") - pl.col("ts_y")).abs() < max_dt))
                .with_columns(weight.alias("_w"))
                .group_by(dedupe)
                .agg(pl.col("_w").max().alias("w"))
                .group_by(["aid", "aid_y"])
                .agg(pl.col("w").sum())
            )
            acc.append(pairs)
            if len(acc) >= 8:
                acc = [_reduce(acc, ["aid", "aid_y"])]
        if acc:
            outputs.append(_topk_per_key(_reduce(acc, ["aid", "aid_y"]), ["aid"], topk))
    if not outputs:
        return pl.DataFrame(schema={"aid_x": pl.Int32, "aid_y": pl.Int32, "w": pl.Float32, "w_norm": pl.Float32})
    out = pl.concat(outputs).rename({"aid": "aid_x"})
    LOGGER.info("covis[%s]: %d pairs for %d source items", kind, out.height, out["aid_x"].n_unique())
    return out


def build_transition(events: pl.DataFrame, cfg: dict[str, Any]) -> pl.DataFrame:
    """Directed cross-behaviour transitions with support shrinkage.

    score(x -> y | s, t) = w(x, y) / (sum_y' w(x, y') + smoothing), where w sums
    exp(-dt / decay) over later events within ``window`` positions.
    """
    topk = int(cfg.get("topk", 40))
    window = int(cfg.get("window", 20))
    decay = float(cfg.get("time_decay_seconds", 3600.0))
    smoothing = float(cfg.get("smoothing", 5.0))
    n_parts = int(cfg.get("n_parts", 1))
    chunk_sessions = int(cfg.get("chunk_sessions", 300_000))
    tail = int(cfg.get("tail", 50))
    ev = _tail(events.select("session", "aid", "ts", "type"), tail).with_columns(
        pl.int_range(pl.len()).over("session").alias("pos")
    )
    allowed = pl.lit(False)
    for (sx, sy) in TRANSITION_WEIGHT:
        allowed |= (pl.col("type") == sx) & (pl.col("type_y") == sy)
    keys = ["type", "type_y", "aid", "aid_y"]
    outputs: list[pl.DataFrame] = []
    for part in range(n_parts):
        acc: list[pl.DataFrame] = []
        for chunk in _session_chunks(ev, chunk_sessions):
            left = chunk.filter(pl.col("type") < 2)
            if n_parts > 1:
                left = left.filter(pl.col("aid") % n_parts == part)
            right = chunk.filter(pl.col("type") > 0)
            pairs = (
                left.join(right, on="session", suffix="_y")
                .filter(
                    (pl.col("pos_y") > pl.col("pos"))
                    & (pl.col("pos_y") - pl.col("pos") <= window)
                    & (pl.col("aid") != pl.col("aid_y"))
                    & allowed
                )
                .with_columns((-(pl.col("ts_y") - pl.col("ts")).clip(lower_bound=0) / decay).exp().alias("w"))
                .group_by(keys)
                .agg(pl.col("w").sum())
            )
            acc.append(pairs)
            if len(acc) >= 8:
                acc = [_reduce(acc, keys)]
        if not acc:
            continue
        agg = _reduce(acc, keys)
        agg = agg.with_columns(
            (pl.col("w") / (pl.col("w").sum().over(["type", "type_y", "aid"]) + smoothing)).alias("w")
        )
        outputs.append(_topk_per_key(agg, ["type", "type_y", "aid"], topk))
    if not outputs:
        return pl.DataFrame(
            schema={"type_x": pl.Int8, "type_y": pl.Int8, "aid_x": pl.Int32, "aid_y": pl.Int32, "w": pl.Float32, "w_norm": pl.Float32}
        )
    out = pl.concat(outputs).rename({"aid": "aid_x", "type": "type_x"})
    LOGGER.info("transition: %d directed pairs", out.height)
    return out


def recent_history(history: pl.DataFrame, max_items: int = 30, by_type: bool = False) -> pl.DataFrame:
    """Last occurrence of each (session, aid[, type]) with recency rank (1 = latest)."""
    keys = ["session", "aid", "type"] if by_type else ["session", "aid"]
    last = (
        history.with_columns(pl.int_range(pl.len()).over("session").alias("_pos"))
        .group_by(keys)
        .agg(pl.col("_pos").max(), pl.col("ts").max())
        .with_columns(pl.col("_pos").rank("ordinal", descending=True).over("session").alias("recency"))
        .filter(pl.col("recency") <= max_items)
        .drop("_pos")
    )
    return last


def matrix_recall(
    history: pl.DataFrame,
    matrix: pl.DataFrame,
    name: str,
    topk: int,
    max_history: int = 30,
    chunk_sessions: int = 50_000,
) -> pl.DataFrame:
    """Score = sum over recent history items of w_norm(x -> y) / sqrt(recency)."""
    score_col = f"score_{name}"
    if matrix.height == 0 or history.height == 0:
        return pl.DataFrame(schema={"session": pl.Int32, "aid": pl.Int32, score_col: pl.Float32})
    recent = recent_history(history, max_history)
    mat = matrix.select("aid_x", "aid_y", "w_norm")
    parts: list[pl.DataFrame] = []
    for chunk in _session_chunks(recent, chunk_sessions):
        scored = (
            chunk.join(mat, left_on="aid", right_on="aid_x")
            .group_by(["session", "aid_y"])
            .agg((pl.col("w_norm") / pl.col("recency").cast(pl.Float32).sqrt()).sum().alias(score_col))
            .rename({"aid_y": "aid"})
        )
        if scored.height:
            parts.append(_topk_session(scored, score_col, topk))
    if not parts:
        return pl.DataFrame(schema={"session": pl.Int32, "aid": pl.Int32, score_col: pl.Float32})
    return pl.concat(parts)


def transition_recall(
    history: pl.DataFrame,
    matrix: pl.DataFrame,
    topk: int,
    max_history: int = 30,
    chunk_sessions: int = 50_000,
) -> dict[str, pl.DataFrame]:
    empty = {
        name: pl.DataFrame(schema={"session": pl.Int32, "aid": pl.Int32, f"score_{name}": pl.Float32})
        for name in ("trans_cart", "trans_order")
    }
    if matrix.height == 0 or history.height == 0:
        return empty
    recent = recent_history(history.filter(pl.col("type") < 2), max_history, by_type=True)
    if recent.height == 0:
        return empty
    relation = pl.lit(0.0)
    for (sx, sy), wt in TRANSITION_WEIGHT.items():
        relation = pl.when((pl.col("type") == sx) & (pl.col("type_y") == sy)).then(wt).otherwise(relation)
    mat = matrix.select("type_x", "type_y", "aid_x", "aid_y", "w")
    parts: dict[str, list[pl.DataFrame]] = {"trans_cart": [], "trans_order": []}
    for chunk in _session_chunks(recent, chunk_sessions):
        joined = chunk.join(
            mat,
            left_on=["aid", "type"],
            right_on=["aid_x", "type_x"],
        ).with_columns((relation * pl.col("w") / pl.col("recency").cast(pl.Float32).sqrt()).alias("s"))
        for target, name in ((1, "trans_cart"), (2, "trans_order")):
            scored = (
                joined.filter(pl.col("type_y") == target)
                .group_by(["session", "aid_y"])
                .agg(pl.col("s").sum().alias(f"score_{name}"))
                .rename({"aid_y": "aid"})
            )
            if scored.height:
                parts[name].append(_topk_session(scored, f"score_{name}", topk))
    return {
        name: pl.concat(lst) if lst else empty[name]
        for name, lst in parts.items()
    }


def _topk_session(frame: pl.DataFrame, score_col: str, topk: int) -> pl.DataFrame:
    return (
        frame.sort(["session", score_col, "aid"], descending=[False, True, False])
        .group_by("session", maintain_order=True)
        .head(topk)
        .with_columns(pl.col(score_col).cast(pl.Float32), pl.col("aid").cast(pl.Int32))
    )


def history_recall(history: pl.DataFrame, topk: int = 50) -> pl.DataFrame:
    """Type-weighted, log-spaced recency score of items already in the session."""
    n = pl.len().over("session")
    pos = pl.int_range(pl.len()).over("session")
    frac = pl.when(n > 1).then(pos / (n - 1)).otherwise(1.0)
    time_w = (2.0 ** (0.1 + 0.9 * frac)) - 1.0
    type_w = pl.col("type").replace_strict(TYPE_WEIGHT, return_dtype=pl.Float64)
    scored = (
        history.with_columns((time_w * type_w).alias("_s"))
        .group_by(["session", "aid"])
        .agg(pl.col("_s").sum().alias("score_hist"))
    )
    return _topk_session(scored, "score_hist", topk)


def popularity_table(assets: pl.DataFrame, days: float = 7.0, topk: int = 20) -> pl.DataFrame:
    end = int(assets["ts"].max())
    recent = assets.filter(pl.col("ts") >= end - int(days * 86400))
    type_w = pl.col("type").replace_strict({0: 1.0, 1: 3.0, 2: 6.0}, return_dtype=pl.Float64)
    return (
        recent.group_by("aid")
        .agg(type_w.sum().alias("score_pop"))
        .sort(["score_pop", "aid"], descending=[True, False])
        .head(topk)
        .with_columns(pl.col("score_pop").cast(pl.Float32))
    )


def popularity_recall(sessions: pl.DataFrame, table: pl.DataFrame) -> pl.DataFrame:
    return sessions.select("session").unique().join(table, how="cross")
