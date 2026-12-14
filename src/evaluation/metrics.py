"""Kaggle OTTO metric: per-task corpus Recall@K with denominator min(K, |GT|).

Sessions whose ground truth is missing from the candidate set still count in the
denominator, so the number is comparable across retrieval designs.
Ties are broken by aid ascending (same rule as v1).
"""
from __future__ import annotations

import polars as pl

from src.utils import TASK_WEIGHTS, TASKS


def gt_denominator(labels: pl.DataFrame, task: str, k: int) -> int:
    counts = labels.filter(pl.col(f"y_{task}") == 1).group_by("session").agg(pl.len().alias("n"))
    if counts.height == 0:
        return 0
    return int(counts.select(pl.col("n").clip(upper_bound=k).sum()).item())


def topk_frame(frame: pl.DataFrame, score_col: str, k: int) -> pl.DataFrame:
    if k < 1:
        raise ValueError("K must be >= 1")
    if frame.select(pl.col(score_col).is_nan().any() | pl.col(score_col).is_infinite().any()).item():
        raise FloatingPointError(f"Non-finite ranking scores in {score_col}")
    return (
        frame.select("session", "aid", score_col)
        .unique(["session", "aid"], keep="first")
        .sort(["session", score_col, "aid"], descending=[False, True, False])
        .group_by("session", maintain_order=True)
        .head(k)
    )


def recall_at_k(
    frame: pl.DataFrame,
    labels: pl.DataFrame,
    score_col: str | None,
    task: str,
    k: int = 20,
) -> float:
    """``score_col=None`` measures candidate coverage (every row counts as retrieved)."""
    denom = gt_denominator(labels, task, k)
    if denom == 0:
        return 0.0
    chosen = frame.select("session", "aid").unique() if score_col is None else topk_frame(frame, score_col, k)
    pos = labels.filter(pl.col(f"y_{task}") == 1).select("session", "aid")
    hits = chosen.join(pos, on=["session", "aid"], how="inner")
    if score_col is None:
        hits = hits.group_by("session").agg(pl.len().clip(upper_bound=k).alias("h"))
        return float(hits["h"].sum()) / denom
    return hits.height / denom


def evaluate_ranking(
    frame: pl.DataFrame,
    labels: pl.DataFrame,
    score_cols: dict[str, str],
    k: int = 20,
    prefix: str = "",
) -> dict[str, float]:
    out: dict[str, float] = {}
    weighted = 0.0
    for task in TASKS:
        rec = recall_at_k(frame, labels, score_cols[task], task, k)
        out[f"{prefix}recall@{k}_{task}"] = rec
        weighted += TASK_WEIGHTS[task] * rec
    out[f"{prefix}weighted_recall@{k}"] = weighted
    return out


def ranking_hits_per_task(
    frame: pl.DataFrame,
    labels: pl.DataFrame,
    score_cols: dict[str, str],
    k: int = 20,
) -> dict[str, int]:
    """Count exact top-K hits per task on a complete-session chunk (for exact chunked eval)."""
    hits_out: dict[str, int] = {}
    for task in TASKS:
        chosen = topk_frame(frame, score_cols[task], k)
        pos = labels.filter(pl.col(f"y_{task}") == 1).select("session", "aid")
        hits_out[task] = int(chosen.join(pos, on=["session", "aid"], how="inner").height)
    return hits_out


def finalize_ranking_metrics(
    hit_counts: dict[str, int],
    full_labels: pl.DataFrame,
    k: int = 20,
    prefix: str = "",
) -> dict[str, float]:
    """Divide accumulated per-task hit counts by full GT denominators (exact chunked parity)."""
    out: dict[str, float] = {}
    weighted = 0.0
    for task in TASKS:
        denom = gt_denominator(full_labels, task, k)
        rec = float(hit_counts.get(task, 0)) / denom if denom > 0 else 0.0
        out[f"{prefix}recall@{k}_{task}"] = rec
        weighted += TASK_WEIGHTS[task] * rec
    out[f"{prefix}weighted_recall@{k}"] = weighted
    return out


def candidate_coverage(frame: pl.DataFrame, labels: pl.DataFrame, k: int = 20, prefix: str = "") -> dict[str, float]:
    """Upper bound of Recall@K reachable by any ranker on this candidate set."""
    out: dict[str, float] = {}
    weighted = 0.0
    for task in TASKS:
        rec = recall_at_k(frame, labels, None, task, k)
        out[f"{prefix}coverage@{k}_{task}"] = rec
        weighted += TASK_WEIGHTS[task] * rec
    out[f"{prefix}weighted_coverage@{k}"] = weighted
    return out
