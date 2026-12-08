"""Per-task rank/z-score blending between LightGBM and HSTU precision rankers."""
from __future__ import annotations

import numpy as np
import polars as pl

from src.evaluation.metrics import recall_at_k
from src.utils import LOGGER, TASKS


def _session_zscore(col: str) -> pl.Expr:
    mean = pl.col(col).mean().over("session")
    std = pl.col(col).std().over("session").fill_null(1.0)
    return pl.when(std > 1e-6).then((pl.col(col) - mean) / std).otherwise(0.0).cast(pl.Float32)


def _session_rrank(col: str) -> pl.Expr:
    r = pl.col(col).rank("average", descending=True).over("session").cast(pl.Float32)
    return (1.0 / (r + 10.0)).cast(pl.Float32)


def fit_blend_weights(
    val_frame: pl.DataFrame,
    val_labels: pl.DataFrame,
    col_a_prefix: str = "lgbm",
    col_b_prefix: str = "hstu",
    mode: str = "zscore",
    k: int = 20,
) -> dict[str, float]:
    """Grid-search weight w in [0, 1] per task on validation: score = w*A + (1-w)*B."""
    norm_fn = _session_zscore if mode == "zscore" else _session_rrank
    weights: dict[str, float] = {}
    grid = np.linspace(0.0, 1.0, 21)
    for task in TASKS:
        ca, cb = f"{col_a_prefix}_{task}", f"{col_b_prefix}_{task}"
        sub = val_frame.select("session", "aid", norm_fn(ca).alias("_a"), norm_fn(cb).alias("_b"))
        best_w, best_rec = 0.5, -1.0
        for w in grid:
            cand = sub.with_columns((float(w) * pl.col("_a") + float(1.0 - w) * pl.col("_b")).alias("_s"))
            rec = recall_at_k(cand, val_labels, "_s", task, k=k)
            if rec > best_rec + 1e-9:
                best_rec = rec
                best_w = float(w)
        weights[task] = round(best_w, 4)
        LOGGER.info("blend[%s]: w_%s=%.2f, w_%s=%.2f -> val recall@%d=%.4f", task, col_a_prefix, best_w, col_b_prefix, 1.0 - best_w, k, best_rec)
    return weights


def apply_blend(
    frame: pl.DataFrame,
    weights: dict[str, float],
    col_a_prefix: str = "lgbm",
    col_b_prefix: str = "hstu",
    mode: str = "zscore",
) -> pl.DataFrame:
    norm_fn = _session_zscore if mode == "zscore" else _session_rrank
    exprs = []
    for task in TASKS:
        w = float(weights[task])
        ca, cb = f"{col_a_prefix}_{task}", f"{col_b_prefix}_{task}"
        exprs.append((w * norm_fn(ca) + (1.0 - w) * norm_fn(cb)).cast(pl.Float32).alias(f"blend_{task}"))
    return frame.with_columns(exprs)
