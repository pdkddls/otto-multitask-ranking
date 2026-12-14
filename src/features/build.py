"""Polars feature builders for pre-ranking (cheap) and precision ranking (rich).

Scale-invariance rule:
All item statistics use fixed-length trailing windows (1 day and 7 days ending at
``asset_end_ts``) or ratios/rates rather than raw full-window counts, so train
(14-day assets) and eval (21-day assets) have identical feature distributions.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import polars as pl
import torch

from src.retrieval.covisit import TRANSITION_WEIGHT, TYPE_WEIGHT, recent_history
from src.retrieval.merge import RetrievalAssets
from src.utils import LOGGER, TASKS

NON_FEATURE_COLS = {
    "session",
    "aid",
    "y_clicks",
    "y_carts",
    "y_orders",
    "prerank_clicks",
    "prerank_carts",
    "prerank_orders",
}


def feature_columns(frame: pl.DataFrame, include_prerank_scores: bool = False) -> list[str]:
    excluded = set(NON_FEATURE_COLS)
    if include_prerank_scores:
        excluded -= {"prerank_clicks", "prerank_carts", "prerank_orders"}
    return [
        c
        for c, dt in frame.schema.items()
        if c not in excluded and not c.startswith("_") and dt.is_numeric()
    ]


@dataclass
class ItemStats:
    """Fixed-window (1d & 7d) item statistics fitted strictly on ``assets``."""

    table: pl.DataFrame  # keyed by aid

    @classmethod
    def fit(cls, assets: pl.DataFrame, asset_end_ts: int) -> "ItemStats":
        t7 = asset_end_ts - 7 * 86400
        t1 = asset_end_ts - 86400
        w7 = assets.filter(pl.col("ts") >= t7)
        if w7.height == 0:
            LOGGER.warning("ItemStats: 7d trailing window is empty; falling back to full asset window (%d rows)", assets.height)
            w7 = assets
        w1 = assets.filter(pl.col("ts") >= t1)

        s7 = (
            w7.group_by("aid")
            .agg(
                pl.len().alias("_n7"),
                (pl.col("type") == 0).sum().alias("_c7"),
                (pl.col("type") == 1).sum().alias("_ca7"),
                (pl.col("type") == 2).sum().alias("_o7"),
                pl.col("session").n_unique().alias("_u7"),
            )
            .with_columns(
                pl.col("_n7").cast(pl.Float32).log1p().alias("item_log_events_7d"),
                pl.col("_c7").cast(pl.Float32).log1p().alias("item_log_clicks_7d"),
                pl.col("_ca7").cast(pl.Float32).log1p().alias("item_log_carts_7d"),
                pl.col("_o7").cast(pl.Float32).log1p().alias("item_log_orders_7d"),
                ((pl.col("_ca7") + 0.5) / (pl.col("_c7") + 5.0)).cast(pl.Float32).alias("item_cart_rate_7d"),
                ((pl.col("_o7") + 0.5) / (pl.col("_c7") + 10.0)).cast(pl.Float32).alias("item_order_rate_7d"),
                ((pl.col("_o7") + 0.5) / (pl.col("_ca7") + 3.0)).cast(pl.Float32).alias("item_order_per_cart_7d"),
                (pl.col("_n7") / pl.col("_u7").clip(lower_bound=1)).cast(pl.Float32).alias("item_repeat_rate_7d"),
            )
        )
        s1 = (
            w1.group_by("aid")
            .agg(
                pl.len().alias("_n1"),
                (pl.col("type") == 1).sum().alias("_ca1"),
                (pl.col("type") == 2).sum().alias("_o1"),
            )
            .with_columns(
                pl.col("_n1").cast(pl.Float32).log1p().alias("item_log_events_1d"),
                pl.col("_ca1").cast(pl.Float32).log1p().alias("item_log_carts_1d"),
                pl.col("_o1").cast(pl.Float32).log1p().alias("item_log_orders_1d"),
            )
        )
        tbl = (
            s7.join(s1, on="aid", how="left")
            .with_columns(
                pl.col("_n1").fill_null(0),
                pl.col("item_log_events_1d").fill_null(0.0).cast(pl.Float32),
                pl.col("item_log_carts_1d").fill_null(0.0).cast(pl.Float32),
                pl.col("item_log_orders_1d").fill_null(0.0).cast(pl.Float32),
            )
            .with_columns(
                ((pl.col("_n1") + 0.5) / (pl.col("_n7") / 7.0 + 0.5))
                .cast(pl.Float32)
                .alias("item_trend_1d_vs_7d")
            )
            .drop(["_n7", "_c7", "_ca7", "_o7", "_u7", "_n1", "_ca1", "_o1"])
        )
        return cls(table=tbl)

    def save(self, path: str | Path) -> Path:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        self.table.write_parquet(p)
        return p

    @classmethod
    def load(cls, path: str | Path) -> "ItemStats":
        return cls(table=pl.read_parquet(path))


CHEAP_ITEM_COLS = [
    "aid",
    "item_log_events_7d",
    "item_cart_rate_7d",
    "item_order_rate_7d",
    "item_order_per_cart_7d",
]


def _session_summary(history: pl.DataFrame) -> pl.DataFrame:
    return (
        history.group_by("session")
        .agg(
            pl.len().alias("_slen"),
            pl.col("aid").n_unique().alias("_suniq"),
            (pl.col("type") == 0).sum().alias("_sc"),
            (pl.col("type") == 1).sum().alias("_sca"),
            (pl.col("type") == 2).sum().alias("_so"),
            pl.col("ts").min().alias("_smin_ts"),
            pl.col("ts").max().alias("_smax_ts"),
        )
        .with_columns(
            pl.col("_slen").cast(pl.Float32).log1p().alias("sess_log_len"),
            (pl.col("_suniq") / pl.col("_slen").clip(lower_bound=1)).cast(pl.Float32).alias("sess_unique_ratio"),
            (pl.col("_sca") / pl.col("_slen").clip(lower_bound=1)).cast(pl.Float32).alias("sess_cart_ratio"),
            (pl.col("_so") / pl.col("_slen").clip(lower_bound=1)).cast(pl.Float32).alias("sess_order_ratio"),
            (pl.col("_smax_ts") - pl.col("_smin_ts")).clip(lower_bound=0).cast(pl.Float32).log1p().alias("sess_log_dur"),
        )
    )


def _cheap_history_interaction(history: pl.DataFrame) -> pl.DataFrame:
    ev = history.with_columns(
        pl.int_range(pl.len()).over("session").alias("_pos"),
        pl.len().over("session").alias("_slen"),
        pl.col("ts").max().over("session").alias("_smax_ts"),
    )
    type_w = pl.col("type").replace_strict(TYPE_WEIGHT, return_dtype=pl.Float64)
    return (
        ev.with_columns(type_w.alias("_tw"))
        .group_by(["session", "aid"])
        .agg(
            pl.len().alias("_hcnt"),
            (pl.col("type") == 0).sum().cast(pl.Float32).alias("hist_clicks"),
            (pl.col("type") == 1).sum().cast(pl.Float32).alias("hist_carts"),
            (pl.col("type") == 2).sum().cast(pl.Float32).alias("hist_orders"),
            pl.col("type").sort_by("_pos").last().cast(pl.Float32).alias("hist_last_type_plus1"),
            pl.col("_tw").sum().cast(pl.Float32).alias("hist_weighted_actions"),
            pl.col("ts").min().alias("_hfirst_ts"),
            pl.col("ts").max().alias("_hlast_ts"),
            pl.col("ts").filter(pl.col("type") == 1).max().alias("_hlast_cart_ts"),
            pl.col("_pos").max().alias("_hlast_pos"),
            pl.col("_pos").filter(pl.col("type") == 1).max().alias("_hlast_cart_pos"),
            pl.col("_pos").filter(pl.col("type") == 2).max().alias("_hlast_order_pos"),
            pl.col("_slen").first().alias("_slen"),
            pl.col("_smax_ts").first().alias("_smax_ts"),
        )
        .with_columns(
            pl.lit(1.0, pl.Float32).alias("in_history"),
            pl.col("_hcnt").cast(pl.Float32).log1p().alias("hist_log_count"),
            (pl.col("hist_last_type_plus1") + 1.0).cast(pl.Float32).alias("hist_last_type_plus1"),
            (pl.col("_smax_ts") - pl.col("_hlast_ts")).clip(lower_bound=0).cast(pl.Float32).log1p().alias("hist_log_recency_sec"),
            pl.when(pl.col("_hlast_cart_ts").is_not_null())
            .then((pl.col("_smax_ts") - pl.col("_hlast_cart_ts")).clip(lower_bound=0).cast(pl.Float32).log1p())
            .otherwise(15.0)
            .cast(pl.Float32)
            .alias("hist_log_recency_cart"),
            pl.when(pl.col("_hlast_cart_pos").is_not_null())
            .then(
                pl.when(pl.col("_hlast_order_pos").is_null())
                .then(1.0)
                .otherwise((pl.col("_hlast_cart_pos") > pl.col("_hlast_order_pos")).cast(pl.Float32))
            )
            .otherwise(0.0)
            .cast(pl.Float32)
            .alias("hist_cart_after_order"),
            ((pl.col("_hlast_pos") + 1.0) / pl.col("_slen").clip(lower_bound=1)).cast(pl.Float32).alias("hist_last_pos_ratio"),
            (pl.col("_hlast_pos") == pl.col("_slen") - 1).cast(pl.Float32).alias("hist_is_last_item"),
            (pl.col("_hlast_ts") - pl.col("_hfirst_ts")).clip(lower_bound=0).cast(pl.Float32).log1p().alias("hist_log_span_sec"),
            (pl.col("_hcnt") / pl.col("_slen").clip(lower_bound=1)).cast(pl.Float32).alias("hist_share_of_session"),
        )
        .drop(
            [
                "_hcnt",
                "_hfirst_ts",
                "_hlast_ts",
                "_hlast_cart_ts",
                "_hlast_pos",
                "_hlast_cart_pos",
                "_hlast_order_pos",
                "_slen",
                "_smax_ts",
            ]
        )
    )


def build_prerank_features(
    candidates: pl.DataFrame,
    history: pl.DataFrame,
    item_stats: ItemStats,
) -> pl.DataFrame:
    """Attach cheap features used by the COLD-style pre-ranker."""
    sess = _session_summary(history).select(
        "session", "sess_log_len", "sess_unique_ratio", "sess_cart_ratio", "sess_order_ratio", "sess_log_dur"
    )
    hist_inter = _cheap_history_interaction(history).select(
        "session",
        "aid",
        "in_history",
        "hist_log_count",
        "hist_clicks",
        "hist_carts",
        "hist_orders",
        "hist_last_type_plus1",
        "hist_log_recency_sec",
        "hist_log_recency_cart",
        "hist_cart_after_order",
        "hist_last_pos_ratio",
        "hist_is_last_item",
    )
    df = (
        candidates.join(sess, on="session", how="left")
        .join(hist_inter, on=["session", "aid"], how="left")
        .join(item_stats.table.select(CHEAP_ITEM_COLS), on="aid", how="left")
    )
    fill_zero = [
        c
        for c in df.columns
        if c not in {"session", "aid", "hist_log_recency_sec", "hist_log_recency_cart"}
        and not c.startswith("y_")
        and df.schema[c].is_numeric()
    ]
    df = df.with_columns(
        *[pl.col(c).fill_null(0.0).fill_nan(0.0).cast(pl.Float32) for c in fill_zero],
        pl.col("hist_log_recency_sec").fill_null(15.0).fill_nan(15.0).cast(pl.Float32),
        pl.col("hist_log_recency_cart").fill_null(15.0).fill_nan(15.0).cast(pl.Float32),
    )
    return df


def _cross_matrix_features(
    candidates: pl.DataFrame,
    history: pl.DataFrame,
    matrix: pl.DataFrame,
    prefix: str,
    recent_n: int = 8,
    chunk_sessions: int = 100_000,
) -> pl.DataFrame:
    """Score EVERY surviving candidate against the last ``recent_n`` history items.

    Unlike recall-channel scores (which are 0 whenever an item wasn't in that channel's
    top-K), this gives dense co-visitation features for all candidates.
    """
    schema = {
        "session": pl.Int32,
        "aid": pl.Int32,
        f"x_{prefix}_sum": pl.Float32,
        f"x_{prefix}_max": pl.Float32,
        f"x_{prefix}_last": pl.Float32,
    }
    if matrix.height == 0 or candidates.height == 0:
        return pl.DataFrame(schema=schema)

    recent = recent_history(history, max_items=recent_n)
    # Chunk by session to avoid exploding memory on full OTTO.
    chunked = candidates.select("session", "aid").with_columns(
        ((pl.col("session").rank("dense") - 1) // max(chunk_sessions, 1)).alias("_c")
    )
    mat = matrix.select("aid_x", "aid_y", "w_norm")
    parts: list[pl.DataFrame] = []
    for part in chunked.partition_by("_c", maintain_order=True):
        cand_p = part.drop("_c")
        sids = cand_p.select("session").unique()
        rec_p = recent.join(sids, on="session", how="semi")
        # Keep only matrix rows whose source aid is in this chunk's histories.
        mat_p = mat.join(rec_p.select(pl.col("aid").unique().alias("aid_x")), on="aid_x", how="semi")
        # Join candidate -> history items -> matrix
        joined = (
            rec_p.join(mat_p, left_on="aid", right_on="aid_x")
            .join(cand_p, left_on=["session", "aid_y"], right_on=["session", "aid"], how="semi")
            .with_columns((pl.col("w_norm") / pl.col("recency").cast(pl.Float32).sqrt()).alias("_dec"))
            .group_by(["session", "aid_y"])
            .agg(
                pl.col("_dec").sum().cast(pl.Float32).alias(f"x_{prefix}_sum"),
                pl.col("w_norm").max().cast(pl.Float32).alias(f"x_{prefix}_max"),
                pl.col("w_norm").filter(pl.col("recency") == 1).max().fill_null(0.0).cast(pl.Float32).alias(f"x_{prefix}_last"),
            )
            .rename({"aid_y": "aid"})
        )
        parts.append(joined)
    if not parts:
        return pl.DataFrame(schema=schema)
    return pl.concat(parts)


def _sasrec_candidate_cosine(
    candidates: pl.DataFrame,
    history: pl.DataFrame,
    assets: RetrievalAssets,
) -> pl.DataFrame:
    """Compute exact SASRec cosine similarity for EVERY surviving candidate."""
    schema = {"session": pl.Int32, "aid": pl.Int32, "x_sasrec_cos": pl.Float32}
    if assets.sasrec is None or assets.sasrec.model is None or assets.sasrec.index is None:
        return pl.DataFrame(schema=schema)
    from src.retrieval.sasrec import _build_session_arrays

    sas = assets.sasrec
    index = sas.index
    model = sas.model
    max_len = int(sas.cfg.get("max_len", 50))
    sessions, items_np, types_np = _build_session_arrays(history, index, max_len=max_len, min_len=1)
    if len(sessions) == 0:
        return pl.DataFrame(schema=schema)

    model.eval()
    batch_size = int(sas.cfg.get("infer_batch_size", 1024))
    u_chunks: list[np.ndarray] = []
    with torch.no_grad():
        for i0 in range(0, len(sessions), batch_size):
            i1 = min(i0 + batch_size, len(sessions))
            u = model.encode_last(
                torch.from_numpy(items_np[i0:i1]).long().to(sas.device),
                torch.from_numpy(types_np[i0:i1]).long().to(sas.device),
            )
            u_chunks.append(u.cpu().numpy().astype(np.float32))
        item_v = model.item_vectors().cpu().numpy().astype(np.float32)  # [V, D]
    u_all = np.concatenate(u_chunks, axis=0)  # [S, D]

    s_map = pl.DataFrame({"session": sessions, "_sidx": np.arange(len(sessions), dtype=np.int32)})
    a_map = pl.DataFrame({"aid": index.aids, "_aidx": np.arange(len(index.aids), dtype=np.int32)})
    if s_map["session"].n_unique() != s_map.height or a_map["aid"].n_unique() != a_map.height:
        raise ValueError("Duplicate keys detected in SASRec session/aid index maps")
    cand_keys = candidates.select("session", "aid").unique(["session", "aid"], maintain_order=True)
    mapped = (
        cand_keys.join(s_map, on="session", how="left", maintain_order="left")
        .join(a_map, on="aid", how="left", maintain_order="left")
    )
    if mapped.height != cand_keys.height:
        raise RuntimeError(f"SASRec cosine join changed row count: {cand_keys.height} -> {mapped.height}")
    sidx = mapped["_sidx"].fill_null(-1).to_numpy()
    aidx = mapped["_aidx"].fill_null(-1).to_numpy()
    valid = (sidx >= 0) & (aidx >= 0)
    cos = np.zeros(len(sidx), dtype=np.float32)
    if valid.any():
        v_s = sidx[valid]
        v_a = aidx[valid]
        # Chunked dot product to keep peak RAM small.
        out = np.empty(len(v_s), dtype=np.float32)
        step = 500_000
        for i0 in range(0, len(v_s), step):
            i1 = min(i0 + step, len(v_s))
            out[i0:i1] = (u_all[v_s[i0:i1]] * item_v[v_a[i0:i1]]).sum(axis=1)
        cos[valid] = out
    return mapped.select("session", "aid").with_columns(pl.Series("x_sasrec_cos", cos, dtype=pl.Float32))


def _last_cart_anchor_features(
    candidates: pl.DataFrame,
    history: pl.DataFrame,
    covis_co: pl.DataFrame,
    covis_b2b: pl.DataFrame,
) -> pl.DataFrame:
    """Lookup co-visitation affinity from each session's most recent cart item to every candidate."""
    schema = {
        "session": pl.Int32,
        "aid": pl.Int32,
        "x_last_cart_co": pl.Float32,
        "x_last_cart_b2b": pl.Float32,
    }
    if candidates.height == 0 or history.height == 0:
        return pl.DataFrame(schema=schema)
    last_cart = (
        history.with_columns(pl.int_range(pl.len()).over("session").alias("_pos"))
        .filter(pl.col("type") == 1)
        .group_by("session")
        .agg(pl.col("aid").sort_by("_pos").last().cast(pl.Int32).alias("_cart_aid"))
    )
    if last_cart.height == 0:
        return pl.DataFrame(schema=schema)
    base = candidates.select("session", "aid").join(last_cart, on="session", how="inner")
    if base.height == 0:
        return pl.DataFrame(schema=schema)
    out = base
    if covis_co.height:
        out = out.join(
            covis_co.select(pl.col("aid_x").alias("_cart_aid"), pl.col("aid_y").alias("aid"), pl.col("w_norm").alias("x_last_cart_co")),
            on=["_cart_aid", "aid"],
            how="left",
        )
    else:
        out = out.with_columns(pl.lit(0.0, pl.Float32).alias("x_last_cart_co"))
    if covis_b2b.height:
        out = out.join(
            covis_b2b.select(pl.col("aid_x").alias("_cart_aid"), pl.col("aid_y").alias("aid"), pl.col("w_norm").alias("x_last_cart_b2b")),
            on=["_cart_aid", "aid"],
            how="left",
        )
    else:
        out = out.with_columns(pl.lit(0.0, pl.Float32).alias("x_last_cart_b2b"))
    return out.select(
        "session",
        "aid",
        pl.col("x_last_cart_co").fill_null(0.0).cast(pl.Float32),
        pl.col("x_last_cart_b2b").fill_null(0.0).cast(pl.Float32),
    )


def _cross_transition_features(
    candidates: pl.DataFrame,
    history: pl.DataFrame,
    matrix: pl.DataFrame,
    recent_n: int = 8,
    chunk_sessions: int = 100_000,
) -> pl.DataFrame:
    """Directed transition similarity (click->cart, click->order, cart->order) for every candidate."""
    schema = {
        "session": pl.Int32,
        "aid": pl.Int32,
        "x_tr_cart_sum": pl.Float32,
        "x_tr_cart_max": pl.Float32,
        "x_tr_order_sum": pl.Float32,
        "x_tr_order_max": pl.Float32,
    }
    if matrix.height == 0 or candidates.height == 0:
        return pl.DataFrame(schema=schema)

    recent = recent_history(history.filter(pl.col("type") < 2), max_items=recent_n, by_type=True)
    if recent.height == 0:
        return pl.DataFrame(schema=schema)

    relation = pl.lit(0.0)
    for (sx, sy), wt in TRANSITION_WEIGHT.items():
        relation = pl.when((pl.col("type") == sx) & (pl.col("type_y") == sy)).then(wt).otherwise(relation)
    chunked = candidates.select("session", "aid").with_columns(
        ((pl.col("session").rank("dense") - 1) // max(chunk_sessions, 1)).alias("_c")
    )
    mat = matrix.select("type_x", "type_y", "aid_x", "aid_y", "w")
    parts: list[pl.DataFrame] = []
    for part in chunked.partition_by("_c", maintain_order=True):
        cand_p = part.drop("_c")
        sids = cand_p.select("session").unique()
        rec_p = recent.join(sids, on="session", how="semi")
        mat_p = mat.join(rec_p.select(pl.col("aid").unique().alias("aid_x")), on="aid_x", how="semi")
        joined = (
            rec_p.join(mat_p, left_on=["aid", "type"], right_on=["aid_x", "type_x"])
            .join(cand_p, left_on=["session", "aid_y"], right_on=["session", "aid"], how="semi")
            .with_columns((relation * pl.col("w") / pl.col("recency").cast(pl.Float32).sqrt()).alias("_dec"))
            .group_by(["session", "aid_y"])
            .agg(
                pl.col("_dec").filter(pl.col("type_y") == 1).sum().fill_null(0.0).cast(pl.Float32).alias("x_tr_cart_sum"),
                pl.col("w").filter(pl.col("type_y") == 1).max().fill_null(0.0).cast(pl.Float32).alias("x_tr_cart_max"),
                pl.col("_dec").filter(pl.col("type_y") == 2).sum().fill_null(0.0).cast(pl.Float32).alias("x_tr_order_sum"),
                pl.col("w").filter(pl.col("type_y") == 2).max().fill_null(0.0).cast(pl.Float32).alias("x_tr_order_max"),
            )
            .rename({"aid_y": "aid"})
        )
        parts.append(joined)
    return pl.concat(parts) if parts else pl.DataFrame(schema=schema)


def build_ranker_features(
    preranked: pl.DataFrame,
    history: pl.DataFrame,
    assets: RetrievalAssets,
    item_stats: ItemStats,
    recent_n: int = 8,
) -> pl.DataFrame:
    """Enrich pre-ranked candidates with expensive cross-matrix, trend & within-session features."""
    extra_item_cols = ["aid"] + [c for c in item_stats.table.columns if c not in set(CHEAP_ITEM_COLS)]
    hist_extra = _cheap_history_interaction(history).select(
        "session", "aid", "hist_weighted_actions", "hist_log_span_sec", "hist_share_of_session"
    )
    df = preranked.join(item_stats.table.select(extra_item_cols), on="aid", how="left").join(
        hist_extra, on=["session", "aid"], how="left"
    )

    for prefix, mat in (
        ("cc", assets.covis_clicks),
        ("co", assets.covis_co),
        ("b2b", assets.covis_b2b),
    ):
        cross = _cross_matrix_features(preranked, history, mat, prefix=prefix, recent_n=recent_n)
        df = df.join(cross, on=["session", "aid"], how="left")

    tr_cross = _cross_transition_features(preranked, history, assets.transition, recent_n=recent_n)
    df = df.join(tr_cross, on=["session", "aid"], how="left")

    cart_anchor = _last_cart_anchor_features(preranked, history, assets.covis_co, assets.covis_b2b)
    df = df.join(cart_anchor, on=["session", "aid"], how="left")

    sas_cos = _sasrec_candidate_cosine(preranked, history, assets)
    if sas_cos.height:
        df = df.join(sas_cos, on=["session", "aid"], how="left")
    else:
        df = df.with_columns(pl.lit(0.0, pl.Float32).alias("x_sasrec_cos"))

    # Fill nulls introduced by joins.
    numeric_cols = [
        c for c in df.columns if c not in {"session", "aid"} and not c.startswith("y_") and df.schema[c].is_numeric()
    ]
    df = df.with_columns([pl.col(c).fill_null(0.0).fill_nan(0.0).cast(pl.Float32) for c in numeric_cols])

    # Within-session relative ranks (normalised to [0, 1]) for top-signal features.
    rank_sources = [c for c in ("recall_rrf", "x_cc_sum", "x_co_sum", "x_b2b_sum", "x_sasrec_cos", "item_order_rate_7d") if c in df.columns]
    n_cand = pl.len().over("session").clip(lower_bound=1).cast(pl.Float32)
    df = df.with_columns(
        [
            (pl.col(c).rank("average", descending=True).over("session").cast(pl.Float32) / n_cand).alias(f"sess_rank_{c}")
            for c in rank_sources
        ]
    )
    LOGGER.info("ranker features ready: %d rows x %d cols", df.height, df.width)
    return df
