from __future__ import annotations

import numpy as np
import pandas as pd

TASKS = ("clicks", "carts", "orders")

# Features introduced for candidate-aware MTGR-style ranking.  Keeping the
# list explicit lets the pipeline run a clean backbone-only ablation.
CROSS_FEATURE_COLUMNS = {
    "session_carts_count",
    "session_clicks_count",
    "session_orders_count",
    "session_weighted_actions",
    "session_clicks_share",
    "session_carts_share",
    "session_orders_share",
    "item_session_count",
    "item_order_rate",
    "hist_clicks_count",
    "hist_carts_count",
    "hist_orders_count",
    "hist_weighted_actions",
    "hist_last_type_id",
    "hist_recency_decay",
    "candidate_recall_density",
    "hist_clicks_share",
    "hist_clicks_item_rate",
    "hist_carts_share",
    "hist_carts_item_rate",
    "hist_orders_share",
    "hist_orders_item_rate",
}


def drop_cross_features(frame: pd.DataFrame) -> pd.DataFrame:
    """Remove only the added candidate-aware features for a controlled ablation."""
    return frame.drop(
        columns=[c for c in CROSS_FEATURE_COLUMNS if c in frame.columns],
        errors="ignore",
    )


def _session_features(history: pd.DataFrame) -> pd.DataFrame:
    grouped = history.groupby("session", sort=False)
    out = grouped.agg(
        session_len=("aid", "size"),
        session_unique=("aid", "nunique"),
        session_start=("ts", "min"),
        session_end=("ts", "max"),
    ).reset_index()
    out["session_duration"] = out["session_end"] - out["session_start"]
    out = out.drop(columns=["session_start", "session_end"])
    type_counts = (
        history.assign(_v=1)
        .pivot_table(
            index="session",
            columns="type",
            values="_v",
            aggfunc="sum",
            fill_value=0,
        )
        .reset_index()
    )
    for task in TASKS:
        if task not in type_counts:
            type_counts[task] = 0
        type_counts = type_counts.rename(columns={task: f"session_{task}_count"})
    out = out.merge(type_counts, on="session", how="left")
    out["session_weighted_actions"] = (
        out["session_clicks_count"]
        + 3.0 * out["session_carts_count"]
        + 6.0 * out["session_orders_count"]
    )
    for task in TASKS:
        out[f"session_{task}_share"] = out[f"session_{task}_count"] / out["session_len"].clip(lower=1)
    return out


def _item_features(history: pd.DataFrame) -> pd.DataFrame:
    pivot = (
        history.assign(v=1)
        .pivot_table(index="aid", columns="type", values="v", aggfunc="sum", fill_value=0)
        .reset_index()
    )
    for task in TASKS:
        if task not in pivot:
            pivot[task] = 0
        pivot = pivot.rename(columns={task: f"item_{task}_count"})
    pivot["item_total_count"] = pivot[[f"item_{t}_count" for t in TASKS]].sum(axis=1)
    item_sessions = history.groupby("aid", sort=False)["session"].nunique().rename("item_session_count")
    pivot = pivot.merge(item_sessions, on="aid", how="left")
    pivot["item_order_rate"] = (
        pivot["item_orders_count"] + 1.0
    ) / (pivot["item_total_count"] + 3.0)
    return pivot


def _candidate_history_features(history: pd.DataFrame) -> pd.DataFrame:
    """Build causal session × candidate cross features from observed history."""
    if history.empty:
        return pd.DataFrame(
            columns=[
                "session",
                "aid",
                "hist_item_count",
                "hist_clicks_count",
                "hist_carts_count",
                "hist_orders_count",
                "hist_weighted_actions",
                "hist_item_first_ts",
                "hist_item_last_ts",
                "hist_last_type_id",
            ]
        )
    sort_cols = ["session", "ts"] + (["_event_order"] if "_event_order" in history.columns else [])
    ordered = history.sort_values(sort_cols, kind="stable")
    stats = ordered.groupby(["session", "aid"], sort=False).agg(
        hist_item_count=("aid", "size"),
        hist_item_first_ts=("ts", "min"),
        hist_item_last_ts=("ts", "max"),
    ).reset_index()
    counts = (
        ordered.assign(_v=1)
        .pivot_table(
            index=["session", "aid"],
            columns="type",
            values="_v",
            aggfunc="sum",
            fill_value=0,
        )
        .reset_index()
    )
    for task in TASKS:
        if task not in counts:
            counts[task] = 0
        counts = counts.rename(columns={task: f"hist_{task}_count"})
    out = stats.merge(counts, on=["session", "aid"], how="left")
    out["hist_weighted_actions"] = (
        out["hist_clicks_count"]
        + 3.0 * out["hist_carts_count"]
        + 6.0 * out["hist_orders_count"]
    )
    last_type = (
        ordered.groupby(["session", "aid"], sort=False)
        .tail(1)[["session", "aid", "type"]]
        .copy()
    )
    last_type["hist_last_type_id"] = last_type["type"].map(
        {"clicks": 1, "carts": 2, "orders": 3}
    ).fillna(0)
    return out.merge(
        last_type.drop(columns=["type"]),
        on=["session", "aid"],
        how="left",
    )


def build_candidate_features(
    candidates: pd.DataFrame,
    history: pd.DataFrame,
    ground_truth: dict[int, dict[str, set[int]]] | None = None,
    item_history: pd.DataFrame | None = None,
) -> pd.DataFrame:
    df = candidates.copy()
    df = df.merge(_session_features(history), on="session", how="left")
    df = df.merge(_item_features(item_history if item_history is not None else history), on="aid", how="left")

    hist = history.sort_values(["session", "ts"], kind="stable")
    hist_stats = _candidate_history_features(history)
    session_last = hist.groupby("session")["ts"].max().rename("session_last_ts").reset_index()
    df = df.merge(hist_stats, on=["session", "aid"], how="left")
    df = df.merge(session_last, on="session", how="left")
    df["in_history"] = df["hist_item_count"].notna().astype("int8")
    df["hist_item_count"] = df["hist_item_count"].fillna(0)
    for col in (
        "hist_clicks_count",
        "hist_carts_count",
        "hist_orders_count",
        "hist_weighted_actions",
        "hist_last_type_id",
    ):
        if col not in df:
            df[col] = 0.0
        df[col] = df[col].fillna(0)
    raw_recency = df["session_last_ts"] - df["hist_item_last_ts"]
    df["seconds_since_item"] = raw_recency.fillna(df["session_duration"] + 1).clip(lower=0)
    df["log_seconds_since_item"] = np.log1p(df["seconds_since_item"])
    df["hist_item_span"] = (df["hist_item_last_ts"] - df["hist_item_first_ts"]).fillna(0)
    df["hist_recency_decay"] = np.exp(-df["seconds_since_item"] / 3600.0)
    # This public helper also accepts a single, unmerged recall channel.
    # Its aggregate score is unavailable; do not invent a cross-source scale.
    recall_score = df["recall_score"] if "recall_score" in df else 0.0
    df["candidate_recall_density"] = recall_score / (df["session_len"] + 1.0)
    for task in TASKS:
        hist_col = f"hist_{task}_count"
        session_col = f"session_{task}_count"
        item_col = f"item_{task}_count"
        df[f"hist_{task}_share"] = df[hist_col] / (df[session_col] + 1.0)
        df[f"hist_{task}_item_rate"] = df[hist_col] / (df[item_col] + 1.0)
    df = df.drop(columns=["hist_item_last_ts", "hist_item_first_ts", "session_last_ts"])

    numeric = df.select_dtypes(include=[np.number]).columns
    df[numeric] = df[numeric].replace([np.inf, -np.inf], 0).fillna(0)

    if ground_truth is not None:
        for task in TASKS:
            df[f"y_{task}"] = [
                int(int(aid) in ground_truth.get(int(session), {}).get(task, set()))
                for session, aid in zip(df["session"], df["aid"])
            ]
        df["y_any"] = df[[f"y_{t}" for t in TASKS]].max(axis=1)

    # Candidate tables can contain tens of millions of rows on the 400K profile.
    # Keep IDs compact when safe and store model features as float32 to reduce RAM.
    for col in ("session", "aid"):
        if col in df.columns and pd.api.types.is_integer_dtype(df[col]):
            lo, hi = int(df[col].min()), int(df[col].max())
            if np.iinfo(np.int32).min <= lo and hi <= np.iinfo(np.int32).max:
                df[col] = df[col].astype(np.int32)
    for col in df.columns:
        if col in {"session", "aid"}:
            continue
        if col.startswith("y_"):
            df[col] = df[col].astype(np.int8)
        elif pd.api.types.is_numeric_dtype(df[col]):
            df[col] = df[col].astype(np.float32)
    return df


def dense_feature_columns(df: pd.DataFrame) -> list[str]:
    excluded = {"session", "aid", "y_any", *(f"y_{t}" for t in TASKS)}
    return [
        c for c in df.columns
        if c not in excluded
        and not c.startswith("_meta_")
        and pd.api.types.is_numeric_dtype(df[c])
    ]
