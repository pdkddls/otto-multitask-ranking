from __future__ import annotations

import json
from numbers import Integral
from pathlib import Path

import numpy as np
import pandas as pd

VALID_TYPES = {"clicks", "carts", "orders"}
TYPE_ID_TO_NAME = {0: "clicks", 1: "carts", 2: "orders"}


def _timestamp_to_seconds(series: pd.Series) -> pd.Series:
    """Normalize Unix timestamps to seconds.

    OTTO JSON examples use millisecond Unix timestamps (13 digits).  The
    synthetic pipeline already uses seconds.  Detect the scale rather than
    blindly dividing so parquet/csv inputs that were pre-converted to seconds
    stay correct.
    """
    values = pd.to_numeric(series, errors="coerce")
    finite = values.dropna()
    if finite.empty:
        return values.astype("Int64")
    # Contemporary Unix milliseconds are ~1e12; seconds are ~1e9.
    if float(finite.abs().median()) >= 1e11:
        values = values // 1000
    return values.astype("Int64")


def _normalize_events(df: pd.DataFrame) -> pd.DataFrame:
    required = {"session", "aid", "ts", "type"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Missing columns: {sorted(missing)}")
    out = df.loc[:, ["session", "aid", "ts", "type"]].copy().reset_index(drop=True)
    # Preserve original row order so events sharing the same second remain deterministic.
    out["_event_order"] = np.arange(len(out), dtype=np.int64)
    if pd.api.types.is_numeric_dtype(out["type"]):
        out["type"] = out["type"].map(TYPE_ID_TO_NAME)
    out["type"] = out["type"].astype(str)
    bad = set(out["type"].dropna().unique()) - VALID_TYPES
    if bad:
        raise ValueError(f"Unknown event types: {sorted(bad)}")
    out["ts"] = _timestamp_to_seconds(out["ts"])
    out = out.dropna().astype({"session": "int64", "aid": "int64", "ts": "int64"})
    # Stable sorting preserves the source order for equal timestamps.  OTTO can
    # contain multiple actions at the same timestamp (e.g. multiple orders).
    return out.sort_values(["session", "ts", "_event_order"], kind="stable").reset_index(drop=True)


def _flatten_nested_sessions(df: pd.DataFrame) -> pd.DataFrame:
    """Flatten OTTO's session+events representation into one row per event."""
    rows: list[tuple[int, int, int, str]] = []
    for session, events in zip(df["session"], df["events"]):
        if events is None:
            continue
        for event in events:
            if event is None:
                continue
            rows.append(
                (
                    int(session),
                    int(event["aid"]),
                    int(event["ts"]),
                    TYPE_ID_TO_NAME.get(int(event["type"]), str(event["type"]))
                    if isinstance(event["type"], Integral)
                    else str(event["type"]),
                )
            )
    return pd.DataFrame(rows, columns=["session", "aid", "ts", "type"])


def _load_parquet(path: Path, max_sessions: int | None) -> pd.DataFrame:
    """Load flat or nested OTTO parquet, stopping early for nested session files."""
    try:
        import pyarrow.parquet as pq

        parquet = pq.ParquetFile(path)
        names = set(parquet.schema_arrow.names)
        if {"session", "events"}.issubset(names):
            parts: list[pd.DataFrame] = []
            session_count = 0
            for batch in parquet.iter_batches(batch_size=2048, columns=["session", "events"]):
                batch_df = batch.to_pandas()
                if max_sessions is not None:
                    remaining = max_sessions - session_count
                    if remaining <= 0:
                        break
                    batch_df = batch_df.head(remaining)
                session_count += len(batch_df)
                parts.append(_flatten_nested_sessions(batch_df))
                if max_sessions is not None and session_count >= max_sessions:
                    break
            if not parts:
                return pd.DataFrame(columns=["session", "aid", "ts", "type"])
            return pd.concat(parts, ignore_index=True)
    except ImportError:
        pass

    df = pd.read_parquet(path)
    if "events" in df.columns and "aid" not in df.columns:
        if max_sessions is not None:
            df = df.head(max_sessions)
        return _flatten_nested_sessions(df)
    return df


def load_otto_events(
    path: str | Path,
    file_format: str | None = None,
    max_sessions: int | None = None,
) -> pd.DataFrame:
    """Load OTTO JSONL, parquet, or CSV into a normalized event table.

    The returned ``ts`` column is always in Unix seconds.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(
            f"Data file not found: {path}. Run scripts/download_otto.* or pass --data."
        )
    fmt = (file_format or path.suffix.lstrip(".")).lower()
    if fmt in {"parquet", "pq"}:
        df = _load_parquet(path, max_sessions)
    elif fmt == "csv":
        df = pd.read_csv(path)
    elif fmt in {"jsonl", "json"}:
        rows: list[tuple[int, int, int, str]] = []
        with path.open("r", encoding="utf-8") as f:
            for session_count, line in enumerate(f, start=1):
                obj = json.loads(line)
                session = int(obj["session"])
                for event in obj.get("events", []):
                    rows.append((session, int(event["aid"]), int(event["ts"]), event["type"]))
                if max_sessions is not None and session_count >= max_sessions:
                    break
        df = pd.DataFrame(rows, columns=["session", "aid", "ts", "type"])
    else:
        raise ValueError(f"Unsupported data format: {fmt}")

    df = _normalize_events(df)
    if max_sessions is not None:
        keep = df["session"].drop_duplicates().head(max_sessions)
        df = df[df["session"].isin(set(keep))]
    return df.reset_index(drop=True)


def global_temporal_session_split(
    events: pd.DataFrame,
    val_fraction: float = 0.15,
    test_fraction: float = 0.15,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict[str, int]]:
    """Assign complete sessions to chronological splits by session end time.

    Cut points are quantiles of session end timestamps. A complete session is
    assigned exactly once; this avoids dropping every session that happens to
    straddle a cut. For validation/test, callers must additionally require the
    observed prefix to end at/after the corresponding cut point before using
    that query. This makes the prediction point temporal while keeping the
    session's observable prefix available as history.

    The returned validation/test frames may contain early prefix events before
    the cut. Those events are input history only; their prediction prefix must
    pass ``filter_queries_after_cut`` and the future labels then occur after
    the cut. Train reference events always end strictly before val_cut.
    """
    if val_fraction <= 0 or test_fraction <= 0 or val_fraction + test_fraction >= 1:
        raise ValueError("val_fraction and test_fraction must be > 0 and sum to < 1")
    required = {"session", "aid", "ts", "type"}
    if required - set(events.columns):
        raise ValueError(f"Events missing columns: {sorted(required - set(events.columns))}")
    if events["session"].nunique() < 6:
        raise ValueError("At least six sessions are required for global temporal split")

    events = events.copy()
    if "_event_order" not in events.columns:
        events["_event_order"] = np.arange(len(events), dtype=np.int64)
    events = events.sort_values(["session", "ts", "_event_order"], kind="stable").reset_index(drop=True)
    meta = (
        events.groupby("session", sort=False)["ts"]
        .agg(session_start="min", session_end="max")
        .reset_index()
        .sort_values(["session_end", "session_start", "session"], kind="stable")
        .reset_index(drop=True)
    )
    n = len(meta)
    val_idx = min(max(int(np.floor(n * (1.0 - val_fraction - test_fraction))), 1), n - 2)
    test_idx = min(max(int(np.floor(n * (1.0 - test_fraction))), val_idx + 1), n - 1)
    ends = meta["session_end"].to_numpy(dtype=np.int64)
    val_cut = int(ends[val_idx])
    test_cut = int(ends[test_idx])
    if test_cut <= val_cut:
        # Timestamp ties can collapse quantile cut points. Move the second
        # boundary to the next observed distinct end timestamp if possible.
        later = np.unique(ends[ends > val_cut])
        if later.size == 0:
            raise ValueError("Could not construct distinct temporal cut points from session end times")
        target_end = ends[test_idx]
        candidates = later[later >= target_end]
        test_cut = int(candidates[0] if candidates.size else later[0])
    if test_cut <= val_cut:
        raise ValueError("Temporal cut points are not strictly increasing")

    train_ids = set(meta.loc[meta["session_end"] < val_cut, "session"].astype(int).tolist())
    val_ids = set(
        meta.loc[(meta["session_end"] >= val_cut) & (meta["session_end"] < test_cut), "session"]
        .astype(int).tolist()
    )
    test_ids = set(meta.loc[meta["session_end"] >= test_cut, "session"].astype(int).tolist())
    if not train_ids or not val_ids or not test_ids:
        raise ValueError(
            "Temporal split produced an empty split; use more sessions or a dataset with a wider time range"
        )

    train = events[events["session"].isin(train_ids)].reset_index(drop=True)
    val = events[events["session"].isin(val_ids)].reset_index(drop=True)
    test = events[events["session"].isin(test_ids)].reset_index(drop=True)
    stats = {
        "input_sessions": int(len(meta)),
        "train_sessions": int(len(train_ids)),
        "validation_sessions": int(len(val_ids)),
        "test_sessions": int(len(test_ids)),
        "dropped_boundary_sessions": 0,
        "validation_cut_ts": val_cut,
        "test_cut_ts": test_cut,
        "train_max_ts": int(train["ts"].max()),
        "validation_min_session_end_ts": int(val["ts"].groupby(val["session"]).max().min()),
        "test_min_session_end_ts": int(test["ts"].groupby(test["session"]).max().min()),
    }
    if stats["train_max_ts"] >= val_cut:
        raise RuntimeError("Train events cross the validation cut point")
    return train, val, test, stats


def filter_queries_after_cut(
    history: pd.DataFrame,
    future: pd.DataFrame,
    cut_ts: int,
) -> tuple[pd.DataFrame, pd.DataFrame, int]:
    """Keep only queries whose last observed history event is at/after cut_ts.

    The session is assigned by its end time, but a long session can begin before
    the split boundary. It is a valid query only once the observed prefix has
    reached the boundary. Its earlier events remain available as observed
    history; its future suffix is still after the prediction point.
    """
    if history.empty or future.empty:
        return history.iloc[0:0].copy(), future.iloc[0:0].copy(), int(history["session"].nunique())
    prefix_end = history.groupby("session", sort=False)["ts"].max()
    keep_ids = set(prefix_end[prefix_end >= int(cut_ts)].index.astype(int).tolist())
    all_ids = set(history["session"].astype(int).unique().tolist())
    dropped = len(all_ids - keep_ids)
    return (
        history[history["session"].isin(keep_ids)].reset_index(drop=True),
        future[future["session"].isin(keep_ids)].reset_index(drop=True),
        int(dropped),
    )

def temporal_session_split(
    events: pd.DataFrame,
    holdout_fraction: float = 0.2,
    min_history: int = 2,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split each complete session into observable prefix and future suffix."""
    if not 0 < holdout_fraction < 1:
        raise ValueError("holdout_fraction must be between 0 and 1")
    history_parts: list[pd.DataFrame] = []
    future_parts: list[pd.DataFrame] = []
    sort_cols = ["session", "ts"] + (["_event_order"] if "_event_order" in events.columns else [])
    for _, group in events.sort_values(sort_cols, kind="stable").groupby("session", sort=False):
        n = len(group)
        if n <= min_history:
            continue
        cut = max(min_history, int(round(n * (1 - holdout_fraction))))
        cut = min(cut, n - 1)
        history_parts.append(group.iloc[:cut])
        future_parts.append(group.iloc[cut:])
    if not history_parts:
        raise ValueError("No sessions long enough for temporal split")
    return (
        pd.concat(history_parts, ignore_index=True),
        pd.concat(future_parts, ignore_index=True),
    )


def build_ground_truth(future: pd.DataFrame) -> dict[int, dict[str, set[int]]]:
    """Build Kaggle-compatible OTTO labels.

    Clicks have exactly one target per session: the next clicked item after the
    cutoff. Carts and orders contain all unique future items for those actions.
    """
    truth: dict[int, dict[str, set[int]]] = {}
    sort_cols = ["session", "ts"] + (["_event_order"] if "_event_order" in future.columns else [])
    ordered = future.sort_values(sort_cols, kind="stable")
    for session, group in ordered.groupby("session", sort=False):
        clicks = group.loc[group["type"] == "clicks", "aid"]
        carts = group.loc[group["type"] == "carts", "aid"]
        orders = group.loc[group["type"] == "orders", "aid"]
        truth[int(session)] = {
            "clicks": {int(clicks.iloc[0])} if not clicks.empty else set(),
            "carts": set(map(int, carts.unique())),
            "orders": set(map(int, orders.unique())),
        }
    return truth
