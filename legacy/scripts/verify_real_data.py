from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data.otto import (
    build_ground_truth,
    global_temporal_session_split,
    load_otto_events,
    temporal_session_split,
    filter_queries_after_cut,
)


def _truth_counts(truth: dict[int, dict[str, set[int]]]) -> dict[str, int]:
    return {
        task: int(sum(len(labels.get(task, set())) for labels in truth.values()))
        for task in ("clicks", "carts", "orders")
    }


def _eligible_stats(events, holdout_fraction: float, min_history: int, cut_ts: int | None = None) -> dict:
    history, future = temporal_session_split(events, holdout_fraction, min_history)
    queries_dropped_before_cut = 0
    if cut_ts is not None:
        history, future, queries_dropped_before_cut = filter_queries_after_cut(history, future, cut_ts)
    truth = build_ground_truth(future)
    return {
        "eligible_sessions": int(history["session"].nunique()),
        "history_events": int(len(history)),
        "future_events": int(len(future)),
        "queries_dropped_before_cut": int(queries_dropped_before_cut),
        "ground_truth_items": _truth_counts(truth),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Verify a real OTTO file and temporal evaluation viability.")
    parser.add_argument("--data", default=str(ROOT / "data" / "train.jsonl"))
    parser.add_argument("--format", default=None)
    parser.add_argument("--max-sessions", type=int, default=10000)
    parser.add_argument("--holdout-fraction", type=float, default=0.2)
    parser.add_argument("--min-history", type=int, default=2)
    parser.add_argument("--val-fraction", type=float, default=0.15)
    parser.add_argument("--test-fraction", type=float, default=0.15)
    args = parser.parse_args()

    events = load_otto_events(args.data, args.format, args.max_sessions)
    train, val, test, split_stats = global_temporal_session_split(
        events, args.val_fraction, args.test_fraction
    )
    val_history, val_future = temporal_session_split(val, args.holdout_fraction, args.min_history)
    val_history, val_future, val_before_cut = filter_queries_after_cut(
        val_history, val_future, split_stats["validation_cut_ts"]
    )
    test_history, test_future = temporal_session_split(test, args.holdout_fraction, args.min_history)
    test_history, test_future, test_before_cut = filter_queries_after_cut(
        test_history, test_future, split_stats["test_cut_ts"]
    )
    split_stats["validation_queries_before_cut_dropped"] = int(val_before_cut)
    split_stats["test_queries_before_cut_dropped"] = int(test_before_cut)
    split_stats["validation_query_sessions"] = int(val_history["session"].nunique())
    split_stats["test_query_sessions"] = int(test_history["session"].nunique())
    stats = {
        "path": str(Path(args.data)),
        "sessions": int(events["session"].nunique()),
        "events": int(len(events)),
        "items": int(events["aid"].nunique()),
        "event_types": {str(k): int(v) for k, v in events["type"].value_counts().to_dict().items()},
        "ts_unit": "seconds",
        "ts_min": int(events["ts"].min()),
        "ts_max": int(events["ts"].max()),
        "time_span_days": float((events["ts"].max() - events["ts"].min()) / 86400.0),
        "global_split": split_stats,
        "train": _eligible_stats(train, args.holdout_fraction, args.min_history),
        "validation": _eligible_stats(
            val, args.holdout_fraction, args.min_history, split_stats["validation_cut_ts"]
        ),
        "test": _eligible_stats(
            test, args.holdout_fraction, args.min_history, split_stats["test_cut_ts"]
        ),
    }
    print(json.dumps(stats, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
