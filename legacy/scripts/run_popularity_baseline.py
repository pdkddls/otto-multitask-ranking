from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data.otto import (
    build_ground_truth,
    filter_queries_after_cut,
    global_temporal_session_split,
    load_otto_events,
    temporal_session_split,
)
from src.evaluation.metrics import TASKS, multi_objective_metrics


def _make_popular_predictions(train_events: pd.DataFrame, query_sessions: list[int], topn: int = 100) -> pd.DataFrame:
    task_items: dict[str, dict[int, float]] = {}
    candidate_union: set[int] = set()
    for task in TASKS:
        counts = train_events.loc[train_events["type"] == task, "aid"].value_counts()
        scores = {int(aid): float(count) for aid, count in counts.head(topn).items()}
        task_items[task] = scores
        candidate_union.update(scores)
    rows = []
    for session in query_sessions:
        for aid in candidate_union:
            row = {"session": int(session), "aid": int(aid)}
            for task in TASKS:
                row[f"p_{task}"] = task_items[task].get(aid, 0.0)
            rows.append(row)
    return pd.DataFrame(rows, columns=["session", "aid", *(f"p_{t}" for t in TASKS)])


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate a task-specific popularity baseline on local OTTO train data.")
    parser.add_argument("--data", default="data/otto/train.jsonl")
    parser.add_argument("--max-sessions", type=int, default=400000)
    parser.add_argument("--output", default="artifacts/popularity_baseline.json")
    parser.add_argument("--topn", type=int, default=20)
    args = parser.parse_args()

    events = load_otto_events(args.data, max_sessions=args.max_sessions)
    train, val, test, split_stats = global_temporal_session_split(events, 0.15, 0.15)
    val_h, val_f = temporal_session_split(val, 0.2, 2)
    val_h, val_f, val_drop = filter_queries_after_cut(val_h, val_f, split_stats["validation_cut_ts"])
    test_h, test_f = temporal_session_split(test, 0.2, 2)
    test_h, test_f, test_drop = filter_queries_after_cut(test_h, test_f, split_stats["test_cut_ts"])
    val_truth = build_ground_truth(val_f)
    test_truth = build_ground_truth(test_f)

    # Popularity statistics are fitted only on the training period.
    val_pred = _make_popular_predictions(train, sorted(val_truth), args.topn)
    test_pred = _make_popular_predictions(train, sorted(test_truth), args.topn)
    result = {
        "split_stats": split_stats,
        "validation_queries_dropped_before_cut": int(val_drop),
        "test_queries_dropped_before_cut": int(test_drop),
        "validation": multi_objective_metrics(val_pred, val_truth, 20, prefix="val_"),
        "test": multi_objective_metrics(test_pred, test_truth, 20, prefix="test_"),
        "note": "This is a task-specific popularity baseline; metrics are local temporal holdout results, not Kaggle hidden-test scores.",
    }
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
