from __future__ import annotations

from collections import Counter, defaultdict
from math import exp, sqrt

import pandas as pd

from .common import topk_dict


class TransitionRecall:
    """Task-aware cross-behavior transition recall for OTTO.

    Separate neighbor tables are learned for each (source behavior, target
    behavior, source item) key. Query-time recall preserves source behavior
    types, so click->cart, click->order, and cart->order are not conflated.
    Input timestamps must already be normalized to seconds by the OTTO loader.
    """

    TRANSITIONS = {
        ("clicks", "carts"): 3.0,
        ("clicks", "orders"): 6.0,
        ("carts", "orders"): 4.0,
    }
    TARGET_TASKS = ("carts", "orders")

    def __init__(
        self,
        max_neighbors: int = 100,
        window: int = 20,
        time_decay_seconds: float = 3600.0,
        smoothing: float = 5.0,
    ) -> None:
        if max_neighbors < 1 or window < 1 or time_decay_seconds <= 0 or smoothing < 0:
            raise ValueError("Invalid TransitionRecall configuration")
        self.max_neighbors = int(max_neighbors)
        self.window = int(window)
        self.time_decay_seconds = float(time_decay_seconds)
        self.smoothing = float(smoothing)
        self.neighbors: dict[tuple[str, str, int], dict[int, float]] = {}

    def fit(self, events: pd.DataFrame) -> "TransitionRecall":
        required = {"session", "aid", "ts", "type"}
        missing = required - set(events.columns)
        if missing:
            raise ValueError(f"TransitionRecall missing columns: {sorted(missing)}")

        pair_weights: dict[tuple[str, str, int], Counter[int]] = defaultdict(Counter)
        sort_cols = ["session", "ts"] + (["_event_order"] if "_event_order" in events.columns else [])
        ordered = events.sort_values(sort_cols, kind="stable")
        for _, group in ordered.groupby("session", sort=False):
            rows = list(group[["aid", "ts", "type"]].itertuples(index=False, name=None))
            for i, (aid_i, ts_i, type_i) in enumerate(rows):
                source_type = str(type_i)
                for j in range(i + 1, min(len(rows), i + self.window + 1)):
                    aid_j, ts_j, type_j = rows[j]
                    target_type = str(type_j)
                    if (source_type, target_type) not in self.TRANSITIONS or int(aid_i) == int(aid_j):
                        continue
                    delta_seconds = max(0, int(ts_j) - int(ts_i))
                    decay = exp(-delta_seconds / self.time_decay_seconds)
                    # The relation weight is applied once during recall. The
                    # learned table stores temporal evidence only.
                    pair_weights[(source_type, target_type, int(aid_i))][int(aid_j)] += decay

        neighbors: dict[tuple[str, str, int], dict[int, float]] = {}
        for key, counter in pair_weights.items():
            total = float(sum(counter.values()))
            if total <= 0:
                continue
            # Conditional transition probability with support shrinkage. This
            # reduces the advantage of source items supported by very few pairs.
            confidence = total / (total + self.smoothing) if self.smoothing else 1.0
            scores = {aid: (weight / total) * confidence for aid, weight in counter.items()}
            neighbors[key] = topk_dict(scores, self.max_neighbors)
        self.neighbors = neighbors
        return self

    def recall(self, events: pd.DataFrame, topk: int = 100) -> pd.DataFrame:
        if topk < 1:
            raise ValueError("topk must be >= 1")
        columns = ["session", "aid", "score_trans", "trans_score_carts", "trans_score_orders"]
        if events.empty:
            return pd.DataFrame(columns=columns)

        rows_out: list[dict[str, float | int]] = []
        sort_cols = ["session", "ts"] + (["_event_order"] if "_event_order" in events.columns else [])
        ordered = events.sort_values(sort_cols, kind="stable")
        for session, group in ordered.groupby("session", sort=False):
            task_scores: dict[str, dict[int, float]] = {
                task: defaultdict(float) for task in self.TARGET_TASKS
            }
            history_rows = list(group[["aid", "ts", "type"]].itertuples(index=False, name=None))[-30:]
            for rank, (source_aid, _source_ts, source_type) in enumerate(reversed(history_rows), start=1):
                source_type = str(source_type)
                for (from_type, target_type), relation_weight in self.TRANSITIONS.items():
                    if source_type != from_type:
                        continue
                    table = self.neighbors.get((from_type, target_type, int(source_aid)), {})
                    for candidate, transition_score in table.items():
                        task_scores[target_type][candidate] += (
                            relation_weight * transition_score / sqrt(rank)
                        )

            selected_by_task = {
                task: topk_dict(dict(scores), topk)
                for task, scores in task_scores.items()
            }
            candidate_aids = set().union(*(set(values) for values in selected_by_task.values()))
            for aid in sorted(candidate_aids):
                cart_score = float(selected_by_task["carts"].get(aid, 0.0))
                order_score = float(selected_by_task["orders"].get(aid, 0.0))
                rows_out.append(
                    {
                        "session": int(session),
                        "aid": int(aid),
                        # Only one score_* column contributes to cross-channel
                        # candidate merging; task-specific values remain features.
                        "score_trans": cart_score + order_score,
                        "trans_score_carts": cart_score,
                        "trans_score_orders": order_score,
                    }
                )

        return pd.DataFrame(rows_out, columns=columns)
