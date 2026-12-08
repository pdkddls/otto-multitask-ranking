from __future__ import annotations

from collections import Counter, defaultdict
from math import exp

import pandas as pd

from .common import score_to_frame, session_sequences, topk_dict


class CovisitationRecall:
    def __init__(self, max_neighbors: int = 100, window: int = 20) -> None:
        self.max_neighbors = max_neighbors
        self.window = window
        self.neighbors: dict[int, dict[int, float]] = {}

    def fit(self, events: pd.DataFrame) -> "CovisitationRecall":
        pairs: dict[int, Counter[int]] = defaultdict(Counter)
        type_weight = {"clicks": 1.0, "carts": 3.0, "orders": 6.0}
        sort_cols = ["session", "ts"] + (["_event_order"] if "_event_order" in events.columns else [])
        for _, group in events.sort_values(sort_cols, kind="stable").groupby("session", sort=False):
            rows = list(group[["aid", "ts", "type"]].itertuples(index=False, name=None))
            for i, (aid_i, ts_i, _) in enumerate(rows):
                left = max(0, i - self.window)
                right = min(len(rows), i + self.window + 1)
                for j in range(left, right):
                    if i == j:
                        continue
                    aid_j, ts_j, type_j = rows[j]
                    if aid_i == aid_j:
                        continue
                    decay = exp(-abs(int(ts_i) - int(ts_j)) / 3600.0)
                    pairs[int(aid_i)][int(aid_j)] += decay * type_weight[str(type_j)]
        self.neighbors = {
            aid: topk_dict(dict(counter), self.max_neighbors) for aid, counter in pairs.items()
        }
        return self

    def recall(self, events: pd.DataFrame, topk: int = 100) -> pd.DataFrame:
        scores: dict[int, dict[int, float]] = {}
        for session, aids in session_sequences(events).items():
            item_scores: dict[int, float] = defaultdict(float)
            for rank, aid in enumerate(reversed(aids[-30:]), start=1):
                for candidate, sim in self.neighbors.get(aid, {}).items():
                    item_scores[candidate] += sim / (rank ** 0.5)
            scores[session] = topk_dict(dict(item_scores), topk)
        return score_to_frame(scores, "covis")
