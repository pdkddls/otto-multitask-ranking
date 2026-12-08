from __future__ import annotations

from collections import Counter, defaultdict
from math import log, sqrt

import pandas as pd

from .common import score_to_frame, session_sequences, topk_dict


class ItemCFRecall:
    def __init__(self, max_neighbors: int = 100) -> None:
        self.max_neighbors = max_neighbors
        self.neighbors: dict[int, dict[int, float]] = {}

    def fit(self, events: pd.DataFrame) -> "ItemCFRecall":
        co: dict[int, Counter[int]] = defaultdict(Counter)
        freq: Counter[int] = Counter()
        for aids in session_sequences(events).values():
            unique = list(dict.fromkeys(aids))
            weight = 1.0 / log(2.0 + len(unique))
            for i in unique:
                freq[i] += 1
                for j in unique:
                    if i != j:
                        co[i][j] += weight
        neighbors: dict[int, dict[int, float]] = {}
        for i, counter in co.items():
            sims = {
                j: cij / sqrt(max(freq[i] * freq[j], 1)) for j, cij in counter.items()
            }
            neighbors[i] = topk_dict(sims, self.max_neighbors)
        self.neighbors = neighbors
        return self

    def recall(self, events: pd.DataFrame, topk: int = 100) -> pd.DataFrame:
        scores: dict[int, dict[int, float]] = {}
        for session, aids in session_sequences(events).items():
            item_scores: dict[int, float] = defaultdict(float)
            for rank, aid in enumerate(reversed(aids[-30:]), start=1):
                for candidate, sim in self.neighbors.get(aid, {}).items():
                    item_scores[candidate] += sim / rank
            scores[session] = topk_dict(dict(item_scores), topk)
        return score_to_frame(scores, "itemcf")
